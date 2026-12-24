# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess, sys
import numpy as np
import mne
import pytest
from benchmarks.verify_public import install, mapped, wait
from eeg_harness.core.objects import Plan, ReviewDecision
from eeg_harness.core.store import JobStore
from eeg_harness.control.context import inspect_context
from eeg_harness.control.policy import ERP, decide
from eeg_harness.control.dispatcher import (
    submit_action,
    external_submit,
    confirm_version,
    resolve_card,
    task_status,
    journal,
)
from eeg_harness.control.skills import Skills

JID = "JOB-demo"


def epochs(scale=1.0):
    t = np.arange(51) / 100
    data = np.stack(
        [(j % 2 + 1) * scale * np.cos(10 * t + j / 5) * 1e-6 for j in range(6)]
    )[:, None]
    return mne.EpochsArray(
        data,
        mne.create_info(["Pz"], 100, "eeg"),
        tmin=-0.1,
        events=np.c_[np.arange(6) * 70, np.zeros(6, int), np.tile([1, 2], 3)],
        event_id={"target": 1, "standard": 2},
        verbose=False,
    )


def ready(root):
    s = JobStore(root)
    s.create_job(Plan(JID, "private-file-name", "test", []))
    install(s, JID, epochs())
    mapped(s, JID, {"target": ["T1"], "standard": ["T2"]})
    confirm_version(s, JID, inspect_context(s, job_id=JID)["refs"])
    c = inspect_context(s, job_id=JID)
    return s, c, params(c)


def params(c):
    labels = {v: k for k, v in c["conditions"].items()}
    return dict(
        conditions=[labels["target"], labels["standard"]],
        channel=next(iter(c["channels"])),
        window_ms=[50, 150],
    )


def test_policy_ambiguity_and_reviews(tmp_path):
    from eeg_harness.control.drafts import difference_draft
    from benchmarks.verify_public import RUN_MAP

    assert RUN_MAP["S001R04.edf"]["T1"] != RUN_MAP["S001R06.edf"]["T1"]
    s = JobStore(tmp_path)
    s.create_job(Plan(JID, "test", "test", []))
    context = lambda: inspect_context(s, job_id=JID)
    assert decide(context(), ERP, {})["missing"] == ["epochs"]
    install(s, JID, epochs())
    assert decide(context(), ERP, {})["missing"] == ["confirmed_event_mapping"]
    mapped(s, JID, {"target": ["T1"], "standard": ["T2"]})
    c = context()
    p = params(c)
    refs = c["refs"]
    gate = external_submit(s, JID, ERP, p, refs, "needsreview")
    assert gate["state"] == "awaiting_review"
    confirm_version(s, JID, refs)
    c = context()
    assert task_status(s, JID, gate["task_id"])["state"] == "review_updated"
    assert decide(c, ERP, {**p, "conditions": []})["missing"] == ["ordered_conditions"]
    for text in ("靶减标准", "用靶刺激减去标准刺激", "plot target minus standard"):
        assert difference_draft(text, c) == {
            "action": ERP,
            "params": {"conditions": p["conditions"]},
        }
    assert not difference_draft("比较这两个条件", c)["params"]
    assert decide(c, ERP, p)["state"] == "ready"
    r = ReviewDecision("REV-denied", JID, "stats_decisions")
    r.decide("reject", "user")
    s.save_review(r)
    assert decide(context(), "study_stats", {})["decision"] == "reject"


@pytest.mark.parametrize("choice,ratio", [("pin", 1.0), ("refresh", 2.0)])
def test_version_card_and_replay(tmp_path, choice, ratio):
    store, c, p = ready(tmp_path)
    refs = c["refs"]
    first = submit_action(store, JID, ERP, p, refs, "first")
    a = wait(store, JID, first["task_id"])
    install(store, JID, epochs(2), "ART-v4", [refs["epochs_id"]])

    def request(_):
        return external_submit(store, JID, ERP, p, refs, "retry")

    with ThreadPoolExecutor(3) as ex:
        r = list(ex.map(request, range(3)))
    assert len({x["task_id"] for x in r}) == 1
    stale = r[0]
    assert (
        stale["state"] == "stale_input"
        and stale["current_refs"]["epochs_id"] == "ART-v4"
    )
    assert not inspect_context(store, job_id=JID)["epoch_reviewed"]
    with pytest.raises(ValueError):
        external_submit(store, JID, ERP, {**p, "window_ms": [0, 20]}, refs, "retry")
    resolved = resolve_card(store, JID, stale["task_id"], choice, stale["current_refs"])
    b = wait(store, JID, resolved["task_id"])
    assert b["mean_difference_uv"] == pytest.approx(a["mean_difference_uv"] * ratio)
    assert (
        b["result_id"] != a["result_id"]
        and task_status(store, JID, stale["task_id"])["resolution"] == b["task_id"]
    )
    with journal(store, JID) as db:
        assert db.execute("select count(*) from commands").fetchone()[0] == 3


class Client:
    def __init__(self, root, skills=True):
        args = [
            sys.executable,
            "-m",
            "eeg_harness.mcp.server",
            "--root",
            str(root),
            "--job",
            JID,
        ]
        if not skills:
            args.append("--no-skills")
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf8"
        )

    def rpc(self, method, params, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            msg["id"] = 1
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        if not notify:
            return json.loads(self.proc.stdout.readline())

    def call(self, name, arguments={}):
        r = self.rpc("tools/call", {"name": name, "arguments": arguments})
        return json.loads(r["result"]["content"][0]["text"])

    def init(self):
        assert (
            self.rpc(
                "initialize",
                dict(
                    protocolVersion="2025-06-18",
                    capabilities={},
                    clientInfo={"name": "qa", "version": "1"},
                ),
            )["result"]["serverInfo"]["name"]
            == "eeg-harness"
        )
        self.rpc("notifications/initialized", {}, True)

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait(15) == 0


def test_stdio_desktop_and_program_same_result(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QWidget, QApplication
    from eeg_harness.desktop.control_card import ControlCard
    from time import sleep, monotonic

    app = QApplication.instance() or QApplication([])
    store, c, p = ready(tmp_path)
    a = wait(
        store, JID, submit_action(store, JID, ERP, p, c["refs"], "direct")["task_id"]
    )
    host = QWidget()
    host.store = store
    host.cur = JID
    card = ControlCard(host)
    card.refresh()
    for box, k in [
        (card.a, p["conditions"][0]),
        (card.b, p["conditions"][1]),
        (card.ch, p["channel"]),
    ]:
        box.setCurrentIndex(box.findData(k))
    card.lo.setValue(50)
    card.hi.setValue(150)
    card.submit()
    b = wait(store, JID, card.task)
    cli = Client(tmp_path)
    try:
        assert "error" in cli.rpc("tools/list", {})
        cli.init()
        assert len(cli.rpc("tools/list", {})["result"]["tools"]) == 6
        ctx = cli.call("inspect_context")
        assert "private-file-name" not in json.dumps(ctx)
        resources = cli.rpc("resources/list", {})["result"]["resources"]
        assert {item["name"] for item in resources} == {
            "erp_difference_wave", "resting_psd_qc", "study_stats_review", "local_equipment_adaptation"
        }
        args = dict(
            action=ERP, params=p, expected_refs=ctx["refs"], idempotency_key="mcp"
        )
        assert cli.call("available_actions", {"params": p})[ERP]["state"] == "ready"
        tid = cli.call("submit_action", args)["task_id"]
        until = monotonic() + 15
        while cli.call("get_task_status", {"task_id": tid})["state"] != "completed":
            assert monotonic() < until
            sleep(0.05)
        d = cli.call("get_result_summary", {"task_id": tid})
        assert a["result_id"] == b["result_id"] == d["result_id"]
        assert (
            a["mean_difference_uv"]
            == b["mean_difference_uv"]
            == d["mean_difference_uv"]
        )
        for bad in [
            {"actor": "user"},
            {"action": "approve"},
            {"expected_refs": {}},
            {"path": "../"},
        ]:
            assert "error" in cli.rpc(
                "tools/call", {"name": "submit_action", "arguments": args | bad}
            )
        install(store, JID, epochs(3), "ART-v4")
        stale = cli.call("submit_action", args | {"idempotency_key": "stale"})
        assert stale["state"] == "stale_input"
        card.poll()
        assert card.conflict["task_id"] == stale["task_id"]
        card.pin.click()
        assert (
            wait(store, JID, task_status(store, JID, stale["task_id"])["resolution"])[
                "state"
            ]
            == "completed"
        )
    finally:
        cli.close()
        card.timer.stop()
        host.close()
    cli = Client(tmp_path, False)
    try:
        cli.init()
        assert cli.rpc("resources/list", {})["result"]["resources"] == []
        assert (
            cli.call("available_actions", {"params": p})[ERP]["state"]
            == "awaiting_review"
        )
    finally:
        cli.close()


def test_synthetic_difference_requires_review_and_matches_truth(tmp_path):
    x = np.full((8, 1, 96), 1e-6)
    x[4:, 0, 32:49] = 5e-6
    store = JobStore(tmp_path)
    jid = "JOB-synthetic"
    store.create_job(Plan(jid, "synthetic", "test"))
    signal = mne.EpochsArray(
        x, mne.create_info(["C3"], 160, "eeg"),
        events=np.c_[np.arange(8) * 96, np.zeros(8, int), [1] * 4 + [2] * 4],
        event_id={"target": 2, "control": 1}, tmin=-0.2, verbose=False,
    )
    install(store, jid, signal)
    assert decide(inspect_context(store, job_id=jid), ERP, {})["missing"] == [
        "confirmed_event_mapping"
    ]
    mapped(store, jid, {"target": ["2"], "control": ["1"]})
    confirm_version(store, jid, inspect_context(store, job_id=jid)["refs"])
    context = inspect_context(store, job_id=jid)
    assert set(context["conditions"]) == {"C1", "C2"}
    params = {
        "conditions": ["C2", "C1"],
        "channel": next(iter(context["channels"])),
        "window_ms": [0, 100],
    }
    task = submit_action(store, jid, ERP, params, context["refs"], "synthetic")
    assert wait(store, jid, task["task_id"])["mean_difference_uv"] == pytest.approx(4.0)


def test_reviewed_skill_fails_closed_on_change(tmp_path):
    from eeg_harness.core.objects import sha256_file

    p = tmp_path / "publish.md"
    p.write_text("Researcher's deidentified project rules.", encoding="utf8")
    skills = Skills(published=(p, sha256_file(p)))
    assert skills.read("project_published")["text"].startswith("Researcher")
    p.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError):
        skills.read("project_published")


def test_builtin_skills_are_readable_english():
    from eeg_harness.control.skills import BUILTINS, Skills
    import re
    skills = Skills()
    assert len(BUILTINS) == 4
    for name in BUILTINS:
        text = skills.read(name)["text"]
        assert len(text.strip()) > 100
        assert not re.search(r"[\u3400-\u9fff]", text)
        assert "inspect_context" in text


def test_public_p3_manifest_verifies_each_input(tmp_path):
    import hashlib
    import json
    from benchmarks.erp_core_p3 import inputs
    root = tmp_path / "cache"
    epoch_root = tmp_path / "epoch"
    root.mkdir(); epoch_root.mkdir()
    stem = "1_P3_shifted_ds_reref_ucbip_hpfilt_ica_corr_cbip_elist_bins_epoch_interp_ar"
    files = [(stem + ".set", root / "ar.set"), (stem + ".fdt", epoch_root / (stem + ".fdt")), ("1_P3_erp_ar.erp", root / "conditions.erp")]
    entries = []
    for index, (official, path) in enumerate(files):
        payload = f"fixture-{index}".encode()
        path.write_bytes(payload)
        entries.append({"attributes": {"name": official, "extra": {"hashes": {"sha256": hashlib.sha256(payload).hexdigest()}}}})
    (root / "osf.json").write_text(json.dumps({"data": entries}), encoding="utf8")
    sources, hashes = inputs(1, root, epoch_root, False, False)
    assert len(sources) == len(hashes) == 3
    files[1][1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inputs(1, root, epoch_root, False, False)
