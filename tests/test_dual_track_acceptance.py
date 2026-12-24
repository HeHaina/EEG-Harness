# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Day 4 dual-track end-to-end acceptance suite (A01-A08, ACC-03, ACC-04)."""

from __future__ import annotations

import os
from pathlib import Path
import time

import mne
import numpy as np
import pytest

from eeg_harness.agent.intent import Intent, IntentError, compile_intent, parse_text_to_intent
from eeg_harness.application.delivery_basket import BasketOwner, load_basket
from eeg_harness.application.erp_core_demo import discover_golden_demo
from eeg_harness.application import protocols
from eeg_harness.control.dispatcher import compute_cache_key
from eeg_harness.core.objects import Artifact, Plan, PlanStep, ReviewDecision, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.pipeline.runner import create_job
from tests.test_intent_and_plugins import _make_epochs_job


def _make_full_workspace_erp_job(store: JobStore, job_id: str, subject_id: str = "SUBJ1") -> None:
    """Create a complete runnable ERP job (reusing clean epochs & intake) for KDE fork tests."""
    sfreq = 256.0
    times = np.arange(-0.2, 0.8, 1.0 / sfreq)
    ch_names = ["Fz", "Cz", "Pz"]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    rng = np.random.default_rng(19)
    n_ep = 10
    data = rng.normal(0, 3e-6, size=(n_ep, 3, len(times)))
    # Target trials carry a real P3 peak around 350ms on Pz
    peak = np.exp(-((times - 0.35) ** 2) / (2 * 0.04 ** 2)) * 8e-6
    data[0::2, 2, :] += peak
    events = np.column_stack([np.arange(n_ep) * 300, np.zeros(n_ep, dtype=int), [1, 2] * (n_ep // 2)])
    epochs = mne.EpochsArray(
        data, info.copy(), events=events, event_id={"Target": 1, "NonTarget": 2}, tmin=-0.2, verbose="ERROR"
    )
    dec = {"conditions": {"Target": ["1"], "NonTarget": ["2"]}}
    plan = Plan(
        job_id=job_id,
        raw_request="Run ERP",
        intent="erp",
        steps=[
            PlanStep(id="s1", name="build_epochs", gate="review_epochs"),
            PlanStep(id="s2", name="compute_erp"),
        ],
        parsed={"conditions": dec["conditions"], "guided": True},
    )
    create_job(store, plan)
    work = store.job_dir(job_id) / "work"
    work.mkdir(parents=True, exist_ok=True)
    ep_path = work / "epochs-epo.fif"
    epochs.save(ep_path, overwrite=True, verbose="ERROR")
    ep_art = Artifact(f"EP-{job_id}", "epochs", "epochs-epo.fif", sha256_file(ep_path), "build_epochs")
    man = store.load_manifest(job_id)
    man.add(ep_art)
    store.save_manifest(man)

    job = store.load_job(job_id)
    job["completed_steps"] = ["s1", "s2"]
    job["state"] = "completed"
    job["active_artifacts"] = {"epochs": {"id": ep_art.artifact_id, "path": "epochs-epo.fif"}}
    store.save_job(job)

    store.save_input_manifest(job_id, {"records": [{"name": f"{subject_id}.fif", "path": str(ep_path), "sfreq": sfreq}]})
    store.save_config(
        job_id,
        {
            "identity": {"subject_id": subject_id},
            "confirmed_intake": dec,
            "filter": {"l_freq": 0.1, "h_freq": 30.0},
            "epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
            "erp": {"aggregator": "mean"},
        },
    )
    ri = ReviewDecision("REV-IN", job_id, "review_intake", proposal=dec)
    ri.decide("accept", "user", applied=dec)
    store.save_review(ri)
    re_dec = ReviewDecision("REV-EP", job_id, "review_epochs", proposal={"artifact_id": ep_art.artifact_id})
    re_dec.decide("accept", "user", applied={"artifact_id": ep_art.artifact_id})
    store.save_review(re_dec)
    from eeg_harness.control.context import project
    from eeg_harness.control.dispatcher import confirm_version
    confirm_version(store, job_id, project(store, job_id)[0]["refs"])


def test_track_b_background_kde_and_workbench_intent_parity(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import eeg_harness.desktop.app as app_mod
    from eeg_harness.desktop.harness_chat import handle_run_turn
    from eeg_harness.desktop.patch_card import resolve

    app_mod.HOME = tmp_path / "track_b_home"
    qapp = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow()

    s03 = win.workspace.sessions.create("Track B S03")["session_id"]
    s04 = win.workspace.sessions.create("Track B S04")["session_id"]
    _make_full_workspace_erp_job(win.store, "JOB-TB-S03", subject_id="TB-S03")
    _make_full_workspace_erp_job(win.store, "JOB-TB-S04", subject_id="TB-S04")
    win.workspace.sessions.link_run(s03, {"job_id": "JOB-TB-S03", "request": "S03", "input_root": ""})
    win.workspace.sessions.link_run(s04, {"job_id": "JOB-TB-S04", "request": "S04", "input_root": ""})
    win.refresh()

    # Step 1: On S03 Pz view, propose "这张换成 KDE"
    win.select_normal_session(s03)
    win.cur = "JOB-TB-S03"
    assert handle_run_turn(win, s03, "这张换成 KDE") is True
    prop_msg = next(m for m in reversed(win.workspace.sessions.get(s03)["messages"]) if m.get("kind") == "patch_proposal")
    mid = prop_msg["message_id"]

    # Step 2: Immediately flip workbench to S04 BEFORE confirming S03 proposal!
    win.select_normal_session(s04)
    assert win.cur_session == s04
    assert win.cur == "JOB-TB-S04"

    # Step 3: Confirm S03 proposal while user is on S04 -> runs in background & delivers back to S03
    derived_jid = resolve(win, s03, mid, accept=True, reuse=True)
    assert derived_jid
    win.dispatch_background_proposal(s03, mid, derived_jid)
    deadline = time.monotonic() + 20.0
    while win._bg_workers and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.05)

    # S04 stayed untouched on screen, while S03 received the delivered KDE result card
    assert win.cur_session == s04
    assert win.cur == "JOB-TB-S04"
    s03_msgs = win.workspace.sessions.get(s03)["messages"]
    delivered = next((m for m in s03_msgs if m.get("kind") == "action_delivery"), None)
    assert delivered is not None
    assert delivered["target_spec"]["job_id"] == derived_jid

    # Verify ACC-03 parity: Chat & Workbench sidebar produce identical Alpha wPLI compute binding
    chat_compiled = compile_intent(
        parse_text_to_intent("追加 Alpha wPLI 矩阵"),
        workspace=win.workspace,
        session_id=s03,
        job_id="JOB-TB-S03",
        target_store=win.store,
    )
    wb_binding = win.bind_workbench_action.__func__  # call on S03
    win.select_normal_session(s03)
    win.cur = "JOB-TB-S03"
    ui_binding = win.bind_workbench_action("alpha_wpli", {"channel": "Pz", "display_mode": "network"})
    assert compute_cache_key("alpha_wpli", chat_compiled["binding"]["refs"], chat_compiled["binding"]["compute_params"]) == compute_cache_key(
        "alpha_wpli", ui_binding["refs"], ui_binding["compute_params"]
    )

    # Execute actual Alpha wPLI feature save & verify cache hit across matrix vs network display_mode
    p_mat = win._save_workbench_feature("JOB-TB-S03", "connectivity", win.store.active_path("JOB-TB-S03", "epochs"), chat_compiled["binding"])
    p_net = win._save_workbench_feature("JOB-TB-S03", "connectivity", win.store.active_path("JOB-TB-S03", "epochs"), ui_binding)
    assert Path(p_mat) == Path(p_net)
    assert Path(p_mat).is_file()

    # ACC-04: Template round-trip preserves KDE & 40Hz recipe cleanly
    projected = protocols.project({"filter": {"l_freq": 0.1, "h_freq": 40.0}, "erp": {"aggregator": "kde"}}, ["compute_erp"])
    pid = protocols.save(win.store.root, projected)
    loaded = protocols.load(win.store.root, pid)
    assert loaded["values"]["erp"]["aggregator"] == "kde"
    assert loaded["values"]["filter"]["h_freq"] == 40.0

    win.close()
    qapp.quit()


def test_track_a_golden_demo_isolated_kde_fork(tmp_path: Path):
    """Run Track A end-to-end against read-only Golden ERP CORE P3 demo without mutating source."""
    golden_root, demo, tier = discover_golden_demo()
    if golden_root is None or demo is None or tier != "full_local":
        pytest.skip("Full local Golden ERP CORE P3 pack not installed in environment")

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import eeg_harness.desktop.app as app_mod
    from eeg_harness.desktop.harness_chat import handle_run_turn
    from eeg_harness.desktop.patch_card import resolve

    app_mod.HOME = tmp_path / "track_a_home"
    qapp = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow()
    assert win.golden_demo is not None

    # Create a chat session bound to Golden S03 for conversational fork while flipping workbench to Golden S04
    sid = win.workspace.sessions.create("Track A S03")["session_id"]
    s03_jid = next(m["job_id"] for m in win.golden_demo["members"] if m["subject_id"] == "S03")
    win.cur_session = sid
    win._golden_context_active = True
    win.golden_member = "S03"
    win.cur = s03_jid

    assert handle_run_turn(win, sid, "这张换成 KDE") is True
    prop_msg = next(m for m in reversed(win.workspace.sessions.get(sid)["messages"]) if m.get("kind") == "patch_proposal")
    mid = prop_msg["message_id"]
    assert prop_msg["proposal"]["origin_source_kind"] == "golden"
    assert prop_msg["proposal"]["origin_subject_id"] == "S03"

    # Flip workbench to Golden S04 before confirming
    win.open_golden_member_workbench("S04", channel="Pz", branch="mean")
    assert win.golden_member == "S04"

    # Confirm Golden S03 proposal -> clones into local workspace, forks KDE, delivers back without flipping S04!
    derived_jid = resolve(win, sid, mid, accept=True, reuse=True)
    assert derived_jid
    win.dispatch_background_proposal(sid, mid, derived_jid)
    deadline = time.monotonic() + 30.0
    while win._bg_workers and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.05)

    assert win.golden_member == "S04"
    s03_msgs = win.workspace.sessions.get(sid)["messages"]
    delivered = next((m for m in s03_msgs if m.get("kind") == "action_delivery"), None)
    assert delivered is not None
    assert delivered["target_spec"]["job_id"] == derived_jid

    win.close()
    qapp.quit()
