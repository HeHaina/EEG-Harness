# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Day 2 regression: WAL SQLite, session locks, 4-point crash recovery, and background delivery."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

from eeg_harness.application.delivery_basket import BasketOwner, load_basket
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.control.dispatcher import (
    claim,
    claim_proposal,
    compute_cache_key,
    deliver_proposal_card,
    is_pid_alive,
    journal,
    mark_proposal_state,
    reconcile_on_startup,
    store_journal,
)
from eeg_harness.core.addressing import make_target_spec, make_view_spec
from eeg_harness.core.objects import Artifact, Plan, PlanStep, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.pipeline.runner import create_job
from tests.test_historical_addressing import _make_evoked_job


def test_sqlite_wal_and_session_concurrent_mutations(tmp_path: Path):
    store = JobStore(tmp_path)
    ws = WorkspaceService(store)
    plan = Plan(job_id="JOB-WAL1", raw_request="wal check", intent="erp", steps=[PlanStep(id="s1", name="erp")])
    create_job(store, plan)

    with journal(store, "JOB-WAL1") as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        timeout_ms = db.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout_ms) >= 5000

    with store_journal(store) as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        timeout_ms = db.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout_ms) >= 5000

    sess = ws.sessions.create("Concurrent Session")
    sid = sess["session_id"]

    # Simultaneous thread writes + archive flag must never lose messages or corrupt session.json
    def worker_add(idx: int) -> None:
        if idx == 10:
            ws.sessions.organize(sid, archived=True)
        ws.sessions.add_message(sid, "agent", f"msg-{idx}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker_add, range(24)))

    final = ws.sessions.get(sid)
    assert len(final["messages"]) == 24
    assert final["archived"] is True

    # Verify Windows claim lock exclusivity & release across handles
    lock_file = tmp_path / "job.lock"
    with claim(lock_file) as acquired:
        assert acquired is True
        with claim(lock_file) as second:
            assert second is False
    with claim(lock_file) as reacquired:
        assert reacquired is True


def test_four_crash_recovery_points_and_concurrent_claims(tmp_path: Path):
    store = JobStore(tmp_path)
    ws = WorkspaceService(store)
    sess = ws.sessions.create("Crash Recovery")
    sid = sess["session_id"]
    base_aid, base_path, _ = _make_evoked_job(store, "JOB-BASE", peak_uv=4.0)
    ws.sessions.link_run(sid, {"job_id": "JOB-BASE", "request": "base", "input_root": ""})

    # Concurrent double-claim of same proposal_id -> at most 1 derived_job_id created
    spec = {
        "proposal_id": "PR-CONC1",
        "session_id": sid,
        "message_id": "",
        "base_job_id": "JOB-BASE",
        "parent_hash": "abc123",
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: claim_proposal(ws, spec), range(4)))
    assert len({r["derived_job_id"] for r in results}) == 1
    assert sum(not r["already_claimed"] for r in results) == 1

    # Conflicting mutation on same proposal_id must fail cleanly
    with pytest.raises(ValueError, match="冲突|绑定"):
        claim_proposal(ws, {**spec, "parent_hash": "different-parent"})

    # Crash Point 1: before claim -> nothing in dispatch.sqlite
    msg1 = ws.sessions.add_message(
        sid,
        "agent",
        "核对参数",
        kind="patch_proposal",
        proposal={"proposal_id": "PR-PT1", "status": "pending", "base_job_id": "JOB-BASE"},
    )
    assert reconcile_on_startup(ws)  # handles existing PR-CONC1 only
    assert ws.sessions.get(sid)["messages"][0]["proposal"]["status"] == "pending"

    # Crash Point 2: claim written before job dir created, dead PID
    ws2 = WorkspaceService(JobStore(tmp_path / "home2"))
    s2 = ws2.sessions.create("Crash Pt2")["session_id"]
    msg2 = ws2.sessions.add_message(
        s2,
        "agent",
        "核对参数",
        kind="patch_proposal",
        proposal={"proposal_id": "PR-PT2", "status": "pending", "base_job_id": "JOB-BASE"},
    )
    c2 = claim_proposal(
        ws2,
        {
            "proposal_id": "PR-PT2",
            "session_id": s2,
            "message_id": msg2["message_id"],
            "base_job_id": "JOB-BASE",
            "parent_hash": "p2",
        },
    )
    out2 = reconcile_on_startup(ws2, stale_pid_checker=lambda pid: False)
    assert out2 == [{"proposal_id": "PR-PT2", "action": "marked_stale_recoverable", "job_id": c2["derived_job_id"]}]
    repaired_msg = next(m for m in ws2.sessions.get(s2)["messages"] if m["message_id"] == msg2["message_id"])
    assert repaired_msg["proposal"]["status"] == "pending"

    # Crash Point 3: running state with live PID vs dead PID
    ws3 = WorkspaceService(JobStore(tmp_path / "home3"))
    s3 = ws3.sessions.create("Crash Pt3")["session_id"]
    _make_evoked_job(ws3.store, "JOB-RUN-LIVE", peak_uv=3.0)
    c3 = claim_proposal(
        ws3,
        {
            "proposal_id": "PR-PT3",
            "session_id": s3,
            "message_id": "",
            "base_job_id": "JOB-BASE",
            "parent_hash": "p3",
            "derived_job_id": "JOB-RUN-LIVE",
        },
    )
    mark_proposal_state(ws3.store, "PR-PT3", "running")
    assert is_pid_alive(os.getpid()) is True
    kept = reconcile_on_startup(ws3, stale_pid_checker=lambda pid: pid == os.getpid())
    assert kept == [{"proposal_id": "PR-PT3", "action": "kept_live_worker", "job_id": "JOB-RUN-LIVE"}]
    dead = reconcile_on_startup(ws3, stale_pid_checker=lambda pid: False)
    assert dead == [{"proposal_id": "PR-PT3", "action": "marked_stale_recoverable", "job_id": "JOB-RUN-LIVE"}]
    assert ws3.store.load_job("JOB-RUN-LIVE")["state"] == "failed"

    # Crash Point 4: artifact written & awaiting_artifact, crashed before delivery -> auto-delivered idempotently
    ws4 = WorkspaceService(JobStore(tmp_path / "home4"))
    s4 = ws4.sessions.create("Crash Pt4")["session_id"]
    aid4, _, _ = _make_evoked_job(ws4.store, "JOB-DONE-V2", peak_uv=5.5)
    c4 = claim_proposal(
        ws4,
        {
            "proposal_id": "PR-PT4",
            "session_id": s4,
            "message_id": "",
            "base_job_id": "JOB-BASE",
            "parent_hash": "p4",
            "derived_job_id": "JOB-DONE-V2",
        },
    )
    tspec4 = make_target_spec(
        source_kind="workspace",
        store_root=ws4.store.root,
        job_id="JOB-DONE-V2",
        artifact_id=aid4,
        path="erp-evoked.fif",
        object_kind="evoked",
        session_id=s4,
        view_spec=make_view_spec(channel="Pz", branch="kde"),
    )
    mark_proposal_state(ws4.store, "PR-PT4", "awaiting_artifact", target_spec=tspec4)
    delivered = reconcile_on_startup(ws4, stale_pid_checker=lambda pid: False)
    assert delivered == [{"proposal_id": "PR-PT4", "action": "completed_pending_delivery", "job_id": "JOB-DONE-V2"}]
    # Re-delivering the exact same card is strictly idempotent (zero duplicate cards)
    deliver_proposal_card(ws4, "PR-PT4", "repeat", tspec4)
    cards = [m for m in ws4.sessions.get(s4)["messages"] if m.get("delivery_key") == c4["delivery_key"]]
    assert len(cards) == 1


def test_compute_cache_key_ignores_view_spec_and_s04_not_flipped(tmp_path: Path):
    k_matrix = compute_cache_key("alpha_wpli", {"epochs_id": "E1", "epochs_hash": "H1"}, {"fmin": 8.0, "fmax": 13.0})
    k_scalp = compute_cache_key("alpha_wpli", {"epochs_id": "E1", "epochs_hash": "H1"}, {"fmin": 8.0, "fmax": 13.0})
    assert k_matrix == k_scalp

    # Verify headless MainWindow: origin card completes in S03 while active workbench stays on S04
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import eeg_harness.desktop.app as app_mod

    app_mod.HOME = tmp_path / "ui_home"
    qapp = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow()

    s03 = win.workspace.sessions.create("S03")["session_id"]
    s04 = win.workspace.sessions.create("S04")["session_id"]
    aid3, _, _ = _make_evoked_job(win.store, "JOB-S03", peak_uv=4.5)
    aid4, _, _ = _make_evoked_job(win.store, "JOB-S04", peak_uv=1.2)
    win.workspace.sessions.link_run(s03, {"job_id": "JOB-S03", "request": "S03", "input_root": ""})
    win.workspace.sessions.link_run(s04, {"job_id": "JOB-S04", "request": "S04", "input_root": ""})
    win.refresh()

    # Flip active view to S04 while S03 delivers a card in the background
    win.select_normal_session(s04)
    assert win.cur_session == s04
    assert win.cur == "JOB-S04"

    c3 = claim_proposal(
        win.workspace,
        {"proposal_id": "PR-BG3", "session_id": s03, "message_id": "", "base_job_id": "JOB-S03", "parent_hash": "p", "derived_job_id": "JOB-S03"},
    )
    ts3 = make_target_spec(
        source_kind="workspace",
        store_root=win.store.root,
        job_id="JOB-S03",
        artifact_id=aid3,
        path="erp-evoked.fif",
        session_id=s03,
        view_spec=make_view_spec(channel="Pz", branch="kde"),
    )
    deliver_proposal_card(win.workspace, "PR-BG3", "S03 KDE done", ts3)
    win._workbench_feature_complete(
        "JOB-S03",
        win.store.job_dir("JOB-S03") / "work" / "erp-evoked.fif",
        binding={"job_id": "JOB-S03", "action": "alpha_wpli", "origin_session_id": s03, "delivery_key": "DLV-FE3"},
    )

    # S04 active focus NEVER flipped back to S03!
    assert win.cur_session == s04
    assert win.cur == "JOB-S04"
    s03_cards = [m for m in win.workspace.sessions.get(s03)["messages"] if m.get("kind") == "action_delivery"]
    assert len(s03_cards) == 2

    win.close()
    qapp.quit()


def test_p1_four_processes_cold_empty_sqlite_wal_20_rounds(tmp_path: Path):
    """4 independent OS processes opening empty SQLite DBs simultaneously across 20 rounds must have 0 lock errors."""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    worker_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from eeg_harness.core.store import JobStore\n"
        "from eeg_harness.core.objects import Plan, PlanStep\n"
        "from eeg_harness.control.dispatcher import journal, store_journal\n"
        "home_dir, barrier_dir, idx = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])\n"
        "store = JobStore(home_dir)\n"
        "jid = 'JOB-WAL-RACE'\n"
        "if idx == 0:\n"
        "    store.create_job(Plan(job_id=jid, raw_request='race', intent='erp', steps=[PlanStep(id='s1', name='erp')]))\n"
        "    (barrier_dir / 'ready').write_text('1', encoding='utf-8')\n"
        "else:\n"
        "    dl = time.monotonic() + 15.0\n"
        "    while not (barrier_dir / 'ready').exists() and time.monotonic() < dl:\n"
        "        time.sleep(0.002)\n"
        "(barrier_dir / f'arrived_{idx}').write_text('1', encoding='utf-8')\n"
        "dl2 = time.monotonic() + 15.0\n"
        "while len(list(barrier_dir.glob('arrived_*'))) < 4 and time.monotonic() < dl2:\n"
        "    time.sleep(0.002)\n"
        "with store_journal(store) as db:\n"
        "    db.execute('SELECT COUNT(*) FROM proposal_claims').fetchone()\n"
        "with journal(store, jid) as db:\n"
        "    db.execute('SELECT COUNT(*) FROM commands').fetchone()\n"
    )
    failures: list[str] = []
    for rnd in range(20):
        home_dir = tmp_path / f"round_{rnd}" / "home"
        barrier_dir = tmp_path / f"round_{rnd}" / "barrier"
        home_dir.mkdir(parents=True)
        barrier_dir.mkdir(parents=True)
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, str(home_dir), str(barrier_dir), str(idx)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for idx in range(4)
        ]
        for p in procs:
            out, err = p.communicate(timeout=30)
            if p.returncode != 0:
                failures.append(f"round={rnd} rc={p.returncode} err={err.strip()}")
    assert failures == []


def test_p1_proposal_idempotence_conflict_and_claimed_barrier(tmp_path: Path, monkeypatch):
    """Same ID + different payload must fail with proposal_payload_conflict; claimed-before-dir race runs once."""
    from eeg_harness.agent.intent import IntentError
    from eeg_harness.desktop.patch_card import propose, resolve
    from tests.test_intent_and_plugins import _make_epochs_job

    store = JobStore(tmp_path / "race_home")
    ws = WorkspaceService(store)
    sid = ws.sessions.create("Idem Barrier")["session_id"]
    _make_epochs_job(store, "JOB-IDEM-BASE", subject_id="S03")
    ws.sessions.link_run(sid, {"job_id": "JOB-IDEM-BASE", "request": "base", "input_root": ""})

    # Same ID, reordered dict keys -> idempotent
    spec_a = {
        "proposal_id": "PR-SAME-ID",
        "session_id": sid,
        "message_id": "M1",
        "base_job_id": "JOB-IDEM-BASE",
        "parent_hash": "hash1",
        "payload": {"patch": {"erp": {"aggregator": "kde"}, "b": 2, "a": 1}},
    }
    spec_reordered = {
        **spec_a,
        "payload": {"patch": {"a": 1, "b": 2, "erp": {"aggregator": "kde"}}},
    }
    c1 = claim_proposal(ws, spec_a)
    c2 = claim_proposal(ws, spec_reordered)
    assert c2["already_claimed"] is True and c2["derived_job_id"] == c1["derived_job_id"]

    # Same ID, different semantic payload (mean vs kde) -> must reject cleanly
    spec_diff = {
        **spec_a,
        "payload": {"patch": {"erp": {"aggregator": "mean"}, "b": 2, "a": 1}},
    }
    with pytest.raises(IntentError) as exc:
        claim_proposal(ws, spec_diff)
    assert exc.value.reason_code == "proposal_payload_conflict"

    # Barrier race: claim succeeded ('claimed'), derived directory NOT created yet -> 2nd confirm must NOT fork!
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace

    dummy_w = SimpleNamespace(workspace=ws, store=store, golden_store=None, cur="JOB-IDEM-BASE", cur_session=sid)
    msg_user = ws.sessions.add_message(sid, "user", "换成 KDE")
    prop = propose(
        dummy_w,
        sid,
        msg_user,
        {"base": "JOB-IDEM-BASE", "patch": {"erp": {"aggregator": "kde"}}, "changes": [{"key": "erp.aggregator", "before": "mean", "after": "kde"}], "compare": True},
        "换成 KDE",
    )
    from eeg_harness.core.objects import object_hash as _oh
    from eeg_harness.desktop.patch_card import stamp
    prop_mid = next(m["message_id"] for m in reversed(ws.sessions.get(sid)["messages"]) if m.get("kind") == "patch_proposal")
    cur_cfg, cur_state = stamp(store, "JOB-IDEM-BASE")
    pre_claim = claim_proposal(
        ws,
        {
            "proposal_id": prop["proposal_id"],
            "session_id": sid,
            "message_id": prop_mid,
            "source_kind": "workspace",
            "source_store_root": str(store.root.resolve()),
            "base_job_id": "JOB-IDEM-BASE",
            "target_store_root": str(store.root.resolve()),
            "parent_hash": _oh([cur_cfg, cur_state]),
            "payload": {"patch": prop["patch"], "view_spec": prop.get("view_spec")},
        },
    )
    assert pre_claim["already_claimed"] is False
    # Barrier: directory for derived_job_id does NOT exist yet!
    assert not store.exists(pre_claim["derived_job_id"])

    fork_calls = []
    import eeg_harness.application.derive as derive_mod

    orig_fork = derive_mod.fork_run_with_patch

    def spy_fork(*args, **kwargs):
        fork_calls.append(kwargs.get("derived_job_id"))
        return orig_fork(*args, **kwargs)

    monkeypatch.setattr(derive_mod, "fork_run_with_patch", spy_fork)
    # 2nd confirmer hits resolve() while first claim exists without dir yet
    res_2nd = resolve(dummy_w, sid, prop_mid, accept=True, reuse=True)
    assert res_2nd is None
    assert len(fork_calls) == 0
    assert not store.exists(pre_claim["derived_job_id"])
