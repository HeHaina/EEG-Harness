"""Regression tests for the 5 runtime/UI bugs surfaced during live Test1 desktop run."""
from __future__ import annotations

import json
import os

from eeg_harness.agent import llm
from eeg_harness.agent.intent import sanitize_research_prompt
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.cohort_state import ensure_cohort_state, get_adopted_slots
from eeg_harness.cli import _service
from eeg_harness.core.objects import Plan
from eeg_harness.runtime.coordinator import SessionCoordinator


def test_sanitize_research_prompt_preserves_scientific_spec_and_strips_paths():
    raw = (
        "目录 `D:\\sample_lab\\study_a\\队列A_有事件背景`，这 5 个人是手部运动想象数据。\n"
        "患者:张三 病历号:998811\n"
        "事件码：1 = 右手（纯想象），2 = 左手（纯想象），3 = 左手（先想后动），4 = 右手（先想后动）。"
        "13 和 14 不用；800000 和 800001 排除。\n"
        "预处理：1–30 Hz 带通、50 Hz 陷波、平均参考。CB1/CB2/M1/M2/HEO/VEO/EKG/EMG/Trigger 排除。\n"
        "分段 0–4 s，基线 −0.2–0 s。画 C3 和 C4 的 ERD/ERS 曲线，另导干净 .fif 和 X.npy。"
    )
    clean = sanitize_research_prompt(raw)
    assert "D:\\sample_lab" not in clean
    assert "队列A_有事件背景" not in clean
    assert "张三" not in clean
    assert "998811" not in clean
    for tok in (
        "运动想象",
        "1 = 右手（纯想象）",
        "2 = 左手（纯想象）",
        "1–30 Hz",
        "0–4 s",
        "−0.2–0 s",
        "ERD/ERS",
        "C3",
        "C4",
        ".fif",
        "X.npy",
    ):
        assert tok in clean


def test_cohort_state_deduplicates_stale_job_fallback_slots(tmp_path):
    store, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]
    mid = ws.sessions.add_message(sid, "user", "test")["message_id"]
    jids = []
    for i in range(1, 6):
        jid = f"JOB-dedup0{i}"
        store.create_job(Plan(jid, "", "motor_imagery", parsed={"session_id": sid}, input_root=f"A0{i}/record.cdt"))
        ws.sessions.link_run(sid, {"job_id": jid}, mid)
        jids.append(jid)
    # First call before identity.subject_id is saved creates fallback slots or inferred slots;
    # explicitly inject stale JOB-* fallback slots to mirror SES-b13cc5022a corruption.
    ensure_cohort_state(ws, sid)
    with ws.sessions._session_lock(sid):
        sess = ws.sessions.get(sid)
        cs = sess["draft"]["cohort_state"]
        for jid in jids[:4]:
            cs["slots"][jid] = {
                "slot_key": jid,
                "subject_id": jid,
                "task": "",
                "adopted_job_id": jid,
                "candidates": [jid],
                "event_map": {},
                "input_root": "",
            }
            if jid not in cs["slot_order"]:
                cs["slot_order"].insert(0, jid)
        ws.sessions._save(sess)
    for i, jid in enumerate(jids, 1):
        store.save_config(jid, {"identity": {"subject_id": f"A0{i}"}})

    slots = get_adopted_slots(ws, sid)
    assert len(slots) == 5
    assert [s["slot_key"] for s in slots] == [f"A0{i}" for i in range(1, 6)]


def test_duplicate_plan_confirm_is_idempotent_and_followup_exposes_full_capabilities(tmp_path, monkeypatch):
    store, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]
    mid = ws.sessions.add_message(sid, "user", "test")["message_id"]
    jid = "JOB-f001"
    store.create_job(Plan(jid, "", "motor_imagery", parsed={"session_id": sid}, input_root="A01/record.cdt"))
    store.save_config(jid, {"identity": {"subject_id": "A01"}})
    ws.sessions.link_run(sid, {"job_id": jid}, mid)
    SessionCoordinator(ws, sid).change("runtime.init", lambda s, _: s.update(planner_version=2))

    # Re-clicking an already-confirmed PLAN token must NOT call LLM or enter followup.turn
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("LLM should not be called on duplicate plan confirmation")

    monkeypatch.setenv("EEH_RUNTIME_V2", "1")
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    monkeypatch.setattr(llm, "chat", fail_if_called)

    res = run_chat_turn(ws, sid, "确认并启动 PLAN-deadbeef01", use_model=True)
    assert res["mode"] == "already_confirmed"
    assert not called

    # Verify followup.turn exposes pipeline_capabilities and labeled slots
    seen_receipts = []
    step_calls = iter([
        {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_ledger", "arguments": "{}"}}]},
        {"tool_calls": [{"id": "c2", "type": "function", "function": {"name": "query_capabilities", "arguments": "{}"}}]},
        {"content": "已核对完整能力表与槽位状态。"},
    ])

    def fake_chat(messages, **kwargs):
        if messages and messages[-1].get("role") == "tool":
            seen_receipts.append(json.loads(messages[-1]["content"]))
        return next(step_calls)

    monkeypatch.setattr(llm, "chat", fake_chat)
    fres = run_chat_turn(ws, sid, "把 A01 的 ICA 改成 25 成分", use_model=True)
    assert fres["mode"] == "clarify"
    assert len(seen_receipts) == 2
    ledger_rcpt, cap_rcpt = seen_receipts
    assert ledger_rcpt["n_slots"] == 1
    assert ledger_rcpt["slots"][0]["slot"] == "slot_1"
    assert "state" in ledger_rcpt["slots"][0]
    assert "pipeline_capabilities" in cap_rcpt
    assert "preprocess" in cap_rcpt["pipeline_capabilities"]
    assert "mi_erd_ers_figures" in cap_rcpt["pipeline_capabilities"]["deliverables"]


def test_choice_card_disables_consumed_plan_tokens():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.cards import ChoiceCard

    app = QApplication.instance() or QApplication([])
    card = ChoiceCard(
        [{"label": "确认并启动", "reply_text": "确认并启动 PLAN-123456"}],
        active_tokens={"PLAN-123456"},
    )
    assert card.buttons[0].isEnabled()
    card.sync_active_tokens(set())
    assert not card.buttons[0].isEnabled()
    assert "已确认" in card.buttons[0].text()
    card.deleteLater()
    app.processEvents()


def test_failed_command_does_not_poison_idempotency_key(tmp_path):
    import sqlite3
    import pytest
    from eeg_harness.application.sessions import CommandRegistry

    _, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]

    def handler(args):
        if not args.get("ok"):
            raise ValueError("bad_input")
        return {"accepted": args.get("value", 1)}

    reg = CommandRegistry(ws, sid, {"validate.test": handler})
    with pytest.raises(ValueError, match="bad_input"):
        reg.dispatch("validate.test", {"ok": False}, "REV-1:accept")

    # Fixing the input and retrying with the same idempotency_key must succeed
    out = reg.dispatch("validate.test", {"ok": True, "value": 42}, "REV-1:accept")
    assert out == {"accepted": 42}
    # After success, same key + same args replays cached result; different args raises conflict
    assert reg.dispatch("validate.test", {"ok": True, "value": 42}, "REV-1:accept") == {"accepted": 42}
    with pytest.raises(ValueError, match="idempotency_conflict"):
        reg.dispatch("validate.test", {"ok": True, "value": 99}, "REV-1:accept")

    # Legacy poisoned command_error rows already on disk must also recover cleanly
    db_path = ws.sessions._path(sid).with_name("commands.sqlite3")
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO receipts VALUES (?,?,?)",
            ("REV-legacy:accept", "old-digest", json.dumps({"command_error": "stale_error"})),
        )
    assert reg.dispatch("validate.test", {"ok": True, "value": 7}, "REV-legacy:accept") == {"accepted": 7}


def test_preprocess_only_intake_accepts_continuous_even_with_events():
    import pytest
    from eeg_harness.pipeline.intake import validate

    evidence = {
        "channels": [{"name": "C3", "type": "eeg"}, {"name": "C4", "type": "eeg"}],
        "counts": {"annotations": {"1": 12, "2": 12}},
        "duration_s": 100.0,
    }
    decision = {"source": "continuous", "conditions": {}, "rename": {}, "drop": []}
    with pytest.raises(ValueError):
        validate(decision, evidence, allow_continuous=False)
    validate(decision, evidence, allow_continuous=True)

    import mne
    import numpy as np
    from eeg_harness.pipeline.intake import annotate

    raw = mne.io.RawArray(np.zeros((2, 1000)), mne.create_info(["C3", "C4"], 100, "eeg"),
                          first_samp=100, verbose=False)
    raw.set_annotations(mne.Annotations([1., 3.], [0., .5], ["1", "2"]))
    evidence.update(sample_rate=100, continuous_only=True)
    decision["bad_intervals_s"] = [[4., 5.]]
    annotate(raw, evidence, decision, allow_continuous=True, include_intervals=True)
    assert raw.annotations.description.tolist() == ["1", "2", "BAD_manual"]
    assert raw.annotations.onset.tolist() == [2., 4., 5.]
    assert raw.annotations.duration.tolist() == [0., .5, 1.]


def test_followup_can_add_new_deliverables_clean_raw_and_tensor(tmp_path, monkeypatch):
    from eeg_harness.runtime import followup

    store, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]
    mid = ws.sessions.add_message(sid, "user", "init")["message_id"]
    jid = "JOB-deliv01"
    store.create_job(Plan(jid, "", "motor_imagery", parsed={"session_id": sid}, input_root="A01/record.cdt"))
    store.save_config(jid, {"identity": {"subject_id": "A01"}, "requested_deliverables": ["mi_erd_ers_figures"]})
    ws.sessions.link_run(sid, {"job_id": jid}, mid)
    ws.sessions.update_draft(sid, requested_deliverables=["mi_erd_ers_figures"], last_deliverables_stamp="old-stamp")
    SessionCoordinator(ws, sid).change(
        "runtime.init",
        lambda s, _: s.update(
            planner_version=2,
            deliverables={"mi_erd_ers_figures": {"kind": "mi_erd_ers_figures", "status": "fresh", "outputs": []}},
        ),
    )

    monkeypatch.setattr(llm, "is_configured", lambda: True)
    monkeypatch.setattr(
        llm,
        "chat",
        lambda messages, **kw: {
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "update_deliverables",
                        "arguments": json.dumps({"clean_raw": "pending", "tensor": "pending"}),
                    },
                }
            ]
        },
    )

    res = followup.turn(ws, sid, "再给我每人一份处理完的 .fif 和队列张量 npy", use_model=True)
    assert res["mode"] == "cohort_updated"
    assert "{" not in res["reply"]
    assert ".fif" in res["reply"] and "张量" in res["reply"]
    sess = ws.sessions.get(sid)
    assert set(sess["draft"]["requested_deliverables"]) == {"mi_erd_ers_figures", "clean_raw", "tensor"}
    assert "last_deliverables_stamp" not in sess["draft"]
    user_msg = next(m for m in sess["messages"] if m["message_id"] == res["user_message_id"])
    assert "interjection" not in user_msg


def test_clean_user_facing_text_and_deliverable_card_formatting(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from eeg_harness.agent.orchestrator import _clean_user_facing_text
    from eeg_harness.desktop.cards import StudyDeliverableCard

    raw = "REC-1 与 REC-3 将在人工确认后执行 (apply_removal_decision)，分段按 tmin=-0.2 / tmax=4.0 由 detect_epoch_artifacts 标红。\ncohort_schema_drift：62/64导"
    inspections = [{"path": "D:/data/A01/record.cdt"}, {"path": "D:/data/A02/record.cdt"}, {"path": "D:/data/A03/record.cdt"}]
    cleaned = _clean_user_facing_text(raw, inspections=inspections)
    assert "apply_removal_decision" not in cleaned
    assert "detect_epoch_artifacts" not in cleaned
    assert "cohort_schema_drift" not in cleaned
    assert "REC-1" not in cleaned and "A01" in cleaned and "A03" in cleaned

    assert StudyDeliverableCard._friendly_member_label({"slot_key": "S1::hand_mi", "subject_id": "S1"}, False) == "S1"
    assert StudyDeliverableCard._friendly_member_label({"slot_key": "S1::hand_mi", "subject_id": "S1"}, True) == "S1 · hand_mi"

    app = QApplication.instance() or QApplication([])
    card = StudyDeliverableCard(
        {
            "scope": "cohort",
            "n_runs": 5,
            "n_subjects": 5,
            "export_type": "mi_report",
            "directory": str(tmp_path),
            "cohort_fingerprint": "48522c3d865e",
            "sections": [
                {
                    "export_type": "mi_report",
                    "label": "Motor imagery 0–4 s ERD/ERS individual & group curves",
                    "n_files": 27,
                    "directory": str(tmp_path),
                }
            ],
            "adopted_members": [{"slot_key": "S1::hand_mi", "subject_id": "S1", "job_id": "JOB-1"}],
            "files": [],
        }
    )
    assert card is not None
    card.deleteLater()
    app.processEvents()


def test_chat_width_control_and_params_toggle_in_chat_view(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("EEG_HARNESS_WORKSPACE", str(tmp_path / "ws"))
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.app import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        # Width button must remain parented inside the chat pill bar (not stolen by AppearancePanel)
        assert win.pill_chat_width.parentWidget() is not None
        assert win.pill_chat_width.parentWidget().objectName() == "chatPillBar"
        assert hasattr(win.appearance_panel, "width_button")
        assert win.appearance_panel.width_button is not win.pill_chat_width
        assert not win.btn_chat_widen_left.parentWidget().isHidden()

        # Clicking 参数栏 on Chat view must open the right drawer directly to the 参数 tab (index 3)
        win.select_view("chat")
        assert not win.wb_right_toggle.isHidden()
        win.wb_right_toggle.click()
        app.processEvents()
        assert not win.chat_right_frame.isHidden()
        assert win.chat_right.currentIndex() == 3
        assert win.chat_params_list.count() >= 1
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
