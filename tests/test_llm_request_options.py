# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import io
import json
from pathlib import Path

from eeg_harness.agent import llm


def test_reasoning_effort_is_opt_in_on_wire(monkeypatch):
    monkeypatch.setattr(llm, "_candidate_config_files", lambda: [])
    monkeypatch.setenv("EEG_LLM_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("EEG_LLM_MODEL", "fixture")
    monkeypatch.delenv("EEG_LLM_REASONING_EFFORT", raising=False)
    bodies = []

    def receive(request, timeout):
        bodies.append(json.loads(request.data))
        return io.BytesIO(b'{"choices":[{"message":{}}]}')

    monkeypatch.setattr(llm.urllib.request, "urlopen", receive)
    llm.chat([])
    monkeypatch.setenv("EEG_LLM_REASONING_EFFORT", "none")
    llm.chat([])
    assert "reasoning_effort" not in bodies[0]
    assert bodies[1] == {**bodies[0], "reasoning_effort": "none"}


def test_model_proposal_omits_baseline_context_and_keeps_guardrail(monkeypatch):
    import pytest
    from eeg_harness.agent import model_proposal

    sent = []

    def fake_chat(messages, tools=None, tool_choice=None, max_tokens=None):
        sent.append({"messages": messages, "tools": tools, "max_tokens": max_tokens})
        return {
            "tool_calls": [{
                "function": {
                    "name": "propose_fork_patch",
                    "arguments": json.dumps({"n_components": 0.95, "reference_stage": None}),
                }
            }]
        }

    monkeypatch.setattr(llm, "chat", fake_chat)
    ctx = {"active_job": {"job_id": "JOB-1", "ica_components": 3, "reference_stage": "pre_ica"}}
    patch = model_proposal.proposal(ctx, "ICA 累计方差达到 95%")
    assert patch == {"ica": {"n_components": 0.95}}
    user_payload = json.loads(sent[0]["messages"][1]["content"])
    assert set(user_payload) == {"request"}
    assert "pre_ica" not in sent[0]["messages"][1]["content"]

    def bad_chat(messages, tools=None, tool_choice=None, max_tokens=None):
        return {
            "tool_calls": [{
                "function": {
                    "name": "propose_fork_patch",
                    "arguments": json.dumps({"n_components": 0.95, "reference_stage": "pre_ica"}),
                }
            }]
        }

    monkeypatch.setattr(llm, "chat", bad_chat)
    with pytest.raises(ValueError, match="参考设置与请求不一致"):
        model_proposal.proposal(ctx, "ICA 累计方差达到 95%")


def test_initial_planning_projection_all_four_gui_entrypoints(tmp_path: Path, monkeypatch):
    """Initial planning + 4 GUI entrypoints: strict projection, retries, error echoes, and custom markers."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import os
    from pathlib import Path
    import threading

    from eeg_harness.core.store import JobStore
    from tests.test_intent_and_plugins import _make_epochs_job

    raw_bytes_log: list[bytes] = []
    scenario = {"mode": "normal_plan", "calls": 0}

    markers = [
        "李明",
        "FakePatientX",
        r"D:\fake_clinic\MRN_998123\visit01.edf",
        "MRN-998123",
        "CustomClinicNote_Vertigo",
        "Cond_Custom_PatientX",
        "ChCustom_Ward9",
        "998123",
    ]

    class PlanMockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length)
            raw_bytes_log.append(raw_bytes)
            scenario["calls"] += 1
            mode = scenario["mode"]
            if mode == "error_echo":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"ECHO FakePatientX MRN-998123 \\u674e\\u660e CustomClinicNote_Vertigo"}')
                return
            if mode == "retry_plan" and scenario["calls"] == 1:
                self.send_response(502)
                self.end_headers()
                self.wfile.write(b'{"error":"RETRY_TOOL_FAIL FakePatientX"}')
                return
            if mode == "parse_endpoint":
                out = json.dumps({"text": json.dumps({
                    "intent": "run_erp_pipeline",
                    "profile": "p300_default",
                    "gates": ["review_ica", "report_final"],
                })}).encode("utf-8")
            elif mode == "followup_kde":
                msg = {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "submit_intent",
                    "arguments": json.dumps({"action_id": "fork_kde", "target_ref": "active", "compute_params": {"aggregator": "kde"}, "view_params": {"channel": "Pz"}}),
                }}]}
                out = json.dumps({"model": "mock-plan", "choices": [{"message": msg}]}).encode("utf-8")
            else:
                plan_args = {
                    "intent": "P300 ERP",
                    "steps": [
                        {"tool": "preprocess", "args": {}},
                        {"tool": "artifact_removal_ica", "args": {}},
                        {"tool": "build_epochs", "args": {}},
                        {"tool": "condition_average", "args": {}},
                        {"tool": "generate_report", "args": {"profile": {"preset": "p300_default"}}},
                    ],
                    "gates": ["review_ica", "report_final"],
                    "missing": [],
                }
                if mode == "retry_plan":
                    msg = {"role": "assistant", "content": json.dumps(plan_args)}
                else:
                    msg = {"role": "assistant", "tool_calls": [{"id": "c_plan", "type": "function", "function": {
                        "name": "submit_plan",
                        "arguments": json.dumps(plan_args),
                    }}]}
                out = json.dumps({"model": "mock-plan", "choices": [{"message": msg}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), PlanMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("EEG_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("EEG_LLM_API_KEY", "sk-plan-secret")
        monkeypatch.setenv("EEG_LLM_MODEL", "mock-plan")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import eeg_harness.desktop.app as app_mod

        store = JobStore(tmp_path / "plan_home")
        _make_epochs_job(store, "JOB-PLAN-ACT", subject_id="S03")
        app_mod.HOME = store.root
        qapp = QApplication.instance() or QApplication([])
        win = app_mod.MainWindow()
        sid = win.workspace.sessions.create("Plan Entry Test")["session_id"]
        win.workspace.sessions.link_run(sid, {"job_id": "JOB-PLAN-ACT", "request": "init", "input_root": ""})
        win.refresh()
        win.select_normal_session(sid)
        win.cur = "JOB-PLAN-ACT"
        win.chat_use_model.setChecked(True)

        dirty_prefix = f"{markers[0]} 病历号 {markers[3]} 路径 {markers[2]} 备注：{markers[4]} {markers[5]} {markers[6]} 样本 {markers[7]}"

        # 1. 快速发起 -> 解析计划 (valid P300 + ICA + report + markers) -> hits HTTP cleanly, preserves review_ica!
        scenario.update(mode="normal_plan", calls=0)
        win.cmd_input.setText(f"{dirty_prefix} 按 P300 流程处理，ICA 暂停让我确认，最后出图和报告")
        win.do_parse()
        assert len(raw_bytes_log) == 1
        assert win._plan_preview is not None and win._plan_preview["source"] == "llm"
        assert "review_ica" in win._plan_preview["plan"].requires_review
        assert any(s.name == "generate_report" for s in win._plan_preview["plan"].steps)

        # Retry case on initial planning (1st call HTTP 502 -> 2nd JSON retry): 2 HTTP calls, 0 marker leaks in retry!
        scenario.update(mode="retry_plan", calls=0)
        win.cmd_input.setText(f"{dirty_prefix} 按 P300 流程处理，ICA 暂停让我确认，最后出图和报告")
        win.do_parse()
        assert len(raw_bytes_log) == 3

        # Error echo on initial planning -> fallback local without leaking error echo into parsed_chips!
        scenario.update(mode="error_echo", calls=0)
        win.cmd_input.setText(f"{dirty_prefix} 按 P300 流程处理")
        win.do_parse()
        assert len(raw_bytes_log) == 5  # primary + retry both hit 500 -> local fallback
        chips_txt = win.parsed_chips.text()
        for mk in markers:
            assert mk not in chips_txt

        # Pure private unprojectable text in do_parse -> 0 outbound HTTP calls!
        before = len(raw_bytes_log)
        win.cmd_input.setText(dirty_prefix)
        win.do_parse()
        assert len(raw_bytes_log) == before

        # 2. 未预览时直接创建任务 (do_create with _plan_preview = None)
        win._plan_preview = None
        monkeypatch.setenv("EEG_HARNESS_LLM_ENDPOINT", f"http://127.0.0.1:{port}/parse")
        scenario.update(mode="parse_endpoint", calls=0)
        win.cmd_input.setText(dirty_prefix)
        win.do_create()  # pure private -> 0 HTTP calls even with EEG_HARNESS_LLM_ENDPOINT set!
        assert len(raw_bytes_log) == before

        win._plan_preview = None
        win.cmd_input.setText(f"{dirty_prefix} 按 P300 流程处理，ICA 暂停让我确认")
        win.do_create()  # valid workflow hits /parse endpoint with safe projection!
        assert len(raw_bytes_log) == before + 1

        # 3. 主对话追问 (Main Chat): valid follow-up reaches mock server safely, pure private -> 0 HTTP
        scenario.update(mode="followup_kde", calls=0)
        win.chat_input.setPlainText(f"{dirty_prefix} 改用 KDE")
        win.chat_send()
        assert len(raw_bytes_log) == before + 2
        before_chat_priv = len(raw_bytes_log)
        win.chat_input.setPlainText(dirty_prefix)
        win.chat_send()
        assert len(raw_bytes_log) == before_chat_priv

        # 4. 工作台侧栏追问 (Workbench Sidebar): valid follow-up reaches mock server safely, pure private -> 0 HTTP
        win.wb_followup_input.setText(f"{dirty_prefix} 改用 KDE")
        win.wb_followup_send.click()
        assert len(raw_bytes_log) == before_chat_priv + 1
        before_wb_priv = len(raw_bytes_log)
        win.wb_followup_input.setText(dirty_prefix)
        win.wb_followup_send.click()
        assert len(raw_bytes_log) == before_wb_priv

        # Verify ALL captured HTTP wire payloads (initial + retry + parse + followups): ZERO marker hits!
        for b in raw_bytes_log:
            raw_txt = b.decode("utf-8")
            decoded_txt = json.dumps(json.loads(raw_txt), ensure_ascii=False)
            for mk in markers:
                assert mk not in raw_txt
                assert mk not in decoded_txt

        # Verify receipts & events.jsonl contain ZERO marker hits
        events_txt = ""
        for ev_path in store.root.glob("jobs/*/events.jsonl"):
            events_txt += ev_path.read_text(encoding="utf-8")
        sess = win.workspace.sessions.get(sid)
        receipts_txt = json.dumps(
            [m for m in sess["messages"] if m.get("role") == "agent"],
            ensure_ascii=False,
        )
        for mk in markers:
            assert mk not in events_txt
            assert mk not in receipts_txt

        win.close()
        qapp.quit()
    finally:
        server.shutdown()
        server.server_close()


