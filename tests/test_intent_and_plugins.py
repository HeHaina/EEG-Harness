# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Day 3 regression: unified Intent compiler, plugin schemas, redaction, and simulated model transport."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import threading

import mne
import numpy as np
import pytest

from eeg_harness.agent import llm
from eeg_harness.agent.intent import (
    Intent,
    IntentError,
    assert_redacted_payload,
    compile_intent,
    detect_target_conflict,
    model_parse_intent,
    parse_text_to_intent,
    project_redacted_context,
)
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.objects import Artifact, Plan, PlanStep, ReviewDecision, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.pipeline.runner import create_job
from eeg_harness.tools.registry import ACTION_CAPABILITIES, project_capabilities, validate_capability_registry
from tests.test_historical_addressing import _make_evoked_job


def _make_epochs_job(
    store: JobStore,
    job_id: str,
    *,
    reviewed: bool = True,
    with_ica: bool = True,
    lowpass_hz: float | None = None,
    parent_ref: dict | None = None,
    subject_id: str = "S03",
) -> Path:
    sfreq = 256.0
    times = np.arange(-0.2, 0.8, 1.0 / sfreq)
    ch_names = ["Fz", "Cz", "Pz"]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    rng = np.random.default_rng(7)
    data = rng.normal(0, 5e-6, size=(8, 3, len(times)))
    events = np.column_stack([np.arange(8) * 300, np.zeros(8, dtype=int), [1, 2] * 4])
    epochs = mne.EpochsArray(data, info.copy(), events=events, event_id={"Target": 1, "NonTarget": 2}, tmin=-0.2, verbose="ERROR")

    steps = [PlanStep(id="s1", name="preprocess")]
    if with_ica:
        steps.extend([PlanStep(id="s2", name="ica_review", gate="review_ica"), PlanStep(id="s3", name="apply_ica")])
    steps.extend([
        PlanStep(id="s4", name="build_epochs", gate="review_epochs"),
        PlanStep(id="s5", name="compute_erp"),
    ])
    parsed = {"conditions": {"Target": ["1"], "NonTarget": ["2"]}}
    if parent_ref:
        parsed["parent_ref"] = parent_ref
    plan = Plan(job_id=job_id, raw_request=f"Epochs {job_id}", intent="erp", steps=steps, parsed=parsed)
    create_job(store, plan)
    work = store.job_dir(job_id) / "work"
    work.mkdir(parents=True, exist_ok=True)
    ep_path = work / "clean-epo.fif"
    epochs.save(ep_path, overwrite=True, verbose="ERROR")

    raw_arr = mne.io.RawArray(rng.normal(0, 5e-6, size=(3, 2560)), info.copy(), verbose="ERROR")
    raw_path = work / "continuous-raw.fif"
    raw_arr.save(raw_path, overwrite=True, verbose="ERROR")

    man = store.load_manifest(job_id)
    raw_meta = {"sfreq": sfreq}
    if lowpass_hz is not None:
        raw_meta["lowpass_hz"] = lowpass_hz
    raw_art = Artifact(f"RAW-{job_id}", "raw", "continuous-raw.fif", sha256_file(raw_path), "preprocess", meta=raw_meta)
    ep_art = Artifact(f"EP-{job_id}", "epochs", "clean-epo.fif", sha256_file(ep_path), "build_epochs", [raw_art.artifact_id])
    man.add(raw_art)
    man.add(ep_art)
    store.save_manifest(man)
    job = store.load_job(job_id)
    job.setdefault("active_artifacts", {})["raw"] = {"id": raw_art.artifact_id, "path": "continuous-raw.fif"}
    job["active_artifacts"]["epochs"] = {"id": ep_art.artifact_id, "path": "clean-epo.fif"}
    store.save_job(job)

    dec = {"conditions": {"Target": ["1"], "NonTarget": ["2"]}}
    store.save_input_manifest(
        job_id,
        {
            "records": [
                {
                    "name": f"{subject_id}_continuous.fif",
                    "path": str(raw_path),
                    "sfreq": sfreq,
                    **({"pre_filtered_h_freq": lowpass_hz} if lowpass_hz is not None else {}),
                }
            ]
        },
    )
    store.save_config(
        job_id,
        {
            "identity": {"subject_id": subject_id},
            "confirmed_intake": dec,
            "filter": {"l_freq": 0.1, **({"h_freq": lowpass_hz} if lowpass_hz is not None else {})},
            "epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
            "erp": {"aggregator": "mean"},
        },
    )
    ri = ReviewDecision("REV-IN", job_id, "review_intake", proposal=dec)
    ri.decide("accept", "user", applied=dec)
    store.save_review(ri)
    if reviewed:
        re_dec = ReviewDecision("REV-EP", job_id, "review_epochs", proposal={"artifact_id": ep_art.artifact_id})
        re_dec.decide("accept", "user", applied={"artifact_id": ep_art.artifact_id})
        store.save_review(re_dec)
        from eeg_harness.control.context import project
        from eeg_harness.control.dispatcher import confirm_version
        confirm_version(store, job_id, project(store, job_id)[0]["refs"])
    return ep_path


def test_plugin_capability_schema_and_validation():
    caps = validate_capability_registry()
    assert len(caps) == 4
    assert {c["plugin_id"] for c in caps} == {"epoch_image", "alpha_wpli", "fork_kde", "fork_lowpass"}
    with pytest.raises(ValueError):
        validate_capability_registry({"a": {"plugin_id": "x", "action_class": "invalid_class"}})
    with pytest.raises(ValueError):
        validate_capability_registry({
            "a": {"plugin_id": "dup", "action_class": "render_only"},
            "b": {"plugin_id": "dup", "action_class": "render_only"},
        })

    # Dynamic reason code projection for averaged-only vs high-bandwidth records
    proj = {c["plugin_id"]: c for c in project_capabilities({"has_epochs": False, "has_erp": True, "has_high_bw_raw": False})}
    assert proj["epoch_image"]["available"] is False
    assert proj["epoch_image"]["reason_code"] == "missing_epochs_averaged_only"
    assert proj["fork_lowpass"]["available"] is False
    assert proj["fork_lowpass"]["reason_code"] == "missing_high_bandwidth_raw"


def test_intent_compiler_four_actions_and_cross_store_lowpass(tmp_path: Path):
    golden_store = JobStore(tmp_path / "golden")
    ws_store = JobStore(tmp_path / "ws")
    ws = WorkspaceService(ws_store)
    sid = ws.sessions.create("Intent Test")["session_id"]

    # 1. Averaged-ERP-only job rejects epoch_image with informative reason
    _make_evoked_job(ws_store, "JOB-EVONLY", peak_uv=3.0)
    with pytest.raises(IntentError) as exc_info:
        compile_intent(
            parse_text_to_intent("看 Pz 的单试次热图"),
            workspace=ws,
            session_id=sid,
            job_id="JOB-EVONLY",
        )
    assert exc_info.value.reason_code == "missing_epochs_averaged_only"

    # 2. Lowpass 30 -> 40 Hz without high-bandwidth raw ancestor fails cleanly
    _make_epochs_job(ws_store, "JOB-LP30-NOANC", lowpass_hz=30.0, with_ica=True, subject_id="S03")
    with pytest.raises(IntentError) as lp_err:
        compile_intent(
            parse_text_to_intent("把低通滤波从 30 Hz 改到 40 Hz"),
            workspace=ws,
            session_id=sid,
            job_id="JOB-LP30-NOANC",
        )
    assert lp_err.value.reason_code == "missing_high_bandwidth_raw"

    # 3. Cross-store lineage: local v3 (30 Hz) -> local v2 -> golden v1 (wideband 256 Hz raw) succeeds & requires ICA refit
    _make_epochs_job(golden_store, "JOB-G-S03", lowpass_hz=None, with_ica=True, subject_id="S03")
    g_ref = {"schema_version": 1, "source_kind": "golden", "store_root": str(golden_store.root), "job_id": "JOB-G-S03"}
    _make_epochs_job(ws_store, "JOB-L-V2", lowpass_hz=30.0, with_ica=True, parent_ref=g_ref, subject_id="S03")
    v2_ref = {"schema_version": 1, "source_kind": "workspace", "store_root": str(ws_store.root), "job_id": "JOB-L-V2"}
    _make_epochs_job(ws_store, "JOB-L-V3", lowpass_hz=30.0, with_ica=True, parent_ref=v2_ref, subject_id="S03")

    res_lp = compile_intent(
        parse_text_to_intent("把低通滤波从 30 Hz 改到 40 Hz"),
        workspace=ws,
        session_id=sid,
        job_id="JOB-L-V3",
        golden_store=golden_store,
    )
    assert res_lp["mode"] == "fork_proposal"
    assert res_lp["patch"] == {"filter": {"l_freq": 0.1, "h_freq": 40.0}}
    assert res_lp["ica_refit_required"] is True

    # 4. epoch_image, alpha_wpli (matrix vs network), fork_kde
    res_img = compile_intent(parse_text_to_intent("看 Pz 的单试次热图"), workspace=ws, session_id=sid, job_id="JOB-L-V3")
    assert res_img["mode"] == "record_action"
    assert res_img["binding"]["action"] == "epoch_image"
    assert res_img["binding"]["view_spec"]["channel"] == "Pz"

    res_wpli_mat = compile_intent(parse_text_to_intent("追加 Alpha wPLI 矩阵"), workspace=ws, session_id=sid, job_id="JOB-L-V3")
    assert res_wpli_mat["mode"] == "record_action"
    assert res_wpli_mat["binding"]["action"] == "alpha_wpli"
    assert res_wpli_mat["binding"]["view_spec"]["display_mode"] == "matrix"

    res_kde = compile_intent(parse_text_to_intent("这张换成 KDE"), workspace=ws, session_id=sid, job_id="JOB-L-V3")
    assert res_kde["mode"] == "fork_proposal"
    assert res_kde["patch"] == {"erp": {"aggregator": "kde"}}


def test_redacted_model_protocol_http_and_fallback(tmp_path: Path, monkeypatch):
    store = JobStore(tmp_path)
    _make_epochs_job(store, "JOB-PRIV-1", lowpass_hz=None, with_ica=True, subject_id="S03")

    redacted, alias_map = project_redacted_context(
        store,
        "JOB-PRIV-1",
        cited_refs=[{"job_id": "JOB-PRIV-1", "store_root": str(store.root), "artifact_id": "EP-JOB-PRIV-1"}],
        default_channel="Pz",
    )
    assert set(alias_map) == {"active", "cited_1"}
    assert_redacted_payload(redacted)

    with pytest.raises(ValueError, match="Privacy redaction violation"):
        assert_redacted_payload({"leak": str(tmp_path / "secret.fif")})
    with pytest.raises(ValueError, match="Privacy redaction violation"):
        assert_redacted_payload({"subject": "S03"})

    # Detect explicit citation vs text conflict
    conflict = detect_target_conflict("请把 S04 换成 KDE", [{"job_id": "JOB-PRIV-1", "subject_id": "S03"}])
    assert conflict is not None and len(conflict["choices"]) == 2

    # Simulated OpenAI HTTP server verifying redacted outbound payload & fallback on HTTP 500
    captured = {"requests": [], "fail": False}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["requests"].append({"headers": dict(self.headers), "body": json.loads(raw)})
            if captured["fail"]:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"INTERNAL_SECRET_TRACE_PATH_DO_NOT_LEAK"}')
                return
            resp = {
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_intent",
                                        "arguments": json.dumps({
                                            "action_id": "fork_kde",
                                            "target_ref": "active",
                                            "compute_params": {"aggregator": "kde"},
                                            "view_params": {"channel": "Pz"},
                                        }),
                                    },
                                }
                            ],
                        }
                    }
                ],
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("EEG_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("EEG_LLM_API_KEY", "sk-test-secret-key-9999")
        monkeypatch.setenv("EEG_LLM_MODEL", "mock-eeg-model")

        # Test via MainWindow chat handle_run_turn with model checkbox ON (must bypass regex short-circuit!)
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import eeg_harness.desktop.app as app_mod
        from eeg_harness.desktop.harness_chat import handle_run_turn

        app_mod.HOME = tmp_path
        qapp = QApplication.instance() or QApplication([])
        win = app_mod.MainWindow()
        sid = win.workspace.sessions.create("Model Turn")["session_id"]
        win.workspace.sessions.link_run(sid, {"job_id": "JOB-PRIV-1", "request": "init", "input_root": ""})
        win.refresh()
        win.select_normal_session(sid)
        win.cur = "JOB-PRIV-1"
        win.chat_use_model.setChecked(True)

        assert handle_run_turn(win, sid, "这张换成 KDE") is True
        assert len(captured["requests"]) == 1  # Model path WAS hit despite matching local regex!
        outbound = captured["requests"][0]["body"]
        assert_redacted_payload(outbound)
        assert "sk-test-secret-key-9999" not in json.dumps(outbound)

        # Now force HTTP 500 -> safe fallback without leaking server secret body!
        captured["fail"] = True
        assert handle_run_turn(win, sid, "看 Pz 的单试次热图") is True
        msgs = win.workspace.sessions.get(sid)["messages"]
        last_agent = next(m for m in reversed(msgs) if m["role"] == "agent")
        assert "INTERNAL_SECRET_TRACE_PATH_DO_NOT_LEAK" not in last_agent.get("text", "")
        assert "回退至本地规则" in last_agent.get("text", "")
        assert last_agent.get("kind") == "record_action"

        win.close()
        qapp.quit()
    finally:
        server.shutdown()
        server.server_close()


def test_p0_privacy_projection_both_gui_entrypoints(tmp_path: Path, monkeypatch):
    """4 fictional markers must have 0 hits in raw HTTP bytes, JSON strings, receipts, and shareable logs."""
    store = JobStore(tmp_path / "home")
    _make_epochs_job(store, "JOB-PRIV-KDE", lowpass_hz=None, with_ica=True, subject_id="S03")
    raw_bytes_log: list[bytes] = []
    scenario = {"step": 0, "action": "fork_kde"}

    class CapturingHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length)
            raw_bytes_log.append(raw_bytes)
            scenario["step"] += 1
            step = scenario["step"]
            if scenario["action"] == "error_echo":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"ECHO FakePatientX MRN_998123 \\u4e2d\\u6587"}')
                return
            if step % 2 == 1:
                # 1st attempt: wrong tool name / invalid schema triggers single correction call
                msg_payload = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "wrong_tool", "arguments": "{}"},
                        }
                    ],
                }
            else:
                args = (
                    {"action_id": "fork_kde", "target_ref": "active", "compute_params": {"aggregator": "kde"}, "view_params": {"channel": "Pz"}}
                    if scenario["action"] == "fork_kde"
                    else {"action_id": "fork_lowpass", "target_ref": "active", "compute_params": {"h_freq": 40.0}, "view_params": {"channel": "Pz"}}
                )
                msg_payload = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_ok",
                            "type": "function",
                            "function": {"name": "submit_intent", "arguments": json.dumps(args)},
                        }
                    ],
                }
            out = json.dumps({"model": "mock-privacy", "choices": [{"message": msg_payload}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format, *args):
            return

    markers = [
        r"D:\fake_clinic\MRN_998123\visit01.edf",
        "FakePatientX",
        "MRN-998123",
        "CustomClinicNote_Vertigo",
    ]
    server = HTTPServer(("127.0.0.1", 0), CapturingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("EEG_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("EEG_LLM_API_KEY", "sk-fictional-secret-777")
        monkeypatch.setenv("EEG_LLM_MODEL", "mock-eeg-model")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import eeg_harness.desktop.app as app_mod

        app_mod.HOME = store.root
        qapp = QApplication.instance() or QApplication([])
        win = app_mod.MainWindow()
        sid = win.workspace.sessions.create("Privacy Test")["session_id"]
        win.workspace.sessions.link_run(sid, {"job_id": "JOB-PRIV-KDE", "request": "init", "input_root": ""})
        win.refresh()
        win.select_normal_session(sid)
        win.cur = "JOB-PRIV-KDE"
        win.chat_use_model.setChecked(True)

        # Entrypoint 1: Main chat (first call -> bad tool correction -> valid fork_kde)
        scenario["action"] = "fork_kde"
        scenario["step"] = 0
        chat_text = f"{markers[0]} {markers[1]} {markers[2]} {markers[3]} 刚才那张 Pz 的，改用核密度再看看"
        win.chat_input.setPlainText(chat_text)
        win.chat_send()
        assert len(raw_bytes_log) == 2

        # Entrypoint 2: Workbench sidebar (first call -> bad tool correction -> valid fork_lowpass)
        scenario["action"] = "fork_lowpass"
        scenario["step"] = 0
        wb_text = f"{markers[1]} {markers[2]} 备注：{markers[3]} 路径 {markers[0]} 把低通放宽到 40"
        win.wb_followup_input.setText(wb_text)
        win.wb_followup_send.click()
        assert len(raw_bytes_log) == 4

        # Error echo case from workbench sidebar
        scenario["action"] = "error_echo"
        win.wb_followup_input.setText("把低通放宽到 40")
        win.wb_followup_send.click()
        assert len(raw_bytes_log) == 5

        # Assert 0 hits of ALL 4 markers in serialized bytes AND decoded JSON strings + proposals/events
        for b in raw_bytes_log:
            raw_txt = b.decode("utf-8")
            decoded_txt = json.dumps(json.loads(raw_txt), ensure_ascii=False)
            for mk in markers:
                assert mk not in raw_txt
                assert mk not in decoded_txt

        # Check persisted proposals & shareable events contain 0 hits of fictional markers
        sess = win.workspace.sessions.get(sid)
        proposals = [m.get("proposal") for m in sess["messages"] if m.get("kind") == "patch_proposal"]
        assert len(proposals) >= 2
        assert proposals[0]["patch"] == {"erp": {"aggregator": "kde"}}
        assert proposals[1]["patch"] == {"filter": {"l_freq": 0.1, "h_freq": 40.0}}
        agent_replies = "\n".join(str(m.get("text") or "") for m in sess["messages"] if m.get("role") == "agent")
        assert "ECHO" not in agent_replies and "MRN_998123" not in agent_replies
        shareable = json.dumps(proposals, ensure_ascii=False) + "\n".join(
            (store.job_dir("JOB-PRIV-KDE") / "events.jsonl").read_text(encoding="utf-8")
            if (store.job_dir("JOB-PRIV-KDE") / "events.jsonl").is_file() else ""
        )
        for mk in markers:
            assert mk not in shareable

        # Pure private unprojectable sentence must stay local (0 outbound HTTP calls)
        before_cnt = len(raw_bytes_log)
        win.chat_input.setPlainText(f"{markers[1]} {markers[2]} {markers[3]}")
        win.chat_send()
        assert len(raw_bytes_log) == before_cnt

        win.close()
        qapp.quit()
    finally:
        server.shutdown()
        server.server_close()


def test_p0_unknown_target_ref_stops_and_respects_citation(tmp_path: Path):
    """Unknown/empty/invented target_ref must stop (0 jobs created, canvas untouched), never fall back to active."""
    store = JobStore(tmp_path / "ws")
    s01_store = JobStore(tmp_path / "other_store")
    ws = WorkspaceService(store)
    sid = ws.sessions.create("Target Ref Test")["session_id"]
    _make_epochs_job(s01_store, "JOB-S01-REF", subject_id="S01")
    _make_epochs_job(store, "JOB-S04-ACT", subject_id="S04")
    _make_epochs_job(store, "JOB-S03-ORIG", subject_id="S03")

    alias_map = {
        "active": {"job_id": "JOB-S04-ACT", "store_root": str(store.root.resolve()), "subject_id": "S04"},
        "cited_1": {"job_id": "JOB-S01-REF", "store_root": str(s01_store.root.resolve()), "artifact_id": "EP-JOB-S01-REF", "subject_id": "S01"},
    }

    # Case 1: Viewing S04 with explicit citation to S01 -> resolves ONLY to S01 across stores
    res_s01 = compile_intent(
        Intent("fork_kde", target_ref="cited_1", view_params={"channel": "Pz"}),
        workspace=ws,
        session_id=sid,
        job_id="JOB-S04-ACT",
        target_store=store,
        alias_map=alias_map,
    )
    assert res_s01["base"] == "JOB-S01-REF"
    assert res_s01["subject_id"] == "S01"

    # Case 2: Model returns invented target_ref -> must NOT fall back to active (S04)
    redacted, _ = project_redacted_context(store, "JOB-S04-ACT", default_channel="Pz")

    def fake_invented_caller(*_args, **_kwargs):
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_inv",
                    "type": "function",
                    "function": {
                        "name": "submit_intent",
                        "arguments": json.dumps({"action_id": "fork_kde", "target_ref": "invented", "view_params": {"channel": "Pz"}}),
                    },
                }
            ],
        }

    jobs_before = {j["job_id"] for j in store.list_jobs()}
    with pytest.raises((IntentError, llm.LLMError)):
        model_parse_intent("改用核密度", redacted, model_caller=fake_invented_caller)
    assert {j["job_id"] for j in store.list_jobs()} == jobs_before

    # Case 4: Direct compile_intent with unknown alias must raise invalid_target_ref
    with pytest.raises(IntentError) as exc:
        compile_intent(
            Intent("fork_kde", target_ref="invented", view_params={"channel": "Pz"}),
            workspace=ws,
            session_id=sid,
            job_id="JOB-S04-ACT",
            target_store=store,
            alias_map=alias_map,
        )
    assert exc.value.reason_code == "invalid_target_ref"

    # Case 3: Ask while viewing S03, immediately flip active window to S04 -> bound strictly to S03
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import eeg_harness.desktop.app as app_mod
    from eeg_harness.desktop.harness_chat import handle_run_turn

    app_mod.HOME = store.root
    qapp = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow()
    win.workspace.sessions.link_run(sid, {"job_id": "JOB-S03-ORIG", "request": "s03", "input_root": ""})
    win.workspace.sessions.link_run(sid, {"job_id": "JOB-S04-ACT", "request": "s04", "input_root": ""})
    win.refresh()
    win.select_normal_session(sid)
    win.cur = "JOB-S03-ORIG"
    assert handle_run_turn(win, sid, "这张换成 KDE") is True
    win.cur = "JOB-S04-ACT"
    prop = next(m["proposal"] for m in reversed(win.workspace.sessions.get(sid)["messages"]) if m.get("kind") == "patch_proposal")
    assert prop["base_job_id"] == "JOB-S03-ORIG"
    win.close()
    qapp.quit()


def test_negation_constraints_and_mixed_instructions(tmp_path: Path, monkeypatch):
    """Negations, read-only existing-view, proposal-only, EN Don't, fallbacks & semantic numbers."""
    store = JobStore(tmp_path / "neg_home")
    _make_epochs_job(store, "JOB-NEG-NONE", lowpass_hz=None, with_ica=True, subject_id="S03")
    _make_epochs_job(store, "JOB-NEG-CONN", lowpass_hz=None, with_ica=True, subject_id="S03")
    # Attach an existing connectivity artifact onto JOB-NEG-CONN
    conn_file = store.job_dir("JOB-NEG-CONN") / "work" / "alpha-wpli.json"
    conn_file.parent.mkdir(parents=True, exist_ok=True)
    conn_file.write_text(json.dumps({"band": "alpha", "method": "wpli"}), encoding="utf-8")
    man = store.load_manifest("JOB-NEG-CONN")
    conn_art = Artifact(
        artifact_id="ART-CONN-1",
        kind="connectivity",
        path="alpha-wpli.json",
        sha256=sha256_file(conn_file),
        step="alpha_wpli",
        meta={"band": "alpha", "method": "wpli"},
    )
    man.add(conn_art)
    store.save_manifest(man)
    job_conn = store.load_job("JOB-NEG-CONN")
    job_conn.setdefault("active_artifacts", {})["connectivity"] = {"id": "ART-CONN-1", "path": "alpha-wpli.json"}
    store.save_job(job_conn)

    reqs: list[dict] = []
    mode = {"kind": "normal_wpli"}

    class NegMockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            reqs.append(json.loads(raw))
            k = mode["kind"]
            if k == "http_500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"MOCK_TIMEOUT_OR_FAIL"}')
                return
            if k == "invalid_tool":
                msg = {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bad_tool", "arguments": "{}"}}]}
            elif k == "force_wpli":
                msg = {"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit_intent", "arguments": json.dumps({"action_id": "alpha_wpli", "target_ref": "active", "view_params": {"channel": "Pz"}})}}]}
            elif k == "force_kde":
                msg = {"role": "assistant", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "submit_intent", "arguments": json.dumps({"action_id": "fork_kde", "target_ref": "active", "compute_params": {"aggregator": "kde"}, "view_params": {"channel": "Pz"}})}}]}
            else:
                msg = {"role": "assistant", "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "submit_intent", "arguments": json.dumps({"action_id": "alpha_wpli", "target_ref": "active", "view_params": {"channel": "Pz"}})}}]}
            out = json.dumps({"model": "mock-neg", "choices": [{"message": msg}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), NegMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("EEG_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("EEG_LLM_API_KEY", "sk-neg-test")
        monkeypatch.setenv("EEG_LLM_MODEL", "mock-neg")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import eeg_harness.desktop.app as app_mod
        from eeg_harness.desktop.harness_chat import handle_run_turn

        app_mod.HOME = store.root
        qapp = QApplication.instance() or QApplication([])
        win = app_mod.MainWindow()
        win.chat_use_model.setChecked(True)

        # Row 1: Positive "追加 Alpha wPLI" -> enters alpha_wpli action binding with model call evidence
        s1 = win.workspace.sessions.create("Row1")["session_id"]
        win.workspace.sessions.link_run(s1, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s1); win.cur = "JOB-NEG-NONE"
        mode["kind"] = "force_wpli"
        before_reqs = len(reqs)
        assert handle_run_turn(win, s1, "追加 Alpha wPLI") is True
        assert len(reqs) == before_reqs + 1
        msgs1 = win.workspace.sessions.get(s1)["messages"]
        assert any(m.get("kind") == "record_action" and (m.get("action_binding") or {}).get("action") == "alpha_wpli" for m in msgs1)

        # Row 2a: "不要追加 Alpha wPLI，只看已有结果" (no existing connectivity; model still returns alpha_wpli)
        s2a = win.workspace.sessions.create("Row2a")["session_id"]
        win.workspace.sessions.link_run(s2a, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s2a); win.cur = "JOB-NEG-NONE"
        jobs_before = len(store.list_jobs())
        mode["kind"] = "force_wpli"
        assert handle_run_turn(win, s2a, "不要追加 Alpha wPLI，只看已有结果") is True
        # Outbound projection MUST keep negation cue!
        assert any(w in json.dumps(reqs[-1], ensure_ascii=False) for w in ("不要", "只看", "已有"))
        msgs2a = win.workspace.sessions.get(s2a)["messages"]
        assert not any((m.get("action_binding") or {}).get("action") == "alpha_wpli" for m in msgs2a)
        assert not any(m.get("kind") == "patch_proposal" for m in msgs2a)
        assert len(store.list_jobs()) == jobs_before
        assert any("尚无" in str(m.get("text") or "") or "没有" in str(m.get("text") or "") for m in msgs2a if m["role"] == "agent")

        # Row 2b: Same negated request when existing connectivity artifact exists -> opens read-only view, 0 compute
        s2b = win.workspace.sessions.create("Row2b")["session_id"]
        win.workspace.sessions.link_run(s2b, {"job_id": "JOB-NEG-CONN", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s2b); win.cur = "JOB-NEG-CONN"
        assert handle_run_turn(win, s2b, "不要追加 Alpha wPLI，只看已有结果") is True
        msgs2b = win.workspace.sessions.get(s2b)["messages"]
        assert not any((m.get("action_binding") or {}).get("action") == "alpha_wpli" for m in msgs2b)
        assert not any(m.get("kind") == "patch_proposal" for m in msgs2b)
        assert len(store.list_jobs()) == jobs_before
        assert any(
            (m.get("action_binding") or {}).get("action") == "existing_result"
            or (m.get("target_spec") or {}).get("artifact_id") == "ART-CONN-1"
            for m in msgs2b
        )

        # Row 3: "不要改成 KDE，只看 Pz" while model forces fork_kde -> 0 KDE proposals/forks, read-only Pz reachable!
        s3 = win.workspace.sessions.create("Row3")["session_id"]
        win.workspace.sessions.link_run(s3, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s3); win.cur = "JOB-NEG-NONE"
        mode["kind"] = "force_kde"
        assert handle_run_turn(win, s3, "不要改成 KDE，只看 Pz") is True
        msgs3 = win.workspace.sessions.get(s3)["messages"]
        assert not any(m.get("kind") == "patch_proposal" for m in msgs3)
        assert len(store.list_jobs()) == jobs_before
        assert any(
            (m.get("action_binding") or {}).get("view_spec", {}).get("channel") == "Pz"
            and (m.get("action_binding") or {}).get("action") in {"epoch_image", "existing_result"}
            for m in msgs3
        )

        # Row 4: "先给我 KDE 的方案，别执行" -> shows pending proposal, 0 jobs/forks created
        s4 = win.workspace.sessions.create("Row4")["session_id"]
        win.workspace.sessions.link_run(s4, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s4); win.cur = "JOB-NEG-NONE"
        mode["kind"] = "force_kde"
        assert handle_run_turn(win, s4, "先给我 KDE 的方案，别执行") is True
        msgs4 = win.workspace.sessions.get(s4)["messages"]
        props4 = [m["proposal"] for m in msgs4 if m.get("kind") == "patch_proposal"]
        assert len(props4) == 1 and props4[0]["status"] == "pending" and props4[0]["patch"] == {"erp": {"aggregator": "kde"}}
        assert len(store.list_jobs()) == jobs_before

        # Row 5: "Don’t recompute; just show the existing Pz result." -> 0 proposals/forks/compute, existing Pz view!
        s5 = win.workspace.sessions.create("Row5")["session_id"]
        win.workspace.sessions.link_run(s5, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
        win.refresh(); win.select_normal_session(s5); win.cur = "JOB-NEG-NONE"
        mode["kind"] = "force_kde"
        assert handle_run_turn(win, s5, "Don\u2019t recompute; just show the existing Pz result.") is True
        msgs5 = win.workspace.sessions.get(s5)["messages"]
        assert not any(m.get("kind") == "patch_proposal" for m in msgs5)
        assert not any((m.get("action_binding") or {}).get("action") == "alpha_wpli" for m in msgs5)
        assert len(store.list_jobs()) == jobs_before
        assert any(
            (m.get("action_binding") or {}).get("view_spec", {}).get("channel") == "Pz"
            for m in msgs5
        )

        # Row 6: Fallback on HTTP 500 + invalid tool for negated requests -> 0 forbidden, notes fallback
        for bad_mode in ("http_500", "invalid_tool"):
            mode["kind"] = bad_mode
            s6 = win.workspace.sessions.create(f"Row6-{bad_mode}")["session_id"]
            win.workspace.sessions.link_run(s6, {"job_id": "JOB-NEG-NONE", "request": "init", "input_root": ""})
            win.refresh(); win.select_normal_session(s6); win.cur = "JOB-NEG-NONE"
            assert handle_run_turn(win, s6, "不要改成 KDE，只看 Pz") is True
            msgs6 = win.workspace.sessions.get(s6)["messages"]
            assert not any(m.get("kind") == "patch_proposal" for m in msgs6)
            assert len(store.list_jobs()) == jobs_before
            agent_txt = "\n".join(str(m.get("text") or "") for m in msgs6 if m["role"] == "agent")
            assert ("回退" in agent_txt or "降级" in agent_txt or "澄清" in agent_txt)

        # Semantic number rules check: "样本 123 看 Pz 热图" drops 123; "40 Hz" and "15 个成分" stay!
        from eeg_harness.agent.intent import project_user_request, project_plan_request

        p_sample = project_user_request("样本 123 看 Pz 热图", {"default_channel": "Pz"})
        assert "123" not in p_sample and "Pz" in p_sample
        p_lp = project_user_request("低通改到 40 Hz", {"default_channel": "Pz"})
        assert "40" in p_lp
        p_ica = project_plan_request("ICA 保留 15 个成分", )
        assert "15" in p_ica and "123" not in project_plan_request("样本 123 按 P300 流程处理")

        win.close()
        qapp.quit()
    finally:
        server.shutdown()
        server.server_close()


def test_custom_metadata_aliasing_and_strict_frozen_resolution(tmp_path: Path, monkeypatch):
    """Custom conditions & non-standard channels must be aliased locally and never leaked or defaulted."""
    from eeg_harness.agent.intent import project_user_request
    from eeg_harness.application.derive import fork_run_with_patch

    store = JobStore(tmp_path / "meta_home")
    sfreq = 256.0
    times = np.arange(-0.2, 0.8, 1.0 / sfreq)
    ch_names = ["Fz", "Pz", "ChCustom_FakePatX", "Ward9_Aux"]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    data = np.random.default_rng(3).normal(0, 5e-6, size=(6, 4, len(times)))
    events = np.column_stack([np.arange(6) * 300, np.zeros(6, dtype=int), [1, 2] * 3])
    epochs = mne.EpochsArray(data, info, events=events, event_id={"Cond_FakePatX_Odd": 1, "Cond_MRN998123_Std": 2}, tmin=-0.2, verbose="ERROR")
    plan = Plan(
        job_id="JOB-META-1",
        raw_request="meta test",
        intent="erp",
        steps=[PlanStep(id="s1", name="build_epochs", gate="review_epochs"), PlanStep(id="s2", name="compute_erp")],
        parsed={"conditions": {"Cond_FakePatX_Odd": ["1"], "Cond_MRN998123_Std": ["2"]}},
    )
    create_job(store, plan)
    ep_file = store.job_dir("JOB-META-1") / "work" / "epochs-epo.fif"
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(ep_file, overwrite=True, verbose="ERROR")
    man = store.load_manifest("JOB-META-1")
    ep_art = Artifact(artifact_id="EP-META-1", kind="epochs", path="epochs-epo.fif", sha256=sha256_file(ep_file), step="build_epochs")
    man.add(ep_art)
    store.save_manifest(man)
    job_meta = store.load_job("JOB-META-1")
    job_meta.setdefault("active_artifacts", {})["epochs"] = {"id": "EP-META-1", "path": "epochs-epo.fif"}
    store.save_job(job_meta)
    store.save_config("JOB-META-1", {
        "confirmed_intake": {"conditions": {"Cond_FakePatX_Odd": ["1"], "Cond_MRN998123_Std": ["2"]}},
        "erp": {"aggregator": "mean"},
    })
    rev_ep = ReviewDecision("REV-EP", "JOB-META-1", "review_epochs", proposal={})
    rev_ep.decide("accept", "user", applied={})
    store.save_review(rev_ep)

    redacted, alias_map = project_redacted_context(store, "JOB-META-1", default_channel="ChCustom_FakePatX")
    assert set(alias_map) == {"active"}
    red_txt = json.dumps(redacted, ensure_ascii=False)
    for secret in ("Cond_FakePatX_Odd", "Cond_MRN998123_Std", "ChCustom_FakePatX", "Ward9_Aux"):
        assert secret not in red_txt
    assert "condition_1" in redacted["conditions"]
    assert "channel_1" in redacted["available_channels"]

    # User mentioning real custom channel -> projected safely as alias
    proj = project_user_request("看 ChCustom_FakePatX 的单试次热图", redacted, alias_map=alias_map)
    assert "ChCustom_FakePatX" not in proj and "channel_1" in proj

    # Model returning channel_1 resolves locally back to ChCustom_FakePatX on frozen object
    ws = WorkspaceService(store)
    sid = ws.sessions.create("Meta")["session_id"]
    compiled = compile_intent(
        Intent("epoch_image", target_ref="active", view_params={"channel": "channel_1"}),
        workspace=ws,
        session_id=sid,
        job_id="JOB-META-1",
        alias_map=alias_map,
    )
    assert compiled["binding"]["params"]["channel"] == "ChCustom_FakePatX"

    # Model returning unknown channel_99 must fail, never default to Pz or first channel
    with pytest.raises(IntentError) as exc:
        compile_intent(
            Intent("epoch_image", target_ref="active", view_params={"channel": "channel_99"}),
            workspace=ws,
            session_id=sid,
            job_id="JOB-META-1",
            alias_map=alias_map,
        )
    assert exc.value.reason_code == "invalid_target_ref"
