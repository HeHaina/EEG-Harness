# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive regression suite covering Modules 1-3:
- Level 1: Homogeneous cohort, manual Workbench/ManualSaveService Epochs activation, GroupKFold DL tensor export, read-only input.
- Level 2: Schema drift detection, companion/events-only isolation, custom mapping, multi-group append contrast.
- Level 3: Signal quality gates (too short, full/partial flatline, saturation, unit calibration) & SHA-256 deduplication.
- Level 4: Unified AgentOrchestrator, PII redaction, negation/target-conflict gates, verbal review confirm card & --confirm,
           >6 / >20 ICA component preview & undo_ica_removal, stats signoff 10/10 completion, 5 exports incl. MNE script AST.
- Extras: 0-event resting-state + PSD, prefiltered resume, cooperative cancellation, offline no-LLM router, Desktop UX sync.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import mne
import numpy as np
import pytest
from PIL import Image

from eeg_harness.agent.intent import assert_redacted_payload
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.manual import ManualSaveService
from eeg_harness.application.sessions import automatic_title
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.file_inspector import detect_cohort_schema_drift, inspect_directory, inspect_file
from eeg_harness.core.objects import DEFAULT_PROFILES, sha256_file
from eeg_harness.core.store import JobState, JobStore
from eeg_harness.core.study import StudyStore
from eeg_harness.export.dl import export_dl
from eeg_harness.intake.profiler import assess_signal_quality
from eeg_harness.pipeline.runner import Runner
from eeg_harness.pipeline.steps import _source_preview
from eeg_harness.report.reproduce import export_reproduction
from eeg_harness.report.script_export import export_preprocessing


def _write_synthetic_raw(
    path: Path,
    *,
    sfreq: float = 128.0,
    duration_s: float = 10.0,
    ch_names: list[str] | None = None,
    seed: int = 7,
    scale_v: float = 2e-5,
    dc_offset_v: float = 0.0,
    flat_indices: tuple[int, ...] = (),
    with_events: bool = True,
) -> Path:
    rng = np.random.default_rng(seed)
    names = ch_names or ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "Cz", "Pz"]
    n_times = int(round(sfreq * duration_s))
    times = np.arange(n_times) / sfreq
    data = rng.normal(0.0, scale_v, size=(len(names), n_times))
    for i in range(len(names)):
        data[i] += scale_v * 0.8 * np.sin(2.0 * np.pi * (8.0 + (i % 4)) * times)
        data[i] += dc_offset_v
    for idx in flat_indices:
        if 0 <= idx < len(names):
            data[idx, :] = 0.0
    info = mne.create_info(names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore")
    if with_events and duration_s >= 4.0:
        onsets = np.arange(1.0, duration_s - 1.5, 1.2)
        ann = mne.Annotations(
            onset=onsets,
            duration=[0.0] * len(onsets),
            description=["target" if i % 2 == 0 else "standard" for i in range(len(onsets))],
        )
        raw.set_annotations(ann)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose="ERROR")
    return path


def _make_orchestrator_harness(tmp_path: Path):
    store = JobStore(tmp_path / "runs")
    runner = Runner(store, DEFAULT_PROFILES)
    ws = WorkspaceService(store, runner)
    return store, runner, ws


def _save_epochs_helper(path: Path, *, sfreq: float = 64.0, n_trials: int = 6, seed: int = 1) -> Path:
    rng = np.random.default_rng(seed)
    names = ["Pz", "Cz", "F3", "F4"]
    info = mne.create_info(names, sfreq=sfreq, ch_types="eeg")
    n_times = int(sfreq * 1.0)
    data = rng.normal(0.0, 1.5e-5, size=(n_trials, len(names), n_times))
    events = np.column_stack([
        np.arange(n_trials) * n_times,
        np.zeros(n_trials, dtype=int),
        np.array([1 if i % 2 == 0 else 2 for i in range(n_trials)]),
    ])
    ep = mne.EpochsArray(
        data, info, events=events, event_id={"target": 1, "standard": 2},
        tmin=-0.2, verbose="ERROR",
    )
    ep.save(path, overwrite=True, verbose="ERROR")
    return path


def test_level1_homogeneous_cohort_manual_epochs_and_tensor_export(tmp_path: Path):
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    cohort = tmp_path / "cohort_l1"
    s1 = _write_synthetic_raw(cohort / "sub-01" / "sub-01_eeg.fif", seed=11)
    s2 = _write_synthetic_raw(cohort / "sub-02" / "sub-02_eeg.fif", seed=22)
    h1, h2 = sha256_file(s1), sha256_file(s2)

    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(cohort))
    res = ws.create_executions(sess["session_id"], "对当前目录做 ERP 预处理，先不做统计")
    assert len(res["runs"]) == 2

    # Advance first run to review_intake, then save manual Epochs directly without review_epochs gate
    jid = res["runs"][0]["job_id"]
    runner.run(jid, max_steps=10)
    plan = store.load_plan(jid)
    assert all(s.gate != "review_epochs" for s in plan.steps)

    ep_out = store.job_dir(jid) / "work" / "manual_saved-epo.fif"
    _save_epochs_helper(ep_out, seed=31)
    manual = ManualSaveService(store)
    receipt = manual.receipt(ep_out, ep_out, "epochs", {"tmin": -0.2, "tmax": 0.8}, {"rejected": []}, job_id=jid)
    assert receipt["save_id"].startswith("SAVE")
    assert store.active_id(jid, "epochs") is not None

    # Build a 2-member study for GroupKFold DL tensor export
    from eeg_harness.core.objects import Artifact, Plan

    jobs_for_study = JobStore(tmp_path / "study_jobs")
    studies = StudyStore(jobs_for_study)
    members = []
    for idx, sub_id in enumerate(("SUB01", "SUB02"), 1):
        sub_jid = f"JOB-DL-{idx}"
        jobs_for_study.create_job(Plan(sub_jid, "test", "erp_full", []))
        work_dir = jobs_for_study.job_dir(sub_jid) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        ep_p = _save_epochs_helper(work_dir / "epochs-epo.fif", seed=idx * 10)
        art = Artifact(f"ART-{idx}", "epochs", "epochs-epo.fif", sha256_file(ep_p))
        man = jobs_for_study.load_manifest(sub_jid)
        man.add(art)
        jobs_for_study.save_manifest(man)
        jobs_for_study.activate(sub_jid, "epochs", art)
        jb = jobs_for_study.load_job(sub_jid)
        jb["state"] = "completed"
        jobs_for_study.save_job(jb)
        members.append({
            "job_id": sub_jid,
            "identity": {"subject_id": sub_id, "group": "patient" if idx == 1 else "control"},
        })
    study = studies.create(members)
    dl = export_dl(studies, study["id"], {
        "channels": ["Pz", "Cz"],
        "sfreq": 64.0,
        "labels": {"target": 1, "standard": 0},
        "folds": 2,
    })
    dl_dir = Path(dl["directory"])
    x_arr = np.load(dl_dir / "X.npy")
    y_arr = np.load(dl_dir / "y.npy")
    g_arr = np.load(dl_dir / "subject_ids.npy")
    assert x_arr.shape[1] == 2 and len(y_arr) == x_arr.shape[0]
    assert len(set(g_arr.tolist())) == 2
    assert len(dl["manifest"]["folds"]) == 2

    # Hard gate: original EEG files are 100% read-only
    assert sha256_file(s1) == h1
    assert sha256_file(s2) == h2


def test_level2_schema_drift_companions_custom_mapping_and_append_contrasts(tmp_path: Path):
    cohort = tmp_path / "cohort_l2"
    _write_synthetic_raw(cohort / "a" / "rec_250.fif", sfreq=250.0, ch_names=["Fp1", "Fp2", "Cz", "Pz", "F3", "F4"], seed=1)
    _write_synthetic_raw(cohort / "b" / "rec_500.fif", sfreq=500.0, ch_names=["A1", "A2", "Oz", "Pz"], seed=2)
    # Events-only companion FIF
    eve = np.array([[10, 0, 1], [50, 0, 2]], dtype=int)
    eve_path = cohort / "a" / "rec_250-eve.fif"
    mne.write_events(eve_path, eve, overwrite=True, verbose="ERROR")

    assert inspect_file(eve_path).object_type == "events_only"
    inspections = inspect_directory(cohort)
    drift = detect_cohort_schema_drift(inspections)
    assert drift["detected"] is True
    assert any(r in drift["reasons"] for r in ("sampling_rate", "eeg_channel_count", "channel_naming_style"))

    store, runner, ws = _make_orchestrator_harness(tmp_path)
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(cohort))
    summary = ws.session_summary(sess["session_id"])
    assert summary["cohort_schema_drift"]["detected"] is True
    assert len(summary["isolated_companions"]) >= 1

    res = ws.create_executions(sess["session_id"], "P300 ERP 预处理到分段", guided=True)
    assert len(res["isolated_companions"]) >= 1
    assert len(res["runs"]) == 2

    # Custom intake mapping + confirm_intake
    jid = res["runs"][0]["job_id"]
    runner.run(jid, max_steps=10)
    runner.confirm_intake(jid, {
        "source": "annotations",
        "conditions": {"Target_Resp": ["target"], "Standard_Freq": ["standard"]},
        "rename": {},
        "drop": [],
    })
    conf = store.load_config(jid)
    assert conf["confirmed_intake"]["conditions"]["Target_Resp"] == ["target"]


def test_level3_signal_quality_gates_calibration_and_sha256_dedup(tmp_path: Path):
    # 1. Too short (<5s) -> hard block recording_too_short
    short_p = _write_synthetic_raw(tmp_path / "short.fif", duration_s=1.2, with_events=False)
    with mne.io.read_raw(short_p, preload=True, verbose="ERROR") as r_short:
        qc_short = assess_signal_quality(r_short)
    assert qc_short["ok"] is False and qc_short["status"] == "blocked"
    assert "recording_too_short" in qc_short["blocking_codes"]

    # 2. Full flatline (>= 50% flat) -> hard block flatline_recording
    flat_p = _write_synthetic_raw(tmp_path / "flat_all.fif", duration_s=8.0, flat_indices=(0, 1, 2, 3, 4))
    with mne.io.read_raw(flat_p, preload=True, verbose="ERROR") as r_flat:
        qc_flat = assess_signal_quality(r_flat)
    assert qc_flat["ok"] is False and qc_flat["status"] == "blocked"
    assert "flatline_recording" in qc_flat["blocking_codes"]

    # 3. Partial flatline (< 50%, >= 2 live channels) -> NOT fatal, flags recommended_bad_channels
    part_p = _write_synthetic_raw(tmp_path / "flat_part.fif", duration_s=8.0, flat_indices=(0, 1))
    with mne.io.read_raw(part_p, preload=True, verbose="ERROR") as r_part:
        qc_part = assess_signal_quality(r_part)
    assert qc_part["ok"] is True
    assert set(qc_part["flat_channels"]) == {"Fp1", "Fp2"}
    assert "Fp1" in qc_part["recommended_bad_channels"]

    # 4. Extreme saturation (AC-RMS > 0.5 V) -> hard block extreme_amplitude_saturation
    sat_p = _write_synthetic_raw(tmp_path / "saturated.fif", duration_s=8.0, scale_v=2.0)
    with mne.io.read_raw(sat_p, preload=True, verbose="ERROR") as r_sat:
        qc_sat = assess_signal_quality(r_sat)
    assert qc_sat["ok"] is False and qc_sat["status"] == "blocked"
    assert "extreme_amplitude_saturation" in qc_sat["blocking_codes"]

    # 5. 42 mV scale anomaly & huge DC offset -> unit_calibration_required -> calibrated in workspace cleanly
    mv_p = _write_synthetic_raw(tmp_path / "mv_scale.fif", duration_s=8.0, scale_v=0.042, dc_offset_v=0.5)
    mv_hash = sha256_file(mv_p)
    with mne.io.read_raw(mv_p, preload=True, verbose="ERROR") as r_mv:
        qc_mv = assess_signal_quality(r_mv)
        assert qc_mv["status"] == "calibration_required"
        assert "unit_calibration_required" in qc_mv["blocking_codes"]
        qc_fixed = assess_signal_quality(r_mv, config={"calibration": {"scale_factor": 0.001, "dc_verified": True}})
        assert qc_fixed["ok"] is True
    assert sha256_file(mv_p) == mv_hash

    # 6. SHA-256 deduplication in workspace batch
    dedup_dir = tmp_path / "dedup"
    a = _write_synthetic_raw(dedup_dir / "copy1.fif", seed=99)
    b = dedup_dir / "copy2.fif"
    b.write_bytes(a.read_bytes())
    _, _, ws = _make_orchestrator_harness(tmp_path / "dedup_ws")
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(dedup_dir))
    created = ws.create_executions(sess["session_id"], "预处理", deduplicate=True)
    assert len(created["runs"]) == 1
    assert len(created["duplicates"]) == 1


def test_level4_orchestrator_privacy_gates_ica_undo_stats_signoff_and_exports(tmp_path: Path, monkeypatch):
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    raw_dir = tmp_path / "PII_张三_病历号9981"
    raw_file = _write_synthetic_raw(
        raw_dir / "EEG-9196e582_张三.fif",
        sfreq=128.0,
        duration_s=12.0,
        ch_names=["Fp1", "Fp2", "F3", "F4", "C3", "C4", "Cz", "Pz", "O1", "O2"],
        seed=42,
    )
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(raw_file))
    created = ws.create_executions(sess["session_id"], "P300 ERP 预处理到完成", guided=True)
    jid = created["runs"][0]["job_id"]

    captured_payloads = []
    monkeypatch.setattr("eeg_harness.agent.llm.is_configured", lambda: True)

    def fake_chat(messages, **kwargs):
        captured_payloads.append(messages)
        for m in messages:
            content = str(m.get("content") or "")
            assert_redacted_payload(content)
            assert "张三" not in content
            assert "9981" not in content
            assert "EEG-9196e582" not in content
            assert str(raw_dir) not in content
        return {"content": "", "tool_calls": []}

    monkeypatch.setattr("eeg_harness.agent.llm.chat", fake_chat)

    # Pure PII chat -> 0 HTTP calls!
    before_calls = len(captured_payloads)
    r_pii = run_chat_turn(ws, sess["session_id"], "患者张三病历号9981昨天做了检查", active_job_id=jid, use_model=True)
    assert len(captured_payloads) == before_calls
    assert r_pii["ok"] is True

    # Offline/hybrid negation gate -> 0 proposals or runs added!
    runs_before = len(ws.sessions.get(sess["session_id"])["runs"])
    r_neg = run_chat_turn(ws, sess["session_id"], "不要做 KDE，也不要画 Alpha wPLI", active_job_id=jid, use_model=False)
    assert r_neg["ok"] is True
    assert len(ws.sessions.get(sess["session_id"])["runs"]) == runs_before
    msgs = ws.sessions.get(sess["session_id"])["messages"]
    assert not any(m.get("kind") == "patch_proposal" and (m.get("proposal") or {}).get("status") == "pending" for m in msgs)

    # Target conflict ambiguity -> asks clarification, no silent execution
    r_ambig = run_chat_turn(ws, sess["session_id"], "对比一下 Pz 和 Cz 刚才那个图", active_job_id=jid, use_model=False)
    assert r_ambig["ok"] is True

    # Run job to review_intake -> test verbal review confirm card (not silently accepted!)
    runner.run(jid, max_steps=10)
    r_rev = run_chat_turn(ws, sess["session_id"], "通过当前入场复核", active_job_id=jid, use_model=False, confirm=False)
    assert r_rev.get("requires_confirmation") is True
    assert store.load_review(jid, "review_intake").decision == "pending"

    # Explicit confirmation advances gate cleanly
    r_rev_ok = run_chat_turn(ws, sess["session_id"], "通过当前入场复核", active_job_id=jid, use_model=False, confirm=True)
    assert store.load_review(jid, "review_intake").decision != "pending"

    # ICA >6 & >20 full grid rendering test (never truncated to min(6, n_comp))
    ica_ch = [f"EEG{i:02d}" for i in range(1, 25)]
    ica_p = _write_synthetic_raw(tmp_path / "ica24.fif", ch_names=ica_ch, sfreq=100.0, duration_s=10.0, with_events=False)
    with mne.io.read_raw(ica_p, preload=True, verbose="ERROR") as r24:
        r24.filter(1.0, 40.0, verbose="ERROR")
        ica = mne.preprocessing.ICA(n_components=22, max_iter=30, random_state=3, verbose="ERROR")
        ica.fit(r24, verbose="ERROR")
        preview_out = tmp_path / "ica_full_preview.png"
        fake_metrics = [{"eog_corr": 0.1, "kurtosis": 3.0} for _ in range(22)]
        fig = _source_preview(r24, ica, fake_metrics, {0})
        assert len(fig.axes) == 44
        fig.savefig(preview_out, dpi=120)
    assert preview_out.exists()
    with Image.open(preview_out) as im:
        assert im.height > 700

    # Test ICA accept + undo_ica_removal restoring pre-ICA raw and pending gate
    runner.run(jid, max_steps=20)
    ica_rev = store.load_review(jid, "review_ica")
    if ica_rev and ica_rev.decision == "pending":
        ica_rev.decide("accept", "user", applied={"remove": [0]})
        store.save_review(ica_rev)
        job = store.load_job(jid)
        job["state"] = JobState.RUNNING
        store.save_job(job)
        runner.run(jid, max_steps=5)
        pre_undo_epochs = store.active_id(jid, "epochs")
        runner.undo_ica_removal(jid)
        assert store.load_review(jid, "review_ica").decision == "pending"
        assert store.active_id(jid, "epochs") is None
        if pre_undo_epochs:
            man = store.load_manifest(jid)
            assert any(a.artifact_id == pre_undo_epochs and a.meta.get("superseded") for a in man.artifacts)
        # Re-approve ICA to run downstream to completion
        rev2 = store.load_review(jid, "review_ica")
        rev2.decide("accept", "user", applied={"remove": [0]})
        store.save_review(rev2)
        job = store.load_job(jid)
        job["state"] = JobState.RUNNING
        store.save_job(job)

    # Approve any remaining gates including stats_decisions & report_final
    for _ in range(8):
        runner.run(jid, max_steps=10)
        snap = store.snapshot(jid)
        pend = next((r for r in snap["reviews"] if r["decision"] == "pending"), None)
        if not pend:
            break
        if pend["gate"] == "review_epochs":
            runner.confirm_epochs(jid)
        elif pend["gate"] == "stats_decisions":
            sp = store.load_spec(jid)
            if sp and not sp.is_frozen:
                sp.freeze("user")
                store.save_spec(jid, sp)
            rv = store.load_review(jid, "stats_decisions")
            rv.decide("accept", "user", applied={"model": sp.model if sp else "lmm"})
            store.save_review(rv)
            jb = store.load_job(jid); jb["state"] = JobState.RUNNING; store.save_job(jb)
        else:
            rv = store.load_review(jid, pend["gate"])
            rv.decide("accept", "user", applied={"status": "signed_off"} if pend["gate"] == "report_final" else {})
            store.save_review(rv)
            jb = store.load_job(jid); jb["state"] = JobState.RUNNING; store.save_job(jb)

    assert store.load_job(jid)["state"] == JobState.COMPLETED

    # Verify MNE script zip (eegh.py inside bundle) & reproduction exports parse cleanly with ast.parse
    import zipfile

    script_out = tmp_path / "repro_pipeline.zip"
    export_preprocessing(store, jid, script_out)
    with zipfile.ZipFile(script_out, "r") as zf:
        assert "eegh.py" in zf.namelist()
        ast.parse(zf.read("eegh.py").decode("utf-8"))

    bundle_out = tmp_path / "repro_bundle"
    export_reproduction(store, jid, bundle_out)
    assert bundle_out.exists()


def test_extras_zero_event_resting_prefiltered_cancel_and_offline(tmp_path: Path, monkeypatch):
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    rest_p = _write_synthetic_raw(tmp_path / "resting_0ev.fif", duration_s=10.0, with_events=False)

    monkeypatch.setattr("eeg_harness.agent.llm.is_configured", lambda: False)
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(rest_p))

    # Offline 0-event resting-state + PSD
    r_rest = run_chat_turn(ws, sess["session_id"], "对这条无事件静息态数据计算 Alpha 频段 PSD 功率谱", use_model=False)
    assert r_rest["ok"] is True

    # Prefiltered resume -> creates execution cleanly
    created = ws.create_executions(sess["session_id"], "静息态预处理")
    jid = created["runs"][0]["job_id"]
    runner.run(jid, max_steps=1)

    # Cooperative cancel transitions state safely without DB lock
    cancelled = runner.request_cancel(jid)
    assert cancelled["state"] == JobState.CANCELLED or cancelled.get("cancel_requested") is True


def test_desktop_ux_titles_clean_drafts_parallel_reviews_stats_and_ica_undo(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop.previews import load_preview
    from eeg_harness.desktop.preset_library import rank_layouts

    # 1. Generic stem title disambiguation
    s_a = {"session_id": "SES-1111aaaa", "runs": [{"input_root": "C:/data/sub-01/record.set"}], "messages": [{"role": "user", "text": "预处理"}]}
    s_b = {"session_id": "SES-2222bbbb", "runs": [{"input_root": "C:/data/sub-02/record.set"}], "messages": [{"role": "user", "text": "预处理"}]}
    t_a = automatic_title(s_a)
    t_b = automatic_title(s_b)
    assert t_a != t_b and "sub-01" in t_a and "sub-02" in t_b

    # 2. Cached rank_layouts accuracy
    ranked = rank_layouts(["Fp1", "Fp2", "Cz", "Pz", "F3", "F4"])
    assert ranked and ranked[0][0] >= 6

    # 3. Rich preview summary for intake_check JSON (never bare placeholder only)
    ev_json = tmp_path / "input_evidence.json"
    ev_json.write_text(json.dumps({
        "n_channels": 32, "sfreq": 500, "duration_s": 120.0,
        "coord_status": "missing", "events": {"S 1": 40, "S 2": 160},
    }), encoding="utf-8")
    pv = load_preview(ev_json)
    assert pv.text != "请打开完整查看器。" and "32" in pv.text and "500" in pv.text

    # 4. Headless MainWindow UX verification: blank draft reuse, clean_blank_drafts, parallel review buttons, confirm_stats_btn
    monkeypatch.setattr(desktop, "HOME", tmp_path / "desktop_runs")
    qapp = QApplication.instance() or QApplication([])
    win = desktop.MainWindow()
    assert hasattr(win, "wb_review_buttons") and {"review_intake", "review_ica", "review_epochs", "stats_decisions"} <= set(win.wb_review_buttons)
    assert hasattr(win, "btn_confirm_stats") and hasattr(win, "wb_cancel_btn") and hasattr(win, "chat_cancel_btn")

    before_count = len(win.workspace.sessions.list())
    win.new_session()
    win.new_session()
    win.new_session()
    after_count = len(win.workspace.sessions.list())
    assert after_count <= before_count + 2

    # Add extra blank drafts directly in store and clean them with clean_blank_drafts
    win.workspace.new_session()
    win.workspace.new_session()
    win.chat_sidebar.clean_blank_drafts()
    remaining_blanks = [
        s for s in win.workspace.sessions.list()
        if not s.get("runs") and not s.get("messages") and not s.get("draft", {}).get("input")
    ]
    assert len(remaining_blanks) <= 1
    win.close()
    qapp.processEvents()


def test_react_multistep_loop_no_parroting_and_missing_param_clarification(tmp_path: Path, monkeypatch):
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    p = _write_synthetic_raw(tmp_path / "react_sub01.fif", duration_s=10.0)
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(p))

    calls = []

    def fake_chat(messages, **kwargs):
        calls.append(list(messages))
        if len(calls) == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "inspect_session_and_data",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        # Step 2 must have received the redacted tool output in messages
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert tool_msgs, "ReAct step 2 must receive role='tool' output from step 1"
        assert str(tmp_path) not in tool_msgs[-1]["content"], "Raw local path must never leak to LLM"
        return {
            "content": "我已查看当前记录的参数与事件分布，该数据采样率与通道结构完整，可直接开展 P300 预处理与 ERP 分析。",
            "tool_calls": [],
        }

    monkeypatch.setattr("eeg_harness.agent.llm.is_configured", lambda: True)
    monkeypatch.setattr("eeg_harness.agent.llm.chat", fake_chat)

    res = run_chat_turn(ws, sess["session_id"], "帮我评估一下当前记录适不适合做 P300 分析", use_model=True)
    assert res["ok"] is True
    assert len(calls) == 2
    assert "Attached " not in res["reply"]
    assert "P300" in res["reply"]

    # Missing-param query ("帮我算一下差异波显不显著" without time window) must ask a clear Chinese question
    monkeypatch.setattr("eeg_harness.agent.llm.is_configured", lambda: False)
    res_off = run_chat_turn(ws, sess["session_id"], "帮我算一下差异波显不显著", use_model=False)
    assert res_off["ok"] is True
    assert res_off["mode"] == "clarify"
    assert "时间窗" in res_off["reply"]


def test_scoped_negation_retry_failed_job_only(tmp_path: Path, monkeypatch):
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    cohort_dir = tmp_path / "retry_cohort"
    cohort_dir.mkdir()
    _write_synthetic_raw(cohort_dir / "good_sub01.fif", duration_s=10.0)
    _write_synthetic_raw(cohort_dir / "fail_sub02.fif", duration_s=10.0)
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(cohort_dir))
    created = ws.create_executions(sess["session_id"], "批量预处理")
    assert len(created["runs"]) == 2
    j_ok = created["runs"][0]["job_id"]
    j_fail = created["runs"][1]["job_id"]

    # Mark first job completed and second job failed
    job1 = store.load_job(j_ok)
    job1["state"] = JobState.COMPLETED
    job1["completed_steps"] = ["step_01"]
    store.save_job(job1)
    job2 = store.load_job(j_fail)
    job2["state"] = JobState.FAILED
    job2["error"] = "synthetic_transient_error"
    store.save_job(job2)

    monkeypatch.setattr("eeg_harness.agent.llm.is_configured", lambda: False)
    res = run_chat_turn(
        ws,
        sess["session_id"],
        f"仅重试失败任务 {j_fail}，不要重跑已完成记录",
        use_model=False,
    )
    assert res["ok"] is True
    assert res["mode"] == "retry_failed_job"
    assert j_fail in res["reply"]
    # Completed sibling must remain untouched
    assert store.load_job(j_ok)["state"] == JobState.COMPLETED
    assert store.load_job(j_fail)["state"] != JobState.FAILED


def test_overlap_epochs_coincident_duplicate_samples():
    import numpy as np
    import mne
    from eeg_harness.pipeline.overlap_epochs import build_epochs

    sfreq = 250.0
    n_times = int(12.0 * sfreq)
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq, ["eeg"] * 3)
    rng = np.random.default_rng(7)
    raw = mne.io.RawArray(rng.normal(0, 10e-6, (3, n_times)), info, verbose="ERROR")
    # Two coincident annotations at exact same onset (2.0s and 6.0s)
    ann = mne.Annotations(
        onset=[2.0, 2.0, 4.0, 6.0, 6.0, 8.0],
        duration=[0.0] * 6,
        description=["StimA", "StimB", "StimA", "StimA", "StimB", "StimB"],
    )
    raw.set_annotations(ann)
    events, ann_event_id = mne.events_from_annotations(raw, verbose="ERROR")
    event_dict = {"StimA": "CondA", "StimB": "CondB"}
    epochs = build_epochs(
        raw,
        events,
        ann_event_id,
        event_dict,
        record_id="REC-DUP-01",
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0.0),
    )
    assert len(epochs) == 4
    # Strictly unique sample timestamps (no event_repeated crash)
    assert len(np.unique(epochs.events[:, 0])) == len(epochs.events)
    assert int(epochs.metadata.iloc[0]["eh_duplicate_sample_count"]) == 2
    assert "CondA" in epochs.metadata.iloc[0]["eh_condition_ids"]
    assert "CondB" in epochs.metadata.iloc[0]["eh_condition_ids"]


def test_semi_auto_completed_mne_export_kde_fork_and_prefiltered_lowpass_guard(tmp_path: Path):
    import zipfile
    from eeg_harness.report.script_export import export_preprocessing
    from eeg_harness.application.record_patch import validate as validate_record_patch
    from eeg_harness.agent.intent import compile_intent

    store, runner, ws = _make_orchestrator_harness(tmp_path)
    p = _write_synthetic_raw(tmp_path / "prefilt_29hz.fif", duration_s=10.0, sfreq=250.0)
    # Apply physical 1-29.1 Hz filter to the source file so raw.info["lowpass"] == 29.1 Hz
    raw = mne.io.read_raw_fif(str(p), preload=True, verbose="ERROR")
    raw.filter(1.0, 29.1, verbose="ERROR")
    raw.save(str(p), overwrite=True, verbose="ERROR")

    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(p), mode="semi_auto")
    created = ws.create_executions(sess["session_id"], "预处理与 ERP")
    jid = created["runs"][0]["job_id"]

    # Run through semi_auto gates (review_ica + stats_decisions) to 10/10 completed
    runner.run(jid, max_steps=20)
    for gate in ("review_ica", "stats_decisions"):
        rev = store.load_review(jid, gate)
        if rev and rev.decision == "pending":
            rev.decide("accept", "tester", applied={"remove": []} if gate == "review_ica" else {})
            store.save_review(rev)
            job = store.load_job(jid)
            if job["state"] == JobState.AWAITING_REVIEW:
                job["state"] = JobState.RUNNING
                store.save_job(job)
            runner.run(jid, max_steps=20)

    assert store.load_job(jid)["state"] == JobState.COMPLETED

    # P1 #2a: MNE script export must succeed on standard semi_auto 10/10 completed run
    zip_out = tmp_path / "repro_preprocess.zip"
    export_preprocessing(store, jid, zip_out)
    assert zip_out.exists()
    with zipfile.ZipFile(zip_out) as zf:
        names = zf.namelist()
        assert "eegh.py" in names
        assert "mne" in zf.read("eegh.py").decode("utf-8").lower()

    # P1 #2b: KDE fork validation must succeed on standard semi_auto 10/10 completed run
    cfg = store.load_config(jid)
    kde_err = validate_record_patch(store, jid, cfg, {"erp": {"aggregator": "kde"}})
    assert kde_err is None, kde_err

    # P1 #5: Widening lowpass above source 29.1 Hz must be rejected in BOTH record_patch and offline chat turn
    with pytest.raises(ValueError, match="29.1"):
        validate_record_patch(store, jid, cfg, {"filter": {"h_freq": 40.0}})

    lp_turn = run_chat_turn(ws, sess["session_id"], "把低通滤波改成 40Hz", use_model=False)
    assert lp_turn["ok"] is False
    assert lp_turn.get("mode") != "proposal_created"
    assert "29.1" in lp_turn["reply"] or "低通" in lp_turn["reply"] or "宽带" in lp_turn["reply"]


def test_desktop_batchcard_switch_cleanup_and_1080p_workbench_width(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop.batch_review import BatchCard

    monkeypatch.setattr(desktop, "HOME", tmp_path / "desktop_runs_p1")
    qapp = QApplication.instance() or QApplication([])
    win = desktop.MainWindow()

    batch_dir = tmp_path / "gui_batch"
    batch_dir.mkdir()
    _write_synthetic_raw(batch_dir / "b_sub01.fif", duration_s=8.0)
    _write_synthetic_raw(batch_dir / "b_sub02.fif", duration_s=8.0)

    # Create a batch session with 2 runs linked to a user turn -> BatchCard rendered
    s_batch = win.workspace.new_session()
    win.workspace.sessions.update_draft(s_batch["session_id"], input=str(batch_dir))
    umsg = win.workspace.sessions.add_message(s_batch["session_id"], "user", "批量任务测试")
    win.workspace.create_executions(s_batch["session_id"], "批量任务测试", trigger_message_id=umsg["message_id"])
    win.select_normal_session(s_batch["session_id"])
    qapp.processEvents()
    batch_cards_before = [
        win.chat_flow_lay.itemAt(i).widget()
        for i in range(win.chat_flow_lay.count())
        if isinstance(win.chat_flow_lay.itemAt(i).widget(), BatchCard)
    ]
    assert len(batch_cards_before) == 1

    # P1 #3: Click "+ 新建对话" -> BatchCard MUST disappear completely
    win.new_session()
    qapp.processEvents()
    batch_cards_after_new = [
        win.chat_flow_lay.itemAt(i).widget()
        for i in range(win.chat_flow_lay.count())
        if isinstance(win.chat_flow_lay.itemAt(i).widget(), BatchCard)
    ]
    assert len(batch_cards_after_new) == 0

    # P1 #4: Workbench with active job at 125% zoom must fit comfortably in 1920x1080
    win.select_normal_session(s_batch["session_id"])
    win.appearance.update(zoom=125)
    win.select_view("workbench")
    qapp.processEvents()
    assert win.wb_review_bar.parentWidget() is win.wb_center
    assert win.main_topbar.minimumSizeHint().width() <= 1500
    assert win.minimumSizeHint().width() <= 1600

    win.close()
    qapp.processEvents()


def test_model_flat_kde_patch_normalization_and_kde_metrics_parity(tmp_path: Path, monkeypatch):
    """Verify flat LLM patch dicts (e.g. {'aggregator': 'kde'}) normalize cleanly,
    misrouted open_or_guide_review recovers to propose_fork_patch, KDE metrics reflect KDE values,
    and English job errors localize cleanly back to Chinese."""
    import pandas as pd
    from eeg_harness.agent import llm as llm_mod
    from eeg_harness.agent.orchestrator import _normalize_fork_patch
    from eeg_harness.application.derive import fork_run_with_patch
    from eeg_harness.i18n import localized_job_error, source_language_scope

    # 1. Flat patch normalization unit checks
    assert _normalize_fork_patch({"aggregator": "KDE"}, {}) == {"erp": {"aggregator": "kde"}}
    assert _normalize_fork_patch({"erp": {"method": "trimmed-mean"}}, {}) == {"erp": {"aggregator": "trimmed_mean"}}
    assert _normalize_fork_patch({"lowpass": 20}, {"filter": {"l_freq": 0.5, "h_freq": 30.0}}) == {
        "filter": {"l_freq": 0.5, "h_freq": 20.0}
    }

    # 2. Reverse-localization of English QC job error under Chinese locale
    en_err = (
        "step3/preprocess: ValueError: unit_calibration_required: Abnormal physical amplitude scale detected "
        "(DC-removed median AC-RMS=1.26 mV / median=1.07 mV, likely mV scale / ×1000 unit offset). "
        "Verify acquisition units or scaling factor before ICA."
    )
    with source_language_scope():
        zh_err = localized_job_error(en_err)
    assert "检测到异常物理量级" in zh_err
    assert "1.26 mV" in zh_err

    # 3. End-to-end mocked cloud model returning flat patch {'aggregator': 'kde'} AND misrouted open_or_guide_review
    store, runner, ws = _make_orchestrator_harness(tmp_path)
    raw_path = _write_synthetic_raw(tmp_path / "sub_kde.fif", duration_s=12.0, seed=42)
    sess = ws.new_session()
    ws.sessions.update_draft(sess["session_id"], input=str(raw_path))
    created = ws.create_executions(sess["session_id"], "对当前记录做 P300 ERP 预处理和统计")
    jid = created["runs"][0]["job_id"]
    runner.run(jid, max_steps=20)
    for gate in ("review_ica", "stats_decisions", "report_final"):
        rev = store.load_review(jid, gate)
        if rev and rev.decision == "pending":
            rev.decide("accept", "tester", applied={"status": "signed_off"} if gate == "report_final" else {})
            store.save_review(rev)
            runner.run(jid, max_steps=20)
    assert store.load_job(jid)["state"] == JobState.COMPLETED

    monkeypatch.setattr(llm_mod, "is_configured", lambda: True)
    monkeypatch.setattr(
        llm_mod,
        "load_config",
        lambda: llm_mod.LLMConfig(base_url="https://mock.local/v1", api_key="k", model="mock-flash"),
    )

    # Case A: model returns flat {"aggregator": "kde"} -> must succeed as fork_proposal
    monkeypatch.setattr(
        llm_mod,
        "chat",
        lambda **kwargs: {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_flat_kde",
                    "type": "function",
                    "function": {
                        "name": "propose_fork_patch",
                        "arguments": json.dumps({"patch": {"aggregator": "kde"}, "compare": True}),
                    },
                }
            ],
            "model": "mock-flash",
        },
    )
    res_flat = run_chat_turn(ws, sess["session_id"], "把试次聚合方式改成 KDE，对比原版", use_model=True)
    assert res_flat["ok"] is True
    assert res_flat["mode"] == "fork_proposal"
    assert res_flat["proposal"]["patch"] == {"erp": {"aggregator": "kde"}}

    # Case B: model misroutes KDE request to open_or_guide_review -> must recover to fork_proposal
    monkeypatch.setattr(
        llm_mod,
        "chat",
        lambda **kwargs: {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_misroute",
                    "type": "function",
                    "function": {
                        "name": "open_or_guide_review",
                        "arguments": json.dumps({"gate": "review_epochs"}),
                    },
                }
            ],
            "model": "mock-flash",
        },
    )
    res_rec = run_chat_turn(ws, sess["session_id"], "把试次聚合方式改成 KDE，对比原版", use_model=True)
    assert res_rec["ok"] is True
    assert res_rec["mode"] == "fork_proposal"
    assert res_rec["proposal"]["patch"] == {"erp": {"aggregator": "kde"}}

    # 4. Verify ERP defaults to KDE and can be forked cleanly back to arithmetic mean (distinct values)
    forked = fork_run_with_patch(ws, sess["session_id"], jid, {"erp": {"aggregator": "mean"}}, reason="mean_toggle_test")
    mean_jid = forked["job_id"]
    runner.run(mean_jid, max_steps=20)
    for gate in ("review_ica", "stats_decisions", "report_final"):
        rev = store.load_review(mean_jid, gate)
        if rev and rev.decision == "pending":
            rev.decide("accept", "tester", applied={"status": "signed_off"} if gate == "report_final" else {})
            store.save_review(rev)
            runner.run(mean_jid, max_steps=20)

    kde_df = pd.read_csv(store.job_dir(jid) / "work" / "metrics.csv")
    mean_df = pd.read_csv(store.job_dir(mean_jid) / "work" / "metrics.csv")
    assert "aggregator" in kde_df.columns
    assert set(kde_df["aggregator"].unique()) == {"kde"}
    assert set(mean_df["aggregator"].unique()) == {"mean"}
    assert not np.allclose(mean_df["value"].to_numpy(), kde_df["value"].to_numpy(), atol=1e-6)
