# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Signal-processing defaults, ICA band anchor, ICLabel-Infomax pairing, rank validation, and MI/ERP robustness."""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.ica_spec import apply_iclabel_method_choice, normalize_ica_config
from eeg_harness.application.plan_composer import apply_composed_plan_to_job, parse_general_intent_spec
from eeg_harness.application.sessions import submit_gate
from eeg_harness.application.wizard import format_human_plan_summary
from eeg_harness.cli import _service
from eeg_harness.core.objects import Plan, PlanStep
from eeg_harness.export.mi_report import export_mi_report
from eeg_harness.measures.mi import erd_ers_curves
from eeg_harness.pipeline.runner import Runner
from eeg_harness.pipeline.steps import Context, _fit_ica, step_apply_ica, step_ica, step_preprocess


def _make_slow_wave_raw(path: Path, *, sfreq: float = 128.0, duration_s: float = 16.0) -> Path:
    rng = np.random.default_rng(11)
    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "Cz", "Pz"]
    times = np.arange(int(sfreq * duration_s)) / sfreq
    slow_wave = 20e-6 * np.sin(2.0 * np.pi * 0.30 * times)
    alpha = 4e-6 * np.sin(2.0 * np.pi * 10.0 * times)
    data = rng.normal(0.0, 1.5e-6, size=(len(ch_names), len(times))) + slow_wave + alpha
    info = mne.create_info(ch_names, sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage("standard_1020", on_missing="ignore")
    raw.set_annotations(mne.Annotations([2.0, 6.0, 10.0], [0.0, 0.0, 0.0], ["1", "2", "1"]))
    raw.save(path, overwrite=True, verbose=False)
    return path


def test_wideband_ica_anchor_auto_enabled_and_preserves_slow_waves(tmp_path: Path):
    raw_path = _make_slow_wave_raw(tmp_path / "slow-raw.fif")
    profile = {
        "n_records": 1,
        "records": [{"path": str(raw_path), "channels": ["Fp1", "Fp2", "C3", "C4", "Cz", "Pz"]}],
    }
    spec = parse_general_intent_spec(
        "ERP 分析：0.1-30 Hz 带通、平均参考、ICA 6 成分，分段 -0.2-0.8 s，基线 -0.2-0 s",
        profile,
        {},
    )
    assert spec is not None
    assert spec["preprocess"]["wideband_ica_anchor"] is True
    assert spec["preprocess"]["wideband_filter"] == {"l_freq": 1.0, "h_freq": 40.0}
    assert "ICA 在 1–40 Hz 拟合，分析回到 0.1–30 Hz" in spec["notes"]

    # Explicit opt-out works
    spec_off = parse_general_intent_spec(
        "ERP 分析：0.1-30 Hz 带通、平均参考，关闭 ICA 频带锚定，分段 -0.2-0.8 s，基线 -0.2-0 s",
        profile,
        {},
    )
    assert spec_off is not None
    assert spec_off["preprocess"]["wideband_ica_anchor"] is False

    # End-to-end execution: preprocess -> ica -> apply_ica preserves 0.3 Hz slow wave
    store, ws = _service(tmp_path / "ws")
    plan = Plan("JOB-wb", "erp", "erp", steps=[PlanStep("p", "preprocess"), PlanStep("i", "ica_review", gate="review_ica"), PlanStep("a", "apply_ica")])
    store.create_job(plan)
    store.save_input_manifest("JOB-wb", {"records": [{"path": str(raw_path), "name": raw_path.name}]})
    plan, cfg = apply_composed_plan_to_job(plan, {}, spec)
    store.save_plan(plan)
    store.save_config("JOB-wb", cfg)

    summary_txt, _ = format_human_plan_summary(store, [{"job_id": "JOB-wb", "input_root": str(raw_path)}])
    assert "ICA 在 1–40 Hz 拟合，分析回到 0.1–30 Hz" in summary_txt

    manifest = store.load_manifest("JOB-wb")
    ctx = Context(store, "JOB-wb", plan, None, cfg, None, manifest, store.job_dir("JOB-wb") / "work", rng_seed=7)
    step_preprocess(ctx)
    store.save_manifest(ctx.manifest)

    anchor_art = ctx.manifest.get(store.active_id("JOB-wb", "raw"))
    assert anchor_art.meta["wideband_ica_anchor"] is True
    assert anchor_art.meta["anchor_filter"] == {"l_freq": 1.0, "h_freq": 40.0}
    assert anchor_art.meta["analysis_filter"] == {"l_freq": 0.1, "h_freq": 30.0}
    analysis_pre = ctx.manifest.get(anchor_art.meta["analysis_pre_ica_artifact"])
    assert analysis_pre is not None

    step_ica(ctx)
    store.save_manifest(ctx.manifest)
    ctx.state["removed_components"] = [0]
    res_apply = step_apply_ica(ctx)
    store.save_manifest(ctx.manifest)
    assert res_apply["applied_to_analysis_raw"] is True

    # Verify clean final signal retains ~0.3 Hz power while wideband anchor attenuated it
    anchor_raw = mne.io.read_raw_fif(store.job_dir("JOB-wb") / "work" / anchor_art.path, verbose=False)
    clean_raw = mne.io.read_raw_fif(store.active_path("JOB-wb", "raw"), verbose=False)

    def _band_03_power(inst):
        spec_psd = inst.compute_psd(fmin=0.2, fmax=0.6, verbose=False)
        return float(spec_psd.get_data().mean())

    assert _band_03_power(clean_raw) > _band_03_power(anchor_raw) * 2.5


def test_iclabel_pairs_extended_infomax_and_fastica_confirmation():
    ica_norm = normalize_ica_config({"artifact_detector": "mne_icalabel"})
    assert ica_norm["method"] == "infomax"
    assert ica_norm["fit_params"] == {"extended": True}

    rng = np.random.default_rng(5)
    raw = mne.io.RawArray(
        rng.laplace(size=(8, 400)) * 1e-5,
        mne.create_info([f"Ch{i}" for i in range(8)], 128, "eeg"),
        verbose=False,
    )
    warns: list[str] = []
    info_auto: dict = {}
    fit_auto = _fit_ica(raw, {"artifact_detector": "mne_icalabel", "method": "fastica", "n_components": 4}, 5, warn=warns.append, info_out=info_auto)
    assert fit_auto.method == "infomax"
    assert fit_auto.fit_params["extended"] is True
    assert info_auto["method"] == "infomax"
    assert any("Infomax" in w for w in warns)

    warns_confirmed: list[str] = []
    fit_fast = _fit_ica(
        raw,
        {"artifact_detector": "mne_icalabel", "method": "fastica", "allow_fastica_with_iclabel": True, "n_components": 4},
        5,
        warn=warns_confirmed.append,
    )
    assert fit_fast.method == "fastica"
    assert any("FastICA" in w for w in warns_confirmed)

    assert apply_iclabel_method_choice({}, detector="mne_icalabel", method="fastica", confirm_fastica=lambda: False) == {
        "method": "infomax",
        "fit_params": {"extended": True},
    }
    assert apply_iclabel_method_choice({}, detector="mne_icalabel", method="fastica", confirm_fastica=lambda: True) == {
        "method": "fastica",
        "allow_fastica_with_iclabel": True,
    }


def test_effective_rank_subtracts_interpolated_and_avg_ref_in_trace(tmp_path: Path):
    rng = np.random.default_rng(19)
    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "Cz", "Pz"]
    raw = mne.io.RawArray(
        rng.normal(0.0, 2e-6, size=(10, 800)),
        mne.create_info(ch_names, 128, "eeg"),
        verbose=False,
    )
    info_int: dict = {}
    warns: list[str] = []
    # available=10, n_interpolated=2 (in picks), avg_ref=True => max_rank = 10 - 2 - 1 - 1 = 6
    fit_int = _fit_ica(
        raw,
        {"method": "fastica", "n_components": 9},
        19,
        raw_meta={"reference_applied": "average", "interpolated_channels": ["Fp1", "Fp2"]},
        warn=warns.append,
        info_out=info_int,
    )
    assert fit_int.n_components_ == 6
    rc = info_int["rank_check"]
    assert rc["available_eeg_channels"] == 10
    assert rc["n_interpolated"] == 2
    assert rc["average_reference"] is True
    assert rc["effective_rank_cap"] == 6
    assert rc["capped"] is True
    assert any("有效秩" in w for w in warns)

    info_var: dict = {}
    fit_var = _fit_ica(
        raw,
        {"method": "fastica", "n_components": 0.99},
        19,
        raw_meta={"reference_applied": "average", "interpolated_channels": ["Fp1", "Fp2"]},
        info_out=info_var,
    )
    assert fit_var.n_components_ <= 6
    assert info_var["rank_check"]["effective_rank_cap"] == 6

    # Verify trace decisions + ica_proposal.json capture rank_check during step_ica
    raw_path = _make_slow_wave_raw(tmp_path / "rank-raw.fif")
    store, _ = _service(tmp_path / "ws")
    plan = Plan("JOB-rank", "erp", "erp", steps=[PlanStep("p", "preprocess"), PlanStep("i", "ica_review", gate="review_ica")])
    store.create_job(plan)
    store.save_input_manifest("JOB-rank", {"records": [{"path": str(raw_path), "name": raw_path.name}]})
    cfg = {"filter": {"l_freq": 1.0, "h_freq": 30.0}, "reference": "average", "ica": {"n_components": 9, "n_interpolated": 2}}
    store.save_config("JOB-rank", cfg)
    ctx = Context(store, "JOB-rank", plan, None, cfg, None, store.load_manifest("JOB-rank"), store.job_dir("JOB-rank") / "work", rng_seed=7)
    step_preprocess(ctx)
    step_ica(ctx)
    store.save_manifest(ctx.manifest)

    proposal = json.loads((store.job_dir("JOB-rank") / "work" / "ica_proposal.json").read_text(encoding="utf-8"))
    assert proposal["rank_check"]["n_interpolated"] == 2
    assert proposal["rank_check"]["effective_rank_cap"] == 6
    assert proposal["actual_n_components"] == 6
    assert any("ICA 秩校验" in d for d in ctx.manifest.trace.decisions)


def test_default_erp_kde_toggle_and_mi_erd_ers_robust_trials(tmp_path: Path):
    # 1. Chat parser & follow-up toggle for turning KDE off
    profile = {"n_records": 1, "records": [{"path": str(tmp_path / "s-raw.fif"), "channels": ["Fz", "Cz", "Pz"]}]}
    spec_off = parse_general_intent_spec("ERP 0.1-30 Hz 带通，关闭 KDE，分段 -0.2-0.8 s，基线 -0.2-0 s", profile, {})
    assert spec_off is not None
    assert spec_off["erp"]["aggregator"] == "mean"

    # Follow-up chat toggle off ("关闭 KDE")
    raw_path = _make_slow_wave_raw(tmp_path / "kde-toggle-raw.fif")
    store, ws = _service(tmp_path / "ws_chat")
    sess = ws.sessions.create()
    sid = sess["session_id"]
    ws.sessions.update_draft(sid, input=str(raw_path))
    created = ws.create_executions(sid, "对当前记录做 P300 ERP 预处理和统计")
    jid = created["runs"][0]["job_id"]
    runner = Runner(store)
    runner.run(jid, max_steps=20)
    for gate in ("review_ica", "stats_decisions", "report_final"):
        rev = store.load_review(jid, gate)
        if rev and rev.decision == "pending":
            rev.decide("accept", "tester", applied={"status": "signed_off"} if gate == "report_final" else {})
            store.save_review(rev)
            runner.run(jid, max_steps=20)
    res_off = run_chat_turn(ws, sid, "把试次聚合关闭 KDE，改回普通平均对比一下", use_model=False)
    assert res_off["mode"] == "fork_proposal"
    assert res_off["proposal"]["patch"] == {"erp": {"aggregator": "mean"}}

    # 2. MI ERD/ERS robust trial QC: flags extreme 20-40 Hz / power spike without dropping trials
    rng = np.random.default_rng(29)
    sfreq = 200.0
    times = np.arange(-0.5, 4.0, 1.0 / sfreq)
    n_t = len(times)
    n_trials = 10
    data = np.zeros((n_trials, 2, n_t), dtype=float)
    for i in range(n_trials):
        # Clean ~10 Hz alpha baseline that decreases mildly during task (0-4 s)
        env = np.where(times < 0.0, 1.0, 0.75)
        sig = 6e-6 * env * np.sin(2.0 * np.pi * 10.0 * times + rng.uniform(0, 2 * np.pi))
        data[i, 0] = sig + rng.normal(0, 1.0e-6, size=n_t)
        data[i, 1] = sig + rng.normal(0, 1.0e-6, size=n_t)

    # Inject a single massive EMG/high-frequency burst at trial index 3 inside task window
    burst = np.where((times >= 0.8) & (times <= 2.2), 180e-6 * np.sin(2.0 * np.pi * 24.0 * times), 0.0)
    data[3, 0] += burst
    data[3, 1] += burst

    events = np.column_stack([np.arange(n_trials) * 1000 + 100, np.zeros(n_trials, dtype=int), np.ones(n_trials, dtype=int)])
    ep = mne.EpochsArray(
        data,
        mne.create_info(["C3", "C4"], sfreq, "eeg"),
        events=events,
        tmin=-0.5,
        event_id={"left": 1},
        verbose=False,
    )

    res_on = erd_ers_curves(ep, channels=("C3", "C4"), conditions=["left"], robust_trials=True, mad_threshold=3.0)
    assert res_on["robust_trials"] is True
    assert 3 in res_on["trial_qc"]["left"]["outlier_indices"]
    c3_beta = res_on["curves"]["left"]["beta"]["C3"]
    assert c3_beta["n_trials"] == n_trials  # flagged only, NOT dropped
    assert c3_beta["n_outlier_trials"] >= 1
    assert c3_beta["mean_median_divergent"] is True
    assert c3_beta["mean_pct"] > c3_beta["median_pct"] * 3.0
    assert len(res_on["warnings"]) >= 1

    res_off_qc = erd_ers_curves(ep, channels=("C3", "C4"), conditions=["left"], robust_trials=False)
    assert res_off_qc["robust_trials"] is False
    assert res_off_qc["trial_qc"]["left"]["outlier_indices"] == []

    # 3. Export CSV carries both mean_pct and median_pct + outlier columns + warnings JSON
    store_mi, _ = _service(tmp_path / "ws_mi")
    plan_mi = Plan("JOB-mi", "mi", "motor_imagery")
    store_mi.create_job(plan_mi)
    store_mi.save_config("JOB-mi", {"identity": {"subject_id": "S01"}, "task": "motor"})
    ep_rel = "versions/EP-mi-epo.fif"
    ep_path = store_mi.job_dir("JOB-mi") / "work" / ep_rel
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    ep.save(ep_path, overwrite=True, verbose=False)
    from eeg_harness.core.objects import Artifact, sha256_file

    m_mi = store_mi.load_manifest("JOB-mi")
    art = Artifact("ART-ep", "epochs", ep_rel, sha256_file(ep_path), "build_epochs")
    m_mi.add(art)
    store_mi.save_manifest(m_mi)
    store_mi.activate("JOB-mi", "epochs", art)

    rep = export_mi_report(store_mi, ["JOB-mi"], tmp_path / "mi_out")
    df = pd.read_csv(Path(rep["directory"]) / "mi_erd_ers_summary.csv")
    assert {"mean_pct", "median_pct", "n_outlier_trials", "outlier_trial_indices", "mean_median_divergent"} <= set(df.columns)
    assert rep["summary"]["robust_trials"] is True
    assert rep["summary"]["total_outlier_trials"] >= 1
    assert len(rep["summary"]["warnings"]) >= 1
