"""Batch 2 verification: wideband_ica_anchor reuse & L0-L4 minimal-cost rework engine."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

from eeg_harness.application.cohort_state import ensure_cohort_state, get_adopted_slots
from eeg_harness.application.derive import classify_rework_tier, fork_run_with_patch
from eeg_harness.application.plan_composer import apply_composed_plan_to_job, normalize_plan_spec
from eeg_harness.application.sessions import submit_gate
from eeg_harness.cli import _service
from eeg_harness.core.objects import Plan
from eeg_harness.runtime.turn_tools import TurnTools


def _make_erp_fif(path: Path, *, seed: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ch_names = ["Fp1", "Fz", "Cz", "Pz", "C3", "C4", "O1", "O2", "HEO", "VEO"]
    ch_types = ["eeg"] * 8 + ["eog", "eog"]
    sfreq = 250.0
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 12e-6, size=(len(ch_names), int(sfreq * 45)))
    raw = mne.io.RawArray(data, mne.create_info(ch_names, sfreq, ch_types), verbose="ERROR")
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore", verbose="ERROR")
    onsets = np.arange(2.0, 42.0, 2.0)
    descs = ["11" if i % 2 == 0 else "22" for i in range(len(onsets))]
    raw.set_annotations(mne.Annotations(onsets, [0.0] * len(onsets), descs))
    raw.save(path, overwrite=True, verbose="ERROR")
    return path


def _executed_steps(store, job_id: str) -> list[str]:
    import json
    p = store.job_dir(job_id) / "events.jsonl"
    if not p.is_file():
        return []
    events = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    names = {step.id: step.name for step in store.load_plan(job_id).steps}
    return [names.get(ev["target"], ev["target"]) for ev in events if ev.get("action") == "step.started"]


def _run_completed_wideband_erp_job(ws, sid: str, raw_path: Path, subject_id: str, task: str, mid: str) -> str:
    spec = normalize_plan_spec(
        {
            "analysis_goal": "erp",
            "preprocess": {
                "filter": {"l_freq": 0.1, "h_freq": 30.0},
                "reference": "average",
                "run_ica": True,
                "ica": {"n_components": 4, "method": "fastica", "artifact_detector": "rule_based"},
            },
            "epoching": {
                "enabled": True,
                "tmin": -0.2,
                "tmax": 0.8,
                "baseline": [-0.2, 0.0],
                "conditions": {"target": ["11"], "standard": ["22"]},
                "qc_threshold_uv": 200.0,
            },
            "erp": {"aggregator": "kde"},
            "downstream_analyses": ["erp"],
            "deliverables": ["erp_figures"],
            "skip_intake_gate": False,
        }
    )
    assert spec["preprocess"]["wideband_ica_anchor"] is True

    jid = f"JOB-base-{subject_id}-{task}"
    plan = Plan(jid, "ERP 0.1-30Hz", "erp", parsed={"session_id": sid, "mode": "semi_auto"}, input_root=str(raw_path))
    cfg = {"identity": {"subject_id": subject_id}, "task": task, "mode": "semi_auto"}
    plan, cfg = apply_composed_plan_to_job(plan, cfg, spec)
    ws.store.create_job(plan)
    ws.store.save_config(jid, cfg)
    ws.sessions.link_run(sid, {"job_id": jid, "input_root": str(raw_path)}, mid)

    ws.runner.run_to_next_gate(jid)
    submit_gate(
        ws, sid, jid, "review_intake", "accept",
        {"source": "annotations", "conditions": {"target": ["11"], "standard": ["22"]}, "rename": {}, "drop": []},
        advance=True,
    )
    submit_gate(ws, sid, jid, "review_ica", "modify", {"remove": []}, advance=True)
    submit_gate(ws, sid, jid, "review_epochs", "accept", {"rejected_uids": []}, advance=True)
    assert ws.store.load_job(jid)["state"] == "completed"
    return jid


def test_manual_epochs_reopen_completed_job_and_publish_current_version(tmp_path):
    from eeg_harness.application.manual import ManualSaveService

    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    raw = _make_erp_fif(tmp_path / "input-raw.fif")
    mid = ws.sessions.add_message(sid, "user", "ERP")["message_id"]
    jid = _run_completed_wideband_erp_job(ws, sid, raw, "S01", "erp", mid)
    original = store.load_review(jid, "review_epochs")
    prior_steps = _executed_steps(store, jid)
    source = store.active_path(jid, "epochs")
    edited = mne.read_epochs(source, preload=True, verbose=False).drop([1])
    path = source.with_name("manual-epo.fif")
    edited.save(path, verbose=False)
    ManualSaveService(store).receipt(source, path, "epochs", {}, {"excluded_epochs": [1]}, jid,
                                     meta_extra={"n_epochs": len(edited)})
    pending = [card for card in ws.sessions.get(sid)["pending_cards"] if card["status"] == "pending"]
    assert len(pending) == 1 and pending[0]["card_id"] != original.review_id
    card = pending[0]
    assert card["gate"] == "review_epochs"
    assert card["evidence"]["artifact_id"] == store.active_id(jid, "epochs")
    assert card["evidence"]["n_epochs"] == len(edited)
    assert card["evidence"]["epoch_qc_uv"] == original.evidence["epoch_qc_uv"]
    assert ws.runner.run_to_next_gate(jid)["state"] == "awaiting_review"
    receipt = submit_gate(ws, sid, jid, "review_epochs", "accept", card_id=card["card_id"])
    assert receipt["job_state"] == "completed"
    rerun = _executed_steps(store, jid)[len(prior_steps):]
    assert "compute_erp" in rerun and not {"build_epochs", "ica_review", "preprocess"}.intersection(rerun)


def test_statistical_window_patch_replaces_named_intervals_without_changing_parent():
    import pytest
    from eeg_harness.application.derive import apply_record_patch
    from eeg_harness.application.record_patch import validate

    old = {"original": [0.25, 0.4]}
    cfg = {"epoch": {"tmin": -0.2, "tmax": 1}, "metric_windows": old,
           "study_report": {"windows": old, "conditions": ["left", "right"]}}
    patch = {"metric_windows": {"revised": [0.3, 0.5]}}
    validate(None, None, cfg, patch)
    revised = apply_record_patch(cfg, patch)
    assert revised["metric_windows"] == revised["study_report"]["windows"] == patch["metric_windows"]
    assert revised["study_report"]["conditions"] == ["left", "right"]
    assert cfg["study_report"]["windows"] == {"original": [0.25, 0.4]}
    for bad in ({}, {"w": [300, 500]}, {"w": [0, 0]}, {"w": [0, float("nan")]}, {"w": [False, 1]}):
        with pytest.raises(ValueError, match="metric_window"):
            validate(None, None, cfg, {"metric_windows": bad})


def test_classify_rework_tiers_l0_to_l4():
    assert classify_rework_tier({"plot_options"}) == "L0"
    assert classify_rework_tier({"erp"}) == "L1"
    assert classify_rework_tier({"mi", "feature_operators"}) == "L1"
    assert classify_rework_tier({"epoch_qc_uv"}) == "L2"
    assert classify_rework_tier({"resting"}) == "L2"
    assert classify_rework_tier({"ica"}) == "L3"
    assert classify_rework_tier({"filter"}) == "L4"
    assert classify_rework_tier({"filter", "epoch_qc_uv"}) == "L4"


def test_minimal_cost_rework_l0_l1_l2_l3_l4_with_wideband_ica_anchor(tmp_path):
    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    raw_1 = _make_erp_fif(tmp_path / "data" / "队列B_gonogo" / "S03" / "s03_gonogo-raw.fif", seed=3)
    raw_2 = _make_erp_fif(tmp_path / "data" / "队列A_1back" / "S03" / "s03_1back-raw.fif", seed=4)
    ws.sessions.update_draft(sid, input=str(tmp_path / "data"), worklist_paths=[str(raw_1), str(raw_2)])
    mid = ws.sessions.add_message(sid, "user", "双任务 ERP")["message_id"]

    j_gonogo = _run_completed_wideband_erp_job(ws, sid, raw_1, "S03", "gonogo", mid)
    j_1back = _run_completed_wideband_erp_job(ws, sid, raw_2, "S03", "1back", mid)
    ensure_cohort_state(ws, sid)
    other_plan_hash_before = store.load_plan(j_1back).plan_hash

    # L0: plot_options / deliverables update -> ZERO new jobs, ZERO DSP steps
    runs_before = len(ws.sessions.get(sid)["runs"])
    tools = TurnTools(ws, sid, "把图换成 Cz", mid)
    l0 = tools.update_deliverables({}, {"channel": "Cz"})
    assert l0["plot_options"]["channel"] == "Cz"
    assert len(ws.sessions.get(sid)["runs"]) == runs_before

    # L1: Switch ERP aggregator KDE -> mean on 0.1-30Hz wideband-anchored job
    # Must reuse reviewed epochs -> ZERO preprocess, ZERO ica_review, ZERO build_epochs!
    l1_fork = fork_run_with_patch(ws, sid, j_gonogo, {"erp": {"aggregator": "mean"}})
    l1_jid = l1_fork["job_id"]
    assert store.load_plan(l1_jid).parsed["rework_tier"] == "L1"
    ws.runner.run_to_next_gate(l1_jid)
    assert store.load_job(l1_jid)["state"] == "completed"
    l1_steps = _executed_steps(store, l1_jid)
    assert "preprocess" not in l1_steps
    assert "ica_review" not in l1_steps
    assert "build_epochs" not in l1_steps
    assert "compute_erp" in l1_steps
    from eeg_harness.runtime.cohort_gates import bindings
    assert bindings(store, [l1_jid])[l1_jid]["epoch_review"] == store.load_review(j_gonogo, "review_epochs").review_id

    from eeg_harness.pipeline.reuse import reviewed_epoch_source
    assert reviewed_epoch_source(store, l1_jid)[0] == j_gonogo
    from unittest.mock import patch
    with patch.object(store, "load_review", return_value=None):
        assert reviewed_epoch_source(store, l1_jid) is None

    # L2: Tighten S03::gonogo epoch_qc_uv -> 80 µV on 0.1-30Hz wideband-anchored job
    # Must reuse clean_raw -> ZERO preprocess, ZERO ica_review; pauses ONLY at review_epochs; S03::1back untouched!
    l2_fork = fork_run_with_patch(ws, sid, j_gonogo, {"epoch_qc_uv": 80.0, "epoch_qc_mode": "fixed"})
    l2_jid = l2_fork["job_id"]
    assert store.load_plan(l2_jid).parsed["rework_tier"] == "L2"
    ws.runner.run_to_next_gate(l2_jid)
    l2_steps = _executed_steps(store, l2_jid)
    assert "preprocess" not in l2_steps
    assert "ica_review" not in l2_steps
    assert "build_epochs" in l2_steps
    assert store.load_job(l2_jid)["state"] == "awaiting_review"
    assert store.load_review(l2_jid, "review_epochs").decision == "pending"
    actual = store.load_manifest(l2_jid).get(store.active_id(l2_jid, "epochs")).meta
    assert actual["qc_mode"] == "fixed" and actual["threshold_uv"] == 80.0
    original = mne.read_epochs(store.active_path(j_gonogo, "epochs"), preload=False, verbose=False)
    recut = mne.read_epochs(store.active_path(l2_jid, "epochs"), preload=False, verbose=False)
    assert recut.metadata.eh_event_uid.tolist() == original.metadata.eh_event_uid.tolist()
    assert store.load_review(l2_jid, "review_epochs").evidence["epoch_qc_uv"] == 80.0
    assert store.load_plan(j_1back).plan_hash == other_plan_hash_before
    assert any(s["adopted_job_id"] == j_1back for s in get_adopted_slots(ws, sid))

    # L3: Change ICA n_components -> 5 -> reuses preprocess raw, runs ica_review!
    l3_fork = fork_run_with_patch(ws, sid, j_gonogo, {"ica": {"n_components": 5, "method": "fastica", "artifact_detector": "rule_based"}})
    l3_jid = l3_fork["job_id"]
    assert store.load_plan(l3_jid).parsed["rework_tier"] == "L3"
    assert store.load_plan(l3_jid).parsed["reuse_preprocess"] is True
    ws.runner.run_to_next_gate(l3_jid)
    assert store.load_review(l3_jid, "review_ica").decision == "pending"
    l3_raw_art = store.load_manifest(l3_jid).get(store.active_id(l3_jid, "raw"))
    assert l3_raw_art.meta.get("reused_from_job") == j_gonogo

    # L4: Change bandpass from 0.1-30Hz to 1.0-30Hz -> turns off wideband_ica_anchor, re-runs full preprocess!
    l4_fork = fork_run_with_patch(ws, sid, j_gonogo, {"filter": {"l_freq": 1.0, "h_freq": 30.0}})
    l4_jid = l4_fork["job_id"]
    assert store.load_plan(l4_jid).parsed["rework_tier"] == "L4"
    assert store.load_config(l4_jid)["wideband_ica_anchor"] is False
    assert "review_ica" in store.load_plan(l4_jid).parsed["must_reconfirm_gates"]
    assert "review_epochs" in store.load_plan(l4_jid).parsed["must_reconfirm_gates"]
