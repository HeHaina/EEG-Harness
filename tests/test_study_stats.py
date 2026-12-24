# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Acceptance tests for pinned inputs, legacy-compatible measurement and inference."""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests

from eeg_harness.agent import stats_plan
from eeg_harness.application import study_stats
from eeg_harness.core.objects import Artifact, ArtifactManifest, Plan, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.core.study import StudyStore
from eeg_harness.measures.erp import measure_spec, measure_wave
from eeg_harness.stats.inference import review
from eeg_harness.tools.registry import run_study_tool


CONDITIONS = ["face_intact", "face_scr", "bld_intact", "bld_scr"]
REQUEST = {
    "measure": {"conditions": CONDITIONS, "rois": {"OT_L": ["P7"], "OT_R": ["P8"]},
                "windows": [{"name": "N170", "ms": [140, 200]}], "min_trials": 2},
    "contrast": {"weights": dict(zip(CONDITIONS, [1, -1, -1, 1]))},
    "inference": {"test": "one_sample_t"},
}


def make_member(jobs, i, missing=False, fs=100.0):
    jid = f"JOB-{i}"
    jobs.create_job(Plan(jid, "test", "test", []))
    conditions = CONDITIONS[:-1] if missing else CONDITIONS
    event_codes = np.repeat(np.arange(1, len(conditions) + 1), 3)
    values = np.array([4 + i / 5, 1.2, 2, 1.5])
    amplitudes = values[event_codes - 1]
    data = np.repeat(np.column_stack([amplitudes, amplitudes * -.9])[:, :, None],
                     int(fs * .4) + 1, axis=2) * 1e-6
    ep = mne.EpochsArray(data, mne.create_info(["P7", "P8"], fs, "eeg"),
                         events=np.c_[np.arange(len(data)) * 100, np.zeros(len(data), int), event_codes],
                         event_id=dict(zip(conditions, range(1, len(conditions) + 1))),
                         tmin=-0.1, verbose="ERROR")
    install_epochs(jobs, jid, ep, "ART-first")
    return {"job_id": jid, "identity": {"subject_id": f"PRIVATE-SUBJECT-{i}"}}


def install_epochs(jobs, jid, epochs, artifact_id):
    filename = f"{artifact_id}-epo.fif"
    path = jobs.job_dir(jid) / "work" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(path, overwrite=True, fmt="double", verbose="ERROR")
    art = Artifact(artifact_id, "epochs", filename, sha256_file(path))
    manifest = jobs.load_manifest(jid)
    manifest.add(art)
    jobs.save_manifest(manifest)
    jobs.activate(jid, "epochs", art)


def test_legacy_closed_window_and_peak_order():
    t = np.array([130., 140., 150., 160., 170.])
    wave = np.array([[0, -5, -1, -2, 0], [0, -1, -1, -7, 0]])
    spec = {"conditions": ["A"], "rois": {"ROI": ["P7", "P8"]},
            "windows": [{"name": "N170", "ms": [144, 158]}]}
    result = measure_wave(t, wave, [144, 158], measure_spec(spec))
    assert result["value"] == pytest.approx(-17 / 6)
    assert (result["t_start_ms"], result["t_end_ms"]) == (140., 160.)
    roi_peak = measure_wave(t, wave, [144, 158], measure_spec({**spec, "method": "peak", "polarity": "neg"}))
    assert roi_peak["value"] == -4.5
    assert roi_peak["latency_ms"] == 160.0
    assert "edge_peak" in roi_peak["flags"]
    chan_peak = measure_wave(t, wave, [144, 158], measure_spec({
        **spec, "method": "peak", "polarity": "neg", "peak": {"roi_order": "per_channel_then_average"}}))
    assert (chan_peak["value"], chan_peak["latency_ms"]) == (-6., 150.)


def test_subject_interaction_holm_and_replay(tmp_path):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    members = [make_member(jobs, i, missing=i == 6) for i in range(1, 7)]
    study = studies.create(members)
    sid = study["id"]
    assert studies.create(members[::-1])["id"] == sid
    output = study_stats.execute_request(studies, sid, REQUEST)
    assert output["status"] == "awaiting_stats_decisions"
    check = studies.get(sid, output["design_check_id"], "DC")
    assert check["payload"]["family"]["planned"] == 2
    assert check["payload"]["family"]["testable"] == 2
    assert check["payload"]["family"]["members"][0]["n"] == 5
    assert check["payload"]["excluded"][0]["subject_id"] == "PRIVATE-SUBJECT-6"
    assert "bld_scr" in " ".join(check["payload"]["excluded"][0]["reasons"])
    cid = check["id"]
    with pytest.raises(FileNotFoundError):
        run_study_tool(studies, "run_inference", sid, check_id=cid, review_id="RV-" + "0" * 24)
    rejection = review(studies, sid, cid, "reject")
    with pytest.raises(ValueError, match="实验者"):
        run_study_tool(studies, "run_inference", sid, check_id=cid, review_id=rejection["id"])
    approval = review(studies, sid, cid, "accept")
    result = run_study_tool(studies, "run_inference", sid, check_id=cid, review_id=approval["id"])
    rows = result["payload"]["rows"]
    metrics = studies.get(sid, output["metric_table_id"], "MT")
    df = pd.DataFrame(metrics["payload"]["rows"])
    df = df[(df.roi == "OT_L") & (df.subject_id != "PRIVATE-SUBJECT-6")].sample(frac=1, random_state=42)
    df["stimulus"], df["integrity"] = zip(*(condition.split("_") for condition in df.condition))
    anova = AnovaRM(df, "value", "subject_id", within=["stimulus", "integrity"]).fit()
    assert rows[0]["statistic"] ** 2 == pytest.approx(anova.anova_table.loc["stimulus:integrity", "F Value"])
    assert [r["p_adjusted"] for r in rows] == pytest.approx(multipletests([r["p"] for r in rows], method="holm")[1])
    shuffled = studies.put(sid, "MT", {**metrics["payload"], "rows": metrics["payload"]["rows"][::-1]},
                           output["measure_id"])
    reordered = run_study_tool(studies, "compute_contrast", sid, table_id=shuffled["id"],
                               contrast_spec_id=output["contrast_spec_id"])
    original = studies.get(sid, output["contrast_id"], "CT")
    assert reordered["payload"] == original["payload"]
    executed = study_stats.replay(studies, sid, output["measure_id"], output["contrast_spec_id"],
                                  output["inference_id"], approval["id"])
    assert executed["result_id"] == result["id"]
    points = run_study_tool(studies, "exploratory_pointwise", sid, contrast_id=output["contrast_id"])
    assert points["payload"]["status"] == "exploratory_uncorrected"
    assert Path(output["figure"]["path"]).is_file()


def test_model_draft_single_subject_and_updated_epochs(tmp_path, monkeypatch):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    member = make_member(jobs, 1)
    study = studies.create([member])
    sid = study["id"]

    def model(messages, **kwargs):
        import json
        assert kwargs["force_json"]
        assert "PRIVATE-SUBJECT" not in messages[1]["content"]
        assert "wave_uv" not in messages[1]["content"]
        assert str(tmp_path) not in messages[1]["content"]
        return {"model": "fixture", "content": json.dumps({
            "tool": "submit_stats_request", "arguments": REQUEST})}

    monkeypatch.setattr(stats_plan.llm, "chat", model)
    drafted = stats_plan.draft(studies, sid, "比较完整性效应")
    assert drafted["validation"]["status"] == "valid"
    assert studies.list(sid, "MS") == []
    output = study_stats.execute_request(studies, sid, drafted["draft"])
    assert output["status"] == "descriptive_only"
    rows = studies.get(sid, output["contrast_id"], "CT")["payload"]["rows"]
    assert rows[0]["n_trials"]["face_intact"] == 3
    old = studies.read_epochs(study["payload"]["members"][0])
    install_epochs(jobs, member["job_id"], old.drop([0], verbose="ERROR"), "ART-second")
    assert studies.stale(sid) == [member["job_id"]]
    assert study_stats.replay(studies, sid, output["measure_id"], output["contrast_spec_id"])[
        "contrast_id"] == output["contrast_id"]
    latest = studies.refresh(sid)
    assert latest["id"] != sid
    recalculated = study_stats.execute_request(studies, latest["id"], REQUEST)
    new_rows = studies.get(latest["id"], recalculated["contrast_id"], "CT")["payload"]["rows"]
    assert new_rows[0]["n_trials"]["face_intact"] == 2


def test_duplicate_record_and_mismatched_sampling_grid(tmp_path):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    a = make_member(jobs, 1)
    b = make_member(jobs, 2, fs=200.0)
    duplicate = studies.create([a, a])
    assert duplicate["payload"]["duplicates"][0]["reason"] == "same_file_hash"
    with pytest.raises(ValueError, match="重复"):
        study_stats.execute_request(studies, duplicate["id"], REQUEST)
    result = study_stats.execute_request(studies, studies.create([a, b])["id"], REQUEST)
    assert result["status"] == "incompatible"
    assert "时间网格" in result["reasons"][0]


def test_groups_require_explicit_mode_and_support_welch(tmp_path):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    members = []
    for i in range(1, 7):
        member = make_member(jobs, i)
        member["identity"]["group"] = "YA" if i <= 3 else "OA"
        members.append(member)
    sid = studies.create(members)["id"]
    pooled = dict(REQUEST)
    pooled["inference"] = {"test": "one_sample_t"}
    pending = study_stats.execute_request(studies, sid, pooled)
    assert pending["status"] == "needs_input"
    assert "合并后" in pending["reasons"][0]
    between = dict(REQUEST)
    between["inference"] = {"test": "welch_t", "group_mode": "between"}
    result = study_stats.execute_request(studies, sid, between)
    assert result["status"] == "awaiting_stats_decisions"
    approval = review(studies, sid, result["design_check_id"], "accept")
    inference_result = run_study_tool(
        studies, "run_inference", sid, check_id=result["design_check_id"],
        review_id=approval["id"])
    row = inference_result["payload"]["rows"][0]
    assert row["d"] is not None and row["dz"] is None
    assert row["mean_group_a"] != row["mean_group_b"]


def test_weighted_mean_is_descriptive_only_and_anova_is_study_tool(tmp_path):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    members = [make_member(jobs, i) for i in range(1, 5)]
    sid = studies.create(members)["id"]
    absolute = dict(REQUEST)
    absolute["contrast"] = {"kind": "weighted_mean",
                            "weights": {condition: 0.25 for condition in CONDITIONS}}
    absolute["inference"] = {"test": "one_sample_t"}
    pending = study_stats.execute_request(studies, sid, absolute)
    assert pending["status"] == "incompatible"
    assert "weighted_mean" in pending["reasons"][0]
    design = {"test": "rm_anova", "within": ["condition"], "correction": "gg"}
    request = {"measure": REQUEST["measure"], "anova": design}
    ready = study_stats.execute_request(studies, sid, request)
    assert ready["status"] == "awaiting_anova_review"
    with pytest.raises((ValueError, FileNotFoundError)):
        run_study_tool(studies, "run_anova", sid, metric_table_id=ready["metric_table_id"],
                       design=design, review_id="RV-" + "0" * 24)
    approval = study_stats.approve_anova(studies, sid, ready["metric_table_id"], design, "accept")
    anova = run_study_tool(studies, "run_anova", sid, metric_table_id=ready["metric_table_id"],
                           design=design, review_id=approval["id"])
    assert anova["payload"]["status"] == "inference_ready"
    assert any(row["effect"] == "condition" for row in anova["payload"]["rows"])


def test_model_repairs_local_validation_once(tmp_path, monkeypatch):
    jobs = JobStore(tmp_path)
    studies = StudyStore(jobs)
    sid = studies.create([make_member(jobs, 1)])["id"]
    calls = []

    def model(messages, **kwargs):
        import json
        calls.append(messages)
        if len(calls) == 1:
            bad = dict(REQUEST)
            bad["measure"] = dict(REQUEST["measure"], rois={"OT": ["Missing"]})
            return {"model": "fixture", "content": json.dumps(
                {"tool": "submit_stats_request", "arguments": bad})}
        return {"model": "fixture", "content": json.dumps(
            {"tool": "submit_stats_request", "arguments": REQUEST})}

    monkeypatch.setattr(stats_plan.llm, "chat", model)
    result = stats_plan.draft(studies, sid, "比较四个条件")
    assert result["attempts"] == 2
    assert result["validation"]["status"] == "valid"
    assert "Missing" in calls[1][1]["content"]
    assert "wave_uv" not in calls[1][1]["content"]
