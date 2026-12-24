# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pytest

from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.file_inspector import (
    MISSING_COMPANION,
    READABLE,
    inspect_file,
)
from eeg_harness.core.objects import object_hash
from eeg_harness.core.store import JobStore


def _raw(path: Path, name: str = "sample-raw.fif", n_channels: int = 4):
    sfreq = 100.0
    data = np.random.default_rng(42).normal(0, 1e-6, (n_channels, 400))
    info = mne.create_info([f"EEG{i + 1}" for i in range(n_channels)], sfreq, ["eeg"] * n_channels)
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(mne.Annotations([0.5, 1.5], [0.01, 0.01], ["1", "2"]))
    target = path / name
    raw.save(target, overwrite=True, verbose="ERROR")
    return raw, target


def test_fif_inspection_distinguishes_raw_epochs_and_evoked(tmp_path):
    raw, raw_path = _raw(tmp_path)
    raw_info = inspect_file(raw_path)
    assert raw_info.status == READABLE
    assert raw_info.object_type == "raw"
    assert raw_info.reader == "mne.io.read_raw_fif"
    assert "annotate" in raw_info.operations

    events = np.array([[50, 0, 1], [150, 0, 2]])
    epochs = mne.Epochs(raw, events, {"Target": 1, "NonTarget": 2}, tmin=-0.1,
                        tmax=0.2, baseline=None, preload=True, verbose="ERROR")
    epochs_path = tmp_path / "sample-epo.fif"
    epochs.save(epochs_path, overwrite=True, verbose="ERROR")
    epochs_info = inspect_file(epochs_path)
    assert epochs_info.object_type == "epochs"
    assert epochs_info.metadata["conditions"] == ["Target", "NonTarget"]
    assert "average" in epochs_info.operations

    evoked_path = tmp_path / "sample-evoked.fif"
    mne.write_evokeds(evoked_path, [epochs["Target"].average()], overwrite=True, verbose="ERROR")
    evoked_info = inspect_file(evoked_path)
    assert evoked_info.object_type == "evoked"
    assert "measure" in evoked_info.operations


def test_brainvision_missing_companion_has_specific_state(tmp_path):
    header = tmp_path / "record.vhdr"
    header.write_text("[Common Infos]\nDataFile=missing.eeg\nMarkerFile=missing.vmrk\n", encoding="utf-8")
    result = inspect_file(header)
    assert result.status == MISSING_COMPANION
    assert "missing.eeg" in result.reason
    assert result.object_type == "raw"


def test_sessions_hold_multiple_immutable_executions(tmp_path):
    store = JobStore(tmp_path / "runs")
    service = WorkspaceService(store)
    session = service.new_session()
    assert session["runs"] == [] and session["messages"] == []

    _raw(tmp_path, "one-raw.fif")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "profile_id": "p300_default",
        "values": {"filter": {"l_freq": 0.5, "h_freq": 20.0}},
    }), encoding="utf-8")
    service.sessions.update_draft(session["session_id"], input=str(tmp_path / "one-raw.fif"),
                                  config=str(config), mode="auto")
    summary = service.session_summary(session["session_id"])
    assert summary["data_understanding"]["value"] == ["raw"]
    assert summary["config"]["overrides"] == ["filter"]

    first = service.create_executions(session["session_id"], "只要分段结果")
    assert first["issues"] == []
    assert len(first["runs"]) == 1
    first_id = first["runs"][0]["job_id"]
    first_plan = store.load_plan(first_id)
    assert [s.name for s in first_plan.steps].count("ica_review") == 1
    assert "eog_rls" not in [s.name for s in first_plan.steps]
    assert all(s.gate is None for s in first_plan.steps)
    hash_body = first_plan.to_dict()
    hash_body["plan_hash"] = ""
    assert first_plan.plan_hash == object_hash(hash_body)
    assert store.load_config(first_id)["filter"]["l_freq"] == 0.5

    _raw(tmp_path, "two-raw.fif")
    service.sessions.update_draft(session["session_id"], input=str(tmp_path / "two-raw.fif"))
    second = service.create_executions(session["session_id"], "再换个窗口分析")
    assert len(second["runs"]) == 1
    assert store.load_plan(first_id).input_root.endswith("one-raw.fif")
    assert len(service.sessions.get(session["session_id"])["runs"]) == 2


def test_directory_records_become_independent_runs(tmp_path):
    store = JobStore(tmp_path / "runs")
    service = WorkspaceService(store)
    session = service.new_session()
    _raw(tmp_path, "a-raw.fif")
    _raw(tmp_path, "b-raw.fif")
    service.sessions.update_draft(session["session_id"], input=str(tmp_path))
    result = service.create_executions(session["session_id"], "整批只保存分段结果")
    assert len(result["runs"]) == 2
    assert len({run["input_root"] for run in result["runs"]}) == 2


def test_epochs_can_continue_without_raw_pipeline(tmp_path):
    raw, _ = _raw(tmp_path)
    events = np.array([[50, 0, 1], [150, 0, 2]])
    epochs = mne.Epochs(raw, events, {"Target": 1, "NonTarget": 2}, tmin=-0.1,
                        tmax=0.2, baseline=None, preload=True, verbose="ERROR")
    path = tmp_path / "input-epo.fif"
    epochs.save(path, overwrite=True, verbose="ERROR")

    service = WorkspaceService(JobStore(tmp_path / "runs"))
    session = service.new_session()
    service.sessions.update_draft(session["session_id"], input=str(path))
    result = service.create_executions(session["session_id"], "重新选条件做平均并画图")
    assert result["issues"] == []
    plan = service.store.load_plan(result["runs"][0]["job_id"])
    names = [step.name for step in plan.steps]
    assert "preprocess" not in names and "build_epochs" not in names
    assert names[0] == "compute_erp"


def test_epochs_continuation_executes_without_preprocessing(tmp_path):
    raw, _ = _raw(tmp_path)
    events = np.array([[50, 0, 1], [150, 0, 2]])
    epochs = mne.Epochs(raw, events, {"Target": 1, "NonTarget": 2}, tmin=-0.1,
                        tmax=0.2, baseline=None, preload=True, verbose="ERROR")
    path = tmp_path / "continue-epo.fif"
    epochs.save(path, overwrite=True, verbose="ERROR")
    store = JobStore(tmp_path / "runs")
    service = WorkspaceService(store)
    session = service.new_session()
    service.sessions.update_draft(session["session_id"], input=str(path), mode="auto", outputs=["erp"])
    result = service.create_executions(session["session_id"], "打开这个 epochs 文件，重新选条件做平均")
    job_id = result["runs"][0]["job_id"]
    job = service.runner.run(job_id)
    assert job["state"] == "completed", job.get("error")
    evoked_path = store.job_dir(job_id) / "work" / "evoked-Target.fif"
    assert evoked_path.exists()
    assert mne.read_evokeds(evoked_path, verbose="ERROR")[0].comment == "Target"
    assert not (store.job_dir(job_id) / "work" / "clean_raw.fif").exists()


def test_only_time_frequency_does_not_create_stats_or_report(tmp_path):
    from eeg_harness.agent.planner import parse_request

    parsed = parse_request("这个目录按我的 MI 配置处理，只输出时频图")
    names = parsed.steps
    assert "plot_itpc" not in names and "plot_gfp" not in names
    assert any("工作台" in warning for warning in parsed.warnings)
    assert "run_stats" not in names and "generate_report" not in names
    assert "compute_erp" not in names


def test_manual_single_step_is_not_marked_completed(tmp_path):
    from eeg_harness.core.objects import Plan, PlanStep, new_id
    from eeg_harness.pipeline.runner import Runner, create_job

    _raw(tmp_path, "single-raw.fif")
    store = JobStore(tmp_path / "runs")
    plan = Plan(job_id=new_id("JOB"), raw_request="手动逐步", intent="manual",
                input_root=str(tmp_path / "single-raw.fif"),
                steps=[PlanStep(id="step1", name="discover_records"),
                       PlanStep(id="step2", name="inspect_events")])
    create_job(store, plan, None)
    runner = Runner(store)
    job = runner.run(plan.job_id, max_steps=1)
    assert job["state"] == "running" and job["completed_steps"] == ["step1"]
    job = runner.run(plan.job_id, max_steps=1)
    assert job["state"] == "completed"


def test_selection_domains_and_artifact_refs_are_separate(tmp_path):
    service = WorkspaceService(JobStore(tmp_path / "runs"))
    session = service.new_session()
    sid = session["session_id"]
    service.sessions.select(sid, "data", ["raw-1"])
    service.sessions.select(sid, "analysis", ["condition-a"])
    service.sessions.select(sid, "report", ["figure-1"])
    selections = service.sessions.get(sid)["selections"]
    assert selections == {"data": ["raw-1"], "analysis": ["condition-a"], "report": ["figure-1"]}
    with pytest.raises(ValueError):
        service.sessions.add_artifact_ref(sid, {"path": "erp.png"})


def test_empty_input_is_corrupt(tmp_path):
    from eeg_harness.core.file_inspector import CORRUPT
    path = tmp_path / "empty.edf"
    path.touch()
    result = inspect_file(path)
    assert result.status == CORRUPT
    assert result.reason == "空文件（0 字节）"


def test_curry_companions_and_missing_parameter_header(tmp_path, monkeypatch):
    from eeg_harness.core import file_inspector
    path = tmp_path / "record.cdt"
    path.write_bytes(b"signal")
    parameter = tmp_path / "record.cdt.dpo"
    parameter.write_bytes(b"parameters")
    events = tmp_path / "record.ceo"
    events.write_bytes(b"events")
    monkeypatch.setattr(file_inspector, "_read_signal", lambda path: ("raw", "fake", {}))
    result = inspect_file(path)
    assert result.status == READABLE
    assert set(result.companions) == {str(parameter), str(events)}
    assert [Path(item.path) for item in file_inspector.inspect_directory(tmp_path, read=False)] == [path]
    def missing_dpa(path):
        raise FileNotFoundError("missing info")
    monkeypatch.setattr(file_inspector, "_read_signal", missing_dpa)
    result = inspect_file(path)
    assert result.status == MISSING_COMPANION and ".cdt.dpa" in result.reason
    from eeg_harness.intake.profiler import intake_profile_v2
    profile, _ = intake_profile_v2([result.to_dict()])
    row = profile["records"][0]
    assert row["missing_extensions"] == [".dpa"]
    assert row["companion_extensions"] == [".ceo", ".dpo"]
    parameter.unlink()
    def fail(path):
        raise ValueError("unreadable")
    monkeypatch.setattr(file_inspector, "_read_signal", fail)
    result = inspect_file(path)
    assert result.status == MISSING_COMPANION
    assert ".dpa" in result.reason and ".dpo" in result.reason


def test_biosemi_split_record_is_one_record(tmp_path):
    from eeg_harness.core.file_inspector import inspect_directory
    for name in ("data.bdf", "evt.bdf", "recordInformation.json"):
        (tmp_path / name).write_bytes(b"data")
    records = inspect_directory(tmp_path, read=False)
    assert len(records) == 1
    assert Path(records[0].path).name == "data.bdf"
    assert {Path(p).name for p in records[0].companions} == {"evt.bdf", "recordInformation.json"}


@pytest.mark.parametrize("header", [b"MATLAB 5.0 MAT-file", b"\x89HDF\r\n\x1a\n"])
def test_matlab_erp_file_is_a_matrix(tmp_path, header):
    path = tmp_path / "derived.erp"
    path.write_bytes(header + b"fixture")
    result = inspect_file(path)
    assert (result.object_type, result.format, result.operations) == ("matrix", "erp_mat", ["view"])
    assert "元数据" in result.reason
