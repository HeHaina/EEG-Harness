# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pytest
from pathlib import Path

from docx import Document

from eeg_harness.config.resolver import resolve_config
from eeg_harness.core.objects import Plan, PlanStep, new_id
from eeg_harness.core.store import JobStore
from eeg_harness.pipeline.runner import Runner, create_job
from eeg_harness.report.bundle import ReportBundle
from eeg_harness.report.profile import ReportProfile
from eeg_harness.report.render_html import render_html
from eeg_harness.report.batch import render_batch


def test_config_layers_keep_leaf_provenance():
    resolved = resolve_config(
        {"filter": {"l_freq": 0.1, "h_freq": 30}},
        {"filter": {"h_freq": 20}},
        {"institution": {"name": "Lab"}},
        {"filter": {"l_freq": 1}},
    )
    assert resolved["filter"] == {"l_freq": 1, "h_freq": 20}
    assert resolved["provenance"]["filter.l_freq"] == "run_override"
    assert resolved["provenance"]["filter.h_freq"] == "paradigm_preset"
    assert resolved["provenance"]["institution.name"] == "institution_batch"


def test_bundle_html_is_replayable(tmp_path: Path):
    profile = ReportProfile.from_dict({"profile_id": "test", "chapters": ["identity", "metrics"],
                                       "metrics": {"mean": True}})
    bundle = ReportBundle("REPORT-1", "JOB-1", profile.to_dict(), identity={"patient_id": "S01"},
                          metrics=[{"condition": "A", "value": 1.25}])
    bundle.freeze()
    html = render_html(bundle)
    assert "S01" in html and "1.25" in html
    assert ReportBundle.from_dict(bundle.to_dict()).bundle_hash == bundle.bundle_hash


def test_metric_switches_and_batch_names_are_applied(tmp_path: Path):
    profile = ReportProfile.from_dict({
        "metrics": {"mean": True, "peak": False, "latency": False, "duration": False},
    })
    bundle = ReportBundle("REPORT-1", "JOB-1", profile.to_dict(),
                          identity={"patient_id": "S/01"},
                          metrics=[{"mean_uv": 1.0, "peak_uv": 2.0, "peak_latency_ms": 3.0}])
    bundle.freeze()
    assert bundle.display_metrics() == [{"mean_uv": 1.0}]
    summary = render_batch([bundle, bundle], profile, tmp_path,
                           filename=lambda _bundle: 'bad:name?.docx',
                           excluded=[{"job_id": "JOB-2", "state": "awaiting_review", "reason": "待人工复核"}])
    assert len(summary["generated"]) == 2
    assert len(summary["excluded"]) == 1
    assert (tmp_path / "bad_name_.docx").is_file()
    assert (tmp_path / "bad_name_ (2).docx").is_file()
    assert (tmp_path / "batch_summary.docx").is_file()


def test_batch_profile_is_applied_to_each_rendered_bundle(tmp_path: Path):
    source_profile = ReportProfile.from_dict({
        "institution": {"name": "旧机构", "title": "旧标题"},
        "chapters": ["identity", "metrics", "statistics"],
        "metrics": {"mean": True, "peak": True, "latency": True, "duration": False},
    })
    bundle = ReportBundle("REPORT-1", "JOB-1", source_profile.to_dict(),
                          identity={"patient_id": "S01"},
                          metrics=[{"mean_uv": 1.0, "peak_uv": 2.0, "peak_latency_ms": 3.0}])
    bundle.freeze()
    batch_profile = ReportProfile.from_dict({
        "institution": {"name": "批次机构", "title": "批次标题"},
        "chapters": ["metrics", "identity", "statistics"],
        "metrics": {"mean": True, "peak": False, "latency": False, "duration": False},
    })
    render_batch([bundle], batch_profile, tmp_path)
    doc = Document(tmp_path / "S01_JOB-1.docx")
    paragraphs = "\n".join(item.text for item in doc.paragraphs)
    table_text = "\n".join(cell.text for table in doc.tables for row in table.rows for cell in row.cells)
    assert "批次标题" in paragraphs
    assert "旧标题" not in paragraphs
    assert "mean_uv" in table_text and "peak_uv" not in table_text
    assert "统计结果" not in paragraphs


def test_approved_report_binds_draft_and_preserves_signed_version(tmp_path):
    from eeg_harness.application.sessions import submit_gate
    from eeg_harness.application.workspace import WorkspaceService
    from eeg_harness.report.batch import signed_record_report

    store = JobStore(tmp_path / "runs")
    workspace = WorkspaceService(store)
    sid = workspace.new_session()["session_id"]
    jid = new_id("JOB")
    plan = Plan(job_id=jid, raw_request="report", intent="report", parsed={"session_id": sid},
                steps=[PlanStep(id="report", name="generate_report", gate="report_final")])
    create_job(store, plan)
    workspace.sessions.link_run(sid, {"job_id": jid})
    assert workspace.runner.run(jid)["state"] == "awaiting_review"
    work = store.job_dir(jid) / "work"
    draft = work / "draft.docx"
    original = draft.read_bytes()
    draft.write_bytes(b"changed")
    with pytest.raises(ValueError, match="report_files_changed"):
        submit_gate(workspace, sid, jid, "report_final", "accept")
    assert store.load_review(jid, "report_final").decision == "pending"
    draft.write_bytes(original)
    submit_gate(workspace, sid, jid, "report_final", "accept")
    signed = signed_record_report(store, jid)
    assert draft.read_bytes() == original
    assert ReportBundle.load(signed.parent / "report_bundle.json").signature["status"] == "SIGNED"
    assert submit_gate(workspace, sid, jid, "report_final", "accept", mark_replay=True)["replayed"]
    assert signed_record_report(store, jid) == signed
    signed.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="report_files_changed"):
        signed_record_report(store, jid)
    workspace.runner.reopen_gate(jid, "report_final")
    assert signed_record_report(store, jid) is None


def test_runner_report_writes_bundle_and_preview(tmp_path: Path):
    store = JobStore(tmp_path / "runs")
    job_id = new_id("JOB")
    plan = Plan(job_id=job_id, raw_request="生成报告", intent="report",
                steps=[PlanStep(id="report", name="generate_report")])
    create_job(store, plan)
    work = store.job_dir(job_id) / "work"
    work.mkdir(parents=True)
    measure = work / "selected.json"
    measure.write_text(json.dumps({"mean_uv": 1.25}, ensure_ascii=False), encoding="utf-8")
    (work / "report_selection.json").write_text(json.dumps([{
        "artifact_id": "external:selected.json", "path": str(measure), "kind": "measurement",
        "chapter": "补充图表", "order": 0,
    }], ensure_ascii=False), encoding="utf-8")
    result = Runner(store).run(job_id)
    assert result["state"] == "completed"
    assert (work / "report_bundle.json").is_file()
    assert (work / "report_preview.html").is_file()
    text = "\n".join(p.text for p in Document(work / "draft.docx").paragraphs)
    assert "mean_uv" in text and "1.25" in text


@pytest.mark.parametrize("report_language,interface_language,heading,empty,page", [
    ("en", "zh-CN", "Basic information", "No data", "Page "),
    ("zh-CN", "en", "基本信息", "无数据", "第 "),
])
def test_report_language_is_independent_of_interface(tmp_path, report_language, interface_language, heading, empty, page):
    from docx import Document
    from eeg_harness.i18n import set_lang
    from eeg_harness.report.render_html import render_html
    from eeg_harness.report.render_docx import render_docx
    profile = ReportProfile.from_dict({"profile_id": "language-test", "report_lang": report_language, "chapters": ["identity", "signature"]})
    bundle = ReportBundle(report_id="REPORT-1", job_id="JOB-1", profile=profile.to_dict())
    bundle.freeze()
    try:
        set_lang(interface_language)
        html = render_html(bundle)
        path = render_docx(bundle, tmp_path / f"{report_language}.docx")
        doc = Document(path)
        assert heading in html and empty in html
        assert any(heading in paragraph.text for paragraph in doc.paragraphs)
        assert any(empty in paragraph.text for paragraph in doc.paragraphs)
        assert page in doc.sections[0].footer.paragraphs[0].text
    finally:
        set_lang("zh-CN")


def test_follow_interface_does_not_change_profile_hash_contract():
    from eeg_harness.core.objects import canonical_json, sha256_bytes
    profile = ReportProfile.from_dict({"profile_id": "compat"})
    body = profile.to_dict(include_hash=False)
    assert "report_lang" not in body
    assert profile.config_hash == sha256_bytes(canonical_json(body).encode("utf-8"))


def test_standalone_script_rebuilds_reviewed_epochs(tmp_path):
    import mne
    import numpy as np
    from zipfile import ZipFile
    from eeg_harness.core.objects import Artifact, Plan, PlanStep, ReviewDecision, sha256_file
    from eeg_harness.core.store import JobStore
    from eeg_harness.report.script_export import export_preprocessing

    store = JobStore(tmp_path / "runs")
    job = "JOB-eegh-test"
    state = store.create_job(Plan(job, "script export", "synthetic", steps=[PlanStep("apply", "apply_ica")]))
    state["completed_steps"] = ["apply"]
    store.save_job(state)
    work = store.job_dir(job) / "work"
    work.mkdir(exist_ok=True)
    raw = mne.io.RawArray(np.random.default_rng(19).normal(0, 1e-6, (3, 500)),
                          mne.create_info(["C3", "Cz", "C4"], 100, "eeg"), verbose="ERROR")
    raw.save(work / "data-raw.fif", verbose="ERROR")
    raw = mne.io.read_raw_fif(work / "data-raw.fif", preload=True, verbose="ERROR")
    fit = mne.preprocessing.ICA(n_components=2, random_state=2).fit(raw, verbose="ERROR")
    fit.save(work / "fit-ica.fif", verbose="ERROR")
    epochs = mne.Epochs(raw, np.array([[100, 0, 1], [300, 0, 1]]), {"A": 1}, -.1, .2,
                        baseline=(None, 0), preload=True, verbose="ERROR")
    epochs.save(work / "verified-epo.fif", verbose="ERROR")
    manifest = store.load_manifest(job)
    pre, fit_art, ep = [manifest.add(Artifact(a, kind, name, sha256_file(work / name), step, meta=meta))
                        for a,kind,name,step,meta in [
                            ("RAW-test", "raw", "data-raw.fif", "preprocess", {}),
                            ("FIT-test", "ica_fit", "fit-ica.fif", "ica", {}),
                            ("EP-test", "epochs", "verified-epo.fif", "epochs", {}),
                            ("RAW-applied", "raw", "data-raw.fif", "apply_ica", {"removed_components": []})]][:3]
    store.save_manifest(manifest)
    store.activate(job, "ica_fit", fit_art)
    store.activate(job, "epochs", ep)
    for gate in ("review_intake", "review_ica", "review_epochs"):
        review = ReviewDecision("REV-" + gate, job, gate)
        review.decide("accept", "test")
        store.save_review(review)
    path = export_preprocessing(store, job, tmp_path / "eegh.zip")
    with ZipFile(path) as pack:
        assert set(pack.namelist()) == {"eegh.py", "steps.md", "checkpoint-raw.fif"}
        assert b"import eeg_harness" not in pack.read("eegh.py")
    store.save_config(job, {"confirmed_intake": {"rename": {}, "drop": [], "conditions": {"A": [1]}}})
    source = work / "data-raw.fif"
    store.save_input_manifest(job, {"records": [{"path": str(source), "sha256": sha256_file(source)}]})
    from_source = export_preprocessing(store, job, tmp_path / "eegh-original.zip")
    with ZipFile(from_source) as pack:
        assert set(pack.namelist()) == {"eegh.py", "steps.md"}
        assert b"--source original_recording" in pack.read("steps.md")


def test_compact_report_includes_window_means_without_named_components(tmp_path):
    from eeg_harness.report.render_docx import render_docx

    profile = ReportProfile.from_dict({"chapters": ["metrics"], "layout": {"compact": True}})
    bundle = ReportBundle("REPORT-1", "JOB-1", profile.to_dict(),
                          test={"metric_windows": {"late": [0.3, 0.6]}},
                          metrics=[{"condition": name, "channel": "Cz", "window": "late",
                                    "n_trials": 20, "mean_uv": value}
                                   for name, value in [("standard", -1.25), ("target", 3.5)]])
    html = render_html(bundle)
    assert "300–600 ms" in html and "target" in html and "standard" in html
    doc = Document(render_docx(bundle, tmp_path / "mean.docx"))
    assert [cell.text for cell in doc.tables[0].rows[-1].cells] == [
        "target", "Cz", "late (300–600 ms)", "20", "3.5"]
    bundle.profile["metrics"]["mean"] = False
    assert not bundle.compact_metrics()


def test_compact_report_presents_readable_subject_and_reference_without_changing_bundle(tmp_path):
    from eeg_harness.report.render_docx import render_docx

    profile = ReportProfile.from_dict({"chapters": ["identity", "test"], "layout": {"compact": True}, "report_lang": "zh-CN"})
    bundle = ReportBundle("REPORT-1", "JOB-1", profile.to_dict(),
                          identity={"patient_id": "S01", "age": 0},
                          test={"reference": "average", "filter": {"h_freq": 30}})
    bundle.freeze()
    before = bundle.to_dict()
    html = render_html(bundle)
    assert "受试者编号" in html and "全脑平均参考" in html and "—–30 Hz" in html
    assert "patient_id" not in html
    doc = Document(render_docx(bundle, tmp_path / "brief.docx"))
    assert "受试者编号" in [cell.text for row in doc.tables[0].rows for cell in row.cells]
    assert any("全脑平均参考" in paragraph.text for paragraph in doc.paragraphs)
    assert bundle.to_dict() == before
    footer = doc.sections[0].footer.paragraphs[0]._p
    assert not footer.xpath("./w:fldChar | ./w:instrText")
    assert footer.xpath("./w:r/w:instrText")[0].text.strip() == "PAGE"
