# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Export the installed analysis sources and frozen inputs, without bundling patient data."""

import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from importlib.metadata import distribution, version, PackageNotFoundError
from ..i18n import tr


def export_reproduction(store, jid, output):
    snap = store.snapshot(jid)
    records = (snap.get("input_manifest") or {}).get("records", [])
    if len(records) != 1 or not records[0].get("sha256"):
        raise ValueError(tr("需要单条已冻结且有 SHA256 的输入记录"))
    if any(
        a["step"] == "manual_edit" and a["kind"] in ("raw", "epochs", "evoked")
        for a in snap["manifest"]["artifacts"]
    ):
        raise ValueError(
            tr("该任务含手工保存的信号版本；当前脚本无法仅从原始数据重放该编辑")
        )
    root = Path(__file__).resolve().parents[1]
    req = []
    for pkg in (
        "numpy",
        "scipy",
        "pandas",
        "mne",
        "scikit-learn",
        "matplotlib",
        "Pillow",
        "python-docx",
        "docxtpl",
        "statsmodels",
        "autoreject",
        "PyWavelets",
        "mne-icalabel",
        "onnxruntime",
        "jinja2",
        "psutil",
        "openpyxl",
        "h5py",
        "pymatreader",
        "PySide6",
    ):
        try:
            req.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            pass
    plan = dict(snap["plan"])
    spec = dict(snap["spec"]) if snap["spec"] else None
    if spec and spec.get("subject_table"):
        raise ValueError(tr("此复现包只支持单条 EEG；不能带入独立的被试表"))
    if any(set(s["params"]) & {"metrics_path", "subject_table_path", "request"}
           for s in plan["steps"]):
        raise ValueError(tr("该任务依赖外部统计表，不能仅从一条 EEG 重放"))

    plan.update(raw_request="", input_root="", parsed={
        key: value for key, value in plan.get("parsed", {}).items()
        if key in {"guided", "object_type", "mode", "intake_proposal", "features",
                   "erp_components", "group"}
    })
    if spec:
        spec["frozen_by"] = None

    config = dict(snap["config"])
    for field in ("record_evidence", "provenance", "layers", "input_evidence_sha256"):
        config.pop(field, None)
    report = dict(config.get("report") or {})
    institution = dict(report.get("institution") or {})
    institution.update(name="", logo_path="")
    report.update(institution=institution, template_path="")
    if config.get("report"):
        config["report"] = report

    def frozen_review(review):
        applied = {key: value for key, value in review["applied"].items()
                   if key not in {"note", "notes", "reviewer", "decided_by"}}
        return {"gate": review["gate"], "decision": review["decision"], "applied": applied}

    snapshot = {
        "plan": plan, "config": config, "spec": spec,
        "reviews": [frozen_review(review) for review in snap["reviews"]],
        "input_manifest": {"records": [{"sha256": records[0]["sha256"]}]},
        "job": {"completed_steps": snap["job"]["completed_steps"]},
    }
    from .replay_entry import result_fingerprints

    receipt = next((a["meta"] for a in snap["manifest"]["artifacts"] if a["kind"]=="raw" and a["step"]=="reuse_clean_raw"),None)
    if receipt:
        snapshot["inherited_reviews"] = {
            key: frozen_review(receipt[key]) for key in ("review_intake", "review_ica")
        }
    reused_epochs = next((a["meta"] for a in snap["manifest"]["artifacts"]
                          if a["kind"] == "epochs" and a["step"] == "reuse_reviewed_epochs"), None)
    if reused_epochs:
        if reused_epochs.get("epoch_origin_step") != "epochs" or not reused_epochs.get("epoch_review"):
            raise ValueError(tr("该任务含手工保存的信号版本；当前脚本无法仅从原始数据重放该编辑"))
        snapshot.setdefault("inherited_reviews", {})["review_epochs"] = {
            "gate": "review_epochs", "decision": "accept", "applied": {}}
    snapshot["expected_results"] = result_fingerprints(store.job_dir(jid) / "work")
    source=Path(records[0]["path"]).resolve()
    from .replay_entry import companion_hashes
    snapshot["companions"] = companion_hashes(source)
    documents = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
    try:
        installed = distribution("eeg-harness")
        wheel_docs = {
            p.name: installed.locate_file(p)
            for p in (installed.files or ()) if "licenses" in p.parts and p.name in documents
        }
    except PackageNotFoundError:
        wheel_docs = {}
    checkout = root.parent
    license_files = [
        checkout / name if (checkout / name).is_file() else wheel_docs.get(name)
        for name in documents
    ]
    if not all(p and p.is_file() for p in license_files):
        raise ValueError(tr("缺少许可证或声明，不能复制分析源码"))

    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        from .facts import build_execution_facts
        for document in license_files:
            z.write(document, document.name)
        facts = build_execution_facts(store, jid)
        facts["ica"]["decided_by"] = None
        facts["epochs"] = {
            key: value for key, value in facts["epochs"].items()
            if key in {"n_epochs", "n_dropped", "tmin", "tmax", "baseline", "status"}
        }
        z.writestr("execution_facts.json", json.dumps(facts, ensure_ascii=False, indent=2))
        source_list = (root / "report" / "replay_sources.txt").read_text(encoding="utf8").splitlines()
        for rel in source_list:
            source_file = root / rel
            if not source_file.is_file() or source_file.is_symlink() or not source_file.resolve().is_relative_to(root):
                raise ValueError(tr("复现源码清单含缺失或外部文件：{rel}", rel=rel))
            z.write(source_file, "eeg_harness/" + rel)
        z.write(root / "report" / "replay_sources.txt", "eeg_harness/report/replay_sources.txt")
        z.writestr("snapshot.json", json.dumps(snapshot, ensure_ascii=False, indent=2))
        z.writestr("requirements.txt", "\n".join(req))
        z.write(root / "report" / "replay_entry.py", "reproduce.py")
        z.writestr(
            "README.txt",
            "Extract first. Install requirements in a separate Python environment. Run: python reproduce.py INPUT UNUSED_OUTPUT_DIR\nInclude sidecar files alongside the original input. Original recordings are not in the archive. Review the applied scientific labels and settings before sharing. Pending or rejected decisions stop the replay.",
        )
