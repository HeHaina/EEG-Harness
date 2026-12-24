# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
import copy
from pathlib import Path
from typing import Callable, Iterable

from .bundle import ReportBundle
from ..i18n import report_lang, tr
from .profile import ReportProfile
from .render_docx import render_docx
from .render_template import render_template


def render_bundle(bundle: ReportBundle, profile: ReportProfile, output: str | Path) -> Path:
    if profile.template_path:
        return render_template(bundle, profile.template_path, output)
    return render_docx(bundle, output)


def report_inputs(bundle):
    """Bind the external files actually needed to render this version."""
    from ..core.objects import sha256_file

    paths = [figure["path"] for figure in bundle.figures]
    paths.extend([bundle.profile.get("template_path"), bundle.signature.get("image_path")])
    return [sha256_file(Path(path)) if Path(path).is_file() else None for path in paths if path]


def sign_record_report(store, review):
    """Publish a separate reviewed version. Only the saved review makes it current."""
    from tempfile import TemporaryDirectory
    from ..core.objects import sha256_file
    from ..export.dl import publish
    from .render_html import render_html

    work = store.job_dir(review.job_id) / "work"
    expected = review.evidence["report_files"]
    for name in ("report_bundle.json", "report_preview.html", "draft.docx"):
        if sha256_file(work / name) != expected.get(name):
            raise ValueError("report_files_changed")
    bundle = ReportBundle.load(work / "report_bundle.json")
    inputs = report_inputs(bundle)
    if bundle.job_id != review.job_id or None in inputs or inputs != review.evidence["render_inputs"]:
        raise ValueError("report_inputs_changed")
    draft_hash = bundle.bundle_hash
    bundle.signature.update(status="SIGNED", review_id=review.review_id, actor=review.decided_by,
                            date=bundle.signature.get("date") or review.decided_at[:10])
    if review.note:
        bundle.test.setdefault("review_notes", []).append(review.note)
    if bundle.conclusion.get("text") == "本报告为草稿，需人工复核内容、选材与导出范围。":
        bundle.conclusion["text"] = ""
    bundle.trace["draft_hash"] = draft_hash
    bundle.freeze()
    with TemporaryDirectory(dir=work) as temp:
        folder = Path(temp) / "signed"
        folder.mkdir()
        bundle.save(folder / "report_bundle.json")
        render_html(bundle, folder / "report_preview.html")
        render_bundle(bundle, ReportProfile.from_dict(bundle.profile), folder / "report.docx")
        if report_inputs(bundle) != review.evidence["render_inputs"]:
            raise ValueError("report_inputs_changed")
        root = work / "signed"
        root.mkdir(exist_ok=True)
        result = publish(root, folder, {"review_id": review.review_id, "draft": draft_hash,
                                        "bundle_hash": bundle.bundle_hash})
    return result["manifest"]["sha256"]


def signed_record_report(store, job_id):
    from ..export.tables import _verified_report

    review = store.load_review(job_id, "report_final")
    if not review or review.decision != "accept" or not review.evidence.get("signed_report"):
        return None
    digest = review.evidence["signed_report"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("report_manifest_changed")
    work = store.job_dir(job_id) / "work"
    latest = next((item for item in reversed(store.load_manifest(job_id).artifacts)
                   if item.kind == "report" and not item.meta.get("superseded")), None)
    if not latest or latest.sha256 != review.evidence["report_files"]["draft.docx"]:
        raise ValueError("report_inputs_changed")
    folder = work / "signed" / digest
    manifest = _verified_report(folder, digest)
    if manifest["review_id"] != review.review_id:
        raise ValueError("report_manifest_changed")
    return folder / "report.docx"


def _safe_filename(name: str, fallback: str = "report.docx") -> str:
    """Keep batch output inside output_dir and usable on Windows."""
    raw = Path(str(name or fallback)).name
    raw = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw).strip(" .")
    return raw or fallback


def _unique_path(directory: Path, name: str) -> Path:
    candidate = directory / _safe_filename(name)
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    index = 2
    while True:
        candidate = directory / f"{stem} ({index}){suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def render_batch(bundles: Iterable[ReportBundle], profile: ReportProfile, output_dir: str | Path,
                filename: Callable[[ReportBundle], str] | None = None,
                excluded: Iterable[dict] | None = None) -> dict:
    out_dir = Path(output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for bundle in bundles:
        name = filename(bundle) if filename else profile.output.get("filename", "{job_id}.docx").format(
            patient_id=bundle.identity.get("patient_id", bundle.identity.get("name", bundle.job_id)),
            record_name=bundle.test.get("record_name", bundle.job_id), job_id=bundle.job_id)
        try:
            # Keep the source bundle untouched, but render a frozen copy with
            # the batch profile so every single-record report uses the same
            # institution, chapters, metric switches, and template.
            render_bundle_copy = ReportBundle.from_dict(copy.deepcopy(bundle.to_dict()))
            render_bundle_copy.profile = profile.to_dict()
            render_bundle_copy.freeze()
            path = render_bundle(render_bundle_copy, profile, _unique_path(out_dir, name))
            results.append({"job_id": bundle.job_id, "path": str(path),
                            "bundle_hash": bundle.bundle_hash,
                            "render_config_hash": profile.config_hash})
        except Exception as exc:
            failures.append({"job_id": bundle.job_id, "error": f"{type(exc).__name__}: {exc}"})
    excluded_rows = list(excluded or [])
    summary = {"profile_id": profile.profile_id, "config_hash": profile.config_hash,
               "generated": results, "failures": failures, "excluded": excluded_rows}
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "batch_report_profile.json").write_text(
        json.dumps(profile.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    lang = report_lang(profile)
    summary_bundle = ReportBundle(
        report_id="BATCH-REPORT", job_id="BATCH", profile=profile.to_dict(),
        identity={"patient_id": tr("批次", lang=lang)},
        test={"record_name": tr("批次汇总", lang=lang), "generated_count": len(results),
              "failure_count": len(failures), "excluded_count": len(excluded_rows)},
        metrics=[*results, *failures, *excluded_rows],
        conclusion={"text": tr("批次报告为草稿，纳入、待复核与失败记录需人工核对。", lang=lang)},
        signature={"status": "DRAFT", "doctor": "", "date": ""},
        trace={"config_hash": profile.config_hash, "bundle_count": len(results),
               "excluded_count": len(excluded_rows)},
    )
    summary_bundle.freeze()
    # A single-record institution template must never reshape the batch
    # summary.  Inherit presentation settings and identity only, then force
    # the built-in renderer.
    summary_profile = ReportProfile.from_dict({
        **profile.to_dict(include_hash=False),
        "template_path": "",
    })
    summary_bundle.profile = summary_profile.to_dict()
    summary_bundle.trace["config_hash"] = summary_profile.config_hash
    summary_bundle.freeze()
    # The summary has a stable name so rerunning a batch refreshes the same
    # review artifact instead of accumulating numbered summaries.
    render_docx(summary_bundle, out_dir / "batch_summary.docx")
    return summary
