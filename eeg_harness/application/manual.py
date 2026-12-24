# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from typing import Any

from ..core.objects import Artifact, Event, new_id, now_iso, sha256_file
from ..core.store import atomic_write_json
from ..core.store import JobStore
from ..i18n import tr


_DOWNSTREAM = {
    "raw": ["preprocess", "artifact_removal", "epochs", "evoked", "metrics", "stats", "report"],
    "raw_ica": ["epochs", "evoked", "metrics", "stats", "report"],
    "epochs": ["evoked", "metrics", "stats", "report"],
    "evoked": ["measurement", "figure", "report"],
    "annotation": ["report"],
    "measurement": ["report"],
}


class ManualSaveService:
    def __init__(self, store: JobStore):
        self.store = store

    def receipt(self, source: str | Path, output: str | Path, object_type: str,
                params: dict, selections: dict, job_id: str | None = None,
                parents: list[str] | None = None, *, step_name: str = "manual_edit",
                meta_extra: dict | None = None) -> dict:
        source_path = Path(source).resolve()
        output_path = Path(output).resolve()
        down_key = "raw_ica" if (object_type == "raw" and step_name == "apply_ica") else object_type
        result = {
            "save_id": new_id("SAVE"),
            "record": str(source_path),
            "parameters": params,
            "selections": selections,
            "version": {
                "path": str(output_path),
                "sha256": sha256_file(output_path) if output_path.is_file() else "",
                "created_at": now_iso(),
            },
            "downstream_to_recompute": list(_DOWNSTREAM.get(down_key, [])),
        }
        if job_id:
            work = self.store.job_dir(job_id) / "work"
            try:
                relative = output_path.relative_to(work).as_posix()
            except ValueError:
                relative = "manual/" + output_path.name
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if output_path.is_file() and output_path != target:
                    target.write_bytes(output_path.read_bytes())
                    output_path = target
                    result["version"]["path"] = str(output_path)
            meta_payload = {"save_receipt": result, **(meta_extra or {})}
            artifact = Artifact(
                artifact_id=new_id("ART"), kind=object_type, path=relative,
                sha256=sha256_file(output_path) if output_path.is_file() else "",
                step=step_name, parents=parents or [],
                meta=meta_payload,
            )
            manifest = self.store.load_manifest(job_id)
            active = self.store.active_path(job_id, object_type) if object_type in ("raw", "epochs") else None
            plan = self.store.load_plan(job_id)
            if object_type == "raw" and step_name == "apply_ica":
                job = self.store.load_job(job_id)
                if job["state"] == "running":
                    raise ValueError(tr("请等待任务暂停再保存 ICA 剔除结果"))
                epoch_idx = next(
                    (i for i, step in enumerate(plan.steps)
                     if step.name in {"build_epochs", "epochs"} or step.gate == "review_epochs"),
                    len(plan.steps),
                )
                job["completed_steps"] = [s.id for s in plan.steps[:epoch_idx] if s.id in job["completed_steps"]]
                for step in plan.steps[:epoch_idx]:
                    if step.name in {"ica", "apply_ica", "ica_review"} and step.id not in job["completed_steps"]:
                        job["completed_steps"].append(step.id)
                job.pop("delivery", None)
                job["state"] = "awaiting_review"
                for step in plan.steps[epoch_idx:]:
                    if step.gate:
                        (self.store.job_dir(job_id) / "review" / f"{step.gate}.json").unlink(missing_ok=True)
                for old in manifest.artifacts:
                    if (
                        old.kind in {"epochs", "evoked", "metrics", "stats", "report", "cluster"}
                        or (old.kind == "event_evidence" and old.step == "epoch_quality")
                        or old.step in {"erp", "metrics", "describe_contrast", "report", "stats", "plot_gfp", "plot_itpc", "paradigm_features"}
                    ):
                        old.meta["superseded"] = True
                self.store.save_job(job)
            elif object_type == "epochs":
                legacy_ep = work / "epochs-epo.fif"
                matches_source = (
                    (active and active.resolve() == source_path)
                    or (not active and legacy_ep.is_file() and legacy_ep.resolve() == source_path)
                )
                if active and active.resolve() != source_path:
                    raise ValueError(tr("此分段已不是当前版本，请打开当前版本再保存"))
                if not matches_source and source_path != output_path:
                    raise ValueError(tr("此分段已不是当前版本，请打开当前版本再保存"))
                job = self.store.load_job(job_id)
                if job["state"] == "running":
                    raise ValueError(tr("请等待任务暂停再保存复核结果"))
                active_id = self.store.active_id(job_id, "epochs")
                slots = job.setdefault("active_artifacts", {})
                if active_id:
                    artifact.parents = [active_id]
                    previous = manifest.get(active_id)
                    if previous:
                        for key in ("threshold_uv", "qc_threshold_uv", "qc_mode"):
                            if key in previous.meta:
                                artifact.meta.setdefault(key, previous.meta[key])
                    # The primary branch may also be referenced by its named slot.
                    for slot, entry in slots.items():
                        if slot.startswith("epochs:") and entry.get("id") == active_id:
                            slots[slot] = {"id": artifact.artifact_id, "path": artifact.path}
                slots["epochs"] = {"id": artifact.artifact_id, "path": artifact.path}
                review = self.store.load_review(job_id, "review_epochs")
                index = next(
                    (i for i, step in enumerate(plan.steps)
                     if step.gate == "review_epochs" or step.name in {"build_epochs", "build_resting_epochs"}),
                    None,
                )
                if index is not None:
                    job["completed_steps"] = [s.id for s in plan.steps[:index + 1]
                                              if s.id in job["completed_steps"]]
                    for step in plan.steps[index + 1:]:
                        if step.gate:
                            (self.store.job_dir(job_id) / "review" / f"{step.gate}.json").unlink(missing_ok=True)
                else:
                    downstream_names = {"compute_erp", "compute_metrics", "run_stats", "generate_report"}
                    job["completed_steps"] = [s.id for s in plan.steps if s.name not in downstream_names and s.id in job["completed_steps"]]
                job.pop("delivery", None)
                if review:
                    job["state"] = "awaiting_review"
                    if index is not None:
                        job["current_step"] = plan.steps[index].id
                elif any(s.gate for s in plan.steps[(index + 1 if index is not None else 0):]):
                    job["state"] = "awaiting_review"
                for old in manifest.artifacts:
                    if old.step in {"erp", "metrics", "describe_contrast", "report", "stats", "plot_gfp", "plot_itpc","paradigm_features"}:
                        old.meta["superseded"] = True
            manifest.add(artifact)
            self.store.save_manifest(manifest)
            if object_type == "raw" and step_name == "apply_ica":
                self.store.activate(job_id, "raw", artifact)
                from ..core.objects import ReviewDecision
                removed = [int(i) for i in selections.get("removed_components", [])]
                kept = [int(i) for i in selections.get("kept_components", [])]
                rev = ReviewDecision(
                    new_id("REV"), job_id, "review_ica", str(source_path), "user",
                    {"action": "apply_ica"},
                    {"artifact_id": artifact.artifact_id},
                )
                rev.decide("modify", "user", note="workbench apply_ica", applied={"remove": removed, "keep": kept})
                self.store.save_review(rev)
            elif object_type == "epochs":
                if review:
                    # A pending card can account for a direct child by comparing physical trial IDs.
                    # A signed review or a second edit needs a fresh card bound to the new version.
                    if review.decision != "pending" or review.evidence.get("artifact_id") != active_id:
                        from ..core.objects import ReviewDecision
                        from ..pipeline.runner import epoch_review_details

                        proposal, evidence = epoch_review_details(manifest, slots, self.store.load_config(job_id) or {})
                        review = ReviewDecision(new_id("REV"), job_id, "review_epochs",
                                                str(source_path), "user", proposal, evidence)
                        self.store.save_review(review)
                self.store.save_job(job)
                if review:
                    from .sessions import publish_review

                    publish_review(self.store, plan, review)
            self.store.append_event(Event(now_iso(), job_id, "user", "manual.saved",
                                          target=artifact.artifact_id, detail=result))
            result["artifact_id"] = artifact.artifact_id
        return result


def views_root(store: JobStore | None = None) -> Path:
    home = store.root if store else Path(os.environ.get("EEG_HARNESS_HOME", Path(__file__).resolve().parents[2] / "runs"))
    return home.resolve() / "_views"


def annotation_path(source: str | Path, *, store: JobStore | None = None) -> Path:
    # Different recordings may have identical headers (e.g. multi-file formats).
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(Path(source).resolve())))).hexdigest()
    return views_root(store) / "annotations" / (key + ".json")


def load_annotations(source: str | Path, *, store: JobStore | None = None) -> list[dict]:
    path = annotation_path(source, store=store)
    if not path.exists():
        path = Path(str(source) + ".eeg-harness-annotations.json")
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("annotations") or [])


def save_annotations(source: str | Path, annotations: list[dict], display: dict,
                     job_id: str | None = None, store: JobStore | None = None) -> dict:
    source_path = Path(source).resolve()
    path = annotation_path(source_path, store=store)
    payload = {
        "source": str(source_path),
        "source_sha256": sha256_file(source_path) if source_path.is_file() else "",
        "annotations": annotations,
        "display": display,
        "updated_at": now_iso(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)
    result = dict(payload)
    if job_id and store:
        result["save_receipt"] = ManualSaveService(store).receipt(
            source_path, path, "annotation", {"display": display},
            {"annotations": annotations}, job_id=job_id)
    return result
