# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0


def build_execution_facts(store, job_id: str) -> dict:
    snap = store.snapshot(job_id)
    job, plan, cfg = snap["job"], snap["plan"], snap.get("config") or {}
    completed = set(job.get("completed_steps") or [])
    step_map = {s["name"]: s["id"] in completed for s in plan["steps"]}
    reviews = {
        r["gate"]: r for r in snap.get("reviews") or [] if r["decision"] != "pending"
    }
    inherited=next((a["meta"] for a in snap["manifest"].get("artifacts",[]) if a["step"]=="reuse_clean_raw" and a["kind"]=="raw"),{})
    ica_rev = reviews.get("review_ica") or inherited.get("review_ica")
    epochs_art = next(
        (
            a
            for a in reversed(snap["manifest"].get("artifacts") or [])
            if a["kind"] == "epochs" and not (a.get("meta") or {}).get("superseded")
        ),
        None,
    )
    finished = {
        e.get("target"): e.get("detail", {}).get("detail", {})
        for e in snap["events"]
        if e["action"] == "step.finished"
    }
    actual = next(
        (finished.get(s["id"], {}) for s in plan["steps"] if s["name"] == "ica_review"),
        {},
    )
    arts = snap["manifest"].get("artifacts", [])
    raw_meta = next(
        (
            a["meta"]
            for a in reversed(arts)
            if a["step"] == "preprocess" and not a["meta"].get("superseded")
        ),
        {},
    )
    applied_meta = next(
        (
            a["meta"]
            for a in reversed(arts)
            if a["step"] == "apply_ica" and not a["meta"].get("superseded")
        ),
        {},
    )
    return {
        "job_id": job_id,
        "state": job["state"],
        "config_hash": snap["manifest"].get("trace", {}).get("config_hash")
        or cfg.get("config_hash", ""),
        "preprocess": {
            "executed": step_map.get("preprocess", False),
            "filter": (
                raw_meta.get("executed_filter", "unknown")
                if step_map.get("preprocess")
                else "not_run"
            ),
            "resample_hz": (
                raw_meta.get("resampled_to")
                if step_map.get("preprocess")
                else "not_run"
            ),
            "reference": (
                (
                    applied_meta.get("reference_applied", "average")
                    if applied_meta.get("reference_stage") == "post_ica"
                    else raw_meta.get("reference_applied", "unknown")
                )
                if step_map.get("preprocess")
                else "not_run"
            ),
            "reference_stage": cfg.get("reference_stage", "pre_ica"),
        },
        "ica": {
            "executed": step_map.get("apply_ica", False),
            "method": (
                actual.get("method", "unknown")
                if step_map.get("ica_review")
                else "not_run"
            ),
            "n_components": (
                (cfg.get("ica") or {}).get("n_components")
                if step_map.get("ica_review")
                else "not_run"
            ),
            "classifier": (
                actual.get("detector", "unknown")
                if step_map.get("ica_review")
                else "not_run"
            ),
            "actual_components": actual.get("n_components"),
            "removed_indices": (
                applied_meta.get(
                    "removed_components",
                    (snap["manifest"].get("trace") or {}).get("removed_components"),
                )
                if step_map.get("apply_ica")
                else "not_applied"
            ),
            "decided_by": ica_rev.get("decided_by") if ica_rev else None,
        },
        "epochs": (epochs_art.get("meta") if epochs_art else {"status": "not_run"}),
    }
