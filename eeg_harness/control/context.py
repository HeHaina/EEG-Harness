# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read-only projections; no chat history or cached copy of job state."""

import re
import json
from pathlib import Path
from ..core.objects import object_hash, sha256_file
from ..core.study import StudyStore
from ..pipeline.overlays import OVERLAY_NAMES, load_overlay
from ..measures.erp import available_conditions


def job_path(store, job_id):
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", job_id):
        raise ValueError("invalid job")
    p = store.job_dir(job_id).resolve()
    if p.parent != store.root or not store.exists(job_id):
        raise ValueError("unknown job")
    return p


def intake(store, jid):
    cfg = store.load_config(jid) or {}
    decision = cfg.get("confirmed_intake") or {}
    r = store.load_review(jid, "review_intake")
    if not (
        r
        and r.decided_by == "user"
        and r.decision in ("accept", "modify")
        and decision
        and r.applied == decision
    ):
        return {}, None
    if cfg.get("input_evidence_sha256"):
        path = store.job_dir(jid) / "work/input_evidence.json"
        if not path.is_file() or sha256_file(path) != cfg["input_evidence_sha256"]:
            return {}, None
    return decision, r.review_id


def project(store, jid, aid=None, preload=False):
    import mne

    root = job_path(store, jid)
    studies = StudyStore(store)
    job = store.load_job(jid)
    aid = aid or store.active_id(jid, "epochs")
    dec, rid = intake(store, jid)
    overlay = object_hash(
        {k: load_overlay(root / "work", k) for k in sorted(OVERLAY_NAMES)}
    )
    reviews = {r.gate: r for r in store.load_reviews(jid)}
    refs = {
        "job_id": jid,
        "epochs_id": aid,
        "epochs_hash": None,
        "mapping_hash": object_hash(dec),
        "mapping_review": rid,
        "overlay_hash": overlay,
        "epoch_review": None,
    }
    ep = None
    labels = {}
    channels = {}
    limits = []
    if aid:
        art, path = studies._epochs_path(jid, aid)
        # Reject altered or unpinned data; check all FIF split files.
        hashes = studies._epoch_files(path)
        if not art.sha256 or hashes[path.name] != art.sha256:
            raise ValueError("epochs integrity failure")
        refs["epochs_hash"] = object_hash(hashes)
        ep = mne.read_epochs(path, preload=preload, verbose="ERROR")
        present = set(available_conditions(ep))
        labels = {
            f"C{i+1}": n
            for i, n in enumerate(sorted(dec.get("conditions", {})))
            if n in present
        }
        channels = {
            "E" + object_hash(n)[:12]: n
            for n, k in zip(ep.ch_names, ep.get_channel_types())
            if k == "eeg" and n not in ep.info["bads"]
        }
        limits = [float(ep.times[0] * 1000), float(ep.times[-1] * 1000)]
    base = object_hash(refs)
    er = reviews.get("review_epochs")
    legacy = (
        er
        and er.decided_by == "user"
        and er.decision == "accept"
        and aid
        and er.applied.get("artifact_id") == aid
        and er.applied.get("control_binding") == base
    )
    # A later rejection/pending review must invalidate an earlier local acceptance.
    local = store.load_review(jid, "control_" + base)
    admissible = not er or er.decision not in ("pending", "reject")
    if (
        admissible
        and local
        and local.decision == "accept"
        and local.decided_by == "user"
        and local.applied == {"binding": base}
    ):
        refs["epoch_review"] = local.review_id
    elif legacy:
        refs["epoch_review"] = er.review_id
    semantic = {
        "target",
        "standard",
        "left",
        "right",
        "both_fists",
        "both_feet",
        "rest",
        "靶刺激",
        "标准刺激",
        "MI_Right",
        "MI_Left",
        "Plan_Left",
        "Plan_Right",
        "Exec_Left",
        "Exec_Right",
    }

    # Only event counts and controlled code labels leave the host, never paths,
    # arbitrary annotation text, per-trial timestamps or subject metadata.
    def token(code):
        s = str(code)
        return (
            s
            if re.fullmatch(r"(?:[TSR]\s*)?\d{1,5}", s, re.I)
            else "mark-" + object_hash(s)[:8]
        )

    evidence = root / "work" / "input_evidence.json"
    counts = (
        json.loads(evidence.read_bytes()).get("counts", {})
        if evidence.is_file()
        else {}
    )
    public = {
        "refs": refs,
        "binding": base,
        "has_mapping": bool(rid),
        "epoch_reviewed": bool(refs["epoch_review"]),
        "conditions": {
            k: v if v.casefold() in {s.casefold() for s in semantic} else k
            for k, v in labels.items()
        },
        "event_counts": {
            (src if src == "annotations" else "stim-" + object_hash(src)[:8]): {
                token(k): int(n) for k, n in list(vals.items())[:128]
            }
            for src, vals in counts.items()
            if (src == "annotations" or src.startswith("stim:"))
            and isinstance(vals, dict)
        },
        "confirmed_codes": {
            k: [token(x) for x in dec["conditions"][v]] for k, v in labels.items()
        },
        "channels": {
            k: (
                v
                if re.fullmatch(r"(?:[A-Za-z]{1,3})(?:[0-9]{1,2}|z)\.{0,3}", v, re.I)
                else k
            )
            for k, v in channels.items()
        },
        "time_ms": limits,
        "reviews": {
            g: {"review_id": r.review_id, "decision": r.decision}
            for g, r in reviews.items()
            if g
            in {
                "review_epochs",
                "review_intake",
                "stats_decisions",
                "review_ica",
                "review_eog",
            }
        },
        "job_state": job["state"],
    }
    return public, ep, labels, channels


def inspect_context(store, *, job_id=None, study_id=None):
    if bool(job_id) == bool(study_id):
        raise ValueError("select exactly one scope")
    if job_id:
        return project(store, job_id)[0]
    studies = StudyStore(store)
    st = studies.load(study_id)
    checks = {
        d["id"]: {"verdict": d["payload"]["verdict"], "reviews": []}
        for d in studies.list(study_id, "DC")
    }
    for rv in studies.list(study_id, "RV"):
        if len(rv["parents"]) == 2 and rv["parents"][1] in checks:
            checks[rv["parents"][1]]["reviews"].append(
                {"review_id": rv["id"], "decision": rv["payload"]["decision"]}
            )
    return {
        "refs": {"study_id": study_id, "study_hash": st["sha256"]},
        "checks": checks,
        "stale": bool(studies.stale(study_id)),
        "member_count": len(st["payload"]["members"]),
        "duplicate_count": len(st["payload"]["duplicates"]),
    }
