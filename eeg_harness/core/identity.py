# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Confirmed acquisition identities and local evidence for duplicate detection."""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from .objects import object_hash
from ..i18n import tr


def source_key(path):
    return object_hash(os.path.normcase(str(Path(path).resolve())))


def pending_sources(root):
    """Index unresolved source groups without loading or modifying the EEG records."""
    path = Path(root) / "_worklist" / "source_reviews.json"
    if not path.exists():
        return {}
    reviews = json.loads(path.read_text(encoding="utf8"))
    return {key: group for group, row in reviews.items() if row["status"] == "pending" for key in row["sources"]}


def pending_source_jobs(store, jobs):
    pending = pending_sources(store.root)
    if not pending:
        return set()
    held = set()
    for job in jobs:
        if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job):
            raise ValueError(tr("无效的任务 ID"))
        records = (store.load_input_manifest(job) or {}).get("records") or []
        paths = [r["path"] for r in records if isinstance(r, dict) and r.get("path")]
        if not paths:
            paths = [store.load_plan(job).input_root]
        if any(path and source_key(path) in pending for path in paths):
            held.add(job)
    return held


def normalize_identity(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) - {"subject_id", "session_id", "group", "covariates"}:
        raise ValueError(tr("身份需要 subject_id，可另填 session_id、group、covariates"))
    result = {}
    for key in ("subject_id", "session_id", "group"):
        item = value.get(key)
        if item is not None and not isinstance(item, str):
            raise ValueError(tr("{key} 必须是文本", key=key))
        result[key] = (item or "").strip() or None
    if result["subject_id"] is None:
        raise ValueError(tr("请确认被试 ID"))
    covariates = value.get("covariates", {})
    if not isinstance(covariates, dict) or not all(isinstance(v, str) for v in covariates.values()):
        raise ValueError(tr("协变量必须为文本字段"))
    result["covariates"] = covariates
    return result


def identity_candidate(filename: str, table: str | Path | None = None, pattern: str = "") -> dict:
    """Explicit filename/key association takes priority over a regex proposal."""
    if table:
        with Path(table).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"filename", "subject_id"}.issubset(reader.fieldnames or []):
                raise ValueError(tr("被试表需要 filename、subject_id 两列"))
            matches = [row for row in reader if (row["filename"] or "").strip().casefold()
                       == Path(filename).name.casefold()]
        if len(matches) > 1:
            raise ValueError(tr("被试表中 {filename} 有多行", filename=filename))
        if matches:
            row = matches[0]
            return normalize_identity({
                **{key: row.get(key) for key in ("subject_id", "session_id", "group")},
                "covariates": {k: v for k, v in row.items()
                               if k and k not in {"filename", "subject_id", "session_id", "group"} and v},
            })
    match = re.search(pattern, Path(filename).stem) if pattern else None
    if match:
        return normalize_identity(match.groupdict())
    return {}


def record_evidence(path: Path, sha256: str, evidence: dict | None = None) -> dict:
    if evidence is None:
        from ..io.registry import read_raw
        from ..pipeline.intake import inspect
        raw = read_raw(path, preload=False, verbose="ERROR")
        try:
            evidence = inspect(raw)
        finally:
            raw.close()
    fs = evidence["sample_rate"]
    streams = evidence["streams"]
    event_source = "annotations" if streams.get("annotations") else next(
        (name for name, events in streams.items() if events), "annotations")
    events = sorted((str(code), round((sample - evidence["first_sample"]) * 1000 / fs))
                    for code, sample in streams.get(event_source, []))
    channels = sorted(ch["suggested"].casefold() for ch in evidence["channels"] if ch["type"] == "eeg")
    body = {"channels": channels, "duration_ms": round(evidence["duration_s"] * 1000),
            "events": [list(event) for event in events]}
    return {**body, "source": event_source, "sample_rate": fs, "sha256": sha256,
            "record_id": "REC-" + object_hash(body if events else {"file": sha256})[:20]}


def compare_sources(first: Path, second: Path) -> dict:
    """Summarize local acquisition evidence without inferring a subject identity."""
    from .objects import sha256_file

    pair = [record_evidence(path, sha256_file(path) if path.is_file() else "")
            for path in (first, second)]
    left, right = pair
    events = [sorted((ms, code) for code, ms in row["events"]) for row in pair]
    comparable = bool(events[0]) and len(events[0]) == len(events[1])
    return {
        "sample_rates_hz": [row["sample_rate"] for row in pair],
        "duration_ms": [row["duration_ms"] for row in pair],
        "eeg_channels": [len(row["channels"]) for row in pair],
        "common_normalized_eeg": len(set(left["channels"]) & set(right["channels"])),
        "event_sources": [row["source"].split(":")[0] for row in pair],
        "event_counts": [len(rows) for rows in events],
        "same_code_sequence": all(a[1] == b[1] for a, b in zip(*events)) if comparable else None,
        "max_onset_delta_ms": max(abs(a[0] - b[0]) for a, b in zip(*events)) if comparable else None,
        "same_file_hash": left["sha256"] == right["sha256"] if all(r["sha256"] for r in pair) else None,
    }


def duplicate_reason(a: dict, b: dict) -> str | None:
    if a["sha256"] and a["sha256"] == b["sha256"]:
        return "same_file_hash"
    if a["record_id"] == b["record_id"]:
        return "same_record_fingerprint"
    # Exporters can round annotation onsets to neighbouring samples.
    tolerance_ms = max(2.0, 1000 / min(a["sample_rate"], b["sample_rate"]))
    if (a["channels"] != b["channels"] or not a["channels"]
            or abs(a["duration_ms"] - b["duration_ms"]) > tolerance_ms
            or len(a["events"]) != len(b["events"]) or len(a["events"]) < 2):
        return None
    if all(ca == cb and abs(ta - tb) <= tolerance_ms
           for (ca, ta), (cb, tb) in zip(a["events"], b["events"])):
        return "matching_channels_duration_and_event_onsets"
    return None
