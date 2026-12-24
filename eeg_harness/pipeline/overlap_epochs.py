# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..i18n import tr

import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd


MEMBERSHIP_COLUMN = "eh_condition_ids"
EVENT_UID_COLUMN = "eh_event_uid"


def _tokens(value) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip() for item in value if str(item).strip()}
    return {item for item in re.split(r"[\s,;]+", str(value).strip()) if item}


def _uid(record_id: str, ordinal: int, sample: int, description: str) -> str:
    material = f"{record_id}|{ordinal}|{sample}|{description}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def build_epochs(raw, events: np.ndarray, annotation_event_id: dict[str, int], event_dict: dict,
                 record_id: str, tmin: float, tmax: float, baseline=None, reject_by_annotation: bool = True):
    """Build one epoch per source event; overlapping conditions live in metadata."""
    import mne

    reverse = {int(code): str(description) for description, code in annotation_event_id.items()}
    condition_tokens: dict[str, set[str]] = {}
    for mark, condition in event_dict.items():
        condition_tokens.setdefault(str(condition), set()).update(_tokens(mark))

    kept, rows = [], []
    by_sample: dict[int, int] = {}
    for ordinal, event in enumerate(np.asarray(events, dtype=int)):
        reader_code = int(event[2])
        description = reverse.get(reader_code, str(reader_code))
        identities = {description, str(reader_code)}
        memberships = sorted(name for name, tokens in condition_tokens.items() if identities & tokens)
        if not memberships:
            continue
        sample = int(event[0])
        if sample in by_sample:
            # Collapse coincident clinical annotations on the same sample into a single
            # epoch row while preserving the union of all condition memberships.
            idx = by_sample[sample]
            prev = rows[idx]
            merged_memberships = sorted(set(_memberships(prev[MEMBERSHIP_COLUMN])) | set(memberships))
            prev[MEMBERSHIP_COLUMN] = json.dumps(merged_memberships, ensure_ascii=False, separators=(",", ":"))
            prev_descs = [d for d in str(prev["eh_source_description"]).split(" | ") if d]
            if description not in prev_descs:
                prev_descs.append(description)
                prev["eh_source_description"] = " | ".join(prev_descs)
            prev["eh_duplicate_sample_count"] = int(prev.get("eh_duplicate_sample_count", 1)) + 1
            continue
        uid = _uid(record_id, ordinal, sample, description)
        by_sample[sample] = len(kept)
        kept.append(event)
        rows.append({EVENT_UID_COLUMN: uid, "eh_source_description": description,
                     "eh_reader_code": reader_code,
                     "eh_duplicate_sample_count": 1,
                     MEMBERSHIP_COLUMN: json.dumps(memberships, ensure_ascii=False, separators=(",", ":"))})
    if not kept:
        raise ValueError("no source events match the confirmed event mapping")
    kept_array = np.asarray(kept, dtype=int)
    unique_codes = sorted(set(kept_array[:, 2].tolist()))
    source_event_id = {reverse.get(code, f"source_{code}"): code for code in unique_codes}
    return mne.Epochs(raw, kept_array, event_id=source_event_id, tmin=float(tmin), tmax=float(tmax),
                      baseline=baseline, preload=True, metadata=pd.DataFrame(rows),
                      reject_by_annotation=reject_by_annotation)


def _memberships(value) -> list[str]:
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def metadata_column(epochs, name):
    """Read current columns and uniquely identifiable namespaced fields from older exports."""
    metadata = epochs.metadata
    if metadata is None:
        return None
    if name in metadata:
        return metadata[name]
    suffix = name.removeprefix("eh_")
    candidates = [
        col for col in metadata.columns
        if isinstance(col, str) and col.endswith("_" + suffix)
        and all(col.removesuffix(suffix) + peer in metadata for peer in ("condition_ids", "event_uid"))
    ]
    if len(candidates) > 1:
        raise ValueError(tr("无法区分旧分段中的多个事件元数据命名空间"))
    return metadata[candidates[0]] if candidates else None


def memberships_at(epochs, index):
    values = metadata_column(epochs, MEMBERSHIP_COLUMN)
    if values is not None:
        return _memberships(values.iloc[index])
    event_code = int(epochs.events[index, 2])
    return [name for name, code in epochs.event_id.items() if code == event_code]


def list_conditions(epochs) -> list[str]:
    values = metadata_column(epochs, MEMBERSHIP_COLUMN)
    if values is not None:
        names = {name for value in values for name in _memberships(value)}
        return sorted(names)
    return list(epochs.event_id.keys())


def select_condition_epochs(epochs, condition_id: str):
    values = metadata_column(epochs, MEMBERSHIP_COLUMN)
    if values is not None:
        mask = np.asarray([str(condition_id) in _memberships(value) for value in values], dtype=bool)
        return epochs[mask]
    if condition_id not in epochs.event_id:
        raise KeyError(f"condition not found: {condition_id}")
    return epochs[condition_id]


def condition_counts(epochs) -> dict[str, int]:
    return {name: len(select_condition_epochs(epochs, name)) for name in list_conditions(epochs)}


def save_condition_manifest(epochs, path: str | Path, record_id: str = "") -> Path:
    target = Path(path)
    payload = {"schema_version": 1, "record_id": record_id, "conditions": {}, "event_uids": []}
    uids = metadata_column(epochs, EVENT_UID_COLUMN)
    if uids is not None:
        payload["event_uids"] = uids.tolist()
    for condition in list_conditions(epochs):
        selected = select_condition_epochs(epochs, condition)
        selected_uids = metadata_column(selected, EVENT_UID_COLUMN)
        payload["conditions"][condition] = selected_uids.tolist() if selected_uids is not None else []
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
