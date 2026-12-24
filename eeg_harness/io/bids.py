# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def find_bids_companions(eeg_path: str | Path) -> dict[str, Path]:
    """根据 *_eeg.<ext> 自动定位同级 *_events.tsv、*_channels.tsv、*_eeg.json 与根目录 participants.tsv。"""
    p = Path(eeg_path).resolve()
    stem = p.stem
    if not stem.endswith("_eeg"):
        return {}
    prefix = stem[:-4]
    found: dict[str, Path] = {}
    for key, suffix in (
        ("events", "_events.tsv"),
        ("channels", "_channels.tsv"),
        ("sidecar", "_eeg.json"),
    ):
        cand = p.with_name(prefix + suffix)
        if cand.is_file():
            found[key] = cand
    for parent in p.parents:
        part = parent / "participants.tsv"
        if (parent / "dataset_description.json").is_file() and part.is_file():
            found["participants"] = part
            break
    return found


def read_bids_events(
    events_tsv: Path, sfreq: float, first_samp: int
) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    with events_tsv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            onset = row.get("onset")
            label = row.get("trial_type")
            if label in (None, "", "n/a"):
                label = row.get("value")
            if not onset or onset == "n/a" or not label or label == "n/a":
                continue
            sample = round(float(onset) * sfreq) + first_samp
            rows.append((str(label).strip(), int(sample)))
    return rows


def read_bids_bad_channels(channels_tsv: Path) -> list[str]:
    bads: list[str] = []
    with channels_tsv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if str(row.get("status", "")).strip().lower() == "bad" and row.get("name"):
                bads.append(str(row["name"]).strip())
    return bads


def record_metadata(path):
    """BIDS entities and only the matching pseudonymous participant, never a cohort table."""
    import re

    p = Path(path)
    if not p.stem.endswith("_eeg"):
        return {}
    entities = dict(re.findall(r"(?:^|_)(sub|ses|task|run)-([A-Za-z0-9]+)", p.stem))
    part = find_bids_companions(p).get("participants")
    if part and entities.get("sub"):
        with part.open(encoding="utf-8-sig", newline="") as fp:
            entities["participant_listed"] = any(
                r.get("participant_id") == "sub-" + entities["sub"]
                for r in csv.DictReader(fp, delimiter="\t")
            )
    return entities
