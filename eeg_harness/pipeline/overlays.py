# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""非破坏性的坏道、坏段和坏试次 Overlay。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.objects import object_hash
from ..i18n import tr


OVERLAY_NAMES = {"bad_channels", "bad_intervals", "bad_trials"}


def overlay_hash(kind: str, values: Any, *, parents=None, author="user") -> str:
    if kind not in OVERLAY_NAMES:
        raise ValueError(tr("未知 Overlay 类型：{kind}", kind=kind))
    return object_hash({"kind": kind, "values": values,
                        "parents": list(parents or []), "author": author})


def save_overlay(work: str | Path, kind: str, values: Any, *, parents=None, author="user") -> Path:
    if kind not in OVERLAY_NAMES:
        raise ValueError(tr("未知 Overlay 类型：{kind}", kind=kind))
    payload = {"kind": kind, "values": values, "parents": list(parents or []), "author": author}
    payload["overlay_hash"] = overlay_hash(kind, values, parents=parents, author=author)
    path = Path(work) / "overlays" / f"{kind}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_overlay(work: str | Path, kind: str) -> dict[str, Any] | None:
    path = Path(work) / "overlays" / f"{kind}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.get("overlay_hash")
    body = {k: v for k, v in payload.items() if k != "overlay_hash"}
    if expected and expected != object_hash(body):
        raise ValueError(tr("Overlay 校验失败：{path}", path=path))
    return payload


def apply_overlay(raw, *, bad_channels=None, bad_intervals=None):
    """只在内存副本上应用 Overlay；原始/锚点文件不被改写。"""
    import mne
    out = raw.copy()
    if bad_channels:
        out.info["bads"] = sorted(set(out.info.get("bads", [])) | set(bad_channels))
    if bad_intervals:
        onsets = list(out.annotations.onset)
        durations = list(out.annotations.duration)
        descriptions = list(out.annotations.description)
        for start, stop in bad_intervals:
            onsets.append(float(start)); durations.append(float(stop - start)); descriptions.append("BAD_manual")
        out.set_annotations(mne.Annotations(onsets, durations, descriptions,
                                             orig_time=out.annotations.orig_time))
    return out
