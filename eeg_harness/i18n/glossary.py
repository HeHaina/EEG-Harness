# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Canonical English wording for the EEG vocabulary used across the interface.

Translating 2,500 strings one at a time produces five spellings of the same idea.
This table fixes the wording first, so a translation pass only has to be consistent
with a decision rather than invent one.

Usage::

    from eeg_harness.i18n.glossary import check_consistency
    for source, text in pairs:
        ...  # violations are (source, text, term, expected)

Terms flagged ``strict`` are enforced by ``tools/check_i18n.py``; the rest are
reference material for reviewers. ``分段`` is deliberately absent from the strict
set because the verb (epoching) and the noun (epochs) share one Chinese spelling;
the interface resolves that with ``ctx`` salts instead.
"""
from __future__ import annotations

from typing import Iterable, Mapping

GLOSSARY_VERSION = 1

#: ``Chinese term -> (canonical English, accepted variants, strict)``
TERMS: dict[str, tuple[str, tuple[str, ...], bool]] = {
    # acquisition and recording
    "通道": ("channel", ("channel",), True),
    "导联": ("lead", ("lead", "derivation"), False),
    "电极布局": ("montage", ("montage",), True),
    "采样率": ("sampling rate", ("sampling rate", "sample rate"), True),
    "触发": ("trigger", ("trigger",), False),
    "事件": ("event", ("event",), True),
    "原始数据": ("raw data", ("raw data",), False),
    # preprocessing
    "滤波": ("filtering", ("filter", "filtering"), True),
    "重参考": ("re-reference", ("re-reference", "rereference", "re reference"), True),
    "平均参考": ("average reference", ("average reference",), True),
    "降采样": ("downsampling", ("downsampling", "down-sampling"), False),
    "坏道": ("bad channel", ("bad channel",), True),
    "插值": ("interpolate", ("interpolat",), True),
    "伪迹": ("artifact", ("artifact", "artefact"), True),
    "基线": ("baseline", ("baseline",), True),
    "漂移": ("drift", ("drift",), False),
    # segmentation and averaging
    "分段窗": ("epoch window", ("epoch window",), False),
    "试次": ("trial", ("trial",), True),
    "条件": ("condition", ("condition",), True),
    "平均": ("average", ("average", "averaging"), False),
    "叠加": ("average", ("average", "averaging"), False),
    # decomposition
    "成分": ("component", ("component",), True),
    "独立成分分析": ("independent component analysis", ("independent component analysis", "ica"), True),
    "源空间": ("source space", ("source space",), False),
    "头皮": ("scalp", ("scalp",), False),
    # analysis
    "时频": ("time-frequency", ("time-frequency", "time frequency"), True),
    "地形图": ("topomap", ("topomap", "topographic map"), True),
    "波形": ("waveform", ("waveform",), True),
    "宽表": ("wide table", ("wide table",), True),
    "冻结列": ("frozen column", ("frozen column",), False),
    "校正": ("correction", ("correction", "corrected"), False),
    # gatekeeping and delivery
    "人工复核": ("human review", ("human review", "manual review"), True),
    "复核闸门": ("review gate", ("review gate",), True),
    "签发": ("sign off", ("sign off", "sign-off", "signoff", "signed off", "signs off"), True),
    "确认": ("confirm", ("confirm", "sign off", "sign-off", "signoff"), True),
    "应用": ("apply", ("apply", "applied", "application", "app"), True),
    "产物": ("artifact", ("artifact", "artifacts"), True),
    "溯源": ("provenance", ("provenance", "traceability"), False),
    "脱敏": ("de-identification", ("de-identification", "deidentification", "anonymiz"), False),
    "复现包": ("replay pack", ("replay pack", "replay package"), True),
    "流水线": ("pipeline", ("pipeline",), True),
    "统计": ("statistics", ("statistic",), True),
    "报告": ("report", ("report",), True),
}

#: Homographs that one Chinese spelling cannot separate; resolved with ``ctx``.
HOMOGRAPHS: dict[str, tuple[str, ...]] = {
    "确认": ("confirm", "sign off"),
    "分段": ("epoching", "epochs"),
    "平均": ("average", "mean"),
    "保存": ("save", "store"),
    "检查": ("check", "inspect"),
    "应用": ("apply", "application"),
}


def canonical(term: str) -> str | None:
    entry = TERMS.get(term)
    return entry[0] if entry else None


def accepted(term: str) -> tuple[str, ...]:
    entry = TERMS.get(term)
    return entry[1] if entry else ()


def strict_terms() -> tuple[str, ...]:
    return tuple(term for term, entry in TERMS.items() if entry[2])


def check_consistency(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str, str, str]]:
    """Return ``(source, translation, term, expected)`` for strict-term violations."""
    violations: list[tuple[str, str, str, str]] = []
    for source, text in pairs:
        if not isinstance(text, str) or not text:
            continue
        lowered = text.lower()
        for term in strict_terms():
            if term not in source:
                continue
            variants = accepted(term)
            if any(variant in lowered for variant in variants):
                continue
            violations.append((source, text, term, variants[0]))
    return violations


def coverage(pairs: Mapping[str, str]) -> dict[str, int]:
    """Count how many translations exist per language-neutral bucket."""
    return {"translated": sum(1 for v in pairs.values() if v), "total": len(pairs)}


__all__ = [
    "GLOSSARY_VERSION", "HOMOGRAPHS", "TERMS", "accepted", "canonical",
    "check_consistency", "coverage", "strict_terms",
]
