# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Single-source-of-truth ICA & ICLabel parameter contract and L0/L1/L2 helpers."""
from __future__ import annotations

from typing import Any

ICLABEL_ALL_CLASSES: tuple[str, ...] = (
    "brain",
    "muscle artifact",
    "eye blink",
    "heart beat",
    "line noise",
    "channel noise",
    "other",
)

ICLABEL_ARTIFACT_CLASSES: tuple[str, ...] = (
    "eye blink",
    "muscle artifact",
    "heart beat",
    "line noise",
    "channel noise",
)

ICLABEL_DEFAULT_THRESHOLDS: dict[str, float] = {
    "eye blink": 0.80,
    "muscle artifact": 0.80,
    "heart beat": 0.80,
    "line noise": 0.80,
    "channel noise": 0.80,
}

ICLABEL_LABELS_ZH: dict[str, str] = {
    "brain": "脑电",
    "muscle artifact": "肌电",
    "eye blink": "眼电",
    "heart beat": "心电",
    "line noise": "工频",
    "channel noise": "通道噪声",
    "other": "其他",
}

VALID_ICA_METHODS: tuple[str, ...] = ("fastica", "infomax")
VALID_ARTIFACT_DETECTORS: tuple[str, ...] = ("rule_based", "mne_icalabel")


def normalize_n_components(value: Any) -> int | float:
    """Validate and normalize ICA n_components (integer >= 2 or float in (0, 1))."""
    if isinstance(value, bool):
        raise ValueError("invalid_ica_n_components")
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("%"):
            value = float(raw[:-1].strip()) / 100.0
        elif "." in raw:
            value = float(raw)
        else:
            value = int(raw)
    if isinstance(value, int):
        if value >= 2:
            return int(value)
        raise ValueError("invalid_ica_n_components")
    if isinstance(value, float):
        if 0.0 < value < 1.0:
            return float(value)
        if value.is_integer() and int(value) >= 2:
            return int(value)
    raise ValueError("invalid_ica_n_components")


def normalize_iclabel_thresholds(
    thresholds: dict[str, Any] | None,
    *,
    fill_defaults: bool = False,
) -> dict[str, float]:
    """Validate ICLabel per-class thresholds in [0, 1]."""
    out: dict[str, float] = dict(ICLABEL_DEFAULT_THRESHOLDS) if fill_defaults else {}
    if thresholds is None:
        return out
    if not isinstance(thresholds, dict):
        raise ValueError("invalid_iclabel_thresholds")
    alias = {
        "eog": "eye blink",
        "eye": "eye blink",
        "blink": "eye blink",
        "眼电": "eye blink",
        "emg": "muscle artifact",
        "muscle": "muscle artifact",
        "肌电": "muscle artifact",
        "ecg": "heart beat",
        "ekg": "heart beat",
        "heart": "heart beat",
        "心电": "heart beat",
        "line": "line noise",
        "工频": "line noise",
        "channel": "channel noise",
        "通道": "channel noise",
    }
    valid = set(ICLABEL_ARTIFACT_CLASSES)
    for k, v in thresholds.items():
        key = alias.get(str(k).strip().casefold(), str(k).strip().casefold())
        if key not in valid:
            raise ValueError(f"invalid_iclabel_class:{k}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"invalid_iclabel_threshold:{k}")
        fv = float(v)
        if fv > 1.0 and fv <= 100.0:
            fv = fv / 100.0
        if not (0.0 <= fv <= 1.0):
            raise ValueError(f"invalid_iclabel_threshold:{k}")
        out[key] = round(fv, 4)
    return out


def normalize_ica_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize an ICA config block using the single source of truth."""
    src = dict(raw or {})
    out: dict[str, Any] = {}
    if "n_components" in src and src["n_components"] is not None:
        out["n_components"] = normalize_n_components(src["n_components"])
    if "method" in src and src["method"] is not None:
        m = str(src["method"]).strip().lower()
        if m not in VALID_ICA_METHODS:
            raise ValueError(f"invalid_ica_method:{m}")
        out["method"] = m
    if "artifact_detector" in src and src["artifact_detector"] is not None:
        d = str(src["artifact_detector"]).strip().lower()
        if d in {"icalabel", "iclabel"}:
            d = "mne_icalabel"
        elif d in {"rule", "heuristic"}:
            d = "rule_based"
        if d not in VALID_ARTIFACT_DETECTORS:
            raise ValueError(f"invalid_artifact_detector:{d}")
        out["artifact_detector"] = d
    if "iclabel_thresholds" in src and src["iclabel_thresholds"] is not None:
        out["iclabel_thresholds"] = normalize_iclabel_thresholds(src["iclabel_thresholds"], fill_defaults=False)
    if "random_state" in src and src["random_state"] is not None:
        rs = src["random_state"]
        if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
            raise ValueError("invalid_ica_random_state")
        out["random_state"] = int(rs)
    if "fit_params" in src and src["fit_params"] is not None:
        if not isinstance(src["fit_params"], dict):
            raise ValueError("invalid_ica_fit_params")
        out["fit_params"] = dict(src["fit_params"])
    if "allow_fastica_with_iclabel" in src and src["allow_fastica_with_iclabel"] is not None:
        out["allow_fastica_with_iclabel"] = bool(src["allow_fastica_with_iclabel"])

    # Standard pairing: ICLabel expects extended Infomax decomposition unless explicitly forced
    if out.get("artifact_detector") == "mne_icalabel":
        if "method" not in out:
            out["method"] = "infomax"
        if out.get("method") == "infomax":
            fp = dict(out.get("fit_params") or {})
            fp.setdefault("extended", True)
            out["fit_params"] = fp
    elif out.get("method") == "infomax" and "fit_params" in out:
        out["fit_params"] = dict(out["fit_params"])
    return out


def recommend_from_iclabel_metrics(
    components: list[dict[str, Any]],
    thresholds: dict[str, float] | None,
    *,
    max_remove_ratio: float = 0.5,
) -> tuple[list[int], dict[int, dict[str, Any]]]:
    """L0 in-memory recommendation refresh using full 7-class ICLabel probabilities.

    Never refits ICA and never forks a job. Evaluates each component against every
    configured artifact threshold (using full 7-class `iclabel_probs` when available,
    falling back to winning `label`/`probability` otherwise).
    """
    eff = normalize_iclabel_thresholds(thresholds, fill_defaults=True) if thresholds is not None else dict(ICLABEL_DEFAULT_THRESHOLDS)
    n_comp = len(components)
    limit = max(0, int(n_comp * min(0.5, max(0.0, float(max_remove_ratio)))))
    hits: list[tuple[float, int]] = []
    reasons_by_idx: dict[int, dict[str, Any]] = {}

    for item in components:
        idx = int(item.get("component", 0))
        probs_map = item.get("iclabel_probs")
        matched: list[tuple[str, float, float]] = []
        if isinstance(probs_map, dict) and probs_map:
            for cls_name, thr in eff.items():
                p = float(probs_map.get(cls_name, 0.0))
                if p >= thr:
                    matched.append((cls_name, p, thr))
            matched.sort(key=lambda t: t[1], reverse=True)
            top_cls, top_p = max(
                ((str(k), float(v)) for k, v in probs_map.items()),
                key=lambda kv: kv[1],
            )
        else:
            top_cls = str(item.get("label") or "").casefold()
            top_p = float(item.get("probability") or 0.0)
            if top_cls in eff and top_p >= eff[top_cls]:
                matched.append((top_cls, top_p, eff[top_cls]))

        if matched:
            best_cls, best_p, best_thr = matched[0]
            hits.append((best_p, idx))
            reasons_by_idx[idx] = {
                "recommended": True,
                "matched_class": best_cls,
                "matched_label_zh": ICLABEL_LABELS_ZH.get(best_cls, best_cls),
                "matched_prob": best_p,
                "threshold": best_thr,
                "top_class": top_cls,
                "top_label_zh": ICLABEL_LABELS_ZH.get(top_cls, top_cls),
                "top_prob": top_p,
                "all_matches": matched,
            }
        else:
            reasons_by_idx[idx] = {
                "recommended": False,
                "matched_class": None,
                "matched_label_zh": "",
                "matched_prob": 0.0,
                "threshold": None,
                "top_class": top_cls,
                "top_label_zh": ICLABEL_LABELS_ZH.get(top_cls, top_cls),
                "top_prob": top_p,
                "all_matches": [],
            }

    hits.sort(key=lambda pair: (-pair[0], pair[1]))
    recommended = [idx for _, idx in hits[:limit]]
    rec_set = set(recommended)
    for idx, info in reasons_by_idx.items():
        if info["recommended"] and idx not in rec_set:
            info["recommended"] = False
            info["capped_by_limit"] = True
    return sorted(recommended), reasons_by_idx


def format_ica_spec_brief(cfg: dict[str, Any]) -> str:
    """Concise human summary of ICA configuration for plan receipts."""
    ica = cfg.get("ica") or {}
    n_req = ica.get("n_components", 15)
    n_str = f"{n_req * 100:.0f}%" if isinstance(n_req, float) and 0 < n_req < 1 else f"{n_req}"
    det = str(ica.get("artifact_detector") or "rule_based").lower()
    default_method = "infomax" if det in {"mne_icalabel", "icalabel", "iclabel"} else "fastica"
    method = str(ica.get("method") or default_method).lower()
    if det in {"mne_icalabel", "icalabel", "iclabel"} and method == "fastica" and not ica.get("allow_fastica_with_iclabel"):
        method = "infomax"
    is_extended = bool((ica.get("fit_params") or {}).get("extended")) or (
        method == "infomax" and det in {"mne_icalabel", "icalabel", "iclabel"}
    )
    method_label = "Infomax (extended)" if method == "infomax" and is_extended else ("Infomax" if method == "infomax" else "FastICA")
    if det in {"mne_icalabel", "icalabel", "iclabel"}:
        thrs = ica.get("iclabel_thresholds") or {}
        if thrs:
            t_txt = "、".join(
                f"{ICLABEL_LABELS_ZH.get(k, k)}≥{float(v):.2f}"
                for k, v in thrs.items()
            )
            return f"ICA 要求 {n_str} 成分 ({method_label} · ICLabel: {t_txt})"
        return f"ICA 要求 {n_str} 成分 ({method_label} · ICLabel 默认≥0.80)"
    return f"ICA 要求 {n_str} 成分 ({method_label} · 规则检测)"


def apply_iclabel_method_choice(patch_ica: dict[str, Any], *, detector: str, method: str, confirm_fastica=None) -> dict[str, Any]:
    """Ensure ICLabel pairs with Infomax(extended=True) unless user confirms FastICA."""
    out = dict(patch_ica or {})
    if detector == "mne_icalabel":
        if method == "fastica":
            allow = bool(confirm_fastica()) if callable(confirm_fastica) else False
            if allow:
                out["method"] = "fastica"
                out["allow_fastica_with_iclabel"] = True
                return out
        out["method"] = "infomax"
        fp = dict(out.get("fit_params") or {})
        fp["extended"] = True
        out["fit_params"] = fp
    elif method == "infomax":
        out["method"] = "infomax"
        fp = dict(out.get("fit_params") or {})
        fp.setdefault("extended", True)
        out["fit_params"] = fp
    else:
        out["method"] = method
    return out
