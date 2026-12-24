# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""General-purpose declarative EEG analysis plan composer & cohort deliverable materializer.

Replaces hardcoded ERP-only pipelines with composable operator assembly driven by either
a strongly-typed LLM tool call (`compose_analysis_plan`) or deterministic local parsing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from ..core.objects import Plan, PlanStep, object_hash
from ..i18n import tr

VALID_GOALS = {"motor_imagery", "erp", "tfr", "resting", "connectivity", "preprocess_only", "custom"}
VALID_DOWNSTREAM = {"mi_erd_ers", "erp", "tfr", "psd", "wpli", "study_stats"}
VALID_DELIVERABLES = {
    "mi_erd_ers_figures",
    "erp_figures",
    "clean_raw",
    "tensor",
    "stats_table",
    "word_report",
    "mne_script", "psd_figures", "tfr_figures", "connectivity_figures", "feature_table_csv",
}

COMPOSE_PLAN_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compose_analysis_plan",
        "description": (
            "Compose and start an EEG analysis pipeline tailored strictly to what the user requested. "
            "Use this for ANY EEG paradigm (motor imagery, ERP, face/building, 1-back/Go-NoGo, TFR, resting-state, "
            "connectivity, clean-raw or DL tensor export). Only include downstream_analyses and deliverables the user "
            "explicitly asked for (NEVER add word_report or erp unless requested). Group multiple event codes freely "
            "(e.g. {'face': ['11','21','31','41'], 'building': ['51','52','53','54']}). If the user wrote epoch 0–4 s "
            "with baseline -0.5–0 s, expand tmin to -0.5 so the baseline is included."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "analysis_goal": {
                    "type": "string",
                    "enum": ["motor_imagery", "erp", "tfr", "resting", "connectivity", "preprocess_only", "custom"],
                },
                "preprocess": {
                    "type": "object",
                    "properties": {
                        "filter": {
                            "type": "object",
                            "properties": {
                                "l_freq": {"type": "number"},
                                "h_freq": {"type": "number"},
                            },
                            "required": ["l_freq", "h_freq"],
                            "additionalProperties": False,
                        },
                        "notch": {"type": "array", "items": {"type": "number"}},
                        "resample": {"type": "number"},
                        "reference": {"type": "string", "enum": ["average", "linked_mastoids", "none"]},
                        "exclude_channels": {"type": "array", "items": {"type": "string"}},
                        "run_ica": {"type": "boolean"},
                        "ica_n_components": {
                            "type": ["integer", "number"],
                            "description": "ICA component count (integer >= 2, e.g. 20 or 25) or explained variance ratio in (0, 1) (e.g. 0.99).",
                        },
                        "ica_method": {"type": "string", "enum": ["fastica", "infomax"]},
                        "artifact_detector": {"type": "string", "enum": ["rule_based", "mne_icalabel"]},
                        "iclabel_thresholds": {
                            "type": "object",
                            "description": "Optional per-class ICLabel suggestion thresholds in [0, 1], e.g. {'muscle artifact': 0.6, 'eye blink': 0.8}.",
                            "additionalProperties": {"type": "number"},
                        },
                        "wideband_ica_anchor": {"type": "boolean"},
                        "wideband_filter": {
                            "type": "object",
                            "properties": {
                                "l_freq": {"type": "number"},
                                "h_freq": {"type": "number"},
                            },
                            "required": ["l_freq", "h_freq"],
                            "additionalProperties": False,
                        },
                    },
                    "additionalProperties": False,
                },
                "erp": {
                    "type": "object",
                    "properties": {
                        "aggregator": {"type": "string", "enum": ["kde", "mean", "trimmed_mean"]},
                    },
                    "additionalProperties": False,
                },
                "mi": {
                    "type": "object",
                    "properties": {
                        "robust_trials": {"type": "boolean"},
                        "mad_threshold": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
                "epoching": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "tmin": {"type": "number"},
                        "tmax": {"type": "number"},
                        "baseline": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "plot_window": {
                            "description": "Display interval in seconds, within the epoch.",
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "conditions": {
                            "type": "object",
                            "description": "Map each condition name to a list of string event codes, e.g. {'face': ['11','21','31','41'], 'building': ['51','52','53','54']}.",
                            "additionalProperties": {"type": "array", "items": {"type": "string"}},
                        },
                        "branches": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "branch_id": {"type": "string"},
                                    "tmin": {"type": "number"},
                                    "tmax": {"type": "number"},
                                    "baseline": {"type": "array", "items": {"type": "number"}},
                                    "event_map": {
                                        "type": "object",
                                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                                    },
                                },
                                "required": ["branch_id", "tmin", "tmax", "baseline", "event_map"],
                                "additionalProperties": False,
                            },
                        },
                        "qc_mode": {"type": "string", "enum": ["adaptive", "fixed"]},
                        "qc_threshold_uv": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
                "subjects": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "tasks": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "task": {"type": "string"},
                                        "record": {"type": "string"},
                                        "event_map": {
                                            "type": "object",
                                            "additionalProperties": {"type": "array", "items": {"type": "string"}},
                                        },
                                    },
                                    "required": ["task", "record", "event_map"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["id", "tasks"],
                        "additionalProperties": False,
                    },
                },
                "excluded_records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "record": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["record"],
                        "additionalProperties": False,
                    },
                },
                "downstream_analyses": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["mi_erd_ers", "erp", "tfr", "psd", "wpli", "study_stats"]},
                },
                "deliverables": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "mi_erd_ers_figures",
                            "erp_figures",
                            "clean_raw",
                            "tensor",
                            "stats_table",
                            "word_report",
                            "mne_script", "psd_figures", "tfr_figures", "connectivity_figures", "feature_table_csv",
                        ],
                    },
                },
                "plot_options": {
                    "type": "object",
                    "description": "ERP and MI display. Use channel for one electrode or channels for the entire ordered list. Time limits in milliseconds.",
                    "properties": {
                        "channel": {"type": "string"},
                        "channels": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True},
                        "tmin_ms": {"type": "number"}, "tmax_ms": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
                "study_report": {
                    "type": "object",
                    "description": "Supply conditions (ordered contrast pair), channels (array of all statistical channels, e.g. [Cz, Pz]), windows (seconds by name), topography_window_ms [start,end], and n_permutations. Never put task names at the top level of study_report; put per-task overrides under tasks: {'<task_id>': {'conditions': [...], 'channels': [...], 'windows': {...}}}. plot_options only controls figures. Include every requested statistical channel in each applicable protocol.",
                    "properties": {
                        "conditions": {"type": "array", "items": {"type": "string"}},
                        "channels": {"type": "array", "items": {"type": "string"}},
                        "windows": {"type": "object"},
                        "topography_window_ms": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "n_permutations": {"type": "integer", "minimum": 1},
                        "tasks": {"type": "object"},
                    },
                },
                "resting": {"type":"object", "properties":{"win_len_s":{"type":"number"},"overlap":{"type":"number"},"reject_by_annotation":{"type":"boolean"},"edge_trim_s":{"type":"number"}}, "additionalProperties":False},
                "feature_operators": {"type":"object", "additionalProperties":{"type":"object"}},
                "operator_nodes": {"type":"array", "items":{"type":"object", "properties":{"operator":{"type":"string"},"parameters":{"type":"object"}},"required":["operator"],"additionalProperties":False}},
                "skip_intake_gate": {"type": "boolean"},
                "notes": {"type": "string"},
            },
            "required": ["analysis_goal", "preprocess"],
            "additionalProperties": False,
        },
    },
}


def _coerce_code_list(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if raw is None:
        return []
    return [str(raw).strip()]


def normalize_plot_options(options):
    if not isinstance(options, dict) or options.keys() - {"channel", "channels", "tmin_ms", "tmax_ms"}:
        raise ValueError("unsupported_delivery_change")
    result = dict(options)
    if "channels" in result:
        names = result["channels"]
        if ("channel" in result or not isinstance(names, list) or not names
                or any(not isinstance(ch, str) or not ch.strip() for ch in names)):
            raise ValueError("invalid_plot_channels")
        if len({ch.strip().casefold() for ch in names}) != len(names):
            raise ValueError("duplicate_plot_channel")
        result["channels"] = [ch.strip() for ch in names]
    if "channel" in result:
        if not isinstance(result["channel"], str) or not result["channel"].strip():
            raise ValueError("invalid_plot_channel")
        result["channel"] = result["channel"].strip()
    for key in ("tmin_ms", "tmax_ms"):
        if key in result and (type(result[key]) not in (int, float) or not math.isfinite(result[key])):
            raise ValueError("invalid_plot_window")
    if result.get("tmin_ms", -math.inf) >= result.get("tmax_ms", math.inf):
        raise ValueError("invalid_plot_window")
    return result


def normalize_plan_spec(raw: dict[str, Any], *, text: str = "") -> dict[str, Any]:
    """Validate and normalize an AnalysisPlanSpec without silently dropping user parameters."""
    if not isinstance(raw, dict):
        raise ValueError("plan_spec must be an object")

    goal = str(raw.get("analysis_goal") or "custom").strip().lower()
    if goal not in VALID_GOALS:
        raise ValueError(f"Unsupported analysis_goal: {goal}")

    prep_in = dict(raw.get("preprocess") or {})
    prep: dict[str, Any] = {}
    if "filter" in prep_in and prep_in["filter"] is not None:
        flt = prep_in["filter"]
        if not isinstance(flt, dict) or flt.get("l_freq") is None or flt.get("h_freq") is None:
            raise ValueError("preprocess.filter requires numeric l_freq and h_freq")
        lo, hi = float(flt["l_freq"]), float(flt["h_freq"])
        if not (0.0 <= lo < hi):
            raise ValueError(f"Invalid bandpass range: {lo}..{hi} Hz")
        prep["filter"] = {"l_freq": lo, "h_freq": hi}
    if prep_in.get("notch"):
        prep["notch"] = [float(v) for v in prep_in["notch"] if float(v) > 0]
    if prep_in.get("resample") is not None:
        rs = float(prep_in["resample"])
        if rs <= 0:
            raise ValueError("preprocess.resample must be > 0")
        prep["resample"] = rs
    ref = str(prep_in.get("reference") or "average").strip().lower()
    if ref == "mastoids":
        ref = "linked_mastoids"
    if ref not in {"average", "linked_mastoids", "none"}:
        raise ValueError(f"Unsupported reference: {ref}")
    prep["reference"] = ref
    if prep_in.get("exclude_channels"):
        prep["exclude_channels"] = list(dict.fromkeys(str(c).strip() for c in prep_in["exclude_channels"] if str(c).strip()))
    prep["run_ica"] = bool(prep_in.get("run_ica", True))
    from .ica_spec import normalize_ica_config
    ica_raw = dict(prep_in.get("ica") or {})
    if prep_in.get("ica_n_components") is not None:
        ica_raw["n_components"] = prep_in["ica_n_components"]
    if prep_in.get("ica_method") is not None:
        ica_raw["method"] = prep_in["ica_method"]
    if prep_in.get("artifact_detector") is not None:
        ica_raw["artifact_detector"] = prep_in["artifact_detector"]
    if prep_in.get("iclabel_thresholds") is not None:
        ica_raw["iclabel_thresholds"] = prep_in["iclabel_thresholds"]
    ica_norm = normalize_ica_config(ica_raw)
    if ica_norm:
        prep["ica"] = ica_norm

    ep_in = dict(raw.get("epoching") or {})
    ep_enabled = bool(ep_in.get("enabled", goal != "preprocess_only"))
    ep: dict[str, Any] = {"enabled": ep_enabled}
    auto_notes: list[str] = []

    wb_disabled = (prep_in.get("wideband_ica_anchor") is False) or bool(
        re.search(r"(?:关闭|不用|禁用|取消)\s*(?:ICA\s*)?(?:频带|宽带)锚定|no\s+wideband\s+anchor", str(text or ""), re.I)
    )
    wb_flt_in = prep_in.get("wideband_filter")
    if prep["run_ica"] and prep.get("filter") and float(prep["filter"]["l_freq"]) < 1.0 and not wb_disabled:
        prep["wideband_ica_anchor"] = True
        if isinstance(wb_flt_in, dict) and wb_flt_in.get("l_freq") is not None and wb_flt_in.get("h_freq") is not None:
            wb_flt = {"l_freq": float(wb_flt_in["l_freq"]), "h_freq": float(wb_flt_in["h_freq"])}
        else:
            wb_flt = {"l_freq": 1.0, "h_freq": max(40.0, float(prep["filter"]["h_freq"]))}
        prep["wideband_filter"] = wb_flt
        auto_notes.append(
            tr(
                "ICA 在 {wlo}–{whi} Hz 拟合，分析回到 {alo}–{ahi} Hz。",
                wlo=f"{wb_flt['l_freq']:g}",
                whi=f"{wb_flt['h_freq']:g}",
                alo=f"{prep['filter']['l_freq']:g}",
                ahi=f"{prep['filter']['h_freq']:g}",
            )
        )
    elif prep_in.get("wideband_ica_anchor") is True and isinstance(wb_flt_in, dict):
        if wb_flt_in.get("l_freq") is not None and wb_flt_in.get("h_freq") is not None:
            prep["wideband_ica_anchor"] = True
            prep["wideband_filter"] = {"l_freq": float(wb_flt_in["l_freq"]), "h_freq": float(wb_flt_in["h_freq"])}
    elif wb_disabled:
        prep["wideband_ica_anchor"] = False

    erp_in = dict(raw.get("erp") or {})
    erp_out: dict[str, Any] = {}
    if erp_in.get("aggregator") in {"kde", "mean", "trimmed_mean"}:
        erp_out["aggregator"] = str(erp_in["aggregator"])

    mi_in = dict(raw.get("mi") or {})
    mi_out: dict[str, Any] = {}
    if "robust_trials" in mi_in and mi_in["robust_trials"] is not None:
        mi_out["robust_trials"] = bool(mi_in["robust_trials"])
    if mi_in.get("mad_threshold") is not None and float(mi_in["mad_threshold"]) > 0:
        mi_out["mad_threshold"] = float(mi_in["mad_threshold"])

    if ep_enabled:
        branches = list(ep_in.get("branches") or [])
        norm_branches: list[dict[str, Any]] = []
        for b in branches:
            bid = str(b.get("branch_id") or "").strip()
            b_tmin, b_tmax = float(b["tmin"]), float(b["tmax"])
            b_bl = b.get("baseline")
            if isinstance(b_bl, (list, tuple)) and len(b_bl) == 2:
                bl = [float(b_bl[0]), float(b_bl[1])]
                if bl[0] < b_tmin:
                    b_tmin = bl[0]
            else:
                bl = None
            if b_tmin >= b_tmax:
                raise ValueError(f"Invalid branch epoch window for {bid}: {b_tmin}..{b_tmax}")
            emap = {str(k): _coerce_code_list(v) for k, v in (b.get("event_map") or {}).items() if _coerce_code_list(v)}
            if not bid or not emap:
                raise ValueError("Each epoch branch requires branch_id and non-empty event_map")
            norm_branches.append({"branch_id": bid, "tmin": b_tmin, "tmax": b_tmax, "baseline": bl, "event_map": emap})

        if norm_branches:
            ep["branches"] = norm_branches
            ep["tmin"] = norm_branches[0]["tmin"]
            ep["tmax"] = norm_branches[0]["tmax"]
            ep["baseline"] = norm_branches[0]["baseline"]
            merged_conds: dict[str, list[str]] = {}
            for b in norm_branches:
                merged_conds.update(b["event_map"])
            ep["conditions"] = merged_conds
        else:
            tmin = ep_in.get("tmin")
            tmax = ep_in.get("tmax")
            bl_raw = ep_in.get("baseline")
            bl = [float(bl_raw[0]), float(bl_raw[1])] if isinstance(bl_raw, (list, tuple)) and len(bl_raw) == 2 else None
            if tmin is not None and tmax is not None:
                lo, hi = float(tmin), float(tmax)
                # Smart non-blocking baseline expansion (e.g. user wrote "0-4 s, baseline -0.5-0 s")
                if bl is not None and bl[0] < lo:
                    ep.setdefault("plot_window", [lo, hi])
                    lo = bl[0]
                    auto_notes.append(
                        tr("分段窗已按基线自动扩展为 {lo}~{hi} s（基线 {blo}~{bhi} s）。",
                           lo=f"{lo:g}", hi=f"{hi:g}", blo=f"{bl[0]:g}", bhi=f"{bl[1]:g}")
                    )
                if lo >= hi:
                    raise ValueError(f"Invalid epoch window: {lo}..{hi}")
                ep["tmin"] = lo
                ep["tmax"] = hi
                if bl is not None:
                    ep["baseline"] = bl
            if ep_in.get("plot_window") and len(ep_in["plot_window"]) == 2:
                ep["plot_window"] = [float(ep_in["plot_window"][0]), float(ep_in["plot_window"][1])]
            conds = {
                str(k).strip(): _coerce_code_list(v)
                for k, v in (ep_in.get("conditions") or {}).items()
                if str(k).strip() and _coerce_code_list(v)
            }
            if conds:
                ep["conditions"] = conds

        qc_mode = str(ep_in.get("qc_mode") or ("fixed" if ep_in.get("qc_threshold_uv") is not None else "adaptive")).strip().lower()
        if qc_mode not in {"adaptive", "fixed"}:
            raise ValueError("invalid_epoch_qc_mode")
        ep["qc_mode"] = qc_mode
        qc_uv = ep_in.get("qc_threshold_uv")
        if qc_uv is not None and (type(qc_uv) not in (float, int) or not 0 < qc_uv < float("inf")):
            raise ValueError("invalid_epoch_threshold")
        ep["qc_threshold_uv"] = float(qc_uv) if qc_uv is not None else 200.0

    downstream = [str(x).strip().lower() for x in (raw.get("downstream_analyses") or []) if str(x).strip().lower() in VALID_DOWNSTREAM]
    deliverables = [str(x).strip().lower() for x in (raw.get("deliverables") or []) if str(x).strip().lower() in VALID_DELIVERABLES]

    # Strictly honor requested deliverables — never silently add word_report, erp, or MI figures on preprocess_only!
    no_figures_req = bool(re.search(r"不要图|只要清洗|只做预处理|仅预处理|preprocess\s*only", str(text or ""), re.I))
    if goal == "preprocess_only" or no_figures_req:
        if goal == "preprocess_only":
            downstream = [d for d in downstream if d not in {"mi_erd_ers", "erp"}]
        deliverables = [d for d in deliverables if d not in {"mi_erd_ers_figures", "erp_figures"}]
        if not deliverables:
            deliverables.append("clean_raw")
    else:
        if not downstream and not deliverables:
            if goal == "motor_imagery":
                downstream.append("mi_erd_ers")
            elif goal == "erp":
                downstream.append("erp")
            elif goal == "tfr":
                downstream.append("tfr")
            elif goal == "resting":
                downstream.append("psd")
            elif goal == "connectivity":
                downstream.append("wpli")
        elif not downstream:
            if "mi_erd_ers_figures" in deliverables:
                downstream.append("mi_erd_ers")
            elif "erp_figures" in deliverables:
                downstream.append("erp")
        if "mi_erd_ers" in downstream and "mi_erd_ers_figures" not in deliverables:
            deliverables.append("mi_erd_ers_figures")

    if raw.get("study_report"):
        from ..export.tables import report_options
        protocol = raw["study_report"]
        if not isinstance(protocol, dict) or not isinstance(protocol.get("tasks", {}), dict):
            raise ValueError("invalid_study_report")
        report_options(protocol)
        for task_spec in protocol.get("tasks", {}).values():
            report_options(task_spec)
    options = normalize_plot_options(raw.get("plot_options", {}))
    if ep.get("plot_window"):
        start, end = ep["plot_window"]
        if not ep.get("tmin", -math.inf) <= start < end <= ep.get("tmax", math.inf):
            raise ValueError("plot_window_outside_epochs_seconds")
        for key, seconds in zip(("tmin_ms", "tmax_ms"), (start, end)):
            options.setdefault(key, seconds * 1000)
    if options:
        options = normalize_plot_options(options)
        if ep.get("tmin") is not None and ep.get("tmax") is not None:
            low, high = ep["tmin"] * 1000, ep["tmax"] * 1000
            if not low <= options.get("tmin_ms", low) < options.get("tmax_ms", high) <= high:
                raise ValueError("plot_window_outside_epochs_ms")
    subjects = list(raw.get("subjects") or [])
    resting = dict(raw.get("resting") or {})
    feature_operators = dict(raw.get("feature_operators") or {})
    excluded_records = list(raw.get("excluded_records") or [])

    has_explicit_conds = bool(ep.get("conditions") or subjects)
    skip_intake = bool(raw.get("skip_intake_gate", has_explicit_conds or not ep_enabled))

    return {
        "analysis_goal": goal,
        "preprocess": prep,
        "epoching": ep,
        **({"erp": erp_out} if erp_out else {}),
        **({"mi": mi_out} if mi_out else {}),
        "subjects": subjects,
        **({"resting": resting} if resting else {}),
        **({"feature_operators": feature_operators} if feature_operators else {}),
        "excluded_records": excluded_records,
        "downstream_analyses": list(dict.fromkeys(downstream)),
        "deliverables": list(dict.fromkeys(deliverables)),
        **({"plot_options": options} if options else {}),
        "study_report": raw.get("study_report"),
        "skip_intake_gate": skip_intake and (has_explicit_conds or not ep_enabled or goal == "resting" or resting or raw.get("verified_study_intake") is True),
        **({"verified_study_intake": True} if raw.get("verified_study_intake") is True else {}),
        "notes": " ".join([*(auto_notes), str(raw.get("notes") or "").strip()]).strip(),
    }


def apply_composed_plan_to_job(plan: Plan, cfg: dict[str, Any], spec: dict[str, Any]) -> tuple[Plan, dict[str, Any]]:
    """Rebuild Plan.steps dynamically and populate cfg strictly according to the normalized AnalysisPlanSpec."""
    prep = spec.get("preprocess") or {}
    ep = spec.get("epoching") or {}
    downstream = set(spec.get("downstream_analyses") or [])
    deliverables = set(spec.get("deliverables") or [])

    steps: list[PlanStep] = [
        PlanStep("step_discover", "discover_records"),
        PlanStep(
            "step_intake",
            "inspect_input",
            gate=None if spec.get("skip_intake_gate") else "review_intake",
        ),
        PlanStep("step_preprocess", "preprocess"),
    ]
    if prep.get("run_ica", True):
        steps.append(PlanStep("step_ica", "ica_review", gate="review_ica"))
        steps.append(PlanStep("step_apply_ica", "apply_ica"))
    if ep.get("enabled", True):
        epoch_step = "build_resting_epochs" if spec.get("resting") or spec.get("analysis_goal") == "resting" else "build_epochs"
        steps.append(PlanStep("step_epochs", epoch_step, gate="review_epochs"))

    erp_table = (spec.get("analysis_goal") == "erp" and "feature_table_csv" in deliverables
                 and not spec.get("feature_operators"))
    needs_erp = "erp" in downstream or "erp_figures" in deliverables or erp_table
    needs_stats = ("study_stats" in downstream) or ("stats_table" in deliverables) or bool(spec.get("study_report"))
    needs_word = "word_report" in deliverables

    if needs_erp:
        steps.append(PlanStep("step_erp", "compute_erp"))
    if needs_stats or (needs_erp and needs_word):
        steps.append(
            PlanStep(
                "step_metrics",
                "compute_metrics",
                gate="stats_decisions" if spec.get("study_report") and not cfg.get("cohort_stats_session") else None,
            )
        )
    if needs_word and not spec.get("study_report"):
        steps.append(PlanStep("step_report", "generate_report", gate="report_final"))

    plan.steps = steps
    plan.requires_review = [s.gate for s in steps if s.gate]
    plan.intent = spec.get("analysis_goal") or plan.intent
    plan.plan_hash = ""
    plan.plan_hash = object_hash(plan.to_dict())

    cfg = dict(cfg or {})
    cfg["plan_hash"] = plan.plan_hash
    cfg["analysis_goal"] = spec.get("analysis_goal")
    cfg["downstream_analyses"] = list(spec.get("downstream_analyses") or [])
    cfg["requested_deliverables"] = list(spec.get("deliverables") or [])
    if spec.get("feature_operators"):
        cfg["feature_operators"] = dict(spec["feature_operators"])
    cfg["template_version"] = "composed-1"
    cfg["require_event_semantics"] = any(s.name == "build_epochs" for s in steps)
    if spec.get("resting"):
        cfg["resting"] = dict(spec["resting"])
    if spec.get("skip_intake_gate"):
        cfg["auto_confirm_intake_from_user"] = True

    if prep.get("filter"):
        cfg["filter"] = dict(prep["filter"])
    if prep.get("notch"):
        cfg["notch"] = list(prep["notch"])
    if prep.get("resample") is not None:
        cfg["resample"] = float(prep["resample"])
    if prep.get("reference"):
        cfg["reference"] = prep["reference"]
    if prep.get("exclude_channels"):
        cfg["exclude_from_eeg"] = list(prep["exclude_channels"])
        cfg["drop_channels"] = list(prep["exclude_channels"])
    if prep.get("ica"):
        merged_ica = dict(cfg.get("ica") or {})
        merged_ica.update(prep["ica"])
        cfg["ica"] = merged_ica
    if prep.get("wideband_ica_anchor") is True and prep.get("wideband_filter"):
        cfg["wideband_ica_anchor"] = True
        cfg["wideband_filter"] = dict(prep["wideband_filter"])
    elif prep.get("wideband_ica_anchor") is False:
        cfg["wideband_ica_anchor"] = False
    if spec.get("erp"):
        cfg.setdefault("erp", {}).update(spec["erp"])
    if spec.get("mi"):
        cfg.setdefault("mi", {}).update(spec["mi"])

    if ep.get("enabled", True):
        if ep.get("tmin") is not None and ep.get("tmax") is not None:
            epoch_cfg: dict[str, Any] = {"tmin": ep["tmin"], "tmax": ep["tmax"]}
            if ep.get("baseline") is not None:
                epoch_cfg["baseline"] = list(ep["baseline"])
            cfg["epoch"] = epoch_cfg
        if ep.get("plot_window"):
            cfg["mi_plot_window"] = list(ep["plot_window"])
        if ep.get("branches"):
            cfg["epoch_branches"] = list(ep["branches"])
        cfg["epoch_qc_mode"] = ep.get("qc_mode") or "adaptive"
        cfg["epoch_qc_uv"] = float(ep.get("qc_threshold_uv") or 200.0)
        # Protect per-task compiled event_map (e.g. dual-task same code different meaning):
        # never overwrite a job's existing non-empty task-specific intake conditions!
        existing_conds = (cfg.get("intake") or {}).get("conditions")
        if ep.get("conditions") and not existing_conds:
            cfg.setdefault("intake", {})["conditions"] = dict(ep["conditions"])
            cfg["event_id"] = {}

    if spec.get("study_report"):
        proto = spec["study_report"]
        task_key = cfg.get("task")
        task_proto = proto.get("tasks", {}).get(task_key, proto) if isinstance(proto, dict) else proto
        if task_proto is not proto:
            task_proto = {**{k: v for k, v in proto.items() if k != "tasks"}, **task_proto}
        cfg["study_report"] = task_proto
        if isinstance(task_proto, dict) and task_proto.get("windows"):
            cfg["metric_windows"] = task_proto["windows"]

    return plan, cfg


# General-purpose multi-code grouping parser (e.g. "11 21 31 41 这四个事件名统一归类为 face")
_GROUP_CODES_RE = re.compile(
    r"((?:\d{1,6}[\s,，、/]+)+\d{1,6})\s*(?:这\s*(?:几|[两二三四五六七八九十\d]+)\s*个)?\s*"
    r"(?:事件(?:名|码)?|触发(?:码)?|码)?\s*(?:统一)?(?:归类为|归为|合并为|映射为|定义为|都是|代表|作为)\s*"
    r"([A-Za-z\u4e00-\u9fff][A-Za-z0-9_\-\u4e00-\u9fff]{0,24})",
    re.I,
)


def extract_grouped_conditions(text: str) -> dict[str, list[str]]:
    """Extract arbitrary multi-code-to-label condition groupings from natural language."""
    clean = str(text or "").translate(str.maketrans({"`": None, "*": None, "“": None, "”": None, '"': None}))
    conds: dict[str, list[str]] = {}
    for m in _GROUP_CODES_RE.finditer(clean):
        codes = re.findall(r"\d{1,6}", m.group(1))
        label = m.group(2).strip(" ,，。；;:")
        if codes and label:
            conds.setdefault(label, [])
            for c in codes:
                if c not in conds[label]:
                    conds[label].append(c)
    return conds


def parse_general_intent_spec(
    text: str,
    profile: dict[str, Any] | None = None,
    declared: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a complete AnalysisPlanSpec deterministically from natural user text + declared semantics."""
    clean = str(text or "").translate(str.maketrans({"−": "-", "–": "-", "—": "-", "`": None, "*": None}))
    clean = re.sub(r"^\s*&gt;\s*", "", clean, flags=re.M)
    clean = re.sub(r"^\s*>\s*", "", clean, flags=re.M)
    declared = declared or {}
    profile = profile or {}

    # 1. Detect goal & requested deliverables strictly from user text
    deliverables: list[str] = []
    downstream: list[str] = []
    preprocess_only_req = bool(re.search(r"只要清洗|只做预处理|仅预处理|preprocess\s*only", clean, re.I))
    no_figures_req = preprocess_only_req or bool(re.search(r"不要图", clean, re.I))
    if preprocess_only_req:
        goal = "preprocess_only"
        deliverables.append("clean_raw")
    elif re.search(r"ERD|ERS|运动想象|motor\s*imagery", clean, re.I):
        goal = "motor_imagery"
        if not no_figures_req:
            downstream.append("mi_erd_ers")
            deliverables.append("mi_erd_ers_figures")
    elif re.search(r"静息|resting|闭眼|睁眼|PSD|功率谱", clean, re.I) and not re.search(r"分段.*事件|事件码", clean):
        goal = "resting"
        downstream.append("psd")
    elif re.search(r"wPLI|PLV|脑网络|功能连接", clean, re.I):
        goal = "connectivity"
        downstream.append("wpli")
    elif re.search(r"时频|TFR|小波|Morlet", clean, re.I) and not re.search(r"ERD|ERS", clean, re.I):
        goal = "tfr"
        downstream.append("tfr")
    elif re.search(r"ERP|P300|N170|N400|MMN|1[ -]?back|Go[/ -]?NoGo|差异波|地形图|叠加图", clean, re.I):
        goal = "erp"
        downstream.append("erp")
        deliverables.append("erp_figures")
    else:
        goal = "custom"

    if re.search(r"\.fif|洗干净|处理完的\s*\.?fif|干净.*数据|clean\s*raw|净波", clean, re.I):
        deliverables.append("clean_raw")
    if re.search(r"张量|tensor|\.npy|GroupKFold|\(N\s*,\s*C\s*,\s*T\)", clean, re.I):
        deliverables.append("tensor")
    if re.search(r"统计表|长表|csv|ANOVA|置换|聚类|组统计", clean, re.I):
        downstream.append("study_stats")
        deliverables.append("stats_table")
    if re.search(r"Word|docx|报告|签发报告", clean, re.I) and not re.search(r"不要.*报告|不用.*报告|不出.*报告", clean, re.I):
        deliverables.append("word_report")
    if re.search(r"MNE\s*脚本|复现脚本", clean, re.I):
        deliverables.append("mne_script")

    # 2. Preprocessing parameters
    prep: dict[str, Any] = {"run_ica": not bool(re.search(r"不做\s*ICA|跳过\s*ICA|不用\s*ICA", clean, re.I))}
    bp = re.search(r"(\d+(?:\.\d+)?)\s*[-~～至到]\s*(\d+(?:\.\d+)?)\s*Hz\s*(?:带通|滤波|bandpass)?", clean, re.I)
    if bp:
        prep["filter"] = {"l_freq": float(bp.group(1)), "h_freq": float(bp.group(2))}
    elif "bandpass" in (declared.get("windows") or {}):
        lo, hi, _ = declared["windows"]["bandpass"]
        prep["filter"] = {"l_freq": float(lo), "h_freq": float(hi)}

    notch = re.search(r"(?:陷波\s*(\d+(?:\.\d+)?)\s*Hz|(\d+(?:\.\d+)?)\s*Hz\s*陷波)", clean, re.I)
    if notch:
        prep["notch"] = [float(notch.group(1) or notch.group(2))]
    elif "notch" in (declared.get("windows") or {}):
        prep["notch"] = [float(declared["windows"]["notch"][0])]

    rs = re.search(r"(?:降(?:采样)?(?:到|至|为)|重采样(?:到|至|为))\s*(\d+(?:\.\d+)?)\s*Hz", clean, re.I)
    if rs:
        prep["resample"] = float(rs.group(1))
    elif declared.get("resample"):
        prep["resample"] = float(declared["resample"])

    if re.search(r"平均参考|average\s+ref", clean, re.I):
        prep["reference"] = "average"
    elif re.search(r"乳突.*参考|linked\s*mastoid", clean, re.I):
        prep["reference"] = "linked_mastoids"
    else:
        prep["reference"] = (declared.get("reference") or {}).get("method") or "average"

    # Collect excluded non-scalp / aux channels mentioned explicitly OR present in profile as mastoid/no_position/aux
    excl: list[str] = list((declared.get("reference") or {}).get("exclude") or [])
    std_non_scalp = ["M1", "M2", "A1", "A2", "CB1", "CB2", "HEO", "VEO", "HEOG", "VEOG", "EOG", "EKG", "ECG", "EMG", "Trigger", "Status"]
    for ch in std_non_scalp:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(ch)}(?![A-Za-z0-9])", clean, re.I):
            for sent in re.split(r"[。；;\n]", clean):
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(ch)}(?![A-Za-z0-9])", sent, re.I) and re.search(
                    r"排除|不含|别当|不参与|辅助|乳突|drop|exclude", sent, re.I
                ):
                    if ch not in excl:
                        excl.append(ch)
                    break
    if re.search(r"排除.*辅助|仅.*头皮|60\s*头皮|非头皮", clean, re.I):
        for row in profile.get("records") or []:
            for k in ("mastoid_channels", "no_position_channels", "aux_channels", "trigger_channels"):
                for ch in row.get(k) or []:
                    if ch not in excl:
                        excl.append(ch)
    if excl:
        prep["exclude_channels"] = excl

    # Parse ICA n_components / method / ICLabel detector & per-class thresholds
    ica_parsed: dict[str, Any] = {}
    pct_m = re.search(r"ICA[^。；;\n]{0,16}?(\d{2}(?:\.\d+)?)\s*%", clean, re.I)
    int_m = re.search(r"ICA[^。；;\n]{0,16}?(\d{1,2})\s*(?:个)?\s*(?:成分|分量|ic)", clean, re.I)
    if not int_m:
        int_m = re.search(r"(\d{1,2})\s*(?:个)?\s*ICA\s*(?:成分|分量)", clean, re.I)
    if pct_m:
        pv = float(pct_m.group(1)) / 100.0
        if 0.0 < pv < 1.0:
            ica_parsed["n_components"] = pv
    elif int_m:
        nv = int(int_m.group(1))
        if nv >= 2:
            ica_parsed["n_components"] = nv
    if re.search(r"\binfomax\b", clean, re.I):
        ica_parsed["method"] = "infomax"
    elif re.search(r"\bfastica\b", clean, re.I):
        ica_parsed["method"] = "fastica"
    if re.search(r"iclabel|mne[-_]?icalabel|肌电.*阈值|眼电.*阈值", clean, re.I):
        ica_parsed["artifact_detector"] = "mne_icalabel"
        thrs: dict[str, float] = {}
        for pat, cls_key in (
            (r"(?:肌电|muscle(?:\s*artifact)?|emg)[^0-9。；;\n]{0,10}(0?\.\d+|\d{2}%)", "muscle artifact"),
            (r"(?:眼电|eye(?:\s*blink)?|eog)[^0-9。；;\n]{0,10}(0?\.\d+|\d{2}%)", "eye blink"),
            (r"(?:心电|heart(?:\s*beat)?|ecg|ekg)[^0-9。；;\n]{0,10}(0?\.\d+|\d{2}%)", "heart beat"),
            (r"(?:工频|line(?:\s*noise)?)[^0-9。；;\n]{0,10}(0?\.\d+|\d{2}%)", "line noise"),
            (r"(?:通道噪声|channel(?:\s*noise)?)[^0-9。；;\n]{0,10}(0?\.\d+|\d{2}%)", "channel noise"),
        ):
            tm = re.search(pat, clean, re.I)
            if tm:
                raw_v = tm.group(1)
                fv = float(raw_v[:-1]) / 100.0 if raw_v.endswith("%") else float(raw_v)
                if 0.0 <= fv <= 1.0:
                    thrs[cls_key] = fv
        if thrs:
            ica_parsed["iclabel_thresholds"] = thrs
    if ica_parsed:
        prep["ica"] = ica_parsed

    # 3. Epoching & conditions (supports BOTH general multi-code grouping AND MI pure/move AND declared semantics)
    ep: dict[str, Any] = {"enabled": goal != "preprocess_only"}
    grouped = extract_grouped_conditions(clean)
    if not grouped:
        # Check explicit MI pure (1/2) + move (3/4) or single-code bindings
        meanings = (declared.get("event_map") or {}).get("运动想象") or (declared.get("event_map") or {}).get("") or {}
        if not meanings:
            for m in (declared.get("event_map") or {}).values():
                if m:
                    meanings = m
                    break
        if goal == "motor_imagery" and meanings:
            for code, lbl in meanings.items():
                if str(lbl).lower() in {"response", "button"}:
                    continue
                side = {"右": "right", "左": "left"}.get(str(lbl), str(lbl))
                if str(code) in {"1", "2"}:
                    grouped.setdefault(f"pure_{side}", []).append(str(code))
                elif str(code) in {"3", "4"}:
                    grouped.setdefault(f"move_{side}", []).append(str(code))
                elif str(code) not in {"13", "14", "800000", "800001"}:
                    grouped.setdefault(f"cond_{code}_{side}", []).append(str(code))
        elif meanings:
            for code, lbl in meanings.items():
                if str(lbl).lower() not in {"response", "button"}:
                    grouped.setdefault(str(lbl), []).append(str(code))

    if grouped:
        ep["conditions"] = grouped

    # Parse baseline & epoch window (handles "分段两段都取 0-4 s，基线取 -0.5-0 s"!)
    bl_m = re.search(r"基线(?:取|为|是)?\s*([+-]?\d+(?:\.\d+)?)\s*[-~～至到]\s*([+-]?\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?", clean, re.I)
    if bl_m:
        s_scale = 1000.0 if (bl_m.group(3) or "").lower() in {"ms", "毫秒"} else 1.0
        ep["baseline"] = [float(bl_m.group(1)) / s_scale, float(bl_m.group(2)) / s_scale]
    elif "baseline" in (declared.get("windows") or {}):
        b0, b1, u = declared["windows"]["baseline"]
        sc = 1000.0 if u in {"ms", "毫秒"} else 1.0
        ep["baseline"] = [float(b0) / sc, float(b1) / sc]

    ep_m = re.search(r"(?:分段|时间窗)[^。；;\n]{0,16}?([+-]?\d+(?:\.\d+)?)\s*[-~～至到]\s*([+-]?\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)", clean, re.I)
    if ep_m:
        s_scale = 1000.0 if ep_m.group(3).lower() in {"ms", "毫秒"} else 1.0
        ep["tmin"] = float(ep_m.group(1)) / s_scale
        ep["tmax"] = float(ep_m.group(2)) / s_scale
    elif "epoch" in (declared.get("windows") or {}):
        e0, e1, u = declared["windows"]["epoch"]
        sc = 1000.0 if u in {"ms", "毫秒"} else 1.0
        ep["tmin"] = float(e0) / sc
        ep["tmax"] = float(e1) / sc

    # Parse explicit QC threshold if mentioned (e.g. ±100 µV), otherwise adaptive 200 µV
    qc_m = re.search(r"[±+-]?\s*(\d+(?:\.\d+)?)\s*(?:µV|uV|微伏)", clean, re.I)
    if qc_m:
        ep["qc_mode"] = "fixed"
        ep["qc_threshold_uv"] = float(qc_m.group(1))
    else:
        ep["qc_mode"] = "adaptive"
        ep["qc_threshold_uv"] = 200.0

    erp_pref: dict[str, Any] = {}
    if re.search(r"(?:关闭|不用|禁用|取消|不要)\s*KDE|算术平均|普通平均", clean, re.I):
        erp_pref["aggregator"] = "mean"
    elif re.search(r"trimmed[_ ]?mean|截尾平均|删尾均值", clean, re.I):
        erp_pref["aggregator"] = "trimmed_mean"
    elif re.search(r"\bKDE\b|核密度", clean, re.I):
        erp_pref["aggregator"] = "kde"

    mi_pref: dict[str, Any] = {}
    if re.search(r"(?:关闭|不用|禁用|取消|不要)\s*(?:试次)?稳健", clean, re.I):
        mi_pref["robust_trials"] = False

    # Only return a composed plan if we have actual concrete intent parameters
    if not prep.get("filter") and not ep.get("conditions") and not deliverables:
        return None
    if ep["enabled"] and (ep.get("tmin") is None or ep.get("tmax") is None):
        return None

    return normalize_plan_spec(
        {
            "analysis_goal": goal,
            "preprocess": prep,
            "epoching": ep,
            **({"erp": erp_pref} if erp_pref else {}),
            **({"mi": mi_pref} if mi_pref else {}),
            "downstream_analyses": downstream,
            "deliverables": deliverables,
            "skip_intake_gate": bool(ep.get("conditions")),
        },
        text=clean,
    )


def materialize_session_deliverables(workspace, session_id: str, *, force: bool = False) -> dict[str, Any] | None:
    """Automatically generate ONLY the requested cohort deliverables using strictly adopted slots & lineage fingerprints."""
    from argparse import Namespace
    from ..cli import cmd_export
    from .cohort_state import (
        delivery_item_digest,
        delivery_options,
        compute_cohort_fingerprint,
        get_adopted_job_ids,
        record_deliverables_fresh,
    )

    sess = workspace.sessions.get(session_id)
    if any(c.get("kind") == "ask_decision" and c.get("status") == "pending" for c in sess.get("pending_cards", [])):
        return None
    runs = get_adopted_job_ids(workspace, session_id)
    if not runs:
        return None
    from ..core.identity import pending_source_jobs
    if pending_source_jobs(workspace.store, runs):
        raise ValueError(tr("记录来源待核，请先在数据管理中核实来源"))
    if any(workspace.store.load_job(jid).get("state") != "completed" for jid in runs):
        return None

    from ..runtime.coordinator import SessionCoordinator
    from ..runtime.deliverables import apply_inbox
    control = SessionCoordinator(workspace, session_id)
    apply_inbox(control, "before_materialize")
    draft = workspace.sessions.get(session_id).get("draft") or {}
    requested = list(draft.get("requested_deliverables") or [])
    if not requested and not (draft.get("runtime_state") or {}).get("deliverables"):
        cfg0 = workspace.store.load_config(runs[0]) or {}
        requested = list(cfg0.get("requested_deliverables") or [])
    if not requested:
        return None
    waiting_card = None
    protocol_items = {'stats_table','word_report','erp_figures'}
    if protocol_items.intersection(requested) and any((workspace.store.load_config(j) or {}).get("cohort_stats_session") for j in runs):
        from ..runtime.cohort_gates import ensure_stats_gate
        card = ensure_stats_gate(workspace, session_id, runs)
        if card.get("receipt", {}).get("decision") != "accept":
            waiting_card = card['card_id']
            requested = [k for k in requested if k not in protocol_items]
            if not requested:
                return {"waiting_for": waiting_card, "mode": "awaiting_cohort_stats"}

    # Exact input-lineage fingerprint (includes adopted slot job_ids, ICA decisions, clean raw, epochs + all branch IDs)
    fp = compute_cohort_fingerprint(workspace, session_id, requested)
    stamp = fp["digest"]
    prior_items = control.snapshot().get("materialized_items", {})
    if not force and draft.get("last_deliverables_stamp") == stamp and set(requested) <= {v['kind'] for v in prior_items.values()}:
        from ..core.objects import sha256_file
        if all(i.get("status") == "fresh" and all(Path(f["path"]).is_file() and sha256_file(f["path"]) == f["sha256"]
                   for f in i["outputs"]) for i in prior_items.values() if i["kind"] in requested):
            return None

    out_root = workspace.store.root / "_deliveries" / session_id
    out_root.mkdir(parents=True, exist_ok=True)
    sections: list[dict[str, Any]] = []
    all_files: list[dict[str, Any]] = []
    errors: list[str] = []

    export_plan: list[tuple[str, str]] = []
    if "mi_erd_ers_figures" in requested:
        export_plan.append(("mi_report", tr("个人与群体 ERD/ERS 图")))
    if "clean_raw" in requested:
        export_plan.append(("clean_raw", tr("每人一份干净预处理 .fif")))
    if "tensor" in requested:
        export_plan.append(("tensor", tr("队列机器学习张量 (X, y, subjects)")))
    if ("erp_figures" in requested or "stats_table" in requested or "word_report" in requested) and any(
        (workspace.store.load_config(j) or {}).get("study_report") for j in runs
    ):
        for kind, label in (("erp_figures", tr("ERP 条件与差异波图")), ("stats_table", tr("统计长表与组汇总")), ("word_report", tr("Word 研究报告"))):
            if kind in requested:
                export_plan.append((kind, label))
    elif "erp_figures" in requested:
        export_plan.append(("plot", tr("ERP 条件波形图包")))
    if "mne_script" in requested:
        export_plan.append(("mne", tr("独立 MNE 复现脚本")))

    from ..runtime.feature_delivery import KINDS, materialize as materialize_features
    feature_kinds = set(KINDS) | {"feature_table_csv"}
    feature_labels = {"psd_figures": tr("功率谱图"), "tfr_figures": tr("时频功率与相位锁定图"),
                      "connectivity_figures": tr("功能连接矩阵图"), "feature_table_csv": tr("特征长表 CSV")}
    export_plan.extend((k, feature_labels[k]) for k in requested if k in feature_kinds)
    normalized = {'mi_report':'mi_erd_ers_figures','plot':'erp_figures','mne':'mne_script'}
    unsupported = set(requested) - {normalized.get(k,k) for k,_ in export_plan}
    if unsupported:
        def missing(state, _):
            for key in unsupported:
                state.setdefault('deliverables', {}).setdefault(key, {'kind':key,'outputs':[]})['status'] = 'missing_capability'
        control.change('runtime.delivery_unavailable',missing)
        errors.extend('missing_capability: '+key for key in sorted(unsupported))
    scope_plan = []
    for exp_type, label in export_plan:
        groups = {}
        for member in fp["members"]:
            task = member["task"] if exp_type == "erp_figures" else ""
            groups.setdefault(task, []).append(member)
        for task, members in groups.items():
            scope_plan.append((exp_type, label, task, members))

    for exp_type, label, task, members in scope_plan:
        if control.checkpoint("before_materialize:" + exp_type):
            return None
        kind = {"mi_report": "mi_erd_ers_figures", "plot": "erp_figures", "mne": "mne_script"}.get(exp_type, exp_type)
        if control.snapshot().get("deliverables", {}).get(kind, {}).get("status") in {"cancelled", "deferred"}:
            continue
        from ..core.objects import sha256_file
        item_id = kind + (":" + task if task else "")
        deps = [m["slot_key"] for m in members]
        options = delivery_options(draft, kind)
        item_stamp = delivery_item_digest(kind, members, options)
        previous = prior_items.get(item_id, {})
        job_ids = [m["job_id"] for m in members]
        directory = out_root / exp_type / object_hash(task)[:12] if task else out_root / exp_type
        if options or kind in {"tensor", "feature_table_csv"}:
            directory = directory / item_stamp[:16]
        def checkpoint(status, files, error=""):
            def write(state, _session):
                items = state.setdefault("materialized_items", {})
                items[item_id] = dict(id=item_id, kind=kind, status=status,
                    depends_on_slots=deps, input_lineage_digest=item_stamp, outputs=files, error=error,
                    **({"tensor_options": options} if kind == "tensor" else {"plot_options": options}))
                ledger = state.setdefault('deliverables', {})
                for requested_kind in requested:
                    ledger.setdefault(requested_kind, {'kind':requested_kind,'status':'pending','outputs':[]})
                entry = ledger[kind]
                scopes = [v for v in items.values() if v['kind']==kind]
                if entry['status'] not in {'cancelled','deferred'}:
                    entry['status'] = next((s for s in ('failed','running','stale') if any(v['status']==s for v in scopes)), 'fresh')
                entry['outputs'] = [f for v in scopes for f in v['outputs']]
                entry['depends_on_slots'] = sorted({sk for v in scopes for sk in v['depends_on_slots']})
            control.change("runtime.delivery_" + status, write)
        if (not force and previous.get("status") == "fresh" and previous.get("input_lineage_digest") == item_stamp
                and previous.get("outputs") and all(Path(f["path"]).is_file() and sha256_file(f["path"]) == f["sha256"] for f in previous["outputs"])):
            files = previous["outputs"]
            if control.snapshot().get("deliverables", {}).get(kind, {}).get("status") != "fresh":
                checkpoint("fresh", files)
            sections.append(dict(export_type=exp_type, label=label, directory=str(Path(files[0]["path"]).parent),
                                 n_files=len(files), files=files, input_fingerprint=item_stamp, depends_on_slots=deps))
            all_files.extend(files)
            continue
        checkpoint("running", [])
        try:
            if exp_type in feature_kinds:
                res = materialize_features(workspace, job_ids, exp_type, directory, options)
            else:
                res = cmd_export(
                Namespace(
                    workspace=str(workspace.store.root),
                    session=session_id,
                    job_id=job_ids[0],
                    job_ids=job_ids,
                    type=exp_type,
                    plot_options=options if kind.endswith("_figures") else {},
                    tensor_options=options if kind == "tensor" else None,
                    branch=None,
                    out=str(directory),
                )
            )
            files = list(res.get("files") or [])
            if not files or not all(Path(f["path"]).is_file() and sha256_file(f["path"]) == f["sha256"] for f in files):
                raise ValueError("delivery_file_verification_failed")
            checkpoint("fresh", files)
            all_files.extend(files)
            sections.append({
                "export_type": exp_type,
                "label": label,
                "directory": str(Path(files[0]["path"]).parent) if files else str(out_root / exp_type),
                "n_files": len(files),
                "files": files,
                "summary": res.get("summary") or {},
                "input_fingerprint": item_stamp,
                "depends_on_slots": deps,
                "short_hash": fp["short_hash"],
            })
        except Exception as exc:
            checkpoint("failed", [], str(exc))
            errors.append(f"{label}：{exc}")

    if not sections:
        if errors:
            raise ValueError("；".join(errors))
        return None

    # Only mark stamp fresh when EVERY requested deliverable succeeded!
    record_deliverables_fresh(
        workspace,
        session_id,
        fp,
        sections,
        str(out_root),
        all_succeeded=not errors and not waiting_card,
    )

    if not errors and not waiting_card and control.snapshot().get('delivery_turn_id'):
        from ..runtime.trajectory import export_verified
        export_verified(workspace, session_id)

    primary_type = sections[0]["export_type"]
    card_data = {
        "scope": "cohort" if len(runs) > 1 else "single",
        "n_runs": len(runs),
        "n_subjects": len({member["subject_id"] for member in fp["members"]}),
        "export_type": primary_type,
        "directory": str(out_root),
        "sections": sections,
        "files": all_files,
        "errors": errors,
        "cohort_fingerprint": fp["short_hash"],
        "adopted_members": [
            {"slot_key": m["slot_key"], "subject_id": m["subject_id"], "job_id": m["job_id"], "short_hash": m["short_hash"]}
            for m in fp["members"]
        ],
    }
    summary_lines = [
        tr("本次队列（采用 {n} 条记录 · 指纹 {fp}）已全部完成，按你的要求自动汇总了以下交付物：", n=len(runs), fp=fp["short_hash"]),
        *(f"• {s['label']}（{s['n_files']} 个文件）" for s in sections),
    ]
    if errors:
        summary_lines.append(tr("部分导出提示：{errs}", errs="；".join(errors)))
    msg = workspace.sessions.add_message(
        session_id,
        "agent",
        "\n".join(summary_lines),
        deliverable_card_data=card_data,
    )
    return {"message": msg, "deliverable_card_data": card_data, **({'waiting_for':waiting_card} if waiting_card else {})}
