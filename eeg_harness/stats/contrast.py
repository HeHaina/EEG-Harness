# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Weighted contrasts on subject measurements or on condition waveforms."""
from __future__ import annotations

from ..i18n import tr

import math
import numpy as np

from ..measures.erp import fields, measure_wave, number


def contrast_spec(value, measure):
    fields(value, ("weights",), ("name", "kind", "order", "level"))
    weights = value["weights"]
    if (not isinstance(weights, dict) or not weights or set(weights) - set(measure["conditions"])
            or not all(number(n) and n != 0 for n in weights.values())):
        raise ValueError(tr("权重必须引用已测量的条件，并且为有限非零数值"))
    spec = {"name": "加权对比", "kind": "difference", "order": "measure_then_contrast",
            "level": "subject", **value, "weights": {k: float(weights[k]) for k in sorted(weights)}}
    if not isinstance(spec["name"], str) or not spec["name"].strip() or spec["level"] != "subject":
        raise ValueError(tr("需要对比名称，当前支持被试级对比"))
    if spec["kind"] == "difference":
        if not math.isclose(math.fsum(weights.values()), 0, abs_tol=1e-12):
            raise ValueError(tr("差异对比的权重和必须为 0"))
    elif spec["kind"] == "weighted_mean":
        if min(weights.values()) < 0 or not math.isclose(math.fsum(weights.values()), 1, abs_tol=1e-12):
            raise ValueError(tr("加权均值的权重必须为非负且和为 1"))
    else:
        raise ValueError(tr("未知对比类型"))
    if (spec["order"] not in ("measure_then_contrast", "contrast_wave_then_measure")
            or measure["method"] in ("peak", "peak_latency") and "order" not in value):
        raise ValueError(tr("峰值对比必须指定先测后差或先差后测"))
    return spec


def compute(studies, study_id, table_id, contrast_spec_id):
    table = studies.get(study_id, table_id, "MT")
    definition = studies.get(study_id, contrast_spec_id, "CS")
    measure_id = table["parents"][1]
    if measure_id != definition["parents"][1]:
        raise ValueError(tr("对比定义与测量表引用的不是同一 MeasureSpec"))
    spec = definition["payload"]
    measure = studies.get(study_id, measure_id, "MS")["payload"]
    weights = spec["weights"]
    rows = table["payload"]["rows"]
    index = {(r["subject_id"], r["job_id"], r["roi"], r["window_name"], r["condition"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError(tr("测量表有重复的被试 × 记录 × ROI × 时间窗 × 条件"))
    outputs, signals = [], []
    for signal in sorted(table["payload"]["signals"], key=lambda r: (r["subject_id"], r["job_id"])):
        sid, jid = signal["subject_id"], signal["job_id"]
        wave_index = {(w["roi"], w["condition"]): w for w in signal["waves"]}
        for roi in measure["rois"]:
            source_waves = [wave_index[roi, condition] for condition in weights]
            channels = source_waves[0]["channels_used"]
            wave = None
            if all(w["wave"] is not None and w["channels_used"] == channels for w in source_waves):
                wave = np.einsum("i,ict->ct", list(weights.values()), [w["wave"] for w in source_waves])
            counts = {w["condition"]: w["n_trials"] for w in source_waves}
            signal_row = {k: signal[k] for k in ("subject_id", "session_id", "group", "job_id",
                                                 "record_id", "epochs_artifact_id", "sfreq", "times_ms")}
            flags = [f"{w['condition']}: {flag}" for w in source_waves for flag in w["flags"]]
            signals.append({**signal_row, "roi": roi, "channels_used": channels, "n_trials": counts,
                            "eligible": wave is not None and min(counts.values()) >= measure["min_trials"],
                            "wave_uv": wave.mean(axis=0).tolist() if wave is not None else None,
                            "flags": flags})
            for window in measure["windows"]:
                inputs = [index[sid, jid, roi, window["name"], condition] for condition in weights]
                value = None
                row_flags = list(flags)
                if spec["order"] == "contrast_wave_then_measure":
                    if wave is not None:
                        result = measure_wave(np.array(signal["times_ms"]), wave, window["ms"], measure)
                        value = result["value"]
                        row_flags.extend(result["flags"])
                elif all(r["value"] is not None for r in inputs):
                    value = math.fsum(w * r["value"] for w, r in zip(weights.values(), inputs))
                    row_flags = [f"{r['condition']}: {flag}" for r in inputs for flag in r["flags"]]
                outputs.append({**{k: signal_row[k] for k in signal_row if k != "times_ms"},
                                "roi": roi, "window_name": window["name"], "channels_used": channels,
                                "t_start_ms": inputs[0]["t_start_ms"], "t_end_ms": inputs[0]["t_end_ms"],
                                "n_trials": counts, "value": value, "unit": inputs[0]["unit"],
                                "eligible": value is not None and min(counts.values()) >= measure["min_trials"],
                                "flags": row_flags})
    return studies.put(study_id, "CT", {"rows": outputs, "signals": signals}, table_id, contrast_spec_id)
