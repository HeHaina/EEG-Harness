# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local plots consuming contrast data and explicitly requested exploratory results."""
from __future__ import annotations

from collections import Counter
import numpy as np

from ..core.objects import sha256_file
from ..i18n import tr


def _groups(contrast):
    signals = contrast["payload"]["signals"]
    if len({(r["sfreq"], tuple(r["times_ms"])) for r in signals}) != 1:
        raise ValueError(tr("研究时间网格不同，无法合并绘图"))
    if any(n > 1 for n in Counter((r["roi"], r["subject_id"]) for r in signals).values()):
        raise ValueError(tr("同一被试有多个记录，请先明确合并方式"))
    result = {}
    for roi in sorted({r["roi"] for r in signals}):
        entries = sorted((r for r in signals if r["roi"] == roi and r["wave_uv"] is not None),
                         key=lambda r: r["subject_id"])
        if entries and len({tuple(r["channels_used"]) for r in entries}) == 1:
            result[roi] = entries
    return result


def exploratory(studies, study_id, contrast_id, alpha=0.05):
    from scipy import stats
    if not 0 < alpha < 1:
        raise ValueError(tr("alpha 必须介于 0 和 1 之间"))
    contrast = studies.get(study_id, contrast_id, "CT")
    rows = []
    for roi, entries in _groups(contrast).items():
        eligible = [row for row in entries if row["eligible"]]
        if len(eligible) < 2:
            continue
        values = np.array([r["wave_uv"] for r in eligible])
        valid = np.ptp(values, axis=0) > 0
        p = np.full(values.shape[1], np.nan)
        if valid.any():
            p[valid] = stats.ttest_1samp(values[:, valid], 0, axis=0).pvalue
        rows.append({"roi": roi, "subject_ids": [r["subject_id"] for r in eligible],
                     "times_ms": eligible[0]["times_ms"],
                     "p": [float(x) if np.isfinite(x) else None for x in p]})
    if not rows:
        raise ValueError(tr("逐点检验需要至少两名符合测量条件的独立被试"))
    return studies.put(study_id, "PW", {"rows": rows, "alpha": alpha,
                                       "status": "exploratory_uncorrected"}, contrast_id)


def plot(studies, study_id, contrast_id, exploratory_id=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    contrast = studies.get(study_id, contrast_id, "CT")
    definition = studies.get(study_id, contrast["parents"][2], "CS")
    measure = studies.get(study_id, definition["parents"][1], "MS")["payload"]
    metric = studies.get(study_id, contrast["parents"][1], "MT")["payload"]
    exploratory_rows = {}
    if exploratory_id:
        points = studies.get(study_id, exploratory_id, "PW")
        if points["parents"] != [study_id, contrast_id]:
            raise ValueError(tr("逐点结果来自另一份对比"))
        exploratory_rows = {r["roi"]: r for r in points["payload"]["rows"]}
    groups = _groups(contrast)
    if not groups:
        raise ValueError(tr("没有共享 ROI 定义的有效描述性波形"))
    figure = Figure(figsize=(8, 3 * len(groups)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(nrows=len(groups), squeeze=False)[:, 0]
    warnings = []
    for ax, (roi, source) in zip(axes, groups.items()):
        points_for_roi = exploratory_rows.get(roi)
        if points_for_roi:
            included = set(points_for_roi["subject_ids"])
            source = [r for r in source if r["subject_id"] in included]
        times = np.array(source[0]["times_ms"])
        data = np.array([row["wave_uv"] for row in source])
        # Conditions and their weighted difference share the same axes so a
        # slow common drift can be distinguished from a local contrast.
        condition_names = measure["conditions"]
        metric_signals = [row for row in metric["signals"]
                           if row["subject_id"] in {x["subject_id"] for x in source}]
        for condition in condition_names:
            condition_waves = [wave["wave"] for row in metric_signals for wave in row["waves"]
                               if wave["roi"] == roi and wave["condition"] == condition
                               and wave["wave"] is not None]
            if not condition_waves:
                continue
            condition_data = np.asarray(condition_waves, dtype=float).mean(axis=1)
            mean = condition_data.mean(axis=0)
            se = condition_data.std(axis=0, ddof=1) / np.sqrt(len(condition_data)) if len(condition_data) > 1 else None
            ax.plot(times, mean, linewidth=1.0, label=condition)
            if se is not None:
                ax.fill_between(times, mean - se, mean + se, alpha=.08)
        contrast_mean = data.mean(axis=0)
        contrast_se = data.std(axis=0, ddof=1) / np.sqrt(len(data)) if len(data) > 1 else None
        ax.plot(times, contrast_mean, linewidth=1.8, color="black", label="Weighted difference")
        if contrast_se is not None:
            ax.fill_between(times, contrast_mean - contrast_se, contrast_mean + contrast_se,
                            color="black", alpha=.10, label="Difference ± SE")
        if not exploratory_id:
            for index, window in enumerate(measure["windows"]):
                ax.axvspan(*window["ms"], alpha=.12, color="gray",
                           label="Measurement window" if index == 0 else None)
        if len(data) > 1:
            ax.fill_between(times, data.min(axis=0), data.max(axis=0), alpha=.10,
                            color="black", label="Difference subject range")
        if points_for_roi:
            alpha = points["payload"]["alpha"]
            mask = [p is not None and p < alpha for p in points_for_roi["p"]]
            ax.fill_between(times, 0, 1, where=mask, transform=ax.get_xaxis_transform(), alpha=.2,
                            label=f"Exploratory, uncorrected p < {alpha:g}")
        suffix = "Exploratory, uncorrected" if exploratory_id else "Descriptive"
        baseline_values = [wave.get("baseline_mean_uv") for row in metric_signals for wave in row["waves"]
                           if wave["roi"] == roi and wave["condition"] in condition_names
                           and wave.get("baseline_mean_uv") is not None]
        if baseline_values and max(abs(x) for x in baseline_values) > 0.5:
            warnings.append(f"{roi}: baseline mean exceeds 0.5 µV (max {max(abs(x) for x in baseline_values):.3g} µV)")
        if len(times) > 1:
            slope = np.polyfit(times, contrast_mean, 1)[0]
            if abs(slope) > 0.01:
                warnings.append(f"{roi}: weighted difference has a sustained slope {slope:.3g} µV/ms")
        ax.set(xlabel="Time (ms)", ylabel="ERP / difference (µV)", title=f"{roi} · {suffix}")
        ax.axhline(0, color="gray", linewidth=.6)
        ax.legend(loc="best")
    tag = exploratory_id or contrast_id
    path = studies.root / study_id / "results" / f"{tag}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    digest = sha256_file(path)
    artifact = studies.put(study_id, "FG", {"path": f"results/{path.name}", "sha256": digest,
                                           "exploratory_uncorrected": bool(exploratory_id),
                                           "warnings": warnings},
                           contrast_id, *([exploratory_id] if exploratory_id else []))
    return {"id": artifact["id"], "path": str(path), "sha256": digest, "warnings": warnings}
