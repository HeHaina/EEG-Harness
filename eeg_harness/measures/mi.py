# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Exploratory motor measurements; units, hemispheric sign and windows are explicit."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from .common import inputs, trials, interval, row, axis, result
from ..i18n import tr


def feature(
    epochs,
    member,
    *,
    channels=("C3", "C4"),
    baseline=(-0.5, 0.0),
    task=(0.2, 1.5),
    transition=(1.5, 2.5),
    rebound=(2.5, 3.8)
):
    picks, conditions = inputs(epochs, list(channels))
    if len(picks) != 2:
        raise ValueError(tr("请依次选择左、右运动皮层电极"))
    fs = float(epochs.info["sfreq"])
    t = epochs.times
    if fs <= 60:
        raise ValueError(tr("Beta 频带要求采样率大于 60 Hz"))
    for lo, hi in (baseline, task, transition, rebound):
        if not (t[0] - 0.5 / fs <= lo < hi <= t[-1] + 0.5 / fs):
            raise ValueError(tr("分析窗超出当前分段的时间范围"))
    windows = [
        interval(t, np.asarray(w)) for w in (baseline, task, transition, rebound)
    ]
    if any(m.sum() < 4 for m in windows):
        raise ValueError(tr("分析窗内样本不足"))
    if baseline[1] > task[0] or task[1] > transition[0] or transition[1] > rebound[0]:
        raise ValueError(tr("请按范式顺序核对时间窗"))
    rows = []
    series = []
    for cond in conditions:
        x = trials(epochs, cond, picks)

        def analytic(lo, hi):
            return hilbert(
                sosfiltfilt(
                    butter(4, [lo, hi], fs=fs, btype="bandpass", output="sos"),
                    x,
                    axis=-1,
                ),
                axis=-1,
            )

        mu = analytic(8, 13)
        beta = analytic(13, 30)
        m, b = abs(mu) ** 2, abs(beta) ** 2
        base, active, turn, post = windows
        if np.any(m[..., base].mean(-1) <= 0) or np.any(b[..., base].mean(-1) <= 0):
            raise ValueError(tr("基线功率为零"))
        # Normalize per trial and channel, then average trials; ERD is positive for suppression.
        erd = (100 * (1 - m / m[..., base].mean(-1, keepdims=True))).mean(0)
        beta_rel = (100 * (b / b[..., base].mean(-1, keepdims=True) - 1)).mean(0)
        li = erd[0] - erd[1]
        series.append(li)
        measures = [
            ("LI_C3_minus_C4", li[active].mean(), "% points"),
            ("LI_abs_peak_latency", t[active][abs(li[active]).argmax()] * 1000, "ms"),
            ("LI_transition_slope", np.polyfit(t[turn], li[turn], 1)[0], "% points/s"),
            ("beta_rebound", beta_rel[:, post].mean(), "%"),
        ]
        for name, v, unit in measures:
            rows.append(row(member, cond, "-".join(picks), name, unit, v))
        # Tort MI per sensor; do not pool phase bins across electrodes.
        for i, ch in enumerate(picks):
            rows.append(row(member, cond, ch, "mu_erd", "%", erd[i, active].mean(), window_name="task", band="mu"))
            rows.append(row(member, cond, ch, "beta_ers", "%", beta_rel[i, post].mean(), window_name="rebound", band="beta"))
            phase = np.angle(mu[:, i, active]).ravel()
            amp = abs(beta[:, i, active]).ravel()
            bins = np.minimum(17, ((phase + np.pi) * 18 / (2 * np.pi)).astype(int))
            counts = np.bincount(bins, minlength=18)
            means = np.bincount(bins, weights=amp, minlength=18) / np.maximum(1, counts)
            q = means / means.sum() if means.sum() > 0 else np.zeros(18)
            good = q > 0
            value = (
                np.sum(q[good] * np.log(q[good] * 18)) / np.log(18)
                if np.all(counts) and good.any()
                else np.nan
            )
            rows.append(
                row(member, cond, ch, "mu_phase_beta_amplitude_Tort_MI", "1", value)
            )
    return result(
        "mi",
        dict(
            channels=picks,
            baseline=baseline,
            task=task,
            transition=transition,
            rebound=rebound,
        ),
        rows,
        series,
        [axis("condition", conditions), axis("time_ms", (t * 1000).tolist())],
        "% points",
        member,
    )


def detect_erd_ers_outlier_trials(
    x: np.ndarray,
    fs: float,
    base_mask: np.ndarray,
    *,
    mad_threshold: float = 3.0,
) -> dict[str, object]:
    """Flag outlier MI trials via high-frequency (20-40 Hz) energy and baseline power (> 3*MAD).

    Trials are flagged only and NEVER auto-dropped.
    """
    n_trials = int(x.shape[0])
    if n_trials < 4:
        return {
            "n_trials": n_trials,
            "mad_threshold": float(mad_threshold),
            "outlier_indices": [],
            "reasons": {},
            "hf_energy": [],
            "baseline_power": [],
        }

    base_power = np.asarray((x[..., base_mask] ** 2).mean(axis=(1, 2)), dtype=float)
    hf_hi = min(40.0, float(fs) / 2.0 - 1.0)
    if hf_hi > 20.0:
        sos_hf = butter(4, [20.0, hf_hi], fs=float(fs), btype="bandpass", output="sos")
        x_hf = sosfiltfilt(sos_hf, x, axis=-1)
        hf_energy = np.asarray((x_hf ** 2).mean(axis=(1, 2)), dtype=float)
    else:
        hf_energy = np.asarray((x ** 2).mean(axis=(1, 2)), dtype=float)

    med_hf = float(np.median(hf_energy))
    raw_mad_hf = float(np.median(np.abs(hf_energy - med_hf))) * 1.4826
    scale_hf = raw_mad_hf if raw_mad_hf > 1e-18 else max(abs(med_hf) * 0.25, 1e-18)

    med_bp = float(np.median(base_power))
    raw_mad_bp = float(np.median(np.abs(base_power - med_bp))) * 1.4826
    scale_bp = raw_mad_bp if raw_mad_bp > 1e-18 else max(abs(med_bp) * 0.25, 1e-18)

    thr = float(mad_threshold)
    outlier_indices: list[int] = []
    reasons: dict[int, list[str]] = {}
    for idx in range(n_trials):
        tags: list[str] = []
        if hf_energy[idx] > med_hf + thr * scale_hf:
            tags.append("high_freq_20_40hz_gt_3mad")
        if abs(base_power[idx] - med_bp) > thr * scale_bp:
            tags.append("baseline_power_gt_3mad")
        if tags:
            outlier_indices.append(idx)
            reasons[idx] = tags

    return {
        "n_trials": n_trials,
        "mad_threshold": thr,
        "outlier_indices": outlier_indices,
        "reasons": reasons,
        "hf_energy": hf_energy.tolist(),
        "baseline_power": base_power.tolist(),
    }


def erd_ers_curves(
    epochs,
    *,
    channels=("C3", "C4"),
    conditions=None,
    baseline=(-0.5, 0.0),
    plot_window=(0.0, 4.0),
    bands=None,
    smooth_s: float = 0.15,
    robust_trials: bool = True,
    mad_threshold: float = 3.0,
):
    """Compute time-resolved ERD/ERS percentage change curves per condition, band, and channel.

    Sign convention:
        ERD/ERS(t) = 100 * (P(t) - P_base) / P_base
        Negative values indicate ERD (power suppression); positive values indicate ERS (power increase).
    """
    picks, all_conditions = inputs(epochs, list(channels))
    selected_conditions = [c for c in (conditions or all_conditions) if c in all_conditions]
    if not selected_conditions:
        selected_conditions = all_conditions
    conditions = selected_conditions
    fs = float(epochs.info["sfreq"])
    t = np.asarray(epochs.times, dtype=float)
    if fs <= 60:
        raise ValueError(tr("Beta 频带要求采样率大于 60 Hz"))
    bands = dict(bands or {"mu": (8.0, 13.0), "beta": (13.0, 30.0)})

    # Clamp baseline and plot window safely to available epoch time grid while checking validity
    b_lo = max(float(baseline[0]), float(t[0]))
    b_hi = min(float(baseline[1]), float(t[-1]))
    if b_lo >= b_hi:
        raise ValueError(tr("分析窗超出当前分段的时间范围"))
    base_mask = interval(t, np.asarray([b_lo, b_hi]))
    if base_mask.sum() < 4:
        raise ValueError(tr("分析窗内样本不足"))

    p_lo = max(float(plot_window[0]), float(t[0]))
    p_hi = min(float(plot_window[1]), float(t[-1]))
    plot_mask = interval(t, np.asarray([p_lo, p_hi]))
    if plot_mask.sum() < 4:
        plot_mask = np.ones_like(t, dtype=bool)
    t_plot = t[plot_mask]

    win_n = max(1, int(round(smooth_s * fs)))
    from scipy.ndimage import uniform_filter1d

    curves: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    trial_qc: dict[str, dict[str, object]] = {}
    warnings: list[str] = []
    for cond in conditions:
        x = trials(epochs, cond, picks)
        n_trials = int(x.shape[0])
        if robust_trials:
            qc_info = detect_erd_ers_outlier_trials(x, fs, base_mask, mad_threshold=mad_threshold)
        else:
            qc_info = {
                "n_trials": n_trials,
                "mad_threshold": float(mad_threshold),
                "outlier_indices": [],
                "reasons": {},
            }
        trial_qc[cond] = qc_info
        outliers = list(qc_info["outlier_indices"])
        cond_out: dict[str, dict[str, dict[str, object]]] = {}
        for bname, (f_lo, f_hi) in bands.items():
            sos = butter(4, [float(f_lo), float(f_hi)], fs=fs, btype="bandpass", output="sos")
            env = np.abs(hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)) ** 2
            # Classic Pfurtscheller & Lopes da Silva (1999) ERD/ERS:
            # Average baseline power across trials FIRST (R = mean_i mean_base P_i(t))
            # so a single quiet-baseline trial cannot cause near-zero denominator explosions.
            # Normalizing each trial by shared R preserves exact Pfurtscheller mean AND unbiased trial SEM.
            shared_base = env[..., base_mask].mean(axis=(0, 2), keepdims=True)  # shape (1, n_ch, 1)
            if np.any(shared_base <= 0):
                raise ValueError(tr("基线功率为零"))
            pct = 100.0 * (env - shared_base) / shared_base
            if win_n > 1:
                pct = uniform_filter1d(pct, size=win_n, axis=-1, mode="nearest")
            pct_plot = pct[..., plot_mask]
            band_out: dict[str, dict[str, object]] = {}
            for ci, ch in enumerate(picks):
                ch_trials = pct_plot[:, ci, :]
                mean_curve = ch_trials.mean(axis=0)
                median_curve = np.median(ch_trials, axis=0)
                sem_curve = ch_trials.std(axis=0, ddof=1) / np.sqrt(n_trials) if n_trials > 1 else np.zeros_like(mean_curve)
                mean_pct = float(mean_curve.mean())
                median_pct = float(median_curve.mean())
                max_diff = float(np.max(np.abs(mean_curve - median_curve)))
                divergent = bool(max_diff >= 50.0 or abs(mean_pct - median_pct) >= 25.0)
                if divergent:
                    warnings.append(
                        tr(
                            "条件 {cond} · {ch} ({band}) mean 与 median 最大差值达 {diff}%（标为离群试次 {idx}，仅打标未删除）。",
                            cond=cond,
                            ch=ch,
                            band=bname,
                            diff=f"{max_diff:.1f}",
                            idx=outliers if outliers else tr("无"),
                        )
                    )
                band_out[ch] = {
                    "mean": mean_curve.tolist(),
                    "median": median_curve.tolist(),
                    "sem": sem_curve.tolist(),
                    "n_trials": n_trials,
                    "baseline_power_uv2": float(shared_base[0, ci, 0]),
                    "mean_pct": mean_pct,
                    "median_pct": median_pct,
                    "min_erd_pct": float(mean_curve.min()),
                    "max_ers_pct": float(mean_curve.max()),
                    "median_min_erd_pct": float(median_curve.min()),
                    "median_max_ers_pct": float(median_curve.max()),
                    "n_outlier_trials": len(outliers),
                    "outlier_trial_indices": outliers,
                    "mean_median_max_diff_pct": max_diff,
                    "mean_median_divergent": divergent,
                }
            cond_out[bname] = band_out
        curves[cond] = cond_out

    return {
        "times_s": t_plot.tolist(),
        "channels": picks,
        "conditions": conditions,
        "bands": {k: [float(v[0]), float(v[1])] for k, v in bands.items()},
        "baseline_s": [b_lo, b_hi],
        "plot_window_s": [float(t_plot[0]), float(t_plot[-1])],
        "sign_convention": "negative_is_ERD_positive_is_ERS",
        "robust_trials": bool(robust_trials),
        "mad_threshold": float(mad_threshold),
        "trial_qc": trial_qc,
        "warnings": warnings,
        "curves": curves,
    }

