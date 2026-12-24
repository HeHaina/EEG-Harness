# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Morlet power (µV²) and phase consistency. Baselines never change stored power."""

import numpy as np
from mne.time_frequency import tfr_array_morlet
from .common import inputs, trials, interval, row, axis, result, sensor_xy

METHODS = ["total", "evoked", "induced_type1", "induced_type2", "itpc"]


def decompose(coeff):
    mean = coeff.mean(axis=0)
    mag = np.abs(coeff)
    total = np.mean(mag**2, axis=0)
    evoked = np.abs(mean) ** 2
    phase = np.divide(coeff, mag, out=np.zeros_like(coeff), where=mag > 0)
    return np.stack(
        [
            total,
            evoked,
            np.maximum(0, total - evoked),
            np.mean(np.abs(coeff - mean) ** 2, axis=0),
            np.abs(phase.mean(axis=0)),
        ]
    )


def baseline(data, times_ms, mode="none", bounds=None):
    x = np.asarray(data)
    if mode == "none":
        return x
    if bounds is None:
        raise ValueError("Baseline interval required")
    ref = x[..., interval(np.asarray(times_ms), bounds)]
    mu = ref.mean(axis=-1, keepdims=True)
    if mode == "subtract":
        return x - mu
    if mode not in {"percent", "db", "zscore"}:
        raise ValueError("Unknown baseline mode")
    denom = ref.std(axis=-1, keepdims=True) if mode == "zscore" else mu
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(denom > 0, (x if mode == "db" else x - mu) / denom, np.nan)
        if mode == "db":
            return 10 * np.log10(np.where(y > 0, y, np.nan))
        return 100 * y if mode == "percent" else y


def summarize(values, axes, member, rois, bands, windows, mode="none", bounds=None):
    conditions, methods, channels, freqs, times = [a["values"] for a in axes]
    rows = []
    for ci, condition in enumerate(conditions):
        for mi, method in enumerate(methods):
            unit = "1" if method == "itpc" else "µV²"
            unit = {"percent": "%", "db": "dB", "zscore": "z"}.get(mode, unit)
            view = baseline(values[ci, mi], times, mode, bounds)
            for roi, names in rois.items():
                if not names or len(set(names)) != len(names):
                    raise ValueError("Empty or duplicate ROI channels")
                subset = view[[channels.index(n) for n in names]]
                for band, hz in bands.items():
                    sub = subset[:, interval(np.array(freqs), hz)]
                    for window, ms in windows.items():
                        rows.append(
                            row(
                                member,
                                condition,
                                roi,
                                method,
                                unit,
                                sub[..., interval(np.array(times), ms)].mean(),
                                band=band,
                                window_name=window,
                                baseline_mode=mode,
                                baseline_ms=bounds,
                            )
                        )
    return rows


def condition_tfr(x, fs, hz, cycles):
    # Keep the trial-dependent complex workspace bounded. Parallel variance
    # combines batches without recomputing Morlet coefficients of residuals.
    size = max(1, (32 * 1024**2) // (16 * x.shape[1] * len(hz) * x.shape[2]))
    count = 0
    for start in range(0, len(x), size):
        z = tfr_array_morlet(
            x[start : start + size],
            fs,
            hz,
            n_cycles=cycles,
            output="complex",
            zero_mean=True,
            verbose=False,
        )
        n = len(z)
        mag = abs(z)
        part = z.mean(0)
        power = (mag**2).sum(0)
        phases = np.divide(z, mag, out=np.zeros_like(z), where=mag > 0).sum(0)
        variance = (abs(z - part) ** 2).sum(0)
        if count:
            delta = part - mean
            residual += variance + abs(delta) ** 2 * (count * n / (count + n))
            mean += delta * (n / (count + n))
            total += power
            phase += phases
        else:
            mean, total, phase, residual = part, power, phases, variance
        count += n
    evoked = abs(mean) ** 2
    return np.stack(
        [
            total / count,
            evoked,
            np.maximum(0, total / count - evoked),
            residual / count,
            abs(phase / count),
        ]
    ).astype("float32")


def feature(
    epochs,
    member,
    *,
    freqs,
    n_cycles=3.0,
    channels=None,
    rois=None,
    bands=None,
    windows=None,
    baseline_mode="none",
    baseline_ms=None
):
    picks, conditions = inputs(epochs, channels)
    hz = np.asarray(freqs, float)
    if (
        hz.ndim != 1
        or not hz.size
        or np.any(np.diff(hz) <= 0)
        or not np.all((hz > 0) & (hz < epochs.info["sfreq"] / 2))
    ):
        raise ValueError("Frequencies must increase inside (0, Nyquist)")
    cycles = (
        np.clip(3 + (hz - 6) * 5 / 34, 2, 25)
        if isinstance(n_cycles, str) and n_cycles == "linear_vary"
        else np.asarray(n_cycles, float)
    )
    if cycles.shape not in [(), hz.shape] or not np.all(
        np.isfinite(cycles) & (cycles > 0)
    ):
        raise ValueError("Invalid Morlet cycles")
    times = (epochs.times * 1000).tolist()
    values = np.stack(
        [
            condition_tfr(
                trials(epochs, c, picks), epochs.info["sfreq"], hz, cycles.tolist()
            )
            for c in conditions
        ]
    )
    axes = [
        axis("condition", conditions),
        axis("method", METHODS),
        axis("channel", picks),
        axis("frequency_hz", hz.tolist()),
        axis("time_ms", times),
    ]
    axes[2]["sensor_xy"] = sensor_xy(epochs)
    rois = rois or {n: [n] for n in picks}
    bands = bands or {"all": [freqs[0], freqs[-1]]}
    windows = windows or {"full_epoch": [times[0], times[-1]]}
    rows = summarize(
        values, axes, member, rois, bands, windows, baseline_mode, baseline_ms
    )
    return result(
        "tfr",
        dict(
            freqs=hz.tolist(),
            n_cycles=cycles.tolist(),
            channels=picks,
            rois=rois,
            bands=bands,
            windows=windows,
            baseline_mode=baseline_mode,
            baseline_ms=baseline_ms,
        ),
        rows,
        values,
        axes,
        "µV²; itpc: 1",
        member,
    )


def resummarize(studies, study_id, table_id, spec):
    """New MT over the same immutable uncorrected coefficient-derived tensors."""
    from .base import FeatureResult, epoch_parents

    mt = studies.get(study_id, table_id, "MT")["payload"]
    members = studies.load(study_id)["payload"]["members"]
    refs = mt["features"]
    if len(refs) != len(members):
        raise ValueError("Incomplete feature table")
    rows = []
    for m, h in zip(members, refs):
        f = FeatureResult.load(studies.root / study_id / "features", h)
        if f.spec.kind != "tfr" or f.parents != epoch_parents(m):
            raise ValueError("Wrong TFR input")
        old = f.spec.parameters
        options = dict(
            rois=old["rois"],
            bands=old["bands"],
            windows=old["windows"],
            mode=old["baseline_mode"],
            bounds=old["baseline_ms"],
        )
        rows.extend(
            summarize(
                f.tensor.values,
                f.tensor.axes,
                m,
                **(options | mt.get("summary_spec", {}) | spec)
            )
        )
    ms = studies.put(
        study_id, "MS", {"kind": "tfr_summary", "parameters": spec}, table_id
    )
    return studies.put(
        study_id,
        "MT",
        {
            "rows": rows,
            "features": refs,
            "summary_spec": mt.get("summary_spec", {}) | spec,
        },
        ms["id"],
        table_id,
        *refs
    )
