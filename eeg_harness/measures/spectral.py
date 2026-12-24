# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Rest/task epochs: density-normalized PSD and per-epoch irregularity."""

from math import factorial
import numpy as np
from scipy.signal import welch
from scipy.spatial import cKDTree
from mne.time_frequency import psd_array_multitaper
from .common import inputs, trials, interval, row, axis, result, sensor_xy


def permutation_entropy(x, order=3):
    if not 2 <= order <= 8 or len(x) < order:
        raise ValueError("Invalid permutation order")
    patterns = np.argsort(
        np.lib.stride_tricks.sliding_window_view(x, order), axis=1, kind="stable"
    )
    counts = np.unique(patterns, axis=0, return_counts=True)[1]
    p = counts / counts.sum()
    return -np.sum(p * np.log(p)) / np.log(factorial(order))


def sample_entropy(x, order=2, tolerance=0.2):
    if order < 1 or len(x) <= order + 1 or tolerance <= 0:
        raise ValueError("Invalid sample entropy parameters")
    patterns = np.lib.stride_tricks.sliding_window_view(x, order + 1)
    r = tolerance * x.std()

    def count(a):
        tree = cKDTree(a)
        return tree.count_neighbors(tree, r=r, p=np.inf) - len(a)

    b, a = count(patterns[:, :-1]), count(patterns)
    return -np.log(a / b) if a and b else np.nan


def feature(
    epochs,
    member,
    *,
    bands,
    channels=None,
    estimator="welch",
    segment_s=2.0,
    reference_hz=None,
    ratios=None,
    asymmetry=None,
    entropy_order=3,
    sample_order=2,
    tolerance=0.2
):
    picks, conditions = inputs(epochs, channels)
    fs = epochs.info["sfreq"]
    rows, spectra = [], []
    for c in conditions:
        x = trials(epochs, c, picks)
        if estimator == "welch":
            n = min(round(segment_s * fs), x.shape[-1])
            if n < 2:
                raise ValueError("Welch segment too short")
            hz, ps = welch(x, fs, nperseg=n)
        elif estimator == "multitaper":
            ps, hz = psd_array_multitaper(x, fs, normalization="full", verbose=False)
        else:
            raise ValueError("Unknown PSD estimator")
        ps = ps.mean(axis=0)
        spectra.append(ps)
        df = hz[1] - hz[0]

        def power(bounds):
            if bounds[0] < 0 or bounds[1] > fs / 2:
                raise ValueError("Band outside Nyquist range")
            return ps[:, interval(hz, bounds)].sum(axis=-1) * df

        total = power(reference_hz or [0, fs / 2])
        powers = {k: power(b) for k, b in bands.items()}
        for i, ch in enumerate(picks):
            for band, p in powers.items():
                rows.append(
                    row(member, c, ch, "absolute_power", "µV²", p[i], band=band)
                )
                rows.append(
                    row(
                        member,
                        c,
                        ch,
                        "relative_power",
                        "1",
                        p[i] / total[i] if total[i] else np.nan,
                        band=band,
                    )
                )
            for name, (a, b) in (ratios or {}).items():
                denom = powers[b][i]
                rows.append(
                    row(
                        member,
                        c,
                        ch,
                        "band_ratio",
                        "1",
                        powers[a][i] / denom if denom else np.nan,
                        band=name,
                    )
                )
            for method, fn in (
                (
                    "permutation_entropy",
                    lambda v: permutation_entropy(v, entropy_order),
                ),
                (
                    "sample_entropy",
                    lambda v: sample_entropy(v, sample_order, tolerance),
                ),
            ):
                vals = [fn(v) for v in x[:, i]]
                rows.append(row(member, c, ch, method, "1", np.mean(vals)))
        for name, (left, right) in (asymmetry or {}).items():
            for band, p in powers.items():
                a, b = p[picks.index(left)], p[picks.index(right)]
                rows.append(
                    row(
                        member,
                        c,
                        name,
                        "frontal_asymmetry",
                        "ln ratio",
                        np.log(b) - np.log(a) if min(a, b) > 0 else np.nan,
                        band=band,
                    )
                )
    return result(
        "spectral",
        dict(
            bands=bands,
            channels=picks,
            estimator=estimator,
            segment_s=segment_s,
            reference_hz=reference_hz or [0, fs / 2],
            ratios=ratios,
            asymmetry=asymmetry,
            entropy_order=entropy_order,
            sample_order=sample_order,
            tolerance=tolerance,
        ),
        rows,
        spectra,
        [
            axis("condition", conditions),
            {**axis("channel", picks), "sensor_xy": sensor_xy(epochs)},
            axis("frequency_hz", hz.tolist()),
        ],
        "µV²/Hz",
        member,
    )
