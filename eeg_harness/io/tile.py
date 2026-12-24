# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Common on-demand waveform tile interface."""
from __future__ import annotations

from ..i18n import tr

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np


@dataclass
class WaveformTile:
    data: np.ndarray
    ch_names: list[str]
    sfreq: float
    t0: float
    t1: float
    requested_t0: float
    requested_t1: float
    padding_s: float

    def to_dict(self) -> dict:
        return {"ch_names": self.ch_names, "sfreq": self.sfreq, "t0": self.t0,
                "t1": self.t1, "requested_t0": self.requested_t0,
                "requested_t1": self.requested_t1, "padding_s": self.padding_s,
                "shape": list(self.data.shape)}


def _resample(data, source_fs: float, target_fs: float):
    if not target_fs or abs(source_fs - target_fs) < 1e-9:
        return data, source_fs
    from scipy.signal import resample_poly
    a, b = int(round(target_fs)), int(round(source_fs))
    factor = gcd(a, b)
    return resample_poly(data, a // factor, b // factor, axis=-1), float(target_fs)


def get_waveform_tile(source, channels=None, t0: float = 0.0, t1: float = 1.0,
                      target_fs: float | None = None, *, padding_s: float = 2.0,
                      filters=None) -> WaveformTile:
    """Read a padded tile and trim it back to the requested interval.

    ``filters`` is an optional ``(l_freq, h_freq)`` tuple.  Filtering happens
    on the padded tile, preventing edge transients from contaminating the
    requested window.
    """
    if t1 <= t0:
        raise ValueError(tr("t1 必须大于 t0"))
    source_fs = None
    names = list(channels or [])
    if hasattr(source, "read_tile"):
        meta = source.metadata() if hasattr(source, "metadata") else {}
        if not names:
            rows = meta.get("channels", [])
            names = [row.get("name") if isinstance(row, dict) else str(row) for row in rows] or list(meta.get("ch_names", []))
        source_fs = float(meta.get("sfreq") or 0) or None
        padded_t0 = max(0.0, t0 - padding_s)
        padded_t1 = t1 + padding_s
        data = source.read_tile(names or None, padded_t0, padded_t1)
        if isinstance(data, tuple):
            data, source_fs = data
        if source_fs is None:
            source_fs = float(meta.get("target_fs") or 1.0)
    else:
        raw = source
        source_fs = float(raw.info["sfreq"])
        names = names or list(raw.ch_names)
        # Public times are relative to record start, even for nonzero first_samp.
        first = max(0, int(np.floor((t0-padding_s)*source_fs)))
        last = min(raw.n_times, int(np.ceil((t1+padding_s)*source_fs)))
        if first >= last:
            raise ValueError(tr("请求时间窗超出记录"))
        padded_t0, padded_t1 = first/source_fs, last/source_fs
        data = raw.get_data(picks=names,start=first,stop=last)
    data = np.asarray(data, dtype=float)
    if filters:
        from scipy.signal import butter, sosfiltfilt
        low, high = filters
        nyquist = source_fs / 2
        if low is not None or high is not None:
            lo = (float(low) / nyquist) if low else 0.0
            hi = (float(high) / nyquist) if high else 0.999
            sos = butter(4, [lo, hi] if lo else hi, btype="bandpass" if lo else "lowpass", output="sos")
            data = sosfiltfilt(sos, data, axis=-1)
    data, actual_fs = _resample(data, source_fs, target_fs)
    start_index = max(0, int(round((t0 - padded_t0) * actual_fs)))
    stop_index = min(data.shape[-1], start_index + int(round((t1 - t0) * actual_fs)))
    return WaveformTile(data[..., start_index:stop_index], names, actual_fs,
                        padded_t0, padded_t1, t0, t1, padding_s)
