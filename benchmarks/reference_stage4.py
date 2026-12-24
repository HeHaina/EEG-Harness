# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Independent numeric oracle: no imports from the product.
Slice continuous samples by integer event onsets. Return every contrast sample in µV.
"""

import numpy as np


def difference(raw, channel, samples, labels, ordered, tmin, tmax, window_ms):
    fs = raw.info["sfreq"]
    offsets = np.arange(round(tmin * fs), round(tmax * fs) + 1)
    series = raw.get_data(picks=[channel])[0]
    times = offsets * 1000 / fs
    groups = []
    for label in ordered:
        onsets = np.asarray(samples)[np.asarray(labels) == label]
        ix = onsets[:, None] + offsets[None, :]
        ix = ix[(ix[:, 0] >= 0) & (ix[:, -1] < len(series))]
        waves = series[ix]
        waves -= waves[:, times <= 0].mean(1, keepdims=True)
        groups.append(waves.mean(0))
    delta = (groups[0] - groups[1]) * 1e6
    return delta, float(delta[(times >= window_ms[0]) & (times <= window_ms[1])].mean())
