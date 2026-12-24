# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Low-channel-count wavelet and adaptive least-squares candidate."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from ...i18n import tr


def _clean_channel(values, sfreq):
    import pywt

    signal = values * 1e6
    level = min(7, pywt.dwt_max_level(len(signal), "db4"))
    if len(signal) < 20 or not np.isfinite(signal).all() or np.std(signal) == 0:
        return values.copy()
    if level < 3:
        cutoff = min(4., sfreq * .45)
        reference = sosfiltfilt(butter(3, cutoff, fs=sfreq, output="sos"), signal)
    else:
        coefficients = pywt.wavedec(signal, "db4", level=level)
        for index, detail in enumerate(coefficients[1:], 1):
            if sfreq / (2 ** (level - index + 2)) > 4:
                coefficients[index] = np.zeros_like(detail)
                continue
            sigma = np.median(np.abs(detail - np.median(detail))) / .6745
            coefficients[index] = pywt.threshold(detail, sigma * np.sqrt(2*np.log(len(detail)))) if sigma else detail
        reference = pywt.waverec(coefficients, "db4")[:len(signal)]
    weights = np.zeros(3)
    covariance = np.eye(3) * .01
    output = signal.copy()
    for index in range(2, len(signal)):
        inputs = reference[index-2:index+1]
        projected = covariance @ inputs
        update = projected / (1 + inputs @ projected)
        output[index] -= weights @ inputs
        weights += update * output[index]
        covariance -= np.outer(update, projected)
    return output * 1e-6


def clean(raw):
    """Return a detached candidate for human review. Input samples stay intact."""
    channels = [n for n, k in zip(raw.ch_names, raw.get_channel_types())
                if k == "eeg" and n not in raw.info["bads"]]
    if len(channels) != 8:
        raise ValueError(tr("小波 RLS 去眼电需要 8 个有效脑电导联"))
    result = raw.copy().load_data()
    sfreq = result.info["sfreq"]
    def transform(values):
        return _clean_channel(values, sfreq)
    return result.apply_function(transform, picks=channels, channel_wise=True)
