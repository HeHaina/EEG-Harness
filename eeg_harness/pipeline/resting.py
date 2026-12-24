# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Continuous/resting EEG to standard MNE Epochs."""
from __future__ import annotations

from ..i18n import tr

import numpy as np
import pandas as pd


def build_sliding_epochs(raw, win_len_s: float = 2.0, overlap: float = 0.5,
                         reject_by_annotation: bool = True, edge_trim_s: float = 0.0,
                         mode: str = "resting"):
    """Build fixed sliding windows while respecting BAD/EDGE annotations."""
    if win_len_s <= 0:
        raise ValueError(tr("win_len_s 必须为正数"))
    if not 0 <= overlap < 1:
        raise ValueError(tr("overlap 必须在 [0, 1) 内"))
    if edge_trim_s < 0 or edge_trim_s * 2 >= raw.n_times / raw.info["sfreq"]:
        raise ValueError(tr("edge_trim_s 超出记录范围"))
    import mne
    sfreq = float(raw.info["sfreq"])
    step = win_len_s * (1.0 - overlap)
    start = float(edge_trim_s)
    stop = float(raw.n_times / sfreq - edge_trim_s - win_len_s)
    if stop < start:
        raise ValueError(tr("记录长度不足以生成一个滑窗"))
    starts = np.arange(start, stop + step * 0.25, step)
    samples = np.round(starts * sfreq).astype(int)
    # MNE events are expressed in the Raw sample coordinate system, which may
    # start at ``first_samp`` for concatenated/clinical recordings.
    events = np.column_stack([samples + int(raw.first_samp),
                               np.zeros(len(samples), dtype=int),
                               np.ones(len(samples), dtype=int)])
    epochs = mne.Epochs(raw, events, event_id={mode: 1}, tmin=0.0,
                        tmax=win_len_s - 1.0 / sfreq, baseline=None,
                        preload=True, reject_by_annotation=reject_by_annotation,
                        verbose="ERROR")
    starts_kept = (epochs.events[:, 0] - int(raw.first_samp)) / sfreq
    epochs.metadata = pd.DataFrame({
        "mode": [mode] * len(epochs),
        "window_start_s": starts_kept,
        "window_end_s": starts_kept + win_len_s,
        "source_event": ["resting_window"] * len(epochs),
    })
    return epochs


build_resting_epochs = build_sliding_epochs
