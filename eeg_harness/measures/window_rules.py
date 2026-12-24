# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Sample-boundary rules for closed analysis windows."""
import numpy as np

from ..i18n import tr


def window_slice(times_ms, bounds, rule="nearest_closed"):
    start, end = bounds
    if start < times_ms[0] - 1e-6 or end > times_ms[-1] + 1e-6:
        raise ValueError(tr("时间窗 {bounds} 超出 Epochs 的范围", bounds=bounds))
    if rule == "nearest_closed":
        left, right = [int(np.abs(times_ms - t).argmin()) for t in bounds]
    elif rule == "legacy_tf_outward":
        left = max(0, int(np.searchsorted(times_ms, start + 1e-9, side="right")) - 1)
        right = min(len(times_ms) - 1, int(np.searchsorted(times_ms, end - 1e-9)))
    elif rule == "inside_closed":
        left = int(np.searchsorted(times_ms, start - 1e-6))
        right = int(np.searchsorted(times_ms, end + 1e-6, side="right")) - 1
    else:
        raise ValueError(tr("未知时间窗规则：{rule}", rule=rule))
    if right < left:
        raise ValueError(tr("时间窗 {bounds} 没有采样点", bounds=bounds))
    return slice(left, right + 1)
