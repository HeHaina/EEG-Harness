# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read exactly the epochs pinned in the cohort. Never shrink N on a read failure."""

import numpy as np

from ..i18n import tr


def series(store, sid, condition, channel):
    from ..pipeline.overlap_epochs import list_conditions, select_condition_epochs

    members = store.load(sid)["payload"]["members"]
    rows = []
    times = None
    reference = members[0]["reference_signature"]
    for m in members:
        ep = store.read_epochs(m, preload=False)
        if (
            m["reference_signature"] != reference
            or condition not in list_conditions(ep)
            or channel not in ep.ch_names
            or channel in ep.info["bads"]
            or ep.get_channel_types(picks=[channel]) != ["eeg"]
        ):
            raise ValueError(tr("{job_id} 的条件、参考或通道不兼容；未改变名单", job_id=m["job_id"]))
        if times is not None and not np.array_equal(times, ep.times):
            raise ValueError(tr("分段时间轴不一致"))
        times = ep.times
        trials = select_condition_epochs(ep, condition).get_data(picks=[channel])
        if not len(trials) or not np.isfinite(trials).all():
            raise ValueError(tr("{job_id} 无可用数据", job_id=m["job_id"]))
        rows.append((m, trials[:, 0].mean(axis=0) * 1e6))
    return times, rows


def wide(store, sid, condition, channel, lo, hi):
    times, rows = series(store, sid, condition, channel)
    if not times[0] * 1000 <= lo < hi <= times[-1] * 1000:
        raise ValueError(tr("指标窗超出冻结分段范围"))
    mask = (times * 1000 >= lo) & (times * 1000 <= hi)
    if not mask.any():
        raise ValueError(tr("指标窗没有采样点"))
    subjects = {}
    for m, w in rows:
        subject = m["subject_id"]
        row = subjects.setdefault(subject, dict(study_id=sid, subject_id=subject))
        visit = m["session_id"] or "single"
        row[f"{visit} | {condition} | {channel} | {lo:g}–{hi:g} ms (µV)"] = float(
            w[mask].mean()
        )
        row[f"{visit} | job_id"] = m["job_id"]
    return list(subjects.values())
