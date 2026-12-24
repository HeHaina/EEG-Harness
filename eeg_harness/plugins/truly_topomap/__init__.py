# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Electrode layouts and time-resolved scalp maps for Evoked data."""
from pathlib import Path

import numpy as np

from ...i18n import tr
from ...intake.profiler import ensure_eeg_montage


def read_locations(path):
    import mne

    path = Path(path)
    if path.suffix.lower() not in {".locs", ".ced"}:
        raise ValueError(tr("请选择 .locs 或 .ced 电极位置文件"))
    if path.suffix.lower() == ".locs":
        return mne.channels.read_custom_montage(path)
    rows = [line.strip().split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    try:
        header = {name.casefold(): i for i, name in enumerate(rows[0])}
        label = header.get("labels", header.get("label"))
        names = [row[label] for row in rows[1:]]
        xyz = np.asarray([[float(row[header[axis]]) for axis in "xyz"] for row in rows[1:]])
        if (len(names) < 3 or len({n.casefold() for n in names}) != len(names)
                or not np.isfinite(xyz).all() or np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2):
            raise ValueError
        # EEGLAB +X is nasion and +Y is left; MNE +X is right and +Y is nasion.
        xyz = np.column_stack((-xyz[:, 1], xyz[:, 0], xyz[:, 2]))
        xyz *= .095 / np.median(np.linalg.norm(xyz, axis=1))
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(tr("CED 文件须包含唯一电极名称与有效的 X、Y、Z 坐标")) from exc
    return mne.channels.make_dig_montage(ch_pos=dict(zip(names, xyz)), coord_frame="head")


def render(evoked, mode, milliseconds, *, layout=None):
    import mne
    from matplotlib.figure import Figure

    times = np.asarray(milliseconds, dtype=float) / 1000
    if (times.ndim != 1 or not 1 <= len(times) <= 16 or not np.isfinite(times).all()
            or times.min() < evoked.times[0] or times.max() > evoked.times[-1]):
        raise ValueError(tr("请选择波形范围内的 1 至 16 个时刻"))
    eeg = evoked.copy().pick("eeg", exclude="bads")
    if layout:
        eeg.set_montage(read_locations(layout), match_case=False, on_missing="ignore")
    coordinates = ensure_eeg_montage(eeg.info)
    if len(coordinates["located_channels"]) < 3:
        raise ValueError(tr("缺少可用电极位置"))
    eeg.pick(coordinates["located_channels"])
    if mode == "window":
        if len(times) != 2 or times[0] >= times[1]:
            raise ValueError(tr("请输入递增的起止时间，以逗号分隔"))
        samples = (eeg.times >= times[0]) & (eeg.times <= times[1])
        if not samples.any():
            raise ValueError(tr("所选时间窗内没有采样点"))
        values = eeg.data[:, samples].mean(axis=1, keepdims=True)
        times = [np.mean(times)]
    else:
        if mode == "single" and len(times) != 1:
            raise ValueError(tr("请输入一个时刻"))
        values = eeg.data[:, [np.abs(eeg.times - t).argmin() for t in times]]
    values = values * 1e6
    limit = max(float(np.max(np.abs(values))), np.finfo(float).eps)
    columns = min(4, len(times))
    rows = (len(times) + columns - 1) // columns
    fig = Figure(figsize=(3 * columns, 2.8 * rows), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    for index, axis in enumerate(axes):
        if index < len(times):
            image, _ = mne.viz.plot_topomap(values[:, index], eeg.info, axes=axis, show=False,
                                           vlim=(-limit, limit), cmap="RdBu_r")
            axis.set_title(f"{times[index]*1000:.1f} ms")
        else:
            axis.set_visible(False)
    fig.colorbar(image, ax=list(axes), label="µV", shrink=.7)
    return fig
