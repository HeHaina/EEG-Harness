# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Reader for per-record condition ERP exports (condition × EEG channel × sample)."""
from ..i18n import tr

import json
import re
from pathlib import Path

import numpy as np


def export_folder(path):
    parent = Path(path).parent
    for folder in (parent, parent.parent):
        if re.fullmatch(r"ERP_[^/]+_[^/]+", folder.name, re.I):
            return folder
    return None


def array_prefix(path):
    with Path(path).open("rb") as stream:
        start = stream.read(4096).decode("utf-8-sig", errors="ignore")
    return bool(re.match(r"\s*\[\s*\[\s*\[\s*-?\d", start))


def read_tensor(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError(tr("ERP JSON 超过当前单文件预览上限（64 MiB）"))
    values = json.loads(path.read_bytes())
    x = np.asarray(values)
    if x.ndim != 3 or min(x.shape) < 1 or x.shape[-1] < 2 or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError(tr("需要规则的三维有限实数数组：条件 × EEG 通道 × 采样点"))
    return x


def read_erplab(path):
    """Return averaged waveforms in volts and named channels, times, and conditions."""
    from scipy.io import loadmat
    from scipy.io.matlab import MatReadError

    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError(tr("外部 ERP 文件超过当前单文件预览上限（64 MiB）"))
    try:
        erp = loadmat(path, simplify_cells=True, variable_names=["ERP"]).get("ERP")
    except MatReadError as exc:
        raise ValueError(str(exc)) from exc
    except NotImplementedError:
        from pymatreader import read_mat
        erp = read_mat(str(path), variable_names=["ERP"]).get("ERP")
    if not isinstance(erp, dict):
        raise ValueError(tr("外部 ERP 文件缺少有效的波形、导联或时间信息"))
    try:
        shape = tuple(int(erp[key]) for key in ("nchan", "pnts", "nbin"))
        data = np.asarray(erp["bindata"], dtype=float)
        times = np.asarray(erp["times"], dtype=float).reshape(-1)
        location = erp["chanlocs"]
        if isinstance(location, dict):
            channels = np.atleast_1d(location["labels"]).tolist()
        else:
            channels = [row["labels"] for row in location]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(tr("外部 ERP 文件缺少有效的波形、导联或时间信息")) from exc
    channels = [str(label).strip() for label in channels]
    nchan, points, bins = shape
    if (min(shape) < 1 or points < 2 or data.shape != tuple(n for n in shape if n != 1)
            or not np.isfinite(data).all() or times.size != points or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or len(set(channels)) != nchan or not all(channels)):
        raise ValueError(tr("外部 ERP 文件缺少有效的波形、导联或时间信息"))
    descriptions = np.atleast_1d(np.asarray(erp.get("bindescr", []), dtype=object)).reshape(-1)
    labels = [str(label).strip() for label in descriptions] if len(descriptions) == bins else [""] * bins
    return np.moveaxis(data.reshape(shape), 2, 0) * 1e-6, channels, times, labels


def epochs_path(source):
    folder = export_folder(source)
    if folder is not None:
        candidate = folder.parent / ('result_' + folder.name[4:]) / (Path(source).stem + '_epochs_epo.fif')
        if candidate.is_file():
            return candidate
    return None


def companion_axes(source, shape):
    """Use only the matching export's EEG picks and inclusive epoch time grid."""
    import mne
    epochs_file = epochs_path(source)
    if epochs_file is None:
        return None
    ep = mne.read_epochs(epochs_file, preload=False, verbose="ERROR")
    picks = mne.pick_types(ep.info, eeg=True, exclude=[])
    if (len(picks), len(ep.times)) != tuple(shape[1:]):
        return None
    return [ep.ch_names[i] for i in picks], ep.times * 1000
