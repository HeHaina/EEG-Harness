# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Import a numeric ERP matrix only after the reader confirms its physical axes."""

import json
import numpy as np
import mne
from scipy.io import loadmat, whosmat
from PySide6.QtCore import QSettings
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QComboBox,
    QLineEdit,
    QLabel,
    QCheckBox,
)


def matrix_evoked(x, meta):
    x = np.asarray(x)
    axes = meta["axes"].split(",")
    names = [s.strip() for s in meta["channels"].split(",")]
    fs, t0 = float(meta["sfreq"]), float(meta["tmin"])
    if (
        sorted(axes) not in (["ch", "time"], ["ch", "time", "trial"])
        or len(axes) != x.ndim
    ):
        raise ValueError(tr("维度定义与矩阵不符"))
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all() or 0 in x.shape:
        raise ValueError(tr("仅支持非空的有限实数矩阵"))
    if not np.isfinite([fs, t0]).all() or fs <= 0:
        raise ValueError(tr("请填写有效采样率和时间零点"))
    if (
        len(names) != x.shape[axes.index("ch")]
        or not all(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(tr("通道名必须唯一，数量和顺序须与通道轴一致"))
    x = x.transpose(
        [axes.index(k) for k in (["trial"] if "trial" in axes else []) + ["ch", "time"]]
    )
    n = len(x) if x.ndim == 3 else 1
    data = x.mean(0) if x.ndim == 3 else x
    ev = mne.EvokedArray(
        data * {"µV": 1e-6, "mV": 1e-3, "V": 1}[meta["unit"]],
        mne.create_info(names, fs, "eeg"),
        tmin=t0,
        nave=n,
        comment="矩阵 ERP",
    )
    ev.set_montage("standard_1020", on_missing="ignore", match_case=False)
    return ev


def import_matrix(path, parent):
    is_mat = path.suffix.lower() == ".mat"
    hdf = False
    if is_mat:
        try:
            shapes = {
                k: shape
                for k, shape, kind in whosmat(path)
                if len(shape) in (2, 3)
                and kind
                in (
                    "double",
                    "single",
                    "int16",
                    "int32",
                    "int64",
                    "uint64",
                    "uint16",
                    "uint32",
                    "uint8",
                    "int8",
                )
            }
        except NotImplementedError:
            import h5py

            with h5py.File(path, "r") as mat:
                shapes = {
                    k: tuple(reversed(v.shape))
                    for k, v in mat.items()
                    if isinstance(v, h5py.Dataset)
                    and v.ndim in (2, 3)
                    and v.dtype.kind in "iuf"
                }
            hdf = True
    else:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        shapes = (
            {"data": data.shape}
            if data.ndim in (2, 3) and data.dtype.kind in "iuf"
            else {}
        )
    if not shapes:
        raise ValueError(tr("未找到二维或三维数值变量"))
    d = QDialog(parent)
    install_i18n().bind_text(d, "矩阵元数据 · 三维试次将取算术平均", prop="windowTitle")
    form = QFormLayout(d)
    var = QComboBox()
    for name in shapes:
        var.addItem(name, name)
    caption = QLabel()
    install_i18n().bind_text(caption, "变量")
    form.addRow(caption, var)
    shape = QLabel()
    caption = QLabel()
    install_i18n().bind_text(caption, "形状")
    form.addRow(caption, shape)
    axes = QComboBox()
    install_i18n().bind_combo_labels(axes, {"": "请选择维度顺序"})
    caption = QLabel()
    install_i18n().bind_text(caption, "维度顺序")
    form.addRow(caption, axes)
    fields = {k: QLineEdit() for k in ("sfreq", "tmin", "channels")}
    for k, label in zip(
        fields, (N_("采样率 (Hz)"), N_("首采样时刻 (秒)"), N_("按原顺序填写通道名（逗号分隔）"))
    ):
        caption = QLabel()
        install_i18n().bind_text(caption, label)  # i18n: dynamic
        form.addRow(caption, fields[k])
    unit = QComboBox()
    # The placeholder carries an empty code, so "not chosen yet" is a data check
    # rather than a comparison against visible text.
    unit.addItem(tr("请选择"), "")
    install_i18n().bind_combo_labels(unit, {"": "请选择"})
    for code in ("µV", "mV", "V"):
        unit.addItem(code, code)
    caption = QLabel()
    install_i18n().bind_text(caption, "数据单位")
    form.addRow(caption, unit)
    reuse = QCheckBox()
    install_i18n().bind_text(reuse, "保存为同变量、同形状的读取预设")
    form.addRow(reuse)
    settings = QSettings("EEG-Harness-Public", "Matrix")

    def key():
        return f"{path.suffix}/{var.currentData()}/{shapes[var.currentData()]}"

    def refresh():
        import itertools

        dims = shapes[var.currentData()]
        shape.setText(str(dims))
        axes.clear()
        axes.addItem(tr("请选择维度顺序"), "")
        for permutation in itertools.permutations(["ch", "time"] if len(dims) == 2 else ["trial", "ch", "time"]):
            code = ",".join(permutation)
            axes.addItem(code, code)
        saved = json.loads(settings.value(key(), "{}"))
        axes.setCurrentIndex(max(0, axes.findData(saved.get("axes") or "")))
        unit.setCurrentIndex(max(0, unit.findData(saved.get("unit") or "")))
        for k, w in fields.items():
            w.setText(saved.get(k, ""))

    var.currentIndexChanged.connect(refresh)
    refresh()
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    form.addRow(buttons)
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    if not d.exec():
        return None
    meta = {k: w.text() for k, w in fields.items()}
    meta.update(
        axes=axes.currentData(), unit=unit.currentData(), variable=var.currentData()
    )
    if not meta["axes"]:
        raise ValueError(tr("请确认维度顺序"))
    if not meta["unit"]:
        raise ValueError(tr("请确认原始单位"))
    if hdf:
        import h5py

        with h5py.File(path, "r") as mat:
            x = mat[var.currentData()][()].T
    else:
        x = (
            loadmat(path, variable_names=[var.currentData()])[var.currentData()]
            if is_mat
            else data
        )
    meta["electrode_positions"] = (
        "standard_1020 template by channel name; unknown channels have no positions"
    )
    result = matrix_evoked(x, meta)
    if reuse.isChecked():
        settings.setValue(key(), json.dumps(meta))
    return result, meta
