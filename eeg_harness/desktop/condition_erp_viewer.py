# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Workbench waveform preview for the per-record condition ERP export."""
import numpy as np
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QCheckBox, QPushButton, QFileDialog,
)
from ..io.condition_erp import read_tensor, companion_axes, read_erplab
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from .viewers import ViewerPanel, FigureCanvas
from .workbench_style import style_canvas, export_figure


class ConditionERPViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        external = self.source.suffix.lower() == ".erp"
        if external:
            self.data, channels, times, self.condition_names = read_erplab(self.source)
            axes = (channels, times)
        else:
            self.data = read_tensor(self.source)
            self.condition_names = [""] * len(self.data)
            try:
                axes = companion_axes(self.source, self.data.shape)
            except (OSError, ValueError, RuntimeError):
                axes = None
        n, nc, nt = self.data.shape
        self.physical = axes is not None
        channels, self.times = axes or ([str(i + 1) for i in range(nc)], np.arange(nt))
        root = QVBoxLayout(self)
        note = QLabel()
        if external:
            install_i18n().bind_text(note, "{n} 个条件 · {nc} 通道 · {nt} 点。只读查看 ERPLAB 平均波形。", n=n, nc=nc, nt=nt)
        elif self.physical:
            install_i18n().bind_text(note, "{n} 个条件 · {nc} 通道 · {nt} 点。条件顺序取自 JSON；通道与时间取自同名 Epochs。", n=n, nc=nc, nt=nt)
        else:
            install_i18n().bind_text(note, "{n} 个条件 · {nc} 通道 · {nt} 点。条件顺序取自 JSON；缺少匹配的 Epochs 坐标，按通道序号和采样点显示。", n=n, nc=nc, nt=nt)
        note.setWordWrap(True)
        root.addWidget(note)
        bar = QHBoxLayout()
        root.addLayout(bar)
        self.condition, self.channel, self.compare = QComboBox(), QComboBox(), QComboBox()
        self.compare.addItem(tr("无"), None)
        for i in range(n):
            label = self.condition_names[i] or tr("条件 {n}", n=i + 1)
            self.condition.addItem(label, i)
            self.compare.addItem(label, i)
        for i, channel in enumerate(channels):
            self.channel.addItem(channel if self.physical else tr("通道 {n}", n=i + 1), i)
        for label, combo in ((N_("条件"), self.condition), (N_("通道"), self.channel), (N_("对照"), self.compare)):
            caption = QLabel()
            install_i18n().bind_text(caption, label)  # i18n: dynamic
            install_i18n().bind_text(combo, label, prop="accessibleName")  # i18n: dynamic
            bar.addWidget(caption)
            bar.addWidget(combo)
        self.diff = QCheckBox()
        install_i18n().bind_text(self.diff, "差异波")
        bar.addWidget(self.diff)
        self.polarity = QCheckBox()
        install_i18n().bind_text(self.polarity, "负向朝上")
        bar.addWidget(self.polarity)
        self.polarity.toggled.connect(self.draw)
        save = QPushButton()
        install_i18n().bind_text(save, "导出图")
        bar.addWidget(save)
        self.canvas = FigureCanvas(Figure(figsize=(8, 4), layout="constrained"))
        root.addWidget(self.canvas, 1)
        for combo in (self.condition, self.channel, self.compare):
            combo.currentIndexChanged.connect(self.draw)
        self.diff.toggled.connect(self.draw)
        save.clicked.connect(self.export)
        install_i18n().bind_refresh(self, self._retranslate)
        self.draw()

    def _retranslate(self):
        self.compare.setItemText(0, tr("无"))
        for i in range(self.condition.count()):
            label = self.condition_names[i] or tr("条件 {n}", n=i + 1)
            self.condition.setItemText(i, label)
            self.compare.setItemText(i + 1, label)
        if not self.physical:
            for i in range(self.channel.count()):
                self.channel.setItemText(i, tr("通道 {n}", n=i + 1))
        self.draw()

    def draw(self):
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot()
        i, j, other = self.condition.currentData(), self.channel.currentData(), self.compare.currentData()
        x = self.data[i, j].astype(float) * 1e6
        ax.plot(self.times, x, label=self.condition_names[i] or f"#{i+1}", color="#348dc1")
        self.diff.setEnabled(other is not None)
        if other is not None:
            y = self.data[other, j].astype(float) * 1e6
            ax.plot(self.times, y, label=self.condition_names[other] or f"#{other+1}", color="#d87949")
            if self.diff.isChecked():
                ax.plot(self.times, x-y, label=f"#{i+1} − #{other+1}", color="#79954e")
        ax.set(xlabel=tr("时间 (ms)") if self.physical else tr("采样点序号"), ylabel="ERP (µV)")
        if self.polarity.isChecked():
            ax.invert_yaxis()
        ax.legend()
        style_canvas(fig, self.appearance.tokens)
        self.canvas.draw_idle()

    def export(self):
        export_figure(self, self.canvas.figure, self.appearance, "ERP.png")
