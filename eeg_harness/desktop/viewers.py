# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib import font_manager
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..application.manual import (
    ManualSaveService,
    annotation_path,
    load_annotations,
    save_annotations,
)
from ..core.file_inspector import inspect_file
from ..core.objects import new_id
from ..i18n import N_, tr
from .appearance import ensure_manager
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance
from .workbench_style import style_canvas
from .image_utils import read_image


def _with_montage(info):
    """返回带电极位置的 info 副本；没有位置信息时尝试标准 10-20。"""
    from ..intake.profiler import ensure_eeg_montage
    copy = info.copy()
    result = ensure_eeg_montage(copy)
    return copy if result["located_channels"] else None


def topomap_inputs(info, values):
    """Match the plotted values to located scalp channels in acquisition order."""
    import mne
    from ..intake.profiler import coordinate_evidence
    info = _with_montage(info)
    if info is None:
        return None, None
    located = set(coordinate_evidence(info)["located_channels"]) - set(info["bads"])
    picks = [i for i, name in enumerate(info.ch_names) if name in located]
    if len(picks) < 3:
        return None, None
    return mne.pick_info(info, picks), np.asarray(values)[picks]


def show_topomap(parent, info, values, time_s: float, title: str, unit: str = "µV"):
    """当前时刻的地形图（双击波形触发）。没有电极位置时给明确提示。"""
    import mne

    from ..ui_style import apply_style
    apply_style()
    info2, values = topomap_inputs(info, values)
    if info2 is None:
        QMessageBox.information(
            parent,
            tr("地形图"),
            tr("这份数据没有电极位置信息（montage），无法画地形图。"),
        )
        return None
    dialog = QDialog(parent)
    dialog.setWindowTitle(tr("地形图 · {time} ms", time=f"{time_s * 1000:.0f}"))
    dialog.resize(660, 600)
    layout = QVBoxLayout(dialog)
    canvas = FigureCanvas(Figure(figsize=(5.8, 5.2)))
    axis = canvas.figure.add_subplot(111)
    try:
        limit = float(np.nanmax(np.abs(values))) if np.size(values) else 0.0
        kwargs = {"axes": axis, "show": False, "cmap": "RdBu_r", "contours": 6}
        if limit > 0:
            kwargs["vlim"] = (-limit, limit)
        mne.viz.plot_topomap(np.asarray(values, dtype=float), info2, **kwargs)
    except Exception as exc:  # 电极名匹配不上等情况，明确报出来
        QMessageBox.warning(
            parent,
            tr("地形图"),
            tr("绘制失败：{error}", error=f"{type(exc).__name__}: {exc}"),
        )
        dialog.deleteLater()
        return None
    axis.set_title(f"{title} · {time_s * 1000:.0f} ms", fontsize=10, loc="left")
    layout.addWidget(canvas, 1)
    close = QPushButton(tr("关闭"))
    close.clicked.connect(dialog.accept)
    layout.addWidget(close)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.show()
    return dialog


class ViewerPanel(QWidget):
    saved = Signal(dict)

    def __init__(self, source: str | Path, job_id: str | None = None, store=None,
                 report_callback=None, parent=None):
        super().__init__(parent)
        self.source = Path(source).resolve()
        self.job_id = job_id
        self.store = store
        self.appearance = ensure_manager()
        self.report_callback = report_callback
        self.dirty = False

    def save(self) -> bool:
        self.dirty = False
        return True

    def _emit(self, receipt: dict) -> None:
        self.dirty = False
        self.saved.emit(receipt)

    def _select_for_report(self, payload: dict) -> None:
        if self.report_callback:
            self.report_callback(payload)


class RawViewer(ViewerPanel):
    """连续数据浏览器（eegplot 式）：固定时间窗 + 通道分块 + 幅值标尺。"""

    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        from ..io.registry import read_raw, detect_format
        self.raw = (read_raw(self.source, preload=False) if detect_format(self.source) != "unknown"
                    else mne.io.read_raw(self.source, preload=False, verbose="ERROR"))
        self.duration = float(self.raw.n_times / self.raw.info["sfreq"])
        self.position = 0.0
        self._annotation_focus = None
        self.ch_start = 0
        self.annotations = load_annotations(self.source, store=self.store)
        self.undo_stack = []
        self.editing_id = None
        self.setFocusPolicy(Qt.StrongFocus)

        root = QVBoxLayout(self)

        # ---- 第一行：模式与数值 ----
        controls = QHBoxLayout()
        self.mode = QComboBox()
        bridge = install_i18n()
        bridge.bind_combo(self.mode, (("EEG", "EEG"), ("PSG", "PSG"), ("epilepsy", "癫痫")))
        self.page = QDoubleSpinBox()
        self.page.setRange(0.5, 3600.0)
        self.page.setSingleStep(1.0)
        self.page.setSuffix(" s")
        self.page.setValue(min(10.0, max(0.5, self.duration)))
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(1.0, 5000.0)
        self.amplitude.setSuffix(" µV")
        self.amplitude.setValue(self._auto_amplitude())
        self.channel_count = QSpinBox()
        self.channel_count.setRange(1, max(1, len(self.raw.ch_names)))
        self.channel_count.setValue(min(12, len(self.raw.ch_names)))
        self.channel_order = QComboBox()
        bridge.bind_combo(self.channel_order, (("original", "原始顺序"), ("reverse", "反向顺序")))
        for label, widget in [(N_("模式"), self.mode), (N_("时间窗"), self.page),
                              (N_("幅值"), self.amplitude),
                              (N_("每页通道"), self.channel_count),
                              (N_("顺序"), self.channel_order)]:
            caption = QLabel()
            bridge.bind_text(caption, label)  # i18n: dynamic (N_ table)
            controls.addWidget(caption)
            controls.addWidget(widget)
        controls.addStretch(1)
        settings_panel = QWidget()
        settings_panel.setLayout(controls)
        settings_panel.hide()

        # ---- 第二行：翻页与缩放按钮（鼠标可完成全部操作） ----
        nav = self.wave_nav = QHBoxLayout()
        menu_button = QPushButton()
        bridge.bind_text(menu_button, "浏览工具")
        menu = QMenu(menu_button)
        menu_button.setMenu(menu)
        settings = menu.addAction("")
        bridge.bind_action(settings, "显示参数")
        settings.setCheckable(True)
        settings.toggled.connect(settings_panel.setVisible)
        nav_buttons = {"<<<<": N_("上一屏"), ">>": N_("下一屏")}
        for text, slot, tip in [
            ("<<<<", lambda: self.navigate(-self.page.value()), N_("整屏后退")),
            ("<<", lambda: self.navigate(-self.step()), N_("小幅后退")),
            (">", lambda: self.navigate(self.step()), N_("小幅前进")),
            (">>", lambda: self.navigate(self.page.value()), N_("整屏前进")),
            ("window_double", lambda: self.set_page(self.page.value() * 2), N_("时间窗加倍")),
            ("window_half", lambda: self.set_page(max(0.5, self.page.value() / 2)), N_("时间窗减半")),
            ("amplitude_up", lambda: self.set_amplitude(self.amplitude.value() * 1.25), N_("幅值 +25%")),
            ("amplitude_down", lambda: self.set_amplitude(self.amplitude.value() / 1.25), N_("幅值 -25%")),
            ("channel_previous", lambda: self.move_channels(-1), N_("上一组通道")),
            ("channel_next", lambda: self.move_channels(1), N_("下一组通道")),
            ("channels_double", lambda: self.set_channel_count(self.channel_count.value() * 2), N_("每页通道数 ×2")),
            ("channels_half", lambda: self.set_channel_count(max(1, self.channel_count.value() // 2)), N_("每页通道数 ÷2")),
            ("reset", self.reset_view, N_("回到开头并恢复默认显示")),
        ]:
            caption = nav_buttons.get(text)
            if caption is not None:
                button = QPushButton()
                bridge.bind_text(button, caption)  # i18n: dynamic (N_ table)
                bridge.bind_text(button, tip, prop="toolTip")  # i18n: dynamic (N_ table)
                button.clicked.connect(slot)
                nav.addWidget(button)
            else:
                action = menu.addAction("")
                bridge.bind_action(action, tip)  # i18n: dynamic (N_ table)
                action.triggered.connect(slot)
        nav.addWidget(menu_button)
        self.remove_dc_display = QCheckBox()
        bridge.bind_text(self.remove_dc_display, "去直流居中（仅视图）")
        bridge.bind_text(self.remove_dc_display, "仅在画布显示时减去每通道中位直流，便于查看带大直流偏置的原始脑电；不修改任何数据", prop="toolTip")
        self.remove_dc_display.setChecked(True)
        self.remove_dc_display.toggled.connect(lambda *_: self.draw())
        nav.addWidget(self.remove_dc_display)
        annotations = menu.addAction("")
        bridge.bind_action(annotations, "事件与标注")
        annotations.setCheckable(True)
        nav.addStretch(1)
        root.addLayout(nav)
        root.addWidget(settings_panel)

        # ---- 波形画布 + 标注侧栏 ----
        split = QSplitter(Qt.Horizontal)
        connect_appearance(self, self.appearance, self.draw)
        self.canvas = FigureCanvas(Figure(figsize=(9, 5)))
        available = {f.name for f in font_manager.fontManager.ttflist}
        self.plot_fonts = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                       "PingFang SC", "DejaVu Sans") if f in available]
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.setFocusProxy(self.canvas)
        self.canvas.installEventFilter(self)
        bridge.bind_text(self.canvas, "点击波形后：← → 移动时间，Shift + ← → 翻屏，"
                        "↑ ↓ 切换通道组，Home / End 跳到首屏 / 末屏", prop="toolTip")
        split.addWidget(self.canvas)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        annotation_caption = QLabel()
        bridge.bind_text(annotation_caption, "事件与人工标注（双击定位）")
        side_layout.addWidget(annotation_caption)
        self.annotation_list = QListWidget()
        self.annotation_list.itemDoubleClicked.connect(self._jump_to_annotation)
        side_layout.addWidget(self.annotation_list, 1)
        form = QFormLayout()
        self.start = QDoubleSpinBox()
        self.start.setRange(0, max(0.0, self.duration))
        self.start.setSuffix(" s")
        self.end = QDoubleSpinBox()
        self.end.setRange(0.001, max(0.001, self.duration + 0.001))
        self.end.setSuffix(" s")
        self.label = QLineEdit(tr("可疑片段"))
        for caption_source, widget in [(N_("起点"), self.start), (N_("终点"), self.end),
                                       (N_("标注"), self.label)]:
            caption = QLabel()
            bridge.bind_text(caption, caption_source)  # i18n: dynamic (N_ table)
            form.addRow(caption, widget)
        side_layout.addLayout(form)
        add = QPushButton(); bridge.bind_text(add, "标记 / 更新区间"); add.clicked.connect(self.add_annotation)
        edit = QPushButton(); bridge.bind_text(edit, "编辑选中人工标注"); edit.clicked.connect(self.edit_annotation)
        undo = QPushButton(); bridge.bind_text(undo, "撤销"); undo.clicked.connect(self.undo)
        save = QPushButton(); bridge.bind_text(save, "保存标注"); save.clicked.connect(self.save)
        report = QPushButton(); bridge.bind_text(report, "当前片段进报告"); report.clicked.connect(self.select_segment)
        report.setEnabled(self.report_callback is not None)
        for button in (add, edit, undo, save, report):
            side_layout.addWidget(button)
        split.addWidget(side)
        side.hide()
        annotations.toggled.connect(side.setVisible)
        split.setSizes([900, 260])
        root.addWidget(split, 1)

        self.status = QLabel()
        root.addWidget(self.status)
        self.readout = QLabel()
        bridge.bind_text(self.readout, "把鼠标移到波形上：显示时间 / 通道 / 幅值；滚轮可前后滚动")
        self.readout.setObjectName("monoHint")
        root.addWidget(self.readout)

        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_dblclick)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.channel_polarity = {}
        self.display_negative = False
        self.channel_gain = {}
        from ..application.manual import views_root
        from ..core.objects import object_hash
        self.bookmark_file = views_root(self.store) / "bookmarks" / (object_hash(str(self.source.resolve())) + ".json")
        try:
            self.bookmarks = json.loads(self.bookmark_file.read_bytes()) if self.bookmark_file.exists() else {}
        except (OSError, ValueError):
            self.bookmarks = {}
        self.reference_lines = menu.addAction("±75 µV")
        self.reference_lines.setCheckable(True)
        self.reference_lines.toggled.connect(self.draw)
        zoom = menu.addAction(""); bridge.bind_action(zoom, "放大当前波形"); zoom.triggered.connect(self.magnify)
        bookmarks = menu.addMenu(tr("波形书签"))
        bookmarks.aboutToShow.connect(lambda: self.bookmark_menu(bookmarks))
        compare = menu.addAction(""); bridge.bind_action(compare, "对照小波去眼电"); compare.triggered.connect(self.compare_wavelet)
        self._view = None

        self.page.valueChanged.connect(self._page_changed)
        self.amplitude.valueChanged.connect(self.draw)
        self.channel_count.valueChanged.connect(self._channel_count_changed)
        self.channel_order.currentTextChanged.connect(self.draw)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        bridge.bind_refresh(self, self._refresh_language)
        self._sync_range()
        self._reload_annotation_list()
        self.draw()

    def view_state(self):
        return {"mode": self.mode.currentData(), "page": self.page.value(), "amplitude": self.amplitude.value(),
                "channel_count": self.channel_count.value(), "ch_start": self.ch_start, "position": self.position}

    def restore_view_state(self, state):
        self.mode.setCurrentIndex(self.mode.findData(state["mode"]))
        self.set_page(state["page"])
        self.set_amplitude(state["amplitude"])
        self.set_channel_count(state["channel_count"])
        self.ch_start = state["ch_start"]
        self.navigate(state["position"] - self.position)

    # ---------------- 显示参数 ----------------
    def _auto_amplitude(self) -> float:
        """每个通道占用的高度（µV），按数据 99 分位自动定。"""
        try:
            stop = min(self.raw.n_times, int(min(10.0, self.duration) * self.raw.info["sfreq"]))
            head = self.raw.get_data(picks=range(min(16, len(self.raw.ch_names))),
                                     start=0, stop=stop) * 1e6
            finite = head[np.isfinite(head)]
            level = float(np.percentile(np.abs(finite), 99)) if finite.size else 20.0
            return max(2.0, min(1000.0, level * 2.0))
        except Exception:
            return 100.0

    def step(self) -> float:
        """小幅翻页： 1 秒 / 1/5 屏。"""
        return 1.0 if self.page.value() > 5.0 else self.page.value() / 5.0

    def set_page(self, value: float) -> None:
        self.page.setValue(max(0.5, min(3600.0, value)))

    def set_amplitude(self, value: float) -> None:
        self.amplitude.setValue(max(1.0, min(5000.0, value)))

    def set_channel_count(self, value: int) -> None:
        self.channel_count.setValue(max(1, min(self.channel_count.maximum(), int(value))))

    def move_channels(self, direction: int) -> None:
        count = self.channel_count.value()
        limit = max(0, len(self.raw.ch_names) - count)
        self.ch_start = max(0, min(limit, self.ch_start + direction * count))
        self.draw()

    def _channel_count_changed(self) -> None:
        limit = max(0, len(self.raw.ch_names) - self.channel_count.value())
        self.ch_start = min(self.ch_start, limit)
        self.draw()

    def _refresh_mode_hint(self) -> None:
        self._mode_changed(self.mode.currentIndex(), reset=False)

    def _refresh_language(self) -> None:
        """语言切换后重排动态文案：模式提示、标注清单、状态行。"""
        self._refresh_mode_hint()
        self._reload_annotation_list()
        self.draw()

    def _mode_changed(self, index: int, *, reset=True) -> None:
        mode = self.mode.itemData(index) if index is not None and index >= 0 else "EEG"
        if reset:
            self.page.setValue({"EEG": 10.0, "PSG": 30.0, "epilepsy": 30.0}.get(mode, 10.0))
        self.label.setPlaceholderText({
            "PSG": "Wake / N1 / N2 / N3 / REM",
            "epilepsy": tr("可疑片段（人工，不是自动候选）"),
        }.get(mode, tr("区间标注")))
        self.draw()

    def _page_changed(self, value: float) -> None:
        anchor = self.position if self._annotation_focus is None else self._annotation_focus
        self.position = min(anchor, max(0.0, self.duration - value))
        self._sync_range()
        self.draw()

    def _sync_range(self) -> None:
        self.start.setValue(self.position)
        self.end.setValue(min(self.duration, self.position + self.page.value()))

    def navigate(self, delta: float) -> None:
        self._annotation_focus = None
        self.position = min(max(0.0, self.position + delta), max(0.0, self.duration - self.page.value()))
        self._sync_range()
        self.draw()

    def bookmark_menu(self, menu):
        menu.clear()
        menu.addAction(tr("保存当前位置"), self.add_bookmark)
        for name, position in self.bookmarks.items():
            menu.addAction(f"{position:.2f} s · {name}", lambda p=position: self.navigate(p - self.position))

    def add_bookmark(self):
        from PySide6.QtWidgets import QInputDialog
        name, accepted = QInputDialog.getText(self, tr("波形书签"), tr("书签名称"))
        if accepted and name.strip():
            self.bookmarks[name.strip()] = self.position
            from ..core.store import atomic_write_json
            atomic_write_json(self.bookmark_file, self.bookmarks)

    def magnify(self):
        from .wave_detail import WaveDetail
        fs = self.raw.info['sfreq']
        width = max(1, round(self.page.value()*fs))
        initial = min(self.raw.n_times-1, max(0, round(self.position*fs)))
        starts = sorted({0, *range(initial % width, self.raw.n_times, width)})
        def read(channel, page):
            start = starts[page]
            stop = starts[page + 1] if page + 1 < len(starts) else self.raw.n_times
            data = self.raw.get_data(picks=[channel], start=start, stop=stop)[0]
            return np.arange(start, stop)/fs, data * 1e6 * self.channel_polarity.get(channel, 1)
        dialog = WaveDetail(self, tr('放大当前波形'), self.raw.ch_names, read, unit='s',
                            pages=len(starts), first=starts.index(initial), negative=self.display_negative)
        dialog.selector.setCurrentIndex(self._view["indices"][0] if self._view else self.ch_start)
        dialog.show()
        return dialog

    def compare_wavelet(self):
        if not self._view:
            return
        from ..plugins import load_plugin
        disabled = self.appearance.settings.value("plugins/disabled", [], type=list)
        try:
            cleaner = load_plugin("wavelet_rls", "preprocess", disabled=disabled)
            candidate = cleaner(self.raw)
        except (ValueError, ImportError) as exc:
            QMessageBox.information(self, tr("对照小波去眼电"), str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("对照小波去眼电"))
        dialog.resize(800, 660)
        root = QVBoxLayout(dialog)
        figure = Figure(layout="constrained")
        canvas = FigureCanvas(figure)
        root.addWidget(canvas)
        sfreq = self.raw.info["sfreq"]
        start = max(0, round(self.position * sfreq))
        stop = min(self.raw.n_times, start + round(self.page.value() * sfreq))
        times = np.arange(start, stop) / sfreq
        before = self.raw.get_data(start=start, stop=stop)
        after = candidate.get_data(start=start, stop=stop)
        channels = mne.pick_types(self.raw.info, eeg=True, exclude="bads")
        for axis, index in zip(figure.subplots(len(channels), 1, sharex=True), channels):
            axis.plot(times, before[index] * 1e6, lw=.6, label=tr("处理前"))
            axis.plot(times, after[index] * 1e6, lw=.6, label=tr("候选结果"))
            axis.set_ylabel(self.raw.ch_names[index])
        figure.axes[0].legend(loc="upper right")
        figure.axes[-1].set_xlabel(tr("时间 (s)"))
        style_canvas(figure, self.appearance.tokens)
        dialog.exec()

    def _label_index(self, event):
        if not self._view:
            return None
        for tick, index in zip(self.canvas.figure.axes[0].get_yticklabels(), self._view["indices"]):
            if tick.get_window_extent().contains(event.x, event.y):
                return index
        return None

    def _on_scroll(self, event) -> None:
        label = self._label_index(event)
        if label is not None:
            gain = self.channel_gain.get(label, 1.) * (1.2 if event.button == "up" else 1 / 1.2)
            self.channel_gain[label] = float(np.clip(gain, .1, 10))
            self.draw()
            return
        if event.inaxes is None:
            return
        step = self.page.value() / 10.0
        self.navigate(step if event.button == "down" else -step)

    def reset_view(self) -> None:
        self.position = 0.0
        self._annotation_focus = None
        self.ch_start = 0
        self.page.setValue({"EEG": 10.0, "PSG": 30.0, "epilepsy": 30.0}.get(self.mode.currentData(), 10.0))
        self.amplitude.setValue(self._auto_amplitude())
        self.channel_count.setValue(min(12, len(self.raw.ch_names)))
        self.channel_order.setCurrentIndex(0)
        self._sync_range()
        self.draw()

    # ---------------- 标注 ----------------
    def _jump_to_annotation(self, item: QListWidgetItem) -> None:
        onset = item.data(Qt.UserRole)
        if onset is not None:
            self._annotation_focus = max(0.0, float(onset))
            self.position = min(self._annotation_focus, max(0.0, self.duration - self.page.value()))
            self._sync_range()
            self.draw()

    def _reload_annotation_list(self) -> None:
        self.annotation_list.clear()
        # Raw annotations include first_time, while the viewer starts at sample zero.
        sfreq = float(self.raw.info["sfreq"])
        relative = self.raw.annotations.onset - self.raw.first_time
        self._annotation_samples = np.rint(relative * sfreq).astype(np.int64)
        for sample, description in zip(self._annotation_samples, self.raw.annotations.description):
            onset = float(sample) / sfreq
            item = QListWidgetItem(tr("原始  {time}s  {description}",
                                      time=f"{onset:.3f}", description=str(description)))
            item.setData(Qt.UserRole, onset)
            self.annotation_list.addItem(item)
        for ann in self.annotations:
            item = QListWidgetItem(tr("人工  {start}–{end}s  {description}  [{mode}]",
                                      start=f"{ann['onset']:.3f}", end=f"{ann['end']:.3f}",
                                      description=ann["description"], mode=ann.get("mode", "EEG")))
            item.setData(Qt.UserRole, float(ann["onset"]))
            self.annotation_list.addItem(item)

    def edit_annotation(self) -> None:
        index = self.annotation_list.currentRow() - len(self.raw.annotations)
        if index < 0 or index >= len(self.annotations):
            QMessageBox.information(self, tr("编辑标注"), tr("请选择一条人工标注"))
            return
        annotation = self.annotations[index]
        self.editing_id = annotation["id"]
        self.start.setValue(annotation["onset"]); self.end.setValue(annotation["end"])
        self.label.setText(annotation["description"]); self.mode.setCurrentIndex(max(0, self.mode.findData(annotation.get("mode", "EEG"))))

    def add_annotation(self) -> None:
        if self.end.value() <= self.start.value():
            QMessageBox.warning(self, tr("标注"), tr("终点必须晚于起点"))
            return
        description = self.label.text().strip()
        if not description:
            QMessageBox.warning(self, tr("标注"), tr("请填写标注或人工分期"))
            return
        self.undo_stack.append(json.loads(json.dumps(self.annotations)))
        values = {
            "id": self.editing_id or new_id("ANN"), "onset": self.start.value(), "end": self.end.value(),
            "duration": self.end.value() - self.start.value(), "description": description,
            "mode": self.mode.currentData(), "source": "manual",
        }
        existing = next((index for index, item in enumerate(self.annotations)
                         if item["id"] == self.editing_id), None)
        if existing is None:
            self.annotations.append(values)
        else:
            self.annotations[existing] = values
        self.editing_id = None
        self.dirty = True
        self._reload_annotation_list()
        self.draw()

    # ---------------- 交互 ----------------
    def eventFilter(self, obj, event):
        if obj is self.canvas and event.type() == QEvent.KeyPress:
            event.ignore()
            self.keyPressEvent(event)
            return event.isAccepted()
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        page = self.page.value()
        step = page if event.modifiers() & Qt.ShiftModifier else self.step()
        if event.key() == Qt.Key_Left:
            self.navigate(-step); event.accept(); return
        if event.key() == Qt.Key_Right:
            self.navigate(step); event.accept(); return
        if event.key() in {Qt.Key_PageUp, Qt.Key_Up}:
            self.move_channels(-1); event.accept(); return
        if event.key() in {Qt.Key_PageDown, Qt.Key_Down}:
            self.move_channels(1); event.accept(); return
        if event.key() in {Qt.Key_Home, Qt.Key_End}:
            self.navigate(-self.duration if event.key() == Qt.Key_Home else self.duration)
            event.accept(); return
        if event.key() in {Qt.Key_Plus, Qt.Key_Equal}:
            self.set_amplitude(self.amplitude.value() * 1.2); event.accept(); return
        if event.key() == Qt.Key_Minus:
            self.set_amplitude(self.amplitude.value() / 1.2); event.accept(); return
        if event.matches(QKeySequence.Save):
            self.save(); event.accept(); return
        super().keyPressEvent(event)

    def _on_dblclick(self, event) -> None:
        """双击波形 → 该时刻地形图。"""
        label = self._label_index(event)
        if label is not None:
            if getattr(event, "dblclick", False) or event.button == 3:
                self.channel_polarity[label] = -self.channel_polarity.get(label, 1)
                self.draw()
            return
        if not getattr(event, "dblclick", False) or event.inaxes is None or event.xdata is None:
            return
        sfreq = float(self.raw.info["sfreq"])
        sample = int(np.clip(round(float(event.xdata) * sfreq), 0, self.raw.n_times - 1))
        picks = mne.pick_types(self.raw.info, eeg=True, exclude=[])
        if not len(picks):
            QMessageBox.information(self, tr("地形图"), tr("这份数据没有 EEG 通道。"))
            return
        values = self.raw.get_data(picks=picks, start=sample, stop=sample + 1)[:, 0] * 1e6
        show_topomap(self, mne.pick_info(self.raw.info, picks), values,
                     sample / sfreq, self.source.name)

    def _on_motion(self, event) -> None:
        view = self._view
        if not view or event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        times, data = view["times"], view["data"]
        if not len(times):
            return
        column = int(np.clip(round((float(event.xdata) - times[0]) * self.raw.info["sfreq"]),
                             0, len(times) - 1))
        spacing = max(view["spacing"], 1e-9)
        rows = len(view["indices"])
        row = int(np.clip(round((rows - 1) - float(event.ydata) / spacing), 0, rows - 1))
        channel = self.raw.ch_names[view["indices"][row]]
        self.readout.setText(
            tr("t={time}s · 通道 {channel} · {value} µV", time=f"{times[column]:.3f}",
               channel=channel, value=f"{float(data[row, column]):+.1f}"))

    def undo(self) -> None:
        if self.undo_stack:
            self.annotations = self.undo_stack.pop()
            self.dirty = True
            self._reload_annotation_list()
            self.draw()

    def save(self) -> bool:
        payload = save_annotations(
            self.source, self.annotations,
            {"page_s": self.page.value(), "amplitude_uv": self.amplitude.value(),
             "channel_count": self.channel_count.value(), "channel_start": self.ch_start,
             "channel_order": self.channel_order.currentData(),
             "mode": self.mode.currentData()},
            job_id=self.job_id, store=self.store)
        self.status.setText(tr("已保存：{path}", path=annotation_path(self.source, store=self.store)))
        self._emit(payload.get("save_receipt") or payload)
        return True

    def select_segment(self) -> None:
        if not self.save():
            return
        self._select_for_report({
            "kind": "waveform_segment", "path": str(annotation_path(self.source, store=self.store)),
            "source": str(self.source), "start": self.start.value(), "end": self.end.value(),
            "description": self.label.text(), "mode": self.mode.currentData(),
        })

    # ---------------- 绘制 ----------------
    def draw(self) -> None:
        sfreq = float(self.raw.info["sfreq"])
        start = max(0, round(self.position * sfreq))
        stop = min(self.raw.n_times, round((self.position + self.page.value()) * sfreq))
        count = min(self.channel_count.value(), len(self.raw.ch_names))
        self.ch_start = max(0, min(self.ch_start, max(0, len(self.raw.ch_names) - count)))
        indices = list(range(self.ch_start, self.ch_start + count))
        if self.channel_order.currentData() == "reverse":
            indices = indices[::-1]
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        self._view = None
        spacing = float(self.amplitude.value())
        if stop > start and indices:
            data = self.raw.get_data(picks=indices, start=start, stop=stop) * 1e6
            sign = -1 if self.display_negative else 1
            data *= sign * np.array([self.channel_polarity.get(i, 1) for i in indices])[:, None]
            times = np.arange(start, stop) / sfreq
            dc_medians = np.median(data, axis=1, keepdims=True)
            use_dc = bool(getattr(self, "remove_dc_display", None) and self.remove_dc_display.isChecked())
            plot_data = (data - dc_medians) if use_dc else data
            max_dc_mv = float(np.max(np.abs(dc_medians))) / 1000.0 if len(dc_medians) else 0.0
            self._view = {"times": times, "data": data, "indices": indices, "spacing": spacing, "dc_centered": use_dc, "max_dc_mv": max_dc_mv}
            for row, channel_index in enumerate(indices):
                offset = (len(indices) - row - 1) * spacing
                gain = self.channel_gain.get(channel_index, 1.)
                bar = getattr(self, "source_bar", None)
                label = bar.buttons[bar.current].text() if bar and bar.peer and row == 0 else None
                ax.plot(times, plot_data[row] * gain + offset, lw=0.7, color=self.appearance.tokens["BODY"], label=label)
                if self.reference_lines.isChecked():
                    ax.axhline(offset + 75 * gain, color="#A4483F", alpha=.33, lw=.5)
                    ax.axhline(offset - 75 * gain, color="#A4483F", alpha=.33, lw=.5)
            if bar and bar.peer:
                bar.plot_peer(ax, indices, times, spacing, sign)
            ax.set_yticks([(len(indices) - 1 - row) * spacing for row in range(len(indices))])
            ax.set_yticklabels([self.raw.ch_names[i] for i in indices], fontsize=8, fontfamily=self.plot_fonts)
            ax.set_ylim(-spacing * 1.05, (len(indices) - 1) * spacing + spacing * 0.6)
            ax.set_xlim(times[0], times[-1])
            first, last = np.searchsorted(self._annotation_samples, [start, stop])
            if first < last:
                markers = self._annotation_samples[first:last] / sfreq
                ax.vlines(markers, 0, 1, transform=ax.get_xaxis_transform(), gid="raw-annotations",
                          color="#327CA6", linewidth=1.2, alpha=.7, zorder=3)
                if len(markers) <= 12:
                    labels = {}
                    for onset, label in zip(markers, self.raw.annotations.description[first:last]):
                        labels.setdefault(onset, []).append(str(label))
                    for onset, descriptions in labels.items():
                        ax.text(onset, .99, " / ".join(descriptions)[:32], transform=ax.get_xaxis_transform(),
                                color="#327CA6", fontsize=8, va="top", clip_on=True, parse_math=False,
                                fontfamily=self.plot_fonts, ha="left" if onset < (times[0] + times[-1]) / 2 else "right")
            # 幅值标尺（eegplot 的 scale bar），放在最低通道下方的留白里
            span = times[-1] - times[0]
            x0 = times[0] + 0.02 * span
            y0 = -spacing * 0.95
            ax.plot([x0, x0], [y0, y0 + spacing * 0.7], color="#A4483F", lw=2.2, solid_capstyle="butt")
            ax.text(x0 + 0.01 * span, y0 + spacing * 0.35,
                    f"{spacing:.0f} µV", fontsize=8, va="center", color="#A4483F")
        for ann in self.annotations:
            if ann["end"] >= self.position and ann["onset"] <= self.position + self.page.value():
                ax.axvspan(max(self.position, ann["onset"]),
                           min(self.position + self.page.value(), ann["end"]),
                           color="#C8A870", alpha=0.2)
        ax.set_xlabel("Time (s)")
        mode_title = {"epilepsy": tr("癫痫")}.get(self.mode.currentData(), self.mode.currentData())
        ax.set_title(f"{self.source.name} · {mode_title}", loc="left", fontfamily=self.plot_fonts)
        style_canvas(fig, self.appearance.tokens)
        fig.tight_layout()
        self.canvas.draw_idle()
        first = self.ch_start + 1
        last = min(len(self.raw.ch_names), self.ch_start + count)
        status_txt = tr(
            "{start}–{end} / {duration}s · 通道 {first}–{last} / {total} · {count} 条人工标注 · {state}",
            start=f"{self.position:.2f}",
            end=f"{min(self.duration, self.position + self.page.value()):.2f}",
            duration=f"{self.duration:.2f}", first=first, last=last,
            total=len(self.raw.ch_names), count=len(self.annotations),
            state=tr("未保存") if self.dirty else tr("已保存"),
        )
        if self._view and self._view.get("dc_centered") and float(self._view.get("max_dc_mv") or 0.0) >= 0.2:
            status_txt += " · " + tr(
                "原始直流偏置 ≈ {mv} mV（已仅作视图居中显示，原数据未修改）",
                mv=f"{float(self._view['max_dc_mv']):.2f}",
            )
        self.status.setText(status_txt)


class EpochsViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        from .workbench_style import preview_epoch_qc

        self.epochs = mne.read_epochs(self.source, preload=True, verbose="ERROR")
        self.display_negative = False
        self.saved_keep = {index: True for index in range(len(self.epochs))}
        self.keep = dict(self.saved_keep)
        self.user_touched: set[int] = set()
        self.suggested_bad: set[int] = set()
        root = QVBoxLayout(self)
        root.setSpacing(4)
        controls = QHBoxLayout()
        bridge = install_i18n()
        condition_caption = QLabel()
        bridge.bind_text(condition_caption, "条件")
        controls.addWidget(condition_caption)
        self.condition = QComboBox()
        self.condition.addItem(tr("全部"), "all")
        for name in self._condition_names():
            self.condition.addItem(name, name)
        bridge.bind_combo_labels(self.condition, {"all": "全部"})
        controls.addWidget(self.condition)

        self.review_toggle = QPushButton()
        bridge.bind_text(self.review_toggle, "试次清单 (A)")
        self.review_toggle.setCheckable(True)
        controls.addWidget(self.review_toggle)

        self.suspect_only = QCheckBox()
        bridge.bind_text(self.suspect_only, "只看可疑/建议")
        bridge.bind_text(self.suspect_only, "仅显示阈值建议标红或人工拟剔除的物理试次", prop="toolTip")

        manifest = self.store.load_manifest(self.job_id) if self.store and self.job_id else None
        active_ep = self.store.active_id(self.job_id, "epochs") if self.store and self.job_id else None
        has_ar = bool(manifest and active_ep and any(
            a.kind == "review" and a.step == "detect_epoch_artifacts" and not a.meta.get("superseded") and active_ep in (a.parents or [])
            for a in manifest.artifacts
        ))
        self.qc_engine = QComboBox()
        opts = []
        if has_ar:
            opts.append(("autoreject_artifact", N_("AutoReject 产物建议")))
        opts.extend([
            ("ptp150", N_("±150 µV 峰峰值建议")),
            ("ptp100", N_("±100 µV 峰峰值建议")),
            ("manual", N_("人工复核")),
        ])
        for k, lbl in opts:
            self.qc_engine.addItem(tr(lbl), k)  # i18n: dynamic
        init_res = preview_epoch_qc(self.epochs, self.qc_engine.currentData(), job_id=self.job_id, store=self.store)
        self.suggested_bad = set(init_res["bad_indices"])
        self.suspects = set(self.suggested_bad)
        self.suspect_only.setChecked(False)
        self.suspect_only.toggled.connect(self.reload_trials)
        controls.addWidget(self.suspect_only)
        controls.addWidget(self.qc_engine)

        self.apply_sug_btn = QPushButton()
        bridge.bind_text(self.apply_sug_btn, "采用建议")
        self.apply_sug_btn.clicked.connect(self.apply_qc_suggestion)
        controls.addWidget(self.apply_sug_btn)

        self.compare_toggle = QPushButton()
        bridge.bind_text(self.compare_toggle, "均值对比")
        self.compare_toggle.setCheckable(True)
        self.compare_toggle.toggled.connect(self._toggle_agg_compare)
        controls.addWidget(self.compare_toggle)

        tools_btn = QPushButton()
        bridge.bind_text(tools_btn, "试次工具")
        tools_menu = QMenu(tools_btn)
        act_avg = tools_menu.addAction("", self.draw_average)
        bridge.bind_action(act_avg, "显示保留试次平均")
        act_restore = tools_menu.addAction("", self.restore_saved_keep)
        bridge.bind_action(act_restore, "撤销未保存标记")
        self.bad_channels = set(self.epochs.info["bads"])
        self.bad_policy = "mark"
        self._saved_bad_settings = (self.bad_channels.copy(), self.bad_policy)
        self._bad_status = False
        if self.job_id and self.store and self.store.load_plan(self.job_id).parsed.get("guided"):
            act_bads = tools_menu.addAction("", self.edit_bad_channels)
            bridge.bind_action(act_bads, "坏道")
        tools_btn.setMenu(tools_menu)
        controls.addWidget(tools_btn)

        self.save_btn = QPushButton()
        self.save_btn.setObjectName("primary")
        bridge.bind_text(self.save_btn, "保存为新版本")
        self.save_btn.clicked.connect(self.save)
        controls.addWidget(self.save_btn)
        controls.addStretch(1)
        root.addLayout(controls)

        # Collapsible robust-aggregation bar (only visible when "均值对比" toggled on)
        self.agg_bar_host = QWidget()
        agg_bar = QHBoxLayout(self.agg_bar_host)
        agg_bar.setContentsMargins(0, 0, 0, 0)
        agg_bar.setSpacing(6)
        agg_bar.addWidget(QLabel(tr("试次聚合:")))
        self.agg_method = QComboBox()
        for k, lbl in (("mean", N_("算术平均 (Mean)")), ("kde", N_("KDE 稳健聚合")), ("trimmed_mean", N_("截尾均值")), ("median", N_("中位数"))):
            self.agg_method.addItem(tr(lbl), k)  # i18n: dynamic
        self.agg_method.setCurrentIndex(1)
        self.agg_method.currentIndexChanged.connect(self._draw_agg_compare)
        agg_bar.addWidget(self.agg_method)
        self.compare_ch = QComboBox()
        for ch in [self.epochs.ch_names[i] for i in mne.pick_types(self.epochs.info, eeg=True, exclude="bads")]:
            self.compare_ch.addItem(ch, ch)
        pz_idx = next((i for i in range(self.compare_ch.count()) if self.compare_ch.itemData(i).upper() == "PZ"), 0)
        self.compare_ch.setCurrentIndex(max(0, pz_idx))
        self.compare_ch.currentIndexChanged.connect(self._draw_agg_compare)
        agg_bar.addWidget(self.compare_ch)
        agg_bar.addStretch(1)
        self.agg_bar_host.hide()
        root.addWidget(self.agg_bar_host)

        self.qc_engine.currentIndexChanged.connect(self._reapply_qc_engine)

        self.trials = QListWidget()
        self.trials.itemChanged.connect(self._trial_changed)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.trials)
        self.trials.hide()
        self.review_toggle.toggled.connect(self.trials.setVisible)
        self.host = QWidget()
        self.plot_layout = QVBoxLayout(self.host)
        self.plot_layout.setContentsMargins(0, 0, 0, 0)
        split.addWidget(self.host)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)
        self.agg_compare_canvas = FigureCanvas(Figure(figsize=(7, 2.0), layout="constrained"))
        self.agg_compare_canvas.setMinimumHeight(175)
        self.agg_compare_canvas.hide()
        root.addWidget(self.agg_compare_canvas)

        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.browser = None
        connect_appearance(self, self.appearance, self._theme_browser)
        self.condition.currentTextChanged.connect(self.reload_trials)
        bridge.bind_refresh(self, self._refresh_language)
        self._last_saved_msg = ""
        self._update_qc_status()
        self.reload_trials()

    def _condition_names(self) -> list[str]:
        from ..pipeline.overlap_epochs import list_conditions
        return list_conditions(self.epochs)

    def _memberships(self, index: int) -> list[str]:
        from ..pipeline.overlap_epochs import memberships_at
        return memberships_at(self.epochs, index)

    def _condition_indices(self) -> list[int]:
        code = self.condition.currentData()
        indices = range(len(self.epochs))
        if code not in (None, "all"):
            indices = [index for index in indices if code in self._memberships(index)]
        if self.suspect_only.isChecked():
            indices = [index for index in indices if index in self.suspects or not self.keep[index]]
        return list(indices)

    def _refresh_language(self) -> None:
        """语言切换后重排试次清单（不动浏览器里的选中与标记）。"""
        self._fill_trials()
        if self._bad_status:
            self._show_bad_status()

    def _show_bad_status(self):
        names = {"mark": N_("保留坏道标记"), "interpolate": N_("插值坏道"), "drop": N_("排除坏道")}
        policy = tr(names[self.bad_policy])  # i18n: dynamic
        self.status.setText(tr("{count} 个坏道待保存 · {policy}", count=len(self.bad_channels), policy=policy))

    def reload_trials(self) -> None:
        self._fill_trials()
        self._open_browser()

    def _fill_trials(self) -> None:
        self.trials.blockSignals(True)
        self.trials.clear()
        for index in self._condition_indices():
            condition = " / ".join(self._memberships(index))
            item = QListWidgetItem(tr("试次 {index} · {condition}", index=index, condition=condition))
            item.setData(Qt.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if self.keep[index] else Qt.Unchecked)
            self.trials.addItem(item)
        self.trials.blockSignals(False)

    def view_state(self):
        position = {}
        if self.browser is not None:
            position = {key: getattr(self.browser.mne, key) for key in ("t_start", "ch_start", "scale_factor", "duration")}
        return {"condition": self.condition.currentData(), "suspects": self.suspect_only.isChecked(),
                "position": position}

    def restore_view_state(self, state):
        self.condition.blockSignals(True)
        self.suspect_only.blockSignals(True)
        self.condition.setCurrentIndex(self.condition.findData(state["condition"]))
        self.suspect_only.setChecked(state["suspects"])
        self.condition.blockSignals(False)
        self.suspect_only.blockSignals(False)
        self._fill_trials()
        self._open_browser(state["position"])

    def set_display_polarity(self, negative):
        if self.display_negative != negative:
            position = self.view_state()["position"]
            self.display_negative = negative
            self._open_browser(position)

    def _open_browser(self, position=None):
        from matplotlib import pyplot as plt
        if self.browser is not None:
            self.destroyed.disconnect(self._dispose_plot)
            self.plot_layout.removeWidget(self.canvas)
            self.canvas.hide()
            self._dispose_plot()
            self.canvas.deleteLater()
            self.browser = None
        indices = self._condition_indices()
        if not indices:
            return
        # MNE may drop marked trials on close; only give it an independent subset.
        subset = self.epochs[indices]
        if self.display_negative:
            subset.apply_function(np.negative, picks="data", verbose=False)
        subset.info["bads"] = sorted(self.bad_channels)
        if plt.get_backend().lower() != "qtagg":
            plt.switch_backend("QtAgg")
        with mne.viz.use_browser_backend("matplotlib"), plt.ioff():
            fig = subset.plot(show=False, block=False, scalings="auto", picks="data",
                              events=subset.events, n_epochs=min(10, len(subset)),
                              n_channels=16, title="Epochs Browser")
        help_button = getattr(fig.mne, "button_help", None)
        if help_button is not None:
            help_button.ax.set_visible(False)
        if getattr(fig.canvas, "toolbar", None) is not None:
            fig.canvas.toolbar.hide()
        self.browser = fig
        if position:
            for key, value in position.items():
                setattr(fig.mne, key, value)
            fig._update_picks()
            fig._update_hscroll()
            fig._update_vscroll()
            fig._redraw()
        self.canvas = fig.canvas
        self.plot_layout.addWidget(self.canvas)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.setFocusProxy(self.canvas)
        self.canvas.installEventFilter(self)
        self.canvas.setFocus()
        self._browser_indices = indices
        self._epoch_colors = [p.get_facecolor() for p in fig.mne.ax_hscroll.patches[:len(indices)]]
        self._update_browser_marks()
        self._theme_browser()
        self.canvas.mpl_connect("button_press_event", self._read_browser_marks)
        self._dispose_plot = lambda *_: plt.close(fig)
        self.destroyed.connect(self._dispose_plot)

    def _theme_browser(self):
        if self.browser is None:
            return
        fig, t = self.browser, self.appearance.tokens
        style_canvas(fig, t)
        fig.mne.bgcolor = t["CARD"]
        fig.mne.fgcolor = t["BODY"]
        fig.mne.ch_color_dict = dict(fig.mne.ch_color_dict, eeg=t["BODY"])
        fig._redraw(update_data=False)
        self.canvas.draw_idle()

    def eventFilter(self, obj, event):
        if obj is getattr(self, "canvas", None) and event.type() == QEvent.KeyPress:
            if event.key() == Qt.Key_A and event.modifiers() == Qt.NoModifier:
                self.review_toggle.toggle()
                return True
            if event.key() == Qt.Key_Escape:
                # The embedded canvas lives as long as the preview panel.
                return True
        return super().eventFilter(obj, event)

    def _update_browser_marks(self):
        fig = self.browser
        if fig is None:
            return
        fig.mne.bad_epochs = [int(self.epochs.selection[i]) for i in self._browser_indices
                              if not self.keep[i]]
        fig.mne.info["bads"] = sorted(self.bad_channels)
        for row, i in enumerate(self._browser_indices):
            fig.mne.ax_hscroll.patches[row].set_color(
                self._epoch_colors[row] if self.keep[i] else fig.mne.epoch_color_bad)
        fig._redraw()

    def _update_qc_status(self) -> None:
        dropped = sum(1 for k in self.keep.values() if not k)
        sug = len(self.suggested_bad)
        kept = len(self.keep) - dropped
        legend = tr("波形单击标红=拟剔除 · 清单勾选=保留")
        if self.dirty:
            self._last_saved_msg = ""
            state_txt = tr("本次拟剔除 {dropped} 段（保留 {kept} / {total}，当前算法建议 {sug} 段）· 尚未保存",
                           dropped=dropped, kept=kept, total=len(self.keep), sug=sug)
            self.status.setText(f"{legend}  |  {state_txt}")
        elif self._last_saved_msg:
            self.status.setText(self._last_saved_msg)
        else:
            state_txt = tr("当前版本保留 {kept}/{total} 段 · 算法建议 {sug} 段", kept=kept, total=len(self.keep), sug=sug)
            self.status.setText(f"{legend}  |  {state_txt}")

    def _refresh_dirty(self):
        self.dirty = (self.keep != self.saved_keep or
                      (self.bad_channels, self.bad_policy) != self._saved_bad_settings)

    def _read_browser_marks(self, event=None):
        if self.browser is None:
            return
        m = self.browser.mne
        marked = set(m.bad_epochs)
        self.trials.blockSignals(True)
        try:
            for row, i in enumerate(self._browser_indices):
                keep = int(self.epochs.selection[i]) not in marked
                if self.keep[i] != keep:
                    self.keep[i] = keep
                    self.user_touched.add(i)
                    self.trials.item(row).setCheckState(Qt.Checked if keep else Qt.Unchecked)
        finally:
            self.trials.blockSignals(False)
        if set(m.info["bads"]) != self.bad_channels:
            self.bad_channels = set(m.info["bads"])
        self._refresh_dirty()
        self._update_qc_status()
        self._draw_agg_compare()

    def _trial_changed(self, item):
        idx = int(item.data(Qt.UserRole))
        self.keep[idx] = item.checkState() == Qt.Checked
        self.user_touched.add(idx)
        self._refresh_dirty()
        self._update_browser_marks()
        self._update_qc_status()
        self._draw_agg_compare()

    def focus_source_trial(self, trial_index, condition_name=None):
        matches = np.flatnonzero(self.epochs.selection == trial_index)
        if not len(matches):
            return False
        target = int(matches[0])
        self.suspect_only.setChecked(False)
        if condition_name and self.condition.findData(condition_name) >= 0:
            self.condition.setCurrentIndex(self.condition.findData(condition_name))
            rows = self._condition_indices()
            if target not in rows:
                rows = None
        else:
            rows = None
        if rows is None:
            for index in range(self.condition.count()):
                self.condition.setCurrentIndex(index)
                rows = self._condition_indices()
                if target in rows:
                    break
            else:
                return False
        position = self.view_state()["position"]
        if self.browser is not None:
            step = len(self.epochs.times) / self.epochs.info["sfreq"]
            position["t_start"] = min(rows.index(target) * step, max(0, len(rows) * step - position["duration"]))
            self._open_browser(position)
        for index in range(self.trials.count()):
            if self.trials.item(index).data(Qt.UserRole) == target:
                self.trials.setCurrentRow(index)
                break
        return True

    def open_trial_image(self, channel):
        selected = self.epochs.copy()
        if self.display_negative:
            selected.apply_function(np.negative, picks=[channel], verbose=False)
        selected.plot_image(picks=[channel], combine=None, show=True)

    def _reapply_qc_engine(self):
        """Switching QC strategy updates ONLY algorithm suggestions; manual markings stay untouched."""
        from .workbench_style import preview_epoch_qc

        engine = self.qc_engine.currentData() or "ptp150"
        res = preview_epoch_qc(self.epochs, engine, job_id=self.job_id, store=self.store)
        self.suggested_bad = set(res["bad_indices"])
        self.suspects = set(self.suggested_bad) | {i for i, k in self.keep.items() if not k}
        self._fill_trials()
        self._update_qc_status()
        self._draw_agg_compare()

    def apply_qc_suggestion(self):
        """Explicitly adopt the active strategy's suggestions, guarding existing manual edits."""
        cur_bad = {i for i, k in self.keep.items() if not k}
        new_bad = self.suggested_bad - cur_bad
        manual_keep_conflict = {i for i in self.user_touched if self.keep[i] and i in self.suggested_bad}
        if manual_keep_conflict:
            box = QMessageBox(self)
            box.setWindowTitle(tr("采用算法建议"))
            box.setText(
                tr("本次建议将新增标记 {n_new} 段，其中 {n_conf} 段曾被你手工保留。\n要保留手工判断还是按建议覆盖？",
                   n_new=len(new_bad), n_conf=len(manual_keep_conflict))
            )
            keep_manual = box.addButton(tr("仅采纳非冲突建议"), QMessageBox.AcceptRole)
            override = box.addButton(tr("全部按建议覆盖"), QMessageBox.DestructiveRole)
            cancel = box.addButton(tr("取消"), QMessageBox.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked == cancel:
                return
            if clicked == keep_manual:
                targets = new_bad - manual_keep_conflict
            else:
                targets = new_bad
        else:
            targets = new_bad
        if not targets:
            QMessageBox.information(self, tr("采用建议"), tr("当前没有需要新增标记的建议试次。"))
            return
        for idx in targets:
            self.keep[idx] = False
        self.dirty = True
        self.reload_trials()
        self._update_qc_status()
        self._draw_agg_compare()

    def restore_saved_keep(self):
        self.keep = dict(self.saved_keep)
        self.user_touched.clear()
        self._refresh_dirty()
        self.reload_trials()
        self._update_qc_status()
        self._draw_agg_compare()

    def _toggle_agg_compare(self, show: bool):
        self.agg_bar_host.setVisible(show)
        self.agg_compare_canvas.setVisible(show)
        if show:
            self._draw_agg_compare()

    def _draw_agg_compare(self):
        if not self.agg_compare_canvas.isVisible():
            return
        from .workbench_style import plot_epoch_agg_compare

        indices = [i for i in self._condition_indices() if self.keep[i]]
        kept = self.epochs[indices] if indices else None
        method = self.agg_method.currentData() or "kde"
        ch = self.compare_ch.currentData() or (self.epochs.ch_names[0] if len(self.epochs) else "")
        plot_epoch_agg_compare(
            self.agg_compare_canvas.figure,
            kept,
            ch,
            method,
            self.agg_method.currentText(),
            self.appearance.tokens,
            negative=self.display_negative,
            empty_reason=tr("0 段保留（已暂停绘制平均波），请撤销标记或切换条件"),
        )
        self.agg_compare_canvas.draw_idle()

    def draw_average(self):
        from ..pipeline.strategies import evoked_aggregator

        indices = [i for i in self._condition_indices() if self.keep[i]]
        if not indices:
            QMessageBox.information(self, tr("平均", ctx="average"), tr("当前条件没有保留试次"))
            return
        method = self.agg_method.currentData() or "mean"
        average = evoked_aggregator(method).aggregate(self.epochs[indices])
        if self.display_negative:
            average.data *= -1
        average.plot(show=True, spatial_colors=False)

    def edit_bad_channels(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("坏道复核"))
        layout = QVBoxLayout(dialog)
        listing = QListWidget()
        for channel, kind in zip(self.epochs.ch_names, self.epochs.get_channel_types()):
            if kind == "eeg":
                item = QListWidgetItem(channel, listing)
                item.setCheckState(Qt.Checked if channel in self.bad_channels else Qt.Unchecked)
        layout.addWidget(listing)
        policy = QComboBox()
        policy.addItem(tr("保留坏道标记"), "mark")
        policy.addItem(tr("插值坏道"), "interpolate")
        policy.addItem(tr("排除坏道"), "drop")
        policy.setCurrentIndex(policy.findData(self.bad_policy))
        layout.addWidget(policy)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            self.bad_channels = {listing.item(i).text() for i in range(listing.count())
                                 if listing.item(i).checkState() == Qt.Checked}
            self.bad_policy = policy.currentData()
            self._update_browser_marks()
            self._refresh_dirty()
            self._bad_status = True
            self._show_bad_status()

    def save(self) -> bool:
        if self.job_id and self.store and (self.store.root / "erp-core-p3-demo.json").is_file():
            QMessageBox.information(
                self, tr("只读示范工程"),
                tr("当前处于 ERP CORE P3 只读示范工程，不可直接覆盖保存。\n请先创建个人分析副本后再保存分段修订。"),
            )
            return False
        indices = [index for index, keep in self.keep.items() if keep]
        if not indices:
            QMessageBox.warning(self, tr("保存", ctx="save"), tr("一个都不保留将产生空 Epochs，请先确认条件或保留至少一段"))
            return False
        if self.job_id and self.store:
            output = self.store.job_dir(self.job_id) / "work" / "manual" / f"epochs-reviewed-{new_id('V')[2:]}-epo.fif"
        else:
            output = self.source.with_name(self.source.name.replace(".fif", f"-reviewed-{new_id('V')[2:]}-epo.fif"))
        output.parent.mkdir(parents=True, exist_ok=True)
        reviewed = self.epochs[indices]
        reviewed.info["bads"] = sorted(self.bad_channels)
        try:
            if self.bad_channels and self.bad_policy == "interpolate":
                reviewed.interpolate_bads(reset_bads=True, verbose="ERROR")
            elif self.bad_channels and self.bad_policy == "drop":
                if set(reviewed.copy().pick("eeg").ch_names) <= self.bad_channels:
                    raise ValueError(tr("至少保留一个 EEG 通道"))
                reviewed.drop_channels(sorted(self.bad_channels))
            reviewed.save(output, overwrite=False, verbose="ERROR")
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, tr("保存分段"), str(exc))
            return False
        selections = {"kept_epochs": indices, "excluded_epochs": [i for i, keep in self.keep.items() if not keep],
                      "condition": self.condition.currentData(), "bad_channels": sorted(self.bad_channels),
                      "bad_channel_policy": self.bad_policy}
        from ..pipeline.overlap_epochs import EVENT_UID_COLUMN, condition_counts, metadata_column
        uids = metadata_column(self.epochs, EVENT_UID_COLUMN)
        if uids is not None:
            selections["excluded_event_uids"] = [str(uids.iloc[i]) for i in selections["excluded_epochs"]]
        if self.job_id and self.store:
            try:
                receipt = ManualSaveService(self.store).receipt(
                    self.source, output, "epochs", {}, selections, self.job_id,
                    meta_extra={"n_epochs": len(reviewed), "condition_counts": condition_counts(reviewed)})
            except ValueError as exc:
                output.unlink(missing_ok=True)
                QMessageBox.warning(self, tr("保存分段"), str(exc))
                return False
        else:
            receipt = {"version": {"path": str(output)}, "selections": selections,
                       "downstream_to_recompute": ["evoked", "metrics", "stats", "report"]}
        self._bad_status = False
        self.dirty = False
        self.saved_keep = dict(self.keep)
        self._saved_bad_settings = (self.bad_channels.copy(), self.bad_policy)
        self.user_touched.clear()
        self._last_saved_msg = tr("已另存为新版本（下游待重算）：{path}", path=str(output))
        self._update_qc_status()
        self._emit(receipt)
        return True

    def apply_view_spec(self, view_spec: dict | None) -> None:
        if not view_spec:
            return
        ch = str(view_spec.get("channel") or "").strip()
        if view_spec.get("view_type") == "epoch_image" and ch:
            self.open_trial_image(ch)


class EvokedViewer(ViewerPanel):
    def __init__(self, source, inspection=None, evoked=None, **kwargs):
        super().__init__(source, **kwargs)
        loaded = [evoked] if evoked is not None else mne.read_evokeds(self.source, verbose="ERROR")
        self.evokeds = loaded if isinstance(loaded, list) else [loaded]
        self.names = [item.comment or f"Evoked {i + 1}" for i, item in enumerate(self.evokeds)]
        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        bridge = install_i18n()
        self.condition = QComboBox()
        for name in self.names:
            self.condition.addItem(tr("矩阵 ERP") if name == "矩阵 ERP" else name)
        self.compare = QComboBox()
        self.compare.addItem(tr("不比较"), "")
        for name in self.names:
            self.compare.addItem(tr("矩阵 ERP") if name == "矩阵 ERP" else name)
        bridge.bind_combo_labels(self.compare, {"": "不比较"})
        self.channel = QComboBox()
        for name in self.evokeds[0].ch_names:
            self.channel.addItem(name, name)
        self.difference = QCheckBox()
        bridge.bind_text(self.difference, "显示差异波")
        for caption_source, widget in [(N_("条件"), self.condition), (N_("比较"), self.compare),
                                       (N_("通道"), self.channel)]:
            caption = QLabel()
            bridge.bind_text(caption, caption_source)  # i18n: dynamic (N_ table)
            controls.addWidget(caption)
            controls.addWidget(widget)
        controls.addWidget(self.difference)
        for text, slot, tip in [
            (N_("通道◀"), lambda: self._step_channel(-1), N_("上一个通道")),
            (N_("通道▶"), lambda: self._step_channel(1), N_("下一个通道")),
            (N_("幅+"), lambda: self._set_zoom(self.zoom * 1.25), N_("放大波形")),
            (N_("幅−"), lambda: self._set_zoom(self.zoom / 1.25), N_("缩小波形")),
            (N_("复位"), lambda: self._set_zoom(1.0), N_("恢复默认比例")),
        ]:
            button = QPushButton()
            bridge.bind_text(button, text)  # i18n: dynamic (N_ table)
            bridge.bind_text(button, tip, prop="toolTip")  # i18n: dynamic (N_ table)
            button.clicked.connect(slot)
            controls.addWidget(button)
        controls.addStretch(1)
        root.addLayout(controls)
        tools = QHBoxLayout()
        root.addLayout(tools)
        topo = QPushButton()
        bridge.bind_text(topo, "全脑波形 · 点击电极放大")
        def whole_head():
            selected = [self._selected()]
            if self.compare.currentIndex() > 0:
                selected.append(self.evokeds[self.compare.currentIndex()-1])
            try:
                mne.viz.plot_evoked_topo(selected, show=True)
            except (ValueError, RuntimeError) as exc:
                self.readout.setText(str(exc))
        topo.clicked.connect(whole_head); tools.addWidget(topo)
        overlay = QPushButton()
        bridge.bind_text(overlay, "与另一份 Evoked 比较")
        def compare_file():
            from PySide6.QtWidgets import QFileDialog
            other, _ = QFileDialog.getOpenFileName(self, tr("选择比较对象"), "", "Evoked (*.fif *.fif.gz)")
            if not other:return
            try:
                a=self._selected()
                others=mne.read_evokeds(other,verbose="ERROR")
                for b in others:
                    if (a.ch_names!=b.ch_names or a.get_channel_types()!=b.get_channel_types()
                            or not np.array_equal(a.times,b.times)):
                        raise ValueError(tr("两份对象的通道顺序、类型和时间轴必须一致"))
                mne.viz.plot_evoked_topo([a,*others],legend=True,show=True)
            except (OSError,ValueError,RuntimeError) as exc:self.readout.setText(str(exc))
        overlay.clicked.connect(compare_file);tools.addWidget(overlay)
        from .topomap_ui import open_plot
        joint = QPushButton(); bridge.bind_text(joint, "地形图")
        joint.clicked.connect(lambda: open_plot(self))
        tools.addWidget(joint)
        self.polarity = QCheckBox()
        bridge.bind_text(self.polarity, "负向朝上")
        self.polarity.toggled.connect(self.draw)
        tools.addWidget(self.polarity)
        save_plot = QPushButton()
        bridge.bind_text(save_plot, "导出图")
        from .workbench_style import export_figure
        save_plot.clicked.connect(lambda: export_figure(self, self.canvas.figure, self.appearance, "ERP.png"))
        tools.addWidget(save_plot)
        tools.addStretch()
        connect_appearance(self, self.appearance, self.draw)
        self.canvas = FigureCanvas(Figure(figsize=(9, 4.5)))
        root.addWidget(self.canvas, 1)
        self.readout = QLabel()
        bridge.bind_text(self.readout, "把鼠标移到波形上：显示时间 / 幅值")
        self.readout.setObjectName("monoHint")
        root.addWidget(self.readout)
        self.zoom = 1.0
        self._series = None
        self._last_measurement = None
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_dblclick)
        measure = QHBoxLayout()
        self.start = QDoubleSpinBox()
        self.end = QDoubleSpinBox()
        for spin in (self.start, self.end):
            spin.setRange(self.evokeds[0].tmin * 1000, self.evokeds[0].tmax * 1000)
            spin.setSuffix(" ms")
        self.start.setValue(max(self.evokeds[0].tmin * 1000, 0))
        self.end.setValue(min(self.evokeds[0].tmax * 1000, 300))
        calculate = QPushButton(); bridge.bind_text(calculate, "测量时间窗")
        calculate.clicked.connect(self.measure)
        save = QPushButton(); bridge.bind_text(save, "保存测量并进报告")
        save.clicked.connect(self.save_measurement)
        measure.addWidget(self.start)
        measure.addWidget(self.end)
        measure.addWidget(calculate)
        measure.addWidget(save)
        self.result = QLabel()
        bridge.bind_text(self.result, "选择时间窗后测量均值、绝对峰值与潜伏期")
        measure.addWidget(self.result, 1)
        root.addLayout(measure)
        for widget in (self.condition, self.compare, self.channel):
            widget.currentTextChanged.connect(self.draw)
        self.difference.stateChanged.connect(self.draw)
        bridge.bind_refresh(self, self._refresh_language)
        self.draw()

    def _on_dblclick(self, event) -> None:
        """双击波形 → 该时刻地形图。"""
        if not getattr(event, "dblclick", False) or event.inaxes is None or event.xdata is None:
            return
        evoked = self._selected()
        index = int(np.clip(np.searchsorted(evoked.times * 1000, float(event.xdata)), 0, len(evoked.times) - 1))
        values = evoked.data[:, index] * 1e6
        show_topomap(self, evoked.info, values, evoked.times[index],
                     f"{self.channel.currentText()} · {self.condition.currentText()}")

    def _step_channel(self, delta: int) -> None:
        index = (self.channel.currentIndex() + delta) % self.channel.count()
        self.channel.setCurrentIndex(index)

    def _set_zoom(self, value: float) -> None:
        self.zoom = max(0.05, min(20.0, float(value)))
        self.draw()

    def _on_motion(self, event) -> None:
        if self._series is None or event.inaxes is None or event.xdata is None:
            return
        times, values, name = self._series
        column = int(np.clip(round(float(event.xdata)), 0, len(times) - 1))
        if abs(times[column] - float(event.xdata)) > 60:
            return
        self.readout.setText(f"t={times[column]:.0f} ms · {name} · {values[column]:+.2f} µV")

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Left:
            self._step_channel(-1); event.accept(); return
        if event.key() == Qt.Key_Right:
            self._step_channel(1); event.accept(); return
        if event.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self._set_zoom(self.zoom * 1.2); event.accept(); return
        if event.key() == Qt.Key_Minus:
            self._set_zoom(self.zoom / 1.2); event.accept(); return
        super().keyPressEvent(event)

    def _selected(self) -> mne.Evoked:
        return self.evokeds[self.condition.currentIndex()]

    def _channel_data(self, evoked: mne.Evoked) -> np.ndarray:
        return evoked.data[self.channel.currentIndex()] * 1e6

    def draw(self) -> None:
        evoked = self._selected()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        primary = self._channel_data(evoked) * self.zoom
        ax.plot(evoked.times * 1000, primary, label=self.condition.currentText(), color=self.appearance.tokens["BODY"])
        self._series = (evoked.times * 1000, primary, f"{self.channel.currentText()} / {self.condition.currentText()}")
        self._plotted_diff = None
        if self.compare.currentIndex() > 0:
            other = self.evokeds[self.compare.currentIndex() - 1]
            ax.plot(other.times * 1000, self._channel_data(other) * self.zoom,
                    label=self.compare.currentText(), color="#C8A870")
            if self.difference.isChecked():
                diff_uv = self._channel_data(evoked) - self._channel_data(other)
                ax.plot(evoked.times * 1000, diff_uv * self.zoom,
                        label=tr("差异波"), color="#2F8F72")
                self._plotted_diff = {
                    "times_ms": (evoked.times * 1000).copy(),
                    "values_uv": diff_uv.copy(),
                    "channel": self.channel.currentText(),
                    "contrast_direction": f"{self.condition.currentText()}-{self.compare.currentText()}",
                    "conditions": [self.condition.currentText(), self.compare.currentText()],
                    "unit": "µV",
                    "polarity": "negative_up" if self.polarity.isChecked() else "positive_up",
                }
        ax.axvline(0, color="#9AA0A8", ls="--", lw=0.8)
        ax.axhline(0, color="#CAC4B4", lw=0.8)
        ax.set_xlabel(tr("时间 (ms)"))
        ax.set_ylabel(tr("幅值 (µV)"))
        if self.polarity.isChecked():
            ax.invert_yaxis()
        ax.set_title(tr("{channel} · 条件比较与测量", channel=self.channel.currentText()), loc="left")
        ax.legend(frameon=False)
        style_canvas(fig, self.appearance.tokens)
        fig.tight_layout()
        self.canvas.draw_idle()

    def apply_view_spec(self, view_spec: dict | None) -> None:
        if not view_spec:
            return
        widgets = (self.condition, self.compare, self.channel, self.difference, self.polarity)
        for w in widgets:
            w.blockSignals(True)
        try:
            conditions = [str(c) for c in (view_spec.get("conditions") or []) if str(c)]
            direction = str(view_spec.get("contrast_direction") or "").strip()
            if not conditions and "-" in direction:
                conditions = [p.strip() for p in direction.split("-", 1) if p.strip()]
            if conditions:
                idx = self.condition.findText(conditions[0])
                if idx >= 0:
                    self.condition.setCurrentIndex(idx)
                if len(conditions) >= 2:
                    cidx = self.compare.findText(conditions[1])
                    if cidx > 0:
                        self.compare.setCurrentIndex(cidx)
                elif not view_spec.get("difference"):
                    self.compare.setCurrentIndex(0)
            if "difference" in view_spec:
                self.difference.setChecked(bool(view_spec.get("difference")) and self.compare.currentIndex() > 0)
            ch = str(view_spec.get("channel") or "").strip()
            if ch:
                idx = self.channel.findText(ch)
                if idx >= 0:
                    self.channel.setCurrentIndex(idx)
            if view_spec.get("polarity"):
                self.polarity.setChecked(view_spec.get("polarity") == "negative_up")
            win = view_spec.get("time_window_ms")
            if isinstance(win, (list, tuple)) and len(win) >= 2:
                self.start.setValue(float(win[0]))
                self.end.setValue(float(win[1]))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self.draw()

    def _measurement(self) -> dict:
        evoked = self._selected()
        mask = (evoked.times * 1000 >= self.start.value()) & (evoked.times * 1000 <= self.end.value())
        if not mask.any() or self.end.value() <= self.start.value():
            raise ValueError(tr("请选择有效且非空的时间窗"))
        data = self._channel_data(evoked)[mask]
        times = evoked.times[mask] * 1000
        peak = int(np.argmax(np.abs(data)))
        return {"condition": self.condition.currentText(), "channel": self.channel.currentText(),
                "window_ms": [self.start.value(), self.end.value()],
                "mean_uv": float(data.mean()), "abs_peak_uv": float(data[peak]),
                "peak_latency_ms": float(times[peak]), "unit": "µV"}

    def _refresh_language(self) -> None:
        """语言切换后重绘波形，并把上一份测量结果按新语言重排。"""
        for index, name in enumerate(self.names):
            visible = tr("矩阵 ERP") if name == "矩阵 ERP" else name
            self.condition.setItemText(index, visible)
            self.compare.setItemText(index + 1, visible)
        self.draw()
        if self._last_measurement is not None:
            self._show_measurement(self._last_measurement)

    def _show_measurement(self, measurement: dict) -> None:
        self.result.setText(tr("均值 {mean} µV · 绝对峰值 {peak} µV · 潜伏期 {latency} ms",
                               mean=f"{measurement['mean_uv']:.3f}",
                               peak=f"{measurement['abs_peak_uv']:.3f}",
                               latency=f"{measurement['peak_latency_ms']:.1f}"))

    def measure(self) -> None:
        try:
            measurement = self._measurement()
        except ValueError as exc:
            QMessageBox.warning(self, tr("测量"), str(exc))
            return
        self._last_measurement = measurement
        self._show_measurement(measurement)
        self.dirty = True

    def save_measurement(self) -> None:
        try:
            measurement = self._measurement()
        except ValueError as exc:
            QMessageBox.warning(self, tr("测量"), str(exc))
            return
        if self.job_id and self.store:
            output = self.store.job_dir(self.job_id) / "work" / "manual" / f"measurement-{new_id('M')[2:]}.json"
        else:
            output = self.source.with_name(f"{self.source.stem}-measurement-{new_id('M')[2:]}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(measurement, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.job_id and self.store:
            receipt = ManualSaveService(self.store).receipt(
                self.source, output, "measurement", {"window_ms": measurement["window_ms"]},
                measurement, self.job_id)
        else:
            receipt = {"version": {"path": str(output)}, "selections": measurement}
        self._emit(receipt)
        self._select_for_report({"kind": "measurement", "path": str(output), **measurement})


class MetricsViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        self.frame = pd.read_excel(self.source) if self.source.suffix.lower() in {".xls", ".xlsx"} else pd.read_csv(
            self.source, sep="\t" if self.source.suffix.lower() == ".tsv" else ",")
        root = QVBoxLayout(self)
        duplicated = int(self.frame.duplicated().sum())
        missing = int(self.frame.isna().sum().sum())
        summary = QLabel()
        bridge = install_i18n()
        bridge.bind_text(summary, "{rows} 行 · {columns} 列 · 完全重复 {duplicated} 行 · 缺失 {missing} 个单元格",
                         rows=len(self.frame), columns=len(self.frame.columns),
                         duplicated=duplicated, missing=missing)
        root.addWidget(summary)
        table = QTableWidget(min(200, len(self.frame)), len(self.frame.columns))
        table.setHorizontalHeaderLabels(list(map(str, self.frame.columns)))
        for row, values in enumerate(self.frame.head(200).itertuples(index=False, name=None)):
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem("" if pd.isna(value) else str(value)))
        root.addWidget(table, 1)
        export = QPushButton()
        bridge.bind_text(export, "导出检查摘要")
        export.clicked.connect(self.save_summary)
        root.addWidget(export)

    def save_summary(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, tr("保存检查摘要"), "table-check.json", "JSON (*.json)")
        if target:
            Path(target).write_text(json.dumps({
                "source": str(self.source), "rows": len(self.frame), "columns": list(map(str, self.frame.columns)),
                "duplicated_rows": int(self.frame.duplicated().sum()),
                "missing_by_column": {str(k): int(v) for k, v in self.frame.isna().sum().items()},
            }, ensure_ascii=False, indent=2), encoding="utf-8")


class ImageViewer(ViewerPanel):
    """图片查看器：滚轮缩放、适应窗口 / 1:1、键盘 +/-/0。"""

    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.zoom_label = QLabel("100%")
        self.zoom_label.setStyleSheet("color:#5A6270;font-size:11px")
        bridge = install_i18n()
        for text, slot in [(N_("适应窗口"), self.fit_window), ("1:1", lambda: self.set_zoom(1.0)),
                           (N_("放大"), lambda: self.set_zoom(self.scale * 1.25)),
                           (N_("缩小"), lambda: self.set_zoom(self.scale / 1.25))]:
            button = QPushButton()
            if text == "1:1":
                button.setText(text)
            else:
                bridge.bind_text(button, text)  # i18n: dynamic (N_ table)
            button.clicked.connect(slot)
            bar.addWidget(button)
        bar.addStretch(1)
        bar.addWidget(self.zoom_label)
        root.addLayout(bar)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.scroll.setWidget(self.label)
        root.addWidget(self.scroll, 1)
        self.pixmap_orig = QPixmap.fromImage(read_image(self.source))
        self.scale = 1.0
        self._fit = True
        self._apply()
        report = QPushButton()
        bridge.bind_text(report, "加入报告选材")
        report.clicked.connect(lambda: self._select_for_report({"kind": "figure", "path": str(self.source)}))
        root.addWidget(report)

    def _apply(self):
        if self.pixmap_orig.isNull():
            self.label.setText(tr("无法读取该图片（或格式不支持）"))
            return
        width = max(1, int(self.pixmap_orig.width() * self.scale))
        height = max(1, int(self.pixmap_orig.height() * self.scale))
        self.label.setPixmap(self.pixmap_orig.scaled(width, height, Qt.KeepAspectRatio,
                                                     Qt.SmoothTransformation))
        self.label.resize(width, height)
        self.zoom_label.setText(f"{self.scale * 100:.0f}%")

    def set_zoom(self, value):
        self._fit = False
        self.scale = max(0.05, min(8.0, float(value)))
        self._apply()

    def fit_window(self):
        self._fit = True
        self._fit_now()

    def _fit_now(self):
        if self.pixmap_orig.isNull():
            return
        viewport = self.scroll.viewport().size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return
        self.scale = min(viewport.width() / self.pixmap_orig.width(),
                         viewport.height() / self.pixmap_orig.height(), 1.0)
        self._apply()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit:
            self._fit_now()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            self.set_zoom(self.scale * (1.15 if delta > 0 else 1 / 1.15))
            event.accept()
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.set_zoom(self.scale * 1.2)
        elif event.key() == Qt.Key_Minus:
            self.set_zoom(self.scale / 1.2)
        elif event.key() == Qt.Key_0:
            self.fit_window()
        else:
            super().keyPressEvent(event)


class TextViewer(ViewerPanel):
    """JSON / 日志 / 文本查看器（只读、等宽、不自动换行）。"""

    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        root = QVBoxLayout(self)
        self.editor = QPlainTextEdit()
        self.editor.setReadOnly(True)
        self.editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.editor.setStyleSheet("font-family:Consolas,'Microsoft YaHei';font-size:12px")
        from ..io.condition_erp import array_prefix
        candidate = self.source.suffix.lower() == ".json" and array_prefix(self.source)
        if candidate:
            notice = QLabel()
            install_i18n().bind_text(notice, "检测到三维数值数组。若这是 条件平均波形，可直接绘图；没有配套 Epochs 时按采样点显示。")
            root.addWidget(notice)
        # Large detached arrays should not build a million-line text document before the action is usable.
        limited = candidate and self.source.stat().st_size > 65536
        with self.source.open(encoding="utf-8-sig", errors="replace") as stream:
            content = stream.read(8192 if limited else -1)
        if not limited and self.source.suffix.lower() == ".json":
            try:
                content = json.dumps(json.loads(content), ensure_ascii=False, indent=2)
            except ValueError:
                pass
        if candidate:
            button = QPushButton()
            install_i18n().bind_text(button, "以 ERP 波形打开（条件 × 通道 × 采样点，单位 V）")
            def preview():
                from .condition_erp_viewer import ConditionERPViewer
                try:
                    panel = ConditionERPViewer(self.source)
                except (ValueError, OSError, TypeError) as exc:
                    QMessageBox.warning(self, tr("无法绘图"), str(exc))
                    return
                dialog = ViewerDialog(panel, self)
                dialog.setAttribute(Qt.WA_DeleteOnClose)
                dialog.show()
            button.clicked.connect(preview)
            root.addWidget(button)
        self._preview_content, self._preview_limited = content, limited
        self._refresh_preview_text()
        install_i18n().bind_refresh(self, self._refresh_preview_text)
        root.addWidget(self.editor, 1)

    def _refresh_preview_text(self):
        suffix = "\n" + tr("…（仅预览开头；绘图使用完整数组）") if self._preview_limited else ""
        self.editor.setPlainText(self._preview_content + suffix)


class ReportViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        root = QVBoxLayout(self)
        text = QTextBrowser()
        if self.source.suffix.lower() == ".docx":
            from docx import Document
            document = Document(self.source)
            paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
            text.setPlainText("\n\n".join(paragraphs))
        else:
            self.report_text = text
            self._refresh_report_text()
            install_i18n().bind_refresh(self, self._refresh_report_text)
        root.addWidget(text, 1)
        open_button = QPushButton()
        install_i18n().bind_text(open_button, "用系统应用打开")
        open_button.clicked.connect(lambda: os.startfile(self.source))
        root.addWidget(open_button)

    def _refresh_report_text(self):
        self.report_text.setPlainText(tr("文件：{path}\n使用系统应用查看完整内容。", path=self.source))


class IcaViewer(ViewerPanel):
    personalCopyRequested = Signal(dict)
    redoIcaRequested = Signal(dict)

    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        from .ica_controller import IcaReviewController
        from .ica_triad import IcaTriadWidget

        root = QVBoxLayout(self)
        self.triad = IcaTriadWidget(self.appearance)
        root.addWidget(self.triad, 1)
        snapshot = self.store.snapshot(self.job_id) if self.store and self.job_id else {}
        work = self.store.job_dir(self.job_id) / "work" if snapshot else self.source.parent
        self._is_golden = bool(self.store and (self.store.root / "erp-core-p3-demo.json").is_file())
        if self.source.name == "ica_proposal.json":
            fit_path = self.store.active_path(self.job_id, "ica_fit") if snapshot else None
            if fit_path is None:
                root.removeWidget(self.triad)
                self.triad.deleteLater()
                from .evidence_viewers import EpochQcViewer
                root.addWidget(EpochQcViewer(self.source))
                return
        else:
            fit_path = self.source
        self.ica = fit = mne.preprocessing.read_ica(fit_path, verbose="ERROR")
        data = {"fit": fit}
        proposal = {}
        path = work / "ica_proposal.json"
        if path.is_file():
            import json
            proposal = json.loads(path.read_bytes())
        fit_art = {}
        raw_art = None
        if snapshot:
            arts = snapshot["manifest"]["artifacts"]
            fit_art = next((a for a in arts if (work / a["path"]).resolve() == Path(fit_path).resolve()), {})
            raw_art = next((a for a in arts if a["kind"] == "raw" and a["artifact_id"] in fit_art.get("parents", [])), None)
            if raw_art is None:
                raw_art = next((a for a in arts if a["kind"] == "raw" and a.get("step") == "preprocess"), None)
            raw_path = work / raw_art["path"] if raw_art else None
            if raw_path is not None and raw_path.is_file():
                self._load_activity(data, raw_path, snapshot.get("config") or {})
        else:
            raw_path = None
        self._snapshot = snapshot
        self._config = snapshot.get("config") or {}
        self._fit_artifact = fit_art
        self._fit_path = Path(fit_path)
        self._pre_raw_art = raw_art
        self._pre_raw_path = Path(raw_path) if raw_path else None
        self._suggested_exclude = sorted(
            {int(i) for i in (proposal.get("remove") or []) if 0 <= int(i) < fit.n_components_}
        )
        reviews = snapshot.get("reviews", [])
        ica_rev = next((r for r in reversed(reviews) if r["gate"] == "review_ica"), {})
        if ica_rev.get("decision") == "pending":
            applied = (ica_rev.get("proposal") or {}).get("last_removed", [])
        else:
            applied = (ica_rev.get("applied") or {}).get("remove", [])
        valid_applied = sorted({int(index) for index in applied if 0 <= int(index) < fit.n_components_})
        self._saved_exclude = list(valid_applied)

        ctrl = IcaReviewController.for_version(
            job_id=self.job_id or "",
            fit_artifact_id=fit_art.get("artifact_id") or Path(fit_path).name,
            review_version=ica_rev.get("review_id") or "",
        )
        self.controller = ctrl
        self.triad.set_controller(ctrl)
        self.triad.bind(data, proposal.get("metrics"))
        ctrl.seed_excluded(valid_applied, signed=ica_rev.get("decision") in {"accept", "modify"})
        self.triad.update_selection(sorted(ctrl.exclude_set), selected=ctrl.focused_ic, blind=ctrl.blind)

        # Populate draft & redo actions cleanly in consolidated tools_menu
        act_keep = self.triad.tools_menu.addAction(tr("全部保留（不剔除任何成分）"), self.draft_keep_all)
        sug_desc = ", ".join(f"IC{i:02d}" for i in self._suggested_exclude) or tr("无")
        act_sug = self.triad.tools_menu.addAction(tr("恢复算法建议 ({desc})", desc=sug_desc), self.draft_restore_suggestion)
        act_redo = self.triad.tools_menu.addAction(tr("重新分解 ICA (重拟合成分)..."), self.prompt_redo_ica)
        act_redo.setEnabled(bool(self.job_id and self.store))
        if not self._suggested_exclude:
            act_sug.setText(tr("恢复算法建议 (无异常建议)"))

        # Single compact version/decision action bar below triad
        action_bar = QHBoxLayout()
        action_bar.setContentsMargins(0, 2, 0, 0)
        action_bar.setSpacing(8)
        self.ica_status = QLabel()
        self.ica_status.setObjectName("journalMeta")
        self.ica_status.setWordWrap(True)
        action_bar.addWidget(self.ica_status, 1)
        self.restore_ica_btn = QPushButton(tr("撤销本次修改"))
        self.restore_ica_btn.setObjectName("soft")
        self.restore_ica_btn.setCursor(Qt.PointingHandCursor)
        self.restore_ica_btn.clicked.connect(self.restore_saved_decision)
        action_bar.addWidget(self.restore_ica_btn)
        self.apply_save_btn = QPushButton(
            tr("创建我的分析副本并应用") if self._is_golden else tr("应用当前选择并保存为新版本")
        )
        self.apply_save_btn.setObjectName("primary")
        self.apply_save_btn.setCursor(Qt.PointingHandCursor)
        self.apply_save_btn.setEnabled(bool(self.job_id and self.store and (self._is_golden or self._pre_raw_path)))
        self.apply_save_btn.clicked.connect(lambda: self.apply_and_save())
        action_bar.addWidget(self.apply_save_btn)
        root.addLayout(action_bar)

        ctrl.selectionChanged.connect(self._update_ica_status)
        self._update_ica_status()

        if "cache" not in data and "window_session" not in data:
            notice = QLabel()
            install_i18n().bind_text(notice, "{count} 个成分 · 应用或查看时域信号前必须明确关联 Raw", count=fit.n_components_)
            root.insertWidget(0, notice)

    def _format_ics(self, indices: list[int] | set[int]) -> str:
        items = sorted({int(i) for i in indices})
        return ", ".join(f"IC{i:02d}" for i in items) if items else tr("全部保留 (0 个剔除)")

    def _update_ica_status(self) -> None:
        if not hasattr(self, "ica_status"):
            return
        cur = sorted(self.controller.exclude_set)
        modified = cur != self._saved_exclude
        self.dirty = modified
        self.restore_ica_btn.setEnabled(modified)
        fit_id = self._fit_artifact.get("artifact_id") or self._fit_path.name
        if modified:
            txt = tr(
                "草稿已修改（拟剔除：{draft}）· 尚未应用保存（当前已保存：{saved} · 模型 {fit}）",
                draft=self._format_ics(cur), saved=self._format_ics(self._saved_exclude), fit=fit_id,
            )
        else:
            prefix = tr("黄金示范只读基线") if self._is_golden else tr("已保存版本")
            txt = tr(
                "{prefix}（模型 {fit}）：剔除 {saved} · 算法建议：{sug}",
                prefix=prefix, fit=fit_id, saved=self._format_ics(self._saved_exclude), sug=self._format_ics(self._suggested_exclude),
            )
        self.ica_status.setText(txt)

    def draft_keep_all(self) -> None:
        self.controller.replace_excluded([], user=True)

    def draft_restore_suggestion(self) -> None:
        self.controller.replace_excluded(self._suggested_exclude, user=True)

    def restore_saved_decision(self) -> None:
        self.controller.reset_excluded(self._saved_exclude)
        self._update_ica_status()

    def apply_and_save(self, *, excluded: list[int] | None = None, confirm: bool = True) -> bool:
        if not self.job_id or not self.store:
            return False
        chosen = sorted({int(i) for i in (self.controller.exclude_set if excluded is None else excluded) if 0 <= int(i) < self.ica.n_components_})
        if self._is_golden:
            if confirm:
                ans = QMessageBox.question(
                    self,
                    tr("创建个人分析副本"),
                    tr(
                        "当前处于 ERP CORE P3 只读示范工程：不会改写黄金基线，也不会发生隐式审签。\n\n"
                        "将为当前成员创建独立个人分析副本，并应用拟剔除成分：{ics}\n"
                        "需重算下游：连续净波 → 分段 (epochs) → ERP → 特征与报告。\n\n是否继续？",
                        ics=self._format_ics(chosen),
                    ),
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if ans != QMessageBox.Yes:
                    return False
            self.controller.reset_excluded(self._saved_exclude)
            self.dirty = False
            self.personalCopyRequested.emit({"action": "apply_ica", "excluded": chosen})
            return True

        if not self._pre_raw_path or not self._pre_raw_path.is_file():
            QMessageBox.warning(self, tr("应用 ICA 选择"), tr("缺少对应的 ICA 前预处理 Raw 记录，无法生成干净连续波。"))
            return False

        snap = self.store.snapshot(self.job_id)
        fit_id = self._fit_artifact.get("artifact_id") or self._fit_path.name
        active_raw_id = self.store.active_id(self.job_id, "raw")
        active_raw_art = next((a for a in snap["manifest"]["artifacts"] if a["artifact_id"] == active_raw_id), None)
        if (
            chosen == self._saved_exclude
            and active_raw_art
            and active_raw_art.get("step") == "apply_ica"
            and (not self._fit_artifact.get("artifact_id") or self._fit_artifact.get("artifact_id") in (active_raw_art.get("parents") or []))
            and sorted(int(x) for x in ((active_raw_art.get("meta") or {}).get("removed_components") or [])) == chosen
        ):
            QMessageBox.information(
                self, tr("应用 ICA 选择"),
                tr("当前选择与已激活净波版本（{aid}）完全一致，无需重复生成新版本。", aid=active_raw_id),
            )
            return False

        if confirm:
            ans = QMessageBox.question(
                self,
                tr("应用当前 ICA 选择并保存"),
                tr(
                    "执行任务：{job}\n"
                    "父 ICA 模型：{fit}\n"
                    "拟剔除成分：{ics}\n"
                    "将基于冻结 ICA 模型与预处理 Raw 重建干净连续波，并失效以下下游结果待重算：\n"
                    "分段 (epochs) → ERP / 特征 → 统计与报告。\n\n确认保存新版本？",
                    job=self.job_id, fit=fit_id, ics=self._format_ics(chosen),
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans != QMessageBox.Yes:
                return False

        from ..core.objects import new_id
        from ..pipeline.steps import reconstruct_ica_clean_raw

        pre_raw = mne.io.read_raw_fif(self._pre_raw_path, preload=True, verbose="ERROR")
        clean_raw, removed, ref_applied = reconstruct_ica_clean_raw(self.ica, pre_raw, chosen, self._config)
        out_path = self.store.job_dir(self.job_id) / "work" / "versions" / f"{new_id('RAW')}-raw.fif"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clean_raw.save(out_path, overwrite=True, verbose="ERROR")

        parents = [pid for pid in (self._pre_raw_art.get("artifact_id") if self._pre_raw_art else None, self._fit_artifact.get("artifact_id")) if pid]
        kept = [i for i in range(self.ica.n_components_) if i not in removed]
        receipt = ManualSaveService(self.store).receipt(
            self._pre_raw_path,
            out_path,
            "raw",
            {"ica_fit": fit_id, "removed_components": removed, "reference_applied": ref_applied},
            {"removed_components": removed, "kept_components": kept},
            self.job_id,
            parents=parents,
            step_name="apply_ica",
            meta_extra={"removed_components": removed, "reference_applied": ref_applied},
        )
        self._saved_exclude = list(removed)
        self.controller.reset_excluded(removed)
        self.dirty = False
        self._update_ica_status()
        self.ica_status.setText(tr("已保存新版本（{name}）· 下游待重算", name=out_path.name))
        self._emit(receipt)
        return True

    def prompt_redo_ica(self) -> None:
        if not self.job_id or not self.store:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("重新分解 ICA"))
        form = QFormLayout(dlg)
        info = QLabel(tr("基于预处理连续波重新拟合并生成新的 ICA 模型与独立成分编号（不沿用旧 IC 编号），随后需重新复核并更新下游。"))
        info.setWordWrap(True)
        form.addRow(info)
        ica_cfg = self._config.get("ica") or {}
        det_name = str(ica_cfg.get("artifact_detector") or "rule_based")
        method = QComboBox()
        for m in ("fastica", "infomax"):
            method.addItem(m, m)
        cur_m = ica_cfg.get("method") or ("infomax" if det_name == "mne_icalabel" else "fastica")
        if method.findData(cur_m) >= 0:
            method.setCurrentIndex(method.findData(cur_m))
        from ..application.ica_spec import apply_iclabel_method_choice, normalize_n_components
        cur_n = ica_cfg.get("n_components")
        if cur_n is None:
            cur_n = int(getattr(self.ica, "n_components_", 15))
        n_comp = QLineEdit()
        n_comp.setText(f"{cur_n * 100:.0f}%" if isinstance(cur_n, float) and 0 < cur_n < 1 else str(cur_n))
        n_comp.setPlaceholderText(tr("整数（如 25）或方差比例（如 0.99 / 99%）"))
        seed = QSpinBox()
        seed.setRange(0, 999999)
        seed.setValue(int(ica_cfg.get("random_state") or 42))
        form.addRow(tr("分解算法"), method)
        form.addRow(tr("成分数 (n_components)"), n_comp)
        form.addRow(tr("随机种子"), seed)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText(tr("创建重分解执行"))
        btns.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if not dlg.exec():
            return
        try:
            parsed_n = normalize_n_components(n_comp.text())
        except ValueError:
            QMessageBox.warning(self, tr("重新分解 ICA"), tr("ICA 成分数须为至少 2 的整数（如 25）或 0~1 方差比例（如 0.99 / 99%）。"))
            return
        ica_patch = apply_iclabel_method_choice(
            {"n_components": parsed_n, "random_state": int(seed.value())},
            detector=det_name,
            method=str(method.currentData() or "fastica"),
            confirm_fastica=lambda: confirm_fastica_with_iclabel(self, tr("重新分解 ICA")),
        )
        patch = {"ica": ica_patch}
        self.dirty = False
        if self._is_golden:
            self.controller.reset_excluded(self._saved_exclude)
            self.personalCopyRequested.emit({"action": "redo_ica", "patch": patch})
        else:
            self.redoIcaRequested.emit(patch)

    def view_state(self):
        return {key: getattr(self.triad, key).currentData() for key in ("mode", "ic", "monitor")} | {
            "offset": self.triad.offset.value(), "condition": self.triad.condition.currentData()}

    def restore_view_state(self, state):
        for key in ("mode", "ic", "monitor"):
            box = getattr(self.triad, key)
            index = box.findData(state[key])
            if index >= 0:
                box.setCurrentIndex(index)
        self.triad.offset.setValue(state["offset"])
        if state["condition"] is not None:
            self.triad._load_stimulus()
            self.triad.condition.setCurrentIndex(self.triad.condition.findData(state["condition"]))

    def set_display_polarity(self, negative):
        self.triad.set_display_polarity(negative)

    def _load_activity(self, data, path, config):
        from ..pipeline.review_preview import WindowedIcaSession, compute_eog_scores, make_locked_ica_loader
        from ..pipeline.steps import MASTOID_REFERENCES, reference_pair

        with mne.io.read_raw_fif(path, preload=False, verbose="ERROR") as raw:
            rate = raw.info["sfreq"]
            names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude="bads")]
            ordered = sorted(names, key=lambda n: (n.upper() not in {"FP1", "FP2", "FZ", "CZ", "PZ", "O1", "O2"}, n))[:7]
            post = config.get("reference_stage") == "post_ica"
            reference = config.get("reference")
            try:
                average = post and reference == "average"
                mastoids = reference_pair(raw, config) if post and reference in MASTOID_REFERENCES else ()
                win_session = WindowedIcaSession(raw, self.ica, post_average=average, post_mastoids=mastoids)
                win_len = min(5.0, max(1.0, win_session.duration_s))
                cache = win_session.preview_window(0.0, win_len, ordered)
                src = win_session.source_window(0.0, win_len)
                eog_scores = compute_eog_scores(raw, self.ica)
                loader = make_locked_ica_loader(
                    path, self.ica, ordered, config,
                    self.store.job_dir(self.job_id) / "work" / "input_evidence.json",
                    post_average=average, post_mastoids=mastoids,
                )
                data.update(
                    cache=cache,
                    window_session=win_session,
                    raw_path=Path(path),
                    eog_scores=eog_scores,
                    x=cache.times,
                    sf=rate,
                    source=src,
                    locked_loader=loader,
                )
            except ValueError:
                return


def create_viewer(source: str | Path, inspection=None, **kwargs) -> ViewerPanel:
    inspection = inspection or inspect_file(source)
    kind = inspection.object_type
    if kind == "condition_erp":
        from .condition_erp_viewer import ConditionERPViewer
        return ConditionERPViewer(source, inspection=inspection, **kwargs)
    if kind == "ica_evidence":
        return IcaViewer(source, inspection=inspection, **kwargs)
    if kind in {"intake_check", "epoch_qc", "dl_tensor"} or (kind == "text" and Path(source).suffix.lower() == ".json"):
        from .evidence_viewers import DlTensorViewer, EpochQcViewer, IntakeCheckViewer, JsonEvidenceViewer
        evidence = {"intake_check": IntakeCheckViewer, "epoch_qc": EpochQcViewer,
                    "dl_tensor": DlTensorViewer}
        return evidence.get(kind, JsonEvidenceViewer)(source, inspection=inspection, **kwargs)
    if kind in {"feature", "cluster"}:
        from .feature_viewers import FeatureViewer, ClusterViewer
        return (FeatureViewer if kind=="feature" else ClusterViewer)(source, inspection=inspection, **kwargs)
    classes = {
        "raw": RawViewer, "epochs": EpochsViewer, "evoked": EvokedViewer,
        "metrics": MetricsViewer, "figure": ImageViewer, "report": ReportViewer, "ica": IcaViewer,
        "text": TextViewer,
    }
    if kind not in classes:
        raise ValueError(inspection.reason or tr("没有适用于 {kind} 的查看器", kind=kind))
    return classes[kind](source, inspection=inspection, **kwargs)


class ViewerDialog(QDialog):
    """专业查看器窗口：可最大化、F11 全屏、记住上次尺寸。"""

    def __init__(self, panel: ViewerPanel, parent=None):
        super().__init__(parent)
        self.panel = panel
        self.setWindowTitle(panel.source.name)
        # QDialog 默认没有最大化按钮，这里显式加上
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint
                            | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
        self.setSizeGripEnabled(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # 顶部工具条：最大化 / 全屏（不跟"保存/放弃"混在一排）
        top = QHBoxLayout()
        top.addStretch(1)
        self.btn_max = QPushButton()
        install_i18n().bind_text(self.btn_max, "最大化 / 还原（F11 全屏）", prop="toolTip")
        self.btn_max.clicked.connect(self.toggle_maximize)
        self.btn_full = QPushButton()
        install_i18n().bind_text(self.btn_full, "全屏")
        install_i18n().bind_text(self.btn_full, "全屏 / 退出全屏（F11）", prop="toolTip")
        self.btn_full.clicked.connect(self.toggle_fullscreen)
        top.addWidget(self.btn_max)
        top.addWidget(self.btn_full)
        layout.addLayout(top)
        layout.addWidget(panel, 1)

        buttons = QDialogButtonBox()
        save = buttons.addButton(tr("保存并继续"), QDialogButtonBox.AcceptRole)
        discard = buttons.addButton(tr("放弃修改"), QDialogButtonBox.DestructiveRole)
        edit = buttons.addButton(tr("继续编辑"), QDialogButtonBox.RejectRole)
        install_i18n().bind_text(save, "保存并继续")
        install_i18n().bind_text(discard, "放弃修改")
        install_i18n().bind_text(edit, "继续编辑")
        install_i18n().bind_refresh(self, self._retranslate_window_state)
        self._retranslate_window_state()
        save.clicked.connect(self._save_continue)
        discard.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._restore_geometry()

    def _retranslate_window_state(self):
        self.btn_max.setText(tr("还原") if (self.isMaximized() or self.isFullScreen()) else tr("最大化"))

    # ---------------- 窗口尺寸 ----------------
    def _settings(self):
        from PySide6.QtCore import QSettings
        return QSettings("EEG-Harness-Public", "Viewer")

    def _restore_geometry(self) -> None:
        settings = self._settings()
        saved = settings.value("geometry")
        if saved is not None:
            self.restoreGeometry(saved)
            return
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(int(available.width() * 0.9), int(available.height() * 0.9))
            self.move(available.center() - self.rect().center())
        else:
            self.resize(1200, 760)

    def _save_geometry(self) -> None:
        settings = self._settings()
        settings.setValue("geometry", self.saveGeometry())

    # ---------------- 最大化 / 全屏 ----------------
    def toggle_maximize(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        elif self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self._retranslate_window_state()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._retranslate_window_state()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_F11:
            self.toggle_fullscreen()
            event.accept()
            return
        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()
            event.accept()
            return
        super().keyPressEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == event.Type.WindowStateChange and hasattr(self, "btn_max"):
            self._retranslate_window_state()

    def _save_continue(self) -> None:
        if self.panel.save():
            self.accept()

    def reject(self) -> None:
        self.panel.dirty = False
        super().reject()

    def closeEvent(self, event) -> None:
        self._save_geometry()
        if not self.panel.dirty:
            event.accept()
            return
        box = QMessageBox(self)
        box.setWindowTitle(tr("关闭专业窗口"))
        box.setText(tr("有未保存修改。保存并返回原任务，还是放弃本次修改？"))
        save = box.addButton(tr("保存并继续"), QMessageBox.AcceptRole)
        discard = box.addButton(tr("放弃修改"), QMessageBox.DestructiveRole)
        cancel = box.addButton(tr("继续编辑"), QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() == save and self.panel.save():
            event.accept()
        elif box.clickedButton() == discard:
            self.panel.dirty = False
            event.accept()
        else:
            event.ignore()


def confirm_fastica_with_iclabel(parent, title: str) -> bool:
    """Warn the user when selecting FastICA alongside mne_icalabel and require explicit confirmation."""
    return (
        QMessageBox.question(
            parent,
            title,
            tr(
                "mne_icalabel 基于 Extended Infomax 分布训练；搭配 FastICA 可能导致伪影概率打偏或收到库警告。\n"
                "是否仍按用户确认继续使用 FastICA？（选“No / 否”将自动改用 Infomax (extended=True)）"
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        == QMessageBox.Yes
    )
