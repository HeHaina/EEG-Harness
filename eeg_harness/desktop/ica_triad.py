# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Shared three-mode ICA evidence workspace synchronized via IcaReviewController."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QByteArray, QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..i18n import N_, tr
from .appearance import connect_appearance
from .i18n_qt import install
from .ica_controller import IcaReviewController
from .viewers import FigureCanvas, topomap_inputs
from .workbench_style import style_canvas


def _settings_obj() -> QSettings:
    return QSettings("EEG-Harness-Public", "Desktop")


class IcaTriadWidget(QWidget):
    changed = Signal(int, bool)
    focused = Signal(int)
    blindToggled = Signal(bool)

    def __init__(self, appearance, parent=None):
        super().__init__(parent)
        self.appearance = appearance
        self.data: dict = {}
        self.metrics: dict[int, dict] = {}
        self.selected: list[int] = []
        self.hidden_evidence = False
        self.display_negative = False
        self.locked = {}
        self.baseline = None
        self.locked_error = None
        self._page_token = None
        self._indices: dict = {}
        self._score_bars = []
        self._syncing = False
        self._default_tri_state: QByteArray | None = None
        self.controller = IcaReviewController(("standalone", "", ""))
        self._connect_controller(self.controller)
        self.setFocusPolicy(Qt.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Row 1: Single-row 3-mode switcher + IC selection + Properties + Blind + Locked stimulus
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("focus", N_("聚焦审签视图")),
            ("coaxial", N_("多导同轴对比")),
            ("triwin", N_("独立三窗自由拼接")),
        ):
            btn = QPushButton(tr(label))  # i18n: dynamic
            btn.setObjectName("phasePill")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            install().bind_text(btn, label)  # i18n: dynamic
            btn.clicked.connect(lambda _=False, m=key: self._select_mode(m))
            self.mode_buttons[key] = btn
            mode_row.addWidget(btn)

        # Hidden combo retained for full compatibility with existing modal tests ("focus" / "panorama")
        self.mode = QComboBox()
        install().bind_combo(
            self.mode,
            (("focus", N_("聚焦审签视图")), ("panorama", N_("聚焦审签视图")), ("coaxial", N_("多导同轴对比")), ("triwin", N_("独立三窗自由拼接"))),
        )
        self.mode.hide()
        self.mode.currentIndexChanged.connect(self._on_mode_combo_changed)

        mode_row.addSpacing(8)
        self.ic = QComboBox()
        self.ic.setMinimumWidth(78)
        mode_row.addWidget(self.ic)

        self.exclude = QCheckBox()
        install().bind_text(self.exclude, "拟剔除当前成分")
        mode_row.addWidget(self.exclude)

        self.props_btn = QPushButton()
        self.props_btn.setObjectName("soft")
        self.props_btn.setCursor(Qt.PointingHandCursor)
        install().bind_text(self.props_btn, "四联")
        install().bind_text(self.props_btn, "打开 MNE 四联属性图 (fit.plot_properties)", prop="toolTip")
        self.props_btn.clicked.connect(lambda: self.open_properties())
        mode_row.addWidget(self.props_btn)

        self.monitor = QComboBox()
        mode_row.addWidget(self.monitor)

        self.tools_btn = QPushButton()
        self.tools_btn.setObjectName("soft")
        self.tools_btn.setCursor(Qt.PointingHandCursor)
        install().bind_text(self.tools_btn, "成分工具")
        self.tools_menu = QMenu(self.tools_btn)
        self.tools_btn.setMenu(self.tools_menu)
        mode_row.addWidget(self.tools_btn)

        # Compatibility controls kept accessible programmatically & folded into tools_menu
        self.blind_btn = QPushButton()
        self.blind_btn.setCheckable(True)
        self.blind_btn.toggled.connect(self._on_blind_btn)
        self.blind_btn.hide()

        self.load_locked = QPushButton()
        self.load_locked.setObjectName("soft")
        install().bind_text(self.load_locked, "核查刺激锁时信号")
        self.load_locked.hide()

        self.condition = QComboBox()
        self.condition.hide()
        mode_row.addWidget(self.condition)
        mode_row.addStretch(1)
        root.addLayout(mode_row)

        # Row 2: Shared full-duration Scrub / Gain / Channel-Pagination Toolbar
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.time_lbl = QLabel()
        install().bind_text(self.time_lbl, "时间窗:")
        nav_row.addWidget(self.time_lbl)
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setMinimumWidth(140)
        self.time_slider.valueChanged.connect(self._on_time_slider)
        nav_row.addWidget(self.time_slider, 2)

        self.offset = QSpinBox()
        install().bind_text(self.offset, "预览时间起点", prop="accessibleName")
        self.offset.setSuffix(" s")
        self.offset.valueChanged.connect(self._on_offset_spin)
        nav_row.addWidget(self.offset)
        self.duration_lbl = QLabel("/ 0 s")
        nav_row.addWidget(self.duration_lbl)

        nav_row.addSpacing(8)
        self.gain_lbl = QLabel()
        install().bind_text(self.gain_lbl, "增益:")
        nav_row.addWidget(self.gain_lbl)
        self.gain_slider = QSlider(Qt.Horizontal)
        self.gain_slider.setRange(10, 400)
        self.gain_slider.setValue(60)
        self.gain_slider.setMaximumWidth(120)
        self.gain_slider.valueChanged.connect(self._on_gain_slider)
        nav_row.addWidget(self.gain_slider, 1)
        self.gain_val_lbl = QLabel("±60 µV")
        nav_row.addWidget(self.gain_val_lbl)

        nav_row.addSpacing(8)
        self.per_page = QComboBox()
        for count, txt in ((10, "10 ch/p"), (20, "20 ch/p"), (999, N_("全部"))):
            self.per_page.addItem(tr(txt) if count == 999 else txt, count)  # i18n: dynamic
        self.per_page.setCurrentIndex(1)
        self.per_page.currentIndexChanged.connect(self._on_per_page)
        nav_row.addWidget(self.per_page)

        self.prev_page_btn = QPushButton("‹")
        self.prev_page_btn.setObjectName("soft")
        self.prev_page_btn.setMinimumWidth(34)
        self.prev_page_btn.clicked.connect(lambda: self._step_ch_page(-1))
        self.page_lbl = QLabel("1/1")
        self.next_page_btn = QPushButton("›")
        self.next_page_btn.setObjectName("soft")
        self.next_page_btn.setMinimumWidth(34)
        self.next_page_btn.clicked.connect(lambda: self._step_ch_page(1))
        for w in (self.prev_page_btn, self.page_lbl, self.next_page_btn):
            nav_row.addWidget(w)
        root.addLayout(nav_row)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)

        # Stacked Modes: 0=Focus, 1=Coaxial Compare, 2=Embedded QMainWindow 3-Dock Triwin
        self.mode_stack = QStackedWidget()
        root.addWidget(self.mode_stack, 1)

        # --- Page 0: Focus Review (Maps + EOG Scores + IC Source/PSD + Pre/Post Overlay) ---
        focus_page = QWidget()
        fp = QVBoxLayout(focus_page)
        fp.setContentsMargins(0, 2, 0, 2)
        fp.setSpacing(10)
        top_split = QSplitter(Qt.Horizontal)
        self.maps = FigureCanvas(Figure(figsize=(5.5, 2.2), layout="constrained"))
        self.maps.mpl_connect("button_press_event", self.pick_map)
        self.maps.mpl_connect("button_press_event", self._on_map_double)
        top_split.addWidget(self.maps)

        self.scores_canvas = FigureCanvas(Figure(figsize=(3.8, 2.2), layout="constrained"))
        self.scores_canvas.mpl_connect("button_press_event", self._on_score_click)
        top_split.addWidget(self.scores_canvas)
        top_split.setStretchFactor(0, 3)
        top_split.setStretchFactor(1, 2)
        fp.addWidget(top_split, 2)

        self.source = FigureCanvas(Figure(figsize=(7, 2.0), layout="constrained"))
        self.source.setMinimumHeight(105)
        self.overlay = FigureCanvas(Figure(figsize=(7, 2.4), layout="constrained"))
        fp.addWidget(self.source, 2)
        fp.addWidget(self.overlay, 2)
        self.mode_stack.addWidget(focus_page)

        # --- Page 1: Mode 2 Multichannel Coaxial Compare (DATA.py / step2.py port) ---
        coax_page = QWidget()
        cp = QVBoxLayout(coax_page)
        cp.setContentsMargins(0, 0, 0, 0)
        cp.setSpacing(4)
        self.coax_hint = QLabel(
            tr("同轴对比（虚线=剔除前，实线=剔除后）：←/→ 滑动时间 · </> 翻通道页 · PgUp/PgDn 调幅值 · Space 切换拟剔除")
        )
        self.coax_hint.setObjectName("journalMeta")
        cp.addWidget(self.coax_hint)
        self.coaxial_canvas = FigureCanvas(Figure(figsize=(8, 5.5), layout="constrained"))
        self.coaxial_canvas.mpl_connect("key_press_event", self._on_mpl_key)
        cp.addWidget(self.coaxial_canvas, 1)
        self.mode_stack.addWidget(coax_page)

        # --- Page 2: Mode 3 Embedded Child QMainWindow with 3 Real QDockWidgets ---
        tri_page = QWidget()
        tp = QVBoxLayout(tri_page)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(4)
        self.layout_options = QPushButton(objectName="soft")
        install().bind_text(self.layout_options, "三窗布局")
        dock_menu = QMenu(self.layout_options)
        for dock_idx, source in enumerate((N_("放大网格"), N_("放大源波"), N_("放大同轴"))):
            action = dock_menu.addAction("", lambda checked=False, di=dock_idx: self._maximize_dock(di))
            install().bind_action(action, source)  # i18n: dynamic
        dock_menu.addSeparator()
        install().bind_action(dock_menu.addAction("", self._restore_all_docks), "显示全部三窗")
        install().bind_action(dock_menu.addAction("", self.reset_triwin_layout), "重置默认左一右二")
        self.layout_options.setMenu(dock_menu)
        self.layout_options.hide()
        self.score_toggle = QCheckBox()
        install().bind_text(self.score_toggle, "显示成分评分")
        self.score_toggle.hide()

        # Populate consolidated component & layout tools menu
        self._blind_action = self.tools_menu.addAction("")
        self._blind_action.setCheckable(True)
        install().bind_action(self._blind_action, "盲审隔离")
        self._blind_action.toggled.connect(self.blind_btn.setChecked)

        self._scores_popup_action = self.tools_menu.addAction("", self._open_eog_scores_popup)
        install().bind_action(self._scores_popup_action, "EOG 相关性评分 (ica.plot_scores)")

        self._tri_scores_action = self.tools_menu.addAction("")
        self._tri_scores_action.setCheckable(True)
        install().bind_action(self._tri_scores_action, "三窗内显示 EOG 评分")
        self._tri_scores_action.toggled.connect(self.score_toggle.setChecked)

        self._locked_action = self.tools_menu.addAction("", self._load_stimulus)
        install().bind_action(self._locked_action, "核查刺激锁时信号")
        self._locked_action.setEnabled(False)

        self.tools_menu.addSeparator()
        self._dock_submenu = self.tools_menu.addMenu(tr("三窗布局"))
        for dock_idx, source in enumerate((N_("放大网格"), N_("放大源波"), N_("放大同轴"))):
            act = self._dock_submenu.addAction("", lambda checked=False, di=dock_idx: self._maximize_dock(di))
            install().bind_action(act, source)  # i18n: dynamic
        self._dock_submenu.addSeparator()
        install().bind_action(self._dock_submenu.addAction("", self._restore_all_docks), "显示全部三窗")
        install().bind_action(self._dock_submenu.addAction("", self.reset_triwin_layout), "重置默认左一右二")
        self._viewer_menu_sep = self.tools_menu.addSeparator()

        self.tri_main = QMainWindow(tri_page, Qt.Widget)
        self.tri_main.setWindowFlags(Qt.Widget)
        self.tri_main.setDockOptions(
            QMainWindow.AllowNestedDocks | QMainWindow.AllowTabbedDocks | QMainWindow.AnimatedDocks
        )
        self.dock_grid = QDockWidget(tr("1 · 成分网格与 EOG 评分"), self.tri_main)
        self.dock_grid.setObjectName("dockIcGrid")
        self.dock_sources = QDockWidget(tr("2 · 多路 IC 源波时域"), self.tri_main)
        self.dock_sources.setObjectName("dockIcSources")
        self.dock_overlay = QDockWidget(tr("3 · 同步原波/净波叠图"), self.tri_main)
        self.dock_overlay.setObjectName("dockPrePostOverlay")

        dock_feats = (
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable
        )
        for d in (self.dock_grid, self.dock_sources, self.dock_overlay):
            d.setFeatures(dock_feats)
            d.dockLocationChanged.connect(lambda *_: self._save_tri_state())
            d.topLevelChanged.connect(lambda *_: self._save_tri_state())

        # Dock 1 content: IC cards scroll grid + clickable EOG scores
        d1_host = QWidget()
        d1_lay = QVBoxLayout(d1_host)
        d1_lay.setContentsMargins(4, 4, 4, 4)
        self.tri_cards_scroll = QScrollArea()
        self.tri_cards_scroll.setWidgetResizable(True)
        self.tri_cards_body = QWidget()
        self.tri_cards_grid = QGridLayout(self.tri_cards_body)
        self.tri_cards_grid.setSpacing(6)
        self.tri_cards_scroll.setWidget(self.tri_cards_body)
        d1_lay.addWidget(self.tri_cards_scroll, 3)
        self.tri_scores_canvas = FigureCanvas(Figure(figsize=(4.0, 1.8), layout="constrained"))
        self.tri_scores_canvas.mpl_connect("button_press_event", self._on_score_click)
        d1_lay.addWidget(self.tri_scores_canvas, 2)
        self.tri_scores_canvas.hide()
        self.score_toggle.toggled.connect(self.tri_scores_canvas.setVisible)
        self.dock_grid.setWidget(d1_host)

        # Dock 2 content: Multi-IC source waveforms
        self.tri_source_canvas = FigureCanvas(Figure(figsize=(5.5, 2.8), layout="constrained"))
        self.dock_sources.setWidget(self.tri_source_canvas)

        # Dock 3 content: Synchronized Pre/Post overlay
        self.tri_overlay_canvas = FigureCanvas(Figure(figsize=(5.5, 3.0), layout="constrained"))
        self.dock_overlay.setWidget(self.tri_overlay_canvas)

        self.tri_main.addDockWidget(Qt.LeftDockWidgetArea, self.dock_grid)
        self.tri_main.addDockWidget(Qt.RightDockWidgetArea, self.dock_sources)
        self.tri_main.splitDockWidget(self.dock_sources, self.dock_overlay, Qt.Vertical)
        self.tri_main.resizeDocks([self.dock_grid, self.dock_sources], [420, 560], Qt.Horizontal)
        self.tri_main.resizeDocks([self.dock_sources, self.dock_overlay], [260, 300], Qt.Vertical)
        self._default_tri_state = self.tri_main.saveState()

        saved_state = _settings_obj().value("ica/triwinState")
        if isinstance(saved_state, (QByteArray, bytes)) and bytes(saved_state):
            self.tri_main.restoreState(QByteArray(saved_state))

        tp.addWidget(self.tri_main, 1)
        self.mode_stack.addWidget(tri_page)

        self.ic.currentIndexChanged.connect(self._focus_changed)
        self.monitor.currentIndexChanged.connect(self.draw_activity)
        self.condition.currentIndexChanged.connect(self.draw_activity)
        self.load_locked.clicked.connect(self._load_stimulus)
        self.exclude.toggled.connect(self._exclusion_changed)
        install().bind_refresh(self, self.render)
        self._select_mode("focus")
        connect_appearance(self, self.appearance, self._refresh_canvas_theme)

    def _refresh_canvas_theme(self):
        for canvas in self.tri_cards_scroll.findChildren(FigureCanvas):
            style_canvas(canvas.figure, self.appearance.tokens)
            canvas.draw_idle()
        self.render()

    def set_controller(self, controller: IcaReviewController) -> None:
        if controller is self.controller:
            return
        self.controller.selectionChanged.disconnect(self._on_ctrl_selection)
        self.controller.focusChanged.disconnect(self._on_ctrl_focus)
        self.controller.viewChanged.disconnect(self._on_ctrl_view)
        self.controller.blindChanged.disconnect(self._on_ctrl_blind)
        self.controller = controller
        self._connect_controller(controller)
        self._sync_from_controller()

    def _connect_controller(self, ctrl: IcaReviewController) -> None:
        ctrl.selectionChanged.connect(self._on_ctrl_selection)
        ctrl.focusChanged.connect(self._on_ctrl_focus)
        ctrl.viewChanged.connect(self._on_ctrl_view)
        ctrl.blindChanged.connect(self._on_ctrl_blind)

    def _on_ctrl_selection(self) -> None:
        if self._syncing:
            return
        self.selected = sorted(self.controller.exclude_set)
        self.render()

    def _on_ctrl_focus(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            idx = self.ic.findData(self.controller.focused_ic)
            if idx >= 0:
                self.ic.setCurrentIndex(idx)
        finally:
            self._syncing = False
        self.render()

    def _on_ctrl_view(self) -> None:
        if self._syncing:
            return
        self._sync_from_controller()
        self.draw_activity()

    def _on_ctrl_blind(self) -> None:
        if self._syncing:
            return
        self.hidden_evidence = self.controller.blind
        self._syncing = True
        try:
            self.blind_btn.setChecked(self.hidden_evidence)
            if hasattr(self, "_blind_action"):
                self._blind_action.setChecked(self.hidden_evidence)
        finally:
            self._syncing = False
        self._page_token = None
        self.render()

    def _sync_from_controller(self) -> None:
        self._syncing = True
        try:
            self.selected = sorted(self.controller.exclude_set)
            self.hidden_evidence = self.controller.blind
            self.display_negative = self.controller.display_negative
            self.blind_btn.setChecked(self.hidden_evidence)
            if hasattr(self, "_blind_action"):
                self._blind_action.setChecked(self.hidden_evidence)
            idx = self.ic.findData(self.controller.focused_ic)
            if idx >= 0:
                self.ic.setCurrentIndex(idx)
            self.offset.setValue(int(round(self.controller.start_s)))
            self.time_slider.setValue(int(round(self.controller.start_s * 10)))
            self.gain_slider.setValue(int(round(self.controller.gain_uv)))
            self.gain_val_lbl.setText(f"±{int(round(self.controller.gain_uv))} µV")
            self._apply_mode_ui(self.controller.mode)
        finally:
            self._syncing = False

    def _apply_mode_ui(self, mode_key: str) -> None:
        normalized = "focus" if mode_key in {"focus", "panorama"} else mode_key
        for k, b in self.mode_buttons.items():
            b.setChecked(k == normalized)
        idx = self.mode.findData(mode_key)
        if idx >= 0 and self.mode.currentData() != mode_key:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(idx)
            self.mode.blockSignals(False)
        stack_idx = {"focus": 0, "coaxial": 1, "triwin": 2}.get(normalized, 0)
        if hasattr(self, "_dock_submenu"):
            self._dock_submenu.setEnabled(normalized == "triwin")
        if hasattr(self, "_tri_scores_action"):
            self._tri_scores_action.setEnabled(normalized == "triwin")
        self.mode_stack.setCurrentIndex(stack_idx)

    def _select_mode(self, mode_key: str) -> None:
        self._apply_mode_ui(mode_key)
        self.controller.set_mode("focus" if mode_key == "panorama" else mode_key)
        self.render()

    def _on_mode_combo_changed(self) -> None:
        if self._syncing:
            return
        mode_key = self.mode.currentData() or "focus"
        self._apply_mode_ui(mode_key)
        self.controller.set_mode("focus" if mode_key == "panorama" else mode_key)
        self.render()

    def _on_blind_btn(self, checked: bool) -> None:
        if self._syncing:
            return
        self.hidden_evidence = checked
        self.controller.set_blind(checked)
        self.blindToggled.emit(checked)
        self._page_token = None
        self.render()

    def _on_time_slider(self, val: int) -> None:
        if self._syncing:
            return
        sec = val / 10.0
        self._syncing = True
        try:
            self.offset.setValue(int(round(sec)))
        finally:
            self._syncing = False
        self.controller.set_start_s(sec)
        self.draw_activity()

    def _on_offset_spin(self, sec: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.time_slider.setValue(int(sec * 10))
        finally:
            self._syncing = False
        self.controller.set_start_s(float(sec))
        self.draw_activity()

    def _on_gain_slider(self, val: int) -> None:
        if self._syncing:
            return
        self.gain_val_lbl.setText(f"±{val} µV")
        self.controller.set_gain_uv(float(val))
        self.draw_activity()

    def _on_per_page(self) -> None:
        if self._syncing:
            return
        n = int(self.per_page.currentData() or 20)
        self.controller.set_ch_per_page(n)
        self.draw_activity()

    def _step_ch_page(self, delta: int) -> None:
        n_total = max(1, self._total_eeg_count())
        cpp = max(1, self.controller.ch_per_page)
        pages = max(1, (n_total + cpp - 1) // cpp)
        self.controller.set_ch_page(self.controller.ch_page + delta, pages)
        self.draw_activity()

    def _total_eeg_count(self) -> int:
        ws = self.data.get("window_session") or self.controller.runtime.get("window_session")
        if ws is not None:
            return len(ws.eeg_names)
        cache = self.data.get("cache")
        return len(cache.names) if cache else 0

    def _duration_s(self) -> float:
        ws = self.data.get("window_session") or self.controller.runtime.get("window_session")
        if ws is not None:
            return float(ws.duration_s)
        x = self.data.get("x")
        if x is not None and len(x) > 1:
            return float(x[-1] - x[0])
        return 0.0

    def open_properties(self, ic: int | None = None) -> None:
        target = self.ic.currentData() if ic is None else int(ic)
        if target is None:
            return
        self.controller.bind_runtime(
            fit=self.data.get("fit"),
            window_session=self.data.get("window_session"),
            raw_path=self.data.get("raw_path"),
            eog_scores=self.data.get("eog_scores"),
            metrics=self.metrics,
        )
        self.controller.open_properties(self, ic=target)

    def _open_eog_scores_popup(self) -> None:
        fit = self.data.get("fit")
        eog = self.data.get("eog_scores") or {}
        scores = eog.get("scores")
        if fit is None or scores is None:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, tr("EOG 相关性评分"), tr("当前记录没有 EOG 通道评分数据。"))
            return
        from matplotlib import pyplot as plt
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from PySide6.QtWidgets import QDialog

        figs = fit.plot_scores(scores, exclude=list(self.selected), show=False)
        figs = figs if isinstance(figs, list) else [figs]
        dlg = QDialog(self)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.setWindowTitle(tr("EOG 相关性评分 (ica.plot_scores)"))
        lay = QVBoxLayout(dlg)
        for fg in figs:
            plt.close(fg)
            style_canvas(fg, self.appearance.tokens)
            cv = FigureCanvasQTAgg(fg)
            lay.addWidget(NavigationToolbar2QT(cv, dlg))
            lay.addWidget(cv, 1)
        dlg.resize(780, 440)
        dlg.show()

    def reset_triwin_layout(self) -> None:
        self._restore_all_docks()
        for d in (self.dock_grid, self.dock_sources, self.dock_overlay):
            d.setFloating(False)
        if self._default_tri_state is not None:
            self.tri_main.restoreState(self._default_tri_state)
        self.tri_main.resizeDocks([self.dock_grid, self.dock_sources], [420, 560], Qt.Horizontal)
        self.tri_main.resizeDocks([self.dock_sources, self.dock_overlay], [260, 300], Qt.Vertical)
        self._save_tri_state()

    def _restore_all_docks(self) -> None:
        for d in (self.dock_grid, self.dock_sources, self.dock_overlay):
            d.show()

    def _maximize_dock(self, index: int) -> None:
        docks = (self.dock_grid, self.dock_sources, self.dock_overlay)
        for i, d in enumerate(docks):
            d.setVisible(i == index)

    def _save_tri_state(self) -> None:
        if all(d.isVisible() for d in (self.dock_grid, self.dock_sources, self.dock_overlay)):
            _settings_obj().setValue("ica/triwinState", self.tri_main.saveState())

    def bind(self, data, metrics=None):
        self.data = data
        self.locked = {}
        self.baseline = None
        self.locked_error = None
        self.condition.blockSignals(True)
        self.condition.clear()
        self.condition.blockSignals(False)
        self.metrics = {row["component"]: row for row in metrics or []}
        self._page_token = None
        fit = data.get("fit")
        for box in (self.ic, self.monitor, self.offset, self.time_slider):
            box.blockSignals(True)
        self.ic.clear()
        self.monitor.clear()
        for i in range(fit.n_components_ if fit else 0):
            self.ic.addItem(f"IC{i:02d}", i)
        ws = data.get("window_session")
        cache = data.get("cache")
        all_names = ws.eeg_names if ws is not None else (list(cache.names) if cache else [])
        if all_names:
            baseline = tuple(name for name in all_names if name.upper() in {"FP1", "PZ"}) or tuple(all_names[:2])
            self.monitor.addItem(" / ".join(baseline), baseline)
            self.monitor.addItem(tr("代表导联组"), tuple(all_names[:7]))
            for name in all_names:
                self.monitor.addItem(name, (name,))
        dur = self._duration_s()
        win = self.controller.window_s
        max_start = max(0.0, dur - min(win, dur))
        self.offset.setRange(0, max(0, int(np.floor(max_start))))
        self.time_slider.setRange(0, max(0, int(round(max_start * 10))))
        self.duration_lbl.setText(f"/ {dur:.0f} s")
        for box in (self.ic, self.monitor, self.offset, self.time_slider):
            box.blockSignals(False)
        self.controller.bind_runtime(
            fit=fit,
            window_session=ws,
            raw_path=data.get("raw_path"),
            eog_scores=data.get("eog_scores"),
            metrics=self.metrics,
        )
        self._rebuild_triwin_cards()
        self._sync_from_controller()
        self.render()

    def set_display_polarity(self, negative):
        self.display_negative = bool(negative)
        self.controller.set_polarity(bool(negative))
        self.draw_activity()

    def _load_stimulus(self):
        loader = self.data.get("locked_loader")
        if not loader or self.hidden_evidence or self.locked:
            return
        try:
            self.locked, self.baseline = loader()
        except (OSError, ValueError, RuntimeError) as exc:
            self.locked_error = str(exc)
        if not self.locked:
            self.locked_error = self.locked_error or tr("当前没有可核对的刺激锁时试次")
        self.condition.blockSignals(True)
        self.condition.addItem(tr("连续片段"), None)
        for name in self.locked:
            self.condition.addItem(name, name)
        if self.locked:
            self.condition.setCurrentIndex(1)
        self.condition.blockSignals(False)
        self.render()

    def update_selection(self, removed, selected=None, blind=False):
        self.selected = sorted(set(removed))
        self.hidden_evidence = bool(blind)
        self._syncing = True
        try:
            self.controller.replace_excluded(self.selected, user=False)
            self.controller.blind = self.hidden_evidence
            self.blind_btn.setChecked(self.hidden_evidence)
            if selected is not None:
                self.controller.focused_ic = int(selected)
                idx = self.ic.findData(selected)
                if idx >= 0:
                    self.ic.setCurrentIndex(idx)
        finally:
            self._syncing = False
        self.render()

    def pick_map(self, event):
        if event.inaxes in self._indices:
            self.ic.setCurrentIndex(self.ic.findData(self._indices[event.inaxes]))

    def _on_map_double(self, event):
        if getattr(event, "dblclick", False) and event.inaxes in self._indices:
            self.open_properties(self._indices[event.inaxes])

    def _on_score_click(self, event):
        if self.hidden_evidence or event.xdata is None:
            return
        n = int(getattr(self.data.get("fit"), "n_components_", 0))
        ic = int(round(event.xdata))
        if 0 <= ic < n:
            idx = self.ic.findData(ic)
            if idx >= 0:
                self.ic.setCurrentIndex(idx)
            self.open_properties(ic)

    def _focus_changed(self):
        index = self.ic.currentData()
        if index is None:
            return
        if not self._syncing:
            self.controller.set_focus(index)
            self.focused.emit(index)
        self.render()

    def _exclusion_changed(self, enabled):
        index = self.ic.currentData()
        if index is None or self._syncing:
            return
        self.controller.set_excluded(index, enabled, user=True)
        self.selected = sorted(self.controller.exclude_set)
        self.changed.emit(index, enabled)
        self.render()

    def _caption(self, index):
        caption = f"IC{index:02d}"
        row = self.metrics.get(index, {})
        if self.hidden_evidence:
            return caption
        eog = self.data.get("eog_scores") or {}
        scores = eog.get("scores")
        r_val = row.get("ocular_corr")
        if r_val is None and scores is not None and index < len(scores):
            r_val = abs(float(scores[index]))
        if r_val is not None:
            caption += f" · r={r_val:.2f}"
        if row.get("kurtosis") is not None:
            caption += f" · κ={row['kurtosis']:.1f}"
        if row.get("label"):
            caption += f"\n{row['label']}"
            if row.get("probability") is not None:
                caption += f" {row['probability']:.0%}"
        return caption

    def _draw_scores_on(self, canvas: FigureCanvas) -> None:
        fig = canvas.figure
        fig.clear()
        ax = fig.add_subplot()
        fit = self.data.get("fit")
        eog = self.data.get("eog_scores") or {}
        scores = eog.get("scores")
        if self.hidden_evidence:
            ax.text(0.5, 0.5, tr("盲审模式：已隐藏 EOG 评分与自动离群标记"), ha="center", va="center")
            ax.axis("off")
            style_canvas(fig, self.appearance.tokens)
            canvas.draw_idle()
            return
        n_comp = int(getattr(fit, "n_components_", 0))
        if n_comp == 0 or scores is None or len(scores) == 0:
            ax.text(0.5, 0.5, tr("当前记录未计算到 EOG 评分"), ha="center", va="center")
            ax.axis("off")
            style_canvas(fig, self.appearance.tokens)
            canvas.draw_idle()
            return
        vals = np.asarray(scores, dtype=float)
        thresh = float(eog.get("threshold", 0.6))
        outlier_idx = set(eog.get("indices") or []) | set(np.flatnonzero(np.abs(vals) >= thresh).tolist())
        colors = [
            self.appearance.tokens["RED"] if (i in outlier_idx or i in self.selected)
            else self.appearance.tokens["BLUE"]
            for i in range(n_comp)
        ]
        xs = np.arange(n_comp)
        ax.bar(xs, vals, color=colors, width=0.72)
        ax.axhline(thresh, color=self.appearance.tokens["RED"], linestyle="--", lw=0.9)
        ax.axhline(-thresh, color=self.appearance.tokens["RED"], linestyle="--", lw=0.9)
        ax.axhline(0, color=self.appearance.tokens["LINE"], lw=0.6)
        cur = self.ic.currentData()
        if cur is not None and 0 <= cur < n_comp:
            ax.axvline(cur, color=self.appearance.tokens["GOLD"], lw=1.6, alpha=0.8)
        raw_chs = list(eog.get("channels") or [])
        eog_chs = raw_chs[0] + (f" +{len(raw_chs) - 1}" if len(raw_chs) > 1 else "") if raw_chs else "EOG"
        ax.set_xticks(xs, [f"IC{i}" for i in xs], fontsize=7, rotation=45 if n_comp > 10 else 0)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("r (EOG)")
        ax.set_title(tr("ica.plot_scores · {chs}（点击柱联查四联）", chs=eog_chs), fontsize=8.5)
        style_canvas(fig, self.appearance.tokens)
        canvas.draw_idle()

    def _rebuild_triwin_cards(self) -> None:
        import mne

        while self.tri_cards_grid.count():
            w = self.tri_cards_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        fit = self.data.get("fit")
        n_comp = int(getattr(fit, "n_components_", 0))
        self._tri_cards: list[tuple[int, QFrame, QCheckBox, QLabel]] = []
        if not n_comp:
            return
        cols = 3
        for idx in range(n_comp):
            card = QFrame(objectName="resultCard")
            v = QVBoxLayout(card)
            v.setContentsMargins(6, 5, 6, 5)
            v.setSpacing(3)
            head = QHBoxLayout()
            chk = QCheckBox(f"IC{idx:02d}")
            chk.toggled.connect(lambda checked, ic=idx: self._on_tri_card_check(ic, checked))
            head.addWidget(chk)
            head.addStretch(1)
            qbtn = QPushButton(tr("四联"))
            qbtn.setObjectName("journalLink")
            qbtn.clicked.connect(lambda _=False, ic=idx: self.open_properties(ic))
            head.addWidget(qbtn)
            v.addLayout(head)

            mini = FigureCanvas(Figure(figsize=(1.6, 1.25)))
            mini.setMinimumHeight(86)
            ax = mini.figure.add_subplot()
            ax.axis("off")
            info, weights = topomap_inputs(fit.info, fit.get_components()[:, idx])
            if info is not None:
                try:
                    mne.viz.plot_topomap(weights, info, axes=ax, contours=0, show=False)
                except (ValueError, RuntimeError):
                    pass
            style_canvas(mini.figure, self.appearance.tokens)
            mini.mpl_connect("button_press_event", lambda _e, ic=idx: self.ic.setCurrentIndex(self.ic.findData(ic)))
            v.addWidget(mini)

            meta = QLabel()
            meta.setObjectName("journalMeta")
            v.addWidget(meta)
            self.tri_cards_grid.addWidget(card, idx // cols, idx % cols)
            self._tri_cards.append((idx, card, chk, meta))

    def _on_tri_card_check(self, ic: int, checked: bool) -> None:
        if self._syncing:
            return
        self.controller.set_excluded(ic, checked, user=True)
        self.selected = sorted(self.controller.exclude_set)
        self.changed.emit(ic, checked)
        self.render()

    def _sync_triwin_cards(self) -> None:
        eog = self.data.get("eog_scores") or {}
        scores = eog.get("scores")
        cur = self.ic.currentData()
        self._syncing = True
        try:
            for idx, card, chk, meta in getattr(self, "_tri_cards", []):
                chk.setChecked(idx in self.selected)
                if self.hidden_evidence:
                    meta.setText(tr("盲审"))
                    border = self.appearance.tokens["GOLD"] if idx == cur else self.appearance.tokens["LINE"]
                else:
                    r_txt = f"r={float(scores[idx]):.2f}" if scores is not None and idx < len(scores) else "—"
                    meta.setText(r_txt + (tr(" · 拟删") if idx in self.selected else ""))
                    if idx == cur:
                        border = self.appearance.tokens["GOLD"]
                    elif idx in self.selected:
                        border = self.appearance.tokens["RED"]
                    else:
                        border = self.appearance.tokens["LINE"]
                card.setStyleSheet(f"QFrame#resultCard {{ border: 1px solid {border}; border-radius: 6px; }}")
        finally:
            self._syncing = False

    def render(self):
        import mne

        ic = self.ic.currentData()
        if ic is None or not self.data.get("fit"):
            return
        fit = self.data["fit"]
        mode = self.controller.mode
        panorama = self.mode.currentData() in {"panorama", "focus"}
        start = (ic // 8) * 8
        picks = list(range(start, min(start + 8, fit.n_components_))) if panorama else [ic]
        token = (tuple(picks), ic, tuple(self.selected), self.hidden_evidence, self.appearance.tokens["INK"])
        if self._page_token != token and mode == "focus":
            self._page_token = token
            fig = self.maps.figure
            fig.clear()
            self._indices.clear()
            columns = min(4, len(picks))
            for axis, index in zip(fig.subplots((len(picks) + columns - 1) // columns, columns, squeeze=False).flat, picks):
                self._indices[axis] = index
                axis.axis("off")
                info, weights = topomap_inputs(fit.info, fit.get_components()[:, index])
                if info is not None:
                    try:
                        mne.viz.plot_topomap(weights, info, axes=axis, contours=0, show=False)
                    except (ValueError, RuntimeError):
                        info = None
                if info is None:
                    axis.text(.5, .5, tr("缺少可用电极位置"), ha="center", transform=axis.transAxes, fontsize=7)
                axis.set_title(
                    ("● " if index == ic else "") + self._caption(index),
                    fontsize=8 if panorama else 11,
                    color=self.appearance.tokens["INK"] if self.hidden_evidence
                    else (self.appearance.tokens["RED"] if index in self.selected else self.appearance.tokens["INK"]),
                )
            for axis in fig.axes:
                if axis not in self._indices:
                    axis.set_axis_off()
            style_canvas(fig, self.appearance.tokens)
            self.maps.draw_idle()

        if mode == "focus":
            self._draw_scores_on(self.scores_canvas)
        elif mode == "triwin":
            self._sync_triwin_cards()
            self._draw_scores_on(self.tri_scores_canvas)

        self._syncing = True
        try:
            self.exclude.setChecked(ic in self.selected)
        finally:
            self._syncing = False

        selected_str = ", ".join(f"IC{i:02d}" for i in self.selected)
        protected = [
            i for i in self.selected
            if self.metrics.get(i, {}).get("alpha_fraction", 0) >= .35
            and self.metrics.get(i, {}).get("ocular_corr", 0) < .8
        ]
        note = tr("已分解 {count} 个成分 · 拟剔除 {selection}", count=fit.n_components_, selection=selected_str or tr("无"))
        if protected and not self.hidden_evidence:
            note += " · " + tr(
                "以下成分含明显 Alpha 活动，请核对后再剔除：{components}",
                components=", ".join(f"IC{i:02d}" for i in protected),
            )
        if self.locked_error and not self.hidden_evidence:
            note += " · " + self.locked_error
        self.summary.setText(note)
        can_lock = bool(self.data.get("locked_loader")) and not self.locked and not self.locked_error and not self.hidden_evidence
        self.load_locked.setVisible(False)
        if hasattr(self, "_locked_action"):
            self._locked_action.setEnabled(can_lock)
        self.condition.setVisible(bool(self.locked) and not self.hidden_evidence)
        self.draw_activity()

    def _window_slice_data(self, monitors: list[str] | tuple[str, ...]):
        ws = self.data.get("window_session")
        start_s = self.controller.start_s
        win_s = self.controller.window_s
        if ws is not None:
            cache = ws.preview_window(start_s, win_s, list(monitors))
            src = ws.source_window(start_s, win_s)
            return cache, cache.times, cache.before, cache.after(self.selected), src
        cache = self.data.get("cache")
        if cache is None:
            return None, None, None, None, None
        times = self.data["x"]
        t0 = times[0] + start_s
        span = (times >= t0) & (times <= t0 + win_s)
        if not span.any():
            span = np.ones(len(times), dtype=bool)
        before = cache.before[:, span]
        after = cache.after(self.selected)[:, span]
        src = self.data.get("source")
        return cache, times[span], before, after, src

    def _page_channels(self) -> tuple[list[str], int, int]:
        ws = self.data.get("window_session")
        cache = self.data.get("cache")
        all_names = list(ws.eeg_names) if ws is not None else (list(cache.names) if cache is not None else [])
        if not all_names:
            return [], 0, 1
        cpp = min(len(all_names), max(1, self.controller.ch_per_page))
        total_pages = max(1, (len(all_names) + cpp - 1) // cpp)
        page = min(self.controller.ch_page, total_pages - 1)
        self.controller.ch_page = page
        s = page * cpp
        return all_names[s : s + cpp], page, total_pages

    def draw_activity(self):
        index = self.ic.currentData()
        if index is None:
            return
        ws = self.data.get("window_session")
        base_cache = self.data.get("cache")
        has_signal = bool(ws or base_cache)
        self.monitor.setVisible(has_signal and self.controller.mode == "focus")
        self.offset.setVisible(has_signal)
        self.time_slider.setVisible(has_signal)
        if not has_signal:
            return

        page_chs, page_idx, total_pages = self._page_channels()
        self.page_lbl.setText(f"{page_idx + 1}/{total_pages}")
        self.prev_page_btn.setEnabled(page_idx > 0)
        self.next_page_btn.setEnabled(page_idx + 1 < total_pages)

        mode = self.controller.mode
        sign = -1 if self.display_negative else 1
        gain_uv = self.controller.gain_uv

        if mode == "coaxial":
            cache, plot_times, before, after, _src = self._window_slice_data(page_chs)
            if cache is None:
                return
            before_uv, after_uv = before * (sign * 1e6), after * (sign * 1e6)
            fig = self.coaxial_canvas.figure
            fig.clear()
            n_rows = len(cache.names)
            axes = fig.subplots(n_rows, 1, sharex=True, squeeze=False)[:, 0]
            for r_i, (ax, ch_name) in enumerate(zip(axes, cache.names)):
                ax.plot(plot_times, before_uv[r_i], linestyle="--", lw=0.85,
                        color=self.appearance.tokens["MUTED"], alpha=0.85, label=tr("剔除前") if r_i == 0 else None)
                ax.plot(plot_times, after_uv[r_i], lw=0.95,
                        color=self.appearance.tokens["RED"], alpha=0.95, label=tr("剔除后预览") if r_i == 0 else None)
                ax.set_ylim(-gain_uv, gain_uv)
                ax.set_yticks([])
                ax.set_ylabel(ch_name, rotation=0, ha="right", va="center", fontsize=8, labelpad=6)
                ax.grid(True, alpha=0.25)
                if r_i == 0:
                    ax.legend(loc="upper right", fontsize=8, ncols=2)
                if r_i < n_rows - 1:
                    ax.tick_params(labelbottom=False)
            axes[-1].set_xlabel(tr("时间 (s)"))
            style_canvas(fig, self.appearance.tokens)
            self.coaxial_canvas.draw_idle()
            return

        # Compute slice for Focus or Triwin
        condition = self.condition.currentData() if not self.hidden_evidence else None
        locked = self.locked.get(condition) if mode == "focus" else None
        mon_names = list(self.monitor.currentData() or (page_chs[:4] if mode == "triwin" else base_cache.names[:2]))
        cache, plot_times, before, after, evidence = self._window_slice_data(mon_names)

        if mode == "focus":
            self.source.setVisible(bool(evidence))
            self.overlay.setVisible(bool(cache or locked))
            if evidence:
                figure = self.source.figure
                figure.clear()
                wave, spectrum = figure.subplots(1, 2)
                if ws is not None:
                    ev_times, ev_sig = evidence["times"], evidence["sources"][index]
                else:
                    sel = (evidence["times"] >= plot_times[0]) & (evidence["times"] <= plot_times[-1])
                    ev_times, ev_sig = evidence["times"][sel], evidence["sources"][index][sel]
                wave.plot(ev_times, ev_sig)
                wave.set(xlabel=tr("时间 (s)"), title=f"IC{index:02d} · " + tr("成分激活"))
                spectrum.plot(evidence["freqs"], evidence["psd_db"][index])
                sf = self.data.get("sf", 256.0)
                spectrum.set(xlim=(.5, min(45., sf / 2)), xlabel="Hz", title="PSD (dB/Hz)")
                style_canvas(figure, self.appearance.tokens)
                self.source.draw_idle()

            self._draw_overlay_on(self.overlay, mon_names, cache, plot_times, before, after, locked, condition, gain_uv, sign)
        elif mode == "triwin":
            # Dock 2: Multi-IC stacked source waveforms over active window
            if evidence:
                sfig = self.tri_source_canvas.figure
                sfig.clear()
                ax = sfig.add_subplot()
                ev_t = evidence["times"]
                sources = evidence["sources"]
                n_show = min(len(sources), 15)
                if ws is None:
                    sel = (ev_t >= plot_times[0]) & (ev_t <= plot_times[-1])
                    ev_t = ev_t[sel]
                    sources = sources[:, sel]
                for row_i in range(n_show):
                    tr_s = sources[row_i]
                    std = float(np.std(tr_s)) or 1.0
                    norm = np.clip((tr_s - np.mean(tr_s)) / (4.0 * std), -0.9, 0.9)
                    offset = (n_show - 1 - row_i) * 1.4
                    is_cur = row_i == index
                    is_exc = row_i in self.selected
                    col = (
                        self.appearance.tokens["GOLD"] if is_cur
                        else (self.appearance.tokens["RED"] if (is_exc and not self.hidden_evidence) else self.appearance.tokens["BLUE"])
                    )
                    ax.plot(
                        ev_t, norm + offset,
                        lw=1.3 if is_cur else 0.85,
                        linestyle="--" if is_exc else "-",
                        color=col,
                    )
                ax.set_yticks([(n_show - 1 - i) * 1.4 for i in range(n_show)], [f"IC{i:02d}" for i in range(n_show)], fontsize=7.5)
                ax.set(
                    xlabel=tr("时间 (s)"),
                    title=tr("多路 IC 源波 ({t0}–{t1} s)", t0=f"{float(ev_t[0]):.1f}", t1=f"{float(ev_t[-1]):.1f}"),
                )
                style_canvas(sfig, self.appearance.tokens)
                self.tri_source_canvas.draw_idle()
            # Dock 3: Synced pre/post overlay for current page's first 6 channels
            d3_chs = page_chs[:6] or mon_names
            c3, t3, b3, a3, _ = self._window_slice_data(d3_chs)
            self._draw_overlay_on(self.tri_overlay_canvas, d3_chs, c3, t3, b3, a3, None, None, gain_uv, sign)

    def _draw_overlay_on(self, canvas, names, cache, plot_times, before, after, locked, condition, gain_uv, sign):
        figure = canvas.figure
        figure.clear()
        if locked:
            lcache, count = locked
            plot_times = lcache.times
            before, after = lcache.before.copy(), lcache.after(self.selected)
            if self.baseline:
                mask = (plot_times >= self.baseline[0]) & (plot_times <= self.baseline[1])
                before -= before[:, mask].mean(axis=1, keepdims=True)
                after -= after[:, mask].mean(axis=1, keepdims=True)
            names = [n for n in names if n in lcache.names] or lcache.names[:2]
            picks = [lcache.names.index(n) for n in names]
            before, after = before[picks], after[picks]
        elif cache is None:
            canvas.draw_idle()
            return
        before_uv, after_uv = before * (sign * 1e6), after * (sign * 1e6)
        axis = figure.subplots()
        if locked:
            axis.axvline(0, color=self.appearance.tokens["MUTED"], linewidth=.7)
            axis.set_title(tr("{condition} · 同窗同量程 · {count} 个刺激锁时试次", condition=condition, count=count))
        spacing = max(float(gain_uv) * 1.4, float(np.max(np.ptp(before_uv, axis=1))) * 1.25, 20.0)
        for i, name in enumerate(names):
            offset = (len(names) - 1 - i) * spacing
            axis.plot(plot_times, before_uv[i] + offset, linestyle="--", linewidth=.85,
                      color=self.appearance.tokens["MUTED"], label=tr("剔除前") if i == 0 else None)
            axis.plot(plot_times, after_uv[i] + offset, linewidth=.95,
                      color=self.appearance.tokens["BLUE"], label=tr("剔除后预览") if i == 0 else None)
        axis.set_yticks(list(reversed(np.arange(len(names)) * spacing)), names)
        axis.set(xlabel=tr("时间 (s)"), ylabel="µV")
        axis.legend(loc="upper right", fontsize=8, ncols=2)
        style_canvas(figure, self.appearance.tokens)
        canvas.draw_idle()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        step = 1.0 if (event.modifiers() & Qt.ShiftModifier) else self.controller.window_s
        if key == Qt.Key_Right:
            self.time_slider.setValue(min(self.time_slider.maximum(), self.time_slider.value() + int(step * 10)))
            return
        if key == Qt.Key_Left:
            self.time_slider.setValue(max(0, self.time_slider.value() - int(step * 10)))
            return
        if key in (Qt.Key_Greater, Qt.Key_Period):
            self._step_ch_page(1)
            return
        if key in (Qt.Key_Less, Qt.Key_Comma):
            self._step_ch_page(-1)
            return
        if key == Qt.Key_PageUp:
            self.gain_slider.setValue(max(self.gain_slider.minimum(), self.gain_slider.value() - 10))
            return
        if key == Qt.Key_PageDown:
            self.gain_slider.setValue(min(self.gain_slider.maximum(), self.gain_slider.value() + 10))
            return
        if key == Qt.Key_Space:
            self.exclude.setChecked(not self.exclude.isChecked())
            return
        super().keyPressEvent(event)

    def _on_mpl_key(self, event) -> None:
        if event.key == "right":
            self.time_slider.setValue(min(self.time_slider.maximum(), self.time_slider.value() + int(self.controller.window_s * 10)))
        elif event.key == "left":
            self.time_slider.setValue(max(0, self.time_slider.value() - int(self.controller.window_s * 10)))
        elif event.key in (">", "."):
            self._step_ch_page(1)
        elif event.key in ("<", ","):
            self._step_ch_page(-1)
        elif event.key == "pageup":
            self.gain_slider.setValue(max(self.gain_slider.minimum(), self.gain_slider.value() - 10))
        elif event.key == "pagedown":
            self.gain_slider.setValue(min(self.gain_slider.maximum(), self.gain_slider.value() + 10))
        elif event.key == " ":
            self.exclude.setChecked(not self.exclude.isChecked())
