# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Unified chat homepage widget for the pinned ERP CORE P3 Golden Benchmark cohort."""
from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QMenu,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..application.erp_core_demo import SUBJECTS, demo_path, demo_summary_metrics, subject_equal
from ..i18n import N_, tr
from .appearance import connect_appearance
from .i18n_qt import install as install_i18n
from .workbench_style import style_canvas

_CONDITION_LABELS = (N_("靶刺激"), N_("非靶刺激"), N_("靶减非靶"))
_CONDITION_COLORS = ("#4398c9", "#ce9b53", "#429c85")


class GoldenHomeWidget(QWidget):
    """Editorial group summary card rendered directly when the pinned Golden entry is selected."""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self._root_dir: Path | None = None
        self._demo: dict | None = None
        self._tier = "missing"
        self._saved_xlim: tuple[float, float] | None = None
        self._saved_ylim: tuple[float, float] | None = None
        self._syncing = False
        bridge = install_i18n()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 8)
        root.setSpacing(12)

        question = QFrame(objectName="userBubble")
        question_row = QVBoxLayout(question)
        question_label = QLabel()
        question_label.setWordWrap(True)
        bridge.bind_text(question_label, "示范提问 · 五位被试的 P3 差波有多大？我能查看每个人的结果吗？")
        question_row.addWidget(question_label)
        question_line = QHBoxLayout()
        question_line.addStretch(1)
        question_line.addWidget(question, 2)
        root.addLayout(question_line)

        self.answer = QLabel(objectName="cardTitle")
        self.answer.setWordWrap(True)
        root.addWidget(self.answer)

        # Header & Provenance Card
        head_card = QFrame(objectName="resultCard")
        hc = QVBoxLayout(head_card)
        hc.setContentsMargins(16, 14, 16, 14)
        hc.setSpacing(8)

        top_row = QHBoxLayout()
        self.badge_lbl = QLabel(objectName="chipOk")
        bridge.bind_text(self.badge_lbl, "★ 黄金示范工程")
        top_row.addWidget(self.badge_lbl)
        self.title_lbl = QLabel(objectName="cardTitle")
        bridge.bind_text(self.title_lbl, "ERP CORE · P3 五人公开基准队列")
        top_row.addWidget(self.title_lbl, 1)
        self.open_wb_btn = QPushButton(objectName="primary")
        self.open_wb_btn.setCursor(Qt.PointingHandCursor)
        bridge.bind_text(self.open_wb_btn, "进入工作台精看 →")
        self.open_wb_btn.clicked.connect(self._open_workbench_group)
        top_row.addWidget(self.open_wb_btn)
        hc.addLayout(top_row)

        self.provenance_lbl = QLabel(objectName="journalMeta")
        self.provenance_lbl.setWordWrap(True)
        hc.addWidget(self.provenance_lbl)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.branch_lbl = QLabel()
        bridge.bind_text(self.branch_lbl, "聚合分支")
        ctrl_row.addWidget(self.branch_lbl)
        self.branch_combo = QComboBox()
        self.branch_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.branch_combo.setMinimumContentsLength(8)
        self.branch_combo.addItem(tr("算术平均"), "mean")
        self.branch_combo.currentIndexChanged.connect(self._on_controls_changed)
        ctrl_row.addWidget(self.branch_combo)

        self.channel_lbl = QLabel()
        bridge.bind_text(self.channel_lbl, "主看导联")
        ctrl_row.addWidget(self.channel_lbl)
        self.channel_combo = QComboBox()
        self.channel_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.channel_combo.setMinimumContentsLength(4)
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        ctrl_row.addWidget(self.channel_combo)

        self.overlay_check = QCheckBox()
        bridge.bind_text(self.overlay_check, "叠加个体曲线")
        self.overlay_check.toggled.connect(self._redraw_wave)
        ctrl_row.addWidget(self.overlay_check)
        ctrl_row.addStretch(1)

        self.basket_btn = QPushButton(objectName="soft")
        self.basket_btn.setCursor(Qt.PointingHandCursor)
        bridge.bind_text(self.basket_btn, "入交付篮")
        self.basket_btn.clicked.connect(self._add_group_to_basket)
        ctrl_row.addWidget(self.basket_btn)
        hc.addLayout(ctrl_row)

        options = QPushButton(objectName="journalLink")
        bridge.bind_text(options, "示范选项")
        menu = QMenu(options)
        bridge.bind_action(menu.addAction("", self._choose_custom_dir), "切换示范目录…")
        bridge.bind_action(menu.addAction("", self.window.rebuild_golden_demo), "用源数据重跑…")
        options.setMenu(menu)
        ctrl_row.addWidget(options)
        root.addWidget(head_card)

        # Four Real KPI Tiles
        kpi_frame = QFrame(objectName="resultKpis")
        kpi_grid = QHBoxLayout(kpi_frame)
        kpi_grid.setContentsMargins(0, 0, 0, 0)
        kpi_grid.setSpacing(8)
        self._kpi_titles = []
        self._kpi_vals = []
        self._kpi_subs = []
        for heading in (
            N_("有效物理试次"),
            N_("共同导联与时间网格"),
            N_("300–600 ms 组差波"),
            N_("聚合分支与审签"),
        ):
            tile = QFrame(objectName="resultKpi")
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(12, 10, 12, 10)
            tl.setSpacing(3)
            cap = QLabel(objectName="journalMeta")
            bridge.bind_text(cap, heading)  # i18n: dynamic
            val = QLabel(objectName="kpiVal")
            val.setStyleSheet("font-size: 16px; font-weight: 700;")
            sub = QLabel(objectName="journalMeta")
            sub.setWordWrap(True)
            tl.addWidget(cap)
            tl.addWidget(val)
            tl.addWidget(sub)
            kpi_grid.addWidget(tile, 1)
            self._kpi_titles.append(cap)
            self._kpi_vals.append(val)
            self._kpi_subs.append(sub)
        root.addWidget(kpi_frame)

        # Group Waveform Card
        fig_card = QFrame(objectName="figureSurface")
        fc = QVBoxLayout(fig_card)
        fc.setContentsMargins(12, 10, 12, 10)
        fc.setSpacing(6)
        self.wave_header = QLabel(objectName="journalMeta")
        self.wave_header.setWordWrap(True)
        fc.addWidget(self.wave_header)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7.6, 3.1), layout="constrained"))
        self.canvas.setMinimumHeight(250)
        fc.addWidget(self.canvas)
        root.addWidget(fig_card)

        # 5-Subject Member Drilldown Table
        mem_card = QFrame(objectName="resultCard")
        mc = QVBoxLayout(mem_card)
        mc.setContentsMargins(14, 12, 14, 12)
        mc.setSpacing(8)
        mem_head = QHBoxLayout()
        self.mem_title = QLabel(objectName="cardTitle")
        bridge.bind_text(self.mem_title, "五位队列成员与单人画布下钻")
        mem_head.addWidget(self.mem_title, 1)
        self.mem_hint = QLabel(objectName="journalMeta")
        bridge.bind_text(self.mem_hint, "点击成员行或按钮，直接打开该被试 Pz ERP 工作台")
        mem_head.addWidget(self.mem_hint)
        mc.addLayout(mem_head)

        self.trial_question = QPushButton(objectName="journalLink")
        bridge.bind_text(self.trial_question, "追问：每个人保留了多少试次？")
        self.trial_question.setCheckable(True)
        mc.addWidget(self.trial_question, 0, Qt.AlignLeft)
        self.trial_answer = QLabel()
        self.trial_answer.setWordWrap(True)
        self.trial_answer.hide()
        self.trial_question.toggled.connect(self.trial_answer.setVisible)
        mc.addWidget(self.trial_answer)

        self.member_table = QTableWidget(0, 6)
        self.member_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.member_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.member_table.verticalHeader().hide()
        self.member_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.member_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.member_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.member_table.setMinimumHeight(198)
        self.member_table.cellClicked.connect(self._on_member_cell_activated)
        mc.addWidget(self.member_table)
        root.addWidget(mem_card)

        connect_appearance(self, window.appearance, self._on_theme_changed)
        bridge.bind_refresh(self, self.refresh_content)

    def _on_theme_changed(self):
        if getattr(self.window, "_closed", False):
            return
        self._redraw_wave(preserve_zoom=True)

    def remember_state(self) -> None:
        if self._demo and self.canvas.figure.axes:
            ax = self.canvas.figure.axes[0]
            self._saved_xlim = ax.get_xlim()
            self._saved_ylim = ax.get_ylim()

    def bind_demo(self, root_dir: Path | None, demo: dict | None, tier: str) -> None:
        self._root_dir = Path(root_dir).resolve() if root_dir else None
        self._demo = demo
        self._tier = tier
        if getattr(self.window, "_closed", False) or not self._root_dir or not self._demo:
            return
        self._syncing = True
        try:
            prev_branch = self.branch_combo.currentData() or "mean"
            prev_ch = self.channel_combo.currentData() or "Pz"
            self.branch_combo.blockSignals(True)
            self.branch_combo.clear()
            self.branch_combo.addItem(tr("算术平均"), "mean")
            if "kde" in demo:
                self.branch_combo.addItem(tr("KDE 稳健聚合"), "kde")
            idx_b = self.branch_combo.findData(prev_branch)
            self.branch_combo.setCurrentIndex(max(0, idx_b))
            self.branch_combo.blockSignals(False)

            summary = demo_summary_metrics(
                self._root_dir,
                branch=self.branch_combo.currentData() or "mean",
                channel=prev_ch,
                demo=self._demo,
            )
            self.channel_combo.blockSignals(True)
            self.channel_combo.clear()
            for ch in summary["channels"]:
                self.channel_combo.addItem(ch, ch)
            idx_c = self.channel_combo.findData(prev_ch)
            if idx_c < 0:
                idx_c = self.channel_combo.findData("Pz")
            self.channel_combo.setCurrentIndex(max(0, idx_c))
            self.channel_combo.blockSignals(False)
        finally:
            self._syncing = False
        self.refresh_content()

    def set_branch(self, branch: str) -> None:
        idx = self.branch_combo.findData(branch)
        if idx >= 0 and self.branch_combo.currentIndex() != idx:
            self.branch_combo.setCurrentIndex(idx)

    def refresh_content(self) -> None:
        if getattr(self.window, "_closed", False) or not self._root_dir or not self._demo:
            return
        self.branch_combo.setItemText(0, tr("算术平均"))
        if self.branch_combo.count() > 1:
            self.branch_combo.setItemText(1, tr("KDE 稳健聚合"))
        branch = self.branch_combo.currentData() or "mean"
        channel = self.channel_combo.currentData() or "Pz"
        summary = demo_summary_metrics(self._root_dir, branch=branch, channel=channel, demo=self._demo)

        self.answer.setText(tr("在 {ch} 的 300–600 ms 时间窗，五人等权的靶减非靶差波为 {diff} µV。下方可对照个体曲线，或进入工作台查看单人记录。",
                               ch=channel, diff=f"{summary['group_diff_uv']:.2f}"))
        tier_note = (
            tr("已登记本地完整示范资源（可查看全部连续信号 / ICA / 分段 / 五维产物；原档只读）")
            if self._tier == "full_local"
            else tr("随软件内置派生结果（含 5 人组图、条件统计与头皮阵列；连续/ICA 与重跑需本地 CC BY 4.0 源数据）")
        )
        self.provenance_lbl.setText(
            tr("来源：Kappenman et al. (2021) ERP CORE P3 · CC BY 4.0 · {tier}", tier=tier_note)
        )

        # 4 real KPIs from demo artifacts
        self._kpi_vals[0].setText(f"{summary['total_trials']}")
        self._kpi_subs[0].setText(
            tr("靶刺激 {t} · 非靶刺激 {n}", t=summary["target_kept"], n=summary["nontarget_kept"])
        )
        self._kpi_vals[1].setText(tr("{ch} 导 · {pts} 点", ch=summary["n_channels"], pts=summary["n_timepoints"]))
        self._kpi_subs[1].setText(
            f"{summary['sfreq']:g} Hz · {summary['time_range_ms'][0]:.0f}…{summary['time_range_ms'][1]:.0f} ms"
        )
        self._kpi_vals[2].setText(f"{summary['group_diff_uv']:.2f} µV")
        self._kpi_subs[2].setText(
            tr("{ch} · 靶刺激 {t} / 非靶刺激 {n} µV", ch=summary["channel"], t=f"{summary['group_target_uv']:.2f}", n=f"{summary['group_nontarget_uv']:.2f}")
        )
        branch_lbl = tr("KDE 稳健聚合") if summary["branch"] == "kde" else tr("算术平均（等权）")
        self._kpi_vals[3].setText(branch_lbl)
        self._kpi_subs[3].setText(tr("{n} 位被试 · 演示策略待审", n=len(summary["members"])))

        self.trial_answer.setText(tr("按被试计数：{counts}。合计 {total} 个有效试次。",
                                    counts=" · ".join(f"{m['subject_id']} {m['physical_trials']}" for m in summary['members']),
                                    total=summary['total_trials']))

        # Members table
        headers = [
            tr("被试"),
            tr("有效试次"),
            tr("靶刺激 / 非靶刺激"),
            tr("{ch} 差波 (µV)", ch=summary["channel"]),
            tr("ICA 建议"),
            tr("画布下钻"),
        ]
        self.member_table.setHorizontalHeaderLabels(headers)
        self.member_table.setRowCount(len(summary["members"]))
        for row_idx, m in enumerate(summary["members"]):
            subj = m["subject_id"]
            cells = (
                subj,
                str(m["physical_trials"]),
                f"{m['target_kept']} / {m['nontarget_kept']}",
                f"{m['diff_300_600_uv']:.2f} µV",
                tr("{n} 成分", n=m["ica_suggestions"]),
            )
            for col_idx, val in enumerate(cells):
                item = QTableWidgetItem(val)
                item.setData(Qt.UserRole, subj)
                if col_idx in (1, 2, 3, 4):
                    item.setTextAlignment(Qt.AlignCenter)
                self.member_table.setItem(row_idx, col_idx, item)
            btn = QPushButton(tr("打开 {ch} 画布 →", ch=summary["channel"]))
            btn.setObjectName("soft")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, s=subj: self._open_member(s))
            self.member_table.setCellWidget(row_idx, 5, btn)
        self.member_table.resizeRowsToContents()
        self._redraw_wave(preserve_zoom=True)

    def _on_controls_changed(self):
        if self._syncing:
            return
        self._saved_xlim = None
        self._saved_ylim = None
        if hasattr(self.window, "golden_pane"):
            idx = self.window.golden_pane.branch.findData(self.branch_combo.currentData())
            if idx >= 0:
                self.window.golden_pane.branch.blockSignals(True)
                self.window.golden_pane.branch.setCurrentIndex(idx)
                self.window.golden_pane.branch.blockSignals(False)
        self.refresh_content()
        if hasattr(self.window, "_update_delivery_badge"):
            self.window._update_delivery_badge()

    def _on_channel_changed(self):
        if self._syncing:
            return
        self._saved_xlim = None
        self._saved_ylim = None
        self.refresh_content()

    def _redraw_wave(self, preserve_zoom: bool = False) -> None:
        if not self._root_dir or not self._demo or not self.channel_combo.count():
            return
        branch = self.branch_combo.currentData() or "mean"
        is_kde = branch == "kde" and "kde" in self._demo
        rel = self._demo["kde"]["erp"] if is_kde else self._demo["erp"]
        with np.load(demo_path(self._root_dir, rel), allow_pickle=False) as archive:
            times = archive["times_s"] * 1000.0
            channels = list(map(str, archive["channels"]))
            selected = self.channel_combo.currentData()
            ch = selected if selected in channels else "Pz"
            waves = archive["waves_uv"][:, :, channels.index(ch)]
        individual, mean, sem = subject_equal(waves)
        fig = self.canvas.figure
        if fig.get_figwidth() * fig.dpi < 4 or fig.get_figheight() * fig.dpi < 4:
            fig.set_size_inches(6.4, 3.2, forward=False)
        fig.clear()
        ax = fig.add_subplot()
        labels = [tr(lbl) for lbl in _CONDITION_LABELS]  # i18n: dynamic
        for idx, (color, label, curve, err) in enumerate(zip(_CONDITION_COLORS, labels, mean, sem)):
            ax.plot(times, curve, color=color, label=label, lw=1.8)
            ax.fill_between(times, curve - err, curve + err, color=color, alpha=0.16)
        if self.overlay_check.isChecked():
            for subj, wave in zip(SUBJECTS, individual[:, 2]):
                ax.plot(times, wave, lw=0.75, alpha=0.55, label=subj)
        ax.axvline(0, color="#888888", linestyle="--", lw=0.7)
        ax.axhline(0, color="#888888", lw=0.5)
        if getattr(self.window, "wb_polarity", None) and self.window.wb_polarity.isChecked():
            ax.invert_yaxis()
        ax.set(xlabel=tr("时间 (ms)"), ylabel="µV")
        ax.legend(loc="best", fontsize=8, ncols=2)
        if preserve_zoom and self._saved_xlim and self._saved_ylim:
            ax.set_xlim(*self._saved_xlim)
            ax.set_ylim(*self._saved_ylim)
        measure = (times >= 300.0) & (times <= 600.0)
        self.wave_header.setText(
            tr(
                "组水平 ERP（±1 被试间 SEM）· {ch} · 300–600 ms 差波 {uv} µV",
                ch=ch,
                uv=f"{float(mean[2, measure].mean()):.2f}",
            )
        )
        style_canvas(fig, self.window.appearance.tokens)
        self.canvas.draw_idle()

    def _on_member_cell_activated(self, row: int, _col: int) -> None:
        item = self.member_table.item(row, 0)
        if item and (subj := item.data(Qt.UserRole)):
            self._open_member(subj)

    def _open_member(self, subject: str) -> None:
        self.remember_state()
        ch = self.channel_combo.currentData() or "Pz"
        branch = self.branch_combo.currentData() or "mean"
        self.window.open_golden_member_workbench(subject, channel=ch, branch=branch)

    def _open_workbench_group(self) -> None:
        self.remember_state()
        ch = self.channel_combo.currentData() or "Pz"
        branch = self.branch_combo.currentData() or "mean"
        self.window.open_golden_member_workbench(None, channel=ch, branch=branch)

    def _add_group_to_basket(self) -> None:
        self.remember_state()
        ch = self.channel_combo.currentData() or "Pz"
        branch = self.branch_combo.currentData() or "mean"
        self.window.add_golden_home_asset(channel=ch, branch=branch)

    def _choose_custom_dir(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(self, tr("选择 ERP CORE 五人示范目录"))
        if folder:
            self.window.open_golden_demo(folder)
