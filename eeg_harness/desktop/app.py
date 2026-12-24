# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""EEG-Harness 桌面端（PySide6）。

进程内直调 JobStore / Runner / planner，不依赖 FastAPI 服务。
界面围绕"当前任务怎么完成"组织：任务工作台是日常入口，
ICA 复核 / 统计分析 / 结果 / 报告保留完整页面，从工作台直接进入。

启动：
    python -m eeg_harness.desktop            # 图形界面
    python -m eeg_harness.desktop --shots    # 自动逐视图截图到 tmp/ 后退出
"""
from __future__ import annotations

import matplotlib
matplotlib.use("QtAgg")

import json
import os
import sys
import traceback
from itertools import product
from pathlib import Path

from PySide6.QtCore import QEvent, QFileSystemWatcher, Qt, QSize, QThread, QTimer, Signal, QSettings
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QInputDialog, QGridLayout, QPlainTextEdit, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QMenu,
    QPushButton, QScrollArea, QSplitter, QStackedWidget, QSizePolicy,
    QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout,
    QWidget,
)

from ..config import prepare_mne_config

prepare_mne_config()

from ..agent.planner import default_spec, parse_with_llm
from ..application.workspace import WorkspaceService
from ..core.file_inspector import READABLE, inspect_directory, inspect_file
from ..core.objects import DEFAULT_PROFILES, Event, now_iso
from ..core.store import atomic_write_json
from ..core.store import JobState, JobStore
from ..pipeline.runner import Runner, create_job
from ..i18n import N_, get_lang, tr, localized_job_error
from .appearance import AppearancePanel, ensure_manager
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance
from .workbench_style import nav_icon, config_rows
from .content_table import ContentTable, ParameterDelegate
from .record_splitter import RecordArtifactSplitter
from .previews import ArtifactPreview, PreviewThumbnail
from .viewers import EpochsViewer, EvokedViewer, RawViewer, ViewerDialog, create_viewer

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("EEG_HARNESS_HOME", ROOT / "runs")).resolve()

STATE_ZH = {"created": N_("待启动"), "running": N_("运行中"), "awaiting_review": N_("待复核"),
            "completed": N_("已完成"), "failed": N_("失败"), "cancelled": N_("已取消")}
STATE_ICON = {"created": "○", "running": "◐", "awaiting_review": "◆",
              "completed": "●", "failed": "✕", "cancelled": "○"}
CHIP = {"completed": "chipOk", "running": "chipRun", "created": "chipRun",
        "awaiting_review": "chipWait", "failed": "chipFail"}

VIEWS = [("chat", "01  对话"), ("workbench", "02  工作台"), ("database","03  数据库"), ("settings", "04  设置")]
STACK_VIEWS = ["chat", "workbench", "settings", "plan", "review", "results", "report", "spec","database"]
VIEW_TITLE = {k: lbl.split("  ", 1)[1] for k, lbl in VIEWS}
VIEW_TITLE.update({"plan": "计划与命令", "review": "人工复核", "results": "结果与追溯",
                   "report": "报告选材", "spec": "统计分析"})

#: Navigation labels, numbered so the rail reads as a sequence. Marked for the
#: extractor; the binder translates them on every language switch.
#: Why a tool is unavailable because the user unticked it. Stored as a stable
#: code and translated only for display, so a language switch cannot strand a
#: tool in the disabled state.
from ..tools.registry import USER_DISABLED

NAV_SOURCES = {
    "chat": N_("01  对话"),
    "workbench": N_("02  工作台"),
    "database": N_("03  数据库"),
    "settings": N_("04  设置"),
}


def view_title(key: str) -> str:
    """Localized page title for one view.

    The source strings live here rather than in ``VIEW_TITLE`` so that the audit
    in ``tools/check_i18n.py`` can see them as literals and so the title is
    resolved again on every language switch.
    """
    return {
        "chat": tr("对话"),
        "workbench": tr("工作台"),
        "database": tr("数据库"),
        "settings": tr("设置"),
        "plan": tr("计划与命令"),
        "review": tr("人工复核"),
        "results": tr("结果与追溯"),
        "report": tr("报告选材"),
        "spec": tr("统计分析"),
    }.get(key, key)

# 流程五段（对应 10 个步骤）
FLOW = [(N_("数据"), {"discover_records", "inspect_events"}),
        (N_("处理"), {"preprocess", "ica_review", "apply_ica"}),
        (N_("复核"), set()),
        (N_("分析"), {"build_epochs", "compute_erp", "compute_metrics", "run_stats"}),
        (N_("报告"), {"generate_report"})]
STEP_DESC = {
    "inspect_wide_stats": N_("核对宽表、分组及比较家族"),
    "wide_table_audit": N_("执行统计并交付所选结果"),
    "discover_records": N_("扫描输入目录，登记 EEG 文件与哈希"),
    "inspect_events": N_("检查通道数、采样率与事件"),
    "inspect_input": N_("数据入场与体检"),
    "preprocess": N_("滤波 / 重参考 / 降采样"),
    "ica_review": N_("ICA 分解，给出建议剔除成分（等人工复核）"),
    "preview_wavelet_eog": N_("生成小波去眼电对照"),
    "apply_wavelet_eog": N_("执行去眼电复核决定"),
    "apply_ica": N_("按人工决定剔除成分"),
    "build_epochs": N_("按条件分段"),
    "compute_erp": N_("条件平均，输出 ERP 图"),
    "compute_metrics": N_("输出 long-format 指标表"),
    "run_stats": N_("按统计规格跑 ANOVA / 简单效应 / 关联 / 校正模型"),
    "generate_report": N_("生成 Word 报告草稿（待签署）"),
}

def state_label(state: str) -> str:
    source = STATE_ZH.get(state)
    return tr(source) if source is not None else state  # i18n: dynamic


def step_description(name: str, default: str | None = None) -> str:
    source = STEP_DESC.get(name)
    return tr(source) if source is not None else (name if default is None else default)  # i18n: dynamic



def esc(s) -> str:
    return str(s if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt_p(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "< .001" if f == f and f < 0.001 else (f"{f:.3f}" if f == f else "")


class Composer(QTextEdit):
    submitted = Signal()
    composing = False

    def inputMethodEvent(self, event):
        self.composing = bool(event.preeditString())
        super().inputMethodEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and event.modifiers() == Qt.NoModifier:
            if self.composing:
                event.ignore()
            else:
                self.submitted.emit()
                event.accept()
            return
        super().keyPressEvent(event)


class RunWorker(QThread):
    step_event = Signal(dict)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, runner: Runner, job_id: str, max_steps: int = 50, parent=None):
        super().__init__(parent)
        self.session_id = None
        self.runner, self.job_id, self.max_steps = runner, job_id, max_steps

    def run(self) -> None:  # noqa: N802 (Qt 命名)
        try:
            if type(self.runner) is not Runner or self.runner.profiles is not DEFAULT_PROFILES:
                # Injected runners may own operators that cannot be reconstructed in a child.
                observer = self.runner.store.event_observer
                previous = getattr(observer, "callback", None)
                try:
                    observer.callback = self.step_event.emit
                    self.done.emit(self.runner.run(self.job_id, max_steps=self.max_steps))
                finally:
                    observer.callback = previous
                return
            from ..runtime.dsp_worker import dispatch
            self.done.emit(dispatch("run", {"workspace": str(self.runner.store.root), "job_id": self.job_id,
                                            "session_id": self.session_id, "max_steps": self.max_steps},
                                    on_event=self.step_event.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())



def card(title: str) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame(); f.setObjectName("card")
    v = QVBoxLayout(f); v.setContentsMargins(14, 12, 14, 12); v.setSpacing(8)
    if title:
        t = QLabel(title); t.setObjectName("cardTitle"); v.addWidget(t)
    return f, v


def hint_label(text: str) -> QLabel:
    l = QLabel(text); l.setObjectName("hint"); l.setWordWrap(True); return l


def mono_label(text: str = "") -> QLabel:
    l = QLabel(text); l.setObjectName("monoHint")
    l.setTextInteractionFlags(Qt.TextSelectableByMouse); return l


def table(headers: list[str], stretch: int | None = None) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    if len(headers) == 2 and stretch == 1:
        t.horizontalHeader().setMinimumSectionSize(64)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        t.setTextElideMode(Qt.ElideNone)
    if stretch is not None:
        t.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.Stretch)
    return t


def epoch_qc_text(meta):
    if "n_anchor_events" not in meta:return ""
    loss = " · ".join(f"{k} {v}" for k, v in meta["drop_reasons"].items()) or tr("无丢段")
    pre = meta.get("excluded_before_epoching", 0)
    excluded = tr("；另有 {count} 个锚点未通过分段前配对", count=pre) if pre else ""
    return tr("已保留 {epochs} / {anchors} 个送入分段的锚点 · {loss}{excluded}",
              epochs=meta["n_epochs"], anchors=meta["n_anchor_events"], loss=loss, excluded=excluded)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowIcon(QIcon(str(ROOT / "exe.ico")))
        self.setWindowTitle("EEG-Harness · ANALYSIS / REVIEW / TRACE")
        self.setWindowFlags(
            Qt.Window
            | Qt.FramelessWindowHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowMinMaxButtonsHint
        )
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.resize(1440, 900)
        self.store = JobStore(HOME)
        self.runner = Runner(self.store, DEFAULT_PROFILES)
        self.workspace = WorkspaceService(self.store, self.runner)
        self.workspace.sessions.import_legacy_runs(self.store.list_jobs())
        self.cur: str | None = None
        self.cur_session: str | None = None
        self.snap: dict | None = None
        self.jobs: list[dict] = []
        self.sessions: list[dict] = []
        self.worker: RunWorker | None = None
        self.run_queue: list[str] = []
        self._plan_preview = None
        self._pending_panel_refresh = set()
        self._loading = False
        self._wb_user_panel_choice = False
        self.viewing_target = None
        self.settings = QSettings("EEG-Harness-Public", "Desktop")
        self._normal_workspace = self.workspace
        self.golden_demo = None
        self.golden_root = None
        self.golden_store = None
        self.golden_tier = "missing"
        self.golden_session_id = "__golden_erp_core_p3__"
        self.golden_member = None
        self.golden_dimension = 0
        self._golden_recent = []
        self._golden_rebuild = None
        self._golden_context_active = False
        self._nav_seq = 0
        self._active_target_spec = None
        self.appearance = ensure_manager()
        self.i18n = install_i18n()

        from .titlebar import WindowTitleBar

        shell = self.window_shell = QFrame()
        shell.setObjectName("windowShell")
        shell.setProperty("maximized", False)
        self.setCentralWidget(shell)
        outer = QVBoxLayout(shell); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
        self.win_titlebar = WindowTitleBar(self)
        outer.addWidget(self.win_titlebar)

        body = QWidget()
        lay = QHBoxLayout(body); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        lay.addWidget(self._build_side())
        lay.addWidget(self._build_main(), 1)
        outer.addWidget(body, 1)

        self._init_golden_demo(select_default=True)
        self._bg_workers = []
        try:
            from ..control.dispatcher import reconcile_on_startup

            self._startup_reconcile = reconcile_on_startup(
                self.workspace, golden_store=self.golden_store
            )
        except Exception:
            self._startup_reconcile = []
        self.select_view("chat")
        self._init_fs_watcher()
        self.refresh()
        self.appearance.register_window(self)

    def nativeEvent(self, event_type, message):
        from .titlebar import handle_win32_nchittest

        handled, result = handle_win32_nchittest(self, event_type, message)
        if handled:
            return True, result
        return super().nativeEvent(event_type, message)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and hasattr(self, "win_titlebar"):
            self.win_titlebar.sync_state()
            self.window_shell.setProperty("maximized", self.isMaximized())
            self.window_shell.style().unpolish(self.window_shell)
            self.window_shell.style().polish(self.window_shell)

    # ================================================================ 侧栏
    def _build_side(self) -> QFrame:
        from .workbench_style import IconRailButton
        side = QFrame(); side.setObjectName("side"); side.setFixedWidth(56)
        side.setProperty("appearanceFixedSize", [56, -1])
        v = QVBoxLayout(side); v.setContentsMargins(0, 0, 0, 10); v.setSpacing(2)

        brand = QFrame()
        bh = QHBoxLayout(brand); bh.setContentsMargins(11, 14, 8, 14); bh.setSpacing(7)
        mark = QLabel("EH"); mark.setObjectName("brandMark"); mark.setAlignment(Qt.AlignCenter)
        mark.setFixedSize(26, 26); mark.setProperty("appearanceFixedSize", [26, 26])
        bh.addWidget(mark)
        brand.setToolTip("EEG-Harness")
        v.addWidget(brand)

        self.nav_group = QButtonGroup(self); self.nav_group.setExclusive(True)
        self.nav_btns: dict[str, QPushButton] = {}
        for key, _label in VIEWS:
            b = IconRailButton()
            self.i18n.bind_text(b, NAV_SOURCES[key])  # i18n: dynamic (N_ table)
            b.setToolTip(b.text())
            b.setIcon(nav_icon(key))
            b.setIconSize(QSize(17, 17))
            b.setProperty("appearanceIconSize", [17, 17])
            b.setObjectName("nav"); b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.select_view(k))
            self.nav_group.addButton(b); self.nav_btns[key] = b
            v.addWidget(b)
        self.nav_btns["chat"].setChecked(True)
        v.addStretch(1)

        # Rail footer: 1-click Dark/Light toggle, theme cycle, and zoom button
        foot = QWidget()
        fv = QVBoxLayout(foot); fv.setContentsMargins(10, 6, 10, 2); fv.setSpacing(4)
        self.btn_mode_toggle = IconRailButton()
        self.btn_mode_toggle.setObjectName("railTool")
        self.btn_mode_toggle.setIconSize(QSize(15, 15))
        self.btn_mode_toggle.setProperty("appearanceIconSize", [15, 15])
        self.btn_mode_toggle.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_mode_toggle, "一键切换深色 / 浅色模式", prop="toolTip")
        self.btn_mode_toggle.clicked.connect(self._toggle_appearance_mode)
        fv.addWidget(self.btn_mode_toggle)

        sub_row = QVBoxLayout(); sub_row.setContentsMargins(0, 0, 0, 0); sub_row.setSpacing(4)
        self.btn_theme_cycle = IconRailButton()
        self.btn_theme_cycle.setObjectName("railZoom")
        self.btn_theme_cycle.setCursor(Qt.PointingHandCursor)
        self.btn_theme_cycle.setStyleSheet("padding: 4px 2px; font-size: 11px;")
        self.i18n.bind_text(self.btn_theme_cycle, "点击循环切换主题：暖纸 / 经典 / 石墨 / 海盐", prop="toolTip")
        self.btn_theme_cycle.clicked.connect(self._cycle_appearance_preset)
        sub_row.addWidget(self.btn_theme_cycle, 1)

        self.zoom_button = QPushButton()
        self.zoom_button.setObjectName("railZoom")
        self.zoom_button.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.zoom_button, "外观与页面缩放 · Ctrl + + / Ctrl + − / Ctrl + 0", prop="toolTip")
        self.zoom_button.clicked.connect(self.show_appearance)
        sub_row.addWidget(self.zoom_button)
        fv.addLayout(sub_row)
        v.addWidget(foot)
        return side

    def _toggle_appearance_mode(self) -> None:
        nxt = "light" if self.appearance.mode == "dark" else "dark"
        self.appearance.update(mode=nxt)

    def _cycle_appearance_preset(self) -> None:
        from .appearance_theme import PRESETS
        keys = list(PRESETS.keys())
        cur = self.appearance.config.preset
        nxt = keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else keys[0]
        self.appearance.update(preset=nxt)

    # ================================================================ 主区骨架
    def _build_worklist(self):
        from .worklist_page import WorklistPage
        self.worklist_page = WorklistPage(self)
        return self.worklist_page

    def _build_main(self) -> QWidget:
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)

        top = self.main_topbar = QFrame(); top.setObjectName("topbar"); top.setFixedHeight(48)
        top.setProperty("appearanceFixedSize", [-1, 48])
        tv = QHBoxLayout(top); tv.setContentsMargins(16, 0, 16, 0); tv.setSpacing(10)

        self.title_lbl = QLabel(); self.title_lbl.setObjectName("title")
        tv.addWidget(self.title_lbl)
        self.db_count = QLabel(objectName="hint")
        tv.addWidget(self.db_count)
        self.top_divider = QFrame(); self.top_divider.setObjectName("topDivider")
        self.top_divider.setFixedSize(1, 16)
        tv.addWidget(self.top_divider)
        self.state_chip = QLabel(); self.state_chip.setObjectName("chipIdle")
        self.state_chip.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        tv.addWidget(self.state_chip, 0, Qt.AlignVCenter)
        tv.addStretch(1)

        # Chat topbar actions (matches shell-v2 topbar)
        self.chat_top_actions = QWidget()
        ca = QHBoxLayout(self.chat_top_actions); ca.setContentsMargins(0, 0, 0, 0); ca.setSpacing(6)
        self.btn_toggle_sessions = QPushButton()
        self.btn_toggle_sessions.setObjectName("ghost")
        self.btn_toggle_sessions.setCheckable(True)
        self.btn_toggle_sessions.setChecked(True)
        self.btn_toggle_sessions.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_toggle_sessions, "会话")
        self.i18n.bind_text(self.btn_toggle_sessions, "收起 / 展开左侧会话栏", prop="toolTip")
        self.btn_toggle_sessions.clicked.connect(self._toggle_chat_sidebar)
        ca.addWidget(self.btn_toggle_sessions)

        self.btn_detail = QPushButton()
        self.btn_detail.setObjectName("ghost")
        self.btn_detail.setCheckable(True)
        self.btn_detail.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_detail, "详情 · 追溯")
        self.i18n.bind_text(self.btn_detail, "展开右侧产物与追溯抽屉", prop="toolTip")
        self.btn_detail.clicked.connect(self._toggle_chat_right)
        ca.addWidget(self.btn_detail)

        self.btn_chat_review = QPushButton()
        self.btn_chat_review.setObjectName("soft")
        self.btn_chat_review.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_chat_review, "打开当前会话待审的人工复核弹窗", prop="toolTip")
        self.btn_chat_review.clicked.connect(self._open_chat_review)
        ca.addWidget(self.btn_chat_review)

        self.btn_chat_workbench = QPushButton()
        self.btn_chat_workbench.setObjectName("soft")
        self.btn_chat_workbench.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_chat_workbench, "工作台精看")
        self.i18n.bind_text(self.btn_chat_workbench, "切至工作台专业交互画布", prop="toolTip")
        self.btn_chat_workbench.clicked.connect(self.open_chat_workbench)
        ca.addWidget(self.btn_chat_workbench)
        tv.addWidget(self.chat_top_actions)

        self.btn_lang_toggle = QPushButton("中 / EN")
        self.btn_lang_toggle.setObjectName("ghost")
        self.btn_lang_toggle.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_lang_toggle, "切换界面语言（简体中文 / English）", prop="toolTip")
        self.btn_lang_toggle.clicked.connect(self._toggle_language)
        tv.addWidget(self.btn_lang_toggle)

        self.btn_delivery_center = QPushButton()
        self.btn_delivery_center.setObjectName("soft")
        self.btn_delivery_center.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.btn_delivery_center, "打开独立的交付与导出中心（管理交付篮与 6 类导出）", prop="toolTip")
        self.btn_delivery_center.clicked.connect(lambda: self.open_delivery_center(0))
        tv.addWidget(self.btn_delivery_center)

        self.back = QPushButton(); self.back.setObjectName("ghost")
        self.i18n.bind_text(self.back, "返回")
        self.back.setCursor(Qt.PointingHandCursor)
        self.back.clicked.connect(lambda: self.select_view(self._return_view))
        tv.addWidget(self.back)
        self.btn_refresh = QPushButton(); self.btn_refresh.setObjectName("ghost")
        self.i18n.bind_text(self.btn_refresh, "刷新")
        self.btn_refresh.setCursor(Qt.PointingHandCursor)
        self.btn_refresh.clicked.connect(self.refresh)
        tv.addWidget(self.btn_refresh)
        self.chat_primary = QPushButton(); self.chat_primary.setObjectName("primary")
        self.chat_primary.clicked.connect(lambda: self._wb_next_clicked() if self.snap else None)
        tv.addWidget(self.chat_primary)
        self.wb_action_host = QWidget()
        actions = QHBoxLayout(self.wb_action_host); actions.setContentsMargins(0, 0, 0, 0); actions.setSpacing(6)
        self.wb_cancel_btn = QPushButton()
        self.wb_cancel_btn.setObjectName("soft")
        self.wb_cancel_btn.setCursor(Qt.PointingHandCursor)
        self.i18n.bind_text(self.wb_cancel_btn, "中止当前计算")
        self.wb_cancel_btn.clicked.connect(self.stop_run)
        self.wb_cancel_btn.hide()
        actions.addWidget(self.wb_cancel_btn)
        self.wb_next = QPushButton(); self.wb_next.setObjectName("primary")
        self.wb_next.setCursor(Qt.PointingHandCursor)
        self.wb_next.clicked.connect(self.workbench_execute); actions.addWidget(self.wb_next)
        tv.addWidget(self.wb_action_host)
        v.addWidget(top)

        self._topbar_layout = tv
        self.stack = QStackedWidget()
        builders = {
            "chat": self._build_chat_view,
            "workbench": self._build_workbench,
            "settings": self._build_settings_view,
            "database": self._build_worklist,
            "plan": self._build_plan_view,
            "review": self._build_review_view,
            "results": self._build_results_view,
            "report": self._build_report_view,
            "spec": self._build_spec_view,
        }
        for key in STACK_VIEWS:
            self.stack.addWidget(builders[key]())
        tv.addWidget(self.worklist_page.header)
        v.addWidget(self.stack, 1)
        self.statusBar().setMaximumHeight(22)
        self.statusBar().showMessage(tr("就绪"), 2000)
        connect_appearance(self, self.appearance, self._update_zoom_label)
        self._update_zoom_label()
        self.i18n.bind_refresh(self, self._update_zoom_label)
        self.i18n.bind_refresh(self, self._retranslate)
        return w

    def _update_zoom_label(self) -> None:
        from .appearance_theme import PRESET_SHORT
        self.zoom_button.setText(f"{self.appearance.config.zoom}%")
        if hasattr(self, "btn_theme_cycle"):
            self.btn_theme_cycle.setText(
                tr(PRESET_SHORT.get(self.appearance.config.preset, "暖纸"))  # i18n: dynamic (N_ table)
            )
        if hasattr(self, "btn_mode_toggle"):
            is_dark = self.appearance.mode == "dark"
            self.btn_mode_toggle.setIcon(nav_icon("sun" if is_dark else "moon"))
            self.btn_mode_toggle.setText(tr("切至浅色") if is_dark else tr("切至深色"))
        if hasattr(self, "btn_lang_toggle"):
            self.btn_lang_toggle.setText("EN / 中" if get_lang() == "en" else "中 / EN")
        if hasattr(self, "win_titlebar"):
            self.win_titlebar.sync_theme(self.appearance.tokens)

    def _toggle_language(self) -> None:
        target = "en" if get_lang() != "en" else "zh-CN"
        self.appearance.update(lang=target)

    def _is_golden_session(self, session_id: str | None = None) -> bool:
        sid = self.cur_session if session_id is None else session_id
        return bool(self.golden_demo and sid and sid == self.golden_session_id)

    def user_home_root(self) -> Path:
        return self.store.root

    def _store_for(self, job_id: str | None = None) -> JobStore:
        if job_id:
            if (
                self._golden_context_active
                and self.golden_store is not None
                and self.golden_store.exists(job_id)
            ):
                return self.golden_store
            if self.store.exists(job_id):
                return self.store
            if self.golden_store is not None and self.golden_store.exists(job_id):
                return self.golden_store
        if (
            self._golden_context_active
            and not self._independent_preview()
            and self.golden_store is not None
        ):
            return self.golden_store
        return self.store

    def current_basket_owner(self):
        from ..application.delivery_basket import BasketOwner
        if self._golden_context_active and self.golden_demo and not self._independent_preview():
            branch = self.golden_pane.branch.currentData() or "mean"
            cohort = self.golden_demo["cohort_id"]
            if self.golden_member:
                return BasketOwner("golden_member", f"{cohort}:{self.golden_member}", branch)
            return BasketOwner("golden_cohort", cohort, branch)
        version = ""
        if self.cur and self.snap:
            version = (self.snap.get("plan") or {}).get("plan_hash", "")[:12]
        return BasketOwner("job", self.cur or "", version)

    def _update_delivery_badge(self) -> None:
        if not hasattr(self, "btn_delivery_center"):
            return
        from ..application.delivery_basket import enabled_items, load_basket
        owner = self.current_basket_owner()
        independent = self._independent_preview()
        if independent or (owner.kind == "job" and not owner.owner_id):
            count = 0
        else:
            count = len(enabled_items(load_basket(owner, home=self.user_home_root(), store=self._store_for(self.cur))))
        if self.cur_session and not independent and not self._is_golden_session():
            state = self.workspace.sessions.get(self.cur_session)["draft"].get("runtime_state", {})
            count += sum(item.get("status") == "fresh" and bool(item.get("outputs"))
                         for item in state.get("deliverables", {}).values())
        self.btn_delivery_center.setText(tr("交付与导出中心 ({n})", n=count))

    def open_delivery_center(self, initial_tab: int = 0) -> None:
        from .delivery_dialog import DeliveryCenterDialog
        dialog = getattr(self, "_delivery_dialog", None)
        if dialog is not None:
            try:
                dialog.select_channel(initial_tab)
                dialog.refresh()
                dialog.raise_()
                dialog.activateWindow()
                return
            except RuntimeError:
                self._delivery_dialog = None
        dialog = DeliveryCenterDialog(self, initial_tab=initial_tab, parent=self)
        self._delivery_dialog = dialog
        dialog.finished.connect(lambda *_: setattr(self, "_delivery_dialog", None))
        dialog.open()

    def _init_golden_demo(self, *, select_default: bool = True) -> None:
        from ..application.erp_core_demo import discover_golden_demo
        saved = self.settings.value("goldenDemo/directory", "", type=str)
        root, demo, tier = discover_golden_demo(saved or None, local_store_root=self.store.root)
        if root is None or demo is None:
            return
        self.golden_root = root
        self.golden_demo = demo
        self.golden_tier = tier
        self.golden_store = JobStore(root)
        self.golden_member = None
        if select_default:
            self.cur_session = self.golden_session_id
            self._golden_context_active = True
            self.cur = None
            self.wb_phase = 4
            self.golden_dimension = 0

    def select_golden_session(self) -> None:
        if not self.golden_demo:
            self._init_golden_demo(select_default=False)
        if not self.golden_demo:
            return
        if self.cur_session != self.golden_session_id or not self._golden_context_active:
            self._remember_workbench_view()
        self.cur_session = self.golden_session_id
        self._golden_context_active = True
        self.golden_member = None
        self.cur = None
        self.viewing_target = None
        self._active_target_spec = None
        self._workbench_sources = None
        self.select_view("chat")
        self.refresh()

    def select_normal_session(self, session_id: str) -> None:
        idx = next((i for i, s in enumerate(self.sessions) if s["session_id"] == session_id), -1)
        if idx < 0:
            self.sessions = self.workspace.sessions.list()
            idx = next((i for i, s in enumerate(self.sessions) if s["session_id"] == session_id), -1)
        if idx >= 0:
            self._golden_context_active = False
            self.golden_member = None
            self._workbench_sources = None
            self._on_session_row(idx)

    def open_golden_member_workbench(self, subject: str | None, *, channel: str = "Pz", branch: str = "mean") -> None:
        if not self.golden_demo:
            return
        self._golden_context_active = True
        self.cur_session = self.golden_session_id
        self.wb_phase = 4
        self.golden_dimension = 0
        self.golden_pane.set_branch_and_channel(
            branch=branch, channel=channel, subject=subject, root_dir=self.golden_root
        )
        self.select_view("workbench")
        self._show_golden_member(subject)

    def add_golden_home_asset(self, *, channel: str = "Pz", branch: str = "mean") -> None:
        if not self.golden_demo:
            return
        from ..application.delivery_basket import BasketOwner, add_basket_item
        owner = BasketOwner("golden_cohort", self.golden_demo["cohort_id"], branch)
        entry = {
            "artifact_id": f"golden-erp:cohort:{channel}:{branch}",
            "kind": "erp",
            "view_type": "golden_erp",
            "view_params": {"channel": channel, "branch": branch, "scope": "cohort"},
            "title": tr("整批总览 · {channel} · 组水平 ERP", channel=channel),
            "chapter": "分析图件",
        }
        items, changed = add_basket_item(owner, entry, home=self.user_home_root())
        self._update_delivery_badge()
        self.statusBar().showMessage(
            tr("已加入交付篮：{title}（共 {n} 项）", title=entry["title"], n=len(items)),
            4000,
        )

    def _toggle_chat_sidebar(self) -> None:
        if hasattr(self, "chat_sidebar"):
            show = self.chat_sidebar.isHidden()
            self.chat_sidebar.setVisible(show)
            self.btn_toggle_sessions.setChecked(show)

    def _focus_stats_review(self, job_id=None):
        key = f"cohort_review:{self.cur_session}:stats_decisions"
        widget = self._chat_widgets.get(key)
        if widget is None or not widget.reveal_job(job_id):
            return False
        self.chat_scroll.ensureWidgetVisible(widget)
        return True

    def _open_chat_review(self) -> None:
        if self._independent_preview() or self._is_golden_session():
            return
        if self.cur_session:
            session = self.workspace.sessions.get(self.cur_session)
            for card in session.get("pending_cards", []):
                if card.get("gate") == "cohort_stats_confirm" and card["status"] == "pending":
                    widget = self._chat_widgets.get(f"decision:{card['card_id']}:pending")
                    if widget:
                        widget.expand_stats()
                        self.chat_scroll.ensureWidgetVisible(widget)
                        return
        if self._focus_stats_review(self.cur) or self._focus_stats_review():
            return
        session = self.workspace.sessions.get(self.cur_session) if self.cur_session else None
        pending_modal = []
        other_pending = None
        for r in (session or {}).get("runs") or []:
            jid = r["job_id"]
            if not self.store.exists(jid):
                continue
            snap = self.store.snapshot(jid)
            if snap["job"]["state"] != "awaiting_review":
                continue
            p = next((rv for rv in snap.get("reviews") or [] if rv["decision"] == "pending"), None)
            if not p:
                continue
            if p["gate"] in {"review_ica", "review_autoreject"}:
                pending_modal.append(jid)
            elif other_pending is None:
                other_pending = jid
        if pending_modal:
            self._review_jobs(pending_modal)
        elif other_pending and self._activate_chat_owner(other_pending):
            self._wb_next_clicked()
        elif self.snap:
            self._wb_next_clicked()

    def open_study_statistics(self) -> None:
        from .study_dialog import StudyDialog

        request = self.chat_input.toPlainText().strip() if hasattr(self, "chat_input") else ""
        StudyDialog(self, self.cur, request).exec()

    def open_workbench_dl(self, job_ids=None):
        from .study_dialog import StudyDialog

        dialog = StudyDialog(self, self.cur, job_ids=job_ids)
        index = dialog.feature_actions.findData("export_dl")
        if index >= 0:
            dialog.feature_actions.setCurrentIndex(index)
        dialog.exec()

    def workbench_channel(self):
        for host in (self.feature_host, self.wb_canvas_host):
            panel = host.itemAt(0).widget() if host.count() else None
            for control in (getattr(panel, "channel", None), getattr(panel, "controls", {}).get("channel")):
                if isinstance(control, QComboBox) and isinstance(control.currentData(), str):
                    return control.currentData()
        return None

    def bind_workbench_action(self, action, params):
        from ..agent.intent import Intent, compile_intent
        from ..control.dispatcher import bind_record_action

        owner = None if self._independent_preview() else self.cur
        store = self._store_for(owner)
        if owner and self.cur_session and action in {"epoch_image", "alpha_wpli"}:
            view_params = {"channel": params.get("channel") or self.workbench_channel() or "Pz"}
            if action == "alpha_wpli" and params.get("display_mode"):
                view_params["display_mode"] = params["display_mode"]
            compiled = compile_intent(
                Intent(action_id=action, target_ref="active", view_params=view_params, origin="ui"),
                workspace=self.workspace,
                session_id=self.cur_session,
                job_id=owner,
                target_store=store,
                golden_store=self.golden_store,
            )
            return compiled["binding"]
        return bind_record_action(store, owner, action, params)

    def propose_workbench_action(self, action):
        params = {}
        if action == "epoch_image":
            channel = self.workbench_channel()
            if self.cur and not self._independent_preview():
                from ..control.context import project
                channels = list(project(self._store_for(self.cur), self.cur)[3].values())
                if channels:
                    default = channel if channel in channels else next((name for name in channels if name.casefold() == "pz"), channels[0])
                    channel, ok = QInputDialog.getItem(self, tr("单导联试次热图"), tr("导联"), channels, channels.index(default), False)
                    if not ok:
                        return
            params = {"channel": channel or ""}
        try:
            binding = self.bind_workbench_action(action, params)
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, tr("查看器"), str(exc))
            return
        if action == "alpha_wpli" and QMessageBox.question(self, tr("追加 Alpha wPLI"),
                tr("从 {job} 的已确认分段追加计算 Alpha wPLI？", job=binding["job_id"])) != QMessageBox.Yes:
            return
        self.execute_workbench_action(binding)

    def dispatch_background_proposal(self, sid: str, mid: str, derived_job_id: str) -> None:
        """Run confirmed derivative in background and deliver back to origin sid without flipping UI."""
        from .study_dialog import _Worker
        from ..control.dispatcher import deliver_proposal_card, mark_proposal_state
        from ..core.addressing import make_target_spec, make_view_spec

        def _work():
            sess = self.workspace.sessions.get(sid)
            msg = next((m for m in sess["messages"] if m["message_id"] == mid), {})
            prop = msg.get("proposal") or {}
            prop_id = prop.get("proposal_id") or ""
            job = self.runner.run(derived_job_id)
            if job.get("state") == JobState.COMPLETED:
                man = self.store.load_manifest(derived_job_id).to_dict()
                arts = [a for a in man.get("artifacts", []) if not (a.get("meta") or {}).get("superseded")]
                pref = next((a for a in reversed(arts) if a.get("kind") in {"evoked", "feature"}), None)
                if pref is None:
                    pref = next((a for a in reversed(arts) if a.get("kind") == "figure"), None)
                if pref and prop_id:
                    base_view = prop.get("view_spec") or make_view_spec(channel="Pz")
                    spec = make_target_spec(
                        source_kind="workspace",
                        store_root=str(self.store.root.resolve()),
                        job_id=derived_job_id,
                        artifact_id=pref["artifact_id"],
                        sha256=pref.get("sha256", ""),
                        path=pref["path"],
                        object_kind=pref["kind"],
                        subject_id=prop.get("origin_subject_id") or "",
                        session_id=sid,
                        view_spec=base_view,
                    )
                    mark_proposal_state(self.store, prop_id, "awaiting_artifact", target_spec=spec)
                    deliver_proposal_card(
                        self.workspace,
                        prop_id,
                        tr("已完成衍生版本 {job}，结果卡片已投递。", job=derived_job_id),
                        spec,
                        golden_store=self.golden_store,
                    )
                    return {"sid": sid, "job_id": derived_job_id, "state": "completed", "spec": spec}
            if prop_id:
                mark_proposal_state(self.store, prop_id, str(job.get("state") or "awaiting_review"))
            return {"sid": sid, "job_id": derived_job_id, "state": str(job.get("state") or "")}

        worker = _Worker(self, _work)
        self._bg_workers.append(worker)

        def _done(res):
            if worker in self._bg_workers:
                self._bg_workers.remove(worker)
            # Only refresh if still viewing the origin session; never pull focus away from S04!
            if isinstance(res, dict) and self.cur_session == res.get("sid"):
                self._refresh_chat()
            elif isinstance(res, dict) and res.get("state") == "completed":
                self.statusBar().showMessage(tr("后台结果已投递回原会话"), 5000)

        def _fail(err):
            if worker in self._bg_workers:
                self._bg_workers.remove(worker)
            self.statusBar().showMessage(tr("后台执行异常"), 5000)

        worker.result.connect(_done)
        worker.failed.connect(_fail)
        worker.start()

    def execute_workbench_action(self, binding):
        from ..control.dispatcher import checked_record_action
        from ..core.addressing import resolve_store_for_spec

        owner = binding["job_id"]
        target_store = resolve_store_for_spec(binding, self.store, self.golden_store)
        origin_sid = binding.get("origin_session_id") or ""
        try:
            path = checked_record_action(target_store, binding)
            if binding["action"] == "epoch_image":
                if not origin_sid or self.cur_session == origin_sid:
                    self._activate_chat_owner(owner)
                if self.open_path_viewer(str(path), embed=True):
                    panel = self.wb_canvas_host.itemAt(0).widget()
                    if isinstance(panel, EpochsViewer):
                        panel.open_trial_image(binding["params"]["channel"])
                return
            self.compute_workbench_feature("connectivity", binding)
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, tr("查看器"), str(exc))

    def compute_workbench_feature(self, kind, binding=None):
        if (self._independent_preview() and not binding) or self.worker or (getattr(self, "feature_worker", None) and self.feature_worker.isRunning()):
            return
        from ..core.addressing import resolve_store_for_spec

        owner = binding["job_id"] if binding else self.cur
        target_store = resolve_store_for_spec(binding, self.store, self.golden_store) if binding else self._store_for(owner)
        ep = target_store.active_path(owner, "epochs") if owner else None
        if not ep:
            return
        from .study_dialog import _Worker

        self.wb_feature_action.setEnabled(False)
        self.feature_worker = _Worker(self, lambda: self._save_workbench_feature(owner, kind, ep, binding))
        self.feature_worker.result.connect(lambda path: self._workbench_feature_complete(owner, path, binding))
        self.feature_worker.failed.connect(lambda error: QMessageBox.warning(self, tr("四维分析产物"), error))
        self.feature_worker.finished.connect(lambda: self.wb_feature_action.setEnabled(not self._independent_preview()))
        self.feature_worker.start()

    def _save_workbench_feature(self, owner, kind, ep, binding=None):
        import importlib
        import mne
        from ..control.dispatcher import checked_record_action, compute_cache_key
        from ..core.addressing import resolve_store_for_spec
        from ..core.objects import Artifact, sha256_file
        from ..core.study import StudyStore
        from ..measures.erp import gfp_feature

        target_store = resolve_store_for_spec(binding, self.store, self.golden_store) if binding else self._store_for(owner)
        compute_key = None
        if binding:
            checked_record_action(target_store, binding)
            compute_key = compute_cache_key(
                binding.get("action") or kind,
                binding.get("refs") or {},
                binding.get("compute_params") or binding.get("params") or {},
            )
            cached = next(
                (
                    row
                    for row in target_store.load_manifest(owner).artifacts
                    if row.meta.get("record_compute_key") == compute_key
                    or row.meta.get("record_action_hash") == compute_key
                ),
                None,
            )
            if cached:
                path = target_store.job_dir(owner) / "work" / cached.path
                if path.is_file() and sha256_file(path) == cached.sha256:
                    return path
        aid = target_store.active_id(owner, "epochs")
        manifest = target_store.load_manifest(owner)
        parent = manifest.get(aid)
        if not parent or sha256_file(ep) != parent.sha256:
            raise ValueError(tr("Epochs 文件校验失败"))
        epochs = mne.read_epochs(ep, preload=True, verbose="ERROR")
        cfg = target_store.load_config(owner) or {}
        profile = cfg.get("identity") or {}
        acquisition = cfg.get("record_evidence") or {}
        member = {"job_id": owner, "epochs_artifact_id": aid, "epochs_sha256": parent.sha256,
                  "epochs_files": StudyStore(target_store)._epoch_files(Path(ep)),
                  "record_id": acquisition.get("record_id") or owner, "subject_id": profile.get("subject_id"),
                  "group": profile.get("group"), "session_id": profile.get("session_id")}
        sfreq = epochs.info["sfreq"]
        bands = {label: [lo, hi] for label, lo, hi in (("δ", 1, 4), ("θ", 4, 8), ("α", 8, 13), ("β", 13, 30), ("γ", 30, 45))
                 if sfreq / 2 >= hi and (hi - lo) * len(epochs.times) / sfreq >= 1}
        if binding and binding["action"] == "alpha_wpli":
            bands = {"alpha": [8, 13]}
        if kind == "dual_gfp":
            result = gfp_feature(epochs, member)
        else:
            target = importlib.import_module(f"eeg_harness.measures.{kind}")
            if kind == "tfr":
                values = [hz for hz in (4, 6, 8, 10, 12, 15, 20, 26, 32, 40) if hz < sfreq / 2]
                duration = len(epochs.times) / sfreq
                frequencies = [hz for hz in values if 3 / hz < duration]
                params = {"freqs": frequencies, "n_cycles": 3}
            else:
                params = {"bands": bands}
                channels = set(epochs.ch_names) - set(epochs.info["bads"])
                if kind == "spectral" and {"θ", "β"} <= set(bands):
                    params["ratios"] = {"TBR": ("θ", "β")}
                if kind == "spectral" and {"F3", "F4"} <= channels:
                    params["asymmetry"] = {"FAA": ("F3", "F4")}
            result = target.feature(epochs, member, **params)
        if aid != target_store.active_id(owner, "epochs"):
            raise ValueError(tr("Epochs 已换版，请重新提取特征。"))
        work = target_store.job_dir(owner) / "work"
        digest = result.save(work / "features")
        relative = f"features/{digest}/tensor.npz"
        manifest = target_store.load_manifest(owner)
        if not any(row.path == relative for row in manifest.artifacts):
            meta = {"feature_kind": kind}
            if compute_key:
                meta["record_compute_key"] = compute_key
                meta["record_action_hash"] = compute_key
            manifest.add(Artifact(f"FT-{digest}", "feature", relative, sha256_file(work / relative), kind, [aid], meta))
            target_store.save_manifest(manifest)
        return work / relative

    def _workbench_feature_complete(self, owner, path, binding=None):
        from ..core.addressing import make_target_spec, make_view_spec, resolve_store_for_spec
        from ..core.objects import object_hash, sha256_file

        target_store = resolve_store_for_spec(binding, self.store, self.golden_store) if binding else self._store_for(owner)
        origin_sid = (binding or {}).get("origin_session_id") or ""
        if origin_sid and any(s["session_id"] == origin_sid for s in self.workspace.sessions.list()):
            try:
                man = target_store.load_manifest(owner)
                rel = str(Path(path).resolve().relative_to((target_store.job_dir(owner) / "work").resolve())).replace("\\", "/")
                art = next((a for a in man.artifacts if a.path == rel), None)
                view_spec = (binding or {}).get("view_spec") or make_view_spec(
                    view_type="connectivity",
                    method="wpli" if (binding or {}).get("action") == "alpha_wpli" else "",
                    band="alpha" if (binding or {}).get("action") == "alpha_wpli" else "",
                )
                spec = make_target_spec(
                    source_kind="golden" if target_store is self.golden_store else "workspace",
                    store_root=str(target_store.root.resolve()),
                    job_id=owner,
                    artifact_id=art.artifact_id if art else "",
                    sha256=sha256_file(path),
                    path=rel,
                    object_kind="feature",
                    session_id=origin_sid,
                    view_spec=view_spec,
                )
                dkey = (binding or {}).get("delivery_key") or ("DLV-" + object_hash([origin_sid, owner, (binding or {}).get("action"), view_spec])[:16])
                self.workspace.sessions.upsert_delivery_card(
                    origin_sid,
                    {
                        "delivery_key": dkey,
                        "role": "agent",
                        "kind": "action_delivery",
                        "text": tr("已完成 {action} 分析并附结果视图。", action=(binding or {}).get("action") or "feature"),
                        "target_spec": spec,
                    },
                )
                if self.cur_session == origin_sid:
                    self._refresh_chat()
            except Exception:
                pass
        if self.cur != owner:
            return
        self.load_snapshot()
        if self.open_path_viewer(str(path), embed=True):
            panel = self.feature_host.itemAt(0).widget()
            if binding and binding.get("view_spec") and hasattr(panel, "apply_view_spec"):
                panel.apply_view_spec(binding["view_spec"])
            elif binding and binding.get("action") == "alpha_wpli":
                method = getattr(panel, "controls", {}).get("method")
                if method is not None:
                    method.setCurrentIndex(method.findData("wpli"))

    def show_appearance(self) -> None:
        self.select_view("settings")
        self.settings_tabs.setCurrentWidget(self.appearance_panel)

    # ================================================================ 工作台
    def _build_workbench(self) -> QWidget:
        outer = QVBoxLayout(); outer.setContentsMargins(12, 10, 12, 8); outer.setSpacing(8)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(4)
        toolbar.setContentsMargins(5, 3, 5, 3)
        guide = QFrame(objectName="stepGuide")
        guide.setLayout(toolbar)
        self.wb_phase = 0
        self._wb_phase_sources = {}
        self._wb_view_states = {}
        self._wb_panel_key = None
        def menu_button(title):
            button = QPushButton(title, guide)
            self.i18n.bind_text(button, title)  # i18n: dynamic
            menu = QMenu(button)
            button.setMenu(menu)
            return menu

        import_btn = QPushButton("+", guide)
        import_btn.setFixedWidth(34)
        files = QMenu(import_btn)
        import_btn.setMenu(files)
        self.i18n.bind_action(files.addAction("打开文件…", self.workbench_open_file), "打开文件…")
        self.i18n.bind_action(files.addAction("打开目录…", self.workbench_open_dir), "打开目录…")
        self.i18n.bind_action(files.addAction("最近记录", self.workbench_recent), "最近记录")
        process = menu_button(N_("10 步精修"))
        toolbar.addWidget(process.parentWidget())
        self.wb_process = process.parentWidget()
        self.i18n.bind_action(process.addAction("选择配置…", self.workbench_config), "选择配置…")
        quick = ((N_("入场与预处理"), "phase_0"), (N_("ICA 复核"), "phase_1"),
                 (N_("分段与试次质控"), "phase_2"), (N_("连续波形核查"), "phase_3"),
                 (N_("五维特征与统计"), "phase_4"), (N_("输出"), "output"))
        detailed = ((N_("入场体检"), "phase_0"), (N_("选择数据与剔除辅助导联"), "input_review"),
                    (N_("带通滤波"), "presets"), (N_("降采样"), "presets"), (N_("重参考"), "presets"),
                    (N_("ICA 分解"), "phase_1"), (N_("分段"), "phase_2"),
                    (N_("插值与试次复核"), "phase_2"), (N_("连续波形核查"), "phase_3"),
                    (N_("五维特征与统计"), "phase_4"))
        mode = self.wb_step_mode = QComboBox()
        self.i18n.bind_combo(mode, ((6, N_("简明 6 步")), (10, N_("标准 10 步"))))
        mode.setParent(guide)
        mode.hide()
        mode.setCurrentIndex(mode.findData(10))
        action_groups = []
        for group in (quick, detailed):
            actions = []
            for label, key in group:
                action = process.addAction(label, lambda checked=False, k=key: self.workbench_step(k))
                self.i18n.bind_action(action, label)  # i18n: dynamic
                actions.append(action)
            action_groups.append(actions)
        def show_steps(standard):
            for enabled, actions in zip((not standard, standard), action_groups):
                for action in actions:
                    action.setVisible(enabled)
        self.wb_progress = QLabel()
        self.wb_progress.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.wb_progress.setParent(guide)
        self.wb_progress.hide()
        self.wb_phase_buttons = []
        from .artifact_rows import PHASE_LABELS
        phase_strip = QWidget()
        phase_strip.setObjectName("phaseStripInner")
        steps_layout = QHBoxLayout(phase_strip); steps_layout.setContentsMargins(0, 0, 0, 0); steps_layout.setSpacing(3)
        phase_buttons = [self.i18n.bind_text(QPushButton(), "入场与预处理", ctx="phase_strip"),
                         self.i18n.bind_text(QPushButton(), "ICA 复核", ctx="phase_strip"),
                         self.i18n.bind_text(QPushButton(), "分段质控", ctx="phase_strip"),
                         self.i18n.bind_text(QPushButton(), "连续波形", ctx="phase_strip"),
                         self.i18n.bind_text(QPushButton(), "特征与统计", ctx="phase_strip")]
        for index, (phase_button, full) in enumerate(zip(phase_buttons, PHASE_LABELS)):
            phase_button.setObjectName("phasePill")
            phase_button.setCheckable(True)
            phase_button.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
            phase_button.setStyleSheet("padding: 4px 8px;")
            phase_button.setMinimumWidth(phase_button.sizeHint().width())
            self.i18n.bind_text(phase_button, full, prop="toolTip")  # i18n: dynamic
            phase_button.clicked.connect(lambda checked=False, phase=index: self.show_workbench_phase(phase))
            steps_layout.addWidget(phase_button)
            self.wb_phase_buttons.append(phase_button)
        # Keep pill labels intact on narrow (1280 DIP) viewports: scroll horizontally instead of clipping text.
        phase_scroll = QScrollArea()
        phase_scroll.setObjectName("phaseStripScroll")
        phase_scroll.setWidget(phase_strip)
        phase_scroll.setWidgetResizable(False)
        phase_scroll.setFrameShape(QFrame.NoFrame)
        phase_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        phase_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        _pill_h = max((b.sizeHint().height() for b in phase_buttons), default=0)
        phase_scroll.setFixedHeight(max(_pill_h, 26) + 12)
        phase_scroll.setStyleSheet("QScrollArea#phaseStripScroll { background: transparent; border: 0; }")
        toolbar.addWidget(phase_scroll, 1)
        def switch_guide():
            show_steps(mode.currentData() == 10)
            self._refresh_step_guide()
        mode.currentIndexChanged.connect(switch_guide)
        show_steps(True)
        presets = process.addAction("", self.open_preset_library)
        self.i18n.bind_action(presets, "定位与预处理模板")
        from .protocol_dialog import save_protocol
        self.i18n.bind_action(process.addAction("", lambda: save_protocol(self)), "把这次分析存为我的流程")
        self.i18n.bind_action(process.addAction("宽表统计", self.configure_wide_stats), "宽表统计")
        self.i18n.bind_action(process.addAction("研究统计…", self.open_study_statistics), "研究统计…")
        comparisons = process.addMenu("")
        self.i18n.bind_action(comparisons.menuAction(), "派生对照版本")
        for source, pair in ((N_("双侧乳突 M1 / M2"), ["M1", "M2"]),
                             (N_("双侧乳突 TP9 / TP10"), ["TP9", "TP10"])):
            patch = {"reference": "linked_mastoids", "reference_channels": pair, "reference_stage": "post_ica"}
            action = comparisons.addAction("", lambda checked=False, p=patch: self.fork_processing(p))
            self.i18n.bind_action(action, source)  # i18n: dynamic
        for low, high in ((.1, 30), (1, 40)):
            patch = {"filter": {"l_freq": low, "h_freq": high}}
            comparisons.addAction(f"{low:g}–{high:g} Hz", lambda checked=False, p=patch: self.fork_processing(p))
        process.addSeparator()
        self.wb_retry = process.addAction("", self.workbench_retry)
        self.i18n.bind_action(self.wb_retry, "重试当前记录")
        self.wb_stop = process.addAction("", self.stop_run)
        self.i18n.bind_action(self.wb_stop, "停止执行")
        self.wb_polarity = QPushButton("+µV ↑")
        self.wb_polarity.setCheckable(True)
        self.wb_polarity.toggled.connect(self._apply_workbench_polarity)
        self.wb_run_selector = QComboBox()
        self.i18n.bind_text(self.wb_run_selector, "切换当前执行记录", prop="toolTip")
        self.wb_run_selector.setMinimumWidth(110)
        self.wb_run_selector.setMaximumWidth(220)
        self.wb_run_selector.currentIndexChanged.connect(self._on_wb_run_selected)
        self._topbar_layout.insertWidget(5, self.wb_run_selector)
        self.golden_context = QLabel(objectName="ctxChip")
        self.golden_context.hide()
        self._topbar_layout.insertWidget(6, self.golden_context)
        self.wb_return = self._i18n_button(N_("01 对话与队列"))
        self.wb_return.setObjectName("ghost")
        self.wb_return.clicked.connect(self._return_to_chat_review)
        self._topbar_layout.insertWidget(7, self.wb_return)
        self.wb_trace = self._i18n_button(N_("运行追溯"))
        self.wb_trace.setObjectName("ghost")
        self.wb_trace.setCheckable(True)
        self.wb_trace.toggled.connect(self._toggle_workbench_trace)
        self._topbar_layout.insertWidget(8, self.wb_trace)
        self.wb_conversation_toggle = self._i18n_button(N_("对话"))
        self.wb_conversation_toggle.setCheckable(True)
        self.wb_conversation_toggle.toggled.connect(self._toggle_workbench_conversation)
        self._topbar_layout.insertWidget(9, self.wb_conversation_toggle)
        self._wb_right_user_pinned: bool | None = None
        self._wb_golden_feature_states: dict = {}
        self._gallery_return_ctx: dict | None = None
        self.wb_right_toggle = self._i18n_button(N_("参数栏"))
        self.wb_right_toggle.setObjectName("ghost")
        self.wb_right_toggle.setCheckable(True)
        self.wb_right_toggle.clicked.connect(self._on_right_toggle_clicked)
        self._topbar_layout.insertWidget(10, self.wb_right_toggle)
        self.wb_max = QPushButton(tr("专注画布"))
        self.wb_max.setObjectName("ghost")
        self.wb_max.clicked.connect(self.toggle_workbench_canvas)
        self._topbar_layout.insertWidget(11, self.wb_max)
        self.preview_banner = QFrame()
        self.preview_banner.setObjectName("previewBanner")
        strip = QHBoxLayout(self.preview_banner)
        strip.setContentsMargins(12, 6, 12, 6)
        strip.setSpacing(8)
        preview_tag = QLabel("", objectName="previewTag")
        self.i18n.bind_text(preview_tag, "独立查看")
        strip.addWidget(preview_tag)
        self.preview_title = QLabel()
        strip.addWidget(self.preview_title, 1)
        act = QPushButton()
        self.i18n.bind_text(act, "以此文件发起操作")
        act.setObjectName("soft")
        act.setCursor(Qt.PointingHandCursor)
        act.clicked.connect(self._use_preview)
        strip.addWidget(act)
        self.preview_banner.hide()
        outer.addWidget(self.preview_banner)
        self.wb_splitter = QSplitter(Qt.Horizontal)
        self.wb_left = RecordArtifactSplitter()
        records = QWidget(); left = QVBoxLayout(records); left.setContentsMargins(0, 0, 0, 0); left.setSpacing(6)
        records.setMinimumHeight(110)
        record_heading = QLabel("", objectName="sectionHead")
        self.i18n.bind_text(record_heading, "数据与记录")
        record_bar = QHBoxLayout()
        record_bar.addWidget(record_heading, 1)
        import_button = files.parentWidget()
        import_button.setText("+")
        self.i18n.bind_text(import_button, "打开外部数据 / 张量", prop="toolTip")
        self.i18n.bind_text(import_button, "打开外部数据 / 张量", prop="accessibleName")
        record_bar.addWidget(import_button)
        left.addLayout(record_bar)
        self.wb_records = QListWidget()
        self.wb_records.setWordWrap(True)
        self.wb_records.setTextElideMode(Qt.ElideNone)
        self.wb_records.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.wb_records.itemActivated.connect(self._open_record_item)
        self.wb_records.itemClicked.connect(self._open_record_item)
        left.addWidget(self.wb_records, 1)
        self.wb_left.addWidget(records)
        self.wb_artifact_panel = QWidget()
        self.wb_artifact_panel.setMinimumHeight(110)
        left = QVBoxLayout(self.wb_artifact_panel); left.setContentsMargins(0, 0, 0, 0); left.setSpacing(6)
        self.wb_artifact_heading = QLabel("", objectName="sectionHead")
        self.i18n.bind_text(self.wb_artifact_heading, "产物与流程")
        left.addWidget(self.wb_artifact_heading)
        self.wb_feature_action = self._i18n_button(N_("+ 提取特征 / 导出张量"))
        menu = QMenu(self.wb_feature_action)
        for kind, source in (("dual_gfp", N_("双 GFP")), ("spectral", N_("功率谱与熵")),
                             ("tfr", N_("时频功率与 ITPC")), ("connectivity", N_("连接性与图论"))):
            action = menu.addAction("", lambda checked=False, value=kind: self.compute_workbench_feature(value))
            self.i18n.bind_action(action, source)  # i18n: dynamic
        from ..tools.registry import RECORD_ACTIONS
        for action_id, spec in RECORD_ACTIONS.items():
            action = menu.addAction("", lambda checked=False, key=action_id: self.propose_workbench_action(key))
            self.i18n.bind_action(action, spec.summary_zh)  # i18n: dynamic
        self.i18n.bind_action(menu.addAction("", lambda: self.open_workbench_dl()), "按被试导出 DL")
        self.wb_feature_action.setMenu(menu)
        left.addWidget(self.wb_feature_action)
        self.wb_result_list = QListWidget()
        from .artifact_rows import ArtifactRow
        self.wb_result_list.setItemDelegate(ArtifactRow(self.wb_result_list))
        self.wb_result_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.wb_result_list.itemDoubleClicked.connect(self._open_workbench_artifact)
        left.addWidget(self.wb_result_list, 1)
        self.wb_splitter.addWidget(self.wb_left)

        self.wb_center = QFrame(); center = QVBoxLayout(self.wb_center); center.setContentsMargins(0, 0, 0, 0); center.setSpacing(5)
        self.wb_canvas_host = QVBoxLayout(); self.wb_canvas_host.setContentsMargins(0, 0, 0, 0)
        canvas_page = QWidget()
        canvas_page.setLayout(self.wb_canvas_host)
        self.wb_canvas_stack = QStackedWidget()
        self.wb_canvas_stack.addWidget(canvas_page)
        empty = QFrame(); empty.setObjectName("dropCanvas")
        landing = QVBoxLayout(empty); landing.setAlignment(Qt.AlignCenter); landing.setSpacing(12)
        title = QLabel(); title.setObjectName("canvasTitle"); title.setAlignment(Qt.AlignCenter)
        self.i18n.bind_text(title, "将脑电记录拖到这里")
        landing.addWidget(title)
        tip = hint_label(""); tip.setAlignment(Qt.AlignCenter); landing.addWidget(tip)
        self.i18n.bind_text(tip, "直接查看波形，无需创建任务")
        browse = QPushButton(); browse.clicked.connect(self.workbench_open_file)
        self.i18n.bind_text(browse, "选择数据文件…")
        landing.addWidget(browse, alignment=Qt.AlignCenter)
        formats = hint_label(""); formats.setAlignment(Qt.AlignCenter)
        self.i18n.bind_text(formats, "EDF · BDF · FIF · SET · BrainVision · 临床记录")
        formats.setWordWrap(True); landing.addWidget(formats)
        self.wb_canvas_host.addWidget(empty)
        from .control_card import ControlCard
        self.control_card = ControlCard(self)
        features = QWidget(); feature_layout = QVBoxLayout(features)
        self.feature_host = QVBoxLayout()
        feature_layout.addLayout(self.feature_host, 1)
        self.feature_hint = hint_label("")
        self.i18n.bind_text(self.feature_hint, "打开 Evoked、Study 特征张量、聚类结果或外部 ERP 矩阵")
        self.feature_host.addWidget(self.feature_hint)
        self.diff_tools = QPushButton()
        self.i18n.bind_text(self.diff_tools, "差异波计算与版本复核")
        self.diff_tools.setCheckable(True)
        self.diff_tools.toggled.connect(self.control_card.setVisible)
        self.diff_tools.hide()
        feature_layout.addWidget(self.diff_tools); feature_layout.addWidget(self.control_card)
        self.control_card.hide()
        self.control_card.conflictFound.connect(lambda: self.diff_tools.setChecked(True))
        self.wb_canvas_stack.addWidget(features)
        self.control_card.conflictFound.connect(lambda: self._select_workbench_canvas(True))
        phases = QHBoxLayout()
        self.wb_phase_selector = QComboBox(guide)
        self.wb_phase_selector.hide()
        self._wb_phase_options = None
        self.wb_phase_selector.activated.connect(lambda: self.show_workbench_phase(self.wb_phase_selector.currentData()))
        self.wb_gallery = self._i18n_button(N_("画廊 (V)"))
        self.wb_gallery.clicked.connect(self.open_workbench_gallery)
        self.wb_gallery_shortcut = QShortcut(QKeySequence("V"), self)
        self.wb_gallery_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self.wb_gallery_shortcut.activated.connect(self._workbench_gallery_keyboard)
        toolbar.addWidget(self.wb_gallery)
        toolbar.addWidget(self.wb_polarity)
        templates = self._i18n_button(N_("模板库"))
        templates.clicked.connect(self.open_preset_library)
        toolbar.addWidget(templates)
        add_asset = self._i18n_button(N_("入交付篮"))
        self.i18n.bind_text(add_asset, "加入交付篮", prop="toolTip")
        add_asset.clicked.connect(self._add_workbench_asset)
        toolbar.addWidget(add_asset)
        center.addWidget(guide)
        self.wb_review_bar = QFrame(objectName="queueMemberBar")
        rbar = QHBoxLayout(self.wb_review_bar)
        rbar.setContentsMargins(6, 3, 6, 3)
        rbar.setSpacing(6)
        rbar_lbl = QLabel()
        rbar_lbl.setObjectName("hint")
        self.i18n.bind_text(rbar_lbl, "人工复核")
        rbar.addWidget(rbar_lbl)
        self.wb_review_buttons: dict[str, QPushButton] = {}
        for gate_key, base_label in (
            ("review_intake", N_("事件复核")),
            ("review_ica", N_("复核 ICA")),
            ("review_epochs", N_("分段质控")),
            ("stats_decisions", N_("确认统计")),
        ):
            btn = QPushButton(tr(base_label))  # i18n: dynamic
            btn.setObjectName("soft")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, gk=gate_key: self._open_workbench_gate(gk))
            btn.setProperty("_base_label", base_label)
            btn.hide()
            rbar.addWidget(btn)
            self.wb_review_buttons[gate_key] = btn
        self.wb_undo_ica_btn = QPushButton(tr("撤销剔除并重选 ICA"))
        self.wb_undo_ica_btn.setObjectName("ghost")
        self.wb_undo_ica_btn.setCursor(Qt.PointingHandCursor)
        self.wb_undo_ica_btn.clicked.connect(
            lambda _=False: self.undo_ica_removal(self.cur, open_modal=False) and (self.select_view("workbench"), self.show_workbench_phase(1))
        )
        self.wb_undo_ica_btn.hide()
        rbar.addWidget(self.wb_undo_ica_btn)

        self.wb_slot_badge = QLabel()
        self.wb_slot_badge.setObjectName("journalMeta")
        self.wb_slot_badge.hide()
        rbar.addWidget(self.wb_slot_badge)

        self.wb_adopt_btn = QPushButton(tr("采用此版本并更新队列"))
        self.wb_adopt_btn.setObjectName("primary")
        self.wb_adopt_btn.setCursor(Qt.PointingHandCursor)
        self.wb_adopt_btn.clicked.connect(lambda _=False: self.adopt_current_workbench_version())
        self.wb_adopt_btn.hide()
        rbar.addWidget(self.wb_adopt_btn)

        rbar.addStretch(1)
        self.wb_review_bar.hide()
        center.addWidget(self.wb_review_bar)
        self.focus_handoff_bar = QFrame()
        handoff_layout = QHBoxLayout(self.focus_handoff_bar)
        handoff_layout.addWidget(QLabel(tr("有新的工作台视图建议")))
        for caption, accept in ((tr("切换"), True), (tr("忽略"), False)):
            button = QPushButton(caption)
            button.clicked.connect(lambda checked=False, accept=accept: self._resolve_focus_handoff(accept))
            handoff_layout.addWidget(button)
        self.focus_handoff_bar.hide()
        center.addWidget(self.focus_handoff_bar)
        self.wb_member_bar = QFrame(objectName="queueMemberBar")
        self.wb_member_bar.setLayout(phases)
        phases.setContentsMargins(5, 3, 5, 3)
        self.wb_back_to_group = self._i18n_button(N_("返回整批总览"))
        self.wb_back_to_group.clicked.connect(lambda: self._show_golden_member(None))
        phases.addWidget(self.wb_back_to_group)
        self.wb_member_label = QLabel()
        phases.addWidget(self.wb_member_label, 1)
        self.wb_previous_member = self._i18n_button(N_("上一人"))
        self.wb_next_member = self._i18n_button(N_("下一人"))
        for button, direction in ((self.wb_previous_member, -1), (self.wb_next_member, 1)):
            button.clicked.connect(lambda checked=False, delta=direction: self._step_member(delta))
            phases.addWidget(button)
        center.addWidget(self.wb_member_bar)
        dimensions = QFrame(objectName="workbenchDimensions")
        dims = QHBoxLayout(dimensions); dims.setContentsMargins(5, 3, 5, 3); dims.setSpacing(4)
        self.wb_dimensions = dimensions
        self.wb_dimension_buttons = []
        for index, label in enumerate((N_("A 时域 ERP"), N_("B 频域与时频"), N_("C 脑网络"),
                                       N_("D DL 张量"), N_("E 组统计与审核"))):
            button = self._i18n_button(label)
            button.setObjectName("phasePill")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, dimension=index: self._select_dimension(dimension))
            self.wb_dimension_buttons.append(button)
            dims.addWidget(button)
        dims.addStretch()
        center.addWidget(dimensions)
        self.wb_return_ctx_bar = QFrame(objectName="queueMemberBar")
        rctx = QHBoxLayout(self.wb_return_ctx_bar)
        rctx.setContentsMargins(6, 3, 6, 3)
        rctx.setSpacing(8)
        self.wb_return_ctx_label = QLabel()
        self.wb_return_ctx_label.setWordWrap(True)
        rctx.addWidget(self.wb_return_ctx_label, 1)
        self.wb_return_ctx_btn = self._i18n_button(N_("返回原视图"))
        self.wb_return_ctx_btn.setObjectName("soft")
        self.wb_return_ctx_btn.clicked.connect(self._restore_gallery_return)
        rctx.addWidget(self.wb_return_ctx_btn)
        self.wb_return_ctx_bar.hide()
        center.addWidget(self.wb_return_ctx_bar)
        center.addWidget(self.wb_canvas_stack, 1)
        self.golden_other = QWidget()
        self.golden_other_layout = QVBoxLayout(self.golden_other)
        self.wb_canvas_stack.addWidget(self.golden_other)
        from .golden_erp import GoldenErpView
        self.golden_pane = GoldenErpView(self)
        self.wb_canvas_stack.addWidget(self.golden_pane)
        self.wb_focus = hint_label(tr("打开数据即可预览"))
        self.wb_focus.setWordWrap(True)
        center.addWidget(self.wb_focus)
        self.wb_splitter.addWidget(self.wb_center)

        self.wb_right = QTabWidget(objectName="workbenchInspector")
        self.wb_right.tabBar().setUsesScrollButtons(False)
        self.wb_right.tabBar().setElideMode(Qt.ElideNone)
        self.wb_params = table(["", ""], stretch=1)
        self.i18n.bind_headers(self.wb_params, ("参数", "值"))
        self.wb_params.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        params_page = QWidget(); params_layout = QVBoxLayout(params_page)
        self.wb_params.cellClicked.connect(self._copy_fingerprint)
        self.wb_params.cellDoubleClicked.connect(self._show_workbench_parameter)
        self.wb_params.setShowGrid(False)
        self.wb_params.setWordWrap(True)
        self.wb_params.setItemDelegate(ParameterDelegate(self.wb_params))
        self.wb_params.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.wb_params.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._wb_params_fit = QTimer(self.wb_params)
        self._wb_params_fit.setSingleShot(True)
        self._wb_params_fit.timeout.connect(self.wb_params.resizeRowsToContents)
        self.wb_params.horizontalHeader().sectionResized.connect(lambda *_: self._wb_params_fit.start(0))
        params_layout.addWidget(self.wb_params)
        full = QPushButton(); full.setCheckable(True)
        self.i18n.bind_text(full, "查看原始参数 JSON ▸")
        self.full_config = QPlainTextEdit(); self.full_config.setReadOnly(True); self.full_config.hide()
        full.toggled.connect(self.full_config.setVisible); params_layout.addWidget(full)
        params_layout.addWidget(self.full_config)
        self.wb_details = details = QPushButton(); details.setCheckable(True)
        self.i18n.bind_text(details, "文件、版本与中间产物 ▸")
        details.toggled.connect(self.wb_artifact_panel.setVisible)
        params_layout.addWidget(details)
        params_layout.addWidget(self.wb_artifact_panel)
        self.wb_artifact_panel.hide()
        wb_chat_row = QHBoxLayout()
        wb_chat_row.setContentsMargins(0, 4, 0, 0)
        wb_chat_row.setSpacing(6)
        self.wb_followup_input = QLineEdit()
        self.wb_followup_input.setObjectName("wbFollowupInput")
        self.i18n.bind_text(self.wb_followup_input, N_("针对当前画布追问或调参…"), prop="placeholderText")
        self.wb_followup_send = self._i18n_button(N_("发送"))
        self.wb_followup_send.setObjectName("ghost")
        self.wb_followup_input.returnPressed.connect(self.submit_workbench_followup)
        self.wb_followup_send.clicked.connect(self.submit_workbench_followup)
        wb_chat_row.addWidget(self.wb_followup_input, 1)
        wb_chat_row.addWidget(self.wb_followup_send)
        params_layout.addLayout(wb_chat_row)
        self.wb_right.addTab(params_page, "")
        self.i18n.bind_tab(self.wb_right, 0, "参数与流程", ctx="compact_inspector")
        self.wb_conditions = QListWidget(); self.wb_right.addTab(self._wrap(self.wb_conditions), "")
        self.i18n.bind_tab(self.wb_right, 1, "条件")
        self.wb_events = QListWidget(); self.wb_right.addTab(self._wrap(self.wb_events), "")
        self.i18n.bind_tab(self.wb_right, 2, "事件")
        self.wb_splitter.addWidget(self.wb_right)
        self.wb_splitter.setChildrenCollapsible(False)
        self.wb_splitter.setCollapsible(0, False)
        self.wb_splitter.setCollapsible(1, False)
        self.wb_splitter.setCollapsible(2, False)
        self.wb_splitter.handle(1).setCursor(Qt.SplitHCursor)
        self.wb_splitter.handle(2).setCursor(Qt.SplitHCursor)
        self.wb_left.setMinimumWidth(190)
        self.wb_center.setMinimumWidth(320)
        self.wb_right.setMinimumWidth(274)
        self.wb_splitter.setSizes([226, 1000, 300])
        self.wb_splitter.setStretchFactor(1, 1)
        saved_sizes = self.settings.value("workbench/v7Splitter")
        if saved_sizes:
            self.wb_splitter.setSizes([int(x) for x in saved_sizes])
        self.wb_splitter.splitterMoved.connect(lambda *_: self.settings.setValue("workbench/v7Splitter", self.wb_splitter.sizes()))
        panes = QHBoxLayout()
        panes.setSpacing(8)
        panes.addWidget(self.wb_splitter, 1)
        self.wb_conversation = QFrame()
        self.wb_conversation.setMaximumWidth(440)
        self.wb_conversation.setMinimumWidth(355)
        self.wb_conversation_layout = QVBoxLayout(self.wb_conversation)
        self.wb_conversation_layout.setContentsMargins(0, 0, 0, 0)
        title_bar = QHBoxLayout()
        title_bar.addWidget(self._i18n_label(N_("当前会话")), 1)
        close = QPushButton("×")
        self.i18n.bind_text(close, "收起对话", prop="toolTip")
        self.i18n.bind_text(close, "收起对话", prop="accessibleName")
        close.clicked.connect(lambda: self.wb_conversation_toggle.setChecked(False))
        title_bar.addWidget(close)
        self.wb_conversation_layout.addLayout(title_bar)
        self.wb_conversation.hide()
        panes.addWidget(self.wb_conversation)
        self.wb_trace_list = QListWidget(objectName="workbenchTrace")
        self.wb_trace_list.setMaximumWidth(360)
        self.wb_trace_list.hide()
        panes.addWidget(self.wb_trace_list)
        outer.addLayout(panes, 1)

        self.wb_name = QLabel()
        self.wb_range = mono_label()
        self.wb_state = QLabel("")
        self.wb_range.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.wb_range.hide()
        from .workbench_drop import DropWorkbench
        widget = DropWorkbench(); widget.setLayout(outer)
        widget.filesDropped.connect(self._drop_records)
        return widget

    @staticmethod
    def _wrap(w: QWidget) -> QScrollArea:
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(w); return sc

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.setDropAction(Qt.CopyAction)
            event.accept()
            if self.stack.currentIndex() == STACK_VIEWS.index("chat"):
                self.chat_drop.attach(paths)
            else:
                self._drop_records(paths)

    def _drop_records(self, paths):
        from .workbench_drop import record_paths
        records = record_paths(paths)
        if not records:
            self.statusBar().showMessage(tr("目录中没有已登记格式的记录"), 5000)
            return
        if self.open_path_viewer(records[0], embed=True, standalone=True):
            self._set_record_paths(records, quick=True)
            self.wb_records.setProperty("previewOnly", True)
            self._preview_job = self.cur
            return True

    def workbench_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("打开数据或中间结果"), "", tr("所有支持文件 (*.fif *.edf *.bdf *.gdf *.raw *.eeg *.dat *.cdt *.set *.vhdr *.cnt *.mat *.erp *.npy *.npz *.json *.csv *.tsv *.xlsx *.png *.docx);;所有文件 (*)"))
        if path and self._drop_records([path]):
            self.workspace.sessions.update_draft(self._ensure_session(), input=path)
            self._refresh_workbench()

    def workbench_open_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("打开数据目录"))
        if not path:
            return
        if Path(path).suffix.lower() in {".slp", ".mff"} or (Path(path) / "X.npy").is_file():
            self._drop_records([path])
            return
        self.select_view("workbench")
        self._set_record_paths([item.path for item in inspect_directory(path)])
        self._wb_wide_source = path
        self.workspace.sessions.update_draft(self._ensure_session(), input=path)
        self.wb_range.setText(tr("当前目录：{path} · 仅影响后续执行", path=path))

    def workbench_recent(self) -> None:
        if not self.cur_session:
            return
        session = self.workspace.sessions.get(self.cur_session)
        source = session["draft"].get("input")
        if source and Path(source).exists():
            if Path(source).is_dir():
                self._set_record_paths([item.path for item in inspect_directory(source)])
            else:
                self.open_path_viewer(source, embed=True)
        else:
            QMessageBox.information(self, tr("最近记录"), tr("当前对话尚未选择记录"))

    def workbench_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("选择配置"), "", tr("JSON 配置 (*.json)"))
        if path and self.cur_session:
            self.workspace.sessions.update_draft(self.cur_session, config=path)
            self.wb_focus.setText(tr("后续执行使用配置：{path}；已运行执行不受影响", path=path))

    def _set_record_paths(self, paths: list[str], quick=False) -> None:
        self.wb_records.setProperty("previewOnly", False)
        self._record_paths = paths
        self._workbench_sources = None
        self._record_statuses = {path: inspect_file(path, read=not quick).status for path in paths}
        if quick:
            self._external_records = list(dict.fromkeys([*paths, *getattr(self, "_external_records", [])]))
        self._populate_workbench_sources()

    def _populate_workbench_sources(self):
        if self._golden_context_active:
            from .golden_erp import fill_records
            fill_records(self)
            return
        active = (self.snap or {}).get("input_manifest") or {}
        current = [record["path"] for record in active.get("records", []) if record.get("path")]
        planned = (self.snap or {}).get("plan", {}).get("input_root")
        if not current and planned and Path(planned).is_file():
            current = [planned]
        session_runs = []
        if self.cur_session and not self._is_golden_session():
            sess_obj = next((s for s in self.sessions if s["session_id"] == self.cur_session), None)
            for idx, run in enumerate((sess_obj or {}).get("runs") or [], 1):
                jid = run.get("job_id")
                if not jid or not self.store.exists(jid):
                    continue
                inp = run.get("input_root") or planned or ""
                if not inp:
                    m = self.store.load_input_manifest(jid) or {}
                    inp = next((r.get("path") for r in m.get("records", []) if r.get("path")), "")
                if inp:
                    session_runs.append((jid, idx, inp, run.get("forked_from") or run.get("forked_from_golden") or ""))
        local = getattr(self, "_record_paths", [])
        external = getattr(self, "_external_records", [])
        # Keep Workbench sidebar focused on the active conversation's runs for speed & clarity
        # (avoid scanning all historical sessions and flooding the sidebar with old record.cdt entries).
        archived = []
        if not session_runs:
            for session in self.sessions[:8]:
                if session["session_id"] == self.cur_session:
                    continue
                for run in session.get("runs", [])[:6]:
                    jid = run["job_id"]
                    if jid == self.cur or not self.store.exists(jid):
                        continue
                    if self.store.load_job(jid).get("state") != JobState.COMPLETED and not session.get("archived"):
                        continue
                    manifest = self.store.load_input_manifest(jid) or {}
                    archived.extend(record["path"] for record in manifest.get("records", []) if record.get("path"))
        groups = ((N_("当前对话执行"), current, False), (N_("历史与归档记录"), archived, True),
                  (N_("外部独立记录"), [*external, *(p for p in local if p not in current)], True))
        fingerprints = (
            tuple((source, tuple(paths), standalone) for source, paths, standalone in groups),
            tuple(session_runs),
            self.cur,
        )
        if fingerprints == getattr(self, "_workbench_sources", None):
            self._retranslate_record_labels()
            return
        self._workbench_sources = fingerprints
        self.wb_records.clear()
        from ..application.wizard import record_display_name
        for source, paths, standalone in groups:
            if source == N_("当前对话执行") and session_runs:
                group = QListWidgetItem(tr(source))  # i18n: dynamic
                group.setData(Qt.UserRole + 3, source)
                group.setFlags(Qt.NoItemFlags)
                group.setFont(self._workbench_heading_font())
                self.wb_records.addItem(group)
                for jid, ver_idx, inp, parent_tag in session_runs:
                    status = getattr(self, "_record_statuses", {}).get(inp, READABLE)
                    cfg_r = self.store.load_config(jid) or {}
                    ident_r = cfg_r.get("identity") or {}
                    disp = record_display_name(inp, task=cfg_r.get("task"), subject_id=ident_r.get("subject_id"))
                    prefix = f"↳ v{ver_idx} · " if parent_tag else ""
                    item = QListWidgetItem(f"{prefix}{disp}\n{self._record_status_label(status)}")
                    item.setData(Qt.UserRole, str(inp))
                    item.setData(Qt.UserRole + 1, status)
                    item.setData(Qt.UserRole + 2, False)
                    item.setData(Qt.UserRole + 5, (self.cur_session, jid))
                    self.wb_records.addItem(item)
                    if jid == self.cur:
                        self.wb_records.setCurrentItem(item)
                continue
            if not paths:
                continue
            group = QListWidgetItem(tr(source))  # i18n: dynamic
            group.setData(Qt.UserRole + 3, source)
            group.setFlags(Qt.NoItemFlags)
            group.setFont(self._workbench_heading_font())
            self.wb_records.addItem(group)
            for path in dict.fromkeys(paths):
                status = getattr(self, "_record_statuses", {}).get(path, READABLE)
                item = QListWidgetItem(f"{Path(path).name}\n{self._record_status_label(status)}")
                item.setData(Qt.UserRole, str(path))
                item.setData(Qt.UserRole + 1, status)
                item.setData(Qt.UserRole + 2, standalone)
                self.wb_records.addItem(item)
                if self.viewing_target and Path(path) == Path(self.viewing_target[0]) and bool(not self.viewing_target[1]) == standalone:
                    self.wb_records.setCurrentItem(item)

    def _open_workbench_artifact(self, item):
        aid = item.data(Qt.UserRole)
        if not aid:
            return
        if item.data(Qt.UserRole + 1) == "RPT" and not self._independent_preview():
            self.open_delivery_center(0)
        else:
            self.open_artifact_by_id(aid)

    def _workbench_heading_font(self):
        font = self.wb_records.font()
        font.setBold(True)
        return font

    @staticmethod
    def _record_status_label(status: str) -> str:
        labels = {READABLE: N_("可读取"), "missing_companion": N_("缺配套文件"),
                  "missing_dependency": N_("缺依赖"), "unsupported_version": N_("版本/结构未支持"),
                  "corrupt": N_("损坏或结构不符")}
        source = labels.get(status)
        return tr(source) if source else status  # i18n: dynamic

    def _retranslate_record_labels(self) -> None:
        for index in range(self.wb_records.count()):
            item = self.wb_records.item(index)
            status = item.data(Qt.UserRole + 1)
            path = item.data(Qt.UserRole)
            if status is not None and path:
                item.setText(f"{Path(path).name}\n{self._record_status_label(status)}")
            elif source := item.data(Qt.UserRole + 3):
                item.setText(tr(source))  # i18n: dynamic

    def _open_record_item(self, item: QListWidgetItem) -> None:
        if linked := item.data(Qt.UserRole + 5):
            sid, jid = linked
            if sid and jid and self.store.exists(jid):
                self._active_target_spec = None
                self._golden_context_active = False
                self.golden_member = None
                self.viewing_target = None
                self._workbench_sources = None
                self.cur_session = sid
                self.cur = jid
                self.load_snapshot()
                return
        if scope := item.data(Qt.UserRole + 4):
            subject = None if scope == "group" else scope
            if subject != self.golden_member or self._independent_preview():
                self._active_target_spec = None
                self._show_golden_member(subject)
            return
        path = item.data(Qt.UserRole)
        if path:
            if self._golden_context_active and self.viewing_target == (str(Path(path).resolve()), None):
                return
            self.open_path_viewer(path, embed=True, standalone=bool(item.data(Qt.UserRole + 2)))

    def _use_preview(self):
        if self.viewing_target:
            self.workspace.sessions.update_draft(self._ensure_session(), input=self.viewing_target[0])
            self._refresh_chat_summary()
            self.select_view("chat")
            self.chat_input.setFocus()

    def _independent_preview(self):
        return bool(self.viewing_target and (not self.viewing_target[1] or self.viewing_target[1] != self.cur))

    def closeEvent(self, event):
        if self._golden_rebuild is not None:
            self.statusBar().showMessage(tr("正在重跑五人示范…"))
            event.ignore()
            return
        from PySide6.QtCore import QProcess
        worklist = self.worklist_page
        if (worklist.worker and worklist.worker.isRunning()) or worklist.proc.state()!=QProcess.NotRunning:
            worklist.pause()
            self.statusBar().showMessage(tr("正在结束体检或批次并保存记录；结束后可关闭窗口。"))
            event.ignore()
            return
        if any(t.isRunning() for t in self.findChildren(QThread)) or self.worker or self.batch_resume.waiting:
            if self.worker and self.worker.session_id:
                from ..runtime.coordinator import SessionCoordinator
                SessionCoordinator(self.workspace, self.worker.session_id).request_stop()
            self.statusBar().showMessage(tr("请等待当前执行暂停后再关闭窗口。"));event.ignore();return
        self._closed = True
        super().closeEvent(event)

    def _select_workbench_canvas(self, features=False):
        self.wb_canvas_stack.setCurrentIndex(int(features))

    def _apply_workbench_polarity(self, negative):
        self.wb_polarity.setText("-µV ↑" if negative else "+µV ↑")
        self.golden_pane.set_polarity(negative)
        for host in (self.wb_canvas_host, self.feature_host):
            widget = host.itemAt(0).widget() if host.count() else None
            control = getattr(widget, "polarity", None)
            if control is None:
                control = getattr(widget, "controls", {}).get("flip")
            if isinstance(control, QCheckBox):
                control.setChecked(negative)
                control.hide()
            elif hasattr(widget, "set_display_polarity"):
                widget.set_display_polarity(negative)
            elif isinstance(widget, RawViewer):
                widget.display_negative = negative
                widget.draw()

    def _refresh_step_guide(self):
        steps = (self.snap or {}).get("plan", {}).get("steps", [])
        done = set((self.snap or {}).get("job", {}).get("completed_steps", []))
        size = self.wb_step_mode.currentData()
        count = size * sum(step["id"] in done for step in steps) // max(1, len(steps))
        next_step = next((step for step in steps if step["id"] not in done), None)
        self.wb_progress.setText("●" * count + "○" * (size - count))
        if next_step:
            self.wb_progress.setToolTip(step_description(next_step["name"]))
        else:
            self.wb_progress.setToolTip(tr("本次执行已完成") if steps else tr("未选择执行"))

    def _toggle_workbench_trace(self, opened):
        self.wb_trace_list.setVisible(opened)
        if opened:
            self._fill_workbench_trace()

    def _fill_workbench_trace(self):
        self.wb_trace_list.clear()
        if self.snap:
            self.wb_trace_list.addItem(f"{self.cur} · {self.snap['plan']['plan_hash']}")
            for item in reversed(self.snap.get("events") or []):
                self.wb_trace_list.addItem(f"{item.get('ts', '')[11:19]}  {item['actor']}  {item['action']} {item.get('target', '')}")

    def _sync_view_target(self):
        independent = self._independent_preview()
        store = self._store_for(self.cur)
        self.preview_banner.setVisible(independent)
        if independent:
            self.preview_title.setText(tr("正在独立查看 {name}。人工审签请切回当前执行记录。",
                                          name=Path(self.viewing_target[0]).name))
            self.wb_next.hide()
        self.wb_process.setEnabled(not independent)
        self.wb_feature_action.setEnabled(not independent and bool(self.snap and self.cur and store.exists(self.cur)
                                          and store.active_id(self.cur, "epochs")) and not self.worker)
        self.diff_tools.setEnabled(bool(self.snap) and not independent)
        if independent: self.diff_tools.setChecked(False)
        self._update_delivery_badge()

    def _golden_input(self, job_id):
        if self._golden_context_active and self.golden_demo and job_id:
            return next((m['input'] for m in self.golden_demo['members'] if m['job_id'] == job_id), None)

    def _continuous_sources(self, job_id):
        from .wave_sources import stage_sources
        from ..application.erp_core_demo import linked_demo_source
        paths, epoch = stage_sources(self.snap, self._store_for(job_id).job_dir(job_id) / 'work')
        record = self._golden_input(job_id)
        if record:
            paths.pop('raw', None)
            path = linked_demo_source(record)
            if path: paths['raw'] = path
        return paths, epoch

    def _mount_workbench_panel(
        self,
        panel: QWidget,
        source: Path,
        inspection,
        job_id: str | None,
        *,
        standalone: bool = False,
        target_spec: dict | None = None,
    ) -> None:
        active_store = self._store_for(job_id or self.cur)
        self._remember_workbench_view()
        if not standalone and job_id:
            matched = next(
                (
                    (phase, artifact)
                    for phase, artifact, *_ in self._workbench_gallery_items(attached=True)
                    if (active_store.job_dir(job_id) / "work" / artifact["path"]).resolve() == source.resolve()
                ),
                None,
            )
            if matched and matched[0] < 5:
                self.wb_phase = matched[0]
                self.wb_phase_selector.setCurrentIndex(self.wb_phase_selector.findData(self.wb_phase))
                self._wb_phase_sources[(job_id, self.wb_phase)] = matched[1]["artifact_id"]
            elif isinstance(panel, RawViewer):
                self.wb_phase = 3
                self.wb_phase_selector.setCurrentIndex(self.wb_phase_selector.findData(3))
        else:
            self.wb_phase = {"raw": 3, "epochs": 2, "ica": 1, "intake_check": 0}.get(inspection.object_type, 4)
            self.wb_phase_selector.setCurrentIndex(self.wb_phase_selector.findData(self.wb_phase))
        self._sync_phase_ui()
        if Path(source).suffix.lower() == ".csv" and not (
            job_id and (active_store.job_dir(job_id) / "work") in source.resolve().parents
        ):
            self._wb_wide_source = str(source)
        self.select_view("workbench")
        self._wb_user_panel_choice = False
        self._responsive_workbench()
        self._feature_target = inspection.object_type not in {"raw", "epochs", "ica"}
        host = self.feature_host if self._feature_target else self.wb_canvas_host
        other = self.wb_canvas_host if self._feature_target else self.feature_host
        while other.count():
            old = other.takeAt(0).widget()
            if old:
                old.hide()
                old.deleteLater()
        other.addWidget(
            self._i18n_hint(
                N_("打开 Raw 或 Epochs 记录")
                if self._feature_target
                else N_("打开 Evoked、特征张量、统计结果或外部矩阵")
            )
        )
        while host.count():
            item = host.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        import copy as _copy
        self.viewing_target = (str(source), None if standalone else job_id)
        if self.cur_session and not self._golden_context_active:
            session = self.workspace.sessions.get(self.cur_session)
            focus = {"job_id":None if standalone else job_id, "artifact_id":(target_spec or {}).get("artifact_id") or self._wb_phase_sources.get((job_id,self.wb_phase)),
                     "view_spec":dict(target_spec or {}), "phase":self.wb_phase,"selection":{"source":str(source)},"origin":"canvas"}
            if session.get("focus") != focus:
                self.workspace.sessions.update_focus(self.cur_session,"select",focus)
        self._wb_mounted_job_id = None if standalone else job_id
        self._active_target_spec = _copy.deepcopy(target_spec) if target_spec else None
        panel._bound_target_spec = _copy.deepcopy(target_spec) if target_spec else None
        self.wb_next.setVisible(not self._golden_context_active and bool(self.snap))
        self._sync_view_target()
        self._select_workbench_canvas(self._feature_target)
        host.addWidget(panel)
        show_diff = (not standalone) and (not self._golden_context_active) and isinstance(panel, (EvokedViewer, EpochsViewer))
        if hasattr(self, "diff_tools"):
            self.diff_tools.setVisible(show_diff)
            if not show_diff:
                self.diff_tools.setChecked(False)
                self.control_card.hide()
        self._refresh_workbench_phases()
        self._wb_panel_key = (self.viewing_target[1], str(source.resolve()))
        state = self._wb_view_states.get(self._wb_panel_key)
        if state is not None and hasattr(panel, "restore_view_state") and target_spec is None:
            panel.restore_view_state(state)
        self._apply_workbench_polarity(self.wb_polarity.isChecked())
        self.wb_focus.setVisible(not standalone)
        self.wb_focus.setToolTip(str(source))
        if isinstance(panel, RawViewer) and job_id and not standalone and target_spec is None:
            from .wave_sources import WaveSourceBar
            from .wave_detail import retained_epochs
            paths, epoch = self._continuous_sources(job_id)
            if panel.source in paths.values():
                if panel.source == paths.get('raw'):
                    self._wb_phase_sources[(job_id, 3)] = 'input_raw'
                def switch_source(key):
                    state = panel.view_state()
                    focus = panel.raw.ch_names[panel.ch_start].casefold()
                    order = panel.channel_order.currentData()
                    paired = panel.source_bar.overlay.isChecked()
                    peer = panel.source_bar.compare.currentData()
                    if self.cur != job_id or not self.open_path_viewer(str(paths[key]), embed=True):
                        return
                    new = self.wb_canvas_host.itemAt(0).widget()
                    names = [name.casefold() for name in new.raw.ch_names]
                    if focus in names:
                        state['ch_start'] = names.index(focus)
                    new.channel_order.setCurrentIndex(new.channel_order.findData(order))
                    new.reference_lines.setChecked(panel.reference_lines.isChecked())
                    for attr in ('channel_polarity', 'channel_gain'):
                        setattr(new, attr, {names.index(panel.raw.ch_names[i].casefold()): v
                                for i,v in getattr(panel, attr).items() if panel.raw.ch_names[i].casefold() in names})
                    new.restore_view_state(state)
                    if paired and hasattr(new, 'source_bar'):
                        combo = new.source_bar.compare
                        pos = combo.findData(peer if peer != key else panel.source_bar.current)
                        if pos >= 0:
                            combo.setCurrentIndex(pos); new.source_bar.overlay.setChecked(True)
                record = self._golden_input(job_id)
                def locate():
                    from ..application.erp_core_demo import linked_demo_source
                    file, _ = QFileDialog.getOpenFileName(self, tr("定位原始记录"), "", "EEGLAB (*.set)")
                    if not file: return None
                    result = linked_demo_source(record, file)
                    if result is None:
                        QMessageBox.warning(self, tr("定位原始记录"), tr("所选 SET 或配套 FDT 与成员指纹不符"))
                    return result
                panel.source_bar = WaveSourceBar(panel, paths, epoch, switch_source,
                    lambda single=False: retained_epochs(panel, epoch, single=single), locate=locate if record else None)
                panel.wave_nav.insertWidget(0, panel.source_bar)
                if self._golden_context_active:
                    self._set_state_chip(tr("演示策略；待人工审签"), "chipWait")
                    self.wb_next.hide()

    def open_target_spec(
        self,
        target_spec: dict,
        *,
        embed: bool = True,
        preserve_session_state: bool = True,
        silent_errors: bool = False,
    ) -> bool:
        """Single frozen-reference router; validates hashes, applies view_spec, and never unarchives."""
        import copy as _copy
        from ..core.addressing import verify_target_spec

        self._nav_seq += 1
        nav_seq = self._nav_seq
        self._last_nav_error = ""
        try:
            resolved = verify_target_spec(target_spec, self.store, self.golden_store)
        except (ValueError, FileNotFoundError, OSError) as exc:
            self._last_nav_error = str(exc)
            if not silent_errors:
                QMessageBox.warning(self, tr("打开历史产物"), str(exc))
            return False
        if nav_seq != self._nav_seq:
            return False
        vstore = resolved["store"]
        job_id = resolved["job_id"]
        path = resolved["path"]
        art = resolved["artifact"]
        view_spec = resolved["view_spec"]
        source_kind = resolved["source_kind"]
        inspection = inspect_file(str(path))
        if not inspection.readable:
            msg = tr("{reason}\n\n读取器：{reader}", reason=inspection.reason, reader=inspection.reader or tr("未确定"))
            self._last_nav_error = msg
            if not silent_errors:
                QMessageBox.warning(self, tr("无法读取"), msg)
            return False
        if nav_seq != self._nav_seq:
            return False

        pinned_spec = _copy.deepcopy(target_spec)
        pinned_spec.setdefault("schema_version", 1)
        pinned_spec["source_kind"] = source_kind
        pinned_spec["store_root"] = str(vstore.root.resolve())
        pinned_spec["job_id"] = job_id
        if art:
            pinned_spec["artifact_id"] = art["artifact_id"]
        pinned_spec["sha256"] = resolved["sha256"]
        pinned_spec["path"] = str(art["path"]) if art else str(path)

        target_sid = str(pinned_spec.get("session_id") or "")
        self._golden_context_active = source_kind == "golden"
        if source_kind == "golden":
            self.cur_session = self.golden_session_id
            self.golden_member = pinned_spec.get("subject_id") or self.golden_member
        elif target_sid:
            # Never unarchive archived sessions; only bind view context non-destructively.
            if any(s["session_id"] == target_sid for s in self.workspace.sessions.list()):
                self.cur_session = target_sid
            self.golden_member = None
        self.cur = job_id
        self.snap = vstore.snapshot(job_id)

        try:
            panel = create_viewer(
                str(path),
                inspection,
                job_id=job_id,
                store=vstore,
                report_callback=lambda payload, spec=pinned_spec: self._report_for_target_spec(spec, payload),
            )
            if view_spec and hasattr(panel, "apply_view_spec"):
                panel.apply_view_spec(view_spec)
        except Exception as exc:
            self._last_nav_error = f"{type(exc).__name__}: {exc}"
            if not silent_errors:
                QMessageBox.critical(self, tr("查看器"), self._last_nav_error)
            return False

        if vstore.root == self.store.root:
            self._bind_pending_ica(panel, self.cur_session, job_id)
        panel.saved.connect(lambda receipt: self._on_manual_saved(receipt))
        if hasattr(panel, "personalCopyRequested"):
            panel.personalCopyRequested.connect(self._handle_golden_personal_copy)
        if hasattr(panel, "redoIcaRequested"):
            panel.redoIcaRequested.connect(lambda patch: self.fork_processing(patch))

        if embed:
            self.load_snapshot()
            self._mount_workbench_panel(
                panel,
                path,
                inspection,
                job_id,
                standalone=False,
                target_spec=pinned_spec,
            )
        else:
            panel._bound_target_spec = _copy.deepcopy(pinned_spec)
            dialog = ViewerDialog(panel, self)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()
        if isinstance(panel, (RawViewer, EpochsViewer)) and hasattr(panel, "canvas"):
            panel.canvas.setFocus(Qt.OtherFocusReason)
        return True

    def open_path_viewer(self, path: str, embed: bool = False, standalone: bool = False):
        if embed and self.wb_canvas_host.count():
            previous = self.wb_canvas_host.itemAt(0).widget()
            if getattr(previous, "dirty", False) and QMessageBox.question(
                    self, tr("切换预览"), tr("当前标注尚未保存，放弃修改并切换记录？"),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return False
        source = Path(path).resolve()
        active_store = self._store_for(self.cur)
        if self.cur and self.snap:
            permitted = [self.snap["plan"].get("input_root")] + [
                row.get("path") for row in (self.snap.get("input_manifest") or {}).get("records", [])]
            owned = source in {Path(v).resolve() for v in permitted if v and Path(str(v)).exists()} or any(
                source == (active_store.job_dir(self.cur) / "work" / artifact["path"]).resolve()
                for artifact in self.snap.get("manifest", {}).get("artifacts", []))
            if not owned and self._golden_input(self.cur):
                owned = source == self._continuous_sources(self.cur)[0].get('raw')
            standalone = standalone or not owned
        else:
            standalone = True
        inspection = inspect_file(path)
        if not inspection.readable:
            QMessageBox.warning(self, tr("无法读取"), tr("{reason}\n\n读取器：{reader}", reason=inspection.reason, reader=inspection.reader or tr("未确定")))
            return
        try:
            matrix = None
            if inspection.object_type == "matrix":
                from .matrix_import import import_matrix
                matrix = import_matrix(source, self)
                if matrix is None: return False
                inspection.object_type = "evoked"
            source_artifact = None if standalone else next((artifact for artifact in self.snap["manifest"]["artifacts"]
                if (active_store.job_dir(self.cur) / "work" / artifact["path"]).resolve() == source), None)
            panel = create_viewer(path, inspection, **({"evoked": matrix[0]} if matrix else {}), job_id=None if standalone else self.cur,
                                  store=None if standalone else active_store,
                                  report_callback=None if standalone else (lambda payload, owner=self.cur, origin=source_artifact:
                                      self._report_for_owner(owner, payload, origin)))
            if matrix:
                from ..core.objects import sha256_file,object_hash,now_iso
                metadata={**matrix[1],"source_sha256":sha256_file(source)}
                panel.matrix_metadata=metadata
                folder=self.store.root/"_views"/"matrix";folder.mkdir(parents=True,exist_ok=True)
                dest=folder/(object_hash(metadata)+".json")
                if not dest.exists():dest.write_text(json.dumps({**metadata,"confirmed_at":now_iso()},ensure_ascii=False),encoding="utf8")
        except Exception as exc:
            QMessageBox.critical(self, tr("查看器"), f"{type(exc).__name__}: {exc}")
            return
        if not standalone:
            self._bind_pending_ica(panel, self.cur_session, self.cur)
        panel.saved.connect(lambda receipt: self._on_manual_saved(receipt))
        if hasattr(panel, "personalCopyRequested"):
            panel.personalCopyRequested.connect(self._handle_golden_personal_copy)
        if hasattr(panel, "redoIcaRequested"):
            panel.redoIcaRequested.connect(lambda patch: self.fork_processing(patch))
        if embed:
            self._mount_workbench_panel(panel, source, inspection, self.cur, standalone=standalone, target_spec=None)
        else:
            dialog = ViewerDialog(panel, self)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()
        if isinstance(panel, (RawViewer, EpochsViewer)) and hasattr(panel, "canvas"):
            panel.canvas.setFocus(Qt.OtherFocusReason)
        return True

    def _remember_workbench_view(self):
        if self._wb_panel_key is None:
            return
        for host in (self.wb_canvas_host, self.feature_host):
            widget = host.itemAt(0).widget() if host.count() else None
            if hasattr(widget, "view_state"):
                self._wb_view_states[self._wb_panel_key] = widget.view_state()
                break

    def _on_manual_saved(self, receipt: dict) -> None:
        self.statusBar().showMessage(
            tr("已保存新版本；下游需重算：{steps}", steps="、".join(receipt.get("downstream_to_recompute") or [])), 8000)
        if self.cur and self.store.exists(self.cur):
            self.load_snapshot()
            self._refresh_workbench_phases()
            self._sync_phase_ui()

    def _handle_golden_personal_copy(self, request: dict) -> None:
        from ..application.derive import fork_run_with_patch
        from ..application.erp_core_demo import clone_golden_member_to_personal_job

        if not self.cur or self.worker:
            return
        src_job = self.cur
        subj = self.golden_member or ""
        src_store = self._store_for(src_job)
        session_id = self._ensure_session()
        try:
            cloned = clone_golden_member_to_personal_job(
                src_store, src_job, self.workspace, session_id, subject_id=subj
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr("创建个人分析副本"), str(exc))
            return
        self._golden_context_active = False
        self.golden_member = None
        self.cur = cloned["job_id"]
        self._workbench_sources = None
        self.wb_phase = 1
        self.load_snapshot()
        self.refresh()
        action = (request or {}).get("action")
        if action == "apply_ica":
            self.show_workbench_phase(1, attached=True)
            panel = self.wb_canvas_host.itemAt(0).widget() if self.wb_canvas_host.count() else None
            if hasattr(panel, "apply_and_save"):
                panel.apply_and_save(excluded=request.get("excluded"), confirm=False)
        elif action == "redo_ica":
            try:
                res = fork_run_with_patch(self.workspace, session_id, self.cur, request.get("patch") or {})
                self.cur = res["job_id"]
                self.refresh()
                self.run_to_gate()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, tr("重新分解 ICA"), str(exc))

    def _report_for_owner(self, owner, payload, origin=None):
        if owner != self.cur:
            QMessageBox.information(self, tr("报告选材"), tr("当前执行已切换，请先返回原执行再加入报告。"))
            return
        if origin:
            from ..report.bundle import figure_provenance

            current = self._artifact_by_id(origin["artifact_id"])
            if not current or current.get("meta", {}).get("superseded") or current["sha256"] != origin["sha256"]:
                QMessageBox.information(self, tr("报告选材"), tr("数据版本已变化，请重新发起操作"))
                return
            store = self._store_for(owner)
            identity = (store.load_config(owner) or {}).get("identity") or {}
            provenance = figure_provenance(store, owner, origin["artifact_id"],
                                          identity.get("subject_id") or identity.get("record_name"))
            payload = {**payload, "provenance": {**provenance, "source_sha256": origin["sha256"]}}
        self.add_viewer_payload_to_report(payload)

    def add_viewer_payload_to_report(self, payload: dict) -> None:
        from ..application.delivery_basket import add_basket_item

        if not self.cur:
            if self.cur_session:
                self.workspace.sessions.select(self.cur_session, "report", [payload.get("path", "")])
                self._update_delivery_badge()
                self.statusBar().showMessage(tr("已在当前对话登记交付篮图件"), 4000)
            return
        owner = self.current_basket_owner()
        store = self._store_for(self.cur)
        artifact_id = payload.get("artifact_id") or f"external:{payload.get('path')}"
        entry = {
            "artifact_id": artifact_id,
            "path": payload.get("path", ""),
            "kind": payload.get("kind", "figure"),
            "view_type": payload.get("view_type") or payload.get("kind", "figure"),
            "view_params": payload.get("view_params") or {},
            "title": payload.get("caption") or Path(payload.get("path", "figure")).name,
            "chapter": "分析图件",
            "meta": payload,
            "caption": payload.get("caption"),
            "provenance": payload.get("provenance"),
        }
        items, _changed = add_basket_item(owner, entry, home=self.user_home_root(), store=store)
        self._update_delivery_badge()
        self.statusBar().showMessage(tr("已加入当前执行的交付篮（共 {n} 项）", n=len(items)), 4000)

    def fork_processing(self, patch, owner=None):
        from ..application.derive import fork_run_with_patch

        owner = owner or self.cur
        if self.worker or self._independent_preview() or not self.cur_session or not owner:
            return
        details = self.store.load_input_manifest(owner) or {}
        record = next(iter(details.get("records", [])), {}).get("name", tr("当前记录"))
        confirm = QMessageBox.question(self, tr("派生对照版本"),
                                       tr("为 {record} 建立独立对照执行？", record=record))
        if confirm != QMessageBox.Yes:
            return
        try:
            result = fork_run_with_patch(self.workspace, self.cur_session, owner, patch)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr("派生对照版本"), str(exc))
            return
        self.cur = result["job_id"]
        self.refresh()
        self.run_to_gate()

    def open_preset_library(self):
        from .preset_library import open_library
        open_library(self)

    def _workbench_gallery_keyboard(self):
        if self._view_key == "workbench" and not isinstance(QApplication.focusWidget(), (QLineEdit, QTextEdit, QPlainTextEdit)):
            self.open_workbench_gallery()

    def _workbench_gallery_items(self, *, attached=False):
        from .artifact_rows import grouped_artifacts

        if not attached and self._independent_preview():
            return []
        gallery = []
        for _, items in grouped_artifacts((self.snap or {}).get("manifest", {}).get("artifacts", [])):
            for artifact, badge, title, summary in items:
                phase = {"CHK": 0, "ICA": 1, "EPO": 2, "RAW": 3, "RPT": 5}.get(badge, 4)
                gallery.append((phase, artifact, title, summary))
        return gallery

    @staticmethod
    def _artifact_dimension(artifact: dict) -> int | None:
        kind = artifact.get("kind")
        step = artifact.get("step")
        fkind = (artifact.get("meta") or {}).get("feature_kind")
        if kind == "metrics":
            return None  # General long table belongs to file/artifact inspector, not dimension gallery
        if kind in {"evoked", "erp"} or step in {"erp", "describe_contrast", "plot_diff_wave"} or fkind in {"erp", "dual_gfp"}:
            return 0
        if kind in {"spectral", "tfr"} or fkind in {"spectral", "tfr"}:
            return 1
        if kind == "connectivity" or fkind == "connectivity":
            return 2
        if kind == "dl_tensor":
            return 3
        if kind in {"stats", "cluster"} or step in {"stats", "study_stats", "wide_audit"}:
            return 4
        if kind == "feature":
            return 1 if "tfr" in str(artifact.get("path", "")).lower() or "spec" in str(artifact.get("path", "")).lower() else 2
        return 0 if kind == "figure" else None

    def _report_for_target_spec(self, target_spec: dict, payload: dict) -> None:
        from ..application.delivery_basket import add_basket_item
        from ..core.addressing import verify_target_spec
        from ..report.bundle import figure_provenance

        try:
            resolved = verify_target_spec(target_spec, self.store, self.golden_store)
        except (ValueError, FileNotFoundError, OSError) as exc:
            QMessageBox.information(self, tr("报告选材"), str(exc))
            return
        owner_jid = resolved["job_id"]
        vstore = resolved["store"]
        art = resolved["artifact"]
        aid = (art or {}).get("artifact_id") or target_spec.get("artifact_id") or f"external:{resolved['path']}"
        identity = (vstore.load_config(owner_jid) or {}).get("identity") or {}
        provenance = {}
        if art:
            provenance = figure_provenance(
                vstore, owner_jid, aid, identity.get("subject_id") or identity.get("record_name")
            )
            provenance["source_sha256"] = resolved["sha256"]
        view_params = dict(target_spec.get("view_spec") or {})
        view_params.update(payload.get("view_params") or {})
        if not view_params.get("channel") and self.workbench_channel():
            view_params["channel"] = self.workbench_channel()
        entry = {
            "artifact_id": aid,
            "path": payload.get("path") or (art or {}).get("path") or str(resolved["path"]),
            "kind": payload.get("kind") or (art or {}).get("kind") or "figure",
            "view_type": payload.get("view_type") or (art or {}).get("kind") or "figure",
            "view_params": view_params,
            "title": payload.get("caption") or (art or {}).get("meta", {}).get("caption") or Path(str(resolved["path"])).name,
            "chapter": "分析图件",
            "meta": payload,
            "caption": payload.get("caption"),
            "provenance": provenance,
            "target_spec": dict(target_spec, sha256=resolved["sha256"]),
        }
        b_owner = self._job_basket_owner(owner_jid, store=vstore)
        items, _changed = add_basket_item(b_owner, entry, home=self.user_home_root(), store=vstore)
        self._update_delivery_badge()
        self.statusBar().showMessage(tr("已加入 {owner} 交付篮（共 {n} 项）", owner=owner_jid, n=len(items)), 4000)

    def _add_workbench_asset(self):
        from ..application.delivery_basket import add_basket_item
        if self._independent_preview():
            QMessageBox.information(self, tr("交付篮"), tr("独立只读查看请先返回所属执行或示范成员再加入交付篮。"))
            return
        spec = getattr(self, "_active_target_spec", None)
        if spec and spec.get("job_id") == self.cur and spec.get("artifact_id"):
            self._report_for_target_spec(spec, {"caption": Path(str(spec.get("path") or spec["artifact_id"])).name})
            return
        owner = self.current_basket_owner()
        home = self.user_home_root()
        store = self._store_for(self.cur)
        if self._golden_context_active and self.golden_demo:
            entry = self._build_golden_basket_entry()
            if entry is None:
                return
            items, _added = add_basket_item(owner, entry, home=home, store=store)
            self._update_delivery_badge()
            self.statusBar().showMessage(tr("已加入交付篮：{title}（共 {n} 项）", title=entry["title"], n=len(items)), 4000)
            return
        item = self.wb_result_list.currentItem()
        if self.cur and item and item.data(Qt.UserRole):
            self.add_to_report_id(item.data(Qt.UserRole))
        elif self.cur:
            self.open_delivery_center(0)

    def _build_golden_basket_entry(self) -> dict | None:
        branch = self.golden_pane.branch.currentData() or "mean"
        subj_label = self.golden_member or tr("整批总览")
        if self.wb_phase == 4 and self.golden_dimension == 0:
            channel = self.golden_pane.channel.currentData()
            if not channel:
                QMessageBox.warning(self, tr("入交付篮"), tr("当前视图没有选定导联。"))
                return None
            compare_ch = self.golden_pane.compare_channel.currentData()
            params = {"channel": channel, "branch": branch, **({"compare_channel": compare_ch} if compare_ch else {})}
            return {
                "artifact_id": f"golden-erp:{self.golden_member or 'cohort'}:{channel}:{branch}",
                "kind": "erp",
                "view_type": "golden_erp",
                "view_params": params,
                "title": f"{subj_label} · {channel} · ERP",
                "chapter": "分析图件",
            }
        if self.wb_phase == 4 and self.golden_dimension in (1, 2, 5):
            panel = self.golden_other_layout.itemAt(0).widget() if self.golden_other_layout.count() else None
            # Support Stage 5B container wrapping an active FeatureViewer
            inner = getattr(panel, "active_viewer", lambda: panel)() if panel is not None else None
            if inner is None or not hasattr(inner, "kind"):
                QMessageBox.warning(self, tr("入交付篮"), tr("当前视图尚未加载可交付图件。"))
                return None
            state = inner.view_state() if hasattr(inner, "view_state") else {}
            kind = getattr(inner, "kind", "feature")
            channel = state.get("channel") or ""
            params = {**state, "branch": branch}
            view_type = f"feature_{kind}"
            title = f"{subj_label} · {channel or kind} · {kind.upper()}"
            if kind == "spectral":
                title = f"{subj_label} · {channel or 'PSD'} · {tr('频谱')}"
            elif kind == "tfr":
                method = state.get("method", "tfr").upper()
                title = f"{subj_label} · {channel or ''} · {method}".strip(" ·")
            return {
                "artifact_id": f"golden-{kind}:{self.golden_member or 'cohort'}:{channel}:{branch}",
                "kind": kind,
                "view_type": view_type,
                "view_params": params,
                "title": title,
                "chapter": "分析图件",
            }
        if self.cur and (item := self.wb_result_list.currentItem()) and item.data(Qt.UserRole):
            aid = item.data(Qt.UserRole)
            art = self._owned_artifact(self.cur, aid)
            if art:
                return {
                    "artifact_id": aid,
                    "path": art["path"],
                    "kind": art["kind"],
                    "view_type": art["kind"],
                    "view_params": {"channel": self.workbench_channel() or "", "branch": branch},
                    "title": f"{subj_label} · {Path(art['path']).name}",
                    "chapter": "分析图件",
                }
        QMessageBox.information(self, tr("入交付篮"), tr("请先在波形、特征图件或左侧产物清单中选中可交付项。"))
        return None

    def open_workbench_gallery(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("当前对象的视图画廊"))
        layout = QVBoxLayout(dialog)
        choices = QListWidget()
        choices.setSpacing(3)
        layout.addWidget(choices)
        active_dim = 1 if self.golden_dimension == 5 else self.golden_dimension
        if self._golden_context_active and not self._independent_preview():
            from .golden_erp import gallery
            for name, key in gallery(self):
                item = QListWidgetItem(name, choices)
                item.setData(Qt.UserRole + 1, key)
        else:
            for phase, artifact, title, summary in self._workbench_gallery_items():
                if phase != self.wb_phase or artifact["kind"] == "report":
                    continue
                if phase == 4:
                    adim = self._artifact_dimension(artifact)
                    if adim is None or adim != active_dim:
                        continue
                label = " · ".join(filter(None, (title, summary)))
                item = QListWidgetItem(label, choices)
                item.setData(Qt.UserRole, artifact["artifact_id"])
        if not choices.count() and self._independent_preview() and self.viewing_target:
            item = QListWidgetItem(tr("重新打开当前独立视图"), choices)
            item.setData(Qt.UserRole, str(self.viewing_target[0]))
        if not choices.count():
            layout.addWidget(QLabel(tr("当前维度或阶段没有可直接打开的视图（历史长表请在右侧「文件与中间产物」查看）")))
        choices.itemDoubleClicked.connect(lambda *_: dialog.accept())
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_open = QPushButton(tr("打开"))
        btn_open.setObjectName("primary")
        btn_open.setEnabled(choices.count() > 0)
        btn_open.clicked.connect(dialog.accept)
        btn_cancel = QPushButton(tr("取消"))
        btn_cancel.clicked.connect(dialog.reject)
        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)
        choices.setCurrentRow(0)
        if dialog.exec() and choices.currentItem():
            item = choices.currentItem()
            if key := item.data(Qt.UserRole + 1):
                from .golden_erp import open_gallery_item
                open_gallery_item(self, key)
                return
            selected = item.data(Qt.UserRole)
            self._remember_gallery_return(item.text())
            if self._independent_preview():
                self.open_path_viewer(selected, embed=True, standalone=True)
            else:
                self.open_artifact_by_id(selected)

    def _remember_gallery_return(self, target_name: str) -> None:
        self._remember_golden_feature_state()
        self._gallery_return_ctx = {
            "phase": self.wb_phase,
            "dimension": self.golden_dimension,
            "member": self.golden_member,
            "golden": self._golden_context_active,
        }
        subj = self.golden_member or (self.cur or tr("当前对象"))
        if hasattr(self, "wb_return_ctx_bar"):
            self.wb_return_ctx_label.setText(tr("当前正在核查：{subj} · {target}", subj=subj, target=target_name))
            self.wb_return_ctx_bar.show()

    def _restore_gallery_return(self) -> None:
        ctx = self._gallery_return_ctx
        self._gallery_return_ctx = None
        if hasattr(self, "wb_return_ctx_bar"):
            self.wb_return_ctx_bar.hide()
        if not ctx:
            return
        self.wb_phase = ctx["phase"]
        self.golden_dimension = ctx["dimension"]
        self._sync_phase_ui()
        if ctx["golden"]:
            self._show_golden_stage()
        else:
            self.show_workbench_phase(self.wb_phase)

    def _on_right_toggle_clicked(self, checked: bool) -> None:
        if getattr(self, "_view_key", "chat") == "chat":
            if checked:
                runs = []
                if self.cur_session and not self._is_golden_session():
                    runs = (self.workspace.sessions.get(self.cur_session) or {}).get("runs") or []
                target_jid = self.cur or (runs[-1]["job_id"] if runs else None)
                self._show_details(target_jid, tab_index=3)
            else:
                self.chat_right_frame.hide()
                if hasattr(self, "btn_detail"):
                    self.btn_detail.setChecked(False)
            return
        self._wb_right_user_pinned = bool(checked)
        self.wb_right.setVisible(bool(checked))
        if checked and hasattr(self, "wb_splitter"):
            sizes = self.wb_splitter.sizes()
            if len(sizes) >= 3 and sizes[2] < 160:
                total = max(900, sum(sizes))
                self.wb_splitter.setSizes([max(190, sizes[0]), max(400, total - max(190, sizes[0]) - 300), 300])

    def _apply_auto_right_inspector(self) -> None:
        if not hasattr(self, "wb_right"):
            return
        if self._wb_right_user_pinned is not None:
            want_visible = bool(self._wb_right_user_pinned)
        else:
            # Auto-collapse right inspector on dense plotting views (Stage 2 ICA, Stage 3 QC, or member A/B/C)
            dense = (self.wb_phase in (1, 2)) or (
                self.wb_phase == 4 and self.golden_member is not None and self.golden_dimension in (0, 1, 2, 5)
            )
            want_visible = not dense
        if not (self.wb_right.isHidden() and self.wb_left.isHidden()):
            self.wb_right.setVisible(want_visible)
        if hasattr(self, "wb_right_toggle"):
            self.wb_right_toggle.blockSignals(True)
            self.wb_right_toggle.setChecked(self.wb_right.isVisible())
            self.wb_right_toggle.blockSignals(False)

    def _sync_phase_ui(self, available=None):
        if self._golden_context_active and not self._independent_preview():
            available = range(5)
        for phase, button in enumerate(self.wb_phase_buttons):
            button.setChecked(phase == self.wb_phase)
            if available is not None:
                button.setEnabled(phase in available)
        self.wb_dimensions.setVisible(self.wb_phase == 4)
        active_dim = 1 if self.golden_dimension == 5 else self.golden_dimension
        cfg_cur = (self.snap or {}).get("config") or {}
        goal = str(cfg_cur.get("analysis_goal") or "")
        down = set(cfg_cur.get("downstream_analyses") or [])
        delivs = set(cfg_cur.get("requested_deliverables") or [])
        scoped = bool(goal and not self._golden_context_active)
        dim_visible = (
            bool(goal == "erp" or "erp" in down or "erp_figures" in delivs),
            bool(goal in {"motor_imagery", "tfr", "resting"} or ({"mi_erd_ers", "tfr", "psd"} & down)),
            bool(goal == "connectivity" or "wpli" in down),
            bool(goal == "motor_imagery" or "tensor" in delivs),
            bool(goal == "erp" or "study_stats" in down or ({"stats_table", "word_report"} & delivs)),
        )
        for index, button in enumerate(self.wb_dimension_buttons):
            button.setChecked(index == active_dim)
            if scoped and index < len(dim_visible):
                button.setVisible(dim_visible[index] or not any(dim_visible))
            else:
                button.setVisible(True)
        self._apply_auto_right_inspector()

    def open_golden_demo(self, directory=None):
        from ..application.erp_core_demo import demo_tier, discover_golden_demo, read_demo
        if self.worker or self.batch_resume.waiting or (getattr(self, "feature_worker", None) and self.feature_worker.isRunning()):
            self.statusBar().showMessage(tr("请等待执行暂停后再切换示范目录"), 4000)
            return False
        if directory is None:
            saved = self.settings.value("goldenDemo/directory", "", type=str)
            root, demo, tier = discover_golden_demo(saved or None, local_store_root=self.store.root)
            if root is None:
                chosen = QFileDialog.getExistingDirectory(self, tr("选择 ERP CORE 五人示范目录"))
                if not chosen:
                    return False
                directory = chosen
        else:
            root = demo = None
        if directory is not None:
            root = Path(directory).resolve()
            try:
                demo = read_demo(root)
                tier = demo_tier(root)
            except (OSError, ValueError, KeyError) as exc:
                QMessageBox.warning(self, tr("ERP CORE · P3 五人示范"), str(exc))
                return False
        self._remember_workbench_view()
        self.golden_demo, self.golden_root = demo, root
        self.golden_store = JobStore(root)
        self.golden_tier = tier
        self.golden_member = None
        self._golden_context_active = True
        self._workbench_sources = None
        self._golden_recent = []
        self.cur_session = self.golden_session_id
        self.cur = None
        self.viewing_target = None
        self.wb_phase = 4
        self.golden_dimension = 0
        self.settings.setValue("goldenDemo/directory", str(root))
        self.select_view("workbench")
        self.load_snapshot()
        self._show_golden_stage()
        return True

    def rebuild_golden_demo(self):
        from .golden_erp import GoldenRebuild
        if self._golden_rebuild is not None:
            return
        source = QFileDialog.getExistingDirectory(self, tr("选择五份 ICA 前 EEGLAB 源记录所在目录"))
        if not source:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("选择新的仓外示范输出目录"))
        if not folder:
            return
        destination = Path(folder).resolve()
        if destination.is_relative_to(ROOT) or any(destination.iterdir()):
            QMessageBox.warning(self, tr("ERP CORE · P3 五人示范"), tr("请使用仓外的空目录，以保留此前的示范结果。"))
            return
        worker = self._golden_rebuild = GoldenRebuild(source, destination, self)
        worker.result.connect(self._golden_rebuild_result)
        worker.finished.connect(worker.deleteLater)
        self.statusBar().showMessage(tr("正在重跑五人示范…"))
        worker.start()

    def _golden_rebuild_result(self, destination, error):
        self._golden_rebuild = None
        if error:
            QMessageBox.warning(self, tr("ERP CORE · P3 五人示范"), error)
        else:
            from ..application.erp_core_demo import sanitize_demo_tree
            self.open_golden_demo(destination)
            self.statusBar().showMessage(tr("已保存：{path}", path=destination), 8000)

    def _remember_golden_feature_state(self) -> None:
        if not (self._golden_context_active and self.golden_member and self.wb_phase == 4 and self.golden_other_layout.count()):
            return
        panel = self.golden_other_layout.itemAt(0).widget()
        if panel is None:
            return
        dim = 1 if self.golden_dimension == 5 else self.golden_dimension
        if hasattr(panel, "active_viewer"):
            inner = panel.active_viewer()
            mode = panel.active_mode() if hasattr(panel, "active_mode") else "spectral"
            if inner is not None and hasattr(inner, "view_state"):
                self._wb_golden_feature_states[(self.golden_member, 1, mode)] = inner.view_state()
                self._wb_golden_feature_states[(self.golden_member, 1, "_mode")] = mode
        elif hasattr(panel, "view_state"):
            self._wb_golden_feature_states[(self.golden_member, dim)] = panel.view_state()

    def _show_golden_member(self, subject):
        if not self.golden_demo or self.worker:
            return
        self._golden_context_active = True
        self.cur_session = self.golden_session_id
        current = self.wb_canvas_host.itemAt(0).widget() if self.wb_canvas_host.count() else None
        if getattr(current, "dirty", False):
            if QMessageBox.question(self, tr("切换预览"), tr("当前标注尚未保存，放弃修改并切换记录？"),
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            current.dirty = False
        self._remember_workbench_view()
        self._remember_golden_feature_state()
        self.golden_pane.remember()
        record = next((m for m in self.golden_demo["members"] if m["subject_id"] == subject), None)
        self.golden_member = subject
        if subject:
            self._golden_recent = [subject, *(s for s in self._golden_recent if s != subject)][:5]
        self._workbench_sources = None
        self.cur = record["job_id"] if record else None
        self.viewing_target = None
        self.load_snapshot()
        self._show_golden_stage()

    def _golden_canvas(self, widget):
        host = self.golden_other_layout
        while host.count():
            old = host.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        host.addWidget(widget)
        self.wb_canvas_stack.setCurrentWidget(self.golden_other)

    def _show_golden_stage(self):
        from ..application.erp_core_demo import SUBJECTS, demo_path, demo_tier, load_sensor_coords
        from .golden_erp import group_table
        self._sync_phase_ui()
        member = self.golden_member
        tier = self.golden_tier if self.golden_root else demo_tier(self.golden_root)
        self.wb_member_bar.setVisible(member is not None)
        self.wb_back_to_group.setVisible(member is not None)
        self.wb_previous_member.setVisible(member is not None)
        self.wb_next_member.setVisible(member is not None)
        if member:
            self.wb_previous_member.setEnabled(member != SUBJECTS[0])
            self.wb_next_member.setEnabled(member != SUBJECTS[-1])
            self.wb_member_label.setText(tr("当前成员 · {subject}", subject=member))
        self.wb_run_selector.hide()
        self.golden_context.setText(f"ERP CORE · P3 · {member or tr('整批总览')}")
        self._set_state_chip(tr("演示策略；待人工审签"), "chipWait")
        self.state_chip.show()
        self.golden_context.show()
        self.wb_next.hide()
        self.wb_focus.hide()
        self._sync_golden_single_selection()
        if self.wb_phase == 4 and self.golden_dimension == 0:
            self.wb_canvas_stack.setCurrentWidget(self.golden_pane)
            coords = load_sensor_coords(self.golden_root, member) if member else {}
            self.golden_pane.bind(self.golden_root, self.golden_demo, member, coords)
        elif member and self.wb_phase < 4:
            if tier != "full_local":
                self._golden_canvas(QLabel(tr("当前使用随包内置派生结果；阶段 1–4 连续/ICA/分段查看请使用本地完整示范包或本地源数据重跑。")))
            else:
                self.show_workbench_phase(self.wb_phase, attached=True)
                self.wb_next.hide()
                self.wb_focus.hide()
                self._set_state_chip(tr("演示策略；待人工审签"), "chipWait")
        elif self.wb_phase == 4 and self.golden_dimension == 3 and not member:
            if tier != "full_local" or not self.golden_demo.get("dl"):
                self._golden_canvas(QLabel(tr("当前随包内置派生结果未包含原始试次 DL 张量包。")))
            else:
                from .evidence_viewers import DlTensorViewer
                self._golden_canvas(DlTensorViewer(demo_path(self.golden_root, self.golden_demo["dl"])))
        elif member and self.wb_phase == 4 and self.golden_dimension in (1, 2, 5):
            if tier != "full_local":
                self._golden_canvas(QLabel(tr("当前使用随包内置派生结果；成员频域/网络特征需本地完整示范资源。")))
            elif self.golden_dimension in (1, 5):
                record = next(item for item in self.golden_demo["members"] if item["subject_id"] == member)
                saved_mode = self._wb_golden_feature_states.get((member, 1, "_mode"))
                default_mode = "tfr" if getattr(self, "_golden_prefer_tfr", False) else (saved_mode or "spectral")
                self._golden_prefer_tfr = False
                self._show_golden_spectral_tfr_host(record, default_mode=default_mode)
                return
            else:
                from .feature_viewers import FeatureViewer
                record = next(item for item in self.golden_demo["members"] if item["subject_id"] == member)
                path = record.get("features", {}).get("connectivity")
                if path:
                    panel = FeatureViewer(demo_path(self.golden_root, path), job_id=self.cur, store=self._store_for(self.cur))
                    self._golden_canvas(panel)
                    saved_state = self._wb_golden_feature_states.get((member, 2))
                    if saved_state is not None and hasattr(panel, "restore_view_state"):
                        panel.restore_view_state(saved_state)
                    channel = getattr(self, "_golden_feature_channel", None)
                    for name in ("channel", "roi"):
                        control = panel.controls.get(name)
                        if isinstance(control, QComboBox) and control.findData(channel) >= 0:
                            control.setCurrentIndex(control.findData(channel))
                    return
                self._golden_canvas(QLabel(tr("当前阶段没有已生成的视图")))
        else:
            self._golden_canvas(group_table(self))
        self.wb_bind_golden_inspector()
        self._update_delivery_badge()

    def _show_golden_spectral_tfr_host(self, record: dict, default_mode: str = "spectral") -> None:
        from ..application.erp_core_demo import demo_path
        from .feature_viewers import FeatureViewer

        feats = record.get("features") or {}
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        bar = QHBoxLayout()
        sub_holder = QVBoxLayout()
        sub_holder.setContentsMargins(0, 0, 0, 0)
        buttons = {}
        active_box = {"viewer": None, "mode": default_mode}

        def select_sub(mode: str):
            prev_viewer = active_box.get("viewer")
            prev_mode = active_box.get("mode")
            if prev_viewer is not None and prev_mode and hasattr(prev_viewer, "view_state"):
                self._wb_golden_feature_states[(self.golden_member, 1, prev_mode)] = prev_viewer.view_state()
            active_box["mode"] = mode
            for k, b in buttons.items():
                b.setChecked(k == mode)
            while sub_holder.count():
                old = sub_holder.takeAt(0).widget()
                if old:
                    old.hide()
                    old.deleteLater()
            key = "spectral" if mode == "spectral" else "tfr"
            rel = feats.get(key)
            if not rel:
                active_box["viewer"] = None
                sub_holder.addWidget(QLabel(tr("当前阶段没有已生成的视图")))
                return
            panel = FeatureViewer(demo_path(self.golden_root, rel), job_id=self.cur, store=self._store_for(self.cur))
            active_box["viewer"] = panel
            if mode == "itpc" and "method" in panel.controls:
                idx = panel.controls["method"].findData("itpc")
                if idx >= 0:
                    panel.controls["method"].setCurrentIndex(idx)
            saved_st = self._wb_golden_feature_states.get((self.golden_member, 1, mode))
            if saved_st is not None and hasattr(panel, "restore_view_state"):
                panel.restore_view_state(saved_st)
            channel = getattr(self, "_golden_feature_channel", None)
            if channel:
                for cname in ("channel", "roi"):
                    ctrl = panel.controls.get(cname)
                    if isinstance(ctrl, QComboBox):
                        idx = ctrl.findData(channel)
                        if idx < 0:
                            idx = next((i for i in range(ctrl.count())
                                        if str(ctrl.itemData(i) or "").casefold() == str(channel).casefold()), -1)
                        if idx >= 0:
                            ctrl.setCurrentIndex(idx)
            sub_holder.addWidget(panel)

        container.active_viewer = lambda: active_box["viewer"]
        container.active_mode = lambda: active_box["mode"]
        container._select_sub = select_sub
        for mode_key, label in (("spectral", N_("频谱 PSD")), ("tfr", N_("时频 TFR")), ("itpc", N_("ITPC 相位锁定"))):
            btn = self._i18n_button(label)
            btn.setObjectName("phasePill")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, m=mode_key: select_sub(m))
            buttons[mode_key] = btn
            bar.addWidget(btn)
        bar.addStretch(1)
        lay.addLayout(bar)
        lay.addLayout(sub_holder, 1)
        self._golden_canvas(container)
        select_sub(default_mode)
        self.wb_bind_golden_inspector()
        self._update_delivery_badge()

    def wb_bind_golden_inspector(self):
        if not self.golden_member:
            self.wb_params.setRowCount(0)
            for key, value in ((tr("执行 ID"), self.golden_demo["study_id"]),
                               (tr("采样率"), "256 Hz"), (tr("分段窗口"), "−200 … +800 ms"),
                               (tr("复核状态"), tr("演示策略；待人工审签"))):
                row = self.wb_params.rowCount(); self.wb_params.insertRow(row)
                self.wb_params.setItem(row, 0, QTableWidgetItem(key))
                self.wb_params.setItem(row, 1, QTableWidgetItem(value))
            self.wb_params.resizeRowsToContents()
            self.wb_conditions.clear(); self.wb_events.clear()
            for source, (condition, codes) in zip((N_("靶刺激"), N_("非靶刺激")), self.golden_demo["conditions"].items()):
                self.wb_conditions.addItem(f"{tr(source)} · {', '.join(codes)}")  # i18n: dynamic
                count = sum(entry["conditions"][condition]["raw_markers"] for entry in self.golden_demo["members"])
                self.wb_events.addItem(f"{tr(source)} · {count}")  # i18n: dynamic
        else:
            row = self.wb_params.rowCount(); self.wb_params.insertRow(row)
            self.wb_params.setItem(row, 0, QTableWidgetItem(tr("复核状态")))
            self.wb_params.setItem(row, 1, QTableWidgetItem(tr("演示策略；待人工审签")))
            self.wb_params.resizeRowsToContents()
        if self.golden_member and self.wb_phase == 0:
            row = self.wb_params.rowCount(); self.wb_params.insertRow(row)
            self.wb_params.setItem(row, 0, QTableWidgetItem(tr("源数据已有处理")))
            self.wb_params.setItem(row, 1, QTableWidgetItem(tr("事件延迟校正、256 Hz 降采样、单极重参考及高通滤波")))
            self.wb_params.resizeRowsToContents()

    def _select_dimension(self, dimension):
        self.golden_pane.remember()
        self._remember_golden_feature_state()
        self.golden_dimension = dimension
        self._sync_phase_ui()
        if self._golden_context_active and not self._independent_preview():
            self._show_golden_stage()
            return
        kind = {0: "erp", 1: "spectral", 2: "connectivity", 3: "dl_tensor", 4: "stats"}[dimension]
        candidates = [a for phase, a, *_ in self._workbench_gallery_items() if phase == 4 and
                      kind in (a["kind"], a["step"], a.get("meta", {}).get("feature_kind"))]
        if candidates:
            self.open_artifact_by_id(candidates[-1]["artifact_id"])
        else:
            self.statusBar().showMessage(tr("当前阶段没有已生成的视图"), 4000)

    def _open_golden_channel_evidence(self, channel, dimension):
        self._golden_feature_channel = channel
        if dimension == -1:
            path = self._store_for(self.cur).active_path(self.cur, "epochs")
            if path and self.open_path_viewer(str(path), embed=True):
                panel = self.wb_canvas_host.itemAt(0).widget()
                panel.open_trial_image(channel)
        else:
            self._golden_prefer_tfr = (dimension == 1)
            self._select_dimension(dimension)

    def _sync_golden_single_selection(self):
        model = self.wb_records
        chosen = self.golden_member or "group"
        for index in range(model.count()):
            row = model.item(index)
            if row.data(Qt.UserRole + 4) == chosen:
                model.setCurrentItem(row)
                return

    def _step_member(self, direction):
        if self._golden_context_active and self.golden_member:
            from ..application.erp_core_demo import SUBJECTS
            index = SUBJECTS.index(self.golden_member) + direction
            if 0 <= index < len(SUBJECTS):
                self._show_golden_member(SUBJECTS[index])
            return
        current = self.wb_run_selector.currentIndex()
        target = current + direction
        if current >= 0 and 0 <= target < self.wb_run_selector.count():
            self.wb_run_selector.setCurrentIndex(target)

    def _refresh_workbench_phases(self):
        available = {p for p, *_ in self._workbench_gallery_items() if p < 5}
        if self._independent_preview() or not available:
            available = {self.wb_phase}
        from .artifact_rows import PHASE_LABELS

        choices = tuple(sorted(available))
        options = (choices, get_lang())
        selector = self.wb_phase_selector
        if options != self._wb_phase_options:
            self._wb_phase_options = options
            selector.blockSignals(True)
            selector.clear()
            for phase in choices:
                selector.addItem(tr(PHASE_LABELS[phase]), phase)  # i18n: dynamic
            selector.setCurrentIndex(selector.findData(self.wb_phase))
            selector.blockSignals(False)
        self._sync_phase_ui(available)
        if self._golden_context_active:
            return
        count, index = self.wb_run_selector.count(), self.wb_run_selector.currentIndex()
        self.wb_member_bar.setVisible(count > 1)
        self.wb_back_to_group.hide()
        self.wb_member_label.setText("")
        self.wb_previous_member.setVisible(count > 1)
        self.wb_next_member.setVisible(count > 1)
        self.wb_previous_member.setEnabled(index > 0 and not self.worker)
        self.wb_next_member.setEnabled(0 <= index < count - 1 and not self.worker)

    def show_workbench_phase(self, phase, *, attached=False):
        if phase is None:
            return
        self.wb_phase = phase
        self._sync_phase_ui()
        if self._golden_context_active and not self._independent_preview() and not attached:
            self._show_golden_stage()
            return
        self.wb_phase_selector.setCurrentIndex(self.wb_phase_selector.findData(phase))
        candidates = [artifact for p, artifact, *_ in self._workbench_gallery_items(attached=attached) if p == phase]
        if phase == 3 and self.cur and self.snap and (not candidates or
                self._wb_phase_sources.get((self.cur, 3)) == 'input_raw'):
            paths, _ = self._continuous_sources(self.cur)
            if paths.get('raw'):
                self.open_path_viewer(str(paths['raw']), embed=True)
                return
        if not candidates:
            self.statusBar().showMessage(tr("当前阶段没有已生成的视图"), 4000)
            return
        previous = self._wb_phase_sources.get((self.cur, phase))
        active = self._store_for(self.cur).active_id(self.cur, {1: "ica_fit", 2: "epochs", 3: "raw"}.get(phase, "raw"))
        preferred = next((a for a in reversed(candidates) if a["artifact_id"] == previous), None)
        if not preferred and phase == 2:
            preferred = next((a for a in reversed(candidates) if a["step"] == "epoch_quality"), None)
        preferred = preferred or next((a for a in candidates if a["artifact_id"] == active), candidates[-1])
        self.open_artifact_by_id(preferred["artifact_id"])

    def workbench_step(self, key: str) -> None:
        if key.startswith("phase_"):
            self.show_workbench_phase(int(key[-1]))
        elif key == "read":
            self.workbench_open_file()
        elif key == "config":
            self.workbench_config()
        elif key == "presets":
            self.open_preset_library()
        elif key == "input_review":
            self.select_view("review")
        elif key == "preprocess":
            self.run_to_gate(max_steps=1 if self._current_mode() == "manual" else 50)
        elif key == "artifact":
            self.select_view("review")
        elif key == "epochs":
            artifact = next((a for a in (self.snap or {}).get("manifest", {}).get("artifacts", [])
                             if a["kind"] == "epochs"), None)
            if artifact:
                store = self._store_for(self.cur)
                self.open_path_viewer(str(store.job_dir(self.cur) / "work" / artifact["path"]), embed=True)
            else:
                self.run_to_gate(max_steps=1 if self._current_mode() == "manual" else 50)
        elif key == "analysis":
            if self.snap and self.snap["plan"]["intent"] == "wide_table_stats":
                self._wb_next_clicked()
            else:
                self.select_view("spec" if self.snap and self.snap.get("spec") else "results")
        elif key == "wide_stats":
            self.configure_wide_stats()
        elif key == "output":
            if self.snap and self.snap["plan"]["intent"] == "wide_table_stats":
                self.select_view("results")
            else:
                self.open_delivery_center(0)

    def configure_wide_stats(self, *, revise=False) -> None:
        from ..application.wide_stats import create_execution
        from .wide_stats_dialog import WideStatsDialog

        if self.worker:
            return
        session_id = self._ensure_session()
        session = self.workspace.sessions.get(session_id)
        source = getattr(self, "_wb_wide_source", None) or session["draft"].get("input")
        previous, candidates = None, []
        if revise and self.snap and self.snap["plan"]["intent"] == "wide_table_stats":
            previous = self.snap["plan"]["steps"][0]["params"]["request"]
        elif source:
            p = Path(source)
            if p.is_dir():
                candidates = sorted(p.glob("*.csv"))
            elif p.is_file() and p.suffix.lower() == ".csv":
                candidates = [p]
        dialog = WideStatsDialog(self, candidates=candidates, request=previous)
        if not dialog.exec():
            return
        run = create_execution(self.workspace, session_id, "手动配置宽表统计", dialog.request, manual=True)
        self.cur = run["job_id"]
        self.run_queue.clear()
        self.refresh()
        self.run_to_gate(max_steps=1)

    def _toggle_workbench_conversation(self, opened: bool) -> None:
        if opened and self._independent_preview():
            self.wb_conversation_toggle.setChecked(False)
            return
        if opened:
            self._chat_sizes_before_dock = self.chat_split.sizes()
            self.wb_conversation_layout.addWidget(self.chat_main, 1)
            self.wb_conversation.show()
            self.chat_main.show()
            self.chat_input.setFocus()
        elif self.chat_split.indexOf(self.chat_main) < 0:
            self.chat_split.insertWidget(1, self.chat_main)
            self.chat_split.setSizes(self._chat_sizes_before_dock)
            self.chat_main.show()
            self.wb_conversation.hide()
        self._refresh_chat()

    def toggle_workbench_canvas(self) -> None:
        self._wb_user_panel_choice = True
        hidden = self.wb_right.isHidden() and self.wb_left.isHidden()
        self.wb_left.setVisible(hidden)
        if hidden:
            right_open = self._wb_right_user_pinned if self._wb_right_user_pinned is not None else True
            self.wb_right.setVisible(right_open)
        else:
            self.wb_right.setVisible(False)
        self._sync_wb_max_label()
        if hasattr(self, "wb_right_toggle"):
            self.wb_right_toggle.blockSignals(True)
            self.wb_right_toggle.setChecked(self.wb_right.isVisible())
            self.wb_right_toggle.blockSignals(False)

    def _sync_wb_max_label(self) -> None:
        """Canvas-only toggle label follows pane visibility, never its own text."""
        if not hasattr(self, "wb_max"):
            return
        hidden = self.wb_right.isHidden() and self.wb_left.isHidden()
        self.wb_max.setText(tr("恢复面板") if hidden else tr("专注画布"))

    def _responsive_workbench(self) -> None:
        # Keep panes available while the user resizes them; canvas focus is an
        # explicit toggle so a window resize cannot silently hide a work area.
        return

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._responsive_workbench()
        if getattr(self,"detail_job",None) and self.chat_right_frame.isVisible():
            self._place_detail_drawer()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._responsive_workbench)

    def stop_chat_activity(self):
        from .chat_progress import activity
        kind, worker = activity(self)
        if kind == "run":
            self.stop_run()
        elif kind == "delivery":
            from ..runtime.coordinator import SessionCoordinator
            worker.stopping = True
            SessionCoordinator(self.workspace, worker.session_id).request_stop()
            self._refresh_chat()
        elif kind == "chat":
            worker.stopping = True
            worker.requestInterruption()
            self._refresh_chat()

    def stop_run(self) -> None:
        if self.worker and self.worker.job_id:
            self.worker.stopping = True
            self.run_queue.clear()
            if self.worker.session_id:
                from ..runtime.coordinator import SessionCoordinator
                control = SessionCoordinator(self.workspace, self.worker.session_id)
                control.change("runtime.stop_requested", lambda s, _: s.update(stop_requested=True, phase="stopping",
                    active_job_ids=[self.worker.job_id, *[j for j in s.get("pending_job_queue", []) if j != self.worker.job_id]]))
            else:
                self.runner.request_cancel(self.worker.job_id)
            self.statusBar().showMessage(tr("正在停止，将在当前步骤结束后保存进度。"), 6000)
            self.load_snapshot()

    def _sessions_disk_sig(self) -> tuple[tuple[str, int], ...]:
        sess_root = self.workspace.sessions.root
        if not sess_root.exists():
            return ()
        sig = []
        for child in sorted(sess_root.iterdir()):
            meta = child / "session.json"
            if child.is_dir() and meta.is_file():
                try:
                    sig.append((child.name, meta.stat().st_mtime_ns))
                except OSError:
                    pass
        return tuple(sig)

    def _init_fs_watcher(self) -> None:
        self._step_timer = QTimer(self)
        self._step_timer.setSingleShot(True)
        self._step_timer.setInterval(150)
        self._step_timer.timeout.connect(self._refresh_running_step)
        self._fs_timer = QTimer(self)
        self._fs_timer.setSingleShot(True)
        self._fs_timer.setInterval(150)
        self._fs_timer.timeout.connect(self._on_fs_sync)
        self._fs_watcher = QFileSystemWatcher(self)
        self._fs_watcher.directoryChanged.connect(lambda _p: self._fs_timer.start())
        self._fs_watcher.fileChanged.connect(lambda _p: self._fs_timer.start())
        self._sync_watched_dirs()
        self._last_fs_sig = self._sessions_disk_sig()

    def _sync_watched_dirs(self) -> None:
        watcher = getattr(self, "_fs_watcher", None)
        if watcher is None:
            return
        targets: list[str] = []
        sess_root = self.workspace.sessions.root
        if sess_root.exists():
            targets.append(str(sess_root))
            for child in list(sess_root.iterdir())[:60]:
                if child.is_dir():
                    targets.append(str(child))
        existing_dirs = set(watcher.directories())
        to_add = [p for p in targets if p not in existing_dirs]
        if to_add:
            watcher.addPaths(to_add)

    def _on_fs_sync(self) -> None:
        if self.worker:
            return
        if self.snap and self.cur and not self._store_for(self.cur).exists(self.cur):
            return
        self._sync_watched_dirs()
        sig = self._sessions_disk_sig()
        if sig == getattr(self, "_last_fs_sig", None):
            return
        self._last_fs_sig = sig
        self.refresh()

    def _append_audit_receipt(self, gate: str, decision: str, detail: str = "", job_id: str | None = None) -> None:
        if not self.cur_session or self._is_golden_session(self.cur_session):
            return
        from .chat_timeline import gate_label
        jid = job_id or self.cur or ""
        glabel = gate_label(gate) or gate
        suffix = f"：{detail}" if detail else ""
        msg = tr("已记录人工审签：{gate} · {decision}（任务 {job_id}）{detail}",
                 gate=glabel, decision=decision, job_id=jid or "—", detail=suffix)
        try:
            self.workspace.sessions.add_message(self.cur_session, "agent", msg)
        except Exception:
            pass

    def _refresh_workbench_review_bar(self, independent: bool) -> None:
        bar = getattr(self, "wb_review_bar", None)
        buttons = getattr(self, "wb_review_buttons", None)
        if bar is None or not buttons:
            return
        if self._golden_context_active or independent or not (self.snap or {}).get("job"):
            bar.hide()
            return
        plan_gates = {s.get("gate") for s in (self.snap["plan"].get("steps") or []) if s.get("gate")}
        reviews_by_gate = {r["gate"]: r for r in (self.snap.get("reviews") or [])}
        any_vis = False
        for gate_key, btn in buttons.items():
            eff_gate = (
                "review_autoreject"
                if gate_key == "review_epochs" and ("review_autoreject" in plan_gates or "review_autoreject" in reviews_by_gate)
                else gate_key
            )
            rev = reviews_by_gate.get(eff_gate)
            relevant = eff_gate in plan_gates or rev is not None
            btn.setVisible(relevant)
            if not relevant:
                continue
            any_vis = True
            base = tr(btn.property("_base_label"))  # i18n: dynamic
            status = rev.get("decision") if rev else "upcoming"
            badge = {
                "pending": tr("待审"),
                "accept": tr("已审"),
                "modify": tr("已改"),
                "reject": tr("驳回"),
            }.get(status, tr("待达"))
            btn.setText(f"{base}·{badge}")
            btn.setObjectName("primary" if status == "pending" else "soft")
            btn.style().unpolish(btn); btn.style().polish(btn)
            btn.setEnabled(not self.worker)

        rev_ica = reviews_by_gate.get("review_ica")
        undo_btn = getattr(self, "wb_undo_ica_btn", None)
        if undo_btn is not None:
            can_undo = bool(rev_ica and rev_ica.get("decision") in {"accept", "modify"} and self.store.active_id(self.cur, "ica_fit"))
            undo_btn.setVisible(can_undo)
            undo_btn.setEnabled(not self.worker)
            if can_undo:
                any_vis = True

        slot_badge = getattr(self, "wb_slot_badge", None)
        adopt_btn = getattr(self, "wb_adopt_btn", None)
        if slot_badge is not None and adopt_btn is not None:
            slot_info = None
            if self.cur_session and self.cur and not self._is_golden_session():
                try:
                    from ..application.cohort_state import find_slot_for_job

                    slot_info = find_slot_for_job(self.workspace, self.cur_session, self.cur)
                except Exception:
                    slot_info = None
            if slot_info and len(slot_info.get("candidates") or []) > 1:
                any_vis = True
                slot_badge.show()
                if slot_info.get("is_adopted"):
                    slot_badge.setText(tr("当前队列采用版"))
                    adopt_btn.hide()
                else:
                    slot_badge.setText(tr("对照候选版（未替换队列）"))
                    adopt_btn.show()
                    adopt_btn.setEnabled(not self.worker)
            else:
                slot_badge.hide()
                adopt_btn.hide()

        bar.setVisible(any_vis)

    def _open_workbench_gate(self, gate_key: str) -> None:
        if not self.cur or self.worker or self._independent_preview():
            return
        plan_gates = {s.get("gate") for s in ((self.snap or {}).get("plan", {}).get("steps") or []) if s.get("gate")}
        reviews_by_gate = {r["gate"]: r for r in ((self.snap or {}).get("reviews") or [])}
        eff_gate = (
            "review_autoreject"
            if gate_key == "review_epochs" and ("review_autoreject" in plan_gates or "review_autoreject" in reviews_by_gate)
            else gate_key
        )
        rev = reviews_by_gate.get(eff_gate)
        if eff_gate in {"review_ica", "review_autoreject"} and rev and rev.get("decision") == "pending":
            self._review_jobs([self.cur])
            return
        if eff_gate == "review_ica" and rev and rev.get("decision") in {"accept", "modify"} and self.store.active_id(self.cur, "ica_fit"):
            self.select_view("workbench")
            self.show_workbench_phase(1)
            return
        if eff_gate == "stats_decisions":
            self.select_view("spec")
            return
        self.select_view("review")

    def adopt_current_workbench_version(self, *, confirm: bool | None = None) -> bool:
        if not self.cur or not self.cur_session or self.worker or self._independent_preview() or self._is_golden_session():
            return False
        from ..application.cohort_state import adopt_and_sync, find_slot_for_job
        from ..application.plan_composer import materialize_session_deliverables

        slot_info = find_slot_for_job(self.workspace, self.cur_session, self.cur)
        if not slot_info or slot_info.get("is_adopted"):
            return False
        subj = str(slot_info.get("subject_id") or self.cur)
        need_confirm = (os.environ.get("QT_QPA_PLATFORM") != "offscreen") if confirm is None else bool(confirm)
        if need_confirm:
            ans = QMessageBox.question(
                self,
                tr("采用此版本并更新队列"),
                tr("将把 {subject} 的队列采用版本切换为当前版本，并更新受影响的队列图件与张量。", subject=subj),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans != QMessageBox.Yes:
                return False
        adopt_and_sync(self.workspace, self.cur_session, slot_info["slot_key"], self.cur, auto_materialize=False)
        job = self.store.load_job(self.cur) or {}
        if job.get("state") != JobState.COMPLETED:
            self.refresh()
            self.run_to_gate()
            return True
        self.viewing_target = None
        self.select_view("chat")
        self.refresh_session_deliverables(force=False, adopt_notice=True)
        return True

    def refresh_session_deliverables(self, *, force: bool = False, adopt_notice: bool = False, session_id=None) -> None:
        sid = session_id or self.cur_session
        if not sid or self._is_golden_session(sid):
            return
        if getattr(self, "_deliv_worker", None) is not None:
            pending = self.__dict__.setdefault("_pending_deliveries", {})
            pending[sid] = force or pending.get(sid, False)
            return
        from ..application.plan_composer import materialize_session_deliverables

        ws = self.workspace

        def _finish_ok(res) -> None:
            if self.cur_session != sid:
                return
            self.refresh()
            if getattr(getattr(self, "_deliv_worker", None), "stopping", False):
                self.statusBar().showMessage(tr("交付已暂停。"), 5000)
            elif res and res.get("waiting_for"):
                self.statusBar().showMessage(tr("队列统计确认"), 5000)
            elif adopt_notice:
                self.statusBar().showMessage(tr("已采用此版本并更新队列交付"), 5000)
            elif res:
                self.statusBar().showMessage(tr("队列交付物已按最新采用版本刷新"), 5000)
            else:
                self.statusBar().showMessage(tr("当前采用版本的队列交付物已是最新"), 4000)

        def _finish_err(err: str) -> None:
            self.statusBar().showMessage(tr("队列交付刷新提示：{error}", error=err[:140]), 8000)

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            try:
                _finish_ok(materialize_session_deliverables(ws, sid, force=force))
            except Exception as exc:
                _finish_err(str(exc))
            return

        class _DeliverableWorker(QThread):
            succeeded = Signal(object)
            failed_msg = Signal(str)

            def run(self_w) -> None:
                try:
                    from ..runtime.dsp_worker import dispatch
                    self_w.succeeded.emit(dispatch("materialize", {"workspace": str(ws.store.root), "session_id": sid, "force": force}))
                except Exception as exc:
                    self_w.failed_msg.emit(str(exc))

        self.statusBar().showMessage(tr("正在核对并刷新队列交付…"))
        if hasattr(self, "_set_chat_thinking"):
            self._set_chat_thinking(True, tr("正在整理并导出队列交付物…"))
        worker = _DeliverableWorker(self)
        worker.session_id = sid
        self._deliv_worker = worker
        self._refresh_chat()
        worker.succeeded.connect(_finish_ok)
        worker.failed_msg.connect(_finish_err)
        def next_delivery():
            self._deliv_worker = None
            from .harness_chat import drain_interjections
            drain_interjections(self, sid)
            if hasattr(self, "_set_chat_thinking") and not getattr(self, "_chat_worker", None):
                self._set_chat_thinking(False)
            self._refresh_chat()
            pending = getattr(self, "_pending_deliveries", {})
            if pending:
                next_sid = next(iter(pending))
                self.refresh_session_deliverables(session_id=next_sid, force=pending.pop(next_sid))
        worker.finished.connect(next_delivery)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def undo_ica_removal(self, job_id: str | None = None, *, open_modal: bool = True) -> bool:
        jid = job_id or self.cur
        if not jid or self.worker or self._independent_preview():
            return False
        try:
            self.runner.undo_ica_removal(jid)
        except ValueError as exc:
            QMessageBox.information(self, tr("撤销剔除"), str(exc))
            return False
        self._append_audit_receipt("review_ica", tr("已撤销剔除"), tr("已恢复至应用 ICA 前连续波并重新开放成分选择"), job_id=jid)
        self.cur = jid
        self.refresh()
        if open_modal:
            self._review_jobs([jid])
        return True

    def _review_jobs(self, ids):
        from .review_modal import ReviewFlowController, StaleError, binding
        from ..application.sessions import submit_gate
        if not ids or self._independent_preview():
            return

        class SessionReviewDialog(ReviewFlowController):
            def sign(dialog, reject):
                jid = dialog.ids[dialog.idx]
                try:
                    token, _, review = binding(self.store, jid, dialog.gate)
                    if token != dialog.bound:
                        raise StaleError(tr("证据已变更，请重新加载"))
                    applied = {"pause_after_reject": True} if reject else dialog.payload()
                    submit_gate(self.workspace, self.cur_session, jid, dialog.gate,
                                "reject" if reject else "modify", applied,
                                note=dialog.note.text(), card_id=review.review_id, advance=False)
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(dialog, tr("未签发"), str(exc))
                    return
                if not reject:
                    self.batch_resume.enqueue(jid)
                dialog.bound = None
                self._refresh_chat()
                dialog.next()

        dialog = SessionReviewDialog(self, ids)
        dialog.exec()
        dialog.deleteLater()

    def _bind_pending_ica(self, panel, sid, jid):
        if not sid or not jid or not hasattr(panel, "apply_save_btn") or not self.store.exists(jid):
            return
        review = self.store.load_review(jid, "review_ica")
        if not review or review.decision != "pending":
            return
        panel.apply_save_btn.clicked.disconnect()
        def sign_selection():
            from ..application.sessions import submit_gate
            edits = {"remove": sorted(panel.controller.exclude_set)}
            try:
                if panel._fit_artifact.get("artifact_id") != self.store.active_id(jid, "ica_fit"):
                    raise ValueError(tr("ICA 拟合已换版"))
                submit_gate(self.workspace, sid, jid, "review_ica", "modify", edits,
                            card_id=review.review_id, advance=False)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(panel, tr("未签发"), str(exc))
                return
            panel.apply_save_btn.setEnabled(False)
            self.batch_resume.enqueue(jid)
            self._refresh_chat()
        panel.apply_save_btn.clicked.connect(sign_selection)

    def open_review_epochs(self, sid, card):
        jid = card["job_id"]
        if self.cur_session != sid:
            return
        path = self.store.active_path(jid, "epochs")
        if path and path.is_file():
            self.cur = jid
            self.load_snapshot()
            self.open_path_viewer(str(path))

    def open_gate_card(self, sid, card):
        if self.cur_session != sid:
            return
        if card.get("gate") in (None, "stats_decisions") and self._focus_stats_review(card["job_id"]):
            return
        self.viewing_target = None
        self._delivery_origin = None
        self._review_origin = (sid, card["job_id"], card.get("gate"), card.get("card_id"))
        self._pending_workbench_gate = card.get("gate")
        self.cur = card["job_id"]
        self.load_snapshot()
        gate = card.get("gate")
        if gate == "review_intake":
            self.review_input(card.get("proposal") or {})
            return
        if gate == "review_ica" and self.store.active_id(self.cur, "ica_fit"):
            self.select_view("workbench")
            self.show_workbench_phase(1)
            return
        if gate == "review_epochs" and self.store.active_id(self.cur, "epochs"):
            self.select_view("workbench")
            self.show_workbench_phase(2)
            return
        self.select_view("review")

    def submit_inline_review(self, sid, card, edits, *, decision=None):
        from ..application.sessions import submit_gate
        if self.cur_session != sid:
            return
        if self.worker and self.worker.job_id == card["job_id"]:
            self.statusBar().showMessage(tr("此记录正在执行，请在步骤结束后审签。"), 5000)
            return
        try:
            decision = decision or ("modify" if card["gate"] == "review_ica" else "accept")
            submit_gate(self.workspace, sid, card["job_id"], card["gate"], decision, edits, advance=False, card_id=card["card_id"])
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, tr("人工审签"), str(exc))
            self.refresh()
            return
        self.cur = card["job_id"]
        self.refresh()
        if self.worker:
            self.batch_resume.enqueue(self.cur)
        else:
            self.run_to_gate()

    def _resolve_focus_handoff(self, accept):
        from ..application.sessions import CommandRegistry
        if not self.cur_session:
            return
        session = self.workspace.sessions.get(self.cur_session)
        handoff = session.get("handoff")
        if not handoff:
            return
        action = "accept" if accept else "dismiss"
        hid = handoff["handoff_id"]
        result = CommandRegistry(self.workspace, self.cur_session).dispatch(action+".focus", {"handoff_id":hid}, hid+":"+action)
        if accept:
            target = result["focus"]
            if target.get("job_id") in {r["job_id"] for r in session["runs"]}:
                self.cur = target["job_id"]
                self.load_snapshot()
                artifact = self.store.load_manifest(self.cur).get(target.get("artifact_id"))
                if artifact:
                    source = self.store.job_dir(self.cur) / "work" / artifact.path
                    from ..core.addressing import make_target_spec
                    self.open_target_spec(make_target_spec(
                        store_root=self.store.root, job_id=self.cur, artifact_id=artifact.artifact_id,
                        sha256=artifact.sha256, path=str(source), object_kind=artifact.kind,
                        session_id=self.cur_session, view_spec=target.get("view_spec")))
                elif target.get("phase") in (0,1,2,3,4):
                    self.show_workbench_phase(target["phase"],attached=True)
        self.focus_handoff_bar.hide()

    def confirm_review_proposal(self, session_id: str | None, message_id: str | None) -> bool:
        if not session_id or not message_id or self.worker:
            return False
        sess = self.workspace.sessions.get(session_id)
        if not sess:
            return False
        msg = next((m for m in sess.get("messages") or [] if m.get("message_id") == message_id), None)
        prop = (msg or {}).get("proposal") or {}
        if not isinstance(prop, dict) or prop.get("status") != "pending":
            return False
        jid = prop.get("base_job_id") or self.cur
        gate = prop.get("gate") or ""
        decision = prop.get("decision") or "accept"
        applied = dict(prop.get("applied") or {})
        if not jid or not gate or not self.store.exists(jid):
            QMessageBox.information(self, tr("人工审签"), tr("关联任务不存在或已过期。"))
            return False
        rev = self.store.load_review(jid, gate)
        if rev is None or rev.decision != "pending":
            QMessageBox.information(self, tr("人工审签"), tr("该闸门已不在待审状态。"))
            return False
        from ..application.sessions import submit_gate
        submit_gate(self.workspace, session_id, jid, gate, decision, applied, advance=False,
                    card_id=prop.get("review_id"))
        prop["status"] = "confirmed"
        self.workspace.sessions.update_message(session_id, message_id, proposal=prop)
        self._append_audit_receipt(gate, decision, tr("已在对话审签卡点击确认并推进"), job_id=jid)
        self.cur_session = session_id
        self.cur = jid
        self.refresh()
        self.run_to_gate()
        return True

    def workbench_retry(self) -> None:
        if self.cur and self.cur_session:
            try:
                self.workspace.retry(self.cur_session, self.cur)
            except ValueError as exc:
                QMessageBox.information(self, tr("重试"), str(exc)); return
            self.run_to_gate()

    def workbench_execute(self) -> None:
        if self._independent_preview():
            self._use_preview()
            return
        if self.snap and self.snap["plan"]["intent"] == "wide_table_stats":
            self._wb_next_clicked()
            return
        session_id = self._ensure_session()
        session = self.workspace.sessions.get(session_id)
        source = session["draft"].get("input") or ""
        needs_plan = not self.cur
        if self.cur and self.snap:
            needs_plan = self.snap["plan"].get("input_root") != source and bool(source)
            if not needs_plan and self.snap["job"]["state"] in {JobState.AWAITING_REVIEW, JobState.COMPLETED, JobState.FAILED}:
                self._wb_next_clicked()
                return
        if needs_plan:
            if not source:
                QMessageBox.information(self, tr("配置批处理"), tr("请先打开文件或目录，再选择配置"))
                return
            try:
                result = self.workspace.create_executions(session_id, "按当前所选数据与配置处理")
            except Exception as exc:
                QMessageBox.warning(self, tr("配置批处理"), str(exc)); return
            if not result.get("runs"):
                QMessageBox.warning(self, tr("配置批处理"), "\n".join(result.get("issues") or [tr("没有可执行记录")])); return
            self.cur = result["runs"][0]["job_id"]
            self.run_queue = ([] if self._current_mode() == "manual"
                              else [run["job_id"] for run in result["runs"][1:]])
            self.refresh()
        self.run_to_gate()

    def _on_wb_run_selected(self, index: int) -> None:
        if self._loading or index < 0:
            return
        job_id = self.wb_run_selector.itemData(index)
        if job_id and job_id != self.cur and not self.worker:
            stage = self.wb_phase
            attached = not self.viewing_target or self.viewing_target[1] is not None
            self.cur = job_id
            self.load_snapshot()
            if attached:
                self.show_workbench_phase(stage, attached=True)

    def _next_action(self) -> tuple[str, str | None]:
        """(按钮文案, 目标视图) ；目标 None 表示执行 run。"""
        if not self.snap:
            return (N_("创建或选择执行"), "chat")
        job = self.snap["job"]
        if job["state"] == JobState.FAILED:
            return (N_("查看失败原因"), None)
        if job["state"] == JobState.COMPLETED:
            return (N_("查看结果"), "results")
        if job["state"] == JobState.AWAITING_REVIEW:
            pending = next((r for r in self.snap.get("reviews") or [] if r["decision"] == "pending"), None)
            if pending:
                return {"review_ica": (N_("去人工复核 ICA"), "review"),
                        "review_eog": (N_("复核去眼电对比"), "review"),
                        "review_wide_stats": (N_("核对宽表统计方案"), "review"),
                        "stats_decisions": (N_("确认统计方案"), "spec"),
                        "report_final": (N_("确认报告"), "report")}.get(
                    pending["gate"], (N_("去人工复核"), "review"))
            if any(r.get("decision")=="reject" and (r.get("applied") or {}).get("pause_after_reject") for r in self.snap.get("reviews", [])):
                return (N_("查看驳回决定"),"review")
            rejected = next((r for r in reversed(self.snap.get("reviews") or [])
                             if r["decision"] == "reject" and r["gate"] in {"stats_decisions", "report_final", "review_wide_stats"}), None)
            if rejected:
                if rejected["gate"] == "review_wide_stats":
                    return (N_("修改宽表统计配置"), None)
                return (N_("修改后重开统计闸门"), "spec") if rejected["gate"] == "stats_decisions" else (N_("修改报告并重开"), "report")
            return (N_("继续执行"), None)
        return (N_("运行到闸门"), None)

    def _wb_next_clicked(self) -> None:
        if self.snap and self.snap["job"]["state"] == JobState.AWAITING_REVIEW:
            pending = next((r for r in self.snap["reviews"] if r["decision"] == "pending"), None)
            if pending and pending["gate"] in {"review_ica", "review_autoreject"}:
                self._review_jobs([self.cur]); return
        text, target = self._next_action()
        if text == "修改宽表统计配置":
            self.configure_wide_stats(revise=True)
            return
        if text == "查看失败原因" and self.snap:
            QMessageBox.warning(self, tr("失败原因"), localized_job_error(self.snap["job"]) or tr("无详情"))
            return
        if target == "report":
            self.open_delivery_center(0)
            return
        if target:
            self.select_view(target)
        else:
            self.run_to_gate()

    def _show_workbench_parameter(self, row, _column):
        key, value = (self.wb_params.item(row, column) for column in (0, 1))
        if key is None or value is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(key.text())
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(str(value.data(Qt.UserRole) or value.text()))
        text.setReadOnly(True)
        text.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        layout.addWidget(text)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.resize(480, 200)
        dialog.exec()

    def _copy_fingerprint(self, row, column):
        item = self.wb_params.item(row,column)
        if item and item.data(Qt.UserRole):
            QApplication.clipboard().setText(item.data(Qt.UserRole))
            self.statusBar().showMessage(tr("已复制完整方案指纹"), 2000)

    def _clear_workbench_canvas(self, message: str | None = None) -> None:
        """Reset embedded workbench canvas when switching away from a mounted job."""
        self.viewing_target = None
        self._wb_mounted_job_id = None
        self._active_target_spec = None
        self._wb_panel_key = None
        for host in (self.wb_canvas_host, self.feature_host):
            while host.count():
                item = host.takeAt(0)
                if item.widget():
                    item.widget().hide()
                    item.widget().deleteLater()
        if message:
            lbl = hint_label(message)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setWordWrap(True)
            self.wb_canvas_host.addWidget(lbl)
        else:
            self.wb_canvas_host.addWidget(self._i18n_hint(N_("打开数据即可预览")))
        self.feature_host.addWidget(self._i18n_hint(N_("打开 Evoked、特征张量、统计结果或外部矩阵")))
        if hasattr(self, "diff_tools"):
            self.diff_tools.setVisible(False)
            self.diff_tools.setChecked(False)
            self.control_card.hide()
        self._select_workbench_canvas(False)

    def _refresh_workbench(self) -> None:
        if hasattr(self,"focus_handoff_bar"):
            sess = self.workspace.sessions.get(self.cur_session) if self.cur_session and not self._is_golden_session() else {}
            self.focus_handoff_bar.setVisible(bool(sess.get("handoff")))
        independent = self._independent_preview()
        self.wb_focus.setVisible(not independent)
        self.wb_conversation_toggle.setEnabled(not independent)
        if independent:
            self.wb_conversation_toggle.setChecked(False)
        self.wb_stop.setEnabled(bool(self.worker and self.worker.job_id == self.cur))
        session = (
            None
            if self._is_golden_session()
            else (self.workspace.sessions.get(self.cur_session) if self.cur_session else None)
        )
        self.wb_run_selector.blockSignals(True); self.wb_run_selector.clear()
        for index, run in enumerate((session or {}).get("runs") or [], 1):
            record = Path(run.get("input_root") or "").name
            self.wb_run_selector.addItem(tr("{record} · 版本 {index}", record=record, index=index), run["job_id"])
        self.wb_run_selector.setCurrentIndex(self.wb_run_selector.findData(self.cur))
        self.wb_run_selector.blockSignals(False)
        self.wb_run_selector.setVisible(self._view_key == "workbench" and not self._golden_context_active and self.wb_run_selector.count() > 0)
        self._refresh_workbench_phases()
        self._refresh_step_guide()
        self.wb_cancel_btn.setVisible(bool(self.worker))
        self.wb_cancel_btn.setEnabled(bool(self.worker))

        self._refresh_workbench_review_bar(independent)
        self.wb_next.setVisible(not self._golden_context_active and bool(self.snap or (session and session["draft"].get("input"))))
        self._sync_view_target()
        mounted_jid = getattr(self, "_wb_mounted_job_id", None)
        if not (self.snap or {}).get("job"):
            if not independent and not self._golden_context_active and mounted_jid is not None:
                self._clear_workbench_canvas()
            self.full_config.clear()
            self.wb_name.setText(tr("未选择执行"))
            self.wb_range.setText(tr("当前记录：—"))
            self.wb_state.setText("")
            if not self._independent_preview():
                self.wb_focus.setText(tr("打开数据即可预览"))
            self.wb_next.setText(tr("运行"))
            self.wb_retry.setEnabled(False)
            self.wb_result_list.clear(); self.wb_events.clear(); self.wb_params.setRowCount(0)
            self._populate_workbench_sources()
            return
        job, plan = self.snap["job"], self.snap["plan"]
        if not independent and not self._golden_context_active:
            if mounted_jid is not None and mounted_jid != self.cur:
                if job.get("state") == JobState.FAILED:
                    self._clear_workbench_canvas(tr("失败范围仅限当前记录：{error}", error=localized_job_error(job)))
                elif not (self.snap.get("manifest") or {}).get("artifacts"):
                    self._clear_workbench_canvas()
            elif mounted_jid is None and self.viewing_target is None:
                if job.get("state") == JobState.FAILED:
                    self._clear_workbench_canvas(tr("失败范围仅限当前记录：{error}", error=localized_job_error(job)))
                else:
                    self._clear_workbench_canvas()
        wide = plan["steps"][0]["params"]["request"] if plan["intent"] == "wide_table_stats" else None
        self.wb_name.setText(plan.get("raw_request", "")[:30] or plan["intent"])
        self.wb_range.setText(tr("本次统计：{n} 张宽表", n=len(wide["inputs"])) if wide else
                              tr("当前记录：{path}", path=plan.get("input_root") or tr("未指定")))
        state = job["state"]
        self.wb_state.setText(tr("{icon} {state} · 保存状态见产物清单", icon=STATE_ICON.get(state, "○"), state=state_label(state)))
        text, _target = self._next_action()
        self.wb_next.setText(tr(text))  # i18n: dynamic
        self.wb_next.setEnabled(not self.worker)
        self.wb_retry.setEnabled(state == JobState.FAILED and not self.worker)
        pending = next((r for r in self.snap.get("reviews") or [] if r["decision"] == "pending"), None)
        if pending:
            from .chat_timeline import gate_label
            self.wb_focus.setText(tr("待核对宽表统计方案，确认后开始计算。") if wide else
                                  tr("等待人工：{gate}。其他独立记录可继续执行。", gate=gate_label(pending["gate"])))
        elif state == JobState.FAILED:
            self.wb_focus.setText(tr("失败范围仅限当前记录：{error}", error=localized_job_error(job)))
        else:
            done = set(job.get("completed_steps") or [])
            nxt = next((s for s in plan["steps"] if s["id"] not in done), None)
            self.wb_focus.setText(tr("当前操作：{step}", step=step_description(nxt["name"])) if nxt else tr("本次执行已完成"))
        selected = self.wb_result_list.currentItem().data(Qt.UserRole) if self.wb_result_list.currentItem() else None
        self.wb_result_list.clear()
        from .artifact_rows import grouped_artifacts
        for section, artifacts in grouped_artifacts(self.snap["manifest"].get("artifacts") or []):
            heading = QListWidgetItem(tr(section))  # i18n: dynamic
            heading.setFont(self._workbench_heading_font())
            heading.setFlags(Qt.NoItemFlags)
            self.wb_result_list.addItem(heading)
            for artifact, badge, name, summary in artifacts:
                item = QListWidgetItem(name)
                item.setToolTip(" · ".join(filter(None, (name, summary, epoch_qc_text(artifact.get("meta", {}))))))
                item.setData(Qt.UserRole, artifact["artifact_id"])
                item.setData(Qt.UserRole + 1, badge)
                item.setData(Qt.UserRole + 2, name)
                item.setData(Qt.UserRole + 3, summary)
                self.wb_result_list.addItem(item)
                if artifact["artifact_id"] == selected:
                    self.wb_result_list.setCurrentItem(item)
        self.wb_events.clear()
        if self.wb_trace.isChecked():
            self._fill_workbench_trace()
        self.wb_params.setRowCount(0)
        self.wb_params.setTextElideMode(Qt.ElideNone)
        rows = [(tr("执行 ID"), job["job_id"]), (tr("状态"), state_label(state)),
                (tr("方案指纹"), plan["plan_hash"][:8])]
        if wide:
            from ..stats.wide_workflow import OUTPUTS, TESTS
            opt = wide["options"]
            tests = "、".join(tr(TESTS[k]) for k in opt["tests"])  # i18n: dynamic
            outputs = "、".join(tr(OUTPUTS[k]) for k in opt["outputs"])  # i18n: dynamic
            rows += [(tr("检验"), tests), (tr("交付"), outputs),
                     (tr("组间主口径"), opt["estimator"].title()), (tr("多重校正"), opt["correction"].upper()),
                     (tr("显著性阈值"), opt["alpha"]), (tr("参考核对"), tr("启用") if wide["references"] else tr("未启用"))]
        else:
            rows += [(tr(label), value) for label, value in config_rows(self.snap.get("config") or {})]  # i18n: dynamic
        self.full_config.setPlainText(json.dumps(self.snap.get("config") or {}, ensure_ascii=False, indent=2))
        for key, value in rows:
            row = self.wb_params.rowCount(); self.wb_params.insertRow(row)
            label = QTableWidgetItem(str(key))
            label.setToolTip(str(key))
            self.wb_params.setItem(row, 0, label)
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            self.wb_params.setItem(row, 1, item)
            if key == tr("方案指纹"):
                item.setData(Qt.UserRole, plan["plan_hash"])
                item.setToolTip(plan["plan_hash"])
        self.wb_params.setRowHidden(0, True)
        done_steps = set(job.get("completed_steps") or [])
        for step in plan.get("steps", []):
            row = self.wb_params.rowCount()
            self.wb_params.insertRow(row)
            self.wb_params.setItem(row, 0, QTableWidgetItem(step_description(step["name"])))
            if pending and pending.get("gate") == step.get("gate"):
                status = tr("等待人工复核")
            else:
                status = tr("已完成") if step["id"] in done_steps else tr("待执行")
            self.wb_params.setItem(row, 1, QTableWidgetItem(status))
        self.wb_params.resizeRowsToContents()
        self.wb_conditions.clear()
        self._refresh_workbench_event_summary()
        if wide:
            for item in wide["inputs"]:
                self.wb_conditions.addItem(item["name"])
        spec = self.snap.get("spec") or {}
        field_labels = {"dv": N_("测量指标"), "subject": N_("受试者字段"), "between": N_("组间因素"),
                        "within": N_("组内因素"), "model": N_("统计模型"), "fdr_family": N_("多重校正范围")}
        for key, label in field_labels.items():
            if spec.get(key) not in (None, "", []):
                self.wb_conditions.addItem(f"{tr(label)} · {spec[key]}")  # i18n: dynamic
        manifest = self.snap.get("input_manifest") or {}
        paths = [record.get("path") for record in manifest.get("records") or [] if record.get("path")]
        if not paths and plan.get("input_root") and Path(plan["input_root"]).is_file():
            paths = [plan["input_root"]]
        keep_preview = self.wb_records.property("previewOnly") and getattr(self,"_preview_job",None) == self.cur
        if paths and not keep_preview and getattr(self, "_record_paths", []) != paths:
            self._set_record_paths(paths)
        else:
            self._populate_workbench_sources()

    def _refresh_workbench_event_summary(self):
        from .evidence_viewers import event_rows

        cfg = self.snap.get("config") or {}
        intake = cfg.get("confirmed_intake") or {}
        for label, codes in intake.get("conditions", {}).items():
            self.wb_conditions.addItem(f"{label} = {' / '.join(map(str, codes))}")
        for rule in intake.get("rules", []):
            left = " / ".join(map(str, rule.get("anchor", [])))
            right = " / ".join(map(str, rule.get("follow", [])))
            self.wb_conditions.addItem(f"{rule.get('name', '')} · {left} → {right}")
        contrast = cfg.get("contrast") or intake.get("contrast") or {}
        if len(contrast.get("conditions", [])) == 2:
            self.wb_conditions.addItem(tr("差异波：{a} − {b}", a=contrast["conditions"][0], b=contrast["conditions"][1]))
        evidence = self._store_for(self.cur).job_dir(self.cur) / "work" / "input_evidence.json"
        if evidence.is_file():
            for code, count, ms_min, ms_med in event_rows(json.loads(evidence.read_bytes()), intake.get("source")):
                timing = f"{ms_min:.1f} / {ms_med:.1f} ms" if ms_min is not None else "—"
                self.wb_events.addItem(tr("{code} · {count} 次 · 最小/中位 ISI {timing}", code=code, count=count, timing=timing))
        if not self.wb_events.count():
            self.wb_events.addItem(tr("本次执行尚无事件统计"))

    def _i18n_label(self, source: str, *args, **kwargs):
        label = QLabel(source, *args, **kwargs)
        self.i18n.bind_text(label, source)  # i18n: dynamic
        return label

    def _i18n_button(self, source: str, *args, **kwargs):
        button = QPushButton(source, *args, **kwargs)
        self.i18n.bind_text(button, source)  # i18n: dynamic
        return button

    def _i18n_hint(self, source: str):
        label = hint_label(source)
        self.i18n.bind_text(label, source)  # i18n: dynamic
        return label

    def _i18n_form_row(self, form, source: str, control):
        label = self._i18n_label(source)
        form.addRow(label, control)

    def _i18n_table(self, headers, stretch=None):
        result = table(headers, stretch=stretch)
        self.i18n.bind_headers(result, headers)  # i18n: dynamic
        return result

    def _i18n_card(self, source: str):
        frame, layout = card(source)
        self.i18n.bind_text(layout.itemAt(0).widget(), source)  # i18n: dynamic
        return frame, layout

    # ================================================================ 02 计划与命令
    def _build_plan_view(self) -> QWidget:
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); v = QVBoxLayout(inner)
        v.setContentsMargins(18, 16, 18, 30); v.setSpacing(12)

        f1, v1 = self._i18n_card(N_("快速发起任务"))
        row = QHBoxLayout()
        self.cmd_input = QLineEdit()
        self.i18n.bind_text(self.cmd_input,
            "例如：把 demo/data 按 P300 流程处理，ICA 不确定的成分暂停让我确认，最后生成图表和报告草稿", prop="placeholderText")
        row.addWidget(self.cmd_input, 1)
        bp = self._i18n_button(N_("解析计划")); bp.clicked.connect(self.do_parse)
        bc = self._i18n_button(N_("创建任务")); bc.setObjectName("primary"); bc.clicked.connect(self.do_create)
        row.addWidget(bp); row.addWidget(bc)
        v1.addLayout(row)
        self.parsed_chips = QLabel(tr("输入一句话后点「解析计划」，这里显示对请求的结构化理解；完整核对步骤后再创建任务"))
        self.parsed_chips.setObjectName("hint"); self.parsed_chips.setWordWrap(True)
        v1.addWidget(self.parsed_chips)
        v.addWidget(f1)

        f2, v2 = self._i18n_card(N_("计划步骤（创建前请在此核对）"))
        self.plan_steps = QListWidget()
        self.plan_steps.setObjectName("planSteps")
        v2.addWidget(self.plan_steps)
        v.addWidget(f2)

        f3, v3 = self._i18n_card(N_("当前任务"))
        self.plan_info = QLabel(); self.plan_info.setWordWrap(True); self.plan_info.setObjectName("monoHint")
        v3.addWidget(self.plan_info)
        v.addWidget(f3)
        scroll.setWidget(inner)
        return scroll

    def do_parse(self) -> None:
        text = self.cmd_input.text().strip()
        if not text: return
        try:
            from ..agent.llm_plan import plan_with_model
            res = plan_with_model(text)
        except Exception as e:
            QMessageBox.warning(self, tr("解析失败"), str(e)); return
        self._plan_preview = res
        self._render_plan_preview()

    def _render_plan_preview(self) -> None:
        res = self._plan_preview
        if not res:
            self.parsed_chips.setText(tr("输入一句话后点「解析计划」，这里显示对请求的结构化理解；完整核对步骤后再创建任务"))
            return
        plan = res["plan"]
        chips = (f"INTERPRETED AS · source={res.get('source')}   intent={plan.intent}   "
                 f"steps={len(plan.steps)}   gates={plan.requires_review}")
        if res.get("degraded"):
            chips += tr("\n⚠ 模型不可用，已降级为规则解析")
        for warning in res.get("warnings") or []:
            chips += f"\n⚠ {warning}"
        for issue in res.get("issues") or []:
            chips += f"\n✗ {issue}"
        self.parsed_chips.setText(chips)
        self.plan_steps.clear()
        for i, st in enumerate(plan.steps):
            gate = tr("   ◆ 闸门 {gate}（需人工确认）", gate=st.gate) if st.gate else ""
            self.plan_steps.addItem(QListWidgetItem(f"{i+1:>2}. {st.name} —— {step_description(st.name, '')}{gate}"))

    def do_create(self) -> None:
        text = self.cmd_input.text().strip()
        if not text: return
        try:
            if isinstance(self._plan_preview, dict) and self._plan_preview.get("plan") is not None:
                plan = self._plan_preview["plan"]
            else:
                parsed = self._plan_preview or parse_with_llm(text, "")
                plan = parsed.to_plan(text)
            # 统计专项请求不自动创建默认研究设计（U4）：规格由用户在统计页确认
            spec = None if plan.intent == "run_stats_only" else default_spec()
            job = create_job(self.store, plan, spec)
            self.store.append_event(Event(now_iso(), plan.job_id, "user", "plan.confirmed",
                                          detail={"steps": len(plan.steps), "intent": plan.intent}))
        except Exception as e:
            QMessageBox.warning(self, tr("创建失败"), str(e)); return
        self._plan_preview = None
        self.cur = job["job_id"]
        self.refresh()
        self.select_view("workbench")

    def _refresh_plan(self) -> None:
        if not self.snap:
            self.plan_info.setText(tr("尚未选择任务")); return
        plan = self.snap["plan"]
        self.plan_info.setText(
            f"job_id  {plan['job_id']}    intent  {plan['intent']}    source  {plan.get('source','')}\n"
            f"input_root  {plan.get('input_root','')}\n"
            f"plan_hash  {plan['plan_hash']}    requires_review  {', '.join(plan.get('requires_review') or [])}")
        self.plan_steps.clear()
        for i, st in enumerate(plan["steps"]):
            gate = tr("   ◆ 闸门 {gate}", gate=st["gate"]) if st["gate"] else ""
            self.plan_steps.addItem(QListWidgetItem(
                f"{i+1:>2}. {st['name']} —— {step_description(st['name'], '')}{gate}"))

    # ================================================================ 03 人工复核
    def _build_review_view(self) -> QWidget:
        outer = QVBoxLayout(); outer.setContentsMargins(18, 16, 18, 30); outer.setSpacing(12)
        self.review_stack_area = QVBoxLayout()
        outer.addLayout(self.review_stack_area, 1)
        w = QWidget(); w.setLayout(outer)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(w)
        return scroll

    def _refresh_review(self) -> None:
        while self.review_stack_area.count():
            it = self.review_stack_area.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().deleteLater()
        if not self.snap:
            self.review_stack_area.addWidget(self._i18n_label(N_("尚未选择任务"))); return
        reviews = self.snap.get("reviews") or []
        pending = next((r for r in reviews if r["decision"] == "pending"), None)

        if pending:
            self.review_stack_area.addWidget(self._pending_review_card(pending))
        else:
            f, v = self._i18n_card(N_("无待复核项"))
            v.addWidget(self._i18n_hint(N_("执行到闸门时会在这里出现。以下是已完成的历史复核；"
                                   "被拒的闸门可重开（步骤及下游将重算）。")))
            tbl = self._i18n_table([N_("闸门"), N_("结果"), N_("操作人"), N_("时间")], stretch=0)
            last_by_gate: dict[str, dict] = {}
            for r in [x for x in reviews if x["decision"] != "pending"]:
                rr = tbl.rowCount(); tbl.insertRow(rr)
                for c, val in enumerate([r["gate"], r["decision"], r.get("decided_by") or "",
                                         (r.get("decided_at") or "").replace("T", " ")]):
                    tbl.setItem(rr, c, QTableWidgetItem(val))
                last_by_gate[r["gate"]] = r
            v.addWidget(tbl)
            rejected = [g for g, r in last_by_gate.items()
                        if r["decision"] == "reject" and g in ("review_ica", "review_autoreject","stats_decisions", "report_final")]
            if rejected:
                row = QHBoxLayout()
                row.addWidget(self._i18n_hint(N_("被拒闸门：")))
                for g in rejected:
                    b = QPushButton(tr("重开 {gate}", gate=g))
                    b.clicked.connect(lambda _=False, gg=g: self.reopen_gate(gg))
                    row.addWidget(b)
                row.addStretch(1)
                v.addLayout(row)
            self.review_stack_area.addWidget(f)
        self.review_stack_area.addStretch(1)

    def _pending_review_card(self, r: dict) -> QFrame:
        gate = r["gate"]
        if gate == "review_intake":
            f, v = self._i18n_card(N_("事件与通道复核"))
            button = self._i18n_button(N_("核对来源与条件"))
            button.clicked.connect(lambda: self.review_input(r.get("proposal") or {}))
            v.addWidget(button)
            return f
        if gate == "review_epochs":
            f, v = self._i18n_card(N_("坏试次与坏道复核"))
            edit = self._i18n_button(N_("打开当前分段"))
            edit.clicked.connect(lambda: self.open_path_viewer(str(self.store.active_path(self.cur, "epochs"))))
            confirm = self._i18n_button(N_("确认当前版本并继续"))
            confirm.clicked.connect(self.confirm_epochs)
            v.addWidget(edit)
            v.addWidget(confirm)
            return f
        if gate in {"review_ica","review_autoreject"}:
            owner=self.cur
            f,v=self._i18n_card(N_("人工复核"))
            btn=QPushButton(tr("打开 ICA 审签台") if gate=="review_ica" else tr("打开坏试次审签台"))
            btn.clicked.connect(lambda:self._review_jobs([owner]))
            v.addWidget(btn)
            if gate == "review_ica" and self.cur_session:
                compare = self._i18n_button(N_("比较另一种 ICA 设置"))
                compare.clicked.connect(lambda: self.compare_ica_settings(owner))
                v.addWidget(compare)
            return f
        if gate == "review_eog":
            return self._eog_review_card(r)
        if gate == "review_wide_stats":
            from .wide_stats_dialog import review_text

            f, v = self._i18n_card(N_("核对宽表统计方案"))
            label = QLabel(review_text(r["proposal"]))
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            v.addWidget(label)
            row = QHBoxLayout()
            execute = self._i18n_button(N_("确认并执行统计"))
            execute.setDefault(True)
            execute.clicked.connect(lambda: self.decide(gate, "accept"))
            edit = self._i18n_button(N_("修改配置并生成新任务"))
            edit.clicked.connect(lambda: self.configure_wide_stats(revise=True))
            for button in (execute, edit):
                row.addWidget(button)
            row.addStretch(1)
            v.addLayout(row)
            return f
        f, v = card(tr("待复核 · {gate}", gate=gate))
        prop = r.get("proposal") or {}
        if gate == "stats_decisions":
            from .chat_timeline import stats_review_summary
            v.addWidget(hint_label(stats_review_summary(r)))
            row = QHBoxLayout()
            b1 = self._i18n_button(N_("按当前方案继续")); b1.setObjectName("primary")
            b1.clicked.connect(lambda: self.decide(gate, "accept"))
            b2 = self._i18n_button(N_("拒绝并修改方案"))
            b2.clicked.connect(lambda: self.decide(gate, "reject"))
            b3 = self._i18n_button(N_("稍后处理"))
            b3.clicked.connect(lambda: self.statusBar().showMessage(tr("已保留待复核状态，可稍后继续。"), 5000))
            for b in (b1, b2, b3): row.addWidget(b)
            row.addStretch(1); v.addLayout(row)
        else:  # report_final
            v.addWidget(self._i18n_label(N_("报告草稿已生成（草稿 · 待签署）。")))
            v.addWidget(self._i18n_hint(N_("签署表示接受当前草稿作为交付版本；拒绝则任务停在当前状态，"
                                   "报告更新后可重新签署。")))
            row = QHBoxLayout()
            b1 = self._i18n_button(N_("签署报告")); b1.setObjectName("primary")
            b1.clicked.connect(lambda: self.decide(gate, "accept"))
            b2 = self._i18n_button(N_("拒绝签署"))
            b2.clicked.connect(lambda: self.decide(gate, "reject"))
            b3 = self._i18n_button(N_("稍后处理"))
            b3.clicked.connect(lambda: self.statusBar().showMessage(tr("已保留待复核状态，可稍后继续。"), 5000))
            for b in (b1, b2, b3): row.addWidget(b)
            row.addStretch(1); v.addLayout(row)
        return f

    def compare_ica_settings(self, owner):
        from importlib.util import find_spec
        from ..application.derive import fork_run_with_patch
        from ..application.ica_spec import normalize_n_components
        if self.worker or self.cur != owner or self._independent_preview():
            return
        config = (self.store.load_config(owner) or {}).get("ica", {})
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("比较另一种 ICA 设置"))
        form = QFormLayout(dialog)
        method = QComboBox()
        for key in ("fastica", "infomax"):
            method.addItem({"fastica": "FastICA", "infomax": "Infomax"}[key], key)
        method.setCurrentIndex(method.findData(config.get("method", "fastica")))
        form.addRow(tr("ICA 分解方法"), method)

        n_comp = QLineEdit()
        cur_n = config.get("n_components")
        if cur_n is not None:
            n_comp.setText(f"{cur_n * 100:.0f}%" if isinstance(cur_n, float) and 0 < cur_n < 1 else str(cur_n))
        n_comp.setPlaceholderText(tr("整数（如 25）或方差比例（如 0.99 / 99%）"))
        form.addRow(tr("成分数 (n_components)"), n_comp)

        detector = QComboBox()
        detector.addItem(tr("规则检测"), "rule_based")
        detector.addItem("ICLabel", "mne_icalabel")
        detector.model().item(1).setEnabled(find_spec("mne_icalabel") is not None)
        detector.setCurrentIndex(max(0, detector.findData(config.get("artifact_detector"))))
        form.addRow(tr("成分检测器"), detector)
        available = find_spec("mne_icalabel") is not None
        if not available:
            form.addRow(QLabel(tr("安装可选 ICLabel 组件后可比较分类阈值。")))
        thresholds = {}
        for key, label in (("eye blink", tr("眼电")), ("muscle artifact", tr("肌电")),
                           ("heart beat", tr("心电")), ("line noise", tr("工频噪声")), ("channel noise", tr("通道噪声"))):
            box = QDoubleSpinBox()
            box.setRange(0, 1)
            box.setSingleStep(.05)
            box.setValue((config.get("iclabel_thresholds") or {}).get(key, .8))
            form.addRow(label, box)
            thresholds[key] = box
        def refresh():
            is_icl = detector.currentData() == "mne_icalabel"
            for box in thresholds.values():
                box.setEnabled(is_icl)
            if is_icl and not getattr(dialog, "_user_picked_method", False):
                idx_info = method.findData("infomax")
                if idx_info >= 0:
                    method.setCurrentIndex(idx_info)
        def _mark_method_edited():
            dialog._user_picked_method = True
        method.activated.connect(_mark_method_edited)
        detector.currentIndexChanged.connect(refresh)
        refresh()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec() != QDialog.Accepted:
            return
        from ..application.ica_spec import apply_iclabel_method_choice
        from .viewers import confirm_fastica_with_iclabel

        patch = apply_iclabel_method_choice(
            {"artifact_detector": detector.currentData()},
            detector=str(detector.currentData() or "rule_based"),
            method=str(method.currentData() or "fastica"),
            confirm_fastica=lambda: confirm_fastica_with_iclabel(self, dialog.windowTitle()),
        )
        if n_comp.text().strip():
            try:
                patch["n_components"] = normalize_n_components(n_comp.text())
            except ValueError:
                QMessageBox.warning(self, dialog.windowTitle(), tr("ICA 成分数须为至少 2 的整数（如 25）或 0~1 方差比例（如 0.99 / 99%）。"))
                return
        if patch["artifact_detector"] == "mne_icalabel":
            patch["iclabel_thresholds"] = {key: box.value() for key, box in thresholds.items()}
        try:
            result = fork_run_with_patch(self.workspace, self.cur_session, owner, {"ica": patch})
        except ValueError as exc:
            QMessageBox.warning(self, dialog.windowTitle(), str(exc))
            return
        self.cur = result["job_id"]
        self.refresh()
        self.run_to_gate()

    def confirm_epochs(self):
        try:
            from ..application.sessions import submit_gate
            submit_gate(self.workspace, self.cur_session, self.cur, "review_epochs", "accept", advance=False)
        except ValueError as exc:
            QMessageBox.warning(self, tr("分段复核"), str(exc))
            return
        self._append_audit_receipt("review_epochs", "accept", tr("已核对并确认分段试次质量"))
        self.run_to_gate()

    def review_input(self, proposal):
        from ..pipeline.intake import model_summary, isi_summary
        path = self.store.job_dir(self.cur) / "work" / "input_evidence.json"
        evidence = json.loads(path.read_text(encoding="utf-8"))
        dialog = QDialog(self)
        self.i18n.bind_text(dialog, "事件与通道复核", prop="windowTitle")
        dialog.resize(850, 720)
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        layout.addWidget(scroll)
        outer = layout
        layout = QVBoxLayout(body)
        form = QFormLayout()
        config = self.store.load_config(self.cur) or {}
        proposal = config.get("confirmed_intake") or proposal
        identity = dict(config.get("identity") or {})
        subject = QLineEdit(identity.get("subject_id") or "")
        session = QLineEdit(identity.get("session_id") or "")
        group = QLineEdit(identity.get("group") or "")
        self._i18n_form_row(form, N_("被试 ID（研究统计需确认）"), subject)
        self._i18n_form_row(form, N_("采集 Session"), session)
        self._i18n_form_row(form, N_("组别"), group)
        identity_row = QHBoxLayout()
        import_subjects = self._i18n_button(N_("从被试表读取"))
        propose_subject = self._i18n_button(N_("从文件名规则提取"))
        identity_row.addWidget(import_subjects)
        identity_row.addWidget(propose_subject)
        records = (self.store.load_input_manifest(self.cur) or {}).get("records", [])

        def load_identity(table_path=None, pattern=""):
            from ..core.identity import identity_candidate
            try:
                candidate = identity_candidate(records[0]["name"], table_path, pattern) if records else {}
                if not candidate:
                    raise ValueError(tr("当前文件没有匹配的身份记录"))
                identity.update(candidate)
                subject.setText(candidate.get("subject_id") or "")
                session.setText(candidate.get("session_id") or "")
                group.setText(candidate.get("group") or "")
            except (ValueError, OSError, re.error) as exc:
                QMessageBox.warning(dialog, tr("被试身份"), str(exc))

        import re

        def read_table():
            path, _ = QFileDialog.getOpenFileName(dialog, tr("选择被试表"), "", "CSV (*.csv)")
            if path:
                load_identity(table_path=path)

        def read_pattern():
            pattern, ok = QInputDialog.getText(dialog, tr("文件名规则"), tr("正则表达式（包含命名组 subject_id）"))
            if ok and pattern:
                load_identity(pattern=pattern)

        import_subjects.clicked.connect(read_table)
        propose_subject.clicked.connect(read_pattern)
        form.addRow(identity_row)
        source = QComboBox()
        for name, counts in evidence["counts"].items():
            if counts:
                source.addItem(name, name)
        if evidence.get("continuous_windows") or evidence.get("continuous_only"):
            source.addItem("continuous", "continuous")
        source_index = source.findData(str(proposal.get("source", "")))
        if source_index >= 0:
            source.setCurrentIndex(source_index)
        conditions = QTextEdit()
        conditions.setMaximumHeight(100)
        conditions.setPlainText("\n".join(f"{k} = {', '.join(map(str, v))}"
                                           for k, v in (proposal.get("conditions") or {}).items()
                                           if isinstance(v, list)))
        self._i18n_form_row(form, N_("锁时来源"), source)
        self._i18n_form_row(form, N_("条件 = 事件码（每行一组）"), conditions)
        bad_intervals = QLineEdit()
        bad_intervals.setPlaceholderText("12.4–14.1; 30–32")
        bad_intervals.setText("; ".join(f"{a}–{b}" for a, b in proposal.get("bad_intervals_s", [])))
        self._i18n_form_row(form, N_("连续坏区间（秒，可选）"), bad_intervals)
        layout.addLayout(form)
        if evidence.get("coord_status") in {"all_nan", "all_zero", "coincident", "missing", "partial"}:
            from .preset_library import rank_layouts
            names = [row["name"] for row in evidence["channels"] if row["type"] == "eeg"]
            preferred = [row[3] for row in rank_layouts(names)[:2] if row[0]]
            if preferred:
                recommendation = hint_label(tr("推荐前两项：{choices}", choices=" / ".join(preferred)))
                layout.addWidget(recommendation)

        tabs = QTabWidget()
        events = self._i18n_table([N_("来源"), N_("事件码"), N_("标注数"), N_("来源计数"), N_("时间匹配")], stretch=0)
        for name, counts in evidence["counts"].items():
            for code in sorted(set(counts) | set(evidence["comparisons"].get(name, {}))):
                values = evidence["comparisons"].get(name, {}).get(code, {})
                row = events.rowCount()
                events.insertRow(row)
                for i, val in enumerate([name, code, evidence["counts"]["annotations"].get(code, 0),
                                         counts.get(code, 0), values.get("matched", "—")]):
                    item = QTableWidgetItem(str(val))
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    events.setItem(row, i, item)
        channels = self._i18n_table([N_("原始通道"), N_("类型"), N_("处理后名称"), N_("保留")], stretch=0)
        channels.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        for channel in evidence["channels"]:
            name = channel["name"]
            row = channels.rowCount()
            channels.insertRow(row)
            for i, val in enumerate([name, channel["type"], proposal.get("rename", {}).get(name, name)]):
                item = QTableWidgetItem(val)
                if i < 2:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                channels.setItem(row, i, item)
            flag = QTableWidgetItem()
            flag.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            if channel.get("drop_reason"):
                flag.setToolTip(tr(channel["drop_reason"]))  # i18n: dynamic
            flag.setCheckState(Qt.Unchecked if name in proposal.get("drop", []) else Qt.Checked)
            channels.setItem(row, 3, flag)
        event_page=QWidget();ev_layout=QVBoxLayout(event_page)
        summary=QLabel();summary.setWordWrap(True);ev_layout.addWidget(summary);ev_layout.addWidget(events)
        self.i18n.bind_tab(tabs, tabs.addTab(event_page, "事件对照"), "事件对照")
        self.i18n.bind_tab(tabs, tabs.addTab(channels, "通道"), "通道")
        rp=QWidget();rv=QVBoxLayout(rp)
        guide=self._i18n_label(N_("每行定义一个条件。码用逗号分隔，反应窗填 起点,终点（秒）。若填写全部按键码，只看其中首次按键；留空则只看锚点后紧邻的事件。抢按或错键后不再寻找正确键。"))
        guide.setWordWrap(True);rv.addWidget(guide)
        keys=("name","anchor","follow","window_s","stop_at","response_codes")
        rules=self._i18n_table([N_("条件名"),N_("锁时码"),N_("正确反应码"),N_("反应窗 (s)"),N_("终止码"),N_("全部按键码（可选）")])
        rules.setEditTriggers(QAbstractItemView.AllEditTriggers);rv.addWidget(rules)
        def add_rule(rule=None):
            r=rules.rowCount();rules.insertRow(r)
            for j,k in enumerate(keys):
                val=(rule or {}).get(k,"")
                rules.setItem(r,j,QTableWidgetItem(", ".join(map(str,val)) if isinstance(val,list) else str(val)))
        for rule in proposal.get("rules",[]):add_rule(rule)
        bar=QHBoxLayout();rv.addLayout(bar)
        for label,fn in [(N_("添加规则"),lambda:add_rule()),(N_("删除选中规则"),lambda:rules.removeRow(rules.currentRow()) if rules.currentRow()>=0 else None)]:
            b=self._i18n_button(label);b.clicked.connect(lambda _,fn=fn:fn());bar.addWidget(b)
        rv.insertWidget(0, self._i18n_label(N_("填写复合配对规则时，基础事件条件可留空。")))
        rules.setMinimumHeight(100)
        layout.addWidget(rp)
        contrast_form = QFormLayout()
        use_contrast = QCheckBox(tr("生成差异波（A − B）"))
        prior = proposal.get("contrast", {})
        use_contrast.setEnabled(any(step.name in {"compute_erp", "describe_contrast", "plot_diff_wave"}
                                       for step in self.store.load_plan(self.cur).steps))
        use_contrast.setChecked(bool(prior))
        a_box, b_box = QComboBox(), QComboBox()
        title = QLineEdit(prior.get("name", ""))
        contrast_form.addRow(use_contrast)
        contrast_form.addRow(tr("条件 A"), a_box)
        contrast_form.addRow(tr("减去条件 B"), b_box)
        contrast_form.addRow(tr("差异波名称（可选）"), title)
        layout.addLayout(contrast_form)
        def refresh_choices(*_):
            names = [line.split("=", 1)[0].strip() for line in conditions.toPlainText().splitlines() if "=" in line]
            names.extend(cell(row, 0) for row in range(rules.rowCount()))
            for box in (a_box, b_box):
                selected = box.currentData()
                box.clear()
                for name in dict.fromkeys(filter(None, names)):
                    box.addItem(name, name)
                index = box.findData(selected)
                box.setCurrentIndex(index if index >= 0 else min(int(box is b_box), box.count() - 1))
        conditions.textChanged.connect(refresh_choices)
        rules.itemChanged.connect(refresh_choices)
        rules.model().rowsRemoved.connect(refresh_choices)
        def split_codes(text):return [v.strip() for v in re.split("[,，]",text) if v.strip()]
        def cell(r,j):return rules.item(r,j).text().strip() if rules.item(r,j) else ""
        refresh_choices()
        for box, name in zip((a_box, b_box), prior.get("conditions", [])):
            box.setCurrentIndex(box.findData(name))
        def refresh_isi(*_):
            src=source.currentData() or "";rows=evidence["streams"].get(src,[])
            stats=evidence.get("isi",{}).get(src) or isi_summary(rows,evidence["sample_rate"])
            anchors={c for line in conditions.toPlainText().splitlines() if "=" in line for c in split_codes(line.split("=",1)[1])}
            anchors.update(c for r in range(rules.rowCount()) for c in split_codes(cell(r,1)))
            ep=config.get("epoch") or {};span=ep.get("tmax",.8)-ep.get("tmin",-.2)
            sel=sorted({s for c,s in rows if c in anchors})
            overlap=isi_summary([(None,s) for s in sel],evidence["sample_rate"],span)["overlap_pairs"]
            msg = (tr("最小间隔 {minimum} ms · 中位 {median} ms", minimum=f"{stats['min_isi_ms']:.1f}", median=f"{stats['median_isi_ms']:.1f}")
                   if stats["min_isi_ms"] is not None else tr("事件不足两条，无法计算间隔"))
            gaps=stats["large_gaps_s"]
            if gaps: msg += tr(" · 超过 15 s 的空档 {count} 处（可能为暂停或练习段）", count=len(gaps))
            summary.setToolTip("\n".join(tr("采样点 {start} → {end}：{seconds} s", start=g["from_sample"], end=g["to_sample"], seconds=f"{g['seconds']:.2f}") for g in gaps))
            if stats["bounce_pairs"]: msg += tr("\n红色提示：{count} 对事件不足 50 ms；请核查抖动、粘连或合法近邻事件。", count=stats["bounce_pairs"])
            if overlap: msg += tr("\n黄色提示：{count} 对相邻锚点的分段窗重叠；请核查基线，重叠不改变锚点标签。", count=overlap)
            summary.setStyleSheet("color:#e45e58" if stats["bounce_pairs"] else "color:#be851e" if overlap else "")
            summary.setText(msg)
        source.currentTextChanged.connect(refresh_isi);conditions.textChanged.connect(refresh_isi)
        rules.itemChanged.connect(refresh_isi);rules.model().rowsRemoved.connect(refresh_isi);refresh_isi()
        dialog._i18n_refresh_isi = refresh_isi
        self.i18n.bind_refresh(dialog, lambda owner: owner._i18n_refresh_isi())
        layout.addWidget(tabs, 1)
        advice = QTextEdit()
        advice.setReadOnly(True)
        advice.setMaximumHeight(95)
        advice.hide()
        layout.addWidget(advice)
        ai = self._i18n_button(N_("发送脱敏计数，请模型整理差异"))

        def ask():
            from ..agent.llm import chat
            try:
                msg = chat([{"role": "system", "content": "根据编号的对照表整理计数和锁时差异，"
                            "提出候选来源和一条待确认问题，不猜事件条件。不读取外部数据。"},
                            {"role": "user", "content": json.dumps(model_summary(evidence))}])
                advice.setPlainText(msg["content"])
            except Exception as exc:
                advice.setPlainText(tr("模型未返回建议：{error}", error=exc))
            advice.show()
        ai.clicked.connect(ask)
        layout.addWidget(ai)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.i18n.bind_text(buttons.button(QDialogButtonBox.Ok), "确认口径")

        def confirm():
            try:
                mapping = {}
                for line in conditions.toPlainText().splitlines():
                    if not line.strip():
                        continue
                    name, codes = line.split("=", 1)
                    name = name.strip()
                    if name in mapping:
                        raise ValueError(tr("重复的条件：{name}", name=name))
                    mapping[name] = [c.strip() for c in codes.replace("，", ",").split(",") if c.strip()]
                rename, drop = {}, []
                for row in range(channels.rowCount()):
                    name = channels.item(row, 0).text()
                    new = channels.item(row, 2).text().strip()
                    if channels.item(row, 3).checkState() == Qt.Unchecked:
                        drop.append(name)
                    elif name != new:
                        rename[name] = new
                import re
                intervals = [[float(x.strip()) for x in re.split("[-–]", pair)]
                             for pair in re.split("[;；]", bad_intervals.text()) if pair.strip()]
                pairs=[]
                for r in range(rules.rowCount()):
                    rule={k:split_codes(cell(r,j)) for j,k in enumerate(keys)}
                    rule.update(name=cell(r,0),window_s=[float(x) for x in rule["window_s"]],mode="first")
                    if not rule["response_codes"]:rule.pop("response_codes")
                    pairs.append(rule)
                decision = dict(source=source.currentData() or "", conditions=mapping,
                                                          rename=rename, drop=drop, bad_intervals_s=intervals,
                                                          **({"rules":pairs} if pairs else {}),
                                                          **({"contrast": {"conditions": [a_box.currentData(), b_box.currentData()],
                                                                           "name": title.text().strip() or f"{a_box.currentData()} − {b_box.currentData()}"}}
                                                             if use_contrast.isChecked() else {}))
                pending = self.store.load_review(self.cur,"review_intake")
                if pending and pending.decision == "pending" and self.cur_session:
                    from ..application.sessions import submit_gate
                    submit_gate(self.workspace,self.cur_session,self.cur,"review_intake","modify",decision,advance=False)
                else:
                    self.runner.confirm_intake(self.cur,decision)
                if subject.text().strip():
                    self.runner.confirm_identity(self.cur, {
                        "subject_id": subject.text(), "session_id": session.text(), "group": group.text(),
                        "covariates": identity.get("covariates", {}),
                    })
            except (ValueError, TypeError) as exc:
                QMessageBox.warning(dialog, tr("确认口径"), str(exc))
                return
            dialog.accept()
        buttons.accepted.connect(confirm)
        buttons.rejected.connect(dialog.reject)
        outer.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            self._append_audit_receipt("review_intake", "accept", tr("已在弹窗确认事件/通道口径"))
            self.run_to_gate()

    def _eog_review_card(self, r: dict) -> QFrame:
        """低导联去眼电复核：处理前后对比 + 采用/不采用（无 ICA 成分列表）。"""
        ev, prop = r.get("evidence") or {}, r.get("proposal") or {}
        f = QFrame(); f.setObjectName("card")
        outer = QVBoxLayout(f); outer.setContentsMargins(14, 12, 14, 12); outer.setSpacing(8)
        t = self._i18n_label(N_("待复核 · 低导联去眼电（小波+RLS）")); t.setObjectName("cardTitle")
        outer.addWidget(t)
        img = QLabel(); img.setAlignment(Qt.AlignCenter); img.setMinimumHeight(260)
        prev = self.store.job_dir(self.cur) / "work" / (ev.get("compare_figure") or "eog_review.png")
        if prev.exists():
            pm = QPixmap(str(prev))
            img.setPixmap(pm.scaled(img.width() or 900, 420, Qt.KeepAspectRatio,
                                    Qt.SmoothTransformation))
        else:
            img.setText(tr("（无对比图）")); img.setObjectName("hint")
        outer.addWidget(img)
        fp = prop.get("treated_channels") or []
        fingerprint = tr(" · 适配器指纹 {fingerprint}", fingerprint=ev.get("adapter_fingerprint", "")) if ev.get("adapter_fingerprint") else ""
        outer.addWidget(hint_label(tr("依据：{rule}。处理后通道：{channels}{fingerprint}",
                                       rule=ev.get("rule", ""), channels=", ".join(fp) or "—", fingerprint=fingerprint)))
        outer.addWidget(self._i18n_hint(N_("决定含义：「采用当前结果」后续分段/分析使用去眼电后数据；"
                                   "「不采用」退回滤波后原始数据继续；稍后处理保持等待。")))
        row = QHBoxLayout()
        b1 = self._i18n_button(N_("采用当前结果")); b1.setObjectName("primary")
        b1.clicked.connect(lambda: self.decide("review_eog", "accept"))
        b2 = self._i18n_button(N_("不采用"))
        b2.clicked.connect(lambda: self.decide("review_eog", "modify", applied={"adopt": False}))
        b3 = self._i18n_button(N_("稍后处理"))
        for b in (b1, b2, b3): row.addWidget(b)
        row.addStretch(1); outer.addLayout(row)
        return f

    def reopen_gate(self, gate: str) -> None:
        if not self.cur: return
        self.runner.reopen_gate(self.cur, gate)
        self.load_snapshot()

    def decide(self, gate: str, decision: str, applied=None) -> None:
        if not self.cur or self.worker or self._independent_preview():
            return
        review = self.store.load_review(self.cur, gate)
        if review is None:
            QMessageBox.information(self, tr("复核"), tr("没有待复核项：{gate}", gate=gate)); return
        if review.decision != "pending":
            QMessageBox.information(self, tr("复核"), tr("该闸门已复核（{decision}），不再重复应用", decision=review.decision)); return
        from ..application.sessions import submit_gate
        submit_gate(self.workspace, self.cur_session, self.cur, gate, decision, applied, advance=False)
        self._append_audit_receipt(gate, decision, tr("人工复核已完成，继续推进下游"))
        self.run_to_gate()

    # ================================================================ 04 结果
    def _build_results_view(self) -> QWidget:
        v = QVBoxLayout(); v.setContentsMargins(18, 16, 18, 30); v.setSpacing(12)
        split = QSplitter(Qt.Horizontal)

        left = QFrame(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self._i18n_label(N_("产物（单击预览，双击打开完整查看器）")))
        self.art_list = QListWidget()
        self.art_list.currentRowChanged.connect(self._show_artifact)
        self.art_list.itemDoubleClicked.connect(lambda _item: self.open_artifact_viewer())
        lv.addWidget(self.art_list, 1)
        split.addWidget(left)

        right = QFrame(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0)
        self.art_preview = ArtifactPreview()
        self.art_preview.open_requested.connect(lambda path: self.open_path_viewer(path, embed=False))
        rv.addWidget(self.art_preview, 1)
        cap = QHBoxLayout()
        self.art_caption = mono_label(); self.art_caption.setWordWrap(True)
        cap.addWidget(self.art_caption, 1)
        rv.addLayout(cap)
        brow = QHBoxLayout()
        b_add = self._i18n_button(N_("加入报告")); b_add.setObjectName("primary")
        b_add.clicked.connect(self.add_to_report)
        b_data = self._i18n_button(N_("查看数据"))
        b_data.clicked.connect(self.show_artifact_data)
        b_open = self._i18n_button(N_("打开文件"))
        b_open.clicked.connect(self.open_artifact)
        brow.addWidget(b_add); brow.addWidget(b_data); brow.addWidget(b_open); brow.addStretch(1)
        rv.addLayout(brow)
        split.addWidget(right)
        split.setSizes([420, 620])
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        v.addWidget(split, 1)

        # 来源与处理记录（默认收起）
        trace_box = QFrame(); trace_box.setObjectName("card")
        tv = QVBoxLayout(trace_box); tv.setContentsMargins(14, 10, 14, 10)
        trow = QHBoxLayout()
        trow.addWidget(self._i18n_label(N_("来源与处理记录")))
        trow.addStretch(1)
        self.btn_trace = QPushButton(tr("展开"))
        self.i18n.bind_refresh(self, self._retranslate_trace)
        self.btn_trace.clicked.connect(self._toggle_trace)
        trow.addWidget(self.btn_trace)
        tv.addLayout(trow)
        self.trace_table = self._i18n_table([N_("键"), N_("值")], stretch=1)
        self.trace_table.setVisible(False)
        self.trace_table.setMinimumHeight(220)
        tv.addWidget(self.trace_table)
        v.addWidget(trace_box)
        w = QWidget(); w.setLayout(v)
        return w

    def _toggle_trace(self) -> None:
        vis = not self.trace_table.isVisible()
        self.trace_table.setVisible(vis)
        self._retranslate_trace()

    def _retranslate_trace(self) -> None:
        self.btn_trace.setText(tr("收起") if self.trace_table.isVisible() else tr("展开"))

    def _selected_artifact(self) -> dict | None:
        item = self.art_list.currentItem()
        return self._artifact_by_id(item.data(Qt.UserRole)) if item else None

    def _job_basket_owner(self, owner: str, *, store=None):
        from ..application.delivery_basket import BasketOwner

        if owner == self.cur and store is None:
            return self.current_basket_owner()
        store = store or self._store_for(owner)
        version = ""
        if owner and store.exists(owner):
            try:
                version = (store.load_plan(owner).to_dict().get("plan_hash") or "")[:12]
            except Exception:
                version = ""
        return BasketOwner("job", owner, version)

    def _report_selection(self, owner=None) -> list[dict]:
        from ..application.delivery_basket import load_basket

        owner = owner or self.cur
        if owner:
            target = self._job_basket_owner(owner)
            return load_basket(target, home=self.user_home_root(), store=self._store_for(owner))
        if self._golden_context_active and self.golden_demo and not self._independent_preview():
            return load_basket(self.current_basket_owner(), home=self.user_home_root(), store=self.golden_store)
        return []

    def _save_report_selection(self, sel: list[dict], owner=None) -> None:
        from ..application.delivery_basket import save_basket

        owner = owner or self.cur
        if owner:
            target = self._job_basket_owner(owner)
            save_basket(target, sel, home=self.user_home_root(), store=self._store_for(owner))
        elif self._golden_context_active and self.golden_demo and not self._independent_preview():
            save_basket(self.current_basket_owner(), sel, home=self.user_home_root(), store=self.golden_store)
        self._update_delivery_badge()

    def add_to_report(self) -> None:
        a = self._selected_artifact()
        if not a: return
        self.add_to_report_id(a["artifact_id"], owner=self.cur)

    def show_artifact_data(self) -> None:
        a = self._selected_artifact()
        if not a: return
        self.select_view("results")
        self.art_preview.set_source(self._store_for(self.cur).job_dir(self.cur) / "work" / a["path"])

    def _show_artifact(self, r: int) -> None:
        a = self._selected_artifact()
        if not a or not self.cur:
            self.art_preview.clear(); self.art_caption.clear(); return
        p = self._store_for(self.cur).job_dir(self.cur) / "work" / a["path"]
        self.art_caption.setText(f"{a['kind']} · {a['path']} · sha256 {a['sha256'][:12]}"
                                 + (tr(" · 已加入交付篮") if self._in_report(a) else ""))
        self.art_preview.set_source(p)

    def _in_report(self, a: dict) -> bool:
        return any(s["artifact_id"] == a["artifact_id"] for s in self._report_selection())

    def open_artifact(self) -> None:
        self.open_artifact_viewer()

    def open_artifact_viewer(self) -> None:
        """所有产物都走统一查看器；没有对应查看器时退回系统默认程序。"""
        a = self._selected_artifact()
        if not a:
            return
        p = self._store_for(self.cur).job_dir(self.cur) / "work" / a["path"]
        if not p.exists():
            QMessageBox.information(self, tr("产物"), tr("文件缺失：{path}", path=p))
            return
        try:
            self.open_path_viewer(str(p), embed=False)
        except Exception as exc:
            QMessageBox.information(self, tr("产物"), tr("没有可用的内置查看器（{error}），改用系统程序打开", error=exc))
            os.startfile(p)

    def open_artifact_by_id(self, artifact_id: str) -> None:
        artifact = self._artifact_by_id(artifact_id)
        if artifact:
            store = self._store_for(self.cur)
            self.open_path_viewer(str(store.job_dir(self.cur) / "work" / artifact["path"]), embed=True)

    def _refresh_results(self) -> None:
        if not self.snap:
            self.art_list.clear(); self.art_preview.clear(); self.art_caption.clear()
            self.trace_table.setRowCount(0); return
        item = self.art_list.currentItem()
        selected = item.data(Qt.UserRole) if item else None
        sel_ids = {s["artifact_id"] for s in self._report_selection()}
        self.art_list.blockSignals(True)
        self.art_list.clear()
        selected_row = 0
        for a in self.snap["manifest"].get("artifacts") or []:
            if (a.get("meta") or {}).get("superseded"):
                continue
            badge = tr("  ◈已入报告") if a["artifact_id"] in sel_ids else ""
            item = QListWidgetItem(f"{a['kind']:<8} {a['path']}{badge}")
            item.setData(Qt.UserRole, a["artifact_id"])
            item.setToolTip(a["path"])
            if a["artifact_id"] == selected:
                selected_row = self.art_list.count()
            self.art_list.addItem(item)
        self.art_list.blockSignals(False)
        if self.art_list.count():
            self.art_list.setCurrentRow(selected_row)
        else:
            self.art_preview.clear(); self.art_caption.clear()
        trace = self.snap["manifest"].get("trace") or {}
        rows = [(tr("输入哈希"), trace.get("input_hash")), (tr("配置哈希"), trace.get("config_hash")),
                (tr("规格哈希"), trace.get("spec_hash")), (tr("计划哈希"), trace.get("plan_hash")),
                (tr("算法版本"), trace.get("algorithm_version")),
                (tr("剔除成分"), "、".join(map(str, trace.get("removed_components") or [])) or tr("无")),
                (tr("标记通道"), "、".join(trace.get("flagged_channels") or []) or tr("无")),
                (tr("警告"), "；".join(trace.get("warnings") or []) or tr("无")),
                (tr("人工决定"), "、".join(trace.get("decisions") or []) or tr("无"))]
        self.trace_table.setRowCount(0)
        for k, val in rows:
            r = self.trace_table.rowCount(); self.trace_table.insertRow(r)
            self.trace_table.setItem(r, 0, QTableWidgetItem(k))
            self.trace_table.setItem(r, 1, QTableWidgetItem(str(val or "")))

    # ================================================================ 05 报告
    def _build_report_view(self) -> QWidget:
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        # 左：章节目录
        left = QFrame(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        # ReportProfile controls are deliberately small: the same JSON profile
        # is consumed by the headless renderer and by the future batch dialog.
        profile_box = QFrame(); profile_layout = QFormLayout(profile_box)
        profile_layout.setRowWrapPolicy(QFormLayout.DontWrapRows)
        profile_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.report_institution_edit = QLineEdit("")
        self.report_template_edit = QLineEdit("")
        self.i18n.bind_text(self.report_template_edit, "可选 DOCX 模板路径", prop="placeholderText")
        self.report_observations = QPlainTextEdit()
        self.report_observations.setMaximumHeight(75)
        self.report_signer = QLineEdit()
        self.report_components_edit = QLineEdit("")
        self.i18n.bind_text(self.report_components_edit, "可选，逗号分隔：P300,N170", prop="placeholderText")
        self._i18n_form_row(profile_layout, N_("机构名称"), self.report_institution_edit)
        self._i18n_form_row(profile_layout, N_("模板路径"), self.report_template_edit)
        identity = (("subject_id", N_("受试者编号")), ("group", N_("组别")), ("session_id", N_("访视编号")),
                    ("record_name", N_("记录名称")), ("patient_id", N_("登记编号")), ("gender", N_("性别")), ("age", N_("年龄")))
        self.report_identity = {}
        for key, label in identity:
            self.report_identity[key] = field = QLineEdit()
            self._i18n_form_row(profile_layout, label, field)
        from ..config.resolver import load_erp_components
        chips = QWidget()
        chip_grid = QGridLayout(chips)
        chip_grid.setContentsMargins(0, 0, 0, 0)
        self.report_chips = {}
        for i, name in enumerate(load_erp_components()):
            chip = QCheckBox(name)
            chip_grid.addWidget(chip, i // 3, i % 3)
            self.report_chips[name] = chip
        def reflect_chips(text):
            selection = set(text.replace("，", ",").split(","))
            for name, chip in self.report_chips.items():
                chip.blockSignals(True)
                chip.setChecked(name in selection or "*" in selection)
                chip.blockSignals(False)
        self.report_components_edit.textChanged.connect(reflect_chips)
        for chip in self.report_chips.values():
            chip.toggled.connect(lambda _: self.report_components_edit.setText(",".join(
                name for name, box in self.report_chips.items() if box.isChecked())))
        profile_layout.addRow(self._i18n_label(N_("ERP 成分")))
        profile_layout.addRow(chips)
        self.report_components_edit.hide()
        self._i18n_form_row(profile_layout, N_("所见与印象"), self.report_observations)
        self._i18n_form_row(profile_layout, N_("签核人"), self.report_signer)
        self.report_auto = QCheckBox()
        self.i18n.bind_text(self.report_auto, "纳入客观试次统计")
        profile_layout.addRow(self.report_auto)
        self.report_signature_source = None
        self.report_signature_label = self._i18n_label(N_("未选择签名图片"))
        self.report_signature_label.setWordWrap(True)
        signature_row = QHBoxLayout()
        signature_row.addWidget(self.report_signature_label, 1)
        choose_signature = self._i18n_button(N_("选择 PNG"))
        choose_signature.clicked.connect(self.choose_report_signature)
        signature_row.addWidget(choose_signature)
        clear_signature = self._i18n_button(N_("清除"))
        clear_signature.clicked.connect(self.clear_report_signature)
        signature_row.addWidget(clear_signature)
        profile_layout.insertRow(0, signature_row)
        profile_layout.insertRow(0, self._i18n_label(N_("手写签名")))
        self.report_language = QComboBox()
        self.i18n.bind_combo(self.report_language, (("", N_("跟随界面语言")), ("zh-CN", N_("简体中文")), ("en", "English")))
        self._i18n_form_row(profile_layout, N_("报告语言"), self.report_language)
        save_profile = self._i18n_button(N_("保存本次报告配置"))
        save_profile.clicked.connect(self.save_report_profile)
        profile_layout.addRow("", save_profile)
        lv.addWidget(profile_box)
        lv.addWidget(self._i18n_label(N_("章节目录")))
        self.toc_list = QListWidget()
        lv.addWidget(self.toc_list, 1)
        selection_caption = self._i18n_label(N_("独立选材（图 / 表 / 片段 / 测量）"))
        selection_caption.setWordWrap(True)
        lv.addWidget(selection_caption)
        self.report_pick_list = QListWidget(); lv.addWidget(self.report_pick_list, 1)
        pick_buttons = QHBoxLayout()
        for label, callback in [(N_("上移"), lambda: self.move_report_selection(-1)),
                                (N_("下移"), lambda: self.move_report_selection(1)),
                                (N_("移除"), self.remove_report_selection)]:
            button = self._i18n_button(label); button.clicked.connect(callback); pick_buttons.addWidget(button)
        lv.addLayout(pick_buttons)
        for widget in (left, profile_box):
            widget.setMinimumWidth(0)
            widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        receipt_column = QWidget()
        receipt_column.setMinimumWidth(315)
        receipt_column.setMaximumWidth(420)
        receipt_layout = QVBoxLayout(receipt_column)
        receipt_layout.setContentsMargins(0, 0, 0, 0)
        receipt_layout.addWidget(self._wrap(left), 1)
        split.addWidget(receipt_column)
        # 中：预览 / 操作
        mid = QFrame(); mv = QVBoxLayout(mid); mv.setContentsMargins(0, 0, 0, 0)
        self.report_status = self._i18n_label(N_("状态：草稿 · 待签署"))
        mv.addWidget(self.report_status)
        self.report_summary = QTextBrowser(objectName="reportPaper")
        self.report_summary.setOpenExternalLinks(False)
        self.report_summary.setMinimumHeight(250)
        self.report_summary.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._report_preview_timer = QTimer(self)
        self._report_preview_timer.setSingleShot(True)
        self._report_preview_timer.timeout.connect(self.preview_report_edits)
        for field in (self.report_observations, self.report_signer, self.report_components_edit, *self.report_identity.values()):
            field.textChanged.connect(lambda: self._report_preview_timer.start(175))
        self.report_auto.toggled.connect(lambda: self._report_preview_timer.start(175))
        self.report_language.currentIndexChanged.connect(lambda: self._report_preview_timer.start(175))
        mv.addWidget(self.report_summary, 1)
        brow = QHBoxLayout()
        files = self._i18n_button(N_("文档操作"))
        more = QMenu(files)
        files.setMenu(more)
        for title, callback in ((N_("打开 docx"), self.open_report), (N_("导出为…"), self.export_report),
                                (N_("导出 Word 签批摘要"), self.export_brief_report),
                                (N_("按当前选材重新生成"), self.regenerate_report),
                                (N_("生成本对话批次汇总"), self.generate_batch_report_from_session)):
            action = more.addAction("", callback)
            self.i18n.bind_action(action, title)  # i18n: dynamic
        brow.addWidget(files)
        brow.addStretch(1)
        receipt_layout.insertLayout(0, brow)
        self.events_list = QListWidget(self)
        self.events_list.hide()
        split.addWidget(mid)
        split.setSizes([395, 620])
        w = QWidget(); wl = QHBoxLayout(w); wl.setContentsMargins(18, 16, 18, 30)
        wl.addWidget(split)
        self.report_studio = w
        page = QWidget()
        self.report_page_layout = QVBoxLayout(page)
        self.report_page_layout.setContentsMargins(0, 0, 0, 0)
        self.report_page_layout.addWidget(w)
        return page

    def choose_report_signature(self):
        if not self.cur or self._independent_preview():
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("手写签名"), "", "PNG (*.png)")
        if not path:
            return
        try:
            from PIL import Image
            with Image.open(path) as image:
                if image.format != "PNG" or Path(path).stat().st_size > 2 * 1024**2:
                    raise ValueError(tr("请选择不超过 2 MiB 的 PNG 图片。"))
                image.verify()
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("手写签名"), str(error))
            return
        self.report_signature_source = Path(path)
        self.report_signature_label.setText(Path(path).name)
        self.preview_report_edits()

    def clear_report_signature(self):
        self.report_signature_source = None
        self.report_signature_label.setText(tr("未选择签名图片"))
        self.preview_report_edits()

    def _live_report_bundle(self):
        from ..core.objects import sha256_file
        from ..report.bundle import ReportBundle, figure_provenance

        work = self.store.job_dir(self.cur) / "work"
        path = work / "report_bundle.json"
        if not path.is_file():
            return None
        bundle = ReportBundle.load(path)
        bundle.profile["layout"] = {**bundle.profile.get("layout", {}), "compact": True}
        bundle.profile["report_lang"] = self.report_language.currentData() or get_lang()
        bundle.profile["institution"] = {**bundle.profile.get("institution", {}), "name": self.report_institution_edit.text().strip()}
        for key, editor in self.report_identity.items():
            bundle.identity[key] = editor.text().strip()
        selection = self._report_selection()
        if selection:
            figures = []
            for item in sorted(selection, key=lambda entry: entry.get("order", 0)):
                identifier = item["artifact_id"]
                artifact = self._artifact_by_id(identifier)
                if artifact and artifact.get("meta", {}).get("superseded"):
                    continue
                filename = artifact["path"] if artifact else item.get("path")
                if not filename or (work / filename).suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                source = (work / filename).resolve()
                provenance = item.get("provenance") or {}
                if provenance:
                    origin = self._artifact_by_id(provenance.get("artifact_id"))
                    if (provenance.get("job_id") != self.cur or not origin or origin.get("meta", {}).get("superseded")
                            or origin["sha256"] != provenance.get("source_sha256")):
                        continue
                if not source.is_relative_to(work.resolve()):
                    continue
                expected = artifact.get("sha256") if artifact else item.get("meta", {}).get("sha256")
                if not expected or not source.is_file() or sha256_file(source) != expected:
                    continue
                figures.append(dict(path=str(source), artifact_id=identifier,
                    caption=item.get("caption") or tr("本次执行图件"),
                    provenance=item.get("provenance") or figure_provenance(self.store, self.cur, identifier,
                        bundle.identity.get("subject_id") or bundle.identity.get("record_name"))))
            bundle.figures = figures
        selected = set(self.report_components_edit.text().split(","))
        if "*" not in selected:
            bundle.metrics = [row for row in bundle.metrics if not row.get("component") or row["component"] in selected]
        bundle.conclusion["text"] = self.report_observations.toPlainText()
        if self.report_auto.isChecked():
            assets = self.snap.get("manifest", {}).get("artifacts", []) if self.snap else []
            meta = next((item.get("meta", {}) for item in reversed(assets) if item["kind"] == "epochs"
                         and item.get("meta", {}).get("condition_counts")), {})
            bundle.conclusion["observed_counts"] = meta.get("condition_counts", {})
        else:
            bundle.conclusion.pop("observed_counts", None)
        bundle.signature["doctor"] = self.report_signer.text().strip()
        bundle.signature.pop("image_path", None)
        if self.report_signature_source and self.report_signature_source.is_file():
            bundle.signature["image_path"] = str(self.report_signature_source)
        return bundle

    def export_brief_report(self):
        if not self.cur or self._independent_preview():
            return
        bundle = self._live_report_bundle()
        if bundle is None:
            QMessageBox.information(self, tr("报告"), tr("请先生成报告"))
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 Word 签批摘要"), "ERP.docx", "Word (*.docx)")
        if path:
            from ..report.render_docx import render_docx
            try:
                bundle.freeze()
                render_docx(bundle, Path(path).with_suffix(".docx"))
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, tr("报告"), str(error))

    def export_clean_signal(self, store=None):
        if not self.snap or self.worker or self._independent_preview():
            return
        active_store = store or self._store_for(self.cur)
        artifact = active_store.active_id(self.cur, "raw")
        entry = self._artifact_by_id(artifact) if artifact else None
        if not entry or entry.get("step") not in {"preprocess", "apply_ica", "apply_wavelet_eog", "refilter"}:
            QMessageBox.information(self, tr("导出清理后的 EEG"), tr("当前执行没有可导出的清理后连续波形。"))
            return
        path, selected = QFileDialog.getSaveFileName(self, tr("导出清理后的 EEG"), "clean-raw.fif", "FIF (*.fif);;EEGLAB (*.set);;MATLAB (*.mat)")
        if not path:
            return
        try:
            import mne
            suffix = {"FIF (*.fif)": ".fif", "EEGLAB (*.set)": ".set", "MATLAB (*.mat)": ".mat"}[selected]
            output = Path(path).with_suffix(suffix)
            source = active_store.active_path(self.cur, "raw")
            original = (self.snap.get("input_manifest") or {}).get("records", [])
            protected = [source, *(row.get("path") for row in original), self.snap["plan"].get("input_root")]
            if output.resolve() in {Path(candidate).resolve() for candidate in protected if candidate}:
                raise ValueError(tr("请选择新的导出文件名。"))
            with mne.io.read_raw_fif(source, preload=False, verbose="ERROR") as raw:
                if suffix == ".fif":
                    raw.save(output, overwrite=True, verbose="ERROR")
                elif suffix == ".set":
                    mne.export.export_raw(output, raw, fmt="eeglab", overwrite=True, verbose="ERROR")
                else:
                    from scipy.io import savemat
                    from ..core.store import atomic_output
                    with atomic_output(output) as stream:
                        savemat(stream.file, {"data_volts": raw.get_data(), "sfreq": raw.info["sfreq"],
                                        "channels": raw.ch_names, "times_s": raw.times})
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            QMessageBox.warning(self, tr("导出清理后的 EEG"), str(error))

    def preview_report_edits(self):
        if not self.cur or self._independent_preview() or not self.report_studio.isVisible():
            return
        from ..report.render_html import render_html

        try:
            bundle = self._live_report_bundle()
        except (OSError, ValueError):
            return
        if bundle is not None:
            self.report_summary.setHtml(render_html(bundle))

    def save_report_profile(self) -> None:
        """Persist only report presentation overrides; EEG calculations stay frozen."""
        if not self.cur or self.worker or self._independent_preview():
            return
        plan = self.store.load_plan(self.cur)
        override = {"institution": {"name": self.report_institution_edit.text().strip() or ""},
                    "template_path": self.report_template_edit.text().strip(),
                    "components": [item.strip() for item in self.report_components_edit.text().replace("，", ",").split(",") if item.strip()]}
        if self.report_language.currentData():
            override["report_lang"] = self.report_language.currentData()
        if override["template_path"]:
            from ..report.preflight import inspect_template
            try:
                check = inspect_template(override["template_path"])
                if check["unknown"]: raise ValueError(tr("未知字段：{fields}", fields="、".join(check["unknown"])))
                self.statusBar().showMessage(tr("模板匹配：{fields}", fields="、".join(check["matched"])), 8000)
            except Exception as exc:
                QMessageBox.warning(self,tr("模板预检"),str(exc));return
        plan.parsed["report_override"] = override
        plan.parsed["report_conclusion"] = self.report_observations.toPlainText().strip()
        plan.parsed["doctor_name"] = self.report_signer.text().strip()
        plan.parsed["identity"] = {**(plan.parsed.get("identity") or {}), **{key: field.text().strip() for key, field in self.report_identity.items()}}
        plan.parsed["report_auto_observations"] = self.report_auto.isChecked()
        plan.parsed.pop("report_signature_image", None)
        if self.report_signature_source:
            from ..core.objects import sha256_bytes
            from ..core.store import atomic_output
            image = self.report_signature_source.read_bytes()
            rel = f"report_assets/signature-{sha256_bytes(image)[:16]}.png"
            with atomic_output(self.store.job_dir(self.cur) / "work" / rel) as out:
                out.write(image)
            plan.parsed["report_signature_image"] = rel
        self.store.save_plan(plan)
        config = self.store.load_config(self.cur) or {}
        report = dict(config.get("report") or {})
        report["institution"] = {**(report.get("institution") or {}), **override["institution"]}
        report["template_path"] = override["template_path"]
        report["components"] = override["components"]
        if override.get("report_lang"):
            report["report_lang"] = override["report_lang"]
        else:
            report.pop("report_lang", None)
        self.store.save_config(self.cur, {**config, "report": report})
        self.runner.reopen_gate(self.cur, "report_final", reason="报告配置更新")
        self.run_to_gate()

    def export_report_svg(self):
        if not self.snap or self._independent_preview():
            return
        artifacts = [a for a in self.snap["manifest"]["artifacts"]
                     if a["kind"] == "evoked" and not a.get("meta", {}).get("superseded")]
        if not artifacts:
            QMessageBox.information(self, tr("导出 ERP 矢量图"), tr("没有可浏览的波形"))
            return
        try:
            import mne
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from .workbench_style import export_figure
            figure = Figure(layout="constrained")
            FigureCanvasAgg(figure)
            axes = figure.subplots()
            for artifact in artifacts:
                path = self.store.job_dir(self.cur) / "work" / artifact["path"]
                for evoked in mne.read_evokeds(path, verbose="ERROR"):
                    evoked.pick("eeg", exclude="bads")
                    channel = next((n for n in ("Pz", "Cz", "CPz") if n in evoked.ch_names), evoked.ch_names[0])
                    axes.plot(evoked.times*1000, evoked.get_data(picks=[channel])[0]*1e6,
                              label=f"{evoked.comment} · {channel}")
            axes.set(xlabel=tr("时间 (ms)"), ylabel=tr("幅值 (µV)"))
            axes.legend()
            if self.wb_polarity.isChecked():
                axes.invert_yaxis()
            export_figure(self, figure, self.appearance, "ERP.svg")
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, tr("导出 ERP 矢量图"), str(exc))

    def export_report_tables(self):
        if not self.snap or self._independent_preview():
            return
        filename, selected = QFileDialog.getSaveFileName(self, tr("导出指标长表与 SPSS 宽表"), "ERP-tables.xlsx",
                                                         "Excel (*.xlsx);;CSV ZIP (*.zip);;SPSS SAV ZIP (*.zip)")
        if not filename:
            return
        try:
            import pandas as pd
            from ..core.store import atomic_output

            work = self.store.job_dir(self.cur) / "work"
            tables = []
            for item in self.snap["manifest"].get("artifacts", []):
                if item["kind"] != "table" or item.get("meta", {}).get("superseded"):
                    continue
                path = work / item["path"]
                if path.suffix.lower() == ".csv" and path.is_file():
                    tables.append(pd.read_csv(path))
            if not tables:
                raise ValueError(tr("当前执行没有可导出的指标表。"))
            long = pd.concat(tables, ignore_index=True)
            candidates = [name for name in ("condition", "channel", "component", "window_name", "method", "band") if name in long]
            metrics = [name for name in long.select_dtypes(include="number").columns if name not in candidates]
            keys = long[candidates].fillna("").astype(str).agg("_".join, axis=1) if candidates else pd.Series("", index=long.index)
            # Include occurrence indices to preserve repeated measurements without aggregating them.
            occurrence = keys.groupby(keys, sort=False).cumcount().add(1)
            wide_row = {}
            import re
            for i, (key, instance) in enumerate(zip(keys, occurrence)):
                for metric in metrics:
                    stem = re.sub(r"[^A-Za-z0-9_]", "_", f"m_{key}_{instance}_{metric}")[:60]
                    name = stem
                    if name in wide_row:
                        name = f"{stem[:51]}_{i}_{len(wide_row)}"
                    wide_row[name] = long.iloc[i][metric]
            wide = pd.DataFrame([wide_row])
            if selected.startswith("Excel"):
                with atomic_output(Path(filename).with_suffix(".xlsx")) as stream:
                    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
                        long.to_excel(writer, sheet_name="Long", index=False)
                        wide.to_excel(writer, sheet_name="Wide", index=False)
            else:
                from zipfile import ZipFile, ZIP_DEFLATED
                with atomic_output(Path(filename).with_suffix(".zip")) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as archive:
                    archive.writestr("long.csv", long.to_csv(index=False).encode("utf-8-sig"))
                    if selected.startswith("SPSS"):
                        import pyreadstat
                        from tempfile import TemporaryDirectory
                        with TemporaryDirectory() as folder:
                            sav = Path(folder) / "wide.sav"
                            pyreadstat.write_sav(wide, str(sav))
                            archive.write(sav, "wide.sav")
                    else:
                        archive.writestr("wide.csv", wide.to_csv(index=False).encode("utf-8-sig"))
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            QMessageBox.warning(self, tr("导出指标长表与 SPSS 宽表"), str(exc))

    def export_mne_script(self, store=None):
        if not self.cur or self.worker or self._independent_preview():
            return
        active_store = store or self._store_for(self.cur)
        path, _ = QFileDialog.getSaveFileName(self, tr("导出独立 MNE 脚本与本地检查点"), "eegh.zip", "ZIP (*.zip)")
        if path:
            from ..report.script_export import export_preprocessing
            try:
                export_preprocessing(active_store, self.cur, path)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, tr("导出独立 MNE 脚本与本地检查点"), str(exc))

    def export_reproduction(self, store=None):
        if not self.cur:
            return
        active_store = store or self._store_for(self.cur)
        from ..report.reproduce import export_reproduction
        path, _ = QFileDialog.getSaveFileName(self, tr("导出复现包（分享前请检查标签与审批内容）"), self.cur + "-replay.zip", "ZIP (*.zip)")
        if path:
            try:
                export_reproduction(active_store, self.cur, path)
            except Exception as exc:
                QMessageBox.warning(self, tr("导出复现包"), str(exc))

    def generate_batch_report_from_session(self) -> None:
        if not self.cur_session:
            return
        destination = QFileDialog.getExistingDirectory(self, tr("选择批次报告输出目录"))
        if not destination:
            return
        try:
            override = {"institution": {"name": self.report_institution_edit.text().strip() or ""},
                        "template_path": self.report_template_edit.text().strip(),
                        "components": [item.strip() for item in self.report_components_edit.text().replace("，", ",").split(",") if item.strip()]}
            if self.report_language.currentData():
                override["report_lang"] = self.report_language.currentData()
            profile_path, _ = QFileDialog.getOpenFileName(self, tr("选择批次报告覆盖 JSON（可选）"), "", tr("JSON 配置 (*.json)"))
            if profile_path:
                payload = json.loads(Path(profile_path).read_text(encoding="utf-8"))
                override.update(payload.get("values") or payload.get("profile") or payload)
            summary = self.workspace.generate_batch_reports(self.cur_session, destination, profile_override=override)
            QMessageBox.information(self, tr("批量报告"), tr("已生成 {generated} 份报告，另有 {excluded} 条待复核/异常记录。", generated=len(summary.get("generated", [])), excluded=len(summary.get("excluded", []))))
        except Exception as exc:
            QMessageBox.warning(self, tr("批量报告"), str(exc))

    def open_report(self) -> None:
        rep = self._report_artifact()
        if rep:
            os.startfile(self.store.job_dir(self.cur) / "work" / rep["path"])
        else:
            QMessageBox.information(self, tr("报告"), tr("执行生成报告后，可在这里核对排版。"))

    def export_report(self) -> None:
        rep = self._report_artifact()
        if not rep:
            QMessageBox.information(self, tr("报告"), tr("尚未生成报告")); return
        src = self.store.job_dir(self.cur) / "work" / rep["path"]
        dst, _ = QFileDialog.getSaveFileName(self, tr("导出报告"), os.path.basename(src), "Word (*.docx)")
        if dst:
            shutil_copy(src, dst)
            QMessageBox.information(self, tr("导出"), tr("已导出到：{path}", path=dst))

    def move_report_selection(self, delta: int) -> None:
        row = self.report_pick_list.currentRow()
        selection = self._report_selection()
        target = row + delta
        if row < 0 or not (0 <= target < len(selection)):
            return
        selection[row], selection[target] = selection[target], selection[row]
        for index, item in enumerate(selection):
            item["order"] = index
        self._save_report_selection(selection)
        self._refresh_report()
        self.report_pick_list.setCurrentRow(target)

    def remove_report_selection(self) -> None:
        row = self.report_pick_list.currentRow()
        selection = self._report_selection()
        if 0 <= row < len(selection):
            selection.pop(row)
            for index, item in enumerate(selection):
                item["order"] = index
            self._save_report_selection(selection)
            self._refresh_report()

    def regenerate_report(self) -> None:
        if not self.cur:
            return
        self.runner.reopen_gate(self.cur, "report_final", reason="报告选材或顺序更新")
        self.run_to_gate()

    def _report_artifact(self) -> dict | None:
        if not self.snap:
            return None
        draft = next((a for a in reversed(self.snap["manifest"]["artifacts"])
                      if a["kind"] == "report" and not a.get("meta", {}).get("superseded")), None)
        if not draft or not self.cur:
            return draft
        from ..report.batch import signed_record_report
        from ..core.objects import sha256_file

        try:
            signed = signed_record_report(self.store, self.cur)
            if not signed:
                return draft
            return {**draft, "path": signed.relative_to(self.store.job_dir(self.cur) / "work").as_posix(),
                    "sha256": sha256_file(signed), "meta": {**draft.get("meta", {}), "status": "signed"}}
        except (OSError, ValueError, KeyError):
            self.statusBar().showMessage(tr("签署版校验失败，请重新核对报告。"))
            return None

    def _report_status_label(self, rep: dict | None = None) -> str:
        signed = rep and rep.get("meta", {}).get("status") == "signed"
        return tr("状态：{status}", status=tr("已签署") if signed else tr("草稿 · 待签署"))

    @staticmethod
    def _report_chapter_title(chapter: str) -> str:
        labels = {"identity": N_("基本信息"), "test": N_("测试信息"), "figures": N_("分析图件"),
                  "metrics": N_("波形参数"), "statistics": N_("统计结果"), "conclusion": N_("测试结果"),
                  "signature": N_("医生签名和日期")}
        source = labels.get(chapter)
        return tr(source) if source else chapter  # i18n: dynamic

    def _refresh_report(self) -> None:
        if not self.snap:
            self.toc_list.clear(); self.report_summary.setPlainText(tr("尚未选择任务"))
            self.report_pick_list.clear(); self.events_list.clear(); return
        report_cfg = (self.snap.get("config") or {}).get("report") or {}
        if hasattr(self, "report_institution_edit"):
            self.report_institution_edit.setText(str((report_cfg.get("institution") or {}).get("name", "")))
            self.report_template_edit.setText(str(report_cfg.get("template_path", "")))
            self.report_components_edit.setText(",".join(report_cfg.get("components") or []))
            parsed = self.snap["plan"].get("parsed") or {}
            self.report_observations.setPlainText(parsed.get("report_conclusion", ""))
            self.report_signer.setText(parsed.get("doctor_name", ""))
            identity = {**((self.snap.get("config") or {}).get("identity") or {}), **(parsed.get("identity") or {})}
            records = (self.snap.get("input_manifest") or {}).get("records") or []
            for key, field in self.report_identity.items():
                value = identity.get(key, records[0].get("name", "") if records and key == "record_name" else "")
                field.setText(str(value) if value is not None else "")
            self.report_auto.setChecked(bool(parsed.get("report_auto_observations")))
            relative = parsed.get("report_signature_image")
            self.report_signature_source = self.store.job_dir(self.cur) / "work" / relative if relative else None
            self.report_signature_label.setText(tr("已附签名图片") if self.report_signature_source else tr("未选择签名图片"))
            index = self.report_language.findData(report_cfg.get("report_lang", ""))
            self.report_language.setCurrentIndex(max(0, index))
        rep = self._report_artifact()
        self.toc_list.clear()
        self.report_summary.setPlainText(tr("执行生成报告后，可在这里核对排版。"))
        if rep:
            p = self.store.job_dir(self.cur) / "work" / rep["path"]
            if p.exists():
                try:
                    preview = p.parent / "report_preview.html"
                    if preview.exists():
                        self.report_summary.setHtml(preview.read_text(encoding="utf-8"))
                        bundle_path = p.parent / "report_bundle.json"
                        chapters = []
                        if bundle_path.exists():
                            payload = json.loads(bundle_path.read_text(encoding="utf-8"))
                            chapters = (payload.get("profile") or {}).get("chapters") or []
                        for number, chapter in enumerate(chapters, 1):
                            item = QListWidgetItem(f"{number} {self._report_chapter_title(chapter)}")
                            item.setData(Qt.UserRole, chapter)
                            self.toc_list.addItem(item)
                    else:
                        from docx import Document
                        doc = Document(str(p))
                        for para in doc.paragraphs:
                            if para.style.name.startswith("Heading"):
                                level = int(para.style.name.split()[-1])
                                self.toc_list.addItem(QListWidgetItem("    " * (level - 1) + para.text))
                        n_tables = len(doc.tables)
                        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
                        self.report_summary.setPlainText(
                            tr("草稿包含 {paragraphs} 段、{tables} 个表格.\n\n", paragraphs=len(doc.paragraphs), tables=n_tables)
                            + "\n\n".join(paragraphs))
                except Exception as e:
                    self.report_summary.setPlainText(tr("读取草稿失败：{error}", error=e))
        self.report_pick_list.clear()
        for item in sorted(self._report_selection(), key=lambda entry: entry.get("order", 0)):
            name = (item.get("meta") or {}).get("caption") or (item.get("meta") or {}).get("condition") or tr("已选报告材料")
            self.report_pick_list.addItem(QListWidgetItem(name))
        self.report_status.setText(self._report_status_label(rep))
        self.events_list.clear()
        for e in reversed(self.snap.get("events") or []):
            mark = "◆ " if ("review" in e["action"] or "gate" in e["action"]) else ""
            self.events_list.addItem(QListWidgetItem(
                f"{(e['ts'] or '').replace('T',' ')[:19]}  {e['actor']:<9} {mark}{e['action']} {e.get('target','')}"))

    # ================================================================ 06 统计分析
    def _build_spec_view(self) -> QWidget:
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); v = QVBoxLayout(inner)
        v.setContentsMargins(18, 16, 18, 30); v.setSpacing(12)

        # ① 数据概况
        f1, v1 = self._i18n_card(N_("① 数据概况"))
        self.ov_labels = QLabel(); self.ov_labels.setWordWrap(True)
        self.ov_warn = QLabel(); self.ov_warn.setObjectName("hint"); self.ov_warn.setWordWrap(True)
        v1.addWidget(self.ov_labels); v1.addWidget(self.ov_warn)
        v.addWidget(f1)

        # ② 研究问题（自然语言来自规格本身）
        f2, v2 = self._i18n_card(N_("② 研究问题"))
        self.spec_nl = QLabel(); self.spec_nl.setWordWrap(True)
        self.spec_nl.setObjectName("specSummary")
        v2.addWidget(self.spec_nl)
        form = QFormLayout(); form.setLabelAlignment(Qt.AlignRight); form.setSpacing(8)
        self.spec_edits: dict[str, QWidget] = {}
        self.spec_edits["dv"] = QLineEdit(); self._i18n_form_row(form, N_("因变量"), self.spec_edits["dv"])
        self.spec_edits["subject"] = QLineEdit(); self._i18n_form_row(form, N_("被试列"), self.spec_edits["subject"])
        self.spec_edits["between"] = QLineEdit(); self._i18n_form_row(form, N_("组间因素（逗号分隔）"), self.spec_edits["between"])
        self.spec_edits["within"] = QLineEdit(); self._i18n_form_row(form, N_("被试内因素（逗号分隔）"), self.spec_edits["within"])
        self.spec_edits["model"] = QComboBox()
        for code in ("mixed_anova", "rm_anova"):
            self.spec_edits["model"].addItem(code, code)
        self._i18n_form_row(form, N_("模型"), self.spec_edits["model"])
        v2.addLayout(form)
        v.addWidget(f2)

        # ③ 分析方案
        f3, v3 = self._i18n_card(N_("③ 分析方案"))
        form2 = QFormLayout(); form2.setLabelAlignment(Qt.AlignRight); form2.setSpacing(8)
        for k, lab, opts in [("correction", N_("校正"), ["gg", "none"]),
                             ("fdr_family", N_("FDR 家族"), ["bh", "none"])]:
            cb = QComboBox()
            for code in opts:
                cb.addItem(code, code)
            self.spec_edits[k] = cb; self._i18n_form_row(form2, lab, cb)
        self.spec_edits["primary_endpoint"] = QLineEdit()
        self._i18n_form_row(form2, N_("主终点"), self.spec_edits["primary_endpoint"])
        v3.addLayout(form2)
        corr_label = self._i18n_label(N_("个体水平关联（x / y 为被试级宽表列名）"))
        corr_label.setObjectName("cardTitle"); v3.addWidget(corr_label)
        self.corr_table = table(["x", "y"], stretch=0); self.corr_table.setMinimumHeight(70)
        v3.addWidget(self.corr_table)
        crow = QHBoxLayout()
        crow.addWidget(self._rowbtn(self.corr_table, N_("+ 加一行")))
        crow.addWidget(self._rowbtn(self.corr_table, N_("删除选中行"), delete=True))
        crow.addStretch(1); v3.addLayout(crow)
        add_label = self._i18n_label(N_("校正模型（dv ~ group + 协变量，HC3；协变量逗号分隔）"))
        add_label.setObjectName("cardTitle"); v3.addWidget(add_label)
        self.add_table = self._i18n_table([N_("因变量 dv"), N_("协变量（逗号分隔）")], stretch=1)
        self.add_table.setMinimumHeight(70)
        v3.addWidget(self.add_table)
        arow = QHBoxLayout()
        arow.addWidget(self._rowbtn(self.add_table, N_("+ 加一行")))
        arow.addWidget(self._rowbtn(self.add_table, N_("删除选中行"), delete=True))
        arow.addStretch(1); v3.addLayout(arow)
        v.addWidget(f3)

        # ④ 执行预览
        f4, v4 = self._i18n_card(N_("④ 执行预览（保存后按此执行）"))
        self.preview_text = QLabel(); self.preview_text.setWordWrap(True)
        v4.addWidget(self.preview_text)
        v.addWidget(f4)

        # 保存 / 冻结
        f5 = QFrame(); f5.setObjectName("card")
        fv = QHBoxLayout(f5); fv.setContentsMargins(14, 10, 14, 10)
        self.spec_meta = mono_label()
        fv.addWidget(self.spec_meta, 1)
        bs = self._i18n_button(N_("保存（新版本）")); bs.setObjectName("primary"); bs.clicked.connect(self.save_spec)
        bf = self._i18n_button(N_("冻结规格")); bf.clicked.connect(self.freeze_spec)
        self.btn_confirm_stats = self._i18n_button(N_("确认方案并继续执行"))
        self.btn_confirm_stats.setObjectName("primary")
        self.btn_confirm_stats.clicked.connect(self.confirm_stats_plan)
        fv.addWidget(bs); fv.addWidget(bf); fv.addWidget(self.btn_confirm_stats)
        v.addWidget(f5)
        scroll.setWidget(inner)
        return scroll

    def _rowbtn(self, table_ref: QTableWidget, text: str, delete: bool = False) -> QPushButton:
        b = QPushButton(text)
        self.i18n.bind_text(b, text)  # i18n: dynamic
        if delete:
            b.clicked.connect(lambda: table_ref.removeRow(table_ref.currentRow())
                              if table_ref.currentRow() >= 0 else None)
        else:
            b.clicked.connect(lambda: table_ref.insertRow(table_ref.rowCount()))
        return b

    # ---- 数据概况 + 自然语言 + 执行预览（全部由 spec 与指标表现场生成，单一事实来源）
    def _spec_overview(self, spec) -> tuple[str, list[str]]:
        """返回 (概况文案, 未明确事项列表)。"""
        metrics = self._load_metrics_df()
        warns: list[str] = []
        if metrics is None:
            return (tr("尚未找到指标表：统计将在 run_stats 步骤读取"
                       "run_stats.params.metrics_path 或本任务 work/metrics.csv。"), warns)
        subj, dv = spec.subject, spec.dv
        n_subj = metrics[subj].nunique() if subj in metrics.columns else 0
        lines = [tr("被试数：{subjects}    记录行：{rows}    指标：{dv}", subjects=n_subj, rows=len(metrics), dv=dv)]
        if spec.between and spec.between[0] in metrics.columns:
            gcol = spec.between[0]
            per_subj = metrics.groupby(subj)[gcol].first()
            vc = per_subj.value_counts()
            groups = "、".join(tr("{group}（{count} 名被试）", group=k, count=v) for k, v in vc.items())
            lines.append(tr("组别（{column}）：{groups}", column=gcol, groups=groups))
        conds = [c for c in ("condition", "cond", "event") if c in metrics.columns]
        if conds:
            values = ", ".join(map(str, metrics[conds[0]].unique()[:6]))
            values += "… " if metrics[conds[0]].nunique() > 6 else ""
            lines.append(tr("条件：{count} 种（{values}）", count=metrics[conds[0]].nunique(), values=values))
        # 缺失 cell
        if spec.within and subj in metrics.columns:
            levels = [sorted(metrics[f].dropna().unique().tolist())
                      for f in spec.within if f in metrics.columns]
            if levels and len(levels) == len(spec.within):
                full = len(list(product(*levels)))
                per = metrics.groupby(subj).size()
                complete = int((per >= full).sum())
                missing = "" if complete == n_subj else tr("（{count} 人有缺失，将被剔除）", count=n_subj - complete)
                lines.append(tr("条件组合：{cells} 个/人；完整被试：{complete}/{total}{missing}",
                                cells=full, complete=complete, total=n_subj, missing=missing))
        if not self._metrics_is_external():
            warns.append(tr("当前使用本任务 work/metrics.csv（单被试演示数据）；"
                            "人群统计请在 run_stats.params.metrics_path 提供多被试指标表。"))
        return "\n".join(lines), warns

    def _load_metrics_df(self):
        import pandas as pd
        for cand in self._metrics_candidates():
            p = Path(cand)
            if p.exists():
                try:
                    return pd.read_csv(p)
                except Exception:
                    pass
        return None

    def _metrics_candidates(self) -> list[str]:
        out = []
        if self.snap:
            step = next((s for s in self.snap["plan"]["steps"] if s["name"] == "run_stats"), None)
            if step and (step.get("params") or {}).get("metrics_path"):
                out.append(step["params"]["metrics_path"])
            if (self.snap.get("spec") or {}).get("subject_table"):
                out.append(self.snap["spec"]["subject_table"])
        out.append(str(self.store.job_dir(self.cur) / "work" / "metrics.csv") if self.cur else "")
        return [c for c in out if c]

    def _metrics_is_external(self) -> bool:
        cands = self._metrics_candidates()
        return bool(cands) and not cands[0].endswith("work/metrics.csv")

    def _spec_sentence(self, spec) -> str:
        within = "、".join(spec.within)
        if spec.model == "mixed_anova" and spec.between:
            correction = tr("Greenhouse–Geisser 校正") if spec.correction == "gg" else tr("不校正")
            return tr("比较不同{group}组在被试内因素 {within} 的各水平组合下的 {dv}；"
                      "每名被试在所有条件组合下提供重复测量数据（{model}，{correction}）。",
                      group=spec.between[0], within=within, dv=spec.dv,
                      model=spec.model, correction=correction)
        return tr("对被试内因素 {within} 的各水平组合比较 {dv}（{model}）。",
                  within=within, dv=spec.dv, model=spec.model)

    def _spec_preview(self, spec) -> str:
        from ..stats.design import all_within_effects
        lines = []
        n_eff = len(all_within_effects(spec.within))
        anova_rows = n_eff * (2 if spec.model == "mixed_anova" else 1) + (1 if spec.model == "mixed_anova" else 0)
        detail = tr("（各含组内主效应与组别交互，共 {rows} 行）", rows=anova_rows) if spec.model == "mixed_anova" else ""
        lines.append(tr("ANOVA：{count} 个被试内效应{detail}", count=n_eff, detail=detail))
        if spec.simple_effects and spec.model == "mixed_anova":
            m = self._load_metrics_df()
            n_cells = 0
            if m is not None:
                levels = [sorted(m[f].dropna().unique().tolist())
                          for f in spec.within if f in m.columns]
                if len(levels) == len(spec.within):
                    n_cells = len(list(product(*levels)))
            correction = tr("，家族内 BH-FDR") if spec.fdr_family == "bh" else tr("，不校正")
            lines.append(tr("简单效应：每个条件组合上比较 2 组（约 {count} 个比较）{correction}",
                            count=n_cells, correction=correction))
        if spec.correlations:
            lines.append(tr("个体水平关联：{count} 条（中心化 Pearson + Spearman + LOO + bootstrap CI）", count=len(spec.correlations)))
        if spec.additive:
            lines.append(tr("校正模型：{count} 个（HC3 稳健标准误）", count=len(spec.additive)))
        outs = ["stats_anova.csv", "stats_simple_effects.csv" if spec.simple_effects else None,
                "forest.png"] + (["stats_correlations.csv"] if spec.correlations else []) + (["stats_additive.csv"] if spec.additive else [])
        lines.append(tr("将产出：{outputs}", outputs="、".join(o for o in outs if o)))
        return "\n".join(lines)

    def _refresh_spec(self) -> None:
        sp = (self.snap or {}).get("spec")
        if not sp:
            self.spec_meta.setText(tr("尚未创建分析规格"))
            if hasattr(self, "btn_confirm_stats"):
                self.btn_confirm_stats.setEnabled(False)
            return
        frozen = bool(sp.get("frozen_at"))
        stats_rev = next((r for r in (self.snap or {}).get("reviews") or [] if r.get("gate") == "stats_decisions"), None)
        if hasattr(self, "btn_confirm_stats"):
            can_confirm = bool(stats_rev and stats_rev.get("decision") == "pending" and not self.worker)
            self.btn_confirm_stats.setEnabled(can_confirm or not frozen)
            self.btn_confirm_stats.setVisible(stats_rev is not None)
        self.spec_edits["dv"].setText(sp.get("dv") or "")
        self.spec_edits["subject"].setText(sp.get("subject") or "")
        self.spec_edits["between"].setText(",".join(sp.get("between") or []))
        self.spec_edits["within"].setText(",".join(sp.get("within") or []))
        for k in ("model", "correction", "fdr_family"):
            i = self.spec_edits[k].findData(sp.get(k) or "")
            self.spec_edits[k].setCurrentIndex(max(0, i))
        self.spec_edits["primary_endpoint"].setText(sp.get("primary_endpoint") or "")
        self._fill_array_table(self.corr_table, sp.get("correlations") or [], ["x", "y"])
        self._fill_array_table(self.add_table, sp.get("additive") or [], ["dv", "covariates"])
        self.spec_meta.setText(self._spec_meta_text(sp))
        for w in self.spec_edits.values():
            w.setEnabled(not frozen)
        self.corr_table.setEnabled(not frozen); self.add_table.setEnabled(not frozen)

        spec_obj = self.store.load_spec(self.cur) if self.cur else None
        if spec_obj is None:
            return
        ov, warns = self._spec_overview(spec_obj)
        self.ov_labels.setText(ov)
        self.ov_warn.setText("\n".join("⚠ " + w for w in warns))
        self.spec_nl.setText(self._spec_sentence(spec_obj))
        self.preview_text.setText(self._spec_preview(spec_obj))

    @staticmethod
    def _spec_meta_text(sp: dict) -> str:
        status = tr(" · 已冻结（{time}）", time=sp.get("frozen_at", "")) if sp.get("frozen_at") else tr(" · 可编辑")
        return tr("版本 {version} · hash {hash}{status}", version=sp.get("version"),
                  hash=str(sp.get("spec_hash"))[:16], status=status)

    def _fill_array_table(self, t: QTableWidget, rows: list[dict], keys: list[str]) -> None:
        t.setRowCount(0)
        for rec in rows or []:
            r = t.rowCount(); t.insertRow(r)
            for c, k in enumerate(keys):
                val = rec.get(k, "")
                if isinstance(val, list): val = ",".join(val)
                t.setItem(r, c, QTableWidgetItem(str(val)))

    def save_spec(self) -> None:
        sp = self.store.load_spec(self.cur) if self.cur else None
        if sp is None:
            QMessageBox.information(self, tr("规格"), tr("尚无 spec")); return
        if sp.is_frozen:
            QMessageBox.information(self, tr("规格"), tr("spec 已冻结，不能再改")); return

        def cells(t: QTableWidget):
            out = []
            for r in range(t.rowCount()):
                vals = [(t.item(r, c).text().strip() if t.item(r, c) else "")
                        for c in range(t.columnCount())]
                if any(vals): out.append(vals)
            return out
        corr = [{"x": x, "y": y} for x, y in cells(self.corr_table) if x or y]
        add = []
        for dv, cov in cells(self.add_table):
            if dv or cov:
                add.append({"dv": dv, "covariates": [c for c in cov.replace("，", ",").split(",") if c.strip()]})
        patch = {
            "dv": self.spec_edits["dv"].text().strip(),
            "subject": self.spec_edits["subject"].text().strip(),
            "between": [s for s in self.spec_edits["between"].text().split(",") if s.strip()],
            "within": [s for s in self.spec_edits["within"].text().split(",") if s.strip()],
            "model": self.spec_edits["model"].currentData(),
            "correction": self.spec_edits["correction"].currentData(),
            "fdr_family": self.spec_edits["fdr_family"].currentData(),
            "primary_endpoint": self.spec_edits["primary_endpoint"].text().strip(),
            "correlations": corr, "additive": add,
        }
        for k, val in patch.items():
            if hasattr(sp, k): setattr(sp, k, val)
        sp.touch()
        errors = sp.validate()
        self.store.save_spec(self.cur, sp)
        self.store.append_event(Event(now_iso(), self.cur, "user", "spec.updated", detail={"patch": patch}))
        self.runner.reset_stats_gate(self.cur, reason="spec 新版本保存：重开统计闸门")
        self.load_snapshot()
        if errors:
            QMessageBox.warning(self, tr("规格已保存（有校验提示）"), "\n".join(errors))

    def freeze_spec(self) -> None:
        sp = self.store.load_spec(self.cur) if self.cur else None
        if sp is None:
            QMessageBox.information(self, tr("规格"), tr("尚无 spec")); return
        sp.freeze("user")
        self.store.save_spec(self.cur, sp)
        self.store.append_event(Event(now_iso(), self.cur, "user", "spec.frozen",
                                      detail={"spec_hash": sp.spec_hash}))
        self.load_snapshot()

    def confirm_stats_plan(self) -> None:
        sp = self.store.load_spec(self.cur) if self.cur else None
        if sp is None:
            QMessageBox.information(self, tr("统计方案"), tr("尚未生成分析规格")); return
        if not sp.is_frozen:
            sp.freeze("user")
            self.store.save_spec(self.cur, sp)
            self.store.append_event(Event(now_iso(), self.cur, "user", "spec.frozen",
                                          detail={"spec_hash": sp.spec_hash}))
        rev = self.store.load_review(self.cur, "stats_decisions")
        if rev is not None and rev.decision == "pending":
            self.decide("stats_decisions", "accept", applied={
                "model": sp.model,
                "correction": sp.correction,
                "fdr": sp.fdr_family,
                "spec_hash": sp.spec_hash,
            })
        else:
            self.load_snapshot()
            QMessageBox.information(self, tr("统计方案"), tr("当前无待审签的统计方案闸门，已冻结规格。"))

    # ================================================================ 设置
    def _build_settings_view(self) -> QWidget:
        outer = QVBoxLayout(); outer.setContentsMargins(20, 16, 20, 20); outer.setSpacing(12)
        model, model_layout = self._i18n_card(N_("模型"))
        form = QFormLayout()
        from ..agent import llm as llm_mod
        current = llm_mod.load_config()
        self.setting_base_url = QLineEdit(current.base_url if current else "")
        self.i18n.bind_text(self.setting_base_url, "https://api.deepseek.com 或 http://127.0.0.1:11434", prop="placeholderText")
        self.setting_api_key = QLineEdit(current.api_key if current else "")
        self.setting_api_key.setEchoMode(QLineEdit.Password)
        self.i18n.bind_text(self.setting_api_key, "sk-...（只写本机 llm.json，不进仓库）", prop="placeholderText")
        self.setting_model = QLineEdit(current.model if current else "")
        self.setting_model.setPlaceholderText("deepseek-chat / qwen2.5:14b")
        self._i18n_form_row(form, N_("接口地址"), self.setting_base_url)
        self._i18n_form_row(form, N_("API 密钥"), self.setting_api_key)
        self._i18n_form_row(form, N_("模型名"), self.setting_model)
        test_button = self._i18n_button(N_("测试连接"))
        self.test_connection_btn = test_button
        test_button.clicked.connect(self.test_llm)
        form.addRow("", test_button)
        self.setting_endpoint = QLineEdit(os.environ.get("EEG_HARNESS_LLM_ENDPOINT", ""))
        self.i18n.bind_text(self.setting_endpoint, "（旧版）自定义意图端点，可留空", prop="placeholderText")
        self._i18n_form_row(form, N_("（旧版）意图端点"), self.setting_endpoint)
        self.setting_config = QLineEdit()
        choose = self._i18n_button(N_("选择默认配置"))
        choose.clicked.connect(self.choose_default_config)
        research, research_layout = self._i18n_card(N_("科研默认参数"))
        defaults = QFormLayout()
        self._i18n_form_row(defaults, N_("默认配置"), self.setting_config)
        defaults.addRow("", choose)
        research_layout.addLayout(defaults)
        model_layout.addLayout(form)
        outer.addWidget(model)
        outer.addWidget(research)

        plugins, plugin_layout = self._i18n_card(N_("插件与工具"))
        plugin_layout.addWidget(self._i18n_hint(N_("停用只影响后续调用，不删除已有结果。工具说明会随页面宽度自动换行。")))
        self.plugin_table = ContentTable(3)
        self.i18n.bind_headers(self.plugin_table, ("启用", "工具", "实现与可用状态"))
        self.plugin_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.plugin_table.setColumnWidth(1, 320)
        self.plugin_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        from ..plugins import plugin_manifests
        for manifest in plugin_manifests():
            if "capability" not in manifest:
                continue
            name = manifest["name"]
            check = QCheckBox(f"{name} · {manifest['status']}")
            check.setChecked(name not in self.settings.value("plugins/disabled", [], type=list))
            def enable_plugin(enabled, plugin=name):
                disabled = set(self.settings.value("plugins/disabled", [], type=list))
                if enabled:
                    disabled.discard(plugin)
                else:
                    disabled.add(plugin)
                self.settings.setValue("plugins/disabled", sorted(disabled))
            check.toggled.connect(enable_plugin)
            plugin_layout.addWidget(check)
        plugin_layout.addWidget(self.plugin_table)
        outer.addWidget(plugins)

        environment, env_layout = self._i18n_card(N_("运行环境"))
        self.environment_text = QTextBrowser()
        self.environment_text.setMinimumHeight(240)
        self.environment_text.setProperty("appearanceMinSize", [-1, 240])
        env_layout.addWidget(self.environment_text)
        outer.addWidget(environment)
        save = self._i18n_button(N_("保存设置")); save.setObjectName("primary"); save.clicked.connect(self.save_settings)
        outer.addWidget(save)
        self._fill_settings()
        widget = QWidget(); widget.setLayout(outer)
        general_scroll = QScrollArea(); general_scroll.setWidgetResizable(True)
        general_scroll.setWidget(widget)
        self.settings_tabs = QTabWidget()
        self.appearance_panel = AppearancePanel(
            self.appearance,
            width_cycle_cb=getattr(self, "_cycle_chat_width", None),
            width_text=self.pill_chat_width.text() if hasattr(self, "pill_chat_width") else tr("宽度 980px"),
        )
        if hasattr(self, "_width_sync_callbacks") and hasattr(self.appearance_panel, "width_button"):
            self._width_sync_callbacks.append(self.appearance_panel.width_button.setText)
        self.settings_tabs.addTab(self.appearance_panel, "")
        self.settings_tabs.addTab(general_scroll, "")
        self.i18n.bind_tab(self.settings_tabs, 0, "外观")
        self.i18n.bind_tab(self.settings_tabs, 1, "模型、工具与环境")
        return self.settings_tabs

    @staticmethod
    def _reason_text(reason: str) -> str:
        """Display text for a tool availability reason, without touching the code."""
        from ..tools.registry import localized_unavailable_reason
        return localized_unavailable_reason(reason) or tr("可用")

    def _fill_settings(self) -> None:
        from ..tools import registry
        config_path = HOME / "settings.json"
        saved = {}
        if config_path.exists():
            try:
                saved = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                saved = {}
        self.setting_endpoint.setText(saved.get("llm_endpoint", self.setting_endpoint.text()))
        self.setting_config.setText(saved.get("default_config", ""))
        disabled = set(saved.get("disabled_tools") or [])
        self.plugin_table.setRowCount(0)
        for spec in registry.REGISTRY.values():
            row = self.plugin_table.rowCount(); self.plugin_table.insertRow(row)
            check = QCheckBox(); check.setChecked(spec.name not in disabled and not spec.unavailable_reason)
            self.plugin_table.setCellWidget(row, 0, check)
            self.plugin_table.setItem(row, 1, QTableWidgetItem(f"{spec.summary}\n{spec.name} · {spec.version}"))
            reason = self._reason_text(spec.unavailable_reason)
            item = QTableWidgetItem(f"{spec.impl_path}\n{reason}"); item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            item.setToolTip(f"{spec.impl_path}\n{reason}")
            self.plugin_table.setItem(row, 2, item)
        self.plugin_table.schedule_fit()
        self._refresh_environment_text()

    def _refresh_environment_text(self) -> None:
        from importlib import metadata
        from ..plugins import plugin_manifests
        versions = []
        for package in ("mne", "numpy", "scipy", "pandas", "PySide6", "statsmodels"):
            try:
                versions.append(f"{package}: {metadata.version(package)}")
            except metadata.PackageNotFoundError:
                versions.append(tr("{package}: 缺依赖", package=package))
        versions += [f"{x['name']} v{x['version']} · {x['license']} · {x['status']}" for x in plugin_manifests()]
        self.environment_text.setPlainText(tr(
            "Python: {python}\n项目: {root}\n运行目录: {home}\n{versions}"
            "\n\nCDT、SET/VHDR/MFF 等读取器已登记；未有样本验证的格式不标记为已验证。"
            "\nPSG 自动分期与癫痫自动发作检测：未实现。",
            python=sys.version, root=ROOT, home=HOME, versions="\n".join(versions)))

    def _retranslate_settings_details(self) -> None:
        from ..tools import registry
        for row, spec in enumerate(registry.REGISTRY.values()):
            name = self.plugin_table.item(row, 1)
            detail = self.plugin_table.item(row, 2)
            if name is not None and detail is not None:
                name.setText(f"{spec.summary}\n{spec.name} · {spec.version}")
                value = f"{spec.impl_path}\n{self._reason_text(spec.unavailable_reason)}"
                detail.setText(value)
                detail.setToolTip(value)
        self.plugin_table.schedule_fit()
        self._refresh_environment_text()

    def test_llm(self) -> None:
        from ..agent import llm as llm_mod
        cfg = llm_mod.LLMConfig(base_url=self.setting_base_url.text().strip(),
                                api_key=self.setting_api_key.text().strip(),
                                model=self.setting_model.text().strip())
        if not (cfg.base_url and cfg.model):
            QMessageBox.information(self, tr("模型连接"), tr("先填接口地址和模型名。"))
            return
        if not self.test_connection_btn.isEnabled():
            return
        class PingWorker(QThread):
            result = Signal(dict)

            def run(worker):
                try:
                    result = llm_mod.ping(cfg)
                except Exception as exc:
                    result = {"ok": False, "reason": str(exc)}
                worker.result.emit(result)

        worker = PingWorker(self)
        self.test_connection_btn.setEnabled(False)
        self.test_connection_btn.setText(tr("正在测试连接…"))
        worker.result.connect(self._model_connection_result)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _model_connection_result(self, result):
        self.test_connection_btn.setEnabled(True)
        self.test_connection_btn.setText(tr("测试连接"))
        if result.get("ok"):
            QMessageBox.information(self, tr("模型连接"),
                                    tr("连接成功：{model}（返回 {preview}）", model=result.get("model"), preview=repr(result.get("preview"))))
        else:
            QMessageBox.warning(self, tr("模型连接"), tr("连接失败：{reason}", reason=result.get("reason")))

    def choose_default_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("默认配置"), "", tr("JSON 配置 (*.json)"))
        if path:
            self.setting_config.setText(path)

    def save_settings(self) -> None:
        from ..tools import registry
        endpoint = self.setting_endpoint.text().strip()
        if endpoint:
            os.environ["EEG_HARNESS_LLM_ENDPOINT"] = endpoint
        else:
            os.environ.pop("EEG_HARNESS_LLM_ENDPOINT", None)
        disabled = []
        for row, spec in enumerate(registry.REGISTRY.values()):
            enabled = self.plugin_table.cellWidget(row, 0).isChecked()
            if not enabled:
                disabled.append(spec.name)
                if not spec.unavailable_reason:
                    spec.unavailable_reason = USER_DISABLED
            elif spec.unavailable_reason == USER_DISABLED:
                spec.unavailable_reason = ""
        base_url = self.setting_base_url.text().strip()
        api_key = self.setting_api_key.text().strip()
        model = self.setting_model.text().strip()
        llm_file = Path.home() / ".eeg-harness-public" / "llm.json"
        if base_url and model:
            llm_file.parent.mkdir(parents=True, exist_ok=True)
            llm_file.write_text(json.dumps({
                "base_url": base_url, "api_key": api_key, "model": model,
                "temperature": 0.2, "timeout": 60}, ensure_ascii=False, indent=2), encoding="utf-8")
            os.environ["EEG_LLM_BASE_URL"] = base_url
            os.environ["EEG_LLM_API_KEY"] = api_key
            os.environ["EEG_LLM_MODEL"] = model
        elif llm_file.exists():
            llm_file.unlink()
            for var in ("EEG_LLM_BASE_URL", "EEG_LLM_API_KEY", "EEG_LLM_MODEL"):
                os.environ.pop(var, None)

        payload = {"llm_endpoint": endpoint, "llm_base_url": base_url, "llm_model": model,
                   "default_config": self.setting_config.text().strip(),
                   "disabled_tools": disabled}
        (HOME / "settings.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cur_session and payload["default_config"]:
            self.workspace.sessions.update_draft(self.cur_session, config=payload["default_config"])
        self._sync_chat_planner()
        QMessageBox.information(self, tr("设置"), tr("设置已保存，并应用于后续执行"))

    # ================================================================ 对话主页
    def open_delivery_member(self, jid, card):
        if not self.cur_session or not self.store.exists(jid):
            return
        session = self.workspace.sessions.get(self.cur_session)
        if jid not in {r["job_id"] for r in session.get("runs", [])}:
            return
        self._delivery_origin = (self.cur_session, card)
        self._review_origin = None
        self.cur = jid
        self.viewing_target = None
        self.load_snapshot()
        self.select_view("workbench")
        self.show_workbench_phase(2, attached=True)

    def _return_to_chat_review(self):
        self.select_view("chat")
        delivery = getattr(self, "_delivery_origin", None)
        self._delivery_origin = None
        if delivery and delivery[0] == self.cur_session:
            from shiboken6 import isValid
            if isValid(delivery[1]):
                self.chat_scroll.ensureWidgetVisible(delivery[1])
        origin = getattr(self, "_review_origin", None)
        self._review_origin = None
        if origin and origin[0] == self.cur_session:
            sid, jid, gate, card_id = origin
            widget = self._chat_widgets.get(f"cohort_review:{sid}:{gate}")
            if widget and widget.reveal_job(jid):
                self.chat_scroll.ensureWidgetVisible(widget)
            else:
                widget = self._chat_widgets.get(f"decision:{card_id}:pending")
                if widget:
                    self.chat_scroll.ensureWidgetVisible(widget)

    def open_chat_workbench(self):
        if self._is_golden_session():
            self._golden_context_active = True
            branch = self.golden_home.branch_combo.currentData() or "mean" if hasattr(self, "golden_home") else "mean"
            channel = self.golden_home.channel_combo.currentData() or "Pz" if hasattr(self, "golden_home") else "Pz"
            self.wb_phase = 4
            self.golden_dimension = 0
            self.golden_pane.set_branch_and_channel(branch=branch, channel=channel)
            self.select_view("workbench")
            self._show_golden_stage()
            return
        if self.cur_session:
            cards = self.workspace.sessions.get(self.cur_session).get("pending_cards", [])
            candidates = [c for c in cards if c.get("status") == "pending" and c.get("gate") in {"review_ica", "review_epochs"}]
            if candidates:
                card = next((c for c in candidates if c["job_id"] == self.cur), candidates[0])
                self.open_gate_card(self.cur_session, card)
                return
        self.select_view("workbench")

    def _build_chat_view(self):
        from .chat_layout import build_chat
        return build_chat(self)

    def _toggle_chat_right(self) -> None:
        if self.chat_right_frame.isVisible():
            self.chat_right_frame.hide()
            if hasattr(self, "btn_detail"):
                self.btn_detail.setChecked(False)
            if hasattr(self, "wb_right_toggle") and getattr(self, "_view_key", "chat") == "chat":
                self.wb_right_toggle.blockSignals(True)
                self.wb_right_toggle.setChecked(False)
                self.wb_right_toggle.blockSignals(False)
        else:
            runs = []
            if self.cur_session and not self._is_golden_session():
                runs = (self.workspace.sessions.get(self.cur_session) or {}).get("runs") or []
            self._show_details(self.cur or (runs[-1]["job_id"] if runs else None))

    def _show_details(self, owner, *, tab_index: int | None = None):
        if self.wb_conversation_toggle.isChecked():
            self.select_view("chat")
        self.detail_job = owner
        self._place_detail_drawer()
        if tab_index is not None and 0 <= tab_index < self.chat_right.count():
            self.chat_right.setCurrentIndex(tab_index)
        if hasattr(self, "btn_detail"):
            self.btn_detail.setChecked(True)
        if hasattr(self, "wb_right_toggle") and getattr(self, "_view_key", "chat") == "chat":
            self.wb_right_toggle.blockSignals(True)
            self.wb_right_toggle.setChecked(self.chat_right.currentIndex() == 3)
            self.wb_right_toggle.blockSignals(False)
        from .journal_style import reveal
        reveal(self.chat_right_frame)
        self._refresh_chat()

    def _place_detail_drawer(self):
        panel = self.chat_right_frame
        if self.chat_split.width() < round(1040 * self.appearance.config.zoom / 100):
            parent = self.chat_split.parentWidget()
            if panel.parentWidget() != parent:
                panel.setParent(parent)
            width = min(330, parent.width())
            panel.setGeometry(parent.width() - width, 0, width, parent.height())
            panel.setAutoFillBackground(True)
        elif self.chat_split.indexOf(panel) < 0 or panel.isHidden():
            self.chat_split.addWidget(panel)
            self.chat_split.setSizes([258, 760, 310])
        panel.show()
        panel.raise_()

    def _activate_chat_owner(self, jid):
        if not self.cur_session or jid not in {r["job_id"] for r in self.workspace.sessions.get(self.cur_session)["runs"]}:
            return False
        if self.cur != jid:
            self.cur = jid
            self.load_snapshot()
        return self.cur == jid

    # ---- 对话流构建块
    def _bubble_user(self, text: str) -> QFrame:
        import html as _html
        f = QFrame(); f.setObjectName("userBubble")
        v = QVBoxLayout(f); v.setContentsMargins(14, 10, 14, 10)
        lab = QLabel(); lab.setTextFormat(Qt.PlainText)
        lab.setText(_html.unescape(str(text or ""))); lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(lab)
        return f

    def edit_contrast(self):
        config = self.store.load_config(self.cur) or {}
        params = next((s.params for s in self.store.load_plan(self.cur).steps if s.name == "describe_contrast"), {})
        starting = config.get("contrast") or params or {
            "conditions": list((config.get("confirmed_intake") or {}).get("conditions", {}))[:2],
            "channel": "", "window_ms": []}
        owner = self.cur
        expected = self.store.active_id(owner, "epochs")
        path = self.store.active_path(self.cur, "epochs")
        plan = self.store.load_plan(self.cur)
        if not path and (plan.parsed or {}).get("object_type") == "epochs":
            path = plan.input_root
        if not path:
            QMessageBox.information(self, tr("差异参数"), tr("请先生成并复核分段。"))
            return
        import mne
        from ..pipeline.steps import _condition_names
        epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
        names = _condition_names(epochs)
        dialog = QDialog(self); self.i18n.bind_text(dialog, "确认差异方向与时间窗", prop="windowTitle")
        form = QFormLayout(dialog)
        choices = []
        for title, values, default in [
            (N_("被减条件"), names, (starting.get("conditions") or [""])[0]),
            (N_("减去条件"), names, (starting.get("conditions") or ["", ""])[-1]),
            (N_("通道"), epochs.ch_names, starting.get("channel"))]:
            box = QComboBox()
            for value in values:
                box.addItem(value, value)
            box.setCurrentIndex(box.findData(default or "")); choices.append(box)
            self._i18n_form_row(form, title, box)
        times = []
        for i, title in enumerate((N_("起点 (ms)"), N_("终点 (ms)"))):
            box = QDoubleSpinBox(); box.setDecimals(3)
            box.setRange(epochs.tmin*1000, epochs.tmax*1000)
            bounds = starting.get("window_ms") or [epochs.tmin*1000, epochs.tmax*1000]
            box.setValue(bounds[i]); self._i18n_form_row(form, title, box); times.append(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        form.addRow(buttons); buttons.rejected.connect(dialog.reject)
        def valid():
            return all(b.currentIndex() >= 0 for b in choices) and choices[0].currentData() != choices[1].currentData() and times[0].value() < times[1].value()
        def validate(*_):
            buttons.button(QDialogButtonBox.Ok).setEnabled(valid())
        for box in choices: box.currentIndexChanged.connect(validate)
        for box in times: box.valueChanged.connect(validate)
        validate(); buttons.accepted.connect(dialog.accept)
        if dialog.exec() == QDialog.Accepted and valid():
            if owner != self.cur or self.store.active_id(owner, "epochs") != expected:
                QMessageBox.information(self, tr("输入版本已变"), tr("请重新核对分段和差异参数。"))
                return
            config["contrast"] = {"conditions": [b.currentData() for b in choices[:2]],
                                  "channel": choices[2].currentData(), "window_ms": [b.value() for b in times]}
            self.store.save_config(self.cur, config)
            self.run_to_gate()

    def _artifact_card(self, a: dict, owner=None) -> QFrame:
        owner=owner or self.cur
        f = QFrame(); f.setObjectName("card")
        h = QHBoxLayout(f); h.setContentsMargins(12, 8, 12, 8); h.setSpacing(10)
        p = self.store.job_dir(owner) / "work" / a["path"]
        if a["kind"]=="comparison" and p.is_file():
            from .comparison_card import comparison_card
            return comparison_card(json.loads(p.read_bytes()))
        prev = PreviewThumbnail(p, a["kind"])
        prev.clicked.connect(lambda aid=a["artifact_id"]: self.preview_artifact_id(aid,owner))
        h.addWidget(prev)
        col = QVBoxLayout()
        title = QLabel(f"<b>{esc(Path(a['path']).name)}</b>")
        title.setToolTip(a["path"]); title.setWordWrap(True)
        col.addWidget(title)
        qc=epoch_qc_text(a.get("meta") or {})
        if qc:
            line=QLabel(qc);line.setWordWrap(True);col.addWidget(line)
        col.addWidget(QLabel(f"sha256 {a['sha256'][:12]}", objectName="monoHint"))
        brow = QHBoxLayout()
        for label, cb in [(N_("入交付篮"), lambda _=False, aid=a["artifact_id"]: self.add_to_report_id(aid,owner)),
                          (N_("预览"), lambda _=False, aid=a["artifact_id"]: self.preview_artifact_id(aid,owner)),
                          (N_("打开文件"), lambda _=False, aid=a["artifact_id"]: self.open_id(aid,owner))]:
            btn = self._i18n_button(label); btn.clicked.connect(cb)
            brow.addWidget(btn)
        brow.addStretch(1)
        col.addLayout(brow)
        h.addLayout(col, 1)
        return f

    def _new_chat_session(self):
        session = self.workspace.new_session()
        if os.environ.get("EEH_RUNTIME_V2") != "0":
            from ..runtime.coordinator import SessionCoordinator
            SessionCoordinator(self.workspace, session["session_id"]).change(
                "runtime.enabled", lambda state, _: state.update(planner_version=3))
        return self.workspace.sessions.get(session["session_id"])

    def new_session(self) -> None:
        self._golden_context_active = False
        self.golden_member = None
        self.viewing_target = None
        self._active_target_spec = None
        self._workbench_sources = None
        if getattr(self, "chat_drop", None):
            self.chat_drop.key = self.chat_drop.result = None
        blanks = [
            s for s in self.workspace.sessions.list()
            if not (s.get("runs") or [])
            and not (s.get("messages") or [])
            and not s.get("archived")
            and not s.get("pinned")
            and not s.get("title_locked")
            and not (s.get("draft") or {}).get("input")
            and not (s.get("draft") or {}).get("config")
        ]
        previous_sid = self.cur_session
        reusable = next((s for s in blanks if s["session_id"] == previous_sid), blanks[0] if blanks else None)
        session = reusable if reusable is not None else self.workspace.new_session()
        self.cur_session = session["session_id"]
        default_config = self.setting_config.text().strip()
        if default_config and not session.get("draft", {}).get("config"):
            self.workspace.sessions.update_draft(self.cur_session, config=default_config)
        if os.environ.get("EEH_RUNTIME_V2") != "0":
            from ..runtime.coordinator import SessionCoordinator
            SessionCoordinator(self.workspace, self.cur_session).change('runtime.enabled', lambda state, _: state.update(planner_version=3))
        self.cur = None; self.snap = None
        if not reusable or reusable["session_id"] != previous_sid:
            self.chat_input.clear()
        self.refresh()
        self.select_view("chat")
        self.chat_input.setFocus()

    def _ensure_session(self) -> str:
        if not self.cur_session or self._is_golden_session(self.cur_session):
            self._golden_context_active = False
            self.golden_member = None
            self.viewing_target = None
            if getattr(self, "chat_drop", None):
                self.chat_drop.key = self.chat_drop.result = None
            self.cur_session = self._new_chat_session()["session_id"]
            self.cur = None
            self.refresh()
        return self.cur_session

    def chat_choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("选择原始文件、中间结果或指标表"), "", tr("所有文件 (*)"))
        if path:
            self.workspace.sessions.update_draft(self._ensure_session(), input=path)
            self._refresh_chat_summary()

    def chat_choose_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("选择数据目录"))
        if path:
            sid = self._ensure_session()
            draft = self.workspace.sessions.get(sid).get("draft") or {}
            existing = list(draft.get("worklist_paths") or [])
            if draft.get("input") and draft["input"] not in existing:
                existing.insert(0, draft["input"])
            if path not in existing:
                existing.append(path)
            self.workspace.sessions.update_draft(sid, input=existing[0], worklist_paths=existing)
            self._refresh_chat_summary()

    def chat_choose_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("选择 JSON 配置"), "", tr("JSON 配置 (*.json)"))
        if path:
            self.workspace.sessions.update_draft(self._ensure_session(), config=path)
            self._refresh_chat_summary()

    def chat_open_input(self) -> None:
        if not self.cur_session:
            return
        source = self.workspace.sessions.get(self.cur_session)["draft"].get("input")
        if not source:
            QMessageBox.information(self, tr("直接查看"), tr("请先选文件或目录"))
            return
        if Path(source).is_dir():
            self.select_view("workbench")
            self._set_record_paths([item.path for item in inspect_directory(source)])
        else:
            self.open_path_viewer(source, embed=False)

    def chat_reference_artifact(self) -> None:
        if not self.cur or not self.snap:
            QMessageBox.information(self, tr("引用产物"), tr("当前执行还没有可引用产物"))
            return
        artifacts = self.snap["manifest"].get("artifacts") or []
        if not artifacts:
            QMessageBox.information(self, tr("引用产物"), tr("当前执行还没有可引用产物"))
            return
        dialog = QDialog(self); self.i18n.bind_text(dialog, "选择要引用的数据、图或统计结果", prop="windowTitle")
        layout = QVBoxLayout(dialog); listing = QListWidget()
        for artifact in artifacts:
            item = QListWidgetItem(f"{artifact['kind']}  {artifact['path']}")
            item.setData(Qt.UserRole, artifact["artifact_id"]); listing.addItem(item)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() and listing.currentItem():
            artifact = self._artifact_by_id(listing.currentItem().data(Qt.UserRole))
            ref = self.workspace.sessions.add_artifact_ref(self.cur_session, {
                "job_id": self.cur, "artifact_id": artifact["artifact_id"],
                "path": artifact["path"], "kind": artifact["kind"]})
            self.chat_input.setPlainText(self.chat_input.toPlainText() + "\n" + tr("引用 {path} 继续分析：", path=artifact["path"]))
            self._refresh_chat_summary()

    def _refresh_chat_summary(self) -> None:
        if self._is_golden_session() and self.golden_demo:
            branch = self.golden_home.branch_combo.currentData() or "mean" if hasattr(self, "golden_home") else "mean"
            branch_lbl = tr("KDE 稳健聚合") if branch == "kde" else tr("算术平均")
            n_members = len(self.golden_demo.get("members") or [])
            scope = tr("ERP CORE P3 · {n} 人", n=n_members)
            self.scope.setText(f"{scope} · {branch_lbl}")
            self.scope.setToolTip(self.scope.text())
            if hasattr(self, "pill_data"):
                self.pill_data.setText(tr("数据  {value}", value=scope))
                self.pill_data.setToolTip(str(self.golden_root or ""))
                self.pill_cfg.setText(tr("配置  {value}", value=branch_lbl))
                self.pill_cfg.setToolTip(tr("ERP CORE P3 演示基准策略"))
                self.pill_mode.setText(tr("模式  {value}", value=tr("只读示范")))
                from .chat_layout import rebuild_composer_attachments
                rebuild_composer_attachments(self, {})
            self._update_delivery_badge()
            return
        session = self.workspace.sessions.get(self.cur_session) if self.cur_session else {}
        draft = (session or {}).get("draft") or {}
        runs = (session or {}).get("runs") or []
        probe = getattr(self, "chat_drop", None)
        if probe and probe.key and probe.key[0] != self.cur_session:
            probe.key = probe.result = None
        active_input = draft.get("input") or (runs[-1].get("input_root") if runs else "") or ""
        scope = Path(active_input).name or tr("未选择")
        config = draft.get("protocol_id") or Path(draft.get("config") or "").name or tr("默认预设")
        mode = {"semi_auto": tr("半自动"), "auto": tr("自动"), "manual": tr("手动")}.get(draft.get("mode"), tr("半自动"))
        self.scope.setText(f"{scope} · {config} · {mode}")
        self.scope.setToolTip(self.scope.text())
        if hasattr(self, "pill_data"):
            short_data = scope if len(scope) <= 22 else scope[:19] + "…"
            short_cfg = config if len(config) <= 18 else config[:15] + "…"
            self.pill_data.setText(tr("数据  {value}", value=short_data) if len(runs) < 2 else tr("数据  {value} · {count} 条记录", value=short_data, count=len(runs)))
            self.pill_data.setToolTip(active_input or tr("点击选择 EEG 文件或目录"))
            self.pill_cfg.setText(tr("配置  {value}", value=short_cfg))
            self.pill_cfg.setToolTip(draft.get("config") or tr("使用默认预设配置"))
            self.pill_mode.setText(tr("模式  {value}", value=mode))
            from .chat_layout import rebuild_composer_attachments
            rebuild_composer_attachments(self, draft)
        self._update_delivery_badge()

    def choose_execution_mode(self, index):
        from ..application.cohort_state import get_adopted_job_ids
        from ..runtime.automation import grant, revoke
        sid = self._ensure_session()
        if self._is_golden_session(sid):
            return
        if self.chat_mode.itemData(index) == "auto":
            jobs = get_adopted_job_ids(self.workspace, sid)
            if jobs:
                question = tr("仅授权当前 {n} 条采用记录按 ICLabel 阈值和固定 200 µV 分段规则自动审签。新版本须重新授权。", n=len(jobs))
                if QMessageBox.question(self, tr("确认自动审签授权"), question, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
                grant(self.workspace, sid, jobs)
        else:
            revoke(self.workspace, sid)
        self.chat_mode.setCurrentIndex(index)

    def change_chat_mode(self) -> None:
        if not self._loading and self.cur_session and not self._is_golden_session():
            self.workspace.sessions.update_draft(self.cur_session, mode=self.chat_mode.currentData())
            self._refresh_chat_summary()

    def edit_chat_outputs(self) -> None:
        session_id = self._ensure_session()
        current = set(self.workspace.sessions.get(session_id)["draft"].get("outputs") or [])
        options = [("epochs", N_("分段结果")), ("erp", N_("条件平均与 ERP 图")),
                   ("plot_diff_wave", N_("描述性差异波")),
                   ("stats", N_("统计表与显著性图")), ("report", N_("Word 报告草稿"))]
        dialog = QDialog(self); self.i18n.bind_text(dialog, "修改本次输出（只作用于后续执行）", prop="windowTitle")
        layout = QVBoxLayout(dialog); checks = []
        for key, label in options:
            check = QCheckBox(label); self.i18n.bind_text(check, label)  # i18n: dynamic
            check.setChecked(key in current); check.setProperty("output_key", key)
            layout.addWidget(check); checks.append(check)
        layout.addWidget(self._i18n_hint(N_("输出选择不会静默删除处理依赖；例如只要图时仍保留必要分段，但不生成报告或签署要求。")))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
        if dialog.exec():
            outputs = [check.property("output_key") for check in checks if check.isChecked()]
            self.workspace.sessions.update_draft(session_id, outputs=outputs)
            self._refresh_chat_summary()

    def submit_workbench_followup(self) -> None:
        text = self.wb_followup_input.text().strip()
        if not text:
            return
        session_id = self._ensure_session()
        from .harness_chat import handle_run_turn
        if self.viewing_target and self._view_key == "workbench":
            handle_run_turn(self, session_id, text, from_workbench=True)
            self.wb_followup_input.clear()
            self.refresh()
            return
        if handle_run_turn(self, session_id, text):
            self.wb_followup_input.clear()
            return
        self.chat_input.setPlainText(text)
        self.wb_followup_input.clear()
        self.chat_send()

    def chat_send(self) -> None:
        text = self.chat_input.toPlainText().strip()
        if not text:
            return
        session_id = self._ensure_session()
        import re
        from .harness_chat import handle_run_turn
        if handle_run_turn(self, session_id, text):
            return
        if self.chat_input.property("worklistRoutePending") or "批量分流" in text or re.search(r"\bbatch\s+(?:triage|route)\b", text, re.I):
            draft=self.workspace.sessions.get(session_id)["draft"]
            from .workbench_drop import record_paths
            paths=draft.get("worklist_paths") or (record_paths([draft["input"]]) if draft.get("input") else [])
            self.select_view("database");self.chat_input.clear()
            if paths:self.worklist_page.start_draft(paths)
            else:self.worklist_page.directory()
            return
        if "绘制地形图" in text or re.search(r"\b(?:plot|draw)\s+(?:a\s+)?topomap\b", text, re.I):
            from .viewers import EvokedViewer
            from .topomap_ui import open_plot
            panel = self.feature_host.itemAt(0).widget() if self.feature_host.count() else None
            self.workspace.sessions.add_message(session_id,"user",text)
            if isinstance(panel,EvokedViewer) and self.viewing_target and self.viewing_target[0]==str(panel.source):
                self.select_view("workbench"); self._select_workbench_canvas(True)
                open_plot(panel, ",".join(re.findall(r"[-+]?\d+(?:\.\d+)?",text)))
            else:self.workspace.sessions.add_message(session_id,"agent",tr("请先在工作台打开 Evoked 或确认外部矩阵元数据。"))
            self.chat_input.clear();self._refresh_chat();return
        if re.search(r"(为什么|为何|为啥).*(停|失败|报错)|上一步.*(失败原因|报错原因)", text) or re.search(r"\bwhy\b.*\b(?:stop(?:ped)?|fail(?:ed|ure)?|error|paus(?:e|ed))\b", text, re.I):
            self.workspace.sessions.add_message(session_id, "user", text)
            snap = self.store.snapshot(self.cur) if self.cur else {}
            job = snap.get("job") or {}
            pending = [r["gate"] for r in snap.get("reviews", []) if r["decision"] == "pending"]
            separator = "、" if get_lang() == "zh-CN" else ", "
            reason = localized_job_error(job) or (tr("等待人工复核：{gates}", gates=separator.join(pending)) if pending else
                                          state_label(job["state"]) if job.get("state") else tr("尚未选择执行"))
            self.workspace.sessions.add_message(session_id, "agent", f"{self.cur or tr('本会话')} · {reason}")
            self.chat_input.clear(); self._refresh_chat()
            return
        if re.search(r"通道.*(一致|相同|差异|一样)|(?:对比|比较).*通道", text) or re.search(r"\bcompare\s+channels?\b|\bchannels?\s+match\b", text, re.I):
            self.workspace.sessions.add_message(session_id, "user", text)
            records = self.workspace.inspect_session_input(session_id)
            typed = [(Path(i["path"]).name, (i.get("metadata") or {}).get("channels")) for i in records]
            lines = []
            base = next((ch for _, ch in typed if ch), None)
            for name, ch in typed:
                if not ch: detail = tr("未取得通道信息")
                elif ch == base: detail = tr("{count} 导，名称与顺序相同", count=len(ch))
                else: detail = (tr("缺少 {missing}；额外 {extra}", missing=sorted(set(base)-set(ch)), extra=sorted(set(ch)-set(base)))
                               if set(base) != set(ch) else tr("导联相同，顺序不同"))
                separator = "：" if get_lang() == "zh-CN" else ": "
                lines.append(f"{name}{separator}{detail}")
            self.workspace.sessions.add_message(session_id, "agent", "\n".join(lines) or tr("请先选择文件或目录。"))
            self.chat_input.clear(); self._refresh_chat()
            return
        if re.search(r"只查看|只读|不做处理|不处理", text) or re.search(r"\bread[- ]only\b|\b(?:view|inspect)\s+only\b", text, re.I):
            self.workspace.sessions.add_message(session_id, "user", text)
            self.chat_open_input()
            self.chat_input.clear()
            return
        trigger = self.workspace.sessions.add_message(session_id, "user", text)
        try:
            result = self.workspace.create_executions(session_id, text, guided=True,
                                                      send_model=self.chat_use_model.isChecked(),
                                                      trigger_message_id=trigger["message_id"])
        except Exception as exc:
            self.workspace.sessions.add_message(session_id, "agent", tr("无法创建执行：{error}", error=exc))
            self.refresh()
            return
        issues = result.get("issues") or []
        if result.get("runs"):
            self.cur = result["runs"][0]["job_id"]
            receipt = {"count": len(result["runs"]), "model_assisted": bool(result.get("model_assisted")),
                       "notices": [*issues, *(result.get("warnings") or [])]}
            self.workspace.sessions.update_message(session_id, trigger["message_id"], receipt=receipt)
            self.chat_input.clear()
        else:
            lines = [tr("没有创建执行，请先处理输入问题。"), *issues, *(result.get("warnings") or [])]
            self.workspace.sessions.add_message(session_id, "agent", "\n".join(lines))
        self.refresh()
        self.select_view("chat")

        if result.get("runs") and self.advance_after_send.isChecked() and not self.worker:
            self.run_queue = [r["job_id"] for r in result["runs"][1:]] if self._current_mode() != "manual" else []
            self.run_to_gate()

    # ---- 产物按 ID 操作（对话流与结果页共用）
    def _artifact_by_id(self, artifact_id: str) -> dict | None:
        arts = (self.snap or {}).get("manifest", {}).get("artifacts") or []
        return next((a for a in arts if a["artifact_id"] == artifact_id), None)

    def add_to_report_id(self, artifact_id: str, owner=None, *, target_spec=None) -> None:
        from ..application.delivery_basket import BasketOwner, add_basket_item
        from ..core.addressing import resolve_store_for_spec
        owner = owner or self.cur
        store = resolve_store_for_spec(target_spec, self.store, self.golden_store) if target_spec else self._store_for(owner)
        if owner == self.cur and store is self._store_for(owner):
            a = self._artifact_by_id(artifact_id)
        else:
            a = next((row for row in store.load_manifest(owner).to_dict()["artifacts"] if row["artifact_id"] == artifact_id), None)
        if not a:
            return
        b_owner = self._job_basket_owner(owner, store=store)
        view_params = dict((target_spec or {}).get("view_spec") or {})
        if not view_params.get("channel"):
            view_params["channel"] = (a.get("meta") or {}).get("channel") or self.workbench_channel() or ""
        entry = {
            "artifact_id": artifact_id,
            "path": a["path"],
            "kind": a["kind"],
            "view_type": a["kind"],
            "view_params": view_params,
            "title": (a.get("meta") or {}).get("caption") or Path(a["path"]).name,
            "chapter": "分析图件",
            **({"target_spec": target_spec} if target_spec else {}),
        }
        items, changed = add_basket_item(b_owner, entry, home=self.user_home_root(), store=store)
        self._update_delivery_badge()
        if not changed:
            self.statusBar().showMessage(tr("已在交付篮中启用：{path}（共 {n} 项）", path=Path(a["path"]).name, n=len(items)), 4000)
            return
        if owner == self.cur:
            self.load_snapshot()
        self.statusBar().showMessage(tr("已加入 {owner} 交付篮：{path}（共 {n} 项）", owner=owner, path=Path(a["path"]).name, n=len(items)), 4000)

    def show_data_id(self, artifact_id: str) -> None:
        arts = (self.snap or {}).get("manifest", {}).get("artifacts") or []
        r = next((i for i, a in enumerate(arts) if a["artifact_id"] == artifact_id), None)
        if r is not None:
            self.select_view("results")
            self.art_list.setCurrentRow(r)
            self.show_artifact_data()

    def preview_artifact_id(self, artifact_id: str, owner=None) -> None:
        """Preview in the current conversation without navigating away."""
        owner = owner or self.cur
        artifact = self._owned_artifact(owner, artifact_id)
        if not artifact:
            return
        store = self._store_for(owner)
        if owner != self.detail_job and owner and store.exists(owner):
            self._show_details(owner)
        self.detail_job = owner
        self.detail_label.setText(tr("详情 · {owner}", owner=owner))
        self.chat_right_frame.show()
        self.chat_right.setCurrentIndex(0)
        for row in range(self.chat_artifacts.count()):
            if self.chat_artifacts.item(row).data(Qt.UserRole) == artifact_id:
                self.chat_artifacts.setCurrentRow(row)
                break
        self.chat_art_preview.set_source(store.job_dir(owner) / "work" / artifact["path"])

    def _owned_artifact(self, owner, aid):
        if owner == self.cur:
            return self._artifact_by_id(aid)
        if not owner:
            return None
        store = self._store_for(owner)
        return next((a for a in store.load_manifest(owner).to_dict()["artifacts"] if a["artifact_id"] == aid), None)

    def _chat_preview_changed(self, item, _previous=None) -> None:
        owner = self.detail_job or self.cur
        artifact = self._owned_artifact(owner, item.data(Qt.UserRole)) if item else None
        if artifact and owner:
            self.chat_art_preview.set_source(self._store_for(owner).job_dir(owner) / "work" / artifact["path"])
        else:
            self.chat_art_preview.clear()

    def open_id(self, artifact_id: str, owner=None) -> None:
        owner = owner or self.cur
        artifact = self._owned_artifact(owner, artifact_id)
        if artifact:
            self.open_path_viewer(str(self._store_for(owner).job_dir(owner) / "work" / artifact["path"]), embed=False)

    def _refresh_running_step(self):
        if self.worker and self.worker.session_id == self.cur_session and self.cur_session:
            from .chat_progress import refresh_progress
            refresh_progress(self, self.workspace.sessions.get(self.cur_session), live=True)

    def _live_step(self, event):
        if (self.worker and event.get("job_id") == self.worker.job_id
                and self.worker.session_id == self.cur_session
                and event.get("action") in {"step.started", "step.finished", "gate.awaiting", "step.failed"}
                and not self._step_timer.isActive()):
            self._step_timer.start()

    def _refresh_chat(self):
        from .chat_layout import refresh_chat
        return refresh_chat(self)

    def _set_state_chip(self, text: str, style_id: str) -> None:
        self.state_chip.setText(text)
        if self.state_chip.objectName() != style_id:
            self.state_chip.setObjectName(style_id)
            self.state_chip.style().unpolish(self.state_chip)
            self.state_chip.style().polish(self.state_chip)

    def _sync_chat_topbar(self) -> None:
        if not hasattr(self, "btn_chat_review"):
            return
        if self._is_golden_session() and self.golden_demo:
            self.btn_chat_review.hide()
            if hasattr(self, "btn_toggle_sessions") and hasattr(self, "chat_sidebar"):
                self.btn_toggle_sessions.setChecked(not self.chat_sidebar.isHidden())
            if self.stack.currentIndex() == STACK_VIEWS.index("chat"):
                n_members = len(self.golden_demo.get("members") or [])
                total_trials = sum(int(m.get("physical_trials", 0)) for m in self.golden_demo.get("members") or [])
                self._set_state_chip(tr("★ 黄金示范 · {n} 位被试 · {trials} 试次", n=n_members, trials=total_trials), "chipOk")
                self.state_chip.setVisible(True)
            self._update_delivery_badge()
            return
        session = self.workspace.sessions.get(self.cur_session) if self.cur_session else None
        runs = (session or {}).get("runs") or []
        pending_count = 0
        failed_count = 0
        completed_count = 0
        for r in runs:
            jid = r["job_id"]
            if not self.store.exists(jid):
                continue
            st = self.store.load_job(jid).get("state")
            if st == "awaiting_review":
                pending_count += 1
            elif st == "failed":
                failed_count += 1
            elif st == "completed":
                completed_count += 1
        pending_count += sum(c.get("gate") == "cohort_stats_confirm" and c.get("status") == "pending"
                             for c in (session or {}).get("pending_cards", []))
        self.btn_chat_review.setVisible(pending_count > 0)
        if pending_count > 1:
            self.btn_chat_review.setText(tr("人工复核 ({n})", n=pending_count))
        else:
            self.btn_chat_review.setText(tr("人工复核"))
        if hasattr(self, "btn_toggle_sessions") and hasattr(self, "chat_sidebar"):
            self.btn_toggle_sessions.setChecked(not self.chat_sidebar.isHidden())
        if self.stack.currentIndex() == STACK_VIEWS.index("chat"):
            self._chip_counts = (len(runs), pending_count, failed_count, completed_count)
            self._set_state_chip(*self._chip_text(*self._chip_counts))
            self.state_chip.setVisible(True)
        self._update_delivery_badge()

    @staticmethod
    def _chip_text(total: int, pending: int, failed: int, done: int) -> tuple[str, str]:
        """Top status chip: (text, style id) for the current run counts."""
        if not total:
            return tr("● 未创建执行"), "chipIdle"
        if pending:
            if total > 1:
                return tr("● 批处理 · {n} 条待复核", n=pending), "chipWait"
            return tr("● 等待人工复核"), "chipWait"
        if failed:
            if total > 1:
                return tr("● {done}/{total} 完成 · {n} 异常", done=done, total=total, n=failed), "chipFail"
            return tr("● 执行异常"), "chipFail"
        if done == total:
            if total > 1:
                return tr("● 批处理 {done}/{total} 已完成", done=done, total=total), "chipOk"
            return tr("● 已完成 · 可派生对比"), "chipOk"
        return tr("● 执行就绪"), "chipRun"

    def _retranslate(self) -> None:
        """Re-render text the binding layer cannot own (composed from live state)."""
        if getattr(self, "_closed", False):
            return
        key = getattr(self, "_view_key", "chat")
        if hasattr(self, "title_lbl"):
            self.title_lbl.setText(view_title(key))
        self._sync_wb_max_label()
        if self.snap:
            self.wb_next.setText(tr(self._next_action()[0]))  # i18n: dynamic
        self._refresh_chat()
        self._sync_chat_planner()
        self._refresh_workbench()
        self._retranslate_record_labels()
        self._retranslate_settings_details()
        self.worklist_page.refresh()
        if key == "plan":
            self._render_plan_preview()
            if not self._plan_preview:
                self._refresh_plan()
        elif key == "review":
            self._refresh_review()
        elif key == "results":
            self._refresh_results()
        elif key == "spec":
            sp = (self.snap or {}).get("spec")
            if not sp:
                self.spec_meta.setText(tr("尚未创建分析规格"))
            elif self.cur:
                self.spec_meta.setText(self._spec_meta_text(sp))
                spec = self._store_for(self.cur).load_spec(self.cur)
                if spec:
                    overview, warnings = self._spec_overview(spec)
                    self.ov_labels.setText(overview)
                    self.ov_warn.setText("\n".join("⚠ " + warning for warning in warnings))
                    self.spec_nl.setText(self._spec_sentence(spec))
                    self.preview_text.setText(self._spec_preview(spec))
        elif key == "report":
            if not self.snap:
                self.report_summary.setPlainText(tr("尚未选择任务"))
            else:
                if not self._report_artifact():
                    self.report_summary.setPlainText(tr("执行生成报告后，可在这里核对排版。"))
                for index in range(self.toc_list.count()):
                    item = self.toc_list.item(index)
                    chapter = item.data(Qt.UserRole)
                    if chapter:
                        item.setText(f"{index + 1} {self._report_chapter_title(chapter)}")
                self.report_status.setText(self._report_status_label(self._report_artifact()))
        if key == "workbench" and self._golden_context_active and not self._independent_preview():
            self._show_golden_stage()
        if key == "workbench" and self.snap and self.snap.get("job"):
            state = self.snap["job"]["state"]
            self._set_state_chip(f"● {state_label(state)}", CHIP.get(state, "chipRun"))

    def select_view(self, key: str) -> None:
        if key != "workbench" and hasattr(self, "wb_conversation_toggle"):
            self.wb_conversation_toggle.setChecked(False)
        if key == "report" and getattr(self, "report_studio", None) is not None:
            self.report_page_layout.addWidget(self.report_studio)
            self.report_studio.show()
        if key in self.nav_btns:
            self._return_view = key
        self._view_key = key
        self.back.setVisible(key not in self.nav_btns)
        self.stack.setCurrentIndex(STACK_VIEWS.index(key))
        self.main_topbar.setVisible(True)
        self.title_lbl.setText(view_title(key))
        self.db_count.setVisible(key == "database")
        self.worklist_page.header.setVisible(key == "database")
        if hasattr(self, "chat_top_actions"):
            self.chat_top_actions.setVisible(key == "chat")
        if hasattr(self, "btn_lang_toggle"):
            self.btn_lang_toggle.hide()
        if hasattr(self, "btn_delivery_center"):
            self.btn_delivery_center.setVisible(key not in {"database", "settings"})
            self._update_delivery_badge()
        if hasattr(self, "btn_refresh"):
            self.btn_refresh.setVisible(key not in {"chat", "settings"})
        if hasattr(self, "top_divider"):
            self.top_divider.setVisible(key not in {"database", "settings"})
        if key == "chat":
            self._sync_chat_topbar()
        else:
            self.state_chip.setVisible(key not in {"database", "settings"} and (bool(self.snap) or self._golden_context_active))
        if key == "workbench":
            if self.snap and self.snap.get("job"):
                state = self.snap["job"]["state"]
                self._set_state_chip(f"● {state_label(state)}", CHIP.get(state, "chipRun"))
            if self._golden_context_active and self.golden_member is None and not self._independent_preview() and not self.viewing_target and not self.golden_other_layout.count():
                self.wb_phase = 4
                self.golden_dimension = 0
                self._show_golden_stage()
            self._refresh_workbench()
            self._retranslate_record_labels()
        if key in self._pending_panel_refresh:
            self._refresh_active_analysis_panel(key)
        if key == "database":
            self.worklist_page.refresh()
        self.chat_primary.hide()
        self.wb_action_host.setVisible(key == "workbench")
        self.wb_trace.setVisible(key == "workbench")
        self.wb_return.setVisible(key == "workbench")
        self.wb_max.setVisible(key == "workbench")
        self.wb_right_toggle.setVisible(key in {"chat", "workbench"})
        self.wb_right_toggle.blockSignals(True)
        if key == "chat":
            self.wb_right_toggle.setChecked(self.chat_right_frame.isVisible() and self.chat_right.currentIndex() == 3)
        elif key == "workbench":
            self.wb_right_toggle.setChecked(self.wb_right.isVisible())
        self.wb_right_toggle.blockSignals(False)
        self.wb_conversation_toggle.setVisible(key == "workbench")
        self.wb_run_selector.setVisible(key == "workbench" and not self._golden_context_active and self.wb_run_selector.count() > 0)
        self.golden_context.setVisible(key == "workbench" and self._golden_context_active)
        for k, b in self.nav_btns.items():
            b.setChecked(k == self._return_view)

    def _sync_chat_planner(self) -> None:
        from ..agent import llm
        box = self.chat_use_model
        configured = llm.is_configured()
        cfg_llm = llm.load_config() if configured else None
        model_label = str(getattr(cfg_llm, "model", "") or "").strip() or "LLM"
        if not configured:
            if box.isChecked():
                box.blockSignals(True)
                box.setChecked(False)
                box.blockSignals(False)
        elif not getattr(self, "_chat_model_pref_initialized", False):
            self._chat_model_pref_initialized = True
            default_on = "PYTEST_CURRENT_TEST" not in os.environ
            saved_pref = self.appearance.settings.value("chat/use_model", default_on, type=bool) if default_on else False
            if box.isChecked() != saved_pref:
                box.blockSignals(True)
                box.setChecked(saved_pref)
                box.blockSignals(False)
        else:
            if "PYTEST_CURRENT_TEST" not in os.environ:
                self.appearance.settings.setValue("chat/use_model", bool(box.isChecked()))
        box.setEnabled(configured)
        if not configured:
            box.setText(tr("未配置模型（点设置配置）"))
        elif box.isChecked():
            box.setText(tr("模型：{model}（已开启）", model=model_label))
        else:
            box.setText(tr("仅本地规则（点击开启 {model}）", model=model_label))
        box.setToolTip(
            tr("已开启模型 {model}，将结合体检事实自主编排所需算子与交付物；人工复核与原文件只读照常生效。", model=model_label) if (configured and box.isChecked()) else
            tr("当前仅使用本地规则，未调用云端/本地模型；点击即可开启 {model}。", model=model_label) if configured else
            tr("尚未配置模型，可在左下角「设置」中填写接口与模型名。")
        )

    def _on_session_row(self, row: int) -> None:
        if self._loading or row < 0 or row >= len(self.sessions):
            return
        self._golden_context_active = False
        self.golden_member = None
        self.viewing_target = None
        self._workbench_sources = None
        session = self.sessions[row]
        if session["session_id"] == self.cur_session:
            return
        self._active_target_spec = None
        self.cur_session = session["session_id"]
        run_ids = [run["job_id"] for run in session.get("runs") or []]
        self.cur = self.cur if self.cur in run_ids else (run_ids[-1] if run_ids else None)
        self.load_snapshot()

    def _on_run_selected(self, index: int) -> None:
        if self._loading or index < 0:
            return
        job_id = self.chat_run.itemData(index)
        if job_id and job_id != self.cur:
            self._active_target_spec = None
            self.cur = job_id
            self.load_snapshot()

    def refresh(self) -> None:
        if self.stack.currentWidget() is self.worklist_page:self.worklist_page.refresh()
        self._sync_watched_dirs()
        self.sessions = self.workspace.sessions.list()
        if not self.sessions:
            self.sessions = [self._new_chat_session()]
        session_ids = {session["session_id"] for session in self.sessions}
        if self._is_golden_session():
            member = next((m for m in (self.golden_demo or {}).get("members", []) if m["subject_id"] == self.golden_member), None)
            self.cur = member["job_id"] if member else None
            self._golden_context_active = True
        else:
            self._golden_context_active = False
            if self.cur_session not in session_ids:
                self.cur_session = next((s["session_id"] for s in self.sessions if not s.get("archived")), self.sessions[0]["session_id"])
            session = next(session for session in self.sessions if session["session_id"] == self.cur_session)
            run_ids = [run["job_id"] for run in session.get("runs") or []]
            if self.cur not in run_ids:
                self.cur = run_ids[-1] if run_ids else None
        self.load_snapshot()
        if self._golden_context_active and self._view_key == "workbench" and not self._independent_preview():
            self.wb_bind_golden_inspector()
            self._set_state_chip(tr("演示策略；待人工审签"), "chipWait")
            self.state_chip.show()

    def load_snapshot(self) -> None:
        self._loading = True
        try:
            active_store = self._store_for(self.cur)
            self.snap = active_store.snapshot(self.cur) if self.cur and active_store.exists(self.cur) else None
            if self.snap:
                job = self.snap["job"]
                self.title_lbl.setToolTip(f"{self.cur} · {self.snap['plan']['intent']}")
                st = job["state"]
                self._set_state_chip(f"● {state_label(st)}", CHIP.get(st, "chipRun"))
            else:
                self.title_lbl.setToolTip(tr("未选择任务"))
                self._set_state_chip(tr("● 未创建执行"), "chipIdle")
        finally:
            self._loading = False
        on_chat = self.stack.currentIndex() == STACK_VIEWS.index("chat")
        on_db_or_settings = self.stack.currentIndex() in {STACK_VIEWS.index("database"), STACK_VIEWS.index("settings")}
        self.state_chip.setVisible(on_chat or (not on_db_or_settings and bool(self.snap)))
        self.chat_primary.hide()
        self.chat_primary.setText(tr(self._next_action()[0]) if self.snap else tr("运行 / 继续"))  # i18n: dynamic
        self.wb_next.setText(self.chat_primary.text())
        self.chat_primary.setEnabled(not self.worker)
        # Always synchronize the chat timeline first so session switches or "+ 新建对话"
        # can never be left showing a stale BatchCard if a secondary panel fails to refresh.
        self._refresh_chat()
        selection = (self.cur_session, self.cur)
        if selection != getattr(self, "_source_selection", None):
            self._source_selection = selection
            if on_chat and not self._golden_context_active:
                self._populate_workbench_sources()
        self._pending_panel_refresh.update(("plan", "review", "results", "report", "spec"))
        self._refresh_active_analysis_panel(STACK_VIEWS[self.stack.currentIndex()])

    def _refresh_active_analysis_panel(self, key):
        refresh = {
            "workbench": self._refresh_workbench,
            "plan": self._render_plan_preview if self._plan_preview else self._refresh_plan,
            "review": self._refresh_review, "results": self._refresh_results,
            "report": self._refresh_report, "spec": self._refresh_spec,
        }.get(key)
        if refresh is not None:
            refresh()
            self._pending_panel_refresh.discard(key)

    def _current_mode(self) -> str:
        if not self.cur_session or self._is_golden_session():
            return "semi_auto"
        return self.workspace.sessions.get(self.cur_session)["draft"].get("mode") or "semi_auto"

    def run_to_gate(self, max_steps: int | None = None) -> None:
        if not self.cur or self.worker or (getattr(self, "feature_worker", None) and self.feature_worker.isRunning()):
            return
        if max_steps is None:
            max_steps = 1 if self._current_mode() == "manual" else 50
        self.wb_next.setEnabled(False); self.chat_primary.setEnabled(False)
        if hasattr(self, "wb_cancel_btn"):
            self.wb_cancel_btn.show(); self.wb_cancel_btn.setEnabled(True)
        if hasattr(self, "chat_cancel_btn"):
            self.chat_cancel_btn.show(); self.chat_cancel_btn.setEnabled(True)
        self.statusBar().showMessage(tr("执行中…"))
        self.worker = RunWorker(self.runner, self.cur, max_steps=max_steps, parent=self)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.session_id = self.cur_session if not self._is_golden_session() else None
        if self.worker.session_id:
            from ..runtime.coordinator import SessionCoordinator
            control = SessionCoordinator(self.workspace, self.worker.session_id)
            if control.is_cancelled():
                control.resume()
            if self.run_queue:
                control.set_queue(self.run_queue)
                self.run_queue.clear()
            control.job_started(self.cur)
        self.worker.step_event.connect(self._live_step)
        self.worker.done.connect(self._on_run_done)
        self.worker.failed.connect(self._on_run_failed)
        self.worker.start()
        self._refresh_chat()

    def _on_run_done(self, _job) -> None:
        origin_sid = getattr(self.worker, "session_id", None)
        self.worker = None; self.wb_next.setEnabled(True)
        if origin_sid:
            from ..runtime.coordinator import SessionCoordinator
            control = SessionCoordinator(self.workspace, origin_sid)
            if control.is_cancelled():
                self.run_queue.clear()
                control.change("runtime.stopped", lambda s, _: s.update(phase="stopped"))
            elif control.checkpoint('run_finished'):
                from .harness_chat import drain_interjections
                drain_interjections(self, origin_sid)
            elif self.store.load_plan(_job['job_id']).parsed.get('mode') != 'manual':
                pending = control.snapshot().get('pending_job_queue') or []
                if pending:
                    self.batch_resume.enqueue(pending[0])
        if hasattr(self, "wb_cancel_btn"):
            self.wb_cancel_btn.hide()
        if hasattr(self, "chat_cancel_btn"):
            self.chat_cancel_btn.hide()
        self.statusBar().showMessage(tr("执行结束"), 5000)
        if not self.run_queue and getattr(self, "cur_session", None):
            try:
                done_jid = _job.get("job_id") if isinstance(_job, dict) else self.cur
                if _job.get("state") == JobState.COMPLETED and origin_sid:
                    self.refresh_session_deliverables(session_id=origin_sid)
            except Exception as exc:
                self.statusBar().showMessage(tr("队列交付刷新提示：{error}", error=str(exc)[:140]), 8000)
        self.load_snapshot()
        while self.run_queue:
            self.batch_resume.enqueue(self.run_queue.pop(0))

    def _on_run_failed(self, tb: str) -> None:
        self.worker = None; self.wb_next.setEnabled(True)
        if hasattr(self, "wb_cancel_btn"):
            self.wb_cancel_btn.hide()
        if hasattr(self, "chat_cancel_btn"):
            self.chat_cancel_btn.hide()
        self.statusBar().showMessage(tr("执行失败"), 5000)
        self.load_snapshot()
        QMessageBox.critical(self, tr("执行失败"), tb[-2000:])
        while self.run_queue:
            self.batch_resume.enqueue(self.run_queue.pop(0))

def shutil_copy(src: Path, dst: str) -> None:
    import shutil
    shutil.copy(src, dst)


def take_shots(win: MainWindow) -> None:
    out = ROOT / "tmp"
    out.mkdir(exist_ok=True)
    for i, (key, _label) in enumerate(VIEWS):
        win.select_view(key)
        QApplication.processEvents()
        win.grab().save(str(out / f"desktop-{i+1:02d}-{key}.png"))
    QApplication.processEvents()
    print("shots saved to", out)
    QApplication.quit()


def main(shots: bool = False) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    ensure_manager()
    win = MainWindow()
    win.show()
    if shots:
        QTimer.singleShot(2500, lambda: take_shots(win))
    sys.exit(app.exec())


if __name__ == "__main__":
    main(shots="--shots" in sys.argv)
