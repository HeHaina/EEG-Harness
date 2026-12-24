# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Layout and drawer binding for the desktop research journal."""

from pathlib import Path
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QWidget,
    QFrame,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QSizePolicy,
    QMenu,
    QScrollArea,
    QCheckBox,
    QSplitter,
    QTabWidget,
    QListWidget,
    QListWidgetItem,
)
from .previews import ArtifactPreview
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n

COMPOSER_MIN_HEIGHT = 46
COMPOSER_MAX_HEIGHT = 360
COMPOSER_DEFAULT_HEIGHT = 72


class _WheelGuardFilter(QObject):
    """Stop closed combos / unfocused spinboxes inside scroll areas from eating wheel events."""

    @staticmethod
    def _nearest_scroll_area(widget: QWidget) -> QScrollArea | None:
        cur = widget.parentWidget()
        while cur is not None:
            if isinstance(cur, QScrollArea):
                return cur
            cur = cur.parentWidget()
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.ChildAdded:
            child = getattr(event, "child", lambda: None)()
            if isinstance(child, QWidget):
                install_wheel_guard(child)
            return False
        if etype != QEvent.Wheel or not isinstance(watched, QWidget):
            return False
        should_forward = False
        if isinstance(watched, QComboBox):
            try:
                should_forward = not watched.view().isVisible()
            except RuntimeError:
                should_forward = True
        elif isinstance(watched, QAbstractSpinBox):
            should_forward = not watched.hasFocus()
        if not should_forward:
            return False
        scroll_area = self._nearest_scroll_area(watched)
        if scroll_area is None:
            return False
        bar = scroll_area.verticalScrollBar()
        if bar is None or bar.maximum() <= bar.minimum():
            return False
        pixel_dy = event.pixelDelta().y() if hasattr(event, "pixelDelta") else 0
        angle_dy = event.angleDelta().y() if hasattr(event, "angleDelta") else 0
        if pixel_dy:
            bar.setValue(bar.value() - pixel_dy)
        elif angle_dy:
            step = int(round((angle_dy / 120.0) * max(bar.singleStep(), 48)))
            bar.setValue(bar.value() - step)
        event.accept()
        return True


_WHEEL_GUARD = _WheelGuardFilter()


def install_wheel_guard(root_widget: QWidget | None) -> None:
    """Install wheel protection and smooth list scrolling on `root_widget` and its children."""
    if root_widget is None:
        return
    targets = [root_widget, *root_widget.findChildren(QWidget)]
    for widget in targets:
        if not widget.property("_eh_wheel_guarded"):
            widget.setProperty("_eh_wheel_guarded", True)
            widget.installEventFilter(_WHEEL_GUARD)
        if isinstance(widget, QComboBox):
            widget.setFocusPolicy(Qt.StrongFocus)
            view = widget.view()
            if view is not None:
                view.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
                vbar = view.verticalScrollBar()
                if vbar is not None:
                    vbar.setSingleStep(24)
        elif isinstance(widget, QAbstractSpinBox):
            widget.setFocusPolicy(Qt.StrongFocus)


def set_composer_height(win, height_px: int, *, persist: bool = True) -> int:
    """Clamp and apply the vertical height of the chat composer input."""
    clamped = max(COMPOSER_MIN_HEIGHT, min(int(height_px), COMPOSER_MAX_HEIGHT))
    inp = getattr(win, "chat_input", None)
    if inp is not None:
        inp.setMinimumHeight(clamped)
        inp.setMaximumHeight(clamped)
        inp.setProperty("appearanceMinSize", [-1, clamped])
        inp.setProperty("appearanceMaxSize", [-1, clamped])
        inp.updateGeometry()
    if persist and getattr(win, "settings", None) is not None:
        win.settings.setValue("chat/composerHeight", clamped)
    return clamped


class _ComposerResizeHandle(QFrame):
    """Draggable top edge grip for vertically resizing the chat composer."""

    def __init__(self, win, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._win = win
        self._dragging = False
        self._origin_y = 0
        self._origin_h = COMPOSER_DEFAULT_HEIGHT
        self.setObjectName("composerResizeHandle")
        self.setFixedHeight(8)
        self.setCursor(Qt.SizeVerCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.addStretch(1)
        grip = QFrame()
        grip.setObjectName("composerResizeGrip")
        grip.setFixedSize(44, 3)
        grip.setStyleSheet("background: rgba(148, 163, 184, 0.35); border-radius: 1px;")
        lay.addWidget(grip)
        lay.addStretch(1)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._origin_y = event.globalPosition().toPoint().y()
            inp = getattr(self._win, "chat_input", None)
            self._origin_h = inp.height() if inp is not None else COMPOSER_DEFAULT_HEIGHT
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and (event.buttons() & Qt.LeftButton):
            dy = self._origin_y - event.globalPosition().toPoint().y()
            set_composer_height(self._win, self._origin_h + dy, persist=False)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.LeftButton:
            self._dragging = False
            inp = getattr(self._win, "chat_input", None)
            cur_h = inp.minimumHeight() if inp is not None else COMPOSER_DEFAULT_HEIGHT
            set_composer_height(self._win, cur_h, persist=True)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = False
            set_composer_height(self._win, COMPOSER_DEFAULT_HEIGHT, persist=True)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


def _clear_draft_field(self, field: str, ref_id: str | None = None) -> None:
    if not self.cur_session or self._is_golden_session():
        return
    if field == "input" and getattr(self, "chat_drop", None):
        self.chat_drop.key = self.chat_drop.result = None
    if field == "ref" and ref_id:
        session = self.workspace.sessions.get(self.cur_session)
        refs = [
            r
            for r in (session.get("draft", {}).get("artifact_refs") or [])
            if r.get("artifact_id") != ref_id
        ]
        self.workspace.sessions.update_draft(self.cur_session, artifact_refs=refs)
    else:
        self.workspace.sessions.update_draft(self.cur_session, **{field: ""})
    self._refresh_chat_summary()


def rebuild_composer_attachments(self, draft: dict) -> None:
    bar = getattr(self, "composer_attach_bar", None)
    lay = getattr(self, "composer_attach_lay", None)
    if not bar or not lay:
        return
    while lay.count():
        item = lay.takeAt(0)
        if item.widget():
            item.widget().deleteLater()
    if self._is_golden_session() or not draft:
        bar.setVisible(False)
        return
    chips = []
    if draft.get("input"):
        p = Path(draft["input"])
        prefix = tr("目录") if p.is_dir() else tr("数据")
        paths = draft.get("worklist_paths") or []
        caption = tr("{n} 条记录", n=len(paths)) if len(paths) > 1 else p.name or str(p)
        probe = getattr(self, "chat_drop", None)
        subtitle, detail = ("", "")
        if probe and probe.key and (probe.key[0], probe.key[3]) == (self.cur_session, draft.get("mount_id")):
            subtitle, detail = probe.result
        chips.append((f"{prefix} · {caption}" + (" · " + subtitle if subtitle else ""), detail or str(p), "input", None))
    if draft.get("protocol_id"):
        chips.append((tr("方案 · {value}", value=draft["protocol_id"][:12]),draft["protocol_id"],"protocol_id",None))
    if draft.get("config"):
        p = Path(draft["config"])
        chips.append((tr("配置 · {name}", name=p.name), str(p), "config", None))
    for ref in (draft.get("artifact_refs") or [])[-3:]:
        name = Path(ref.get("path") or "").name or ref.get("artifact_id") or tr("产物")
        chips.append((f"@{name}", ref.get("path", ""), "ref", ref.get("artifact_id")))
    for label_text, tip, field, ref_id in chips:
        chip = QFrame()
        chip.setObjectName("attachChip")
        chip.setToolTip(tip)
        hl = QHBoxLayout(chip)
        hl.setContentsMargins(8, 2, 4, 2)
        hl.setSpacing(4)
        if field=="input" and tip!=str(Path(draft["input"])):
            from PySide6.QtWidgets import QMessageBox
            detail=QPushButton(label_text,objectName="journalLink")
            detail.clicked.connect(lambda _,t=tip:QMessageBox.information(self,tr("挂载体检"),t));hl.addWidget(detail)
        else:
            hl.addWidget(QLabel(label_text))
        close_btn = QPushButton("×")
        close_btn.setObjectName("attachChipClose")
        close_btn.setCursor(Qt.PointingHandCursor)
        install_i18n().bind_text(close_btn, "移除挂载", prop="toolTip")
        close_btn.clicked.connect(
            lambda _=False, f=field, rid=ref_id: _clear_draft_field(self, f, rid)
        )
        hl.addWidget(close_btn)
        lay.addWidget(chip)
    lay.addStretch(1)
    bar.setVisible(bool(chips))


def build_chat(self) -> QWidget:
    from .app import Composer
    from .chat_sidebar import SessionSidebar
    from .batch_review import BatchResumeQueue

    split = QSplitter(Qt.Horizontal)
    self.batch_resume = BatchResumeQueue(self)
    self._chat_widgets = {}
    self.session_ui_state = {}
    self.detail_job = None
    split.setObjectName("journalSplit")
    self.chat_split = split

    left = self.chat_sidebar = SessionSidebar(self)
    self.sess_list = left.list
    split.addWidget(left)

    middle = self.chat_main = QFrame()
    middle.setObjectName("chatMain")
    middle_layout = QVBoxLayout(middle)
    middle_layout.setContentsMargins(0, 0, 0, 0)
    middle_layout.setSpacing(0)

    # Hidden compatibility controls
    self.chat_mode = QComboBox()
    mode_items = (("semi_auto", N_("半自动")), ("auto", N_("自动")), ("manual", N_("手动")))
    bridge = install_i18n()
    bridge.bind_combo(self.chat_mode, mode_items)  # i18n: dynamic
    self.chat_mode.currentIndexChanged.connect(self.change_chat_mode)
    self.chat_mode.hide()

    bridge = install_i18n()
    self.scope = QPushButton()
    self.scope.hide()

    # Compact single-line context pill bar (matches shell-v2 pill-bar)
    pill_bar = QFrame()
    pill_bar.setObjectName("chatPillBar")
    pill_bar.setFixedHeight(40)
    pill_bar.setProperty("appearanceFixedSize", [-1, 40])
    pb = QHBoxLayout(pill_bar)
    pb.setContentsMargins(18, 0, 18, 0)
    pb.setSpacing(8)

    self.pill_data = QPushButton(tr("数据  未选择"))
    self.pill_data.setObjectName("ctxChip")
    self.pill_data.setCursor(Qt.PointingHandCursor)
    data_menu = QMenu(self.pill_data)
    bridge.bind_action(data_menu.addAction(N_("选择 EEG 文件…"), self.chat_choose_file), "选择 EEG 文件…")
    bridge.bind_action(data_menu.addAction("选择数据目录 / BIDS…", self.chat_choose_dir), "选择数据目录 / BIDS…")
    bridge.bind_action(data_menu.addAction(N_("直接只读查看"), self.chat_open_input), "直接只读查看")
    data_menu.addSeparator()
    bridge.bind_action(data_menu.addAction("清除所选数据", lambda: _clear_draft_field(self, "input")), "清除所选数据")
    self.pill_data.setMenu(data_menu)
    pb.addWidget(self.pill_data)

    self.pill_cfg = QPushButton(tr("配置  默认预设"))
    self.pill_cfg.setObjectName("ctxChip")
    self.pill_cfg.setCursor(Qt.PointingHandCursor)
    cfg_menu = QMenu(self.pill_cfg)
    bridge.bind_action(cfg_menu.addAction(N_("载入 JSON 配置…"), self.chat_choose_config), "载入 JSON 配置…")
    bridge.bind_action(cfg_menu.addAction("修改本次输出项…", self.edit_chat_outputs), "修改本次输出项…")
    from .protocol_dialog import choose_protocol, save_protocol
    bridge.bind_action(cfg_menu.addAction("将当前执行另存为课题方案…", lambda: save_protocol(self)), "将当前执行另存为课题方案…")
    bridge.bind_action(cfg_menu.addAction("选择课题方案…", lambda: choose_protocol(self)), "选择课题方案…")
    bridge.bind_action(cfg_menu.addAction("卸载课题方案", lambda: (self.workspace.sessions.update_draft(self._ensure_session(),protocol_id="",protocol_matches={}),self._refresh_chat_summary())), "卸载课题方案")
    cfg_menu.addSeparator()
    bridge.bind_action(cfg_menu.addAction("恢复默认预设", lambda: _clear_draft_field(self, "config")), "恢复默认预设")
    self.pill_cfg.setMenu(cfg_menu)
    pb.addWidget(self.pill_cfg)

    self.pill_mode = QPushButton(tr("模式  半自动"))
    self.pill_mode.setObjectName("ctxChip")
    self.pill_mode.setCursor(Qt.PointingHandCursor)
    mode_menu = QMenu(self.pill_mode)
    for i, (_code, label) in enumerate(mode_items):
        action = mode_menu.addAction(label, lambda _=False, idx=i: self.choose_execution_mode(idx))
        bridge.bind_action(action, label)  # i18n: dynamic
    self.pill_mode.setMenu(mode_menu)
    pb.addWidget(self.pill_mode)

    self.pill_ver = QPushButton(tr("版本  新对话"))
    self.pill_ver.setObjectName("ctxChip")
    self.pill_ver.setCursor(Qt.PointingHandCursor)
    bridge.bind_text(self.pill_ver, "点击展开右侧完整产物与溯源链", prop="toolTip")
    self.pill_ver.clicked.connect(
        lambda: self._show_details(self.cur) if self.cur else self._toggle_chat_right()
    )
    pb.addWidget(self.pill_ver)

    self.chat_run = QComboBox()
    bridge.bind_text(self.chat_run, "切换本会话中的执行版本", prop="toolTip")
    self.chat_run.setMinimumWidth(90)
    self.chat_run.setMaximumWidth(240)
    self.chat_run.currentIndexChanged.connect(self._on_run_selected)
    self.chat_run.hide()
    pb.addWidget(self.chat_run)

    pb.addStretch(1)
    saved_w = self.settings.value("chat/widthPx", 980) if hasattr(self, "settings") else 980
    try:
        self._chat_width_px = max(680, min(1800, int(saved_w)))
    except (TypeError, ValueError):
        self._chat_width_px = 980
    saved_full = self.settings.value("chat/widthFull", False) if hasattr(self, "settings") else False
    self._chat_width_full = str(saved_full).lower() in {"1", "true", "yes"} if isinstance(saved_full, str) else bool(saved_full)
    self._width_sync_callbacks = []
    self.pill_chat_width = QPushButton(tr("宽度 自适应") if self._chat_width_full else tr("宽度 {px}px", px=self._chat_width_px))
    self.pill_chat_width.setObjectName("ctxChip")
    self.pill_chat_width.setCursor(Qt.PointingHandCursor)
    bridge.bind_text(self.pill_chat_width, "点击切换对话区宽度（窄 / 适中 / 宽 / 铺满），也可点击两侧边距按钮微调", prop="toolTip")
    pb.addWidget(self.pill_chat_width)

    self.lock_hint = QLabel()
    self.lock_hint.setObjectName("lockHint")
    bridge.bind_text(self.lock_hint, "原文件只读 · 哈希已锁定")
    pb.addWidget(self.lock_hint)
    middle_layout.addWidget(pill_bar)
    self.chat_steps = QLabel()
    self.chat_steps.setTextFormat(Qt.PlainText)
    self.chat_steps.setWordWrap(True)
    self.chat_steps.setContentsMargins(14, 4, 14, 4)
    self.chat_steps.hide()
    middle_layout.addWidget(self.chat_steps)

    # Centered adjustable timeline canvas with left/right margin adjust buttons
    self.chat_scroll = QScrollArea()
    self.chat_scroll.setWidgetResizable(True)
    self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    self.chat_scroll.verticalScrollBar().setSingleStep(36)
    self.chat_flow = QWidget()
    self.chat_flow_lay = QVBoxLayout(self.chat_flow)
    self.chat_flow_lay.setContentsMargins(16, 22, 16, 56)
    self.chat_flow_lay.setSpacing(18)
    self.chat_flow.setMaximumWidth(self._chat_width_px)
    self.chat_flow.setMinimumWidth(0)
    self.chat_flow.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    self.chat_flow_lay.setAlignment(Qt.AlignTop)
    install_wheel_guard(self.chat_scroll)

    def _make_margin_rail(side: str) -> QWidget:
        rail_w = QWidget()
        rail_w.setFixedWidth(28)
        rv = QVBoxLayout(rail_w)
        rv.setContentsMargins(0, 18, 0, 18)
        rv.setSpacing(6)
        rv.addStretch(1)
        b_widen = QPushButton("⟨" if side == "left" else "⟩")
        b_widen.setObjectName("ghost")
        b_widen.setFixedSize(24, 34)
        b_widen.setCursor(Qt.PointingHandCursor)
        bridge.bind_text(b_widen, "加宽对话区（缩小两侧边距）", prop="toolTip")
        b_widen.clicked.connect(lambda _=False: self._nudge_chat_width(140))

        b_narrow = QPushButton("⟩" if side == "left" else "⟨")
        b_narrow.setObjectName("ghost")
        b_narrow.setFixedSize(24, 34)
        b_narrow.setCursor(Qt.PointingHandCursor)
        bridge.bind_text(b_narrow, "缩窄对话区（增大两侧边距）", prop="toolTip")
        b_narrow.clicked.connect(lambda _=False: self._nudge_chat_width(-140))

        rv.addWidget(b_widen)
        rv.addWidget(b_narrow)
        rv.addStretch(1)
        if side == "left":
            self.btn_chat_widen_left = b_widen
            self.btn_chat_narrow_left = b_narrow
        else:
            self.btn_chat_widen_right = b_widen
            self.btn_chat_narrow_right = b_narrow
        return rail_w

    container = QWidget()
    rail = QHBoxLayout(container)
    rail.setContentsMargins(6, 0, 6, 0)
    rail.setSpacing(4)
    rail.addStretch(1)
    rail.addWidget(_make_margin_rail("left"))
    rail.addWidget(self.chat_flow, 100)
    rail.addWidget(_make_margin_rail("right"))
    rail.addStretch(1)
    self.chat_scroll.setWidget(container)
    middle_layout.addWidget(self.chat_scroll, 1)

    # Codex-style live "Thinking / Profiling" status bar (non-blocking async feedback)
    self.chat_thinking_bar = QFrame()
    self.chat_thinking_bar.setObjectName("card")
    self.chat_thinking_bar.setMaximumWidth(self._chat_width_px)
    tb = QHBoxLayout(self.chat_thinking_bar)
    tb.setContentsMargins(14, 8, 14, 8)
    tb.setSpacing(10)
    self._thinking_spinner_lbl = QLabel("⠋")
    self._thinking_spinner_lbl.setObjectName("cardTitle")
    self._thinking_stage_lbl = QLabel(tr("思考中…"))
    self._thinking_stage_lbl.setWordWrap(True)
    self._thinking_elapsed_lbl = QLabel("0.0 s")
    self._thinking_elapsed_lbl.setObjectName("journalMeta")
    tb.addWidget(self._thinking_spinner_lbl)
    tb.addWidget(self._thinking_stage_lbl, 1)
    tb.addWidget(self._thinking_elapsed_lbl)
    self.chat_thinking_bar.hide()

    thinking_wrap = QWidget()
    tw = QHBoxLayout(thinking_wrap)
    tw.setContentsMargins(24, 2, 24, 2)
    tw.addStretch(1)
    tw.addWidget(self.chat_thinking_bar, 100)
    tw.addStretch(1)
    middle_layout.addWidget(thinking_wrap)

    from PySide6.QtCore import QTimer
    import time as _time
    self._thinking_frames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    self._thinking_idx = 0
    self._thinking_t0 = 0.0
    self._thinking_timer = QTimer(self)
    self._thinking_timer.setInterval(90)

    def _tick_thinking() -> None:
        self._thinking_idx = (self._thinking_idx + 1) % len(self._thinking_frames)
        self._thinking_spinner_lbl.setText(self._thinking_frames[self._thinking_idx])
        elapsed = max(0.0, _time.monotonic() - self._thinking_t0)
        self._thinking_elapsed_lbl.setText(f"{elapsed:.1f} s")

    self._thinking_timer.timeout.connect(_tick_thinking)

    def _set_chat_thinking(active: bool, stage: str = "") -> None:
        if active:
            if not self._thinking_timer.isActive():
                self._thinking_t0 = _time.monotonic()
                self._thinking_idx = 0
                self._thinking_timer.start()
            self._thinking_stage_lbl.setText(stage or tr("正在思考与规划…"))
            self.chat_thinking_bar.show()
        else:
            self._thinking_timer.stop()
            self.chat_thinking_bar.hide()


    self._set_chat_thinking = _set_chat_thinking

    # Bottom floating composer (synced width with chat_flow)
    composer_wrap = QWidget()
    cw = QHBoxLayout(composer_wrap)
    cw.setContentsMargins(24, 6, 24, 16)
    shell = QFrame()
    shell.setObjectName("journalComposer")
    shell.setMaximumWidth(self._chat_width_px)
    self.composer_shell = shell

    def _apply_chat_width(width_px: int | None = None, *, full: bool | None = None) -> None:
        if full is not None:
            self._chat_width_full = bool(full)
        if width_px is not None:
            self._chat_width_px = max(680, min(1800, int(width_px)))
        is_golden = getattr(self, "_is_golden_session", lambda: False)()
        if self._chat_width_full:
            eff = 16777215
            label_txt = tr("宽度 自适应")
        else:
            eff = max(1120, self._chat_width_px) if is_golden else self._chat_width_px
            label_txt = tr("宽度 {px}px", px=eff)
        self.pill_chat_width.setText(label_txt)
        for cb in getattr(self, "_width_sync_callbacks", ()):
            try:
                cb(label_txt)
            except Exception:
                pass
        if hasattr(self, "settings"):
            self.settings.setValue("chat/widthPx", self._chat_width_px)
            self.settings.setValue("chat/widthFull", self._chat_width_full)
        self.chat_flow.setMaximumWidth(eff)
        self.composer_shell.setMaximumWidth(eff)
        if hasattr(self, "chat_thinking_bar"):
            self.chat_thinking_bar.setMaximumWidth(eff)

    def _nudge_chat_width(delta: int) -> None:
        if self._chat_width_full and delta < 0:
            cur_w = max(820, min(1600, self.chat_scroll.viewport().width() - 96))
            _apply_chat_width(cur_w + delta, full=False)
            return
        nxt = self._chat_width_px + int(delta)
        if nxt >= 1680:
            _apply_chat_width(1680, full=True)
        else:
            _apply_chat_width(nxt, full=False)

    def _cycle_chat_width() -> None:
        if self._chat_width_full:
            _apply_chat_width(820, full=False)
        elif self._chat_width_px < 980:
            _apply_chat_width(1040, full=False)
        elif self._chat_width_px < 1240:
            _apply_chat_width(1280, full=False)
        else:
            _apply_chat_width(self._chat_width_px, full=True)

    self._apply_chat_width = _apply_chat_width
    self._nudge_chat_width = _nudge_chat_width
    self._cycle_chat_width = _cycle_chat_width
    self.pill_chat_width.clicked.connect(lambda _=False: self._cycle_chat_width())
    cv = QVBoxLayout(shell)
    cv.setContentsMargins(12, 4, 12, 8)
    cv.setSpacing(6)

    self.composer_resize_handle = _ComposerResizeHandle(self, shell)
    bridge.bind_text(
        self.composer_resize_handle,
        "上下拖拽调整输入框高度，双击恢复默认高度",
        prop="toolTip",
    )
    cv.addWidget(self.composer_resize_handle)

    self.composer_attach_bar = QWidget()
    self.composer_attach_bar.setObjectName("composerAttachBar")
    self.composer_attach_lay = QHBoxLayout(self.composer_attach_bar)
    self.composer_attach_lay.setContentsMargins(0, 0, 0, 2)
    self.composer_attach_lay.setSpacing(6)
    self.composer_attach_bar.hide()
    cv.addWidget(self.composer_attach_bar)

    from .chat_drop import ChatDrop
    self.chat_drop = ChatDrop(self)
    self.chat_input = Composer()
    self.chat_input.textChanged.connect(lambda: self.chat_input.setProperty("worklistRoutePending", False))
    self.chat_input.setAcceptDrops(False)
    self.chat_input.submitted.connect(self.chat_send)
    self.chat_input.setAcceptRichText(False)
    bridge.bind_text(
        self.chat_input,
        "描述分析目标，或接着上一版改参数（如“把 ICA 成分数改成 99%，其他不变，跟刚才那版比一下”）…  Enter 发送",
        prop="placeholderText",
    )
    self.chat_input.setMinimumHeight(COMPOSER_DEFAULT_HEIGHT)
    self.chat_input.setMaximumHeight(COMPOSER_DEFAULT_HEIGHT)
    self.chat_input.setProperty("appearanceMinSize", [-1, COMPOSER_DEFAULT_HEIGHT])
    self.chat_input.setProperty("appearanceMaxSize", [-1, COMPOSER_DEFAULT_HEIGHT])
    self._set_composer_height = lambda h, *, persist=True: set_composer_height(self, h, persist=persist)
    raw_composer_h = self.settings.value("chat/composerHeight", COMPOSER_DEFAULT_HEIGHT)
    try:
        saved_composer_h = int(raw_composer_h)
    except (TypeError, ValueError):
        saved_composer_h = COMPOSER_DEFAULT_HEIGHT
    set_composer_height(self, saved_composer_h, persist=False)
    cv.addWidget(self.chat_input)

    divider = QFrame()
    divider.setObjectName("composerDivider")
    divider.setFixedHeight(1)
    cv.addWidget(divider)

    composer = QHBoxLayout()
    composer.setContentsMargins(0, 2, 0, 0)
    composer.setSpacing(6)

    attach = QPushButton()
    attach.setObjectName("composerGhost")
    bridge.bind_text(attach, "＋ 挂载")
    bridge.bind_text(attach, "挂载数据或引用产物", prop="accessibleName")
    attach.setCursor(Qt.PointingHandCursor)
    attach_menu = QMenu(attach)
    for title, cb in [
        (N_("选择 EEG 文件…"), self.chat_choose_file),
        (N_("登记数据目录 / BIDS…"), self.chat_choose_dir),
        (N_("载入 JSON 配置…"), self.chat_choose_config),
        (N_("直接只读查看"), self.chat_open_input),
        (N_("引用所选产物"), self.chat_reference_artifact),
    ]:
        bridge.bind_action(attach_menu.addAction(title, cb), title)  # i18n: dynamic
    attach.setMenu(attach_menu)
    composer.addWidget(attach)

    ref_btn = QPushButton()
    ref_btn.setObjectName("composerGhost")
    bridge.bind_text(ref_btn, "@ 引用")
    bridge.bind_text(ref_btn, "引用当前执行的中间产物，保留版本锁", prop="toolTip")
    ref_btn.setCursor(Qt.PointingHandCursor)
    ref_btn.clicked.connect(self.chat_reference_artifact)
    composer.addWidget(ref_btn)

    self.chat_use_model = QPushButton()
    self.chat_use_model.setObjectName("plannerPill")
    self.chat_use_model.setCheckable(True)
    self.chat_use_model.setCursor(Qt.PointingHandCursor)
    self.chat_use_model.toggled.connect(self._sync_chat_planner)
    self._sync_chat_planner()
    composer.addWidget(self.chat_use_model)

    composer.addStretch(1)
    self.advance_after_send = QCheckBox()
    bridge.bind_text(self.advance_after_send, "发送后推进")
    bridge.bind_text(self.advance_after_send, "按当前模式推进，遇到人工复核即停", prop="toolTip")
    self.advance_after_send.setChecked(True)
    self.advance_after_send.hide()

    self.chat_cancel_btn = QPushButton()
    self.chat_cancel_btn.setObjectName("soft")
    self.chat_cancel_btn.setText("■")
    bridge.bind_text(self.chat_cancel_btn, "中止当前计算", prop="toolTip")
    self.chat_cancel_btn.setCursor(Qt.PointingHandCursor)
    self.chat_cancel_btn.clicked.connect(self.stop_chat_activity)
    self.chat_cancel_btn.hide()
    composer.addWidget(self.chat_cancel_btn)

    send = QPushButton()
    send.setObjectName("sendNote")
    bridge.bind_text(send, "发送")
    send.setCursor(Qt.PointingHandCursor)
    from .chat_progress import update_controls
    send.clicked.connect(lambda: self.stop_chat_activity() if send.property("stopAction") else self.chat_send())
    send.setStyleSheet('QPushButton[stopAction="true"] { background-color: #a03136; color: white; }')
    self.chat_send_btn = send
    self.chat_input.textChanged.connect(lambda: update_controls(self))
    composer.addWidget(send)
    cv.addLayout(composer)

    cw.addStretch(1)
    cw.addWidget(shell, 100)
    cw.addStretch(1)
    middle_layout.addWidget(composer_wrap)
    split.addWidget(middle)

    # Right inspector drawer (collapsed by default)
    self.chat_right_frame = QFrame()
    self.chat_right_frame.setObjectName("chatInspector")
    right_layout = QVBoxLayout(self.chat_right_frame)
    right_layout.setContentsMargins(0, 0, 0, 0)
    right_layout.setSpacing(0)

    insp_head = QFrame()
    insp_head.setObjectName("inspectorHead")
    insp_head.setFixedHeight(40)
    insp_head.setProperty("appearanceFixedSize", [-1, 40])
    ih = QHBoxLayout(insp_head)
    ih.setContentsMargins(12, 0, 8, 0)
    self.detail_label = QLabel(tr("详情 · 未选择执行"))
    self.detail_label.setObjectName("journalMeta")
    ih.addWidget(self.detail_label, 1)
    self.btn_chat_right = QPushButton("×")
    self.btn_chat_right.setObjectName("ghost")
    bridge.bind_text(self.btn_chat_right, "收起详情", prop="toolTip")
    bridge.bind_text(self.btn_chat_right, "收起详情", prop="accessibleName")
    self.btn_chat_right.setCursor(Qt.PointingHandCursor)
    self.btn_chat_right.clicked.connect(self._toggle_chat_right)
    ih.addWidget(self.btn_chat_right)
    right_layout.addWidget(insp_head)

    self.chat_right = QTabWidget()
    tabbar = self.chat_right.tabBar()
    tabbar.setFixedHeight(36)
    tabbar.setProperty("appearanceFixedSize", [-1, 36])
    artifact_tab = QWidget()
    artifact_layout = QVBoxLayout(artifact_tab)
    artifact_layout.setContentsMargins(6, 6, 6, 6)
    self.chat_artifacts = QListWidget()
    self.chat_artifacts.currentItemChanged.connect(self._chat_preview_changed)
    self.chat_artifacts.itemDoubleClicked.connect(
        lambda item: self.open_id(item.data(Qt.UserRole), self.detail_job)
    )
    artifact_split = QSplitter(Qt.Vertical)
    artifact_split.addWidget(self.chat_artifacts)
    self.chat_art_preview = ArtifactPreview()
    self.chat_art_preview.open_requested.connect(
        lambda path: self.open_path_viewer(
            path, embed=False, standalone=self.detail_job != self.cur
        )
    )
    artifact_split.addWidget(self.chat_art_preview)
    artifact_split.setSizes([300, 260])
    artifact_layout.addWidget(artifact_split)
    self.chat_right.addTab(artifact_tab, "")
    bridge.bind_tab(self.chat_right, 0, "产物")
    self.chat_right.addTab(self._wrap(QListWidget()), "")
    bridge.bind_tab(self.chat_right, 1, "追溯")
    self.chat_right.addTab(self._wrap(QListWidget()), "")
    bridge.bind_tab(self.chat_right, 2, "插件")
    self.chat_params_list = QListWidget()
    self.chat_params_list.setWordWrap(True)
    self.chat_right.addTab(self._wrap(self.chat_params_list), "")
    bridge.bind_tab(self.chat_right, 3, "参数")
    right_layout.addWidget(self.chat_right, 1)
    split.addWidget(self.chat_right_frame)
    split.setSizes([258, 860, 0])
    self.chat_right_frame.hide()

    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(split)
    return widget


def refresh_chat(self) -> None:
    self._sync_chat_planner()
    self.chat_sidebar.update_rows()
    self._refresh_chat_summary()

    is_golden = self._is_golden_session()
    session = (
        None
        if is_golden
        else (self.workspace.sessions.get(self.cur_session) if self.cur_session else None)
    )
    from .chat_progress import refresh_progress
    self.chat_mode.blockSignals(True)
    mode_index = self.chat_mode.findData(
        (session or {}).get("draft", {}).get("mode", "semi_auto")
    )
    self.chat_mode.setCurrentIndex(max(0, mode_index))
    self.chat_mode.blockSignals(False)

    self.chat_run.blockSignals(True)
    self.chat_run.clear()
    runs = (session or {}).get("runs") or []
    for run in runs:
        label = f"{(run.get('created_at') or '')[5:16]} · {Path(run.get('input_root') or '').name or tr("执行")} · {run['job_id'][-6:]}"
        self.chat_run.addItem(label, run["job_id"])
    index = self.chat_run.findData(self.cur)
    self.chat_run.setVisible(False)
    self.chat_run.setCurrentIndex(index)
    self.chat_run.blockSignals(False)

    if hasattr(self, "pill_ver"):
        previous_menu = self.pill_ver.menu()
        if is_golden and self.golden_demo:
            self.pill_ver.setMenu(None)
            self.pill_ver.setText(tr("版本  CC BY 4.0 · 示范队列"))
            self.pill_ver.setToolTip(tr("ERP CORE P3 公开基准队列（只读展示）"))
        elif len(runs) > 1:
            ver_menu = QMenu(self.pill_ver)
            for idx, run in enumerate(runs):
                lbl = tr("{record} · 版本 {index}", record=Path(run.get("input_root") or "").name or tr("执行"), index=idx + 1)
                act = ver_menu.addAction(lbl)
                act.setCheckable(True)
                act.setChecked(run["job_id"] == self.cur)
                act.triggered.connect(lambda _=False, i=idx: self.chat_run.setCurrentIndex(i))
            ver_menu.addSeparator()
            ver_menu.addAction(tr("展开右侧产物与追溯"), lambda: self._show_details(self.cur))
            self.pill_ver.setMenu(ver_menu)
            short_id = next((i for i, run in enumerate(runs, 1) if run["job_id"] == self.cur), 1)
            self.pill_ver.setText(tr("版本  {value} ({n})", value=short_id, n=len(runs)))
            self.pill_ver.setToolTip(tr("共 {n} 条执行，点击切换或查看追溯", n=len(runs)))
        elif self.cur:
            self.pill_ver.setMenu(None)
            short_id = 1
            self.pill_ver.setText(tr("版本  {value}", value=short_id))
            self.pill_ver.setToolTip(tr("当前执行：{value}（点击查看完整追溯）", value=self.cur))
        else:
            self.pill_ver.setMenu(None)
            self.pill_ver.setText(tr("版本  新对话"))
            self.pill_ver.setToolTip(tr("尚未创建执行任务"))

        if previous_menu is not None and previous_menu is not self.pill_ver.menu():
            previous_menu.deleteLater()

    if hasattr(self, "_sync_chat_topbar"):
        self._sync_chat_topbar()

    from .chat_timeline import reconcile

    reconcile(self, session)
    refresh_progress(self, session)
    run_ids = {r["job_id"] for r in runs}
    if is_golden:
        self.detail_job = None
    elif self.detail_job and self.detail_job not in run_ids:
        self.detail_job = runs[-1]["job_id"] if runs else None
    elif not self.detail_job and runs and not self.chat_right_frame.isHidden():
        self.detail_job = self.cur if self.cur in run_ids else runs[-1]["job_id"]
    if hasattr(self, "btn_detail"):
        self.btn_detail.setChecked(not self.chat_right_frame.isHidden())
    if hasattr(self, "wb_right_toggle") and getattr(self, "_view_key", "chat") == "chat":
        self.wb_right_toggle.blockSignals(True)
        self.wb_right_toggle.setChecked((not self.chat_right_frame.isHidden()) and self.chat_right.currentIndex() == 3)
        self.wb_right_toggle.blockSignals(False)

    store = self._store_for(self.detail_job) if self.detail_job else self.store
    if is_golden and getattr(self, "golden_demo", None) and getattr(self, "golden_store", None):
        g_members = self.golden_demo.get("members") or []
        g_jid = g_members[0].get("job_id") if g_members else None
        detail = self.golden_store.snapshot(g_jid) if (g_jid and self.golden_store.exists(g_jid)) else {}
    elif not self.detail_job or not store.exists(self.detail_job):
        detail = {}
    else:
        detail = store.snapshot(self.detail_job)
    from ..i18n import get_lang as _get_lang
    _is_en = _get_lang() == "en"
    def _bi(zh: str, en: str) -> str:
        return en if _is_en else zh
    owner_lbl = _bi("黄金示范工程", "Golden Benchmark") if is_golden else (self.detail_job or tr("当前会话"))
    self.detail_label.setText(tr("详情 · {owner}", owner=owner_lbl))
    artifacts = [
        a
        for a in detail.get("manifest", {}).get("artifacts", [])
        if not a.get("meta", {}).get("superseded")
    ]
    arts = self.chat_artifacts
    selected = arts.currentItem().data(Qt.UserRole) if arts.currentItem() else None
    arts.blockSignals(True)
    arts.clear()
    trace_tab = self.chat_right.widget(1).widget()
    trace_tab.clear()
    plugin_tab = self.chat_right.widget(2).widget()
    plugin_tab.clear()
    params_tab = getattr(self, "chat_params_list", None)
    if params_tab is not None:
        params_tab.clear()
        cfg = detail.get("config") or {}
        draft = (session or {}).get("draft") or {}
        goal_map = {
            "motor_imagery": _bi("运动想象（ERD/ERS）", "Motor Imagery (ERD/ERS)"),
            "erp": _bi("事件相关电位（ERP）", "Event-Related Potential (ERP)"),
            "tfr": _bi("时频分析（TFR）", "Time-Frequency (TFR)"),
            "resting": _bi("静息态频谱（PSD）", "Resting-State PSD"),
            "connectivity": _bi("功能连接（wPLI）", "Connectivity (wPLI)"),
            "preprocess_only": _bi("连续波预处理", "Continuous Preprocessing"),
        }
        deliv_map = {
            "mi_erd_ers_figures": _bi("运动想象 ERD/ERS 曲线", "MI ERD/ERS curves"),
            "erp_figures": _bi("ERP 条件与差异波图", "ERP condition & difference waves"),
            "clean_raw": _bi("每人一份干净 .fif", "Clean preprocessed .fif per subject"),
            "tensor": _bi("队列机器学习张量 (X, y, subjects)", "Cohort ML tensor (X, y, subjects)"),
            "stats_table": _bi("统计长表与组汇总", "Statistics long table & cohort summary"),
            "word_report": _bi("Word 研究报告", "Word study report"),
            "mne_script": _bi("MNE 复现脚本", "MNE reproduction script"),
        }
        param_rows: list[tuple[str, str]] = []
        if cfg.get("analysis_goal"):
            g = str(cfg["analysis_goal"])
            param_rows.append((_bi("分析目标", "Goal"), goal_map.get(g, g)))
        filt = cfg.get("filter") or {}
        if filt.get("l_freq") is not None or filt.get("h_freq") is not None:
            param_rows.append((_bi("带通滤波", "Bandpass"), f"{filt.get('l_freq', '—')}–{filt.get('h_freq', '—')} Hz"))
        if cfg.get("notch"):
            param_rows.append((_bi("工频陷波", "Notch"), ", ".join(f"{x:g} Hz" for x in cfg["notch"])))
        if cfg.get("resample"):
            param_rows.append((_bi("重采样", "Resample"), f"{float(cfg['resample']):g} Hz"))
        if cfg.get("reference"):
            ref_v = str(cfg["reference"])
            param_rows.append((_bi("重参考", "Reference"), _bi("平均参考", "Average") if ref_v == "average" else ref_v))
        drop_chs = cfg.get("drop_channels") or cfg.get("exclude_from_eeg") or []
        if drop_chs:
            param_rows.append((_bi("排除通道", "Excluded channels"), (", " if _is_en else "、").join(map(str, drop_chs))))
        ica = cfg.get("ica") or {}
        if ica:
            nc = ica.get("n_components")
            nc_s = f"{nc * 100:.0f}%" if isinstance(nc, float) and 0 < nc < 1 else (str(nc) if nc is not None else _bi("默认", "Default"))
            method_s = "Infomax (extended)" if ica.get("method") == "infomax" else str(ica.get("method") or "Infomax")
            det_s = "MNE-ICALabel" if ica.get("artifact_detector") == "mne_icalabel" else _bi("规则建议", "Rule-based")
            param_rows.append((_bi("ICA 配置", "ICA"), f"{nc_s} · {method_s} · {det_s}"))
        ep = cfg.get("epoch") or {}
        if ep:
            bl = ep.get("baseline")
            bl_s = f"{bl[0]:g}~{bl[1]:g} s" if isinstance(bl, (list, tuple)) and len(bl) == 2 else _bi("无", "None")
            param_rows.append((_bi("分段与基线", "Epochs & baseline"), f"{ep.get('tmin', '—')}~{ep.get('tmax', '—')} s ({_bi('基线', 'baseline')} {bl_s})"))
        if cfg.get("epoch_qc_uv"):
            mode_s = _bi("自适应", "Adaptive") if cfg.get("epoch_qc_mode") == "adaptive" else _bi("固定阈值", "Fixed")
            param_rows.append((_bi("坏段标红阈值", "Epoch QC"), f"±{float(cfg['epoch_qc_uv']):g} µV ({mode_s})"))
        req_delivs = list(draft.get("requested_deliverables") or cfg.get("requested_deliverables") or [])
        if req_delivs:
            param_rows.append((_bi("计划交付物", "Deliverables"), (", " if _is_en else "、").join(deliv_map.get(d, d) for d in req_delivs)))
        if not param_rows:
            param_rows.append((_bi("当前状态", "Status"), _bi("尚未锁定分析方案；发送需求后将在此显示全部生效参数。", "No locked plan yet; effective parameters will appear here.")))
        sep = ": " if _is_en else "："
        for k_lbl, v_lbl in param_rows:
            params_tab.addItem(QListWidgetItem(f"{k_lbl}{sep}{v_lbl}"))
    for artifact in artifacts:
        item = QListWidgetItem(f"{artifact['kind']}  {Path(artifact['path']).name}")
        item.setData(Qt.UserRole, artifact["artifact_id"])
        item.setToolTip(f"{artifact['path']}\n{artifact['sha256']}")
        arts.addItem(item)
        if artifact["artifact_id"] == selected:
            arts.setCurrentItem(item)
    arts.blockSignals(False)
    self._chat_preview_changed(arts.currentItem())
    trace = detail.get("manifest", {}).get("trace") or {}
    for key in ("input_hash", "config_hash", "spec_hash", "plan_hash"):
        trace_tab.addItem(QListWidgetItem(f"{key}  {str(trace.get(key, ''))[:16]}"))
    for decision in trace.get("decisions") or []:
        trace_tab.addItem(QListWidgetItem(tr("决定  {decision}", decision=decision)))
    from ..tools import registry as tool_registry

    for spec in tool_registry.available_tools():
        plugin_tab.addItem(QListWidgetItem(f"{spec.summary}　({spec.name})"))
