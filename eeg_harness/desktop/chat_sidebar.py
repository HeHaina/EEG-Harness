# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Session navigation: all row actions use stored session IDs."""

from pathlib import PureWindowsPath
import re
from collections import Counter
from PySide6.QtCore import Qt, QRect, QSize
from PySide6.QtGui import QColor, QPainter, QFontMetrics, QPen
from PySide6.QtWidgets import QStyledItemDelegate, QStyle
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QFrame,
    QComboBox, QMenu, QInputDialog,
)

from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance

#: Placeholder titles the session store writes. Only the displayed form is
#: translated: :meth:`SessionSidebar.update_rows` still compares the stored
#: Chinese value to tell an untouched draft from a named session.
DEFAULT_TITLES = (N_("新对话"), N_("未命名对话"))

#: Session-rail filters as ``(stable code, label)``. The code is the filter's
#: identity, so switching the interface language never changes what is shown.
FILTERS = (
    ("all", N_("全部")),
    ("batch", N_("批次")),
    ("single", N_("单条")),
    ("error", N_("异常")),
)

#: Per-state run counts in the row summary; the count comes first so the
#: Chinese word order is preserved and the English catalog can reorder it.
SUMMARY_PARTS = (
    ("completed", N_("{n} 完成")),
    ("awaiting_review", N_("{n} 待审")),
    ("failed", N_("{n} 异常")),
    ("running", N_("{n} 运行中")),
)

#: Row group headings, indexed by the sort key in :meth:`SessionSidebar.update_rows`
#: (-2 is the pinned Golden Benchmark group, -1 is pinned user sessions).
GROUP_LABELS = (N_("批处理队列"), N_("单记录与近期"), N_("空白草稿"), N_("★ 黄金示范工程"), N_("置顶会话"))

#: Draft-group fold toggle; the arrow prefix stays in the translated source.
DRAFT_EXPAND = N_("› 展开 {n} 个空白草稿（0 次执行）")
DRAFT_COLLAPSE = N_("∨ 收起 {n} 个空白草稿（0 次执行）")


def short_title(session):
    from ..application.sessions import automatic_title
    if session.get("title_locked"):
        return session["title"]
    stored = automatic_title(session).strip()
    title = stored or tr("新对话")
    cleaned = re.sub(
        r'["“]?([A-Za-z]:[\\/][^"”\s\n]+)["”]?',
        lambda m: PureWindowsPath(m[1].rstrip("\\/")).name or m[1],
        title,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return tr("新对话")
    if stored in DEFAULT_TITLES:
        return tr(cleaned)  # i18n: dynamic (DEFAULT_TITLES registers the placeholders)
    return cleaned


def _short_time(session):
    ts = str(session.get("updated_at") or session.get("created_at") or "")
    if len(ts) >= 16:
        return ts[5:10]
    return ""


class ProgressDelegate(QStyledItemDelegate):
    def _metrics(self, option):
        app_mgr = getattr(self.parent().window(), "appearance", None)
        if app_mgr is not None:
            scale = app_mgr.config.zoom / 100.0
            base_cfg = app_mgr.config.font_size
        else:
            scale = 1.0
            base_cfg = 13
        title_px = max(13, round((base_cfg + 1.0) * scale))
        sub_px = max(11, round((base_cfg - 1.0) * scale))
        head_px = max(11, round((base_cfg - 1.0) * scale))
        badge_px = max(10, round((base_cfg - 2.0) * scale))
        tf = option.font
        tf.setPixelSize(title_px)
        tf.setBold(True)
        sf = option.font
        sf.setPixelSize(sub_px)
        sf.setBold(False)
        hf = option.font
        hf.setPixelSize(head_px)
        hf.setBold(True)
        bf = option.font
        bf.setPixelSize(badge_px)
        bf.setBold(True)
        return tf, sf, hf, bf, scale

    def sizeHint(self, option, index):
        data = index.data(Qt.UserRole + 2)
        if not data:
            return super().sizeHint(option, index)
        _title, _summary, heading, _group_count, is_batch, _status, _time_str = data
        tf, sf, hf, _bf, scale = self._metrics(option)
        title_h = QFontMetrics(tf).height()
        sub_h = QFontMetrics(sf).height()
        head_h = QFontMetrics(hf).height()
        pad_v = round(14 * scale)
        gap = round(6 * scale)
        bar_extra = round(10 * scale) if is_batch > 1 else 0
        h = pad_v + title_h + gap + sub_h + bar_extra + 4
        if heading:
            h += head_h + round(12 * scale)
        return QSize(140, h)

    def paint(self, painter, option, index):
        data = index.data(Qt.UserRole + 2)
        if not data:
            return super().paint(painter, option, index)
        t = self.parent().window().appearance.tokens
        title, summary, heading, group_count, is_batch, status, time_str = data
        tf, sf, hf, bf, scale = self._metrics(option)
        tfm, sfm, hfm, bfm = QFontMetrics(tf), QFontMetrics(sf), QFontMetrics(hf), QFontMetrics(bf)
        title_h = tfm.height()
        sub_h = sfm.height()
        head_h = hfm.height()

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        r = option.rect.adjusted(2, 2, -2, -2)

        if heading:
            head_rect = QRect(r.left() + 6, r.top() + round(4 * scale), max(1, r.width() - 12), head_h + 2)
            painter.setFont(hf)
            painter.setPen(QColor(t["MUTED"]))
            painter.drawText(head_rect, Qt.AlignVCenter | Qt.AlignLeft, heading)
            if group_count:
                painter.drawText(head_rect, Qt.AlignVCenter | Qt.AlignRight, str(group_count))
            r.adjust(0, head_h + round(10 * scale), 0, 0)

        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)
        if selected:
            painter.setPen(QPen(QColor(t["GOLD_BORDER"]), 1))
            painter.setBrush(QColor(t["GOLD_SOFT"]))
            painter.drawRoundedRect(r.adjusted(0, 0, -1, -1), 8, 8)
        elif hovered:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(t["HOVER"]))
            painter.drawRoundedRect(r, 8, 8)

        # Row 1: status dot + title + type badge
        pad_x = round(9 * scale)
        top_y = r.top() + round(7 * scale)
        dot_color = {
            "failed": t["RED"],
            "review": t["WAIT"],
            "completed": t["TEAL"],
            "running": t["BLUE"],
        }.get(status, t["HINT"])
        dot_size = max(7, round(7 * scale))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(dot_color))
        painter.drawEllipse(r.left() + pad_x, top_y + (title_h - dot_size) // 2, dot_size, dot_size)

        if is_batch > 1:
            badge_text = tr("批次 {count}", count=is_batch)
        else:
            badge_text = tr("单条") if is_batch == 1 else tr("草稿")
        badge_w = bfm.horizontalAdvance(badge_text) + round(11 * scale)
        badge_h = max(18, bfm.height() + round(4 * scale))
        badge_rect = QRect(
            r.right() - pad_x - badge_w,
            top_y + max(0, (title_h - badge_h) // 2),
            badge_w,
            badge_h,
        )
        if is_batch > 1:
            painter.setBrush(QColor(t["BLUE_BG"]))
            painter.setPen(QPen(QColor(t["BLUE_BORDER"]), 1))
            badge_fg = t["BLUE"]
        else:
            painter.setBrush(QColor(t["CARD"]))
            painter.setPen(QPen(QColor(t["LINE"]), 1))
            badge_fg = t["MUTED"]
        painter.drawRoundedRect(badge_rect, 4, 4)
        painter.setFont(bf)
        painter.setPen(QColor(badge_fg))
        painter.drawText(badge_rect, Qt.AlignCenter, badge_text)

        title_x = r.left() + pad_x + dot_size + round(7 * scale)
        title_w = max(20, badge_rect.left() - title_x - 6)
        painter.setFont(tf)
        painter.setPen(QColor(t["INK"]))
        painter.drawText(
            QRect(title_x, top_y, title_w, title_h + 1),
            Qt.AlignVCenter | Qt.AlignLeft,
            tfm.elidedText(title, Qt.ElideRight, title_w),
        )

        # Optional mini progress bar for batches
        y_cursor = top_y + title_h + round(5 * scale)
        values = index.data(Qt.UserRole + 1) or []
        bar_x = title_x
        bar_w = max(20, r.right() - pad_x - bar_x)
        if is_batch > 1 and sum(values) > 1:
            bar_h = max(4, round(4 * scale))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(t["CARD"]))
            painter.drawRoundedRect(QRect(bar_x, y_cursor, bar_w, bar_h), 2, 2)
            cx = float(bar_x)
            total = sum(values)
            for count, color in zip(values, (t["TEAL"], t["WAIT"], t["RED"], t["LINE_STRONG"])):
                if count <= 0:
                    continue
                span = bar_w * count / total
                w_px = max(2, round(cx + span) - round(cx) - 1)
                painter.setBrush(QColor(color))
                painter.drawRoundedRect(QRect(round(cx), y_cursor, w_px, bar_h), 2, 2)
                cx += span
            y_cursor += bar_h + round(5 * scale)

        # Row 2: summary + short date
        painter.setFont(sf)
        painter.setPen(QColor(t["MUTED"]))
        time_w = sfm.horizontalAdvance(time_str) + 6 if time_str else 0
        sum_w = max(20, r.right() - pad_x - bar_x - time_w)
        painter.drawText(
            QRect(bar_x, y_cursor, sum_w, sub_h + 1),
            Qt.AlignVCenter | Qt.AlignLeft,
            sfm.elidedText(summary, Qt.ElideRight, sum_w),
        )
        if time_str:
            painter.setPen(QColor(t["HINT"]))
            painter.drawText(
                QRect(r.right() - pad_x - time_w, y_cursor, time_w, sub_h + 1),
                Qt.AlignVCenter | Qt.AlignRight,
                time_str,
            )
        painter.restore()


class SessionSidebar(QFrame):
    def __init__(self, w):
        super().__init__()
        self.setObjectName("journalRail")
        self.setMinimumWidth(220)
        self.w = w
        bridge = install_i18n()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 8)
        v.setSpacing(8)

        new = QPushButton()
        new.setObjectName("newSessionBtn")
        bridge.bind_text(new, "＋ 新建对话")
        bridge.bind_text(new, "新建对话", prop="accessibleName")
        new.setCursor(Qt.PointingHandCursor)
        new.clicked.connect(w.new_session)
        v.addWidget(new)

        self.search = QLineEdit()
        bridge.bind_text(self.search, "按任务、被试或文件名搜索…", prop="placeholderText")
        v.addWidget(self.search)

        self.filter = QComboBox()
        # The code in itemData is the filter identity; update_rows() and the chips
        # compare that, never the visible label.
        bridge.bind_combo(self.filter, FILTERS)  # i18n: dynamic (FILTERS registers the labels)
        self.filter.hide()

        filter_wrap = QFrame()
        filter_wrap.setObjectName("filterBar")
        filters = QHBoxLayout(filter_wrap)
        filters.setContentsMargins(0, 0, 0, 8)
        filters.setSpacing(4)
        self.chips = []
        for i, (_code, name) in enumerate(FILTERS):
            b = QPushButton(tr(name))  # i18n: dynamic (FILTERS registers the labels)
            b.setObjectName("journalTab")
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setCursor(Qt.PointingHandCursor)
            filters.addWidget(b, 1)
            b.clicked.connect(
                lambda _, i=i: (self.filter.setCurrentIndex(i), self.update_rows())
            )
            self.chips.append(b)
        v.addWidget(filter_wrap)

        self.list = QListWidget()
        self.list.setObjectName("journalSessions")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.setMouseTracking(True)
        self.list.setItemDelegate(ProgressDelegate(self.list))
        v.addWidget(self.list, 1)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.manage)
        self.list.currentItemChanged.connect(self.choose)
        self.list.itemClicked.connect(self.choose)
        self.search.textChanged.connect(lambda *_: self.update_rows())
        self.filter.activated.connect(lambda *_: self.update_rows())

        self.drafts = QPushButton(tr("› 展开空草稿"))
        self.drafts.setObjectName("draftFoldBtn")
        self.drafts.setCheckable(True)
        self.drafts.setCursor(Qt.PointingHandCursor)
        self.drafts.toggled.connect(lambda *_: self.update_rows())
        v.addWidget(self.drafts)
        draft_tools = QHBoxLayout()
        draft_tools.setContentsMargins(0, 0, 0, 0)
        draft_tools.setSpacing(6)
        self.clean_drafts_btn = QPushButton()
        bridge.bind_text(self.clean_drafts_btn, "一键清理空白草稿")
        self.clean_drafts_btn.setObjectName("draftFoldBtn")
        self.clean_drafts_btn.setCursor(Qt.PointingHandCursor)
        self.clean_drafts_btn.clicked.connect(self.clean_blank_drafts)
        draft_tools.addWidget(self.clean_drafts_btn, 1)
        self.refresh_btn = QPushButton()
        bridge.bind_text(self.refresh_btn, "刷新")
        self.refresh_btn.setObjectName("draftFoldBtn")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        self.refresh_btn.clicked.connect(lambda *_: self.w.refresh())
        draft_tools.addWidget(self.refresh_btn)
        v.addLayout(draft_tools)
        self.archives = QPushButton()
        bridge.bind_text(self.archives, "已归档")
        self.archives.setObjectName("draftFoldBtn")
        self.archives.setCheckable(True)
        self.archives.toggled.connect(self.update_rows)
        v.addWidget(self.archives)
        # Counts, headings and chip labels are rebuilt from live rows, so a
        # language switch re-runs the whole refresh instead of binding each string.
        bridge.bind_refresh(self, self.update_rows)
        connect_appearance(self, w.appearance, self._on_appearance_changed)

    def clean_blank_drafts(self):
        store = self.w.workspace.sessions
        removed = 0
        kept_blank = None
        for s in list(store.list()):
            draft = s.get("draft") or {}
            is_blank = (
                not (s.get("runs") or [])
                and not (s.get("messages") or [])
                and not s.get("archived")
                and not s.get("pinned")
                and not s.get("title_locked")
                and not draft.get("input")
                and not draft.get("config")
            )
            if not is_blank:
                continue
            if kept_blank is None and s["session_id"] == self.w.cur_session:
                kept_blank = s["session_id"]
                continue
            store.delete(s["session_id"])
            removed += 1
        self.w.refresh()
        self.w.statusBar().showMessage(tr("已清理 {n} 个空白草稿", n=removed), 4000)

    def manage(self, pos):
        item = self.list.itemAt(pos)
        if not item:
            return
        sid = item.data(Qt.UserRole)
        if self.w._is_golden_session(sid):
            menu = QMenu(self)
            refresh_act = menu.addAction(tr("打开黄金示范首页"))
            rerun_act = menu.addAction(tr("用源数据重跑示范…"))
            action = menu.exec(self.list.viewport().mapToGlobal(pos))
            if action == refresh_act:
                self.w.select_golden_session()
            elif action == rerun_act:
                self.w.rebuild_golden_demo()
            return
        store = self.w.workspace.sessions
        session = store.get(sid)
        menu = QMenu(self)
        rename = menu.addAction(tr("重命名…"))
        pin = menu.addAction(tr("取消置顶") if session.get("pinned") else tr("置顶"))
        archive = menu.addAction(tr("恢复会话") if session.get("archived") else tr("归档"))
        action = menu.exec(self.list.viewport().mapToGlobal(pos))
        if action == rename:
            title, ok = QInputDialog.getText(
                self, tr("重命名会话"), tr("会话名称"), text=session["title"]
            )
            if not ok or not title.strip():
                return
            store.organize(sid, title=title)
        elif action == pin:
            store.organize(sid, pinned=not session.get("pinned"))
        elif action == archive:
            store.organize(sid, archived=not session.get("archived"))
            if sid==self.w.cur_session and not session.get("archived"):
                available=[s for s in store.list() if not s.get("archived")]
                self.w.cur_session=(available[0] if available else store.create())["session_id"]
                self.w.cur=None
        else:
            return
        self.w.refresh()

    def _on_appearance_changed(self):
        self.list.doItemsLayout()
        self.list.viewport().update()

    def choose(self, item, *_):
        if not item:
            return
        sid = item.data(Qt.UserRole)
        if not sid:
            return
        if self.w._is_golden_session(sid):
            self.w.select_golden_session()
            return
        self.w.select_normal_session(sid)

    def _filter_code(self) -> str:
        """Stable code of the active rail filter; the label is display only."""
        return self.filter.currentData() or "all"

    def update_rows(self):
        w = self.w
        rows = []
        empty = 0
        totals = [0, 0, 0, 0]
        if getattr(w, "golden_demo", None) and getattr(w, "golden_session_id", None) and not self.archives.isChecked():
            demo = w.golden_demo
            n_members = len(demo.get("members") or [])
            total_trials = sum(int(m.get("physical_trials", 0)) for m in demo.get("members") or [])
            g_title = tr("★ 黄金示范工程 · ERP CORE P3")
            g_raw = "ERP CORE P3"
            g_summary = tr("{n} 位被试 · {trials} 试次 · CC BY 4.0", n=n_members, trials=total_trials)
            g_flags = {"all": True, "batch": n_members > 1, "single": n_members <= 1, "error": False}
            totals = [a + int(g_flags[slot]) for a, (slot, _name) in zip(totals, FILTERS)]
            query = self.search.text().casefold()
            if g_flags[self._filter_code()] and (not query or query in (g_title + " " + g_raw + " " + g_summary).casefold()):
                rows.append((
                    -2,
                    w.golden_session_id,
                    g_title,
                    g_raw,
                    g_summary,
                    n_members,
                    Counter({"completed": n_members}),
                    "completed",
                    "P3",
                ))
        for s in w.sessions:
            if bool(s.get("archived")) != self.archives.isChecked():
                continue
            runs = s.get("runs", [])
            counts = Counter()
            for r in runs:
                try:
                    counts[w.store.load_job(r["job_id"])["state"]] += 1
                except FileNotFoundError:
                    counts["failed"] += 1
            draft = (
                not s.get('title_locked') and not s.get('pinned') and not self.archives.isChecked() and not runs
                and not s.get("messages")
                and s["title"] in DEFAULT_TITLES
                and s["session_id"] != w.cur_session
            )
            if draft:
                empty += 1
            if draft and not self.drafts.isChecked():
                continue
            title = s["title"] if s.get("title_locked") else short_title(s)
            raw_title = s.get("title") or title
            if self.search.text().casefold() not in (title + " " + raw_title).casefold():
                continue
            batches = Counter(
                r.get("trigger_message_id") for r in runs if r.get("trigger_message_id")
            )
            batch_size = max(batches.values(), default=0)
            recording_keys = {
                r.get("subject_id") or r.get("input_root") or r.get("forked_from") or r["job_id"]
                for r in runs
            }
            is_batch = len(recording_keys) if batch_size > 1 or len(runs) > 1 else int(bool(runs))
            flags = {
                "all": True,
                "batch": is_batch > 1,
                "single": is_batch == 1,
                "error": bool(counts["failed"]),
            }
            totals = [a + int(flags[slot]) for a, (slot, _name) in zip(totals, FILTERS)]
            if not flags[self._filter_code()]:
                continue
            summary = " · ".join(
                tr(template, n=counts[slot])  # i18n: dynamic (SUMMARY_PARTS registers the sources)
                for slot, template in SUMMARY_PARTS
                if counts[slot]
            )
            if not summary:
                summary = tr("单条记录") if runs else tr("尚未挂载数据")
            status = (
                "failed"
                if counts["failed"]
                else (
                    "review"
                    if counts["awaiting_review"]
                    else (
                        "running"
                        if counts["running"]
                        else ("completed" if counts["completed"] else "idle")
                    )
                )
            )
            rows.append(
                (
                    -1 if s.get('pinned') else (0 if is_batch > 1 else (2 if draft else 1)),
                    s["session_id"],
                    title,
                    raw_title,
                    summary,
                    is_batch,
                    counts,
                    status,
                    _short_time(s),
                )
            )

        active = self._filter_code()
        for i, b in enumerate(self.chips):
            code, source = FILTERS[i]
            label = tr(source)  # i18n: dynamic (FILTERS registers the labels)
            b.setChecked(active == code)
            b.setText(f"{label} {totals[i]}" if totals[i] else label)
            b.setToolTip(tr("{label} · {n} 个会话", label=label, n=totals[i]))

        self.drafts.setVisible(bool(empty))
        template = DRAFT_COLLAPSE if self.drafts.isChecked() else DRAFT_EXPAND
        self.drafts.setText(tr(template, n=empty))  # i18n: dynamic (DRAFT_* register the templates)

        rows.sort(key=lambda x: x[0])
        group_counts = Counter(r[0] for r in rows)
        lst = self.list
        pos = lst.verticalScrollBar().value()
        lst.blockSignals(True)
        if [lst.item(i).data(Qt.UserRole) for i in range(lst.count())] != [
            r[1] for r in rows
        ]:
            lst.clear()
            for _, sid, *_ in rows:
                it = QListWidgetItem()
                it.setData(Qt.UserRole, sid)
                lst.addItem(it)

        for i, (group, sid, title, raw_title, summary, is_batch, counts, status, time_str) in enumerate(rows):
            it = lst.item(i)
            it.setText(title)
            it.setToolTip(f"{raw_title}\n{summary}")
            heading = ""
            if i == 0 or rows[i - 1][0] != group:
                heading = tr(GROUP_LABELS[group])  # i18n: dynamic (GROUP_LABELS registers the headings)
            it.setData(
                Qt.UserRole + 2,
                (title, summary, heading, group_counts[group] if heading else 0, is_batch, status, time_str),
            )
            vals = [counts[k] for k in ("completed", "awaiting_review", "failed")]
            total_runs = max(is_batch, sum(vals))
            it.setData(Qt.UserRole + 1, vals + [max(0, total_runs - sum(vals))])
            if sid == w.cur_session:
                lst.setCurrentItem(it)
        lst.blockSignals(False)
        lst.verticalScrollBar().setValue(pos)
