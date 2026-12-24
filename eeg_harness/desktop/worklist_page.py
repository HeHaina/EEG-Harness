# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter
from pathlib import Path
import sys
from PySide6.QtCore import Qt, QProcess, QThread, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QLineEdit,
    QLabel,
    QDialog,
    QDialogButtonBox,
    QComboBox,
    QFileDialog,
    QMessageBox,
    QInputDialog,
    QScrollArea,
    QButtonGroup,
    QFrame,
    QHeaderView,
    QMenu,
    QStackedWidget,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QStyle,
    QApplication,
)
from ..i18n import N_, tr
from ..application.worklist import Worklist
from ..intake.profiler import MIN_RECORDING_SECONDS
from ..application import batch_route as br
from PySide6.QtGui import QColor, QPainter
from PySide6.QtCore import QRect
from .i18n_qt import install as install_i18n
from .workbench_drop import DropWorkbench, record_paths


#: Chip code -> source label, in display order. Codes are internal and never shown.
TRAIT_LABELS = {
    "all": N_("全部"),
    "review": N_("待复核"),
    "todo": N_("待处理"),
    "flagged": N_("有异常"),
    "signed": N_("已签发"),
}


def modalities(row):
    return [
        m.strip().upper()
        for m in re.split(r"[/,;，；+|]", row.get("modalities") or "")
        if m.strip()
    ]


def _short_recording(row):
    duration = row.get("header_duration_s")
    return duration is not None and duration < MIN_RECORDING_SECONDS - 1e-6


def row_traits(row, state):
    """Internal trait codes for one ledger row.

    The row's ``qc``/``review`` values are persisted data, so they stay in
    whatever language they were written in; only the returned codes are ASCII.
    """
    qc = row.get("qc") or ""
    review = row.get("review")
    result = {"all"}
    if _short_recording(row) or row.get("source_missing") or state == "failed" or qc not in {
        "",
        "正常",
        "未见初筛异常",
        "完成",
        "已停止",
        "未核对",
        "待复核",
        "通过",
    }:
        result.add("flagged")
    if (
        state == "awaiting_review"
        or row.get("source_group")
        or qc in {"待复核", "未核对"}
        or review == "已初审"
        or (row.get("report_path") and review == "草稿")
    ):
        result.add("review")
    if state == "created" or (
        not row.get("job_id") and qc not in {"完成", "已停止"} and review != "终审签发"
    ):
        result.add("todo")
    if review == "终审签发":
        result.add("signed")
    return result


class TagDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        data = index.data(Qt.UserRole + 1)
        if not data:
            return super().paint(painter, option, index)
        from .appearance import ensure_manager

        tone, tags = data
        tokens = ensure_manager().tokens
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.widget.style().drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        painter.setClipRect(opt.rect)
        painter.setRenderHint(QPainter.Antialiasing)
        x = opt.rect.left() + 5
        h = opt.fontMetrics.height() + 6
        for tag in tags:
            remaining = opt.rect.right() - x - 3
            if remaining < 17:
                break
            w = min(remaining, opt.fontMetrics.horizontalAdvance(tag) + 14)
            rect = QRect(x, opt.rect.center().y() - h // 2, w, h)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(tokens[tone + "_BG"]))
            painter.drawRoundedRect(rect, h / 2, h / 2)
            painter.setPen(QColor(tokens[tone]))
            painter.drawText(
                rect,
                Qt.AlignCenter,
                opt.fontMetrics.elidedText(tag, Qt.ElideRight, w - 10),
            )
            x += w + 4
        painter.restore()

    def sizeHint(self, opt, index):
        size = super().sizeHint(opt, index)
        if index.data(Qt.UserRole + 1):
            size.setWidth(size.width() + 18)
        return size


class ProfileWorker(QThread):
    ready = Signal(object, object)
    failed = Signal(str)

    def __init__(self, paths, parent):
        super().__init__(parent)
        self.paths = paths

    def run(self):
        try:
            self.ready.emit(*br.draft(self.paths))
        except Exception as exc:
            self.failed.emit(str(exc))


class WorklistPage(DropWorkbench):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.root = host.store.root
        self.model = Worklist(self.root)
        self.proc = QProcess(self)
        self.proc.finished.connect(self.finished)
        self.worker = None
        v = QVBoxLayout(self)
        self.setAcceptDrops(True)
        self.filesDropped.connect(
            lambda paths: self.safe(lambda: self.register_paths(paths))
        )
        self.rows = []
        self.job_states = {}
        self.filter_name = "all"
        bridge = install_i18n()
        self.header = QWidget()
        head = QHBoxLayout(self.header)
        head.setContentsMargins(0, 0, 0, 0)

        def menu_button(label, entries, style=""):
            btn = QPushButton()
            btn.setObjectName(style)
            bridge.bind_text(btn, label)  # i18n: dynamic (N_ table)
            menu = QMenu(btn)
            for name, fn in entries:
                action = menu.addAction(name, lambda checked=False, fn=fn: self.safe(fn))
                bridge.bind_action(action, name)  # i18n: dynamic (N_ table)
            btn.setMenu(menu)
            head.addWidget(btn)
            return menu

        def add_action(menu, label, fn):
            action = menu.addAction(label, lambda checked=False, fn=fn: self.safe(fn))
            return bridge.bind_action(action, label)  # i18n: dynamic (N_ table)

        self.batch_menu = menu_button(
            N_("批次管理"),
            [
                (N_("暂停批次"), self.pause),
                (N_("继续冻结批次"), self.resume),
                (N_("清理批次暂存"), self.clean),
            ],
        )
        maintenance = menu_button("⋯", [(N_("重建索引"), self.rebuild)], "ghost")
        bridge.bind_text(maintenance.parent(), "数据库维护", prop="accessibleName")
        imports = menu_button(N_("＋ 登记 / 导入"), [], "primary")
        eeg_title = N_("登记 EEG 文件 / 目录")
        eeg = imports.addMenu(eeg_title)
        bridge.bind_action(eeg.menuAction(), eeg_title)  # i18n: dynamic (N_ table)
        add_action(eeg, N_("选择文件…"), self.add)
        add_action(eeg, N_("选择目录…"), self.add_directory)
        add_action(imports, N_("导入被试 / 量表"), self.import_rows)
        add_action(imports, N_("目录批量分流"), self.directory)
        add_action(maintenance, N_("将所选记录标为来源待核"), lambda: self.review_sources(False))
        add_action(maintenance, N_("解除所选组的来源待核"), lambda: self.review_sources(True))

        filters = QHBoxLayout()
        v.addLayout(filters)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        bridge.bind_text(
            self.search, "搜索假名、记录、组别或范式", prop="placeholderText"
        )
        self.search.setMaximumWidth(380)
        filters.addWidget(self.search, 1)
        self.facets = QHBoxLayout()
        filters.addLayout(self.facets)
        self.compact_line = QHBoxLayout()
        v.addLayout(self.compact_line)
        self.chip_group = QButtonGroup(self)
        self.chips = {}
        for code, label in TRAIT_LABELS.items():
            btn = QPushButton(label)
            btn.setObjectName("queueChip")
            btn.setCheckable(True)
            self.chips[code] = btn
            self.chip_group.addButton(btn)
            self.facets.addWidget(btn)
            btn.clicked.connect(lambda checked=False, k=code: self.set_filter(k))
        self.chips["all"].setChecked(True)
        self.scope = QComboBox()
        bridge.bind_text(self.scope, "筛选组别或范式", prop="accessibleName")
        self.facets.addWidget(self.scope)
        filters.addStretch()
        self.search.textChanged.connect(self.render)
        self.scope.currentIndexChanged.connect(self.render)
        self.banner = QFrame()
        bb = QHBoxLayout(self.banner)
        bb.setContentsMargins(8, 2, 8, 2)
        self.batch_label = QLabel()
        bb.addWidget(self.batch_label, 1)
        self.batch_toggle = QPushButton()
        bb.addWidget(self.batch_toggle)
        self.batch_toggle.clicked.connect(lambda: self.safe(self.toggle_batch))
        v.addWidget(self.banner)
        self.context_bar = QFrame()
        self.context_bar.setObjectName("worklistSelection")
        line = QHBoxLayout(self.context_bar)
        line.setContentsMargins(8, 3, 8, 3)
        self.selection_label = QLabel()
        line.addWidget(self.selection_label)
        self.actions = {}
        for code, label, fn in (
            ("study", N_("送入研究"), self.study),
            ("route", N_("所选记录分流"), self.route),
            ("workbench", N_("送入工作台"), self.to_workbench),
            ("chat", N_("送入对话"), self.to_chat),
            ("bind_report", N_("绑定报告"), self.bind),
            ("sign", N_("审签"), self.sign),
        ):
            btn = QPushButton()
            bridge.bind_text(btn, label)  # i18n: dynamic (N_ table)
            self.actions[code] = btn
            btn.clicked.connect(lambda checked=False, fn=fn: self.safe(fn))
            line.addWidget(btn)
        line.addStretch()
        v.addWidget(self.context_bar)
        self.table = QTableWidget(0, 8)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemChanged.connect(self.selection_changed)
        self.table.setItemDelegate(TagDelegate(self.table))
        v.addWidget(self.table, 1)
        self.table.cellDoubleClicked.connect(
            lambda i, _: self.safe(
                lambda: host.open_path_viewer(
                    self.model.get(self.table.item(i, 0).data(Qt.UserRole))["path"],
                    embed=True,
                    standalone=True,
                )
            )
        )
        # The empty and filtered states share the table header and its live column widths.
        self.empty = QStackedWidget(self.table.viewport())
        overlay = QVBoxLayout(self.table.viewport())
        overlay.addWidget(self.empty)
        for filtered in (False, True):
            page = QWidget()
            center = QVBoxLayout(page)
            center.setAlignment(Qt.AlignCenter)
            card = QFrame()
            card.setObjectName("dropCanvas")
            form = QVBoxLayout(card)
            form.setContentsMargins(32, 24, 32, 24)
            form.setSpacing(12)
            for msg, style in (
                [
                    (N_("没有符合筛选条件的记录"), "title"),
                    (N_("可清除搜索词及筛选条件，返回全部记录。"), "hint"),
                ]
                if filtered
                else [
                    (N_("还没有登记脑电记录"), "title"),
                    (N_("将 EEG 文件或目录拖到这里，或导入被试与量表。"), "hint"),
                ]
            ):
                label = QLabel()
                label.setObjectName(style)
                label.setAlignment(Qt.AlignCenter)
                bridge.bind_text(label, msg)  # i18n: dynamic (N_ table)
                form.addWidget(label)
            shortcuts = QHBoxLayout()
            form.addLayout(shortcuts)
            for name, fn in (
                [(N_("清除筛选"), self.reset_filters)]
                if filtered
                else [(N_("登记 EEG"), self.add), (N_("导入被试 / 量表"), self.import_rows)]
            ):
                btn = QPushButton()
                btn.clicked.connect(lambda checked=False, fn=fn: self.safe(fn))
                bridge.bind_text(btn, name)  # i18n: dynamic (N_ table)
                shortcuts.addWidget(btn)
            center.addWidget(card)
            self.empty.addWidget(page)
        self.status = QLabel()
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        self.proc.stateChanged.connect(self.sync_batch)
        self.proc.errorOccurred.connect(
            lambda _: self.status.setText(self.proc.errorString())
        )
        bridge.bind_refresh(self, self._relabel)
        self.refresh()

    def safe(self, fn):
        try:
            fn()
        except Exception as exc:
            self.status.setText(str(exc))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "facets"):
            return
        line = self.layout().itemAt(0).layout()
        narrow = self.width() < self.facets.sizeHint().width() + 360
        target = self.compact_line if narrow else line
        if target.indexOf(self.facets) < 0:
            (line if narrow else self.compact_line).removeItem(self.facets)
            target.insertLayout(0 if narrow else 1, self.facets)

    def _chip_labels(self):
        """Translated chip labels, keyed by the internal trait code."""
        return {code: tr(source) for code, source in TRAIT_LABELS.items()}  # i18n: dynamic (N_ table)

    def _relabel(self):
        """Re-apply translated text after a language switch."""
        self.render()
        self._fill_scope()
        self.sync_batch()

    def _fill_scope(self):
        selected = self.scope.currentData()
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem(tr("组别 / 范式"), None)
        for key, title in (("group", tr("组别")), ("paradigm", tr("范式"))):
            for val in sorted({r[key] for r in self.rows if r.get(key)}):
                self.scope.addItem(title + " · " + val, [key, val])
        self.scope.setCurrentIndex(max(0, self.scope.findData(selected)))
        self.scope.blockSignals(False)

    def refresh(self, *_):
        from ..core.identity import pending_sources, source_key
        self.rows = self.model.rows()
        pending = pending_sources(self.root)
        for row in self.rows:
            row["source_missing"] = bool(row.get("path")) and not Path(row["path"]).exists()
            if pending and row.get("path") and (group := pending.get(source_key(row["path"]))):
                row["source_group"] = group[:8]
        states = {}
        for r in self.rows:
            jid = r.get("job_id")
            if jid and jid not in states and self.host.store.exists(jid):
                states[jid] = self.host.store.load_job(jid)["state"]
        self.job_states = states
        self._fill_scope()
        self.render()
        self.sync_batch()

    def set_filter(self, k):
        self.filter_name = k
        self.render()

    def reset_filters(self):
        self.filter_name = "all"
        self.chips["all"].setChecked(True)
        self.search.clear()
        self.scope.setCurrentIndex(0)
        self.render()

    def render(self, *_):
        checked = {
            self.table.item(i, 0).data(Qt.UserRole)
            for i in range(self.table.rowCount())
            if self.table.item(i, 0).checkState() == Qt.Checked
        }
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        words = self.search.text().casefold().split()
        scope = self.scope.currentData()
        available = {}
        filenames = Counter(Path(r["path"]).name.casefold() for r in self.rows if r.get("path") and not r.get("pseudo_id"))
        for r in self.rows:
            available.setdefault(r.get("pseudo_id") or r["record_id"], set()).update(
                modalities(r)
            )
        modes = sorted(set().union(*available.values()))
        counts = dict.fromkeys(self.chips, 0)
        self.table.setColumnCount(8 + len(modes))
        self.table.setHorizontalHeaderLabels(
            [
                tr("选择 / 假名"),
                tr("组别"),
                tr("范式"),
                tr("本记录模态"),
                "QC",
                tr("审签"),
                tr("执行"),
                tr("量表"),
                *[tr("被试 · {modality}", modality=m) for m in modes],
            ]
        )
        hdr = self.table.horizontalHeader()
        for j in range(self.table.columnCount()):
            hdr.setSectionResizeMode(
                j,
                (
                    QHeaderView.Stretch
                    if j in (0, 3, 6, 7)
                    else QHeaderView.ResizeToContents
                ),
            )
        for r in self.rows:
            present = available[r.get("pseudo_id") or r["record_id"]]
            traits = row_traits(r, self.job_states.get(r.get("job_id"), ""))
            scores = [
                f"{k}:{val:g}" if isinstance(val, (float, int)) else f"{k}:{val}"
                for k, val in (r.get("scores") or {}).items()
            ]
            filename = Path(r.get("path") or "").name
            label = r.get("pseudo_id") or filename or r["record_id"]
            if not r.get("pseudo_id") and filenames[filename.casefold()] > 1:
                label = f"{filename} · {r['record_id'][-8:]}"
            if r.get("source_missing"):
                label = f'{label} · {tr("输入路径不存在")}'
            qc = tr("来源待核 · {group}", group=r["source_group"]) if r.get("source_group") else r.get("qc")
            if _short_recording(r):
                warning = tr("记录过短 · {duration} s", duration=f"{r['header_duration_s']:g}")
                qc = warning if qc in (None, "", "未核对") else f"{qc} · {warning}"
            vals = [
                label,
                r.get("group"),
                r.get("paradigm"),
                " / ".join(modalities(r)),
                qc,
                r.get("review"),
                r.get("job_id"),
                "  ".join(scores),
            ]
            if scope and r.get(scope[0]) != scope[1]:
                continue
            searchable = " ".join(
                [*(str(x or "") for x in vals), filename, r["record_id"], *present]
            ).casefold()
            if not all(w in searchable for w in words):
                continue
            for k in traits:
                counts[k] += 1
            if self.filter_name not in traits:
                continue
            i = self.table.rowCount()
            self.table.insertRow(i)
            for j, value in enumerate(
                [*vals, *["✓" if m in present else "—" for m in modes]]
            ):
                item = QTableWidgetItem(str(value or "—"))
                self.table.setItem(i, j, item)
                item.setToolTip(item.text())
                if j == 0:
                    item.setData(Qt.UserRole, r["record_id"])
                    item.setCheckState(
                        Qt.Checked if r["record_id"] in checked else Qt.Unchecked
                    )
                    item.setToolTip(f"{filename} · {r['record_id']}")
                elif j in (3, 4, 5, 7) and value:
                    tone = (
                        (
                            "RED"
                            if "flagged" in traits
                            else "WAIT" if value in ("未核对", "待复核") else "TEAL"
                        )
                        if j == 4
                        else (
                            ("TEAL" if value == "终审签发" else "WAIT")
                            if j == 5
                            else "BLUE"
                        )
                    )
                    item.setData(
                        Qt.UserRole + 1,
                        [
                            tone,
                            (
                                modalities(r)
                                if j == 3
                                else scores if j == 7 else ["● " + str(value)]
                            ),
                        ],
                    )
        self.table.blockSignals(False)
        labels = self._chip_labels()
        for k, n in counts.items():
            self.chips[k].setText(f"{labels[k]} {n}")
        self.empty.setCurrentIndex(int(bool(self.rows)))
        self.empty.setVisible(self.table.rowCount() == 0)
        self.selection_changed()
        if hasattr(self.host, "db_count"):
            self.host.db_count.setText(tr("共 {n} 条记录", n=len(self.rows)))

    def selection_changed(self, *_):
        ids = [
            self.table.item(i, 0).data(Qt.UserRole)
            for i in range(self.table.rowCount())
            if self.table.item(i, 0).checkState() == Qt.Checked
        ]
        self.context_bar.setVisible(bool(ids))
        self.selection_label.setText(tr("已选 {n} 条", n=len(ids)))
        one = next(
            (r for r in self.rows if len(ids) == 1 and r["record_id"] == ids[0]), {}
        )
        self.actions["bind_report"].setEnabled(bool(one))
        self.actions["sign"].setEnabled(
            bool(one.get("report_path")) and one.get("review") != "终审签发"
        )
        self.actions["study"].setEnabled(
            any(r.get("job_id") and r["record_id"] in ids for r in self.rows)
        )

    def sync_batch(self, *_):
        running = self.proc.state() != QProcess.NotRunning
        folder = (
            getattr(self, "folder", None)
            if running
            else next(
                (
                    p.parent
                    for p in sorted((self.root / "_batches").glob("*/paused"))
                    if (p.parent / "route.json").is_file()
                ),
                None,
            )
        )
        pending = bool(folder and (not running or (folder / "pause").exists()))
        self.paused_folder = folder if pending else None
        self.banner.setVisible(bool(folder))
        self.batch_menu.actions()[0].setEnabled(running and not pending)
        self.batch_menu.actions()[1].setEnabled(not running)
        if running and pending:
            state = tr("正在暂停")
        elif running:
            state = tr("批次运行中")
        else:
            state = tr("批次已暂停")
        self.batch_label.setText(state + " · " + (folder.name if folder else ""))
        self.batch_toggle.setText(tr("暂停") if running else tr("继续"))
        self.batch_toggle.setEnabled(not (running and pending))

    def toggle_batch(self):
        if self.proc.state() != QProcess.NotRunning:
            self.pause()
        elif self.paused_folder:
            self.launch(self.paused_folder)

    def selected(self):
        rows = [
            self.model.get(self.table.item(i, 0).data(Qt.UserRole))
            for i in range(self.table.rowCount())
            if self.table.item(i, 0).checkState() == Qt.Checked
        ]
        if not rows:
            raise ValueError(tr("请先勾选台账记录"))
        return rows

    def add(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("选择原始记录"))
        if paths:
            self.register_paths(paths)

    def add_directory(self):
        path = QFileDialog.getExistingDirectory(self, tr("登记目录内的 EEG 记录"))
        if path:
            self.register_paths([path])

    def register_paths(self, paths):
        from ..io.registry import detect_format

        signals = [p for p in record_paths(paths) if detect_format(p) != "unknown"]
        if not signals:
            raise ValueError(tr("未找到支持的 EEG 记录。量表请使用「导入被试 / 量表」。"))
        known = {r.get("path") for r in self.model.rows()}
        for p in signals:
            if p not in known:
                from ..io.bids import record_metadata
                bids=record_metadata(p)
                self.model.register(p, subject=bids.get("sub",""), **({"visit_id":bids.get("ses",""),"paradigm":bids.get("task",""),"bids":bids} if bids else {}))
        self.status.setText(
            tr(
                "新增 {n} 条 · 已登记 {m} 条",
                n=sum(p not in known for p in signals),
                m=sum(p in known for p in signals),
            )
        )
        self.refresh()

    def import_rows(self):
        p, _ = QFileDialog.getOpenFileName(
            self,
            tr("导入（首次登记需 path、subject_id；量表列用 score:名称）"),
            "",
            tr("数据表 (*.csv *.xlsx)"),
        )
        if p:
            self.status.setText(tr("已合并 {n} 条", n=self.model.import_table(p)))
            self.refresh()

    def rebuild(self):
        self.model.rebuild()
        self.refresh()

    def review_sources(self, resolve):
        rows = self.selected()
        if resolve and QMessageBox.question(
            self, tr("核实来源"), tr("已核实所选记录的来源，解除这组记录的待核状态？"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self.model.review_sources([r["path"] for r in rows], resolve=resolve)
        self.refresh()

    def _selected_paths(self):
        paths = [row["path"] for row in self.selected()]
        for path in paths:
            if not Path(path).exists():
                self.refresh()
                raise ValueError(tr("输入路径不存在：{root}", root=path))
        return paths

    def to_workbench(self):
        self.host._drop_records(self._selected_paths())

    def to_chat(self):
        paths = self._selected_paths()
        h = self.host
        sid = h._ensure_session()
        h.workspace.sessions.update_draft(
            sid, input=paths[0], worklist_paths=paths if len(paths) > 1 else []
        )
        h.select_view("chat")
        h.chat_input.setPlainText(tr("批量分流") if len(paths) > 1 else "")
        h.chat_input.setProperty("worklistRoutePending", len(paths) > 1)
        h.chat_input.setFocus()

    def study(self):
        from .study_dialog import StudyDialog

        rows = {r.get("job_id"): r for r in self.selected() if r.get("job_id")}
        d = StudyDialog(self.host)
        found = 0
        for i in range(d.members.rowCount()):
            jid = d.members.item(i, 0).text()
            r = rows.get(jid)
            d.members.item(i, 0).setCheckState(Qt.Checked if r else Qt.Unchecked)
            if not r:
                continue
            found += 1
            if r.get("pseudo_id"):
                d.members.item(i, 2).setText(r["pseudo_id"])
            if r.get("group"):
                d.members.item(i, 4).setText(r["group"])
            d.candidates[jid]["covariates"] = {
                **d.candidates[jid].get("covariates", {}),
                **{k: str(v) for k, v in r.get("scores", {}).items()},
            }
        if not found:
            raise ValueError(tr("所选记录尚无可进入 Study 的分段执行"))
        d.exec()

    def directory(self):
        from .workbench_drop import record_paths

        p = QFileDialog.getExistingDirectory(self, tr("选择混合数据目录"))
        if p:
            self.start_draft(record_paths([p]))

    def route(self):
        self.start_draft(self._selected_paths())

    def start_draft(self, paths):
        if self.worker and self.worker.isRunning():
            raise ValueError(tr("正在体检"))
        self.status.setText(tr("正在体检 {n} 条记录…", n=len(paths)))
        self.worker = ProfileWorker(paths, self)
        self.worker.ready.connect(lambda c, i: self.safe(lambda: self.review(c, i)))
        self.worker.failed.connect(self.status.setText)
        self.worker.start()

    def review(self, clusters, issues):
        d = QDialog(self)
        d.setWindowTitle(tr("分簇路由 · 确认后冻结并排队"))
        outer = QVBoxLayout(d)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        d.resize(760, 480)
        v = QVBoxLayout(content)
        boxes = {}
        bands = {}
        maps = {}
        for c in clusters:
            s = br.summary(c)
            line = QHBoxLayout()
            v.addLayout(line)
            peak = (
                max(
                    64 * 1024**2 + 80 * p["n_channels"] * p["n_samples"]
                    for p in c.profiles
                )
                / 1024**2
            )
            label = QLabel(
                tr(
                    "{format} · {channels} 导 · {sfreq} Hz · {count} 条 · 约 {peak} MiB / 条",
                    format=s["format"],
                    channels=s["channels"],
                    sfreq=f"{s['sfreq']:g}",
                    count=s["count"],
                    peak=f"{peak:.0f}",
                )
            )
            label.setToolTip("\n".join(Path(p).name for p in c.members))
            line.addWidget(label)
            box = QComboBox()
            box.addItems(["skip", *br.TEMPLATES])
            line.addWidget(box)
            boxes[c.cluster_id] = box
            b = QLineEdit()
            b.setPlaceholderText(tr("低,高 Hz"))
            line.addWidget(b)
            bands[c.cluster_id] = b
            box.currentTextChanged.connect(
                lambda key, b=b: b.setText(
                    ",".join(
                        map(str, br.TEMPLATES[key]["processing"]["filter"].values())
                    )
                    if key in br.TEMPLATES
                    else ""
                )
            )
            mapping = QLineEdit()
            mapping.setPlaceholderText(tr("条件=码1,码2；另一条件=码3"))
            mapping.setToolTip(
                tr("连续事件可写为 提示>动作，锁时至最后一个事件；须与记录中的码序一致。")
            )
            maps[c.cluster_id] = mapping
            v.addWidget(mapping)
            box.currentTextChanged.connect(
                lambda key, w=mapping: w.setText(
                    "; ".join(
                        f"{k}={','.join(map(str,codes))}"
                        for k, codes in br.TEMPLATES.get(key, {})
                        .get("epoching", {})
                        .get("event_map", {})
                        .items()
                    )
                )
            )
            v.addWidget(
                QLabel(
                    tr("可用事件：")
                    + ", ".join(
                        map(
                            str,
                            c.profiles[0]["event_signature"].get(
                                c.candidate_rule["event_source"], []
                            ),
                        )
                    )[:320]
                )
            )
        v.addWidget(
            QLabel(
                (tr("隔离：") + "；".join(Path(i["path"]).name for i in issues))
                if issues
                else tr("无读取异常")
            )
        )
        hint = QLabel(
            tr("鼠标悬停查看簇成员；skip 表示排除。一次仅推进一条，科学复核门保留。")
        )
        v.addWidget(hint)
        suggest = QPushButton(tr("用已配置模型建议（仅发送分簇摘要）"))
        v.addWidget(suggest)

        def propose():
            try:
                for k, t in br.suggest(clusters).items():
                    boxes[k].setCurrentText(t)
            except Exception as exc:
                hint.setText(str(exc))

        suggest.clicked.connect(propose)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        outer.addWidget(bb)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        if d.exec():
            overrides = {}
            for k, b in bands.items():
                if boxes[k].currentText() != "skip":
                    lo, hi = map(float, b.text().replace("，", ",").split(","))
                    overrides[k] = dict(l_freq=lo, h_freq=hi)
            event_maps = {}
            for k, field in maps.items():
                if boxes[k].currentText() in ("skip", "resting_v1"):
                    continue
                mapping = {}
                for pair in field.text().replace("；", ";").split(";"):
                    label, codes = pair.split("=", 1)
                    if not label.strip() or label.strip() in mapping:
                        raise ValueError(tr("条件名为空或重复"))
                    mapping[label.strip()] = [
                        x.strip() for x in codes.replace("，", ",").split(",")
                    ]
                event_maps[k] = mapping
            self.launch(
                br.freeze(
                    self.root,
                    clusters,
                    {k: b.currentText() for k, b in boxes.items()},
                    issues,
                    self.host._ensure_session(),
                    overrides,
                    event_maps,
                )
            )

    def launch(self, d):
        if self.proc.state() != QProcess.NotRunning:
            raise ValueError(tr("已有批次执行中"))
        self.folder = d
        (d / "pause").unlink(missing_ok=True)
        self.proc.setProgram(sys.executable)
        self.proc.setArguments(
            ["-m", "eeg_harness.application.batch_route", str(self.root), str(d)]
        )
        self.proc.start()
        self.status.setText(tr("串行执行 · {name}", name=d.name))

    def pause(self):
        if self.proc.state() != QProcess.NotRunning:
            (self.folder / "pause").touch()
            self.sync_batch()
            self.status.setText(tr("当前记录结束或到复核门后暂停"))

    def clean(self):
        from ..application.batch_cache import clean

        self.status.setText(
            tr("已清理批次临时内存映射 {size} MiB", size=f"{clean(self.root)/1024**2:.1f}")
        )

    def resume(self):
        p, _ = QFileDialog.getOpenFileName(
            self,
            tr("继续已冻结路由"),
            str(self.root / "_batches"),
            tr("冻结路由 (route.json)"),
        )
        if p:
            self.launch(Path(p).parent)

    def finished(self, code, *_):
        self.refresh()
        self.host.refresh()
        self.status.setText(
            str(self.folder / "qc.csv")
            if code == 0
            else bytes(self.proc.readAllStandardError()).decode(errors="replace")[-500:]
        )

    def bind(self):
        (r,) = self.selected()
        p, _ = QFileDialog.getOpenFileName(
            self, tr("绑定待审报告"), "", tr("报告 (*.docx *.pdf)")
        )
        if p:
            self.model.put(
                {**r, "report_path": p, "review": "草稿", "signatures": []},
                r["version"],
            )
            self.refresh()

    def sign(self):
        from ..core.objects import sha256_file

        (r,) = self.selected()
        if not r.get("report_path"):
            raise ValueError(tr("请先绑定待审报告"))
        # ``role`` is the stored stage code; only the dialog title is translated.
        if r["review"] == "草稿":
            role, title = "初审", tr("初审")
        else:
            role, title = "终审", tr("终审")
        actor, ok = QInputDialog.getText(self, title, tr("核对报告后填写责任人"))
        if ok:
            self.model.sign(
                r["record_id"], r["version"], actor, role, sha256_file(r["report_path"])
            )
            self.refresh()
