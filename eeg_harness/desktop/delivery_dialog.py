# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Standalone top-level Delivery & Export Center dialog with unified basket & 6 equal-tier exporters."""
from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..application.delivery_basket import (
    BasketOwner,
    enabled_items,
    export_golden_tables,
    export_golden_vector_bundle,
    load_basket,
    move_basket_item,
    remove_basket_item,
    render_golden_item_figure,
    save_basket,
    toggle_basket_item,
)
from ..application.erp_core_demo import SUBJECTS, demo_path, demo_summary_metrics, demo_tier, export_demo
from ..core.objects import sha256_file
from ..core.store import atomic_write_json
from ..i18n import N_, tr
from .wave_detail import WaveDetail, resizable
from .appearance import connect_appearance
from .i18n_qt import install as install_i18n


class FigurePreview(QLabel):
    activated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original = QPixmap()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)

    def clear(self):
        self.original = QPixmap()
        super().clear()

    def show_image(self, pixmap):
        self.original = pixmap
        self._fit_image()

    def _fit_image(self):
        if not self.original.isNull():
            self.setPixmap(self.original.scaled(self.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and not self.original.isNull():
            self.activated.emit()
        else:
            super().mouseDoubleClickEvent(event)


class DeliveryCenterDialog(QDialog):
    """Unified Delivery & Export Center (top basket + 6 equal-tier export exits)."""

    def __init__(self, window, *, initial_tab: int = 0, parent=None):
        super().__init__(parent or window)
        resizable(self)
        self.window = window
        self._syncing = False
        self._golden_preview_dir = tempfile.TemporaryDirectory(prefix="eeh_golden_preview_")
        self._golden_preview_key = None
        self._bound_gate_state = None
        bridge = install_i18n()
        self.setWindowTitle(tr("交付与导出中心"))
        self.resize(1040, 760)
        self.setAttribute(Qt.WA_DeleteOnClose)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header Strip
        header = QHBoxLayout()
        self.owner_lbl = QLabel(objectName="cardTitle")
        header.addWidget(self.owner_lbl, 1)
        self.cap_chip = QLabel(objectName="chipWait")
        header.addWidget(self.cap_chip)
        self.polarity_btn = QPushButton()
        self.polarity_btn.setObjectName("ghost")
        self.polarity_btn.setCheckable(True)
        self.polarity_btn.setChecked(bool(getattr(window, "wb_polarity", None) and window.wb_polarity.isChecked()))
        self.polarity_btn.toggled.connect(self._toggle_polarity)
        header.addWidget(self.polarity_btn)
        close_btn = QPushButton(tr("关闭"))
        close_btn.setObjectName("ghost")
        close_btn.clicked.connect(self.accept)
        header.addWidget(close_btn)
        root.addLayout(header)

        # Dual-Scope Switcher: Cohort Deliverables vs Single-Record Export
        scope_bar = QHBoxLayout()
        scope_bar.setContentsMargins(0, 0, 0, 0)
        scope_bar.setSpacing(8)
        self.btn_scope_cohort = QPushButton(tr("当前队列交付"))
        self.btn_scope_cohort.setObjectName("phasePill")
        self.btn_scope_cohort.setCheckable(True)
        self.btn_scope_cohort.setCursor(Qt.PointingHandCursor)
        self.btn_scope_single = QPushButton(tr("单条记录导出"))
        self.btn_scope_single.setObjectName("phasePill")
        self.btn_scope_single.setCheckable(True)
        self.btn_scope_single.setCursor(Qt.PointingHandCursor)
        scope_bar.addWidget(self.btn_scope_cohort)
        scope_bar.addWidget(self.btn_scope_single)
        scope_bar.addStretch(1)
        root.addLayout(scope_bar)

        self.scope_stack = QStackedWidget()
        self._cohort_page = self._build_cohort_scope_page()
        self._single_page = QWidget()
        sp_lay = QVBoxLayout(self._single_page)
        sp_lay.setContentsMargins(0, 0, 0, 0)
        sp_lay.setSpacing(8)

        # Top Section (Single Record): Persistent Delivery Basket
        self.basket_frame = QFrame(objectName="resultCard")
        self.basket_layout = bf = QVBoxLayout(self.basket_frame)
        bf.setContentsMargins(10, 6, 10, 6)
        bf.setSpacing(6)
        bhead = QHBoxLayout()
        self.basket_heading = QLabel(objectName="sectionHead")
        self.basket_heading.setWordWrap(True)
        bhead.addWidget(self.basket_heading, 1)
        self.btn_up = QPushButton(tr("上移"))
        self.btn_down = QPushButton(tr("下移"))
        self.btn_remove = QPushButton(tr("移出"))
        self.btn_clear = QPushButton(tr("清空"))
        for btn, handler in (
            (self.btn_up, lambda: self._move(-1)),
            (self.btn_down, lambda: self._move(1)),
            (self.btn_remove, self._remove),
            (self.btn_clear, self._clear),
        ):
            btn.setObjectName("soft")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(handler)
            bhead.addWidget(btn)
        bf.addLayout(bhead)

        self.basket_list = QListWidget()
        self.basket_list.setMaximumHeight(124)
        self.basket_list.itemChanged.connect(self._on_item_checked)
        self.basket_list.currentRowChanged.connect(lambda *_: self._sync_basket_buttons())
        bf.addWidget(self.basket_list)
        sp_lay.addWidget(self.basket_frame)

        # Bottom Section (Single Record): 6 Equal-Tier Export Channels
        ch_bar = QHBoxLayout()
        ch_bar.setContentsMargins(0, 0, 0, 0)
        ch_bar.setSpacing(6)
        self.channel_buttons: list[QPushButton] = []
        self.export_stack = QStackedWidget()
        specs = (
            (tr("1 · Word 签核单"), self._build_word_tab()),
            (tr("2 · 高清矢量图包"), self._build_vector_tab()),
            (tr("3 · 统计表与汇总包"), self._build_tables_tab()),
            (tr("4 · eegh MNE 脚本与复现包"), self._build_repro_tab()),
            (tr("5 · 干净数据"), self._build_clean_tab()),
            (tr("6 · DL (X, y) 张量包"), self._build_dl_tab()),
        )
        for idx, (label, page) in enumerate(specs):
            btn = QPushButton(label)
            btn.setObjectName("phasePill")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Fixed)
            btn.setStyleSheet("padding: 5px 7px;")
            btn.clicked.connect(lambda _=False, i=idx: self.select_channel(i))
            self.channel_buttons.append(btn)
            ch_bar.addWidget(btn)
            self.export_stack.addWidget(page)
        sp_lay.addLayout(ch_bar)
        sp_lay.addWidget(self.export_stack, 1)

        self.scope_stack.addWidget(self._cohort_page)
        self.scope_stack.addWidget(self._single_page)
        root.addWidget(self.scope_stack, 1)

        self.btn_scope_cohort.clicked.connect(lambda: self.select_scope("cohort"))
        self.btn_scope_single.clicked.connect(lambda: self.select_scope("single"))

        # Bottom Status + Close / Sign-off Bar
        footer = QHBoxLayout()
        self.footer_note = QLabel(objectName="journalMeta")
        self.footer_note.setWordWrap(True)
        footer.addWidget(self.footer_note, 1)
        self.sign_btn = QPushButton(tr("签署确认"))
        self.sign_btn.setObjectName("primary")
        self.sign_btn.clicked.connect(lambda: self._decide_sign("accept"))
        self.reject_btn = QPushButton(tr("拒绝签署"))
        self.reject_btn.setObjectName("soft")
        self.reject_btn.clicked.connect(lambda: self._decide_sign("reject"))
        footer.addWidget(self.sign_btn)
        footer.addWidget(self.reject_btn)
        root.addLayout(footer)

        self.select_channel(initial_tab)
        sess_runs = self._session_run_ids()
        self.select_scope("cohort" if len(sess_runs) > 1 and initial_tab == 0 else "single")
        connect_appearance(self, window.appearance, self._apply_theme)
        bridge.bind_refresh(self, self.refresh)
        self.refresh()

    def _session_run_ids(self) -> list[str]:
        sid = getattr(self.window, "cur_session", None)
        if not sid or getattr(self.window, "_is_golden_session", lambda: False)():
            return []
        try:
            from ..application.cohort_state import get_adopted_job_ids
            adopted = get_adopted_job_ids(self.window.workspace, sid)
            if adopted:
                return adopted
            sess = self.window.workspace.sessions.get(sid)
            return [r["job_id"] for r in (sess.get("runs") or []) if r.get("job_id") and self.window.store.exists(r["job_id"])]
        except Exception:
            return []

    def select_scope(self, scope: str) -> None:
        is_cohort = scope == "cohort"
        self.scope_stack.setCurrentIndex(0 if is_cohort else 1)
        self.btn_scope_cohort.setChecked(is_cohort)
        self.btn_scope_single.setChecked(not is_cohort)
        if is_cohort:
            self._refresh_cohort_scope()

    def _build_cohort_scope_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)
        self._cohort_summary_lbl = QLabel()
        self._cohort_summary_lbl.setWordWrap(True)
        lay.addWidget(self._cohort_summary_lbl)

        btn_grid = QHBoxLayout()
        btn_grid.setSpacing(8)
        self._cohort_export_buttons: list[tuple[str, QPushButton]] = []
        for etype, caption in (
            ("mi_report", tr("导出队列 MI ERD/ERS 个人+群体图")),
            ("clean_raw", tr("导出全部干净 .fif")),
            ("tensor", tr("导出队列张量 (X, y, subjects)")),
            ("study_report", tr("导出双任务 ERP 图表与报告")),
        ):
            btn = QPushButton(caption)
            btn.setObjectName("soft")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, t=etype: self._run_cohort_export(t))
            btn_grid.addWidget(btn)
            self._cohort_export_buttons.append((etype, btn))
        btn_grid.addStretch(1)
        lay.addLayout(btn_grid)

        self._cohort_status_lbl = QLabel(objectName="journalMeta")
        self._cohort_status_lbl.setWordWrap(True)
        lay.addWidget(self._cohort_status_lbl)

        open_dir = QPushButton(tr("打开本队列交付文件夹"))
        open_dir.setObjectName("primary")
        open_dir.setCursor(Qt.PointingHandCursor)
        open_dir.clicked.connect(self._open_cohort_delivery_dir)
        lay.addWidget(open_dir, 0, Qt.AlignLeft)
        lay.addStretch(1)
        return page

    def _refresh_cohort_scope(self) -> None:
        runs = self._session_run_ids()
        sid = getattr(self.window, "cur_session", None)
        draft = (self.window.workspace.sessions.get(sid).get("draft") or {}) if sid else {}
        requested = set(draft.get("requested_deliverables") or [])
        goal = str(draft.get("analysis_goal") or "")
        completed = sum(1 for j in runs if self.window.store.load_job(j).get("state") == "completed")
        self.btn_scope_cohort.setText(tr("当前队列交付（{n} 条）", n=len(runs)) if runs else tr("当前队列交付"))
        self._cohort_summary_lbl.setText(
            tr("当前会话共 {total} 条记录（已完成 {done} 条）。下方仅突出显示与本次任务匹配的队列级交付项。", total=len(runs), done=completed)
        )
        for etype, btn in self._cohort_export_buttons:
            relevant = (
                (etype == "mi_report" and (goal == "motor_imagery" or "mi_erd_ers_figures" in requested or not requested))
                or (etype == "clean_raw" and ("clean_raw" in requested or not requested))
                or (etype == "tensor" and ("tensor" in requested or goal == "motor_imagery" or not requested))
                or (etype == "study_report" and (goal == "erp" or "word_report" in requested or "stats_table" in requested))
            )
            btn.setVisible(relevant)
            btn.setEnabled(bool(runs) and completed == len(runs))

    def _run_cohort_export(self, export_type: str) -> None:
        from argparse import Namespace
        from ..cli import cmd_export
        sid = getattr(self.window, "cur_session", None)
        runs = self._session_run_ids()
        if not sid or not runs:
            return
        if getattr(self, "_cohort_export_worker", None) is not None and self._cohort_export_worker.isRunning():
            return
        out_dir = self.window.store.root / "_deliveries" / sid / export_type
        ws_root = str(self.window.store.root)

        def _do_export() -> dict:
            return cmd_export(Namespace(
                workspace=ws_root,
                session=sid,
                job_id=runs[0],
                job_ids=runs,
                type=export_type,
                branch=None,
                out=str(out_dir),
            ))

        def _on_ok(res: dict) -> None:
            files = res.get("files") or []
            folder = str(Path(files[0]["path"]).parent) if files else str(out_dir)
            self._cohort_status_lbl.setText(tr("已导出 {n} 个队列文件至：{path}", n=len(files), path=folder))
            self._refresh_cohort_scope()

        def _on_err(err: str) -> None:
            self._cohort_status_lbl.setText(tr("队列导出失败：{error}", error=err))
            self._refresh_cohort_scope()

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            try:
                _on_ok(_do_export())
            except Exception as exc:
                _on_err(str(exc))
            return

        class _CohortExportWorker(QThread):
            succeeded = Signal(object)
            failed_msg = Signal(str)

            def run(self_w) -> None:
                try:
                    from ..runtime.dsp_worker import dispatch
                    self_w.succeeded.emit(dispatch("export", dict(workspace=ws_root, session=sid, job_id=runs[0],
                        job_ids=runs, type=export_type, branch=None, out=str(out_dir))))
                except Exception as exc:
                    self_w.failed_msg.emit(str(exc))

        for _, btn in self._cohort_export_buttons:
            btn.setEnabled(False)
        self._cohort_status_lbl.setText(tr("正在导出队列产物…"))
        worker = _CohortExportWorker(self)
        self._cohort_export_worker = worker
        worker.succeeded.connect(_on_ok)
        worker.failed_msg.connect(_on_err)
        worker.finished.connect(lambda: setattr(self, "_cohort_export_worker", None))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _open_cohort_delivery_dir(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        sid = getattr(self.window, "cur_session", None)
        target = (self.window.store.root / "_deliveries" / sid) if sid else self.window.store.root
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def select_channel(self, index: int) -> None:
        idx = max(0, min(int(index), len(self.channel_buttons) - 1))
        self.export_stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.channel_buttons):
            btn.setChecked(i == idx)

    def _apply_theme(self) -> None:
        self._sync_polarity_label()

    def _sync_polarity_label(self) -> None:
        neg = self.polarity_btn.isChecked()
        self.polarity_btn.setText(tr("极性：-µV ↑") if neg else tr("极性：+µV ↑"))

    def _toggle_polarity(self, negative: bool) -> None:
        if hasattr(self.window, "wb_polarity") and self.window.wb_polarity.isChecked() != negative:
            self.window.wb_polarity.setChecked(negative)
        self._sync_polarity_label()

    def _build_word_tab(self) -> QWidget:
        page = QWidget()
        self.word_layout = QVBoxLayout(page)
        self.word_layout.setContentsMargins(6, 6, 6, 6)
        self.word_golden_card = QFrame(objectName="resultCard")
        wc = QVBoxLayout(self.word_golden_card)
        wc.setContentsMargins(12, 10, 12, 10)
        wc.setSpacing(8)
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)
        self.word_golden_info = QLabel()
        self.word_golden_info.setWordWrap(True)
        top_bar.addWidget(self.word_golden_info, 1)
        btn = QPushButton(tr("按当前交付篮导出 Word 审核草稿 (.docx)…"))
        btn.setObjectName("primary")
        btn.clicked.connect(self._export_golden_word)
        top_bar.addWidget(btn, 0, Qt.AlignVCenter)
        wc.addLayout(top_bar)
        self.word_golden_preview = QTextBrowser(objectName="reportPaper")
        self.word_golden_preview.setOpenExternalLinks(False)
        self.word_golden_preview.setMinimumHeight(280)
        wc.addWidget(self.word_golden_preview, 1)
        self.word_layout.addWidget(self.word_golden_card)
        self.word_job_basket_bar = QHBoxLayout()
        self.word_job_basket_lbl = QLabel()
        self.word_job_basket_lbl.setObjectName("journalMeta")
        self.word_job_basket_btn = QPushButton(tr("按当前交付篮导出 Word 草稿 (.docx)…"))
        self.word_job_basket_btn.setObjectName("soft")
        self.word_job_basket_btn.clicked.connect(self._export_golden_word)
        self.word_job_basket_bar.addWidget(self.word_job_basket_lbl, 1)
        self.word_job_basket_bar.addWidget(self.word_job_basket_btn)
        self.word_layout.addLayout(self.word_job_basket_bar)
        self.word_job_basket_lbl.hide()
        self.word_job_basket_btn.hide()
        return page

    def _make_preview_table(self, headers: list[str]) -> QTableWidget:
        tbl = QTableWidget(0, len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return tbl

    def _build_vector_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.vector_info = QLabel()
        self.vector_info.setWordWrap(True)
        top.addWidget(self.vector_info, 1)
        self.btn_export_vec = QPushButton(tr("导出已勾选图件包 (PNG + SVG + PDF, 300 DPI)…"))
        self.btn_export_vec.setObjectName("primary")
        self.btn_export_vec.clicked.connect(self._export_vectors)
        top.addWidget(self.btn_export_vec)
        lay.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        self.vec_manifest_table = self._make_preview_table([tr("序号"), tr("图件标题"), tr("类型"), tr("导出格式")])
        vh = self.vec_manifest_table.horizontalHeader()
        vh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(1, QHeaderView.Stretch)
        vh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.vec_manifest_table.currentCellChanged.connect(lambda r, *_: self._show_vector_thumb(r))
        split.addWidget(self.vec_manifest_table)

        thumb_card = QFrame(objectName="resultCard")
        tc = QVBoxLayout(thumb_card)
        tc.setContentsMargins(10, 8, 10, 8)
        self.vec_thumb_title = QLabel(tr("图件导出前缩略图预览"))
        self.vec_thumb_title.setObjectName("sectionHead")
        heading = QHBoxLayout()
        heading.addWidget(self.vec_thumb_title, 1)
        self.vec_zoom = QPushButton(tr("放大查看"))
        self.vec_zoom.clicked.connect(self._open_vector_detail)
        heading.addWidget(self.vec_zoom)
        tc.addLayout(heading)
        self.vec_thumb_label = FigurePreview()
        self.vec_thumb_label.activated.connect(self._open_vector_detail)
        self.vec_thumb_label.setText(tr("选择左侧已勾选图件查看预览"))
        self.vec_thumb_label.setAlignment(Qt.AlignCenter)
        self.vec_thumb_label.setMinimumHeight(240)
        self.vec_thumb_label.setWordWrap(True)
        tc.addWidget(self.vec_thumb_label, 1)
        split.addWidget(thumb_card)
        split.setSizes([440, 520])
        lay.addWidget(split, 1)
        self._vec_thumb_paths: list[Path | None] = []
        return page

    def _build_tables_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.tables_info = QLabel()
        self.tables_info.setWordWrap(True)
        top.addWidget(self.tables_info, 1)
        self.btn_export_tables = QPushButton(tr("导出统计表与汇总包 (CSV / JSON)…"))
        self.btn_export_tables.setObjectName("primary")
        self.btn_export_tables.clicked.connect(self._export_tables)
        top.addWidget(self.btn_export_tables)
        lay.addLayout(top)
        self.tables_preview_meta = QLabel()
        self.tables_preview_meta.setObjectName("journalMeta")
        self.tables_preview_meta.setWordWrap(True)
        lay.addWidget(self.tables_preview_meta)
        self.tables_preview = QTableWidget(0, 0)
        self.tables_preview.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tables_preview.verticalHeader().setVisible(False)
        lay.addWidget(self.tables_preview, 1)
        return page

    def _build_repro_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.repro_info = QLabel()
        self.repro_info.setWordWrap(True)
        top.addWidget(self.repro_info, 1)
        self.btn_export_script = QPushButton(tr("导出独立 eegh / MNE 脚本…"))
        self.btn_export_script.setObjectName("primary")
        self.btn_export_script.clicked.connect(self._export_script)
        self.btn_export_repro = QPushButton(tr("导出完整复现归档 (.zip)…"))
        self.btn_export_repro.setObjectName("soft")
        self.btn_export_repro.clicked.connect(self._export_repro)
        top.addWidget(self.btn_export_script)
        top.addWidget(self.btn_export_repro)
        lay.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        self.repro_steps_table = self._make_preview_table([tr("流水线步骤"), tr("状态"), tr("包含产物 / 参数锚点")])
        split.addWidget(self.repro_steps_table)
        self.repro_summary_text = QPlainTextEdit()
        self.repro_summary_text.setReadOnly(True)
        self.repro_summary_text.setStyleSheet("font-family: Consolas, 'Microsoft YaHei', monospace; font-size: 12px;")
        split.addWidget(self.repro_summary_text)
        split.setSizes([440, 520])
        lay.addWidget(split, 1)
        return page

    def _build_clean_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.clean_info = QLabel()
        self.clean_info.setWordWrap(True)
        top.addWidget(self.clean_info, 1)
        self.btn_export_clean = QPushButton(tr("导出清理后的连续 EEG (FIF / SET / MAT)…"))
        self.btn_export_clean.setObjectName("primary")
        self.btn_export_clean.clicked.connect(self._export_clean)
        top.addWidget(self.btn_export_clean)
        lay.addLayout(top)
        self.clean_preview_table = self._make_preview_table([tr("信号属性"), tr("当前活跃版本数值")])
        lay.addWidget(self.clean_preview_table, 1)
        return page

    def _build_dl_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.dl_info = QLabel()
        self.dl_info.setWordWrap(True)
        top.addWidget(self.dl_info, 1)
        self.btn_export_dl = QPushButton(tr("按被试分折导出 DL (X, y) 张量包…"))
        self.btn_export_dl.setObjectName("primary")
        self.btn_export_dl.clicked.connect(self._export_dl)
        top.addWidget(self.btn_export_dl)
        lay.addLayout(top)
        self.dl_preview_table = self._make_preview_table([tr("张量 / 分折指标"), tr("规格与防泄漏核验")])
        lay.addWidget(self.dl_preview_table, 1)
        return page

    def _context(self) -> tuple[BasketOwner, Path, object]:
        owner = self.window.current_basket_owner()
        home = self.window.user_home_root()
        store = self.window._store_for(self.window.cur if owner.kind == "job" else None)
        return owner, home, store

    def refresh(self) -> None:
        self._sync_polarity_label()
        owner, home, store = self._context()
        independent = self.window._independent_preview()
        golden = owner.is_golden and not independent
        tier = demo_tier(self.window.golden_root) if golden and self.window.golden_root else ""

        if golden:
            subj = owner.subject_id or tr("整批总览")
            br = tr("KDE 稳健聚合") if owner.version == "kde" else tr("算术平均")
            self.owner_lbl.setText(tr("当前交付对象：ERP CORE P3 · {owner} · {branch}", owner=subj, branch=br))
            self.cap_chip.setText(tr("演示策略 · 人工签核留空"))
        elif independent:
            name = Path(self.window.viewing_target[0]).name if self.window.viewing_target else tr("独立文件")
            self.owner_lbl.setText(tr("当前交付对象：{owner}（独立只读查看）", owner=name))
            self.cap_chip.setText(tr("只读浏览 · 不可签核"))
        elif self.window.cur and self.window.snap:
            self.owner_lbl.setText(tr("当前交付对象：{owner}", owner=self.window.cur))
            report = self.window._report_artifact()
            signed = report and report.get("meta", {}).get("status") == "signed"
            self.cap_chip.setText(tr("已签署") if signed else tr("草稿 · 待签署"))
        else:
            self.owner_lbl.setText(tr("尚未选中执行任务或示范成员"))
            self.cap_chip.setText(tr("未选择"))

        # Load & populate basket (compact single-line when empty, expanded when populated)
        items = [] if (independent or (owner.kind == "job" and not owner.owner_id)) else load_basket(owner, home=home, store=store)
        enabled = enabled_items(items)
        has_basket = len(items) > 0
        if has_basket:
            self.basket_heading.setText(
                tr("交付篮（共 {total} 项 · 已启用 {enabled} 项 · 按对象与版本隔离持久化）", total=len(items), enabled=len(enabled))
            )
            self.basket_list.setMaximumHeight(min(124, 34 * min(4, len(items)) + 10))
            self.basket_layout.setContentsMargins(10, 8, 10, 8)
        else:
            self.basket_heading.setText(
                tr("交付篮暂无图件 · 可在工作台点击「入交付篮」加入分析图件；下方可直接导出表 / 脚本 / 干净信号 / 张量")
            )
            self.basket_layout.setContentsMargins(10, 5, 10, 5)
        self.basket_list.setVisible(has_basket)
        for b in (self.btn_up, self.btn_down, self.btn_remove, self.btn_clear):
            b.setVisible(has_basket)
        self._syncing = True
        try:
            self.basket_list.clear()
            for idx, item in enumerate(items, 1):
                params = item.get("view_params") or {}
                param_bits = [f"{k}={params[k]}" for k in ("channel", "condition", "band", "branch") if params.get(k)]
                tag = " · ".join(param_bits)
                text = f"{idx}. {item['title']}" + (f"   [{tag}]" if tag else "")
                row = QListWidgetItem(text)
                row.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                row.setCheckState(Qt.Checked if item.get("enabled", True) else Qt.Unchecked)
                row.setData(Qt.UserRole, item["item_id"])
                row.setToolTip(json.dumps(item, ensure_ascii=False, indent=2))
                self.basket_list.addItem(row)
        finally:
            self._syncing = False
        self._sync_basket_buttons()
        self.window._update_delivery_badge()

        # Host Word studio or Golden Word card
        studio = getattr(self.window, "report_studio", None)
        if golden or independent or not (self.window.cur and self.window.snap):
            if studio is not None:
                studio.hide()
            self.word_job_basket_lbl.hide()
            self.word_job_basket_btn.hide()
            self.word_golden_card.show()
            if golden:
                self.word_golden_info.setText(
                    tr("当前为 ERP CORE P3 公开示范队列（CC BY 4.0）。导出 Word 审核草稿将严格写入交付篮中勾选的图件（共 {n} 项），不伪造缺省通道，人工签核栏保持留空。", n=len(enabled))
                )
                self._refresh_golden_word_preview(owner, enabled)
            else:
                self.word_golden_info.setText(tr("独立查看或未选任务状态下仅可查看，需在具体执行运行到报告阶段后签核。"))
                self.word_golden_preview.setPlainText(tr("独立查看或未选任务状态下仅可查看，需在具体执行运行到报告阶段后签核。"))
        else:
            self.word_golden_card.hide()
            has_en = len(enabled) > 0
            self.word_job_basket_lbl.setText(
                tr("当前对象交付篮已勾选 {n} 张图件，可直接生成含选材图件的审核 Word 草稿。", n=len(enabled))
            )
            self.word_job_basket_lbl.setVisible(has_en)
            self.word_job_basket_btn.setVisible(has_en)
            if studio is not None:
                if self.word_layout.indexOf(studio) < 0:
                    self.word_layout.addWidget(studio, 1)
                if studio.layout() is not None:
                    studio.layout().setContentsMargins(2, 2, 2, 2)
                for sp in studio.findChildren(QSplitter):
                    sp.setSizes([380, 620])
                studio.show()
                self.window._refresh_report()

        # Capability states + live pre-export previews for Exporters 2..6
        self.btn_export_vec.setEnabled(not independent and (golden or bool(self.window.cur)))
        self.vector_info.setText(
            tr("将按当前排序导出交付篮内已勾选的 {n} 张高清出版级矢量与位图（PNG 300 DPI + SVG + PDF），缺少产物时明确提示，不以默认导联凑数。", n=len(enabled))
        )
        self._refresh_vector_preview(owner, golden, independent, enabled, store)

        self.btn_export_tables.setEnabled(not independent and (golden or bool(self.window.cur)))
        self.tables_info.setText(
            tr("导出当前对象对应的条件测量表、被试内配对差值表、KDE 敏感性对照表（如存在）或统计汇总 CSV。")
        )
        self._refresh_tables_preview(owner, golden, independent, store)

        has_job_files = (not independent) and bool(self.window.cur) and (not golden or tier == "full_local")
        can_repro = has_job_files and (not golden or owner.subject_id is not None)
        self.btn_export_script.setEnabled(can_repro)
        self.btn_export_repro.setEnabled(can_repro)
        self.repro_info.setText(
            tr("可基于当前激活运行版本直接导出独立 eegh / MNE 脚本与完整复现归档（即使交付篮为空也可导出）。")
        )
        self._refresh_repro_preview(owner, golden, independent, can_repro, store)

        has_clean = False
        raw_path = None
        raw_entry = None
        if not independent and self.window.cur and (not golden or (tier == "full_local" and owner.subject_id is not None)):
            raw_aid = store.active_id(self.window.cur, "raw")
            if raw_aid:
                raw_entry = next((a for a in (self.window.snap or {}).get("manifest", {}).get("artifacts", []) if a["artifact_id"] == raw_aid), None)
                has_clean = bool(raw_entry and raw_entry.get("step") in {"preprocess", "apply_ica", "apply_wavelet_eog", "refilter"})
                if has_clean:
                    raw_path = store.job_dir(self.window.cur) / "work" / raw_entry["path"]
        self.btn_export_clean.setEnabled(has_clean)
        self.clean_info.setText(
            tr("导出清理后的连续 EEG 信号（FIF / EEGLAB .set / MATLAB .mat），直接读取当前激活净波版本（不依赖交付篮选图）。")
            + ("" if has_clean else "\n" + tr("当前对象不可用（整批总览 / 派生包无连续记录 / 尚未完成连续预处理）。"))
        )
        self._refresh_clean_preview(raw_entry, raw_path)

        has_dl = False
        if not independent:
            if golden:
                has_dl = (owner.subject_id is None and tier == "full_local")
            elif self.window.cur and self.window.snap:
                has_dl = bool(store.active_id(self.window.cur, "epochs"))
        self.btn_export_dl.setEnabled(has_dl)
        self.dl_info.setText(
            tr("导出按被试严格分折防泄漏的深度学习 (X, y, subject_ids) 张量包。")
            + ("" if has_dl else "\n" + tr("提示：黄金工程请在「整批总览」且使用本地完整资源包时导出 DL 张量包；普通执行须具备分段产物。"))
        )
        self._refresh_dl_preview(owner, golden, has_dl, store)

        # Unique Sign-off gate validation
        signable = False
        self._bound_gate_state = None
        if not golden and not independent and self.window.cur and self.window.snap:
            pending = next((r for r in self.window.snap.get("reviews") or [] if r.get("decision") == "pending"), None)
            if pending and pending.get("gate") == "report_final":
                rep = self.window._report_artifact()
                rep_id = rep.get("artifact_id") if rep else None
                b_hash = (rep.get("meta") or {}).get("bundle_hash") if rep else None
                self._bound_gate_state = (self.window.cur, pending.get("review_id"), rep_id, b_hash)
                signable = True
        self.sign_btn.setVisible(not golden and not independent)
        self.reject_btn.setVisible(not golden and not independent)
        self.sign_btn.setEnabled(signable)
        self.reject_btn.setEnabled(signable)
        if golden:
            self.footer_note.setText(tr("黄金示范工程仅作结果查验与交付演示，不提供临床诊断或人工签署确认。"))
        elif independent:
            self.footer_note.setText(tr("正在独立查看外部文件，已禁止跨任务签署。"))
        elif signable:
            self.footer_note.setText(tr("当前运行版本已到达最终报告签署闸门，请核对上方选材与下方预览后再签署确认。"))
        else:
            self.footer_note.setText(tr("打开、预览或导出任何交付包均不会自动签署；仅在报告审签闸门待审时可签署确认。"))

    def _golden_report_bundle(self, owner: BasketOwner, selected: list[dict], figs_dir: Path, *, export_vectors: bool = True):
        from ..i18n import get_lang
        from ..report.bundle import ReportBundle
        from ..report.profile import ReportProfile

        cfg_lang = self.window.appearance.config.lang
        lang = get_lang() if cfg_lang == "system" else cfg_lang
        figs = []
        if selected:
            vec_dir = export_golden_vector_bundle(
                self.window.golden_root, self.window.golden_demo, owner, selected, figs_dir,
                lang=lang, negative_up=self.polarity_btn.isChecked(),
            )
            manifest = json.loads((vec_dir / "figures-manifest.json").read_text(encoding="utf-8"))
            figs = [
                {"path": str((vec_dir / f"{entry['file_stem']}.png").resolve()), "caption": entry["title"]}
                for entry in manifest["figures"]
            ]
        return ReportBundle(
            report_id=f"P3-BASKET-{owner.subject_id or 'COHORT'}",
            job_id=self.window.cur or self.window.golden_demo["study_id"],
            profile=ReportProfile(layout={"compact": False}, report_lang=lang, chapters=["identity", "figures", "conclusion", "signature"]).to_dict(),
            identity={"record_name": f"ERP CORE P3 {owner.subject_id or 'cohort'}", **({"subject_id": owner.subject_id} if owner.subject_id else {})},
            figures=figs,
            conclusion={"text": tr("演示策略保留所有 ICA 成分。此件仅导出交付篮中勾选的图件，人工签核栏留空。", lang=lang)},
            trace={"owner": owner.owner_id, "branch": owner.version, "basket_count": len(figs)},
        )

    def _refresh_golden_word_preview(self, owner: BasketOwner, selected: list[dict]) -> None:
        from ..i18n import get_lang
        from ..report.render_html import render_html

        cfg_lang = self.window.appearance.config.lang
        lang = get_lang() if cfg_lang == "system" else cfg_lang
        cache_key = (
            owner.owner_id,
            owner.version,
            tuple((it["item_id"], it.get("order")) for it in selected),
            lang,
            self.polarity_btn.isChecked(),
        )
        if cache_key == self._golden_preview_key:
            return
        try:
            sub_dir = Path(self._golden_preview_dir.name) / f"{abs(hash(cache_key))}"
            bundle = self._golden_report_bundle(owner, selected, sub_dir)
            bundle.freeze()
            self.word_golden_preview.setHtml(render_html(bundle))
            self._golden_preview_key = cache_key
        except (OSError, ValueError) as exc:
            self.word_golden_preview.setPlainText(tr("预览生成提示：{detail}", detail=exc))

    def _fill_kv_table(self, tbl: QTableWidget, rows: list[tuple[str, str]]) -> None:
        tbl.setRowCount(0)
        for k, v in rows:
            r = tbl.rowCount()
            tbl.insertRow(r)
            tbl.setItem(r, 0, QTableWidgetItem(str(k)))
            tbl.setItem(r, 1, QTableWidgetItem(str(v)))

    def _refresh_vector_preview(self, owner: BasketOwner, golden: bool, independent: bool, enabled: list[dict], store) -> None:
        self._vec_items = list(enabled)
        self._vec_owner = owner
        self._vec_golden = golden
        self.vec_zoom.setEnabled(False)
        self.vec_manifest_table.setRowCount(0)
        self._vec_thumb_paths = []
        if independent or not enabled:
            self.vec_thumb_label.clear()
            self.vec_thumb_label.setText(
                tr("交付篮内暂无已勾选图件 · 请在工作台画布点击「入交付篮」后在此核对缩略图与矢量格式")
            )
            return
        preview_dir = Path(self._golden_preview_dir.name) / f"vec_{abs(hash((owner.owner_id, owner.version, tuple(it['item_id'] for it in enabled), self.polarity_btn.isChecked())))}"
        manifest_map: dict[str, Path] = {}
        if golden and self.window.golden_root:
            try:
                from ..i18n import get_lang
                vec_dir = export_golden_vector_bundle(
                    self.window.golden_root, self.window.golden_demo, owner, enabled, preview_dir,
                    lang=get_lang(), negative_up=self.polarity_btn.isChecked(),
                )
                manifest = json.loads((vec_dir / "figures-manifest.json").read_text(encoding="utf-8"))
                for entry in manifest.get("figures", []):
                    p = (vec_dir / f"{entry['file_stem']}.png").resolve()
                    if p.is_file():
                        if entry.get("item_id"):
                            manifest_map[entry["item_id"]] = p
                        if entry.get("title"):
                            manifest_map[entry["title"]] = p
            except (OSError, ValueError):
                pass
        for idx, item in enumerate(enabled, 1):
            r = self.vec_manifest_table.rowCount()
            self.vec_manifest_table.insertRow(r)
            title = item.get("title") or Path(item.get("path", "")).name
            self.vec_manifest_table.setItem(r, 0, QTableWidgetItem(str(idx)))
            self.vec_manifest_table.setItem(r, 1, QTableWidgetItem(str(title)))
            self.vec_manifest_table.setItem(r, 2, QTableWidgetItem(str(item.get("view_type") or item.get("kind") or "figure")))
            self.vec_manifest_table.setItem(r, 3, QTableWidgetItem("PNG / SVG / PDF"))
            thumb = manifest_map.get(item.get("item_id", "")) or manifest_map.get(title)
            if thumb is None and item.get("path"):
                cand = Path(item["path"])
                if not cand.is_absolute() and self.window.cur and store:
                    cand = store.job_dir(self.window.cur) / "work" / cand
                if cand.is_file() and cand.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    thumb = cand
            self._vec_thumb_paths.append(thumb)
        if enabled:
            self.vec_manifest_table.selectRow(0)
            self._show_vector_thumb(0)

    def _show_vector_thumb(self, row: int) -> None:
        self.vec_thumb_label.clear()
        self.vec_zoom.setEnabled(False)
        if row < 0 or row >= len(self._vec_thumb_paths):
            return
        thumb = self._vec_thumb_paths[row]
        if thumb is None or not thumb.is_file():
            self.vec_thumb_label.setPixmap(QPixmap())
            self.vec_thumb_label.setText(tr("此图件将在导出时实时渲染为 300 DPI PNG / SVG / PDF"))
            return
        pix = QPixmap(str(thumb))
        if pix.isNull():
            self.vec_thumb_label.setText(tr("无法加载缩略图：{name}", name=thumb.name))
            return
        self.vec_thumb_label.show_image(pix)
        self.vec_zoom.setEnabled(True)

    def _open_vector_detail(self):
        row = self.vec_manifest_table.currentRow()
        if not self.vec_zoom.isEnabled() or not 0 <= row < len(self._vec_items):
            return
        item = self._vec_items[row]
        if self._vec_golden and (item.get("view_type") == "golden_erp" or item.get("kind") == "erp"):
            from ..i18n import get_lang
            try:
                figure, title = render_golden_item_figure(
                    self.window.golden_root, self.window.golden_demo, self._vec_owner, item,
                    lang=get_lang(), negative_up=self.polarity_btn.isChecked(),
                )
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, tr("放大查看"), str(exc))
                return
            lines = [line for line in figure.axes[0].lines if not line.get_label().startswith("_")]
            traces = [(line.get_xdata().copy(), line.get_ydata().copy()) for line in lines]
            dialog = WaveDetail(self, title, [line.get_label() for line in lines],
                                lambda index, page: traces[index], negative=self.polarity_btn.isChecked())
        else:
            dialog = QDialog(self)
            dialog.setWindowTitle(item.get("title") or tr("放大查看"))
            resizable(dialog)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.resize(960, 600)
            preview = FigurePreview(dialog)
            preview.show_image(self.vec_thumb_label.original)
            QVBoxLayout(dialog).addWidget(preview)
        dialog.show()

    def _refresh_tables_preview(self, owner: BasketOwner, golden: bool, independent: bool, store) -> None:
        self.tables_preview.setRowCount(0)
        self.tables_preview.setColumnCount(0)
        if independent:
            self.tables_preview_meta.setText(tr("独立查看模式下无关联任务表"))
            return
        if golden and self.window.golden_root:
            summary = demo_summary_metrics(self.window.golden_root, branch=owner.version or "mean")
            headers = ["subject_id", "job_id", "physical_trials", "target_kept", "nontarget_kept", "target_300_600_uv", "nontarget_300_600_uv", "diff_300_600_uv"]
            rows = [
                [str(m[h]) for h in headers]
                for m in summary["members"]
                if not owner.subject_id or m["subject_id"] == owner.subject_id
            ]
            extra = tr(" · 另含 kde-sensitivity.csv") if (self.window.golden_root / "kde-sensitivity.csv").is_file() else ""
            self.tables_preview_meta.setText(tr("导出预览：summary-metrics.csv（{r} 行 × {c} 列）{extra}", r=len(rows), c=len(headers), extra=extra))
            self.tables_preview.setColumnCount(len(headers))
            self.tables_preview.setHorizontalHeaderLabels(headers)
            for row in rows[:20]:
                ri = self.tables_preview.rowCount()
                self.tables_preview.insertRow(ri)
                for ci, val in enumerate(row):
                    self.tables_preview.setItem(ri, ci, QTableWidgetItem(val))
            return
        if self.window.cur and self.window.snap:
            work = store.job_dir(self.window.cur) / "work"
            csv_arts = [
                work / a["path"]
                for a in (self.window.snap.get("manifest", {}).get("artifacts") or [])
                if not (a.get("meta") or {}).get("superseded") and str(a.get("path", "")).lower().endswith(".csv")
            ]
            csv_file = next((p for p in reversed(csv_arts) if p.is_file()), None)
            if csv_file:
                with csv_file.open(encoding="utf-8-sig", newline="") as f:
                    reader = list(csv.reader(f))
                headers = reader[0] if reader else []
                body = reader[1:21] if len(reader) > 1 else []
                self.tables_preview_meta.setText(
                    tr("导出预览：{name}（共 {total} 行 × {cols} 列，展示前 {shown} 行）",
                       name=csv_file.name, total=max(0, len(reader) - 1), cols=len(headers), shown=len(body))
                )
                self.tables_preview.setColumnCount(len(headers))
                self.tables_preview.setHorizontalHeaderLabels(headers)
                for row in body:
                    ri = self.tables_preview.rowCount()
                    self.tables_preview.insertRow(ri)
                    for ci, val in enumerate(row[:len(headers)]):
                        self.tables_preview.setItem(ri, ci, QTableWidgetItem(val))
                return
        self.tables_preview_meta.setText(tr("当前对象尚无已生成的统计汇总 CSV（推进到指标计算阶段后即可预览）。"))

    def _refresh_repro_preview(self, owner: BasketOwner, golden: bool, independent: bool, can_repro: bool, store) -> None:
        self.repro_steps_table.setRowCount(0)
        if not can_repro or not self.window.cur or not self.window.snap:
            self.repro_summary_text.setPlainText(
                tr("请先选择具体的执行记录（黄金队列须下钻到具体被试且启用本地完整示范资源），即可查看每步哈希、人工决策与复现脚本摘要。")
            )
            return
        plan = self.window.snap.get("plan") or {}
        job = self.window.snap.get("job") or {}
        cfg = self.window.snap.get("config") or {}
        completed = set(job.get("completed_steps") or [])
        for step in plan.get("steps") or []:
            r = self.repro_steps_table.rowCount()
            self.repro_steps_table.insertRow(r)
            done = step.get("id") in completed
            self.repro_steps_table.setItem(r, 0, QTableWidgetItem(str(step.get("name") or step.get("id"))))
            self.repro_steps_table.setItem(r, 1, QTableWidgetItem(tr("已完成") if done else tr("待执行")))
            self.repro_steps_table.setItem(r, 2, QTableWidgetItem(str(step.get("gate") or "auto")))
        trace = (self.window.snap.get("manifest") or {}).get("trace") or {}
        removed = trace.get("removed_components") or []
        lines = [
            f"# {self.window.cur} · Reproducible MNE & eegh Export Preview",
            f"plan_hash   : {plan.get('plan_hash', '')[:16]}",
            f"config_hash : {cfg.get('config_hash', '')[:16]}",
            f"filter      : {cfg.get('filter', {})}",
            f"reference   : {cfg.get('reference')} ({cfg.get('reference_stage', 'pre_ica')})",
            f"ica         : {cfg.get('ica', {})}",
            f"removed_ics : {removed}",
            f"epoch       : {cfg.get('epoch', {})}",
            f"erp         : {cfg.get('erp', {})}",
            "",
            "Bundle Contents:",
            "  - eegh.py (standalone MNE replay script with SHA-256 verification)",
            "  - steps.md (step-by-step provenance instructions)",
            "  - checkpoint-raw.fif / checkpoint-ica.fif (only if local source differs)",
        ]
        self.repro_summary_text.setPlainText("\n".join(lines))

    def _refresh_clean_preview(self, raw_entry: dict | None, raw_path: Path | None) -> None:
        if not raw_entry or not raw_path or not raw_path.is_file():
            self._fill_kv_table(self.clean_preview_table, [(tr("状态"), tr("当前对象暂无可导出的处理后连续记录"))])
            return
        rows = [
            (tr("当前激活产物"), str(raw_entry.get("artifact_id"))),
            (tr("生成步骤"), str(raw_entry.get("step"))),
            (tr("已剔除 ICA 成分"), ", ".join(f"IC{int(x):02d}" for x in ((raw_entry.get("meta") or {}).get("removed_components") or [])) or tr("无 (全部保留)")),
            (tr("文件格式"), "MNE FIF (.fif) · EEGLAB (.set/.fdt) · MATLAB (.mat)"),
        ]
        try:
            import mne
            with mne.io.read_raw_fif(raw_path, preload=False, verbose="ERROR") as raw:
                eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
                rows.extend([
                    (tr("总通道 / EEG 通道"), f"{len(raw.ch_names)} / {len(eeg_picks)}"),
                    (tr("已标记坏道"), ", ".join(raw.info.get("bads") or []) or tr("无")),
                    (tr("采样率"), f"{raw.info['sfreq']:.1f} Hz"),
                    (tr("连续时长 / 采样点"), f"{raw.times[-1]:.2f} s ({raw.n_times} samples)"),
                ])
        except Exception as exc:
            rows.append((tr("读取头部信息"), str(exc)))
        self._fill_kv_table(self.clean_preview_table, rows)

    def _refresh_dl_preview(self, owner: BasketOwner, golden: bool, has_dl: bool, store) -> None:
        if not has_dl:
            self._fill_kv_table(self.dl_preview_table, [(tr("状态"), tr("当前对象未生成或不支持 DL 张量包导出"))])
            return
        rows: list[tuple[str, str]] = []
        if golden and self.window.golden_root:
            try:
                import numpy as np
                dl_dir = demo_path(self.window.golden_root, self.window.golden_demo["dl"])
                man = json.loads((dl_dir / "export_manifest.json").read_text(encoding="utf-8"))
                x = np.load(dl_dir / "X.npy", mmap_mode="r", allow_pickle=False)
                y = np.load(dl_dir / "y.npy", mmap_mode="r", allow_pickle=False)
                uniq, cnts = np.unique(y, return_counts=True)
                dist = ", ".join(f"class {int(u)}: {int(c)}" for u, c in zip(uniq, cnts))
                rows = [
                    (tr("张量形状 (X)"), f"{tuple(x.shape)} (trials × channels × times, dtype={x.dtype})"),
                    (tr("标签分布 (y)"), f"{tuple(y.shape)} · {dist}"),
                    (tr("采样率与时间窗"), f"{man.get('spec', {}).get('sfreq', 256)} Hz · {len(man.get('folds', []))} folds"),
                    (tr("分折防泄漏"), tr("按被试严格分折（subject_ids 零跨折重叠）")),
                    (tr("导出内容"), "X.npy, y.npy, subject_ids.npy, export_manifest.json (.zip)"),
                ]
            except Exception as exc:
                rows = [(tr("预览读取"), str(exc))]
        elif self.window.cur and store:
            ep_path = store.active_path(self.window.cur, "epochs")
            if ep_path and Path(ep_path).is_file():
                try:
                    import mne
                    ep = mne.read_epochs(ep_path, preload=False, verbose="ERROR")
                    rows = [
                        (tr("可用试次分段"), str(ep_path.name)),
                        (tr("试次 × 通道 × 点数"), f"{len(ep)} × {len(ep.ch_names)} × {len(ep.times)}"),
                        (tr("条件分布"), ", ".join(f"{k}: {len(ep[k])}" for k in ep.event_id)),
                        (tr("采样率 / 时间窗"), f"{ep.info['sfreq']:.1f} Hz · {ep.tmin:.3f} ~ {ep.tmax:.3f} s"),
                    ]
                except Exception as exc:
                    rows = [(tr("预览读取"), str(exc))]
        self._fill_kv_table(self.dl_preview_table, rows)

    def closeEvent(self, event) -> None:
        studio = getattr(self.window, "report_studio", None)
        if studio is not None and self.word_layout.indexOf(studio) >= 0 and hasattr(self.window, "report_page_layout"):
            self.word_layout.removeWidget(studio)
            self.window.report_page_layout.addWidget(studio)
            studio.show()
        try:
            self._golden_preview_dir.cleanup()
        except OSError:
            pass
        super().closeEvent(event)

    def _sync_basket_buttons(self) -> None:
        row = self.basket_list.currentRow()
        count = self.basket_list.count()
        self.btn_up.setEnabled(row > 0)
        self.btn_down.setEnabled(0 <= row < count - 1)
        self.btn_remove.setEnabled(0 <= row < count)
        self.btn_clear.setEnabled(count > 0)

    def _on_item_checked(self, list_item: QListWidgetItem) -> None:
        if self._syncing:
            return
        owner, home, store = self._context()
        item_id = list_item.data(Qt.UserRole)
        if item_id:
            toggle_basket_item(owner, item_id, list_item.checkState() == Qt.Checked, home=home, store=store)
            self.refresh()

    def _move(self, delta: int) -> None:
        row = self.basket_list.currentRow()
        owner, home, store = self._context()
        _items, target = move_basket_item(owner, row, delta, home=home, store=store)
        self.refresh()
        if 0 <= target < self.basket_list.count():
            self.basket_list.setCurrentRow(target)

    def _remove(self) -> None:
        row = self.basket_list.currentRow()
        owner, home, store = self._context()
        remove_basket_item(owner, row, home=home, store=store)
        self.refresh()

    def _clear(self) -> None:
        owner, home, store = self._context()
        save_basket(owner, [], home=home, store=store)
        self.refresh()

    def _export_golden_word(self) -> None:
        owner, home, store = self._context()
        selected = enabled_items(load_basket(owner, home=home, store=store))
        if not selected:
            QMessageBox.warning(self, tr("交付与导出中心"), tr("当前交付篮为空，请先在画布中点击「入交付篮」添加并勾选图件。"))
            return
        folder = QFileDialog.getExistingDirectory(self, tr("选择 Word 审核草稿输出目录"))
        if not folder:
            return
        try:
            from ..i18n import get_lang
            from ..report.bundle import ReportBundle
            from ..report.profile import ReportProfile
            from ..report.render_docx import render_docx

            if owner.is_golden:
                out_dir = Path(folder).resolve() / f"ERP-CORE-P3-{owner.subject_id or 'cohort'}-{owner.version}"
                out_dir.mkdir(parents=True, exist_ok=True)
                bundle = self._golden_report_bundle(owner, selected, out_dir / "figures")
            else:
                out_dir = Path(folder).resolve() / f"{owner.owner_id}-delivery"
                out_dir.mkdir(parents=True, exist_ok=True)
                cfg_lang = self.window.appearance.config.lang
                lang = get_lang() if cfg_lang == "system" else cfg_lang
                work = store.job_dir(owner.owner_id) / "work" if store and owner.owner_id else None
                figs = []
                for it in selected:
                    raw_p = Path(it.get("path", ""))
                    if not raw_p.is_absolute() and work is not None:
                        raw_p = work / raw_p
                    if raw_p.is_file():
                        figs.append({"path": str(raw_p.resolve()), "caption": it.get("caption") or it.get("title") or raw_p.name})
                bundle = ReportBundle(
                    report_id=f"BASKET-{owner.owner_id}",
                    job_id=owner.owner_id,
                    profile=ReportProfile(layout={"compact": False}, report_lang=lang, chapters=["identity", "figures", "conclusion", "signature"]).to_dict(),
                    identity={"record_name": str(owner.owner_id)},
                    figures=figs,
                    conclusion={"text": tr("按交付篮选材生成（共 {n} 项图件）。", n=len(figs), lang=lang)},
                    trace={"owner": owner.owner_id, "branch": owner.version, "basket_count": len(figs)},
                )
            docx_path = out_dir / "review-draft.docx"
            render_docx(bundle, docx_path)
            self.window.statusBar().showMessage(tr("已保存：{path}", path=docx_path), 8000)
            QMessageBox.information(self, tr("Word 签核单"), tr("已导出：{path}", path=docx_path))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr("Word 签核单"), str(exc))

    def _export_vectors(self) -> None:
        owner, home, store = self._context()
        if owner.is_golden:
            selected = enabled_items(load_basket(owner, home=home, store=store))
            if not selected:
                QMessageBox.warning(self, tr("高清矢量图包"), tr("当前交付篮为空，请先勾选至少一项内容。"))
                return
            folder = QFileDialog.getExistingDirectory(self, tr("选择高清矢量图包输出目录"))
            if not folder:
                return
            try:
                from ..i18n import get_lang
                target = export_golden_vector_bundle(
                    self.window.golden_root, self.window.golden_demo, owner, selected,
                    Path(folder) / f"ERP-CORE-P3-{owner.subject_id or 'cohort'}-vectors",
                    lang=get_lang(), negative_up=self.polarity_btn.isChecked(),
                )
                self.window.statusBar().showMessage(tr("已保存：{path}", path=target), 8000)
                QMessageBox.information(self, tr("高清矢量图包"), tr("已导出：{path}", path=target))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, tr("高清矢量图包"), str(exc))
        else:
            self.window.export_report_svg()

    def _export_tables(self) -> None:
        owner, _home, _store = self._context()
        if owner.is_golden:
            folder = QFileDialog.getExistingDirectory(self, tr("选择统计表与汇总包输出目录"))
            if not folder:
                return
            try:
                out = Path(folder).resolve() / f"ERP-CORE-P3-{owner.subject_id or 'cohort'}-tables"
                export_golden_tables(self.window.golden_root, owner, out)
                self.window.statusBar().showMessage(tr("已保存：{path}", path=out), 8000)
                QMessageBox.information(self, tr("统计表与汇总包"), tr("已导出：{path}", path=out))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, tr("统计表与汇总包"), str(exc))
        else:
            self.window.export_report_tables()

    def _export_script(self) -> None:
        owner, _home, store = self._context()
        self.window.export_mne_script(store=store if owner.is_golden else None)

    def _export_repro(self) -> None:
        owner, _home, store = self._context()
        self.window.export_reproduction(store=store if owner.is_golden else None)

    def _export_clean(self) -> None:
        owner, _home, store = self._context()
        self.window.export_clean_signal(store=store if owner.is_golden else None)

    def _export_dl(self) -> None:
        owner, _home, _store = self._context()
        if owner.is_golden:
            folder = QFileDialog.getExistingDirectory(self, tr("选择 DL 张量包输出目录"))
            if not folder:
                return
            try:
                dl_dir = demo_path(self.window.golden_root, self.window.golden_demo["dl"])
                out_zip = Path(folder).resolve() / "ERP-CORE-P3-dl-tensors.zip"
                with ZipFile(out_zip, "w", ZIP_DEFLATED) as arc:
                    for name in ("X.npy", "y.npy", "subject_ids.npy", "export_manifest.json"):
                        arc.write(dl_dir / name, name)
                self.window.statusBar().showMessage(tr("已保存：{path}", path=out_zip), 8000)
                QMessageBox.information(self, tr("DL (X, y) 张量包"), tr("已导出：{path}", path=out_zip))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, tr("DL (X, y) 张量包"), str(exc))
        else:
            self.window.open_workbench_dl()

    def _decide_sign(self, decision: str) -> None:
        owner, _home, store = self._context()
        if (
            owner.is_golden
            or self.window._independent_preview()
            or not self.window.cur
            or self.window.worker
            or owner.owner_id != self.window.cur
        ):
            QMessageBox.warning(self, tr("签署确认"), tr("当前对象处于只读、独立查看或切换中状态，已拒绝签署。"))
            self.refresh()
            return
        snap = store.snapshot(self.window.cur) if store.exists(self.window.cur) else None
        pending = next((r for r in (snap or {}).get("reviews") or [] if r.get("decision") == "pending"), None)
        rep = next(
            (a for a in reversed((snap or {}).get("manifest", {}).get("artifacts") or [])
             if a.get("kind") == "report" and not (a.get("meta") or {}).get("superseded")),
            None,
        )
        rep_id = rep.get("artifact_id") if rep else None
        b_hash = (rep.get("meta") or {}).get("bundle_hash") if rep else None
        live_state = (self.window.cur, pending.get("review_id") if pending else None, rep_id, b_hash)
        if not pending or pending.get("gate") != "report_final" or self._bound_gate_state != live_state:
            QMessageBox.warning(self, tr("签署确认"), tr("报告版本或待审闸门已变化，请刷新核对后再签署。"))
            self.window.load_snapshot()
            self.refresh()
            return
        self.window.decide("report_final", decision)
        self.refresh()
