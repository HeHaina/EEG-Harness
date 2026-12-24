# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Structured chat cards for intake summary, execution plan receipt, and study deliverables."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr


def _mk_label(text: str, *, bold: bool = False, muted: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setTextFormat(Qt.PlainText)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if bold:
        f = lab.font()
        f.setBold(True)
        lab.setFont(f)
    if muted:
        lab.setObjectName("journalMeta")
    return lab


def _kpi_tile(title: str, value: str) -> QFrame:
    tile = QFrame()
    tile.setObjectName("card")
    v = QVBoxLayout(tile)
    v.setContentsMargins(10, 7, 10, 7)
    v.setSpacing(2)
    v.addWidget(_mk_label(title, muted=True))
    v.addWidget(_mk_label(value, bold=True))
    return tile


class IntakeSummaryCard(QFrame):
    """Structured cohort intake summary card replacing raw dict dumps."""

    def __init__(self, data: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(_mk_label(tr("数据只读体检摘要"), bold=True))
        head.addStretch(1)
        status_txt = (
            tr("发现异常记录，待确认处置")
            if data.get("needs_triage")
            else tr("全部记录可读")
        )
        head.addWidget(_mk_label(status_txt, muted=True))
        root.addLayout(head)

        # KPI strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        total = int(data.get("total_records") or 0)
        readable = int(data.get("readable_count") or 0)
        unreadable = int(data.get("unreadable_count") or 0)
        mismatched = int(data.get("mismatched_count") or 0)
        n_subs = len(data.get("unique_subjects") or []) or readable
        tasks = data.get("unique_tasks") or []
        kpi_row.addWidget(_kpi_tile(tr("已挂载记录"), f"{total}"))
        kpi_row.addWidget(_kpi_tile(tr("可读 / 异常"), f"{readable} / {unreadable + mismatched}"))
        kpi_row.addWidget(_kpi_tile(tr("识别受试者"), f"{n_subs}"))
        kpi_row.addWidget(_kpi_tile(tr("任务结构"), " / ".join(tasks) if tasks else tr("单任务")))
        root.addLayout(kpi_row)

        # Per-record breakdown table
        rows = list(data.get("rows") or [])
        if rows:
            tbl = QTableWidget(len(rows), 5)
            tbl.setHorizontalHeaderLabels([
                tr("记录 / 受试者"),
                tr("状态"),
                tr("导联结构"),
                tr("采样率 / 时长"),
                tr("事件码与体检提示"),
            ])
            tbl.setEditTriggers(QTableWidget.NoEditTriggers)
            tbl.setSelectionMode(QTableWidget.NoSelection)
            tbl.verticalHeader().setVisible(False)
            hdr = tbl.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(2, QHeaderView.Stretch)
            hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
            hdr.setSectionResizeMode(4, QHeaderView.Stretch)

            for r_idx, row in enumerate(rows):
                disp = f"{row.get('display_name') or row.get('record')} ({row.get('record')})"
                st = row.get("status")
                st_lbl = tr("可读") if st == "readable" else tr("不可读")

                if st == "readable" and row.get("n_channels"):
                    n_ch = row["n_channels"]
                    scalp = row.get("scalp_count")
                    extras = []
                    if row.get("mastoid_channels"):
                        extras.append("/".join(row["mastoid_channels"]))
                    if row.get("no_position_channels"):
                        extras.append("/".join(row["no_position_channels"]))
                    if row.get("aux_channels"):
                        extras.append(tr("{n} 辅助导", n=len(row["aux_channels"])))
                    ch_desc = f"{n_ch} 导"
                    if scalp is not None:
                        ch_desc += f"（{scalp} 头皮" + (f" + {' + '.join(extras)}" if extras else "") + "）"
                else:
                    ch_desc = "—"

                sf = row.get("sfreq")
                dur = row.get("duration_s")
                rate_desc = f"{sf:g} Hz · {dur:g} s" if sf and dur is not None else "—"

                notes: list[str] = []
                if st != "readable":
                    notes.append(str(row.get("reason") or tr("文件缺失或无法读取")))
                else:
                    exp_codes = row.get("experimental_codes") or []
                    if exp_codes:
                        notes.append(tr("码：{codes}", codes="/".join(exp_codes[:8])))
                    if row.get("missing_channels"):
                        notes.append(tr("缺 {ch}", ch="/".join(row["missing_channels"])))
                    if row.get("baseline_drift"):
                        notes.append(tr("跨采样窗基线漂移，窗内交流幅值低于校准阈值。保留原单位，须在工作区高通后复核幅值。"))
                    if row.get("dc_only_blocking"):
                        notes.append(tr("纯直流偏置（预处理前自动去直流）"))
                    if row.get("claim_differences"):
                        diffs = ", ".join(
                            f"{k} {v.get('claimed')}→{v.get('observed')}"
                            for k, v in row["claim_differences"].items()
                        )
                        notes.append(tr("与声明差异：{d}", d=diffs))

                for c_idx, txt in enumerate((disp, st_lbl, ch_desc, rate_desc, "；".join(notes) or "—")):
                    item = QTableWidgetItem(txt)
                    item.setToolTip(txt)
                    tbl.setItem(r_idx, c_idx, item)
            tbl.resizeRowsToContents()
            h_est = tbl.horizontalHeader().sizeHint().height() + 8 + sum(tbl.rowHeight(i) for i in range(len(rows)))
            tbl.setFixedHeight(min(300, max(96, h_est)))
            root.addWidget(tbl)


class PlanSummaryCard(QFrame):
    """Human-readable execution plan card replacing raw JSON receipts."""

    def __init__(self, data: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 11, 14, 11)
        root.setSpacing(8)

        n_runs = int(data.get("n_runs") or 0)
        n_subs = int(data.get("n_subjects") or 0)
        tasks = data.get("tasks") or []
        head = QHBoxLayout()
        head.addWidget(_mk_label(tr("执行方案已锁定"), bold=True))
        head.addStretch(1)
        head.addWidget(
            _mk_label(
                tr("{subs} 位受试者 · {runs} 条任务", subs=n_subs, runs=n_runs)
                + (f" · {' / '.join(tasks)}" if tasks else ""),
                muted=True,
            )
        )
        root.addLayout(head)

        params = list(data.get("params") or [])
        if params:
            grid = QGridLayout()
            grid.setHorizontalSpacing(16)
            for index, param in enumerate(params):
                grid.addWidget(_mk_label(param), index // 2, index % 2)
            root.addLayout(grid)

        deliverables = list(data.get("deliverables") or [])
        if deliverables:
            root.addWidget(_mk_label(tr("计划交付物：{items}", items=" · ".join(deliverables)), muted=True))

        excluded = list(data.get("excluded_records") or [])
        if excluded:
            ex_txt = "；".join(
                f"{e.get('record')}（{e.get('reason') or tr('已隔离')}）" for e in excluded
            )
            root.addWidget(_mk_label(tr("已隔离记录：{items}", items=ex_txt), muted=True))


class StudyDeliverableCard(QFrame):
    """Inline study deliverable preview card with PNG plot selector, CSV preview, and folder shortcut."""

    _LEGACY_LABEL_MAP = {
        "Motor imagery 0–4 s ERD/ERS individual & group curves": "运动想象 0–4 s ERD/ERS 个人与群体曲线",
        "Motor imagery 0-4 s ERD/ERS individual & group curves": "运动想象 0–4 s ERD/ERS 个人与群体曲线",
        "One clean preprocessed .fif per subject": "每人一份干净预处理 .fif",
        "Cohort ML tensor (X, y, subjects)": "队列机器学习张量 (X, y, subjects)",
        "ERP condition & difference wave figures": "ERP 条件与差异波图",
        "Statistics long table & cohort summary": "统计长表与组汇总",
        "Word study report": "Word 研究报告",
        "Standalone MNE reproduction script": "独立 MNE 复现脚本",
    }

    @staticmethod
    def _friendly_member_label(member: dict[str, Any], multi_task: bool) -> str:
        subj = str(member.get("subject_id") or "").strip()
        raw_slot = str(member.get("slot_key") or "").strip()
        task = ""
        if "::" in raw_slot:
            parts = raw_slot.split("::", 1)
            if not subj:
                subj = parts[0].strip()
            task = parts[1].strip()
        elif not subj:
            subj = raw_slot or str(member.get("job_id") or "")
        if multi_task and task:
            return f"{subj} · {task}"
        return subj

    def __init__(self, data: dict[str, Any], parent: QWidget | None = None, *, window=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._pngs: list[Path] = []
        win_ref = window or (parent.window() if parent is not None else None)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        files = [Path(f["path"]) for f in (data.get("files") or []) if f.get("path")]
        directory = Path(data.get("directory") or (files[0].parent if files else "."))
        self._pngs = [p for p in files if p.suffix.lower() == ".png" and p.is_file()]
        csvs = [p for p in files if p.suffix.lower() == ".csv" and p.is_file()]
        sections = list(data.get("sections") or [])

        # Row 1: Clean single-line title + primary folder/refresh actions (never squished!)
        from ..i18n import get_lang as _get_lang
        _is_en = _get_lang() == "en"
        def _bi(zh: str, en: str) -> str:
            return en if _is_en else zh

        head = QHBoxLayout()
        head.setSpacing(8)
        n_runs = int(data.get("n_runs") or 0)
        n_subs = int(data.get("n_subjects") or n_runs or 0)
        title_map = {
            "mi_report": tr("个人与群体 ERD/ERS 图"),
            "study_report": tr("双任务研究报告与图表交付包"),
            "clean_raw": tr("干净预处理 .fif 交付包"),
            "tensor": tr("机器学习张量与折分交付包"),
        }
        if len(sections) > 1:
            title_txt = _bi(f"队列交付汇总（{n_subs or n_runs} 位受试者 · {len(sections)} 类产物）", f"Cohort Delivery ({n_subs or n_runs} subjects · {len(sections)} items)")
        else:
            base_title = title_map.get(str(data.get("export_type") or ""), tr("研究交付包"))
            scope_tag = tr("队列交付汇总（{n} 条）", n=n_runs) if data.get("scope") == "cohort" else ""
            title_txt = f"{scope_tag} · {base_title}" if scope_tag else base_title
        title_lbl = _mk_label(title_txt, bold=True)
        title_lbl.setWordWrap(False)
        head.addWidget(title_lbl, 1)

        if hasattr(win_ref, "refresh_session_deliverables"):
            refresh_btn = QPushButton(tr("核对并刷新交付"))
            refresh_btn.setObjectName("ghost")
            refresh_btn.setCursor(Qt.PointingHandCursor)
            refresh_btn.clicked.connect(win_ref.refresh_session_deliverables)
            head.addWidget(refresh_btn)
        open_btn = QPushButton(tr("打开交付目录"))
        open_btn.setObjectName("soft")
        open_btn.setCursor(Qt.PointingHandCursor)
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))))
        head.addWidget(open_btn)
        root.addLayout(head)

        # Row 2: Compact metadata strip on left + clean member workbench jump on right
        meta_row = QHBoxLayout()
        meta_row.setSpacing(10)
        meta_bits = [tr("共 {n} 个文件", n=len(files))]
        if fp_hash := str(data.get("cohort_fingerprint") or "").strip():
            meta_bits.append(tr("指纹 {fp}", fp=fp_hash[:8]))
        meta_lbl = _mk_label(" · ".join(meta_bits), muted=True)
        meta_lbl.setWordWrap(False)
        meta_row.addWidget(meta_lbl)
        meta_row.addStretch(1)

        members = [m for m in data.get("adopted_members", []) if m.get("job_id")]
        if members and hasattr(win_ref, "open_delivery_member"):
            tasks_seen = {
                str(m.get("slot_key") or "").split("::", 1)[1]
                for m in members
                if "::" in str(m.get("slot_key") or "")
            }
            multi_task = len(tasks_seen) > 1
            choices = QComboBox()
            choices.setMinimumWidth(110)
            choices.setMaximumWidth(180)
            for member in members:
                choices.addItem(self._friendly_member_label(member, multi_task), member["job_id"])
            from .chat_layout import install_wheel_guard
            install_wheel_guard(choices)
            meta_row.addWidget(choices)
            inspect = QPushButton(_bi("去工作台精看 →", "Open in Workbench →"))
            inspect.setObjectName("ghost")
            inspect.setCursor(Qt.PointingHandCursor)
            inspect.clicked.connect(lambda: win_ref.open_delivery_member(choices.currentData(), self))
            meta_row.addWidget(inspect)
        root.addLayout(meta_row)

        # Multi-section cohort deliverable list (clean full-width rows, zero narrow wrapping!)
        if sections:
            sec_box = QFrame()
            sec_box.setObjectName("resultKpi")
            sv = QVBoxLayout(sec_box)
            sv.setContentsMargins(12, 8, 12, 8)
            sv.setSpacing(6)
            for idx_s, sec in enumerate(sections):
                if idx_s > 0:
                    div = QFrame()
                    div.setFrameShape(QFrame.HLine)
                    div.setFixedHeight(1)
                    div.setStyleSheet("background: rgba(148, 163, 184, 0.16); border: none;")
                    sv.addWidget(div)
                srow = QHBoxLayout()
                srow.setSpacing(10)
                raw_lbl = str(sec.get("label") or sec.get("export_type") or "")
                disp_lbl = self._LEGACY_LABEL_MAP.get(raw_lbl, raw_lbl)
                lbl_w = _mk_label(f"✓  {disp_lbl}", bold=True)
                lbl_w.setWordWrap(False)
                srow.addWidget(lbl_w, 1)
                cnt_w = _mk_label(tr("{n} 个文件", n=int(sec.get("n_files") or 0)), muted=True)
                cnt_w.setWordWrap(False)
                srow.addWidget(cnt_w)
                sec_dir = sec.get("directory") or str(directory)
                sbtn = QPushButton(tr("打开文件夹"))
                sbtn.setObjectName("ghost")
                sbtn.setCursor(Qt.PointingHandCursor)
                sbtn.clicked.connect(lambda _=False, p=sec_dir: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
                srow.addWidget(sbtn)
                sv.addLayout(srow)
            root.addWidget(sec_box)

        # Inline PNG figure switcher + preview
        if self._pngs:
            ctrl = QHBoxLayout()
            ctrl.setSpacing(8)
            pv_lbl = _mk_label(tr("图件预览"), muted=True)
            pv_lbl.setWordWrap(False)
            ctrl.addWidget(pv_lbl)
            self._combo = QComboBox()
            for p in self._pngs:
                self._combo.addItem(p.name, str(p))
            from .chat_layout import install_wheel_guard
            install_wheel_guard(self._combo)
            ctrl.addWidget(self._combo, 1)
            open_img_btn = QPushButton(tr("原图打开"))
            open_img_btn.setObjectName("ghost")
            open_img_btn.setCursor(Qt.PointingHandCursor)
            open_img_btn.clicked.connect(self._open_current_png)
            ctrl.addWidget(open_img_btn)
            root.addLayout(ctrl)

            self._img_label = QLabel()
            self._img_label.setAlignment(Qt.AlignCenter)
            self._img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self._img_label.setMinimumHeight(180)
            root.addWidget(self._img_label)
            self._combo.currentIndexChanged.connect(self._render_current_png)
            self._render_current_png()

        # Inline CSV table preview (first 8 rows)
        if csvs:
            try:
                import pandas as pd
                df = pd.read_csv(csvs[0], nrows=8)
                if not df.empty:
                    root.addWidget(_mk_label(tr("指标表预览（{name}，前 {n} 行）", name=csvs[0].name, n=len(df)), muted=True))
                    tbl = QTableWidget(len(df), len(df.columns))
                    tbl.setHorizontalHeaderLabels([str(c) for c in df.columns])
                    tbl.setEditTriggers(QTableWidget.NoEditTriggers)
                    tbl.verticalHeader().setVisible(False)
                    for r_i in range(len(df)):
                        for c_i, col in enumerate(df.columns):
                            tbl.setItem(r_i, c_i, QTableWidgetItem(str(df.iloc[r_i, c_i])))
                    tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
                    tbl.setFixedHeight(min(220, tbl.horizontalHeader().sizeHint().height() + 8 + len(df) * 28))
                    root.addWidget(tbl)
            except Exception:
                pass

        # Compact manifest strip
        if files:
            names = ", ".join(p.name for p in files[:6]) + (f" …（另 {len(files) - 6} 个文件）" if len(files) > 6 else "")
            manifest_lbl = _mk_label(tr("产物清单：{names}", names=names), muted=True)
            manifest_lbl.setToolTip("\n".join(p.name for p in files))
            root.addWidget(manifest_lbl)

    def _render_current_png(self) -> None:
        if not self._pngs:
            return
        idx = max(0, self._combo.currentIndex())
        p = self._pngs[idx]
        pix = QPixmap(str(p))
        if not pix.isNull():
            avail_w = (self.width() - 40) if self.width() > 260 else 760
            target_w = max(360, min(920, avail_w))
            scaled = pix.scaled(target_w, 460, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self._img_label.setPixmap(scaled)

    def _open_current_png(self) -> None:
        if not self._pngs:
            return
        idx = max(0, self._combo.currentIndex())
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._pngs[idx])))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pngs:
            self._render_current_png()


class CohortReviewCard(QFrame):
    """Unified inline cohort review card with stable identity: updates in-place without jumping focus or losing unsaved checkboxes."""

    def __init__(self, window, session_id: str, gate: str, cards: list[dict[str, Any]], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._window = window
        self._session_id = session_id
        self._gate = gate
        self._card_ids: list[str] = []
        self._cards_by_id: dict[str, dict[str, Any]] = {}
        self._buttons_by_id: dict[str, QPushButton] = {}
        self._pages_by_id: dict[str, QWidget] = {}
        self._active_card_id: str | None = None

        from PySide6.QtWidgets import QStackedWidget

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        head = QHBoxLayout()
        self._title_lbl = _mk_label("", bold=True)
        head.addWidget(self._title_lbl)
        head.addStretch(1)
        self._toggle = QPushButton()
        self._toggle.setObjectName("ghost")
        self._toggle.setCheckable(True)
        head.addWidget(self._toggle)
        root.addLayout(head)
        self._body = QWidget()
        root.addWidget(self._body)
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)

        from PySide6.QtWidgets import QComboBox
        self._task_filter = QComboBox()
        self._task_filter.currentIndexChanged.connect(self._filter_tasks)
        self._card_tasks = {}
        body.addWidget(self._task_filter)
        self._pills_lay = QHBoxLayout()
        self._pills_lay.setSpacing(6)
        self._pills_lay.addStretch(1)
        body.addLayout(self._pills_lay)

        self._stack = QStackedWidget()
        body.addWidget(self._stack)
        self._toggle.toggled.connect(self._update_expanded)
        self.set_expanded(gate != "stats_decisions")
        self.sync_cards(cards)

    def set_expanded(self, expanded):
        self._toggle.blockSignals(True)
        self._toggle.setChecked(expanded)
        self._toggle.blockSignals(False)
        self._update_expanded(expanded)

    def _update_expanded(self, expanded):
        self._toggle.setText(tr("收起明细 ▾") if expanded else tr("展开明细 ▸"))
        self._body.setVisible(expanded)
        if expanded:
            self._filter_tasks()

    def reveal_job(self, job_id=None):
        card = next((c for c in self._cards_by_id.values() if c.get("job_id") == job_id), None)
        if job_id and card is None:
            return False
        self.set_expanded(True)
        if card:
            cid = card["card_id"]
            self._task_filter.setCurrentIndex(self._task_filter.findData(self._card_tasks[cid]))
            self.select_card(cid)
        return True

    def _display_for_card(self, card: dict[str, Any], idx: int) -> str:
        from ..application.wizard import record_display_name
        jid = card.get("job_id")
        if jid and getattr(self._window, "store", None) and self._window.store.exists(jid):
            cfg = self._window.store.load_config(jid) or {}
            job = self._window.store.load_job(jid) or {}
            ident = cfg.get("identity") or {}
            return record_display_name(job.get("input_root") or "", task=cfg.get("task"), subject_id=ident.get("subject_id"))
        return str(jid or f"#{idx + 1}")

    def sync_cards(self, cards: list[dict[str, Any]]) -> None:
        """Update pending cards in-place, preserving active selection and uncommitted child checkboxes."""
        from .chat_timeline import gate_label

        new_ids = [str(c.get("card_id") or "") for c in cards if c.get("card_id")]
        new_map = {str(c["card_id"]): c for c in cards if c.get("card_id")}


        for cid in list(self._card_ids):
            if cid not in new_map:
                btn = self._buttons_by_id.pop(cid, None)
                if btn is not None:
                    self._pills_lay.removeWidget(btn)
                    btn.hide()
                    btn.deleteLater()
                page = self._pages_by_id.pop(cid, None)
                if page is not None:
                    self._stack.removeWidget(page)
                    page.hide()
                    page.deleteLater()
                self._cards_by_id.pop(cid, None)

        for idx, cid in enumerate(new_ids):
            card = new_map[cid]
            self._cards_by_id[cid] = card
            if cid not in self._buttons_by_id:
                jid = card.get('job_id')
                self._card_tasks[cid] = str((self._window.store.load_config(jid) or {}).get('task') or '') if jid and self._window.store.exists(jid) else ''
                btn = QPushButton(self._display_for_card(card, idx))
                btn.setObjectName("journalPill")
                btn.setCheckable(True)
                btn.setCursor(Qt.PointingHandCursor)
                btn.clicked.connect(lambda _=False, target=cid: self.select_card(target))
                insert_pos = max(0, self._pills_lay.count() - 1)
                self._pills_lay.insertWidget(insert_pos, btn)
                self._buttons_by_id[cid] = btn


        self._card_ids = new_ids
        tasks = list(dict.fromkeys(self._card_tasks[c] for c in new_ids))
        self._task_filter.blockSignals(True)
        previous = self._task_filter.currentData()
        self._task_filter.clear()
        for task in tasks:
            self._task_filter.addItem(f"{task or '—'} ({sum(self._card_tasks[c]==task for c in new_ids)})", task)
        self._task_filter.setCurrentIndex(max(0,self._task_filter.findData(previous)))
        self._task_filter.blockSignals(False)
        self._task_filter.setVisible(len(tasks)>1)
        self._title_lbl.setText(tr("队列行内复核 · {gate}（待审 {n} 条）", gate=gate_label(self._gate), n=len(new_ids)))

        if not new_ids:
            self._active_card_id = None
            return
        self._filter_tasks()

    def _filter_tasks(self):
        visible = [cid for cid in self._card_ids if self._card_tasks[cid] == self._task_filter.currentData()]
        for cid in self._card_ids:
            self._buttons_by_id[cid].setVisible(cid in visible)
        if visible and self._toggle.isChecked():
            self.select_card(self._active_card_id if self._active_card_id in visible else visible[0])

    @property
    def _buttons(self) -> list[QPushButton]:
        return [self._buttons_by_id[cid] for cid in self._card_ids if cid in self._buttons_by_id]

    def select_card(self, card_id: str) -> None:
        if card_id not in self._cards_by_id:
            return
        if card_id not in self._pages_by_id:
            from .chat_timeline import decision_card
            page = decision_card(self._window, self._session_id, self._cards_by_id[card_id],
                                 on_defer=lambda: self.set_expanded(False))
            self._pages_by_id[card_id] = page
            self._stack.addWidget(page)
        self._active_card_id = card_id
        self._stack.setCurrentWidget(self._pages_by_id[card_id])
        for cid, btn in self._buttons_by_id.items():
            btn.setChecked(cid == card_id)

    def select_index(self, idx: int) -> None:
        if not self._card_ids:
            return
        i = max(0, min(int(idx), len(self._card_ids) - 1))
        self.select_card(self._card_ids[i])


class SignedReceiptsCard(QFrame):
    """Collapsible receipt card grouping multiple settled review decisions."""

    def __init__(self, cards: list[dict[str, Any]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("decisionCard")
        self._cards: list[dict[str, Any]] = []
        self._expanded = False

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        self._summary_lbl = _mk_label("", bold=True)
        self._summary_lbl.setWordWrap(False)
        head.addWidget(self._summary_lbl, 1)

        self._toggle_btn = QPushButton(tr("展开明细 ▸"))
        self._toggle_btn.setObjectName("ghost")
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.clicked.connect(self._toggle_details)
        head.addWidget(self._toggle_btn)
        root.addLayout(head)

        self._body = QWidget()
        self._body_lay = QVBoxLayout(self._body)
        self._body_lay.setContentsMargins(0, 2, 0, 0)
        self._body_lay.setSpacing(4)
        self._body.setVisible(False)
        root.addWidget(self._body)

        self.sync_cards(cards)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def _toggle_details(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self._body.setVisible(self._expanded)
        self._toggle_btn.setText(tr("收起明细 ▾") if self._expanded else tr("展开明细 ▸"))

    def sync_cards(self, cards: list[dict[str, Any]]) -> None:
        from .chat_timeline import gate_label

        self._cards = [dict(c) for c in cards]
        gate_counts: dict[str, int] = {}
        for c in self._cards:
            g = str(c.get("gate") or "")
            gate_counts[g] = gate_counts.get(g, 0) + 1
        summary = "、".join(
            tr("{gate} {n} 项", gate=gate_label(g), n=cnt)
            for g, cnt in gate_counts.items()
        )
        self._summary_lbl.setText(
            tr("已完成人工审签（共 {n} 条：{summary}）", n=len(self._cards), summary=summary)
        )

        while self._body_lay.count():
            item = self._body_lay.takeAt(0)
            w = item.widget() if item else None
            if w is not None:
                w.hide()
                w.deleteLater()

        for c in self._cards:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(8)
            title = str(c.get("title") or "").strip()
            g_lbl = gate_label(str(c.get("gate") or ""))
            status = str(c.get("status") or "")
            status_txt = tr("已人工审签") if status == "acted" else tr("上游已变化，请重新复核。")
            desc = f"{title} · {g_lbl} — {status_txt}" if title else f"{g_lbl} — {status_txt}"
            left = _mk_label(desc)
            left.setWordWrap(False)
            rl.addWidget(left, 1)
            jid = str(c.get("job_id") or "").strip()
            if jid:
                right = _mk_label(jid, muted=True)
                right.setWordWrap(False)
                rl.addWidget(right)
            self._body_lay.addWidget(row)

        self._body.setVisible(self._expanded)
        self._toggle_btn.setText(tr("收起明细 ▾") if self._expanded else tr("展开明细 ▸"))


class AskDecisionCard(QFrame):
    """Collect a single structured decision covering 1-4 questions in one turn."""

    def __init__(self, payload, submit, parent=None):
        from PySide6.QtWidgets import QButtonGroup, QCheckBox, QRadioButton, QLineEdit
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        self.groups = []

        settled = list(payload.get("settled_summary") or [])
        if settled:
            settled_box = QFrame()
            settled_box.setObjectName("resultKpi")
            sv = QVBoxLayout(settled_box)
            sv.setContentsMargins(10, 8, 10, 8)
            sv.setSpacing(4)
            for item in settled:
                sv.addWidget(_mk_label(f"✓ {item}", muted=True))
            root.addWidget(settled_box)

        for idx_q, question in enumerate(payload["questions"], 1):
            q_title = f"{idx_q}. {question['question']}" if len(payload["questions"]) > 1 else question["question"]
            root.addWidget(_mk_label(q_title, bold=True))
            group = QButtonGroup(self)
            group.setExclusive(not question.get("multiple"))
            for option in question["options"]:
                lbl = option["label"]
                if option.get("recommended") and "推荐" not in lbl and "Recommended" not in lbl:
                    lbl = f"{lbl}（推荐）"
                button = (QRadioButton if group.exclusive() else QCheckBox)(lbl)
                button.setProperty("option_id", option["id"])
                button.setCursor(Qt.PointingHandCursor)
                if option.get("description"):
                    button.setToolTip(option["description"])
                group.addButton(button)
                button.setChecked(bool(option.get("recommended", False)))
                root.addWidget(button)
                if option.get("description"):
                    desc = _mk_label(f"    {option['description']}", muted=True)
                    root.addWidget(desc)
            custom = QLineEdit() if question.get("allow_custom") else None
            if custom is not None:
                custom.setPlaceholderText(tr("自行补充说明…"))
                root.addWidget(custom)
            self.groups.append((question, group, custom))

        self._err_lbl = _mk_label("", muted=True)
        self._err_lbl.hide()
        root.addWidget(self._err_lbl)

        btn_row = QHBoxLayout()
        self.confirm = QPushButton(tr("确认并继续"))
        self.confirm.setObjectName("primary")
        self.confirm.setCursor(Qt.PointingHandCursor)
        btn_row.addWidget(self.confirm)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        def accept():
            answers = {}
            for question, group, custom in self.groups:
                selection = [b.property("option_id") for b in group.buttons() if b.isChecked()]
                other = custom.text().strip() if custom is not None else ""
                if not selection and not other:
                    self._err_lbl.setText(question["question"])
                    self._err_lbl.show()
                    return
                answers[question["id"]] = {"options": selection if not other or question.get("multiple") else [], "custom": other}
            self._err_lbl.hide()
            if submit(answers):
                self.setEnabled(False)
        self.confirm.clicked.connect(accept)


class ChoiceCard(QFrame):
    """Clickable option card rendered below agent clarification replies."""

    def __init__(
        self,
        choices: list[dict[str, Any]],
        window=None,
        parent: QWidget | None = None,
        *,
        active_tokens: set[str] | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)
        self._hint_lbl = _mk_label(tr("请点击选择一项直接继续（或直接在下方输入补充说明）"), bold=True)
        root.addWidget(self._hint_lbl)

        self.buttons: list[QPushButton] = []
        self._button_specs: list[tuple[QPushButton, str, str]] = []
        for idx, ch in enumerate(choices or []):
            cap = str(ch.get("label") or ch.get("reply_text") or "").strip()
            reply_txt = str(ch.get("reply_text") or cap).strip()
            if not cap:
                continue
            btn = QPushButton(cap)
            btn.setObjectName("primary" if idx == 0 else "soft")
            btn.setCursor(Qt.PointingHandCursor)

            def _pick(_=False, txt=reply_txt):
                if window is not None and hasattr(window, "chat_input") and hasattr(window, "chat_send"):
                    window.chat_input.setPlainText(txt)
                    window.chat_send()

            btn.clicked.connect(_pick)
            root.addWidget(btn)
            if ch.get("description"):
                root.addWidget(_mk_label(str(ch["description"]), muted=True))
            self.buttons.append(btn)
            self._button_specs.append((btn, cap, reply_txt))
        self._custom_btn: QPushButton | None = None
        if window is not None and hasattr(window, "chat_input"):
            custom_row = QHBoxLayout()
            custom = QPushButton(tr("自行补充说明…"))
            custom.setObjectName("ghost")
            custom.setCursor(Qt.PointingHandCursor)
            custom.clicked.connect(window.chat_input.setFocus)
            custom_row.addWidget(custom)
            custom_row.addStretch(1)
            root.addLayout(custom_row)
            self._custom_btn = custom
        if active_tokens is not None:
            self.sync_active_tokens(active_tokens)

    @staticmethod
    def _extract_token(reply_txt: str) -> str | None:
        s = str(reply_txt or "").strip()
        for prefix in ("确认并启动 ", "执行已确认方案 "):
            if s.startswith(prefix):
                tok = s[len(prefix):].strip()
                if tok:
                    return tok
        return None

    def sync_active_tokens(self, active_tokens: set[str]) -> None:
        any_token_btn = False
        any_active = False
        for btn, base_cap, reply_txt in self._button_specs:
            tok = self._extract_token(reply_txt)
            if tok is None:
                continue
            any_token_btn = True
            alive = tok in active_tokens
            if alive:
                any_active = True
            btn.setEnabled(alive)
            btn.setText(base_cap if alive else tr("✓ {label}（已确认）", label=base_cap))
        if any_token_btn and not any_active:
            self._hint_lbl.setText(tr("✓ 该确认项已完成"))
            if self._custom_btn is not None:
                self._custom_btn.hide()


