# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Message-owned batch cards and background resumes independent of foreground selection."""

from collections import Counter, deque
from pathlib import Path
import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt, Signal, QThreadPool
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QDialog,
    QTableWidget,
    QTableWidgetItem,
    QMessageBox,
    QHeaderView,
    QTabWidget,
    QWidget,
    QLineEdit,
    QSizePolicy,
)
from ..core.objects import sha256_file
from ..i18n import N_, get_lang, tr, localized_job_error
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance

#: Batch filter chips in display order; the index also selects the row state.
FILTERS = (
    ("all", N_("全部")),
    ("awaiting_review", N_("待复核")),
    ("completed", N_("已完成")),
    ("failed", N_("失败")),
)


def filter_label(index, count):
    """Chip caption: translated filter name plus the number of rows it shows."""
    name = tr(FILTERS[index][1])  # i18n: dynamic (FILTERS is N_() marked)
    return f"{name} ({count})"


class BatchResumeQueue(QObject):
    updated = Signal(str)

    def __init__(self, w):
        super().__init__(w)
        self.w = w
        self.waiting = deque()
        self.current = None
        self.reasons = {}

    def enqueue(self, jid, reason=N_("已签发")):
        self.reasons[jid] = reason
        if jid not in self.waiting and jid != self.current:
            self.waiting.append(jid)
        self.start_next()

    def start_next(self):
        if self.current or not self.waiting:
            return
        if self.w.worker:
            QTimer.singleShot(200, self, self.start_next)
            return
        from .app import RunWorker
        from ..runtime.coordinator import SessionCoordinator

        jid = self.waiting.popleft()
        sid = self.w.store.load_plan(jid).parsed.get("session_id")
        if sid and SessionCoordinator(self.w.workspace, sid).is_cancelled():
            self.reasons.pop(jid, None)
            QTimer.singleShot(0, self, self.start_next)
            return
        self.current = jid
        worker = self.w.worker = RunWorker(
            self.w.runner,
            jid,
            1 if self.w.store.load_plan(jid).parsed.get("mode") == "manual" else 50,
            self,
        )
        worker.session_id = sid
        if sid:
            SessionCoordinator(self.w.workspace,sid).job_started(jid)
        worker.step_event.connect(self.w._live_step)
        worker.failed.connect(
            lambda err: self.w.statusBar().showMessage(
                tr("续跑失败：{error}", error=err[-140:]), 8000
            )
        )
        worker.finished.connect(self.finished)
        worker.start()
        self.w._refresh_chat()

    def finished(self):
        jid = self.current
        sid = self.w.worker.session_id
        self.w.worker.deleteLater()
        self.w.worker = None
        self.current = None
        self.reasons.pop(jid, None)
        self.updated.emit(jid)
        if sid:
            try:
                from ..runtime.coordinator import SessionCoordinator
                control = SessionCoordinator(self.w.workspace, sid)
                if control.is_cancelled():
                    control.change("runtime.stopped", lambda state, _: state.update(phase="stopped"))
                else:
                    pending = control.snapshot().get('pending_job_queue') or []
                    if pending:
                        QTimer.singleShot(0, self, lambda jid=pending[0]: self.enqueue(jid))
                    elif self.w.store.load_job(jid)["state"] == "completed":
                        self.w.refresh_session_deliverables(session_id=sid)
            except Exception as exc:
                self.w.statusBar().showMessage(tr("队列交付刷新提示：{error}", error=str(exc)[:140]), 8000)
        if jid == self.w.cur:
            self.w.load_snapshot()
        else:
            self.w._refresh_chat()
        self.start_next()


def eligible(rows):
    """Exclude every ambiguous participant, never silently choose a visit/fork."""
    completed = [r for r in rows if r.state == "completed"]

    def identity(r):
        x = (r.snap.get("config") or {}).get("identity") or {}
        return x.get("pseudo_id") or x.get("subject_id")

    counts = Counter(identity(r) for r in completed if identity(r))
    return completed, counts, [r for r in completed if counts[identity(r)] == 1]


def group_data(w, rows, condition, channel):
    import mne

    completed, counts, unique = eligible(rows)
    waves = []
    xs = None
    ref = None
    issues = []
    for r in completed:
        if r not in unique:
            issues.append(tr("{job}：身份缺失或有重复记录", job=r.job_id))
            continue
        arts = [
            a
            for a in r.snap["manifest"]["artifacts"]
            if a["kind"] == "evoked"
            and not a.get("meta", {}).get("superseded")
            and a["meta"].get("condition") == condition
        ]
        if len(arts) != 1:
            issues.append(tr("{job}：缺少唯一条件产物", job=r.job_id))
            continue
        a = arts[0]
        path = w.store.job_dir(r.job_id) / "work" / a["path"]
        if not path.is_file() or sha256_file(path) != a["sha256"]:
            issues.append(tr("{job}：文件缺失或指纹不符", job=r.job_id))
            continue
        e = mne.read_evokeds(path, condition=0, verbose=False)
        cfg = r.snap["config"]
        reference = (cfg.get("reference"), cfg.get("reference_stage"))
        if (
            channel not in e.ch_names
            or channel in e.info["bads"]
            or e.get_channel_types(picks=[channel]) != ["eeg"]
            or (
                xs is not None and (reference != ref or not np.array_equal(xs, e.times))
            )
        ):
            issues.append(tr("{job}：通道、参考或时间轴不一致", job=r.job_id))
            continue
        wave = e.get_data(picks=[channel])[0] * 1e6
        if not np.isfinite(wave).all():
            issues.append(tr("{job}：所选通道存在非有限数值", job=r.job_id))
            continue
        xs = e.times
        ref = reference
        waves.append(wave)
    return xs, np.asarray(waves), issues


class StatusStrip(QWidget):
    def __init__(self, host=None):
        super().__init__()
        self.host = host
        self.setFixedHeight(7)
        self.values = []

    def paintEvent(self, event):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        t = self.host.appearance.tokens if self.host else {}
        bg = t.get("CANVAS_BG", "#1B1A18")
        q.setPen(Qt.NoPen)
        q.setBrush(QColor(bg))
        q.drawRoundedRect(0, 0, self.width(), self.height(), 3, 3)
        x = 0.0
        total = sum(self.values) or 1
        palette = (
            t.get("TEAL", "#5CC098"),
            t.get("WAIT", "#E2B96F"),
            t.get("RED", "#F0806D"),
            t.get("LINE_STRONG", "#555555"),
        )
        for n, c in zip(self.values, palette):
            if n <= 0:
                continue
            end = x + self.width() * n / total
            w = max(2, round(end) - round(x) - 1)
            q.setBrush(QColor(c))
            q.drawRoundedRect(round(x), 0, w, self.height(), 3, 3)
            x = end
        q.end()


class BatchCard(QFrame):
    def __init__(self, w, models):
        super().__init__()
        self.w = w
        bridge = install_i18n()
        self.setObjectName("batchSurface")
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(10)

        self.process = QPushButton(tr("执行过程"))
        self.process.setCheckable(True)
        self.process_notes = QLabel()
        self.process_notes.setWordWrap(True)
        self.process_notes.hide()
        self.process.toggled.connect(self.process_notes.setVisible)
        v.addWidget(self.process)
        v.addWidget(self.process_notes)
        head_row = QHBoxLayout()
        head_row.setSpacing(8)
        self.title = QLabel(objectName="journalHeadline")
        bridge.bind_text(self.title, "批处理总控队列")
        head_row.addWidget(self.title)
        self.batch_badge = QLabel(objectName="chipRun")
        self.batch_badge.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        head_row.addWidget(self.batch_badge, 0, Qt.AlignVCenter)
        head_row.addStretch(1)
        self.start = QPushButton(tr("连续复核"))
        self.start.setObjectName("primary")
        self.start.setCursor(Qt.PointingHandCursor)
        head_row.addWidget(self.start)
        v.addLayout(head_row)

        self.strip = StatusStrip(w)
        v.addWidget(self.strip)
        kpis = QHBoxLayout()
        self.kpi_values = []
        for label in (N_("试次保留率"), N_("待复核"), N_("异常"), N_("执行进度")):
            card = QFrame(objectName="resultKpi")
            layout = QVBoxLayout(card)
            caption = QLabel()
            bridge.bind_text(caption, label)  # i18n: dynamic
            value = QLabel("—")
            self.kpi_values.append(value)
            layout.addWidget(caption)
            layout.addWidget(value)
            kpis.addWidget(card, 1)
        v.addLayout(kpis)
        self.summary = QLabel(objectName="journalMeta")
        v.addWidget(self.summary)

        row = QHBoxLayout()
        row.setSpacing(6)
        v.addLayout(row)
        self.filter = QComboBox()
        bridge.bind_combo(self.filter, FILTERS)  # i18n: dynamic (FILTERS is N_() marked)
        self.filter.hide()
        self._filter_names = [source for _, source in FILTERS]
        self.filter_chips = []
        for idx, name in enumerate(self._filter_names):
            chip = QPushButton(tr(name))  # i18n: dynamic (FILTERS is N_() marked)
            chip.setObjectName("journalPill")
            chip.setCheckable(True)
            chip.setChecked(idx == 0)
            chip.setCursor(Qt.PointingHandCursor)
            chip.clicked.connect(lambda _=False, i=idx: self.filter.setCurrentIndex(i))
            row.addWidget(chip)
            self.filter_chips.append(chip)
        row.addStretch(1)
        self.retry_btn = QPushButton()
        bridge.bind_text(self.retry_btn, "仅重跑失败项")
        self.retry_btn.setObjectName("journalLink")
        self.retry_btn.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.retry_btn)
        self.retry_btn.clicked.connect(self.retry)
        self.table = QTableWidget(0, 3)
        self.table.setObjectName("batchRows")
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(40)
        bridge.bind_headers(self.table, ("记录", "执行状态", "操作"))
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setColumnWidth(2, 122)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(255)
        v.addWidget(self.table)
        self.group = QPushButton()
        bridge.bind_text(self.group, "查看组平均与纳入口径")
        v.addWidget(self.group)
        from .cohort_dialog import open_cohort, statistics, export
        self.group.clicked.connect(lambda:open_cohort(self))
        self.cohort_label=QPushButton(objectName="journalLink")
        self.cohort_label.clicked.connect(self.show_ledger)
        session=self.w.workspace.sessions.get(self.w.cur_session)
        tid=next((r.get("trigger_message_id") for r in session["runs"] if r["job_id"]==models[0].job_id),None)
        self.study_id=next((m.get("study_id") for m in session["messages"] if m["message_id"]==tid),None)
        if self.study_id:
            from ..core.study import StudyStore
            self.frozen_study=StudyStore(w.store).load(self.study_id)
        self.cohort_label.setText(self._cohort_text())
        v.addWidget(self.cohort_label)
        actions=QHBoxLayout()
        v.addLayout(actions)
        self._clinical_buttons = [self.group, self.cohort_label]
        for title,fn in ((N_("进入组统计"),statistics),(N_("导出纳入宽表"),export)):
            b=QPushButton(title,objectName="journalLink")
            bridge.bind_text(b, title)  # i18n: dynamic (the pair table is N_() marked)
            actions.addWidget(b);b.clicked.connect(lambda _,f=fn:f(self))
            self._clinical_buttons.append(b)
        tensor = QPushButton(objectName="journalLink")
        bridge.bind_text(tensor, "导出这批记录的张量")
        tensor.clicked.connect(lambda: self.w.open_workbench_dl(job_ids=[model.job_id for model in self.models]))
        actions.addWidget(tensor)
        self._tensor_button = tensor
        self.tabs = QTabWidget()
        v.addWidget(self.tabs)
        self.tabs.hide()
        self.plot_version = 0
        self.signature = None
        chart = QWidget()
        cv = QVBoxLayout(chart)
        filters = QHBoxLayout()
        cv.addLayout(filters)
        self.conditions = QComboBox()
        self.channel = QLineEdit()
        bridge.bind_text(self.channel, "输入 EEG 通道名，如 Pz", prop="placeholderText")
        filters.addWidget(self.conditions)
        filters.addWidget(self.channel)
        apply = QPushButton()
        bridge.bind_text(apply, "显示组图")
        filters.addWidget(apply)
        apply.clicked.connect(self.render_group)
        from PySide6.QtWidgets import QCheckBox
        self.negativity = QCheckBox()
        bridge.bind_text(self.negativity, "负向朝上")
        self.negativity.toggled.connect(lambda _: self.retheme())
        filters.addWidget(self.negativity)
        save_figure = QPushButton()
        bridge.bind_text(save_figure, "导出图")
        def export():
            if getattr(self, "group_figure", None) is not None:
                from .workbench_style import export_figure
                export_figure(self, self.group_figure, self.w.appearance, "group-ERP.png")
        save_figure.clicked.connect(export)
        filters.addWidget(save_figure)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self._hint = None
        self._set_hint(N_("选择条件与通道以核对纳入口径"))
        cv.addWidget(self.image)
        self.audit = QLabel()
        self.audit.setWordWrap(True)
        cv.addWidget(self.audit)
        self.tabs.addTab(chart, "")
        bridge.bind_tab(self.tabs, 0, "组平均 ± SEM")
        self.qc = QLabel()
        self.qc.setWordWrap(True)
        self.tabs.addTab(self.qc, "")
        bridge.bind_tab(self.tabs, 1, "全批次 QC")
        self.refs = QTableWidget(0, 3)
        bridge.bind_headers(self.refs, ("记录", "参考方案", "参考时机"))
        self.refs.setMaximumHeight(200)
        self.tabs.addTab(self.refs, "")
        bridge.bind_tab(self.tabs, 2, "参考方案")
        self.conditions.currentIndexChanged.connect(self.invalidate)
        self.channel.textChanged.connect(self.invalidate)
        self.start.clicked.connect(self.review)
        self.filter.currentIndexChanged.connect(
            lambda *_: self.update_model(self.models)
        )
        self.update_model(models)
        connect_appearance(self, self.w.appearance, self.retheme)
        bridge.bind_refresh(self, self._retranslate)

    def _cohort_text(self):
        """Inclusion-list caption, rebuilt whenever the label has to be re-applied."""
        if not getattr(self, "study_id", None):
            return tr("尚未冻结本次纳入名单")
        members = self.frozen_study["payload"]["members"]
        return tr(
            "{study} · {subjects} 位受试者 / {records} 份记录",
            study=self.study_id,
            subjects=len({m["subject_id"] for m in members}),
            records=len(members),
        )

    def _set_hint(self, source, **fmt):
        """Put a translated hint in the plot area and remember it for re-translation."""
        self._hint = (source, fmt)
        self.image.setText(tr(source, **fmt))  # i18n: dynamic (N_() marked at each call site)

    def _retranslate(self):
        """Language switch: rebuild data-driven text, then restore a sticky hint."""
        hint = self._hint
        self.retheme()
        if hint is not None and self.image.pixmap().isNull():
            self._set_hint(hint[0], **hint[1])

    def show_ledger(self):
        from PySide6.QtWidgets import QMessageBox
        if not self.study_id:return
        payload=self.frozen_study["payload"]
        text=[
            tr(
                "纳入  {subject} / {session} · {job}",
                subject=m["subject_id"],
                session=m["session_id"] or tr("单次"),
                job=m["job_id"],
            )
            for m in payload["members"]
        ]
        text.extend(
            tr("排除  {job} · {reason}", job=m["job_id"], reason=m["reason"])
            for m in payload["excluded_members"]
        )
        QMessageBox.information(
            self,
            tr("冻结纳入账本 · {study}", study=self.study_id),
            "\n".join(text),
        )

    def retheme(self):
        self.update_model(self.models)
        if getattr(self, "last_display", None):
            version, result = self.last_display
            if version == self.plot_version:
                self.display(version, result, None)

    def _scroll_to_inline_review(self, job_id: str | None = None) -> bool:
        """Scroll to an inline CohortReviewCard in chat instead of opening a giant modal popup."""
        from .cards import CohortReviewCard
        widgets = getattr(self.w, "_chat_widgets", {}) or {}
        for wid in widgets.values():
            if isinstance(wid, CohortReviewCard) and wid.reveal_job(job_id):
                if hasattr(self.w, "chat_scroll"):
                    self.w.chat_scroll.ensureWidgetVisible(wid)
                return True
        return False

    def review(self):
        if self.w._independent_preview():
            return
        if self._scroll_to_inline_review():
            return
        from .review_modal import review_jobs
        review_jobs(
            self.w,
            [
                m.job_id
                for m in self.models
                if m.pending
                and m.pending["gate"] in {"review_ica", "review_autoreject"}
            ],
        )

    def retry(self):
        if self.w._independent_preview():
            return
        for m in self.models:
            if m.state == "failed":
                self.w.workspace.retry(self.w.cur_session, m.job_id)
                self.w.batch_resume.enqueue(m.job_id, N_("重跑"))
        self.w._refresh_chat()

    def update_model(self, models):
        from .app import state_label
        from .chat_timeline import gate_label

        from .chat_timeline import receipt_lines
        notes = receipt_lines(models[0].receipt or {}) if models else []
        self.process.setVisible(bool(notes))
        self.process_notes.setText("\n".join(notes))
        self.models = models
        counts = Counter(m.state for m in models)
        n = sum(
            1
            for m in models
            if m.pending and m.pending["gate"] in {"review_ica", "review_autoreject"}
        )
        self.start.setText(
            tr("进入连续复核队列 ({n} 条待审)", n=n) if n else tr("暂无待复核项")
        )
        self.start.setEnabled(bool(n) and not self.w._independent_preview())
        self.title.setText(tr("批处理总控队列"))
        self.batch_badge.setText(tr("{n} 条记录", n=len(models)))
        pending_n = sum(m.pending is not None for m in models)
        totals = []
        for model in models:
            assets = model.snap.get("manifest", {}).get("artifacts", [])
            evidence = next((a.get("meta", {}) for a in reversed(assets) if a["kind"] == "epochs"
                             and a.get("meta", {}).get("n_anchor_events")), None)
            if evidence:
                totals.append((evidence["n_epochs"], evidence["n_anchor_events"]))
        ratio = f"{sum(n for n, _ in totals) / sum(total for _, total in totals):.0%}" if totals else "—"
        for widget, value in zip(self.kpi_values, (ratio, pending_n, counts["failed"], f"{counts['completed']}/{len(models)}")):
            widget.setText(str(value))
        self.summary.setText(
            tr(
                "已完成 {completed}  ·  待人工复核 {pending}  ·  异常隔离 {failed}",
                completed=counts["completed"],
                pending=pending_n,
                failed=counts["failed"],
            )
        )
        chip_counts = [len(models), pending_n, counts["completed"], counts["failed"]]
        for i, chip in enumerate(self.filter_chips):
            chip.setChecked(self.filter.currentIndex() == i)
            chip.setText(filter_label(i, chip_counts[i]))
        self.retry_btn.setVisible(counts["failed"] > 0)
        vals = [
            counts["completed"],
            pending_n,
            counts["failed"],
        ]
        self.strip.values = vals + [max(0, len(models) - sum(vals))]
        self.strip.update()
        completed, subjects, _ = eligible(models)
        all_subjects = {
            ((m.snap.get("config") or {}).get("identity") or {}).get("pseudo_id")
            or ((m.snap.get("config") or {}).get("identity") or {}).get("subject_id")
            or (m.record.split(" · ")[0] if m.record else "")
            for m in models
        }
        all_subjects.discard("")
        known_sub_n = len(all_subjects) if all_subjects else len(subjects)
        self.group.setText(
            tr(
                "组图与纳入口径 · 完成 {completed} 条 / 已知独立受试者 {subjects} 位",
                completed=len(completed),
                subjects=known_sub_n,
            )
        )
        self.group.setEnabled(bool(completed))
        # Task-driven button visibility: hide clinical wide-table controls when irrelevant to the current task
        sess_now = self.w.workspace.sessions.get(self.w.cur_session) if getattr(self.w, "cur_session", None) else {}
        draft_now = (sess_now or {}).get("draft") or {}
        goal_now = str(draft_now.get("analysis_goal") or "")
        delivs_now = set(draft_now.get("requested_deliverables") or [])
        down_now = set(draft_now.get("downstream_analyses") or [])
        has_clinical = bool(
            getattr(self, "study_id", None)
            or goal_now == "erp"
            or ({"erp", "study_stats"} & down_now)
            or ({"stats_table", "erp_figures"} & delivs_now)
            or (not goal_now and not delivs_now)
        )
        for btn in getattr(self, "_clinical_buttons", []):
            btn.setVisible(has_clinical)
        if hasattr(self, "_tensor_button"):
            show_tensor = bool(("tensor" in delivs_now) or goal_now == "motor_imagery" or (not goal_now and not delivs_now))
            self._tensor_button.setVisible(show_tensor)
        state = [None, "awaiting_review", "completed", "failed"][
            self.filter.currentIndex()
        ]
        rows = sorted(
            (m for m in models if not state or m.state == state),
            key=lambda m: {"failed": 0, "awaiting_review": 1, "running": 2}.get(
                m.state, 3
            ),
        )
        self.table.setRowCount(len(rows))
        self.table.setFixedHeight(
            min(
                280,
                self.table.horizontalHeader().sizeHint().height() + 2 + len(rows) * 40,
            )
        )
        completed, subjects, units = eligible(models)
        self.qc.setText(
            tr(
                "完成记录 {completed} · 已知独立受试者 {subjects} · 待检查产物的无冲突记录 {units}",
                completed=len(completed),
                subjects=len(subjects),
                units=len(units),
            )
            + "\n"
            + "\n".join(
                f"{m.record}{'：' if get_lang() == 'zh-CN' else ': '}{localized_job_error(m.snap['job']) or state_label(m.state)}"
                for m in models
                if m.state in {"failed", "awaiting_review"}
            )
        )
        qc_rows = []
        for m in models:
            for e in reversed(m.snap.get("events", [])):
                facts = e.get("detail") or {}
                if (
                    e.get("action") == "step.finished"
                    and isinstance(facts, dict)
                    and "n_epochs" in facts
                ):
                    sent = facts.get("n_anchor_events")
                    qc_rows.append(
                        tr(
                            "{record} · 保留 {epochs} 段",
                            record=m.record,
                            epochs=facts["n_epochs"],
                        )
                        + (
                            tr(" / 送入 {anchors} 个锚点", anchors=sent)
                            if sent is not None
                            else ""
                        )
                    )
                    break
        if qc_rows:
            self.qc.setText(self.qc.text() + "\n" + "\n".join(qc_rows))
        sig = [
            (
                m.job_id,
                m.state,
                (m.snap.get("config") or {}).get("identity"),
                [
                    (a["artifact_id"], a["sha256"])
                    for a in m.snap.get("manifest", {}).get("artifacts", [])
                    if a["kind"] == "evoked" and not a.get("meta", {}).get("superseded")
                ],
            )
            for m in models
        ]
        if self.signature != sig:
            self.signature = sig
            self.invalidate()
            prev = self.conditions.currentData()
            self.conditions.blockSignals(True)
            self.conditions.clear()
            for condition in sorted({
                a["meta"]["condition"]
                for m in completed
                for a in m.snap["manifest"]["artifacts"]
                if a["kind"] == "evoked"
                and a.get("meta", {}).get("condition")
                and not a["meta"].get("superseded")
            }):
                self.conditions.addItem(condition, condition)
            previous_index = self.conditions.findData(prev)
            if previous_index >= 0:
                self.conditions.setCurrentIndex(previous_index)
            self.conditions.blockSignals(False)
            self.refs.setRowCount(len(models))
            for i, m in enumerate(models):
                cfg = m.snap.get("config") or {}
                for j, val in enumerate(
                    [
                        m.record,
                        cfg.get("reference") or tr("未登记"),
                        cfg.get("reference_stage") or tr("未登记"),
                    ]
                ):
                    self.refs.setItem(i, j, QTableWidgetItem(str(val)))
            if self.tabs.isVisible() and self.channel.text().strip():
                self.render_group()
        for i, m in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(m.record or m.job_id))
            q = self.w.batch_resume
            if q.current == m.job_id:
                status = tr("续跑中")
            elif m.job_id in q.waiting:
                status = tr(
                    "{reason}，等待运行",
                    reason=tr(q.reasons.get(m.job_id, N_("已签发"))),  # i18n: dynamic (N_() source)
                )
            else:
                status = gate_label((m.pending or {}).get("gate")) or state_label(m.state)
            item = QTableWidgetItem(status)
            item.setToolTip(localized_job_error(m.snap["job"]) or m.job_id)
            item.setForeground(
                QColor(
                    self.w.appearance.tokens[
                        {
                            "failed": "RED",
                            "awaiting_review": "WAIT",
                            "completed": "TEAL",
                        }.get(m.state, "BODY")
                    ]
                )
            )
            self.table.setItem(i, 1, item)
            reviewable = m.pending and m.pending["gate"] in {
                "review_ica",
                "review_autoreject",
            }
            b = QPushButton(tr("复核") if m.pending else tr("查看"))
            b.setObjectName("journalLink")

            def open_row(_, m=m, reviewable=reviewable):
                if m.pending and self._scroll_to_inline_review(m.job_id):
                    return
                if reviewable:
                    from .review_modal import review_jobs

                    review_jobs(self.w, [m.job_id])
                elif (
                    m.pending
                    and not self.w._independent_preview()
                    and self.w._activate_chat_owner(m.job_id)
                ):
                    self.w._wb_next_clicked()
                else:
                    self.w._show_details(m.job_id)

            figures = [item for item in m.snap.get("manifest", {}).get("artifacts", [])
                       if item["kind"] in {"epochs", "evoked"} and not item.get("meta", {}).get("superseded")]
            if figures and not m.pending:
                artifact = next((item for item in reversed(figures) if item["kind"] == "evoked"), figures[-1])
                b.setText(tr("看图"))
                b.clicked.connect(lambda _, owner=m.job_id, path=artifact["path"]: self.w.open_path_viewer(
                    str(self.w.store.job_dir(owner) / "work" / path), embed=True, standalone=owner != self.w.cur))
            else:
                b.clicked.connect(open_row)
            self.table.setCellWidget(i, 2, b)

    def invalidate(self, *_):
        self.group_figure = None
        self.plot_version += 1
        self.image.clear()
        self._set_hint(N_("按当前条件核对后显示"))
        self.audit.clear()

    def plot(self):
        self.tabs.setVisible(self.tabs.isHidden())

    def render_group(self):
        from .review_modal import Loader

        cond = self.conditions.currentData()
        ch = self.channel.text().strip()
        self.invalidate()
        if not cond or not ch:
            return
        self._set_hint(N_("核对产物与独立受试者…"))
        w, models = self.w, list(self.models)
        sid=getattr(self,"study_id",None)
        if not sid:
            self._set_hint(N_("请先冻结本次纳入名单"))
            return
        from ..core.study import StudyStore
        from ..application.study_series import series
        def load():
            times,rows=series(StudyStore(w.store),sid,cond,ch)
            return times,np.asarray([y for _,y in rows]),[],[m["session_id"] or tr("单访视") for m,_ in rows]
        worker = Loader(self.plot_version,load)
        worker.signals.ready.connect(self.display)
        QThreadPool.globalInstance().start(worker)

    def display(self, version, result, error):
        if self.plot_version != version:
            return
        if error:
            self._set_hint(N_("无法生成组图：{error}"), error=error)
            return
        self.last_display = (version, result)
        x,y,issues=result[:3]
        visits=result[3] if len(result)>3 else [tr("单访视")]*len(y)
        self.audit.setText(
            tr("纳入当前组图：{n} 份记录。", n=len(y))
            + (" · " + "；".join(issues) if issues else "")
        )
        if not len(y):
            self._set_hint(N_("无符合口径的数据"))
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from .workbench_style import style_canvas

        fig = Figure(figsize=(7, 2.7), dpi=110, layout="constrained")
        agg = FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot(x * 1000, y.T, alpha=0.22, color="#548da5")
        for visit in dict.fromkeys(visits):
            part=y[np.asarray(visits)==visit]
            avg=part.mean(axis=0)
            line,=ax.plot(x*1000,avg,label=f"{visit} (n={len(part)})")
            if len(part)>1:
                sem=part.std(axis=0,ddof=1)/np.sqrt(len(part))
                ax.fill_between(x*1000,avg-sem,avg+sem,color=line.get_color(),alpha=.2)
        ax.legend()
        ax.set(xlabel=tr("时间 (ms)"), ylabel=self.channel.text() + " (µV)")
        if self.negativity.isChecked():
            ax.invert_yaxis()
        self.group_figure = fig
        style_canvas(fig, self.w.appearance.tokens)
        agg.draw()
        buf = np.asarray(agg.buffer_rgba())
        image = QImage(
            buf.data, buf.shape[1], buf.shape[0], buf.strides[0], QImage.Format_RGBA8888
        ).copy()
        self.image.setPixmap(
            QPixmap.fromImage(image).scaled(
                max(240, self.width() - 54),
                245,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )
        self._hint = None
