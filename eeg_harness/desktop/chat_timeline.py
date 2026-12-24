# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Project and reconcile a conversation without borrowing the selected job."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import json
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QCheckBox,
    QDoubleSpinBox,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFileDialog,
    QSizePolicy,
)
from ..i18n import N_, get_lang, tr, localized_job_error
from .i18n_qt import install as install_i18n
from .chat_figures import FigureStrip

GATES = {
    "review_intake": N_("事件与通道"),
    "review_ica": N_("ICA 成分"),
    "review_autoreject": N_("坏试次建议"),
    "review_epochs": N_("分段版本"),
    "review_eog": N_("去眼电"),
    "review_wide_stats": N_("宽表统计"),
    "stats_decisions": N_("统计方案"),
    "report_final": N_("报告"),
    "cohort_stats_confirm": N_("队列统计确认"),
    "study_triage": N_("异常记录分诊"),
    "study_mapping": N_("任务映射核对"),
}


def gate_label(code):
    source = GATES.get(code)
    return tr(source) if source else code  # i18n: dynamic


@dataclass
class RunCardModel:
    job_id: str
    record: str
    snap: dict
    receipt: dict | None = None

    @property
    def pending(self):
        if self.state != "awaiting_review":
            return None
        return next(
            (r for r in self.snap.get("reviews", []) if r["decision"] == "pending"),
            None,
        )

    @property
    def state(self):
        return self.snap["job"]["state"]


@dataclass
class TurnModel:
    message: dict
    runs: list


class TimelineReader:
    """Reuse display snapshots only. Actions always re-read JobStore."""

    def __init__(self, store):
        self.store = store
        self.cached = {}

    def snapshot(self, jid):
        root = self.store.job_dir(jid)
        paths = sorted(
            [
                *root.glob("*.json"),
                *root.glob("events.jsonl"),
                *(root / "review").glob("*.json"),
            ]
        )

        def stamp(p):
            st = p.stat()
            return (p.name, st.st_size, st.st_mtime_ns)

        version = tuple(stamp(p) for p in paths)
        if jid not in self.cached or self.cached[jid][0] != version:
            self.cached[jid] = (version, self.store.snapshot(jid))
        return self.cached[jid][1]


def build_session_timeline(session, store):
    msgs = session.get("messages", [])
    groups = defaultdict(list)
    legacy = []
    known = {m["message_id"] for m in msgs}
    from ..application.wizard import record_display_name
    for r in session.get("runs", []):
        jid = r["job_id"]
        try:
            snap = store.snapshot(jid)
        except FileNotFoundError:
            snap = {"job": {"state": "missing"}}
        raw_path = r.get("input_root") or ""
        cfg = snap.get("config") or {}
        ident = cfg.get("identity") or {}
        subj_id = str(ident.get("subject_id") or "")
        task_id = str(cfg.get("task") or "")
        fname = Path(raw_path).name if raw_path else ""
        stem = Path(raw_path).stem.lower() if raw_path else ""
        if subj_id or stem in {"record", "data", "eeg", "raw", "recording", "signal"}:
            rec_label = record_display_name(raw_path, task=task_id, subject_id=subj_id)
        else:
            rec_label = fname or jid
        model = RunCardModel(jid, rec_label, snap)
        (
            groups[r["trigger_message_id"]]
            if r.get("trigger_message_id") in known
            else legacy
        ).append(model)
    turns = []
    for msg in msgs:
        runs = groups[msg["message_id"]]
        # Older sessions saved an extra assistant bubble immediately after the owning turn.
        if (turns and turns[-1].runs and msg.get("role") == "agent" and
                msg.get("text", "").startswith(("已检查实际输入，并在当前对话创建 ", "Checked the actual inputs and created "))):
            for run in turns[-1].runs:
                run.receipt = {"legacy_text": msg["text"]}
            continue
        for run in runs:
            run.receipt = msg.get("receipt")
        turns.append(TurnModel(msg, runs))
    return turns, legacy


def render_chat_markdown(text: str) -> str:
    """Safely render lightweight Markdown (bold, inline code, headings, lists) into Qt RichText HTML."""
    import html as _html
    import re as _re

    raw = _html.unescape(str(text or ""))
    lines = raw.splitlines()
    out_parts: list[str] = []
    in_list = False

    def _fmt_inline(s: str) -> str:
        esc = _html.escape(s)
        esc = _re.sub(
            r"`([^`\n]+)`",
            r"<code style='background:rgba(148,163,184,0.18); padding:1px 4px; border-radius:4px;'>\1</code>",
            esc,
        )
        esc = _re.sub(r"\*\*([^\*\n]+)\*\*", r"<b>\1</b>", esc)
        return esc

    cursor = 0
    while cursor < len(lines):
        line = lines[cursor]
        cursor += 1
        stripped = line.strip()
        is_table = ("|" in stripped and cursor < len(lines) and
                    _re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", lines[cursor]))
        if stripped.startswith(("```", ">")) or stripped == "---" or is_table:
            if in_list:
                out_parts.append("</ul>")
                in_list = False
            if stripped.startswith("```"):
                code = []
                while cursor < len(lines) and not lines[cursor].strip().startswith("```"):
                    code.append(lines[cursor])
                    cursor += 1
                cursor += 1
                out_parts.append("<pre>" + _html.escape("\n".join(code)) + "</pre>")
            elif is_table:
                rows = [stripped]
                cursor += 1
                while cursor < len(lines) and "|" in lines[cursor]:
                    rows.append(lines[cursor].strip())
                    cursor += 1
                out_parts.append('<table cellspacing="2" cellpadding="4">')
                for index, row in enumerate(rows):
                    tag = "td" if index else "th"
                    cells = row.strip("|").split("|")
                    out_parts.append("<tr>" + "".join(f"<{tag}>{_fmt_inline(cell.strip())}</{tag}>" for cell in cells) + "</tr>")
                out_parts.append("</table>")
            elif stripped == "---":
                out_parts.append("<hr>")
            else:
                out_parts.append("<blockquote>" + _fmt_inline(stripped[1:].strip()) + "</blockquote>")
            continue
        if not stripped:
            if in_list:
                out_parts.append("</ul>")
                in_list = False
            out_parts.append("<div style='height:6px;'></div>")
            continue
        warning = _re.search(r"cohort_schema_drift\s*[:：]\s*(.*)", stripped)
        if warning:
            if in_list:
                out_parts.append("</ul>")
                in_list = False
            prefix = stripped[:warning.start()].strip()
            if prefix:
                out_parts.append("<p>" + _fmt_inline(prefix) + "</p>")
            out_parts.append("<blockquote><b>⚠ " + _fmt_inline(warning[1]) + "</b></blockquote>")
            continue
        hm = _re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if hm:
            if in_list:
                out_parts.append("</ul>")
                in_list = False
            out_parts.append(f"<p style='margin:6px 0 3px 0; font-weight:600;'>{_fmt_inline(hm.group(2))}</p>")
            continue
        bm = _re.match(r"^[-*•]\s+(.+)$", stripped)
        if bm:
            if not in_list:
                out_parts.append("<ul style='margin:3px 0 4px 16px; padding:0;'>")
                in_list = True
            out_parts.append(f"<li style='margin:2px 0;'>{_fmt_inline(bm.group(1))}</li>")
            continue
        nm = _re.match(r"^(\d+)[.、)）]\s+(.+)$", stripped)
        if nm:
            if in_list:
                out_parts.append("</ul>")
                in_list = False
            out_parts.append(f"<p style='margin:3px 0 3px 6px;'><b>{nm.group(1)}.</b> {_fmt_inline(nm.group(2))}</p>")
            continue
        if in_list:
            out_parts.append("</ul>")
            in_list = False
        out_parts.append(f"<p style='margin:3px 0; line-height:1.55;'>{_fmt_inline(stripped)}</p>")

    if in_list:
        out_parts.append("</ul>")
    return "".join(out_parts)


def markdown_label(text: str = "") -> QLabel:
    lab = QLabel()
    lab.setTextFormat(Qt.RichText)
    lab.setWordWrap(True)
    lab.setText(render_chat_markdown(text))
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


def label(text="", bold=False):
    lab = QLabel()
    lab.setTextFormat(Qt.PlainText)
    lab.setWordWrap(True)
    lab.setText(text)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if bold:
        f = lab.font()
        f.setBold(True)
        lab.setFont(f)
    return lab


def _eh_avatar() -> QLabel:
    av = QLabel("EH")
    av.setObjectName("ehAvatar")
    av.setAlignment(Qt.AlignCenter)
    av.setFixedSize(26, 26)
    av.setProperty("appearanceFixedSize", [26, 26])
    return av


def receipt_lines(receipt):
    lines = []
    if receipt.get("legacy_text"):
        lines.append(receipt["legacy_text"])
    elif receipt:
        lines.append(tr("已检查实际输入，并在当前对话创建 {count} 次独立执行。旧执行与结果保持不变。", count=receipt["count"]))
        lines.append((tr("\n计划来源：模型辅助拟定。") if receipt["model_assisted"] else tr("\n计划来源：本地规则。")).strip())
        lines.extend(receipt.get("notices", []))
    return lines


class RunCard(QFrame):
    def __init__(self, w, model):
        super().__init__()
        self.setObjectName("runCard")
        self.w = w
        self.model = model
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)
        outer.addWidget(_eh_avatar(), 0, Qt.AlignTop)

        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        outer.addLayout(body, 1)

        # Tier 2: collapsible single-line process fold bar
        fold = QFrame()
        fold.setObjectName("procFold")
        fv = QVBoxLayout(fold)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(8, 3, 8, 3)
        head.setSpacing(6)
        self.toggle = QPushButton()
        self.toggle.setObjectName("timelineToggle")
        self.toggle.setCheckable(True)
        self.toggle.setCursor(Qt.PointingHandCursor)
        head.addWidget(self.toggle, 1)
        self.job_badge = QLabel(model.job_id[-10:], objectName="monoHint")
        head.addWidget(self.job_badge)
        self.job_badge.hide()
        details = QPushButton()
        install_i18n().bind_text(details, "追溯")
        details.setObjectName("journalLink")
        details.setCursor(Qt.PointingHandCursor)
        details.clicked.connect(lambda: w._show_details(model.job_id))
        head.addWidget(details)
        fv.addLayout(head)

        self.log = label()
        self.log.setObjectName("procLog")
        self.log.hide()
        fv.addWidget(self.log)
        self.toggle.toggled.connect(self.log.setVisible)
        self.toggle.toggled.connect(self._sync_toggle_chevron)
        body.addWidget(fold)

        # Tier 3: concise conclusion & identity
        self.title = label(bold=True)
        self.title.setObjectName("journalHeadline")
        body.addWidget(self.title)
        self.identity = label()
        self.identity.setObjectName("journalMeta")
        body.addWidget(self.identity)

        self.kpis = QFrame()
        self.kpis.setObjectName("resultKpis")
        grid = QHBoxLayout(self.kpis)
        grid.setContentsMargins(0, 0, 0, 0)
        self.kpi_values = []
        for title in (N_("试次保留率"), N_("有效试次"), N_("待复核"), N_("执行进度")):
            tile = QFrame(objectName="resultKpi")
            tile_layout = QVBoxLayout(tile)
            caption = label()
            install_i18n().bind_text(caption, title)  # i18n: dynamic
            value = QPushButton() if title == "执行进度" else label(bold=True)
            if isinstance(value, QPushButton):
                value.clicked.connect(lambda: self.w.open_gate_card(self.w.cur_session,{"job_id":self.model.job_id}))
            tile_layout.addWidget(caption)
            tile_layout.addWidget(value)
            grid.addWidget(tile, 1)
            self.kpi_values.append(value)
        body.addWidget(self.kpis)

        variants = QHBoxLayout()
        self.processing_choices = QFrame()
        self.processing_choices.setLayout(variants)
        self.filter_choice = QPushButton()
        self.reference_choice = QPushButton()
        for button in (self.filter_choice, self.reference_choice):
            button.setObjectName("journalLink")
            variants.addWidget(button)
        variants.addStretch(1)
        from PySide6.QtWidgets import QMenu
        filters = QMenu(self.filter_choice)
        for low, high in ((.1, 30), (1, 40)):
            patch = {"filter": {"l_freq": low, "h_freq": high}}
            filters.addAction(f"{low:g}–{high:g} Hz", lambda checked=False, p=patch: w.fork_processing(p, model.job_id))
        self.filter_choice.setMenu(filters)
        references = QMenu(self.reference_choice)
        for pair in (("M1", "M2"), ("TP9", "TP10")):
            patch = {"reference": "linked_mastoids", "reference_channels": list(pair)}
            references.addAction(" / ".join(pair), lambda checked=False, p=patch: w.fork_processing(p, model.job_id))
        self.reference_choice.setMenu(references)
        body.addWidget(self.processing_choices)
        from .protocol_dialog import save_protocol
        self.save_flow = QPushButton(objectName="journalLink")
        install_i18n().bind_text(self.save_flow, "把这次分析存为我的流程")
        self.save_flow.clicked.connect(lambda: save_protocol(w, self.model.job_id))
        body.addWidget(self.save_flow, 0, Qt.AlignLeft)

        # Tier 4: inline scientific figure card
        self.fig = FigureStrip(w, model.job_id)
        body.addWidget(self.fig)

        # Primary CTA when awaiting review or runnable
        self.inline = QWidget()
        self.inline.setLayout(QVBoxLayout())
        body.addWidget(self.inline)
        cta_row = QHBoxLayout()
        cta_row.setContentsMargins(0, 0, 0, 0)
        cta_row.setSpacing(8)
        self.primary = QPushButton()
        self.primary.setObjectName("primary")
        self.primary.setCursor(Qt.PointingHandCursor)
        cta_row.addWidget(self.primary, 0, Qt.AlignLeft)
        self.primary.clicked.connect(self.advance)
        self.undo_ica_btn = QPushButton(tr("撤销剔除 / 重新选择成分"))
        self.undo_ica_btn.setObjectName("soft")
        self.undo_ica_btn.setCursor(Qt.PointingHandCursor)
        self.undo_ica_btn.clicked.connect(lambda _=False: self.w.undo_ica_removal(self.model.job_id))
        self.undo_ica_btn.hide()
        cta_row.addWidget(self.undo_ica_btn, 0, Qt.AlignLeft)
        cta_row.addStretch(1)
        body.addLayout(cta_row)
        self.update_model(model)
        install_i18n().bind_refresh(self, lambda owner: owner.update_model(owner.model))

    def _sync_toggle_chevron(self, on: bool):
        txt = self.toggle.text()
        if txt.startswith(("› ", "∨ ")):
            self.toggle.setText(("∨ " if on else "› ") + txt[2:])

    def advance(self):
        m = self.model
        if (
            self.w.worker
            or self.w._independent_preview()
            or not self.w._activate_chat_owner(m.job_id)
        ):
            return
        live = self.w.store.snapshot(m.job_id)
        pending = (
            next((r for r in live["reviews"] if r["decision"] == "pending"), None)
            if live["job"]["state"] == "awaiting_review"
            else None
        )
        if pending != m.pending or live["job"]["state"] != m.state:
            return
        if pending and pending["gate"] == "stats_decisions" and self.w._focus_stats_review(m.job_id):
            return
        if pending and pending["gate"] in {"review_autoreject", "review_ica"}:
            from .review_modal import review_jobs

            review_jobs(self.w, [m.job_id])
        else:
            self.w._wb_next_clicked()

    def update_model(self, m):
        from .app import state_label, step_description

        self.model = m
        self.save_flow.setVisible(m.state == "completed")
        s = m.snap
        gate = gate_label((m.pending or {}).get("gate")) or tr("人工决定")
        steps = s.get("plan", {}).get("steps", [])
        events = s.get("events", [])
        done = len(
            set(s["job"].get("completed_steps", [])) & {st["id"] for st in steps}
        )
        self.title.setText(
            tr("等待人工核对{gate}", gate=gate)
            if m.pending
            else {
                "completed": tr("本轮执行已完成"),
                "created": tr("计划已就绪，可以开始执行"),
                "failed": localized_job_error(s["job"]) or tr("执行失败"),
                "missing": tr("历史任务文件缺失"),
            }.get(m.state, state_label(m.state))
        )
        facts = []
        if m.pending and m.pending["gate"] == "review_intake":
            prop = m.pending.get("proposal") or {}
            counts = (prop.get("counts") or {}).get(prop.get("source"), {})
            if isinstance(counts, dict) and counts:
                facts.append(
                    tr("事件：{counts}", counts=" / ".join(f"{k} ({v})" for k, v in counts.items()))
                )
        self.identity.setText(" · ".join(filter(None, [m.record, *facts])))
        manifest = [a for a in s.get("manifest", {}).get("artifacts", [])
                    if not a.get("meta", {}).get("superseded")]
        latest_epochs = next((a.get("meta", {}) for a in reversed(manifest) if a["kind"] == "epochs"), {})
        after_review = not m.pending or m.pending.get("gate") == "report_final"
        trials = latest_epochs.get("n_epochs")
        conditions = latest_epochs.get("condition_counts") or {}
        anchors = latest_epochs.get("n_anchor_events")
        if anchors is None:
            eq_meta = next((a.get("meta", {}) for a in reversed(manifest) if a.get("step") == "epoch_quality"), {})
            anchors = eq_meta.get("matched") or eq_meta.get("n_anchor_events")
        if trials is not None and anchors:
            rate = f"{trials / anchors:.0%}"
        elif conditions:
            rate = tr("{n} 条件", n=len(conditions))
        else:
            rate = f"{round(done * 100 / len(steps))}%" if steps else tr("就绪")
        if trials is None:
            trials_text = str(sum(conditions.values())) if conditions else tr("{n} 步", n=done)
        else:
            trials_text = str(trials)
        pending_count = sum(review.get("decision") == "pending" for review in s.get("reviews", []))
        progress = f"{done}/{len(steps)}" if steps else tr("就绪")
        for target, value in zip(self.kpi_values, (rate, trials_text, str(pending_count), progress)):
            target.setText(str(value))
        self.kpis.setVisible(bool(after_review and latest_epochs))
        if after_review and isinstance(trials, int) and trials and conditions:
            self.title.setText(tr("已得到 {conditions} 个条件的 EEG 结果，保留 {trials} 个试次。",
                                  conditions=len(conditions), trials=trials))
        config = s.get("config") or {}
        filtering = config.get("filter") or {}
        self.filter_choice.setText(f"{filtering.get('l_freq', '—')}–{filtering.get('h_freq', '—')} Hz")
        self.reference_choice.setText(tr("全脑平均参考") if config.get("reference") == "average"
                                      else " / ".join(config.get("reference_channels") or []) or tr("重参考"))
        self.processing_choices.setVisible(bool(after_review and latest_epochs and config))
        self.processing_choices.setEnabled(not self.w.worker and not self.w._independent_preview())
        prefix = "∨ " if self.toggle.isChecked() else "› "
        self.toggle.setText(
            prefix + tr("执行过程 · {done}/{total} 步 · {gates} 个复核点", done=done, total=len(steps), gates=sum(bool(st.get("gate")) for st in steps))
        )
        lines = receipt_lines(m.receipt or {})
        self.log.setText(
            "\n".join(
                lines + [
                    f"{i}. {step_description(st['name'])}"
                    for i, st in enumerate(steps, 1)
                ]
                + [
                    f"{e.get('ts', '')[:19].replace('T', ' ')}  {e['action']}  {e.get('target', '')}"
                    for e in events
                ]
            )
        )
        self.fig.update_rows(
            [
                a
                for a in s.get("manifest", {}).get("artifacts", [])
                if not a.get("meta", {}).get("superseded")
            ], (m.pending or {}).get("gate"), m.state
        )
        first = next(
            (gate_label(st.get("gate")) for st in steps if st.get("gate")), None
        )
        paused = any(
            (r.get("applied") or {}).get("pause_after_reject")
            for r in s.get("reviews", [])
        )
        self.primary.setText(
            tr("打开{gate}复核", gate=gate)
            if m.pending
            else (
                tr("查看驳回决定")
                if paused
                else (
                    tr("查看失败原因")
                    if m.state == "failed"
                    else tr("运行到{gate}复核", gate=first) if first else tr("继续执行")
                )
            )
        )
        self.primary.setVisible(m.state not in {"completed", "cancelled", "missing"})
        self.primary.setEnabled(not self.w.worker and not self.w._independent_preview())
        decided_ica = any(
            r.get("gate") == "review_ica" and r.get("decision") in {"accept", "modify"}
            for r in s.get("reviews", [])
        )
        has_ica_fit = any(
            a.get("kind") == "ica_fit"
            for a in s.get("manifest", {}).get("artifacts", [])
        )
        self.undo_ica_btn.setText(tr("撤销剔除 / 重新选择成分"))
        self.undo_ica_btn.setVisible(bool(decided_ica and has_ica_fit and m.state != "missing"))
        self.undo_ica_btn.setEnabled(not self.w.worker and not self.w._independent_preview())
        from .intake_card import update_intake
        update_intake(self,m)


class StarterCard(QFrame):
    def __init__(self, title: str, desc: str, callback):
        super().__init__()
        self.callback = callback
        self.setObjectName("starterCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)
        t_lbl = QLabel()
        t_lbl.setObjectName("starterTitle")
        t_lbl.setWordWrap(True)
        t_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        d_lbl = QLabel()
        d_lbl.setObjectName("starterDesc")
        d_lbl.setWordWrap(True)
        d_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
        from .i18n_qt import install as install_i18n

        bridge = install_i18n()
        bridge.bind_text(t_lbl, title)  # i18n: dynamic (cards are N_() marked)
        bridge.bind_text(d_lbl, desc)  # i18n: dynamic (cards are N_() marked)
        lay.addWidget(t_lbl)
        lay.addWidget(d_lbl)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.callback()
        super().mouseReleaseEvent(event)


def empty(w):
    frame = QFrame()
    frame.setObjectName("journalEmpty")
    v = QVBoxLayout(frame)
    v.setContentsMargins(20, 44, 20, 16)
    v.setSpacing(12)

    mark = QLabel("EH")
    mark.setObjectName("emptyBrandMark")
    mark.setAlignment(Qt.AlignCenter)
    mark.setFixedSize(44, 44)
    mark.setProperty("appearanceFixedSize", [44, 44])
    v.addWidget(mark, 0, Qt.AlignHCenter)

    hero = QLabel()
    hero.setObjectName("journalHero")
    hero.setAlignment(Qt.AlignCenter)
    hero.setWordWrap(True)
    from .i18n_qt import install as install_i18n

    bridge = install_i18n()
    bridge.bind_text(hero, "把脑电研究流程放进可追溯的图文对话")
    v.addWidget(hero)

    sub = QLabel()
    bridge.bind_text(
        sub,
        "拖入 EDF / BDF / FIF / Curry / BIDS 目录或旧 ERP JSON，用自然语言描述目标。\n"
        "每一步计算与复核都会折叠留痕，关键波形与指标表直接呈现在对话流中。",
    )
    sub.setObjectName("journalSubHero")
    sub.setAlignment(Qt.AlignCenter)
    sub.setWordWrap(True)
    v.addWidget(sub)

    grid_host = QWidget()
    grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    grid = QGridLayout(grid_host)
    grid.setContentsMargins(24, 10, 24, 0)
    grid.setSpacing(10)

    def choose_file():
        w.chat_choose_file()
        if hasattr(w, "chat_input"):
            w.chat_input.setFocus()

    def choose_dir():
        w.chat_choose_dir()
        if hasattr(w, "chat_input"):
            w.chat_input.setFocus()

    def preview_only():
        p, _ = QFileDialog.getOpenFileName(w, tr("只读打开波形或条件 ERP 数组"))
        if p:
            w.open_path_viewer(p, embed=True, standalone=True)

    cards = [
        (
            N_("选择脑电文件开始分析"),
            N_("支持 EDF / BDF / FIF / CDT / SET，自动体检通道与事件流"),
            choose_file,
        ),
        (
            N_("批量挂载数据目录或 BIDS"),
            N_("按被试隔离建队列，单条异常不中断整批处理与汇总"),
            choose_dir,
        ),
        (
            N_("只读查看波形或条件 ERP"),
            N_("保留 条件 × 通道 × 采样点，独立预览不创建执行任务"),
            preview_only,
        ),
        (
            N_("直接进入工作台交互波形画布"),
            N_("查看波形、复核 ICA 或分析宽表"),
            lambda: w.select_view("workbench"),
        ),
    ]
    for idx, (t, d, cb) in enumerate(cards):
        grid.addWidget(StarterCard(t, d, cb), idx // 2, idx % 2)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    v.addWidget(grid_host)
    return frame


def _ask_card(w, sid, decision):
    from .cards import AskDecisionCard
    from ..runtime.decisions import answer_card

    def submit(answers):
        if w.cur_session != sid:
            return False
        reply = answer_card(w.workspace.sessions, sid, decision["card_id"], answers)
        if reply:
            w.chat_input.setPlainText(reply)
            w.chat_send()
        return bool(reply)

    return AskDecisionCard(decision, submit)


def message_widget(w, m):
    if m.get("kind") == "record_action" and m.get("action_binding"):
        binding = m["action_binding"]
        from ..tools.registry import RECORD_ACTIONS

        frame = QFrame(objectName="runCard")
        row = QHBoxLayout(frame)
        row.addWidget(label(" · ".join(filter(None, (binding["job_id"], binding["params"].get("channel")))), True), 1)
        button = QPushButton(RECORD_ACTIONS[binding["action"]].summary)
        button.clicked.connect(lambda: w.execute_workbench_action(binding))
        row.addWidget(button)
        return frame
    if m.get("kind") == "action_delivery" and m.get("target_spec"):
        spec = m["target_spec"]
        frame = QFrame(objectName="runCard")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        head = label(m.get("text") or tr("后台分析结果已就绪"), True)
        head.setObjectName("journalHeadline")
        outer.addWidget(head)
        sub_parts = [spec.get("subject_id"), spec.get("job_id"), (spec.get("view_spec") or {}).get("channel")]
        sub = label(" · ".join(str(x) for x in sub_parts if x))
        sub.setObjectName("journalMeta")
        outer.addWidget(sub)
        actions = QHBoxLayout()
        actions.addStretch(1)
        open_btn = QPushButton(tr("打开结果视图"))
        open_btn.setObjectName("primary")
        open_btn.clicked.connect(lambda _=False, s=spec: w.open_target_spec(s, embed=True, preserve_session_state=True))
        actions.addWidget(open_btn)
        if spec.get("artifact_id") and spec.get("job_id"):
            basket_btn = QPushButton(tr("入交付篮"))
            basket_btn.setObjectName("soft")
            basket_btn.clicked.connect(
                lambda _=False, s=spec: w.add_to_report_id(s["artifact_id"], s["job_id"], target_spec=s)
            )
            actions.addWidget(basket_btn)
        outer.addLayout(actions)
        return frame
    if m.get("kind") == "review_confirm_card" and isinstance(m.get("proposal"), dict):
        prop = m["proposal"]
        frame = QFrame(objectName="runCard")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        status = prop.get("status") or "pending"
        gate_txt = gate_label(prop.get("gate")) or str(prop.get("gate") or "")
        head = label(tr("待确认人工审签 · {gate}", gate=gate_txt) if status == "pending" else tr("已完成人工审签 · {gate}", gate=gate_txt), True)
        head.setObjectName("journalHeadline")
        outer.addWidget(head)
        body_lbl = label(m.get("text") or "")
        outer.addWidget(body_lbl)
        actions = QHBoxLayout()
        actions.addStretch(1)
        confirm_btn = QPushButton(tr("确认审签并继续") if status == "pending" else tr("已确认"))
        confirm_btn.setObjectName("primary")
        confirm_btn.setEnabled(status == "pending" and not w.worker)
        confirm_btn.clicked.connect(
            lambda _=False, sid=w.cur_session, mid=m.get("message_id"): w.confirm_review_proposal(sid, mid)
        )
        actions.addWidget(confirm_btn)
        outer.addLayout(actions)
        return frame
    if m.get("kind")=="protocol_preview":
        from .protocol_dialog import match_card
        return match_card(w,w.cur_session,m)
    if m.get("kind") == "patch_proposal":
        from .patch_card import widget
        return widget(w, w.cur_session, m)
    if m.get("kind") == "comparison":
        from .comparison_card import comparison_card

        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(12)
        hl.addWidget(_eh_avatar(), 0, Qt.AlignTop)
        hl.addWidget(comparison_card(json.loads(m["text"])), 1)
        return row
    if m["role"] != "user":
        try:
            data = json.loads(m["text"])
        except (ValueError, TypeError):
            data = None
        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(12)
        hl.addWidget(_eh_avatar(), 0, Qt.AlignTop)
        if isinstance(data, (dict, list)):
            from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

            box = QFrame()
            box.setObjectName("card")
            v = QVBoxLayout(box)
            v.setContentsMargins(12, 10, 12, 10)
            v.addWidget(
                label(tr("执行情况") if isinstance(data, dict) else tr("查询结果"), True)
            )
            tree = QTreeWidget()
            install_i18n().bind_headers(tree, ["项目", "结果"])
            tree.setMaximumHeight(210)
            v.addWidget(tree)
            names = {
                "facts": N_("执行事实"),
                "error": N_("失败原因"),
                "step": N_("当前步骤"),
                "warnings": N_("提示"),
                "name": N_("名称"),
                "status": N_("状态"),
                "job_id": N_("执行编号"),
                "config_hash": N_("配置指纹"),
                "state": N_("状态"),
            }

            def add(parent, obj):
                for k, value in (
                    obj.items() if isinstance(obj, dict) else enumerate(obj, 1)
                ):
                    node = QTreeWidgetItem(
                        [
                            tr(names[k]) if k in names else str(k),  # i18n: dynamic
                            (
                                ""
                                if isinstance(value, (list, dict))
                                else "—" if value is None else str(value)
                            ),
                        ]
                    )
                    parent.addChild(node)
                    if isinstance(value, (list, dict)):
                        add(node, value)

            add(tree.invisibleRootItem(), data)
            hl.addWidget(box, 1)
            return row
        col = QWidget()
        col_lay = QVBoxLayout(col)
        col_lay.setContentsMargins(0, 0, 0, 0)
        col_lay.setSpacing(10)
        text = m["text"]
        params = (m.get("plan_summary_card") or {}).get("params")
        if params:
            duplicate = tr("执行口径：{params}。", params=" · ".join(params))
            text = "\n".join(line for line in text.splitlines() if line.strip() != duplicate)
        body = markdown_label(text)
        body.setContentsMargins(0, 3, 0, 3)
        col_lay.addWidget(body)
        if m.get("intake_card_data"):
            from .cards import IntakeSummaryCard
            col_lay.addWidget(IntakeSummaryCard(m["intake_card_data"]))
        if m.get("plan_summary_card"):
            from .cards import PlanSummaryCard
            col_lay.addWidget(PlanSummaryCard(m["plan_summary_card"]))
        if m.get("deliverable_card_data"):
            from .cards import StudyDeliverableCard
            col_lay.addWidget(StudyDeliverableCard(m["deliverable_card_data"], window=w))
        if decision := m.get("ask_decision"):
            row._ask_card = _ask_card(w, w.cur_session, decision)
            col_lay.addWidget(row._ask_card)
        if m.get("clarify_choices"):
            from .cards import ChoiceCard
            act_tokens: set[str] | None = None
            if getattr(w, "cur_session", None) and getattr(w, "workspace", None):
                try:
                    cur_s = w.workspace.sessions.get(w.cur_session)
                    rstate = (cur_s.get("draft") or {}).get("runtime_state") or {}
                    act_tokens = set()
                    if isinstance(rstate.get("proposed_plan"), dict) and rstate["proposed_plan"].get("id"):
                        act_tokens.add(str(rstate["proposed_plan"]["id"]))
                    if isinstance(rstate.get("followup_proposal"), dict) and rstate["followup_proposal"].get("id"):
                        act_tokens.add(str(rstate["followup_proposal"]["id"]))
                except Exception:
                    act_tokens = None
            ccard = ChoiceCard(m["clarify_choices"], window=w, active_tokens=act_tokens)
            row._choice_card = ccard
            col_lay.addWidget(ccard)
        hl.addWidget(col, 1)
        return row
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addStretch(1)
    import html as _html
    status = {"received": "已收到插话", "applied": "插话已生效", "deferred": "等待确认插话"}.get(m.get("interjection"))
    content = _html.unescape(str(m["text"] or ""))
    bubble = w._bubble_user(content + (" · " + status if status else ""))
    bubble.setMaximumWidth(580)
    layout.addWidget(bubble)
    return row


def stats_review_summary(card):
    proposal = card.get("proposal") or {}
    fields = [(tr("统计模型"), proposal.get("model")), (tr("校正"), proposal.get("correction")),
              (tr("FDR 家族"), proposal.get("fdr")), (tr("方案指纹"), (card.get("evidence") or {}).get("spec_hash"))]
    lines = [f"{name} · {value}" for name, value in fields if value]
    lines.extend(str(item) for item in proposal.get("prespecified") or [])
    if proposal.get("protocol"):
        lines.append(json.dumps(proposal["protocol"], ensure_ascii=False, indent=2))
    return "\n".join(lines) or tr("尚未生成分析规格")


class _IcaChoice(QCheckBox):
    def __init__(self, caption, index, controller):
        super().__init__(caption)
        self.index = index
        self.controller = controller
        self.setChecked(index in controller.exclude_set)
        self.clicked.connect(self._choose)
        controller.selectionChanged.connect(self._sync)

    def _choose(self, checked):
        self.controller.set_excluded(self.index, checked)

    def _sync(self, selection):
        self.setChecked(self.index in selection)
        if self.isChecked():
            self.show()


def decision_card(window, session_id, card, *, on_defer=None):
    from PySide6.QtGui import QPixmap
    from ..application.wizard import record_display_name

    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)

    jid = card.get("job_id")
    gate = card["gate"]
    rec_title = ""
    if jid and getattr(window, "store", None) and window.store.exists(jid):
        cfg = window.store.load_config(jid) or {}
        job = window.store.load_job(jid) or {}
        ident = cfg.get("identity") or {}
        rec_title = record_display_name(
            job.get("input_root") or "",
            task=cfg.get("task"),
            subject_id=ident.get("subject_id"),
        )
    header_txt = f"{rec_title} · {gate_label(gate)}" if rec_title else gate_label(gate)
    head_row = QHBoxLayout()
    head_lbl = label(header_txt, bold=True)
    head_lbl.setWordWrap(False)
    head_row.addWidget(head_lbl, 1)
    if jid:
        jid_lbl = label(str(jid))
        jid_lbl.setWordWrap(False)
        jid_lbl.setObjectName("journalMeta")
        head_row.addWidget(jid_lbl)
    layout.addLayout(head_row)

    if card["status"] != "pending":
        if card.get("receipt", {}).get("review_level") == "policy_automated":
            layout.addWidget(label(tr("已按授权策略放行")))
        else:
            layout.addWidget(label(tr("已人工审签") if card["status"] == "acted" else tr("上游产物已变化，请重新复核。")))
        return frame

    if gate == "stats_decisions":
        layout.addWidget(label(stats_review_summary(card)))
        actions = QHBoxLayout()
        for title, decision in ((tr("按当前方案继续"), "accept"), (tr("暂不批准"), "reject")):
            button = QPushButton(title)
            button.setObjectName("primary" if decision == "accept" else "ghost")
            button.clicked.connect(lambda checked=False, value=decision:
                                   window.submit_inline_review(session_id, card, {}, decision=value))
            actions.addWidget(button)
        later = QPushButton(tr("稍后处理"))
        later.clicked.connect(on_defer or (lambda: window.statusBar().showMessage(tr("已保留待复核状态，可稍后继续。"), 5000)))
        actions.addWidget(later)
        actions.addStretch(1)
        layout.addLayout(actions)
        return frame

    if gate == "cohort_stats_confirm":
        from ..application.sessions import CommandRegistry
        rows = list(card["evidence"]["bindings"].values())
        toggle = QPushButton(tr("{subs} 位受试者 · {runs} 条任务", subs=len({r["subject"] for r in rows}), runs=len(rows)) + "   ▸")
        toggle.setCheckable(True)
        layout.addWidget(toggle)
        details = QWidget()
        layout.addWidget(details)
        layout = QVBoxLayout(details)
        details.hide()
        toggle.toggled.connect(details.setVisible)
        frame.expand_stats = lambda: toggle.setChecked(True)
        from ..runtime.agent_loop import parameter_rows
        groups = {}
        for row in rows:
            task = row.get("task") or "—"
            protocol = row.get("protocol") or {}
            key = (task, json.dumps(protocol, sort_keys=True, ensure_ascii=False))
            groups.setdefault(key, []).append(str(row.get("subject") or "—"))
        for (task, encoded), subjects in groups.items():
            layout.addWidget(label(f"{task} · {', '.join(sorted(set(subjects)))}", bold=True))
            for field, value in parameter_rows(json.loads(encoded)):
                layout.addWidget(label(f"{field}　 {value}"))
        def decide(decision):
            try:
                CommandRegistry(window.workspace, session_id).dispatch("review.submit", {
                    "card_id":card["card_id"], "decision":decision, "actor":"user"}, card["card_id"] + decision)
            except (ValueError, OSError) as exc:
                window.statusBar().showMessage(str(exc), 8000)
                window.refresh()
                return
            window.refresh()
            if decision == "accept":
                window.refresh_session_deliverables()
        for title, action in ((tr("确认队列统计方案"), "accept"), (tr("暂不批准"), "reject")):
            button = QPushButton(title)
            button.setObjectName("primary" if action == "accept" else "ghost")
            button.clicked.connect(lambda checked=False, value=action: decide(value))
            layout.addWidget(button)
        return frame

    if gate == "study_triage":
        ev = card.get("evidence") or {}
        prop = card.get("proposal") or {}
        for item in ev.get("unreadable") or []:
            layout.addWidget(label(f"• {item.get('display_name') or item.get('record')}：{item.get('reason') or tr('无法读取')}"))
        for item in ev.get("mismatched") or []:
            layout.addWidget(label(f"• {item.get('display_name') or item.get('record')}：{item.get('reason') or tr('码不一致')}"))
        inc_n = int(ev.get("included_count") or 0)
        subs = ev.get("unique_subjects") or []
        layout.addWidget(
            label(
                tr("其余 {n} 条记录（{subs} 位受试者）体检正常，可直接继续。", n=inc_n, subs=len(subs) or inc_n)
            )
        )
        btn_row = QHBoxLayout()
        btn_go = QPushButton(prop.get("action_label") or tr("跳过异常记录并继续"))
        btn_go.setObjectName("primary")
        btn_go.setCursor(Qt.PointingHandCursor)

        def _trigger_triage():
            reply_txt = prop.get("reply_text") or tr("缺文件的跳过，码不同的先隔离，其余照跑")
            if hasattr(window, "chat_input") and hasattr(window, "chat_send"):
                window.chat_input.setPlainText(reply_txt)
                window.chat_send()

        btn_go.clicked.connect(_trigger_triage)
        btn_row.addWidget(btn_go)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return frame

    if gate == "study_mapping" or card.get("scope") == "study":
        from ..application.sessions import CommandRegistry
        if gate == "study_mapping":
            def _fmt_subs(subs):
                lines = []
                for s in subs or []:
                    t_desc = "；".join(
                        f"{t.get('task')}({t.get('record')}): " + ", ".join(f"{k}={','.join(v)}" for k, v in (t.get("event_map") or {}).items())
                        for t in (s.get("tasks") or [])
                    )
                    lines.append(f"• {s.get('id')}：{t_desc}")
                return "\n".join(lines) or "—"
            layout.addWidget(label(tr("原登记映射：\n{items}", items=_fmt_subs((card.get("evidence") or {}).get("subjects")))))
            layout.addWidget(label(tr("新提案映射：\n{items}", items=_fmt_subs((card.get("proposal") or {}).get("subjects")))))
        else:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            report = Path(card["evidence"]["directory"]) / "report.docx"
            preview = QPushButton(tr("预览草稿：{name}", name=report.name))
            preview.setObjectName("soft")
            preview.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(report))))
            layout.addWidget(preview)
        def decide_mapping(decision):
            CommandRegistry(window.workspace,session_id).dispatch("review.submit", {"card_id":card["card_id"],"decision":decision},card["card_id"]+":"+decision)
            window.refresh()
        btn_row = QHBoxLayout()
        for decision, caption in (("accept",tr("接受并签发")),("reject",tr("拒绝"))):
            button=QPushButton(caption)
            button.setObjectName("primary" if decision == "accept" else "soft")
            button.clicked.connect(lambda checked=False,d=decision: decide_mapping(d))
            btn_row.addWidget(button)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return frame

    if gate == "review_intake":
        prop = dict(card.get("proposal") or {})
        conds = prop.get("conditions") or {}
        drops = prop.get("drop") or []
        needs_epochs = True
        if jid and getattr(window, "store", None) and window.store.exists(jid):
            try:
                jplan = window.store.load_plan(jid)
                needs_epochs = any(s.name == "build_epochs" for s in (jplan.steps or []))
            except Exception:
                needs_epochs = True
        if not needs_epochs and not conds:
            prop["source"] = "continuous"
        if conds:
            c_txt = "；".join(f"{k} = {', '.join(map(str, v))}" for k, v in conds.items())
            layout.addWidget(label(tr("条件事件映射：{mapping}", mapping=c_txt)))
        elif needs_epochs:
            layout.addWidget(label(tr("⚠ 当前尚未填入事件码到实验条件的映射，请点击下方「填写事件与通道映射」补齐后继续。")))
        else:
            layout.addWidget(label(tr("当前为连续波预处理模式（无需事件分段映射），确认通道排除后即可继续。")))
        if drops:
            layout.addWidget(label(tr("排除非头皮/辅助通道：{chs}", chs="、".join(map(str, drops)))))
        btn_row = QHBoxLayout()
        if needs_epochs and not conds:
            fill_btn = QPushButton(tr("填写事件与通道映射"))
            fill_btn.setObjectName("primary")
            fill_btn.setCursor(Qt.PointingHandCursor)
            fill_btn.clicked.connect(lambda _=False: window.open_gate_card(session_id, card))
            btn_row.addWidget(fill_btn)
        else:
            ok_btn = QPushButton(tr("确认口径并继续"))
            ok_btn.setObjectName("primary")
            ok_btn.setCursor(Qt.PointingHandCursor)
            ok_btn.clicked.connect(lambda _=False: window.submit_inline_review(session_id, card, prop))
            btn_row.addWidget(ok_btn)
            edit_btn = QPushButton(tr("编辑映射/通道"))
            edit_btn.setObjectName("ghost")
            edit_btn.setCursor(Qt.PointingHandCursor)
            edit_btn.clicked.connect(lambda _=False: window.open_gate_card(session_id, card))
            btn_row.addWidget(edit_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return frame

    if gate not in {"review_ica", "review_epochs"}:
        button = QPushButton(tr("打开复核"))
        button.setObjectName("primary")
        button.clicked.connect(lambda: window.open_gate_card(session_id, card))
        layout.addWidget(button)
        return frame

    selected = set(card["proposal"].get("remove", []))
    boxes = []
    if gate == "review_ica":
        from .ica_controller import IcaReviewController

        ctrl = None
        tile_dir = None
        # Embed ICA component topomap thumbnail directly inside the inline review card
        if jid and getattr(window, "store", None) and window.store.exists(jid):
            work_dir = window.store.job_dir(jid) / "work"
            topo_candidates = [
                work_dir / "ica_components.png",
                *sorted(work_dir.glob("*ica*component*.png")),
                *sorted(work_dir.glob("ica*.png")),
            ]
            topo_path = next((p for p in topo_candidates if p.is_file()), None)
            fit_id = window.store.active_id(jid, "ica_fit")
            if fit_id and fit_id in (card.get("upstream_stamp") or {}):
                if card.get("card_id"):
                    ctrl = IcaReviewController.for_version(
                        job_id=jid, fit_artifact_id=fit_id, review_version=card["card_id"]
                    )
                    # A recommendation is not a signed removal. Reopening restores the last decision.
                    ctrl.seed_excluded(card["proposal"].get("last_removed", []))
                candidate = work_dir / "previews" / fit_id
                if candidate.is_dir():
                    tile_dir = candidate
            if tile_dir is None and topo_path is not None:
                pix = QPixmap(str(topo_path))
                if not pix.isNull():
                    img = QLabel()
                    img.setAlignment(Qt.AlignCenter)
                    img.setPixmap(pix.scaledToWidth(min(720, max(480, pix.width())), Qt.SmoothTransformation))
                    layout.addWidget(img)
        hidden = []
        ev = card.get("evidence") or {}
        req_n = ev.get("requested_n_components")
        act_n = ev.get("actual_n_components") or len(ev.get("components") or [])
        det_name = str(ev.get("detector") or "rule_based")
        def _muted(text: str) -> QLabel:
            w_lbl = label(text)
            w_lbl.setObjectName("journalMeta")
            return w_lbl

        if req_n is not None:
            req_s = f"{req_n * 100:.0f}%" if isinstance(req_n, float) and 0 < req_n < 1 else str(req_n)
            layout.addWidget(
                _muted(
                    tr("ICA 配置：要求 {req} 成分 · 实际拟合 {act} 成分 · 检测器 {det}", req=req_s, act=act_n, det=det_name),
                )
            )
        from ..application.ica_spec import ICLABEL_LABELS_ZH, recommend_from_iclabel_metrics
        components_list = list(ev.get("components", []) or [])
        suggested_set = set(card["proposal"].get("suggested_remove", card["proposal"].get("remove", [])))
        has_iclabel = any(isinstance(c.get("iclabel_probs"), dict) and c.get("iclabel_probs") for c in components_list) or det_name == "mne_icalabel"

        l0_status_lbl = _muted("")
        l0_status_lbl.hide()
        if ctrl is None:
            ctrl = IcaReviewController((jid or "", "", card.get("card_id", "")))
            ctrl.seed_excluded(sorted(selected))
        row_items: dict[int, dict] = {}
        toggle_other_btn: list[QPushButton] = []

        if has_iclabel and components_list:
            thr_cfg = dict(ev.get("iclabel_thresholds") or {})
            l0_bar = QHBoxLayout()
            l0_bar.setSpacing(6)
            l0_bar.addWidget(_muted(tr("L0 建议阈值（仅刷新建议、不重拟合）：")))
            l0_bar.addWidget(_muted(tr("肌电 ≥")))
            from .chat_layout import install_wheel_guard

            emg_spin = QDoubleSpinBox()
            emg_spin.setRange(0.0, 1.0)
            emg_spin.setSingleStep(0.05)
            emg_spin.setDecimals(2)
            emg_spin.setValue(float(thr_cfg.get("muscle artifact", 0.80)))
            install_wheel_guard(emg_spin)
            l0_bar.addWidget(emg_spin)

            l0_bar.addWidget(_muted(tr("眼电 ≥")))
            eog_spin = QDoubleSpinBox()
            eog_spin.setRange(0.0, 1.0)
            eog_spin.setSingleStep(0.05)
            eog_spin.setDecimals(2)
            eog_spin.setValue(float(thr_cfg.get("eye blink", 0.80)))
            install_wheel_guard(eog_spin)
            l0_bar.addWidget(eog_spin)

            refresh_btn = QPushButton(tr("仅刷新建议"))
            refresh_btn.setObjectName("ghost")
            refresh_btn.setCursor(Qt.PointingHandCursor)
            l0_bar.addWidget(refresh_btn)
            l0_bar.addStretch(1)
            layout.addLayout(l0_bar)
            layout.addWidget(l0_status_lbl)

        def _format_ic_text(item: dict, is_suggested: bool) -> str:
            idx = item["component"]
            lbl_raw = str(item.get("label") or "").casefold()
            prob = item.get("probability")
            probs_map = item.get("iclabel_probs") or {}
            reason_bits: list[str] = []
            if lbl_raw and prob is not None:
                zh_lbl = ICLABEL_LABELS_ZH.get(lbl_raw, lbl_raw)
                reason_bits.append(f"ICLabel: {zh_lbl} {float(prob) * 100:.0f}%")
                if isinstance(probs_map, dict) and probs_map.get("muscle artifact", 0) >= 0.25 and lbl_raw != "muscle artifact":
                    reason_bits.append(f"肌电 {float(probs_map['muscle artifact']) * 100:.0f}%")
            reason_bits.append(tr("眼电相关 {corr}", corr=round(item.get("eog_corr", 0), 2)))
            reason_bits.append(tr("峰度 {kurt}", kurt=round(item.get("kurtosis", 0), 2)))
            if is_suggested:
                reason_bits.append(tr("系统建议"))
            return tr("成分 {index} · {info}", index=idx, info=" · ".join(reason_bits))

        component_grid = QGridLayout()
        layout.addLayout(component_grid)
        for pos, item in enumerate(components_list):
            index = item["component"]
            box = _IcaChoice(_format_ic_text(item, index in suggested_set), index, ctrl)
            boxes.append((index, box))
            row_items[index] = {"item": item, "box": box}
            if tile_dir is not None and (tile_dir / f"ic-{index}.png").is_file():
                from PySide6.QtGui import QIcon
                from PySide6.QtCore import QSize
                box.setIcon(QIcon(str(tile_dir / f"ic-{index}.png")))
                box.setIconSize(QSize(60, 60))
                box.setToolTip(box.text())
                box.setText(box.text().replace(" · ", "\n", 2))
            component_grid.addWidget(box, pos // 2, pos % 2)
            if not box.isChecked() and index not in suggested_set and not item.get("flagged"):
                box.hide()
                hidden.append(box)
        if hidden:
            toggle = QPushButton(tr("其他成分（{count}）", count=len(hidden)))
            toggle.setObjectName("ghost")
            toggle.setCheckable(True)
            toggle.toggled.connect(lambda shown: [box.setVisible(shown or box.isChecked()) for box in hidden])
            layout.addWidget(toggle)
            toggle_other_btn.append(toggle)

        if has_iclabel and components_list:
            def _refresh_l0_suggestions() -> None:
                thrs = dict(ev.get("iclabel_thresholds") or {})
                thrs["muscle artifact"] = round(float(emg_spin.value()), 4)
                thrs["eye blink"] = round(float(eog_spin.value()), 4)
                new_rec, _reasons = recommend_from_iclabel_metrics(components_list, thrs)
                rec_set = set(new_rec)
                manual = ctrl.manual_indices
                ctrl.replace_excluded((rec_set - manual) | (ctrl.exclude_set & manual), user=False)
                show_all = bool(toggle_other_btn and toggle_other_btn[0].isChecked())
                hidden.clear()
                for idx_c, entry in row_items.items():
                    cbox = entry["box"]
                    is_sug = idx_c in rec_set
                    caption = _format_ic_text(entry["item"], is_sug)
                    cbox.setToolTip(caption)
                    cbox.setText(caption if cbox.icon().isNull() else caption.replace(" · ", "\n", 2))
                    highlighted = is_sug or cbox.isChecked() or entry["item"].get("flagged", False)
                    cbox.setVisible(bool(show_all or highlighted))
                    if not highlighted:
                        hidden.append(cbox)
                if toggle_other_btn:
                    toggle_other_btn[0].setText(tr("其他成分（{count}）", count=len(hidden)))
                l0_status_lbl.setText(
                    tr("已按当前阈值刷新建议（命中 {n} 个，已保留手动勾选；未重拟合）", n=len(rec_set))
                )
                l0_status_lbl.show()

            refresh_btn.clicked.connect(_refresh_l0_suggestions)
            emg_spin.valueChanged.connect(lambda _v: _refresh_l0_suggestions())
            eog_spin.valueChanged.connect(lambda _v: _refresh_l0_suggestions())
    elif gate == "review_epochs":
        ev = card.get("evidence") or {}
        sug_uids = list((card.get("proposal") or {}).get("suggested_rejected_uids") or [])
        sug_idx = list(ev.get("suggested_rejected_indices") or [])
        n_total = ev.get("n_epochs")
        qc_uv = ev.get("epoch_qc_uv") or 200.0
        qc_mode = str(ev.get("epoch_qc_mode") or "adaptive")
        def threshold_label(mode, uv):
            if mode == 'adaptive':
                return tr("自适应峰峰值 {uv} µV", uv=f"{float(uv):g}")
            return tr("固定绝对振幅 ±{uv} µV", uv=f"{float(uv):g}")
        threshold = threshold_label(qc_mode, qc_uv)
        branch_details = ev.get("branch_details") or {}
        if branch_details:
            lines = []
            for bkey, binfo in branch_details.items():
                b_bad = len(binfo.get("suggested_rejected_uids") or [])
                b_n = binfo.get("n_epochs") or "—"
                b_uv = float(binfo.get("epoch_qc_uv") or qc_uv)
                limit = threshold_label(binfo.get('epoch_qc_mode') or qc_mode, b_uv)
                lines.append(tr("分支 {branch}：共 {n} 段，建议标记 {bad} 段（{limit}）", branch=bkey, n=b_n, bad=b_bad, limit=limit))
            layout.addWidget(label("\n".join(lines)))
        elif sug_uids:
            idx_part = f"（试次编号：{', '.join(map(str, sug_idx[:12]))}）" if sug_idx else ""
            layout.addWidget(
                label(
                    tr("检测到 {bad} 个超阈值坏段（{limit}，仅标记未自动剔除）{idx}。", bad=len(sug_uids), limit=threshold, idx=idx_part)
                )
            )
        else:
            layout.addWidget(
                label(
                    tr("全部 {n} 段均通过质控（{limit}），建议全部保留。", limit=threshold, n=n_total or "—")
                )
            )

        for index, uid in enumerate(sug_uids):
            positions = (card.get('evidence') or {}).get('suggested_rejected_indices', [])
            number = positions[index] + 1 if index < len(positions) else index + 1
            checkbox = QCheckBox(tr("剔除试次 {n}", n=number))
            checkbox.setChecked(True)
            boxes.append((uid,checkbox))
            layout.addWidget(checkbox)

    def submit(keep_all: bool = False):
        if gate == "review_ica":
            edits = {"remove": [] if keep_all else [idx for idx, box in boxes if box.isChecked()]}
        else:
            if keep_all:
                edits = {"rejected_uids": []}
                if card["proposal"].get("branches"):
                    edits["branches"] = {k: {"rejected_uids": []} for k in card["proposal"]["branches"]}
            else:
                edits = {"rejected_uids": [uid for uid,box in boxes if box.isChecked()]}
                if card["proposal"].get("branches"):
                    edits["branches"] = {k: {"rejected_uids": edits["rejected_uids"] if card["evidence"].get("branch_artifacts",{}).get(k)==card["evidence"].get("artifact_id") else v} for k, v in card["proposal"]["branches"].items()}
        window.submit_inline_review(session_id, card, edits)

    btn_row = QHBoxLayout()
    button = QPushButton(tr("确认所选成分并继续") if gate == "review_ica" else tr("采纳坏段建议并继续"))
    button.setObjectName("primary")
    button.setCursor(Qt.PointingHandCursor)
    button.clicked.connect(lambda _=False: submit(False))
    btn_row.addWidget(button)

    keep_btn = QPushButton(tr("全部保留并继续"))
    keep_btn.setObjectName("soft")
    keep_btn.setCursor(Qt.PointingHandCursor)
    keep_btn.clicked.connect(lambda _=False: submit(True))
    btn_row.addWidget(keep_btn)

    if gate == "review_epochs" and jid and window.store.active_id(jid, "epochs"):
        browser = QPushButton(tr("打开完整试次浏览器"))
        browser.clicked.connect(lambda: window.open_review_epochs(session_id, card))
        layout.addWidget(browser)
    wb_btn = QPushButton(tr("去工作台精看 {record} · {gate} →", record=rec_title or jid or "", gate=gate_label(gate)))
    wb_btn.setObjectName("ghost")
    wb_btn.setCursor(Qt.PointingHandCursor)
    wb_btn.clicked.connect(lambda _=False: window.open_gate_card(session_id, card))
    btn_row.addWidget(wb_btn)
    btn_row.addStretch(1)
    layout.addLayout(btn_row)
    return frame


def reconcile(w, session):
    if not hasattr(w, "_timeline_reader"):
        w._timeline_reader = TimelineReader(w.store)
    reader = w._timeline_reader
    pending_questions = set()
    if getattr(w, "_is_golden_session", lambda: False)():
        blocks = [("golden_home", "golden_home", None)]
    else:
        allowed = {r["job_id"] for r in (session or {}).get("runs", [])}
        for old in set(reader.cached) - allowed:
            reader.cached.pop(old)
        turns, legacy = build_session_timeline(session or {}, reader)
        blocks = []
        for t in turns:
            blocks.append(("msg:" + t.message["message_id"] + t.message.get("proposal", {}).get("status", "") + t.message.get("interjection", ""), "msg", t.message))
            if len(t.runs) > 1:
                blocks.append(("batch:" + t.message["message_id"], "batch", t.runs))
            else:
                blocks.extend(("run:" + r.job_id, "run", r) for r in t.runs)
        if legacy:
            blocks.append(("legacy_header", "header", None))
            blocks.extend(("run:" + r.job_id, "run", r) for r in legacy)
        pending_by_gate: dict[str, list[dict]] = defaultdict(list)
        settled_cards: list[dict] = []
        single_cards: list[dict] = []
        inline_questions = {
            decision["card_id"] for t in turns if (decision := t.message.get("ask_decision"))
        }
        for card in (session or {}).get("pending_cards", []):
            # Questions belong to their messages, not to the review gate queue.
            # The CLI may persist the question before its message arrives.
            if card.get("kind") == "ask_decision":
                if card["status"] == "pending":
                    pending_questions.add(card["card_id"])
                    if card["card_id"] not in inline_questions:
                        blocks.append(("ask:" + card["card_id"], "ask", card))
                continue
            if card.get("status") == "pending" and card.get("gate") in {"review_ica", "review_epochs", "review_intake", "stats_decisions"} and card.get("job_id"):
                pending_by_gate[card["gate"]].append(card)
            elif card.get("status") != "pending":
                settled_cards.append(card)
            else:
                single_cards.append(card)
        for gate_name, gcards in pending_by_gate.items():
            stable_key = "cohort_review:" + str(w.cur_session) + ":" + gate_name
            if gate_name == "stats_decisions" or len(gcards) >= 2 or stable_key in w._chat_widgets:
                blocks.append((stable_key, "cohort_review", (gate_name, gcards)))
            else:
                single_cards.extend(gcards)
        if len(settled_cards) >= 2 or ("settled_receipts" in w._chat_widgets and settled_cards):
            blocks.append(("settled_receipts", "settled_receipts", settled_cards))
        else:
            single_cards.extend(settled_cards)
        for card in single_cards:
            blocks.append(("decision:" + card["card_id"] + ":" + card["status"], "decision", card))
        if not blocks:
            blocks.append(("empty_state", "empty", None))
    cache = w._chat_widgets
    lay = w.chat_flow_lay
    is_golden_flag = getattr(w, "_is_golden_session", lambda: False)()
    cur_sid = "__golden__" if is_golden_flag else (session or {}).get("session_id")
    prev_sid = getattr(w, "_timeline_session_id", None)
    if prev_sid != cur_sid:
        w._timeline_session_id = cur_sid
        # Hard-purge all widgets from the previous session so BatchCard / RunCard
        # can never linger when switching sessions or clicking "+ 新建对话".
        for k in list(cache.keys()):
            widget = cache.pop(k)
            if isinstance(widget, RunCard):
                w.session_ui_state[k] = (
                    widget.toggle.isChecked(),
                    widget.fig.tabs.currentData(),
                )
            lay.removeWidget(widget)
            widget.hide()
            if k != "golden_home":
                widget.deleteLater()
            elif hasattr(widget, "remember_state"):
                widget.remember_state()
        while lay.count():
            item = lay.takeAt(0)
            orphan = item.widget() if item else None
            if orphan is not None:
                orphan.hide()
                if orphan is not getattr(w, "golden_home", None):
                    orphan.deleteLater()
    previous_language = getattr(w, "_timeline_language", get_lang())
    w._timeline_language = get_lang()
    rebuild_messages = previous_language != get_lang()
    saved_checks = {}
    if rebuild_messages:
        for key, kind, data in blocks:
            rebuild = kind == "msg" and data.get("kind") in {"patch_proposal", "comparison"}
            if kind == "msg" and data.get("role") != "user" and data.get("kind") in (None, "text"):
                try:
                    rebuild = isinstance(json.loads(data.get("text", "")), (dict, list))
                except (TypeError, ValueError):
                    pass
            if rebuild:
                old_widget = cache.pop(key, None)
                if old_widget is not None:
                    checkbox = getattr(old_widget, "raw_checkbox", None)
                    if checkbox is not None:
                        saved_checks[key] = checkbox.isChecked()
                    lay.removeWidget(old_widget)
                    old_widget.hide()
                    old_widget.deleteLater()
    is_golden_view = len(blocks) == 1 and blocks[0][1] == "golden_home"
    if callable(getattr(w, "_apply_chat_width", None)):
        w._apply_chat_width()
    else:
        w.chat_flow.setMaximumWidth(1120 if is_golden_view else 980)
    bar = w.chat_scroll.verticalScrollBar()
    bottom = (not is_golden_view) and (prev_sid != cur_sid or bar.maximum() - bar.value() <= 48)
    anchor = None if is_golden_view else next(
        (
            (k, bar.value() - wid.y())
            for k, wid in cache.items()
            if wid.y() <= bar.value() < wid.y() + wid.height() + lay.spacing()
        ),
        None,
    )
    keys = {k for k, _, _ in blocks}
    for k in set(cache) - keys:
        widget = cache.pop(k)
        if isinstance(widget, RunCard):
            w.session_ui_state[k] = (
                widget.toggle.isChecked(),
                widget.fig.tabs.currentData(),
            )
        lay.removeWidget(widget)
        widget.hide()
        if k != "golden_home":
            widget.deleteLater()
        elif hasattr(widget, "remember_state"):
            widget.remember_state()
    primary_owner = next((
        key for key, kind, data in reversed(blocks)
        if kind == "msg" and data.get("proposal", {}).get("status") == "pending"
    ), None)
    if primary_owner is None:
        actionable_states = {"created", "awaiting_review", "failed"}
        primary_owner = next((
            key for key, kind, data in reversed(blocks)
            if (kind == "run" and data.state in actionable_states)
            or (kind == "batch" and any(run.pending for run in data))
        ), None)
    drawer_open = w.wb_conversation_toggle.isChecked()
    for i, (key, kind, data) in enumerate(blocks):
        wid = cache.get(key)
        if wid is None:
            if kind == "golden_home":
                from .golden_home import GoldenHomeWidget
                if not hasattr(w, "golden_home"):
                    w.golden_home = GoldenHomeWidget(w)
                wid = w.golden_home
                wid.show()
                wid.bind_demo(w.golden_root, w.golden_demo, w.golden_tier)
            elif kind == "run":
                wid = RunCard(w, data)
            elif kind == "batch":
                from .batch_review import BatchCard

                wid = BatchCard(w, data)
            elif kind == "cohort_review":
                from .cards import CohortReviewCard
                gate_name, gcards = data
                wid = CohortReviewCard(w, cur_sid, gate_name, gcards)
            elif kind == "settled_receipts":
                from .cards import SignedReceiptsCard

                wid = SignedReceiptsCard(data)
            elif kind == "ask":
                wid = _ask_card(w, cur_sid, data)
            elif kind == "decision":
                wid = decision_card(w,cur_sid,data)
            elif kind == "msg":
                wid = message_widget(w, data)
            elif kind == "header":
                wid = label(bold=True)
                install_i18n().bind_text(wid, "未关联的历史执行")
            else:
                wid = empty(w)
            if kind == "run" and key in w.session_ui_state:
                expanded, tab = w.session_ui_state[key]
                wid.toggle.setChecked(expanded)
                idx = wid.fig.tabs.findData(tab)
                if idx >= 0:
                    wid.fig.tabs.setCurrentIndex(idx)
            cache[key] = wid
            if key in saved_checks and getattr(wid, "raw_checkbox", None):
                wid.raw_checkbox.setChecked(saved_checks[key])
        elif kind == "golden_home":
            wid.show()
            wid.bind_demo(w.golden_root, w.golden_demo, w.golden_tier)
        elif kind == "cohort_review":
            _, gcards = data
            if hasattr(wid, "sync_cards"):
                wid.sync_cards(gcards)
        elif kind == "settled_receipts":
            if hasattr(wid, "sync_cards"):
                wid.sync_cards(data)
        elif kind in {"run", "batch"}:
            wid.update_model(data)
        elif kind == "msg" and getattr(wid, "_choice_card", None) is not None:
            rstate = ((session or {}).get("draft") or {}).get("runtime_state") or {}
            act_tokens = set()
            if isinstance(rstate.get("proposed_plan"), dict) and rstate["proposed_plan"].get("id"):
                act_tokens.add(str(rstate["proposed_plan"]["id"]))
            if isinstance(rstate.get("followup_proposal"), dict) and rstate["followup_proposal"].get("id"):
                act_tokens.add(str(rstate["followup_proposal"]["id"]))
            wid._choice_card.sync_active_tokens(act_tokens)
        if kind == "msg" and hasattr(wid, "_ask_card"):
            wid._ask_card.setEnabled(data["ask_decision"]["card_id"] in pending_questions)
        if kind == "run":
            wid.fig.view_hint.setVisible(not drawer_open)
            cta = wid.primary
        elif kind == "batch":
            cta = wid.start
        else:
            cta = getattr(wid, "confirm_button", None)
        if cta is not None:
            style = "primary" if key == primary_owner and not drawer_open else "soft"
            if cta.objectName() != style:
                cta.setObjectName(style)
                cta.style().unpolish(cta)
                cta.style().polish(cta)
        if lay.indexOf(wid) != i:
            lay.insertWidget(i, wid)
    token = w._chat_generation = getattr(w, "_chat_generation", 0) + 1
    old = bar.value()

    def restore():
        if token != w._chat_generation:
            return
        if is_golden_view:
            bar.setValue(0)
            return
        if bar.value() != old and bar.value() != bar.maximum():
            return
        if bottom:
            bar.setValue(bar.maximum())
        elif anchor and anchor[0] in cache:
            bar.setValue(cache[anchor[0]].y() + anchor[1])

    QTimer.singleShot(0, w, restore)
