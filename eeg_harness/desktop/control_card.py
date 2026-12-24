# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Inline, persistent stale-version choices; no modal dialogs."""

from uuid import uuid4
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QDoubleSpinBox,
)
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from ..control.context import inspect_context
from ..control.dispatcher import (
    submit_action,
    latest_card,
    resolve_card,
    task_status,
    confirm_version,
)
from ..control.policy import ERP


class ControlCard(QWidget):
    conflictFound = Signal()
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.jid = None
        self.refs = None
        self.conflict = None
        self.task = None
        root = QVBoxLayout(self)
        self.info = QLabel()
        self._info_source = N_("差异波 · 选择研究记录后读取已确认条件")
        self._info_fmt = {}
        self._retranslate_info()
        install_i18n().bind_refresh(self, self._retranslate_info)
        root.addWidget(self.info)
        self.info.setWordWrap(True)
        line = QHBoxLayout()
        root.addLayout(line)
        self.a, self.b, self.ch = QComboBox(), QComboBox(), QComboBox()
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        for label, box in [
            (N_("条件"), self.a),
            (N_("减"), self.b),
            (N_("电极"), self.ch),
            (N_("从 ms"), self.lo),
            (N_("到 ms"), self.hi),
        ]:
            caption = QLabel()
            install_i18n().bind_text(caption, label)  # i18n: dynamic
            line.addWidget(caption)
            line.addWidget(box)
        line = QHBoxLayout()
        root.addLayout(line)

        def button(label, fn):
            b = QPushButton()
            install_i18n().bind_text(b, label)  # i18n: dynamic
            line.addWidget(b)
            b.clicked.connect(lambda: self.safe(fn))
            return b

        button(N_("读取当前版本"), self.refresh)
        self.confirm = button(N_("确认当前分段版本"), self.approve)
        self.confirm.hide()
        button(N_("计算差异波"), self.submit)
        self.open = button(N_("查看结果图"), self.open_result)
        self.open.hide()
        self.pin = button(N_("锁定旧版继续"), lambda: self.resolve("pin"))
        self.new = button(N_("基于新版重确认"), lambda: self.resolve("refresh"))
        self.pin.hide()
        self.new.hide()
        button(N_("查看裁决记录"), self.history)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.safe(self.poll))
        self.timer.start(900)

    def _set_info(self, source, **fmt):
        self._info_source, self._info_fmt = source, fmt
        self._retranslate_info()

    def _retranslate_info(self):
        if self._info_source is not None:
            self.info.setText(tr(self._info_source, **self._info_fmt))  # i18n: dynamic
        if getattr(self, "_has_history", None) is False:
            self.history_label.setText(tr("暂无裁决记录"))

    def safe(self, fn):
        try:
            fn()
        except (ValueError, RuntimeError, OSError, KeyError) as e:
            self._info_source = None
            self.info.setText(str(e))

    def history(self):
        if not self.host.cur:
            return
        from ..control.dispatcher import journal

        with journal(self.host.store, self.host.cur) as db:
            items = db.execute(
                "SELECT id,request,state,resolution FROM commands ORDER BY rowid DESC LIMIT 12"
            ).fetchall()
        import json

        self._has_history = bool(items)
        self.history_label = getattr(self, "history_label", None) or QLabel()
        self.layout().addWidget(self.history_label)
        self.history_label.setWordWrap(True)
        self.history_label.setText(
            "\n".join(
                f"{r['id'][:13]} · {json.loads(r['request'])['refs']['epochs_id']} · "
                f"{r['state']} · {json.loads(r['request']).get('resolution_id') or r['resolution'] or ''}"
                for r in items
            )
            or tr("暂无裁决记录")
        )

    def reset(self):
        if getattr(self, "history_label", None):
            self.history_label.clear()
        self._has_history = None
        self.conflict = self.refs = self.task = None
        self.jid = self.host.cur
        self.pin.hide()
        self.new.hide()
        self.confirm.hide()
        self.open.hide()
        self._set_info(N_("差异波 · 点击读取当前版本"))
        for box in (self.a, self.b, self.ch):
            box.clear()

    def refresh(self):
        self.reset()
        if not self.jid:
            return
        from ..control.context import project

        c, _, labels, channels = project(self.host.store, self.jid)
        self.refs = c["refs"]
        for box, opts in [(self.a, labels), (self.b, labels), (self.ch, channels)]:
            box.addItem(tr("请选择"), None)
            install_i18n().bind_combo_labels(box, {None: "请选择"})
            for k, v in opts.items():
                box.addItem(v, k)
        from ..control.drafts import difference_draft

        prompt = getattr(self.host, "chat_input", None)
        pair = (
            difference_draft(prompt.toPlainText(), c)["params"].get("conditions")
            if prompt
            else None
        )
        if pair:
            self.a.setCurrentIndex(self.a.findData(pair[0]))
            self.b.setCurrentIndex(self.b.findData(pair[1]))
        if c["time_ms"]:
            for spin in (self.lo, self.hi):
                spin.setRange(*c["time_ms"])
            self.lo.setValue(max(0, c["time_ms"][0]))
            self.hi.setValue(min(300, c["time_ms"][1]))
        self.confirm.setVisible(
            bool(self.refs["epochs_id"] and not c["epoch_reviewed"])
        )
        source = N_("当前分段：{epochs} · 已复核") if c["epoch_reviewed"] else N_("当前分段：{epochs} · 请核对映射与分段")
        self._set_info(source, epochs=self.refs["epochs_id"])

    def approve(self):
        if self.jid != self.host.cur or not self.refs:
            return
        confirm_version(self.host.store, self.jid, self.refs)
        self.refresh()

    def submit(self):
        if self.jid != self.host.cur or not self.refs:
            self.refresh()
            return
        p = dict(
            conditions=[self.a.currentData(), self.b.currentData()],
            channel=self.ch.currentData(),
            window_ms=[self.lo.value(), self.hi.value()],
        )
        from ..core.objects import object_hash

        res = submit_action(
            self.host.store,
            self.jid,
            ERP,
            p,
            self.refs,
            object_hash([ERP, p, self.refs]),
        )
        self.task = res["task_id"]
        self.open.hide()
        self._info_source = None
        self.info.setText(str(res))
        self.poll()

    def poll(self):
        if self.host.cur != self.jid:
            self.reset()
        if not self.jid:
            return
        conflict = latest_card(self.host.store, self.jid)
        if conflict:
            folder = self.host.store.job_dir(self.jid)
            deps = [
                folder / "job.json",
                folder / "artifacts.json",
                folder / "effective_config.json",
                *(folder / "review").glob("*.json"),
                *(folder / "work" / "overlays").glob("*.json"),
            ]
            stamp = (
                conflict["task_id"],
                tuple(p.stat().st_mtime_ns for p in deps if p.exists()),
            )
            if getattr(self, "stamp", None) != stamp:
                from ..control.context import project

                current, _, labels, channels = project(self.host.store, self.jid)
                self.stamp = stamp
                self.card_display = (current["refs"], labels, channels)
            conflict["current_refs"], labels, channels = self.card_display
            first_seen = not self.conflict or self.conflict["task_id"] != conflict["task_id"]
            self.conflict = conflict
            old = conflict["expected_refs"]["epochs_id"]
            now = conflict["current_refs"]["epochs_id"]
            args = conflict["request"]["params"]
            pair = " − ".join(
                labels.get(k, k)
                for k in args.get("conditions", [])
                if isinstance(k, str)
            )
            self._set_info(
                N_("提交已停止：看到的版本 {old}，当前版本 {now}。\n{pair} · {channel} · {window} ms。决定将被记录。"), old=old, now=now, pair=pair, channel=channels.get(args.get("channel")) or tr("电极待选"), window=args.get("window_ms")
            )
            self.pin.show()
            self.new.show()
            if first_seen:
                self.conflictFound.emit()
            return
        self.pin.hide()
        self.new.hide()
        if self.conflict:
            closed = task_status(self.host.store, self.jid, self.conflict["task_id"])
            self.task = closed["resolution"]
            self.conflict = None
        if self.task:
            r = task_status(self.host.store, self.jid, self.task)
            if r["state"] == "completed":
                self.result = r["result_id"]
                self.open.show()
                self._set_info(N_("差异波已完成：{result}"), result=self.result[:16])
                self.task = None
            elif r["state"] not in ("queued", "running"):
                self._info_source = None
                self.info.setText(str(r))
                self.task = None

    def resolve(self, choice):
        if self.jid != self.host.cur or not self.conflict:
            return
        r = resolve_card(
            self.host.store,
            self.jid,
            self.conflict["task_id"],
            choice,
            self.conflict["current_refs"],
        )
        self.task = r["task_id"]
        self.conflict = None
        self.poll()

    def open_result(self):
        if self.jid == self.host.cur:
            self.host.open_path_viewer(
                str(
                    self.host.store.job_dir(self.jid)
                    / "control"
                    / (self.result + ".png")
                )
            )
