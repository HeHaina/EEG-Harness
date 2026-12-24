# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json
from PySide6.QtWidgets import QLabel, QComboBox, QFormLayout, QPushButton, QWidget
from ..core.objects import sha256_file
from ..i18n import get_lang, tr
from .i18n_qt import install as install_i18n


def is_simple_intake(p, e):
    live = {s: counts for s, counts in e.get("counts", {}).items() if counts}
    return (
        len(live) == 1
        and p.get("source") in live
        and len(live[p["source"]]) <= 4
        and not any(p.get(k) for k in ("rename", "rules", "bad_intervals_s"))
        and not e.get("bids_bad_channels")
        and not e.get("continuous_windows")
        and not e.get("continuous_only")
        and set(p.get("drop", []))
        <= {r["name"] for r in e["channels"] if r["type"] == "stim"}
        and all(
            sum(c in codes for codes in p.get("conditions", {}).values()) <= 1
            for c in live[p["source"]]
        )
    )


def update_intake(card, m):
    rv = m.pending or {}
    key = (m.job_id, rv.get("review_id"), get_lang())
    if rv.get("gate") != "review_intake":
        card.inline.hide()
        card.inline_key = None
        return
    if getattr(card, "inline_key", None) == key:
        if card.inline.isVisibleTo(card):
            card.primary.hide()
        return
    saved = {}
    old_key = getattr(card, "inline_key", None)
    if old_key and old_key[:2] == key[:2]:
        for code, box in getattr(card, "_intake_fields", {}).items():
            index = box.currentIndex()
            text = box.lineEdit().text()
            selected = index >= 0 and text == box.itemText(index)
            saved[code] = (selected, box.currentData(), text)
    card.inline_key = key
    card.inline.hide()
    lay = card.inline.layout()
    while lay.count():
        lay.takeAt(0).widget().deleteLater()
    p = rv["proposal"]
    w = card.w
    path = w.store.job_dir(m.job_id) / "work/input_evidence.json"
    if not path.is_file():
        return
    digest = sha256_file(path)
    if not any(
        a.get("sha256") == digest and a.get("kind") == "event_evidence"
        for a in m.snap["manifest"]["artifacts"]
    ):
        return
    e = json.loads(path.read_bytes())
    if not is_simple_intake(p, e):
        return
    pane = QWidget()
    form = QFormLayout(pane)
    lay.addWidget(pane)
    fields = {}
    for code, n in e["counts"][p["source"]].items():
        box=QComboBox()
        box.setEditable(True)
        existing=p.get("conditions",{})
        # The stored condition names remain unchanged; only the labels change.
        for name in dict.fromkeys([*existing, "目标", "标准"]):
            visible = tr("目标") if name == "目标" else tr("标准") if name == "标准" else name
            box.addItem(visible, name)
        box.addItem(tr("忽略"), None)
        install_i18n().bind_combo_labels(box, {None: "忽略", "目标": "目标", "标准": "标准"})
        box.setCurrentIndex(-1)
        install_i18n().bind_text(box.lineEdit(), "点选角色，或填写自定义条件", prop="placeholderText")
        if code in saved:
            selected, old_data, old_text = saved[code]
            index = box.findData(old_data) if selected else -1
            if index >= 0:
                box.setCurrentIndex(index)
            else:
                box.setEditText(old_text)
        else:
            previous = next((k for k,v in existing.items() if code in v), "")
            index = box.findData(previous) if previous else -1
            if index >= 0:
                box.setCurrentIndex(index)
            else:
                box.setEditText(previous)
        form.addRow(tr("{code} · {n} 次", code=code, n=n), box)
        fields[code] = box
    card._intake_fields = fields
    info = QLabel(tr("事件源：{source} · 忽略的标记不会用于分段", source=p["source"]))
    form.addRow(info)
    btn = QPushButton(objectName="primary")
    install_i18n().bind_text(btn, "确认事件映射并继续")
    form.addRow(btn)

    def accept():
        try:
            live = w.store.load_review(m.job_id, "review_intake")
            if (
                w.worker
                or w._independent_preview()
                or live.review_id != key[1]
                or live.decision != "pending"
                or sha256_file(path) != digest
            ):
                raise ValueError(tr("任务或证据已变更"))
            conditions = {}
            for c, b in fields.items():
                index = b.currentIndex()
                text = b.lineEdit().text().strip()
                selected = index >= 0 and text == b.itemText(index).strip()
                role = b.currentData() if selected else text
                ignored = selected and role is None
                if not ignored and not role:
                    raise ValueError(tr("每个事件码都须指定条件或明确忽略"))
                if not ignored:
                    conditions.setdefault(role, []).append(c)
            if not w._activate_chat_owner(m.job_id):
                return
            w.runner.confirm_intake(m.job_id, {**p, "conditions": conditions})
            w.run_to_gate()
        except ValueError as ex:
            info.setText(str(ex))

    btn.clicked.connect(accept)
    card.inline.show()
    card.primary.hide()
