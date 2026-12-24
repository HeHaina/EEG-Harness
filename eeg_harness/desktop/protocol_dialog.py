# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import json
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QInputDialog,
    QMessageBox,
    QComboBox,
    QFormLayout,
    QScrollArea,
    QWidget,
)
from ..application import protocols
from ..i18n import tr


def save_protocol(w, job_id=None):
    try:
        owner = job_id or w.cur
        payload = protocols.project_execution(w.store, owner)
        d = QDialog(w)
        d.setWindowTitle(tr("课题方案 · 保存前核对"))
        layout = QVBoxLayout(d)
        layout.addWidget(QLabel(tr("选定执行：{job}", job=owner)))
        for summary in (
            tr("随模板带走：参考方式、滤波、事件归类、分段窗、ICA 设置和聚合配方。"),
            tr("留在本记录：具体成分序号、坏导与坏试次、身份、备注和签名。"),
            tr("下一份记录需确认：事件码含义、参考导联和通道角色。"),
        ):
            label = QLabel(summary)
            label.setWordWrap(True)
            layout.addWidget(label)
        b = QPushButton(tr("把这次分析存为我的流程"))
        layout.addWidget(b)
        b.clicked.connect(d.accept)
        if d.exec():
            ident = protocols.save(w.store.root, payload)
            w.statusBar().showMessage(tr("已保存 {ident}", ident=ident), 7000)
            return ident
    except Exception as exc:
        QMessageBox.warning(w, tr("不能保存"), str(exc))


def choose_protocol(w):
    ids = sorted(p.stem for p in (w.store.root / "_protocols").glob("PRT-*.json"))
    if not ids:
        QMessageBox.information(w, tr("课题方案"), tr("请先从已完成的执行保存方案"))
        return
    ident, ok = QInputDialog.getItem(
        w, tr("选择方案"), tr("挂载后请拖入待匹配记录"), ids, editable=False
    )
    if ok:
        w.workspace.sessions.update_draft(
            w._ensure_session(), protocol_id=ident, protocol_matches={}
        )
        w._refresh_chat_summary()


def start_match(drop, ident, paths):
    from .review_modal import Loader
    from .workbench_drop import record_paths

    w = drop.w
    key = drop.key

    def work():
        payload = protocols.load(w.store.root, ident)
        return protocols.scan(payload, record_paths(paths))

    worker = Loader(key[1], work)
    drop.matches[key[1]] = (key,ident,worker)
    worker.signals.ready.connect(drop.matched)
    QThreadPool.globalInstance().start(worker)


def match_card(w, sid, message):
    from collections import Counter
    from PySide6.QtWidgets import QFrame

    data = json.loads(message["text"])
    rows = data["rows"]
    ident = data["protocol_id"]
    frame = QFrame(objectName="runCard")
    layout = QVBoxLayout(frame)
    counts = Counter(r["status"] for r in rows)
    layout.addWidget(
        QLabel(tr("课题方案匹配 · {n} 条记录", n=len(rows)))
    )
    layout.addWidget(
        QLabel(
            tr(
                "直接命中 {match}    待认领 {map}    隔离 {conflict}",
                match=counts["match"],
                map=counts["map"],
                conflict=counts["conflict"],
            )
        )
    )
    btn = QPushButton(tr("核对清单与事件映射"), objectName="soft")
    layout.addWidget(btn)

    def current():
        draft = w.workspace.sessions.get(sid)["draft"]
        return (
            w.cur_session == sid
            and draft.get("mount_id") == data["mount_id"]
            and draft.get("protocol_id") == ident
        )

    def open_matches():
        protocol = protocols.load(w.store.root, ident)
        d = QDialog(w)
        d.setWindowTitle(tr("课题方案 · 匹配与冲突"))
        outer = QVBoxLayout(d)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        pane = QWidget()
        form = QFormLayout(pane)
        scroll.setWidget(pane)
        outer.addWidget(scroll)
        edits = []
        for r in rows:
            name = Path(r["path"]).name
            status_label = {
                "conflict": tr("隔离 · {errors}", errors="；".join(r["errors"])),
                "map": tr("需要认领映射"),
                "match": tr("直接命中"),
            }[r["status"]]
            form.addRow(name, QLabel(status_label))
            if r.get("missing_reference"):
                form.addRow(QLabel(tr("缺失或标坏的参考导联：{channels}", channels="、".join(r["missing_reference"]))))
            for event in r.get("events", []):
                expected = " / ".join(event["conditions"])
                label = tr("本文件的 {code} 将计入 {condition}，共 {count} 次",
                           code=event["code"], condition=expected, count=event["count"])
                if event["semantic"] == "unverified":
                    label += " · " + tr("未提供事件语义依据，请确认")
                elif event["semantic"] == "conflict":
                    label += " · " + tr("事件字典中的含义为 {meaning}，请核对冲突", meaning=event["actual"])
                form.addRow(QLabel(label))
            choices = {}
            for code in r["missing"] if r["status"] == "map" else []:
                b = QComboBox()
                b.addItem(tr("暂不纳入"), None)
                for c, n in r["counts"].items():
                    b.addItem(tr("{code} · {n} 次", code=c, n=n), c)
                form.addRow(tr("原码 {code}", code=code), b)
                choices[code] = b
            edits.append((r, choices))
        ok = QPushButton(tr("只挂载已确认的匹配记录"))
        outer.addWidget(ok)
        ok.clicked.connect(d.accept)
        d.resize(580, 420)
        if not d.exec():
            return
        if not current():
            QMessageBox.information(
                w, tr("历史匹配清单"), tr("挂载或方案已变，本轮清单只读")
            )
            return
        accepted = {}
        for r, choices in edits:
            if r["status"] == "conflict" or any(
                b.currentData() is None for b in choices.values()
            ):
                continue

            def mapped(c):
                return choices[c].currentData() if c in choices else c

            cond = protocol["values"]["intake"].get("conditions", {})
            codes = {c for marks in cond.values() for c in marks}
            if len({mapped(c) for c in codes}) != len(codes):
                QMessageBox.warning(
                    w,
                    tr("映射冲突"),
                    tr("多个原码被映射到了同一个实测码，请重新核对"),
                )
                return
            accepted[r["path"]] = dict(
                binding=r["binding"],
                conditions={k: [mapped(c) for c in v] for k, v in cond.items()},
            )
        if accepted:
            w.workspace.sessions.update_draft(
                sid,
                input=next(iter(accepted)),
                worklist_paths=list(accepted),
                protocol_matches=accepted,
            )
            w._refresh_chat_summary()

    btn.clicked.connect(open_matches)
    return frame
