# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from collections import Counter
import csv
import numpy as np
from ..i18n import N_, get_lang, tr
from .i18n_qt import install as install_i18n
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QPushButton,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QCheckBox,
    QMessageBox,
    QFileDialog,
    QInputDialog,
)
from ..core.study import StudyStore
from ..application.study_series import series, wide


def cohort_candidates(card):
    """Include completed versions forked in later chat turns of this same session."""
    from .chat_timeline import RunCardModel

    w=card.w
    runs=w.workspace.sessions.get(w.cur_session)["runs"]
    roots={m.job_id for m in card.models}
    selected=set(roots)
    changed=True
    while changed:
        before=len(selected)
        for r in runs:
            if r.get("forked_from") in selected:
                selected.add(r["job_id"])
        changed=len(selected)!=before
    result=[m for m in card.models if m.state=="completed"]
    for r in runs:
        jid=r["job_id"]
        if jid not in selected-roots or not w.store.exists(jid):continue
        snap=w.store.snapshot(jid)
        if snap["job"]["state"]=="completed":
            result.append(RunCardModel(jid,Path(r.get("input_root") or "").name,snap))
    return result


def open_cohort(card):
    w = card.w
    store = StudyStore(w.store)
    d = QDialog(w)
    d.resize(860, 520)
    install_i18n().bind_text(d, "批次纳入与排除", prop="windowTitle")
    v = QVBoxLayout(d)
    design = QComboBox()
    install_i18n().bind_combo(design, (("cross_sectional", N_("横断面 · 每人一次")), ("longitudinal", N_("纵向 · 按访视保留"))))
    v.addWidget(design)
    table = QTableWidget(0, 5)
    install_i18n().bind_headers(table, ["纳入", "被试 / 访视", "执行", "基线", "处置原因"])
    table.verticalHeader().setDefaultSectionSize(40)
    table.horizontalHeader().setStretchLastSection(True)
    v.addWidget(table)
    models = cohort_candidates(card)
    counts = Counter(
        ((m.snap.get("config") or {}).get("identity") or {}).get("subject_id")
        for m in models
    )
    rows = []
    physical = {}
    for model in models:
        cfg = model.snap.get("config") or {}
        rec = (model.snap.get("input_manifest") or {}).get("records") or [{}]
        evidence = cfg.get("record_evidence") or {}
        key = evidence.get("record_id") or rec[0].get("sha256")
        if key:
            physical.setdefault(key, []).append(model.job_id)
    duplicate_jobs = {j for ids in physical.values() if len(ids) > 1 for j in ids}
    for i, m in enumerate(models):
        cfg = m.snap.get("config") or {}
        ident = cfg.get("identity") or {}
        sub = ident.get("subject_id")
        visit = ident.get("session_id")
        table.insertRow(i)
        check = QCheckBox()
        check.setChecked(
            bool(sub and counts[sub] == 1 and m.job_id not in duplicate_jobs)
        )
        check.setEnabled(bool(sub))
        table.setCellWidget(i, 0, check)
        for j, x in enumerate(
            [
                f"{sub or tr('身份未确认')} / {visit or tr('未指定')}",
                m.job_id,
                str((cfg.get("epoch") or {}).get("baseline")),
            ],
            1,
        ):
            table.setItem(i, j, QTableWidgetItem(x))
        # The reason is frozen into the study manifest and hashed, so the code
        # stays ASCII; only the visible label follows the interface language.
        why = QComboBox()
        why.setMinimumHeight(28)
        install_i18n().bind_combo(
            why,
            (
                ("unselected", N_("未纳入")),
                ("superseded_fork", N_("已被派生版本取代")),
                ("duplicate_recording", N_("重复采集")),
                ("unselected_visit", N_("横断面未选访视")),
                ("incomplete_pair", N_("不完整配对")),
                ("identity_unconfirmed", N_("身份未确认")),
            ),
        )
        forks = (m.snap.get("plan") or {}).get("parsed", {}).get("forked_from")
        if not sub:
            why.setCurrentIndex(max(0, why.findData("identity_unconfirmed")))
        elif forks:
            why.setCurrentIndex(max(0, why.findData("superseded_fork")))
        elif m.job_id in duplicate_jobs:
            why.setCurrentIndex(max(0, why.findData("duplicate_recording")))
        elif counts[sub] > 1:
            why.setCurrentIndex(max(0, why.findData("unselected_visit")))
        table.setCellWidget(i, 4, why)
        rows.append((m, check, why, sub, visit))

    def refresh_identities(owner):
        for index, (_, _, _, subject, visit) in enumerate(rows):
            owner.item(index, 1).setText(f"{subject or tr('身份未确认')} / {visit or tr('未指定')}")

    install_i18n().bind_refresh(table, refresh_identities)

    def exclusive(chosen, enabled):
        if not enabled:
            return
        _, _, _, subject, visit = chosen
        for other in rows:
            if (
                other is not chosen
                and subject == other[3]
                and (design.currentData() == "cross_sectional" or visit == other[4])
            ):
                other[1].setChecked(False)
                reason = "superseded_fork" if visit == other[4] else "unselected_visit"
                other[2].setCurrentIndex(other[2].findData(reason))

    def changed_design(index):
        pairs=Counter((r[3],r[4]) for r in rows)
        for r in rows:
            r[1].setChecked(bool(r[3] and r[0].job_id not in duplicate_jobs and
                                 (pairs[r[3],r[4]]==1 and r[4] if design.currentData() == "longitudinal" else counts[r[3]]==1)))
    design.currentIndexChanged.connect(changed_design)
    for row in rows:
        row[1].toggled.connect(lambda value, r=row: exclusive(r, value))
    table.resizeColumnsToContents()
    info = QLabel()
    install_i18n().bind_text(info, "请核对同访视派生版本、重复采集和纵向缺访；每项排除理由随名单冻结。")
    info.setWordWrap(True)
    v.addWidget(info)
    freeze = QPushButton(objectName="primary")
    install_i18n().bind_text(freeze, "冻结本次纳入名单")
    v.addWidget(freeze)

    def commit():
        try:
            selected = [r for r in rows if r[1].isChecked()]
            if design.currentData() == "longitudinal":
                visits = {r[4] for r in rows if r[4]}
                incomplete = [
                    sub
                    for sub in {r[3] for r in selected}
                    if len(visits) < 2
                    or {r[4] for r in selected if r[3] == sub} != visits
                ]
                if (
                    incomplete
                    and QMessageBox.question(
                        d,
                        tr("不完整配对"),
                        tr("以下被试未齐备所有访视，确认保留？{subjects}", subjects=("、" if get_lang() == "zh-CN" else ", ").join(incomplete)),
                    )
                    != QMessageBox.Yes
                ):
                    return
            st = store.create(
                [dict(job_id=r[0].job_id) for r in selected],
                design=design.currentData(),
                excluded_members=[
                    dict(job_id=m.job_id, reason=why.currentData() or "unselected")
                    for m, b, why, _, _ in rows
                    if not b.isChecked()
                ],
            )
            card.study_id = st["id"]
            sessions = w.workspace.sessions
            sid = w.cur_session
            msg = card.models[0].job_id
            trigger = next(
                (
                    r.get("trigger_message_id")
                    for r in sessions.get(sid)["runs"]
                    if r["job_id"] == msg
                ),
                None,
            )
            if trigger:
                sessions.update_message(sid, trigger, study_id=st["id"])
            card.frozen_study = st
            card.invalidate()
            install_i18n().bind_text(card.cohort_label, "{study} · {subjects} 位受试者 / {records} 份记录", study=st["id"], subjects=len({r[3] for r in selected}), records=len(selected))
            card.tabs.show()
            d.accept()
        except Exception as e:
            info.setText(str(e))

    freeze.clicked.connect(commit)
    d.exec()


def statistics(card):
    if not getattr(card, "study_id", None):
        return open_cohort(card)
    from .study_dialog import StudyDialog

    d = StudyDialog(card.w)
    s = d.studies.load(card.study_id)
    d.add_snapshot(s)
    d.snapshots.setCurrentIndex(d.snapshots.findData(card.study_id))
    d.open_snapshot()
    d.exec()


def export(card):
    if not getattr(card, "study_id", None):
        return open_cohort(card)
    cond = card.conditions.currentData()
    ch = card.channel.text().strip()
    spec, ok = QInputDialog.getText(card, tr("导出宽表"), tr("指标窗起止（ms，以逗号分隔）"))
    if not ok:
        return
    try:
        lo, hi = map(float, spec.replace("，", ",").split(","))
        rows = wide(StudyStore(card.w.store), card.study_id, cond, ch, lo, hi)
        path, _ = QFileDialog.getSaveFileName(
            card, tr("导出冻结宽表"), card.study_id + ".csv", "CSV (*.csv)"
        )
        if path:
            with open(path, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
                )
                writer.writeheader()
                writer.writerows(rows)
    except Exception as e:
        QMessageBox.warning(card, tr("未导出"), str(e))
