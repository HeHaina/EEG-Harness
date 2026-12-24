# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import os, time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from eeg_harness.core.objects import (
    Plan,
    PlanStep,
    ReviewDecision,
    Artifact,
    sha256_file,
)
from eeg_harness.desktop.chat_timeline import build_session_timeline, RunCardModel
from eeg_harness.desktop.batch_review import eligible, group_data


def wait(app, predicate):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    assert predicate()


@pytest.fixture
def window(tmp_path, monkeypatch):
    from eeg_harness.desktop import app as desktop
    from PySide6.QtCore import QSettings

    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    monkeypatch.setattr(
        desktop,
        "QSettings",
        lambda *_: QSettings(str(tmp_path / "gui.ini"), QSettings.IniFormat),
    )
    app = QApplication.instance() or QApplication([])
    w = desktop.MainWindow()
    w.new_session()
    w.resize(1280, 720)
    w.show()
    yield app, w
    from PySide6.QtCore import QEvent

    w.close()
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def job(w, jid, msg, gate=None):
    plan = Plan(
        jid,
        "合成任务",
        "fixture",
        profile_id="erp_default",
        steps=[PlanStep("one", "ica_review", gate=gate)],
    )
    state = w.store.create_job(plan)
    w.store.save_config(jid, {"ica": {"n_components": 2}})
    w.workspace.sessions.link_run(
        w.cur_session, {"job_id": jid, "input_root": "demo.fif"}, msg
    )
    if gate:
        state.update(
            state="awaiting_review", completed_steps=["one"], current_step="one"
        )
        w.store.save_job(state)
        w.store.save_review(
            ReviewDecision(
                "REV-" + jid,
                jid,
                gate,
                proposal={"remove": [0], "keep": [1]},
                evidence={"components": [{"component": 0}, {"component": 1}]},
            )
        )
    return jid


def test_workbench_focus_follows_only_the_bound_canvas(window):
    from eeg_harness.desktop.harness_chat import _turn_focus
    from eeg_harness.desktop.viewers import EvokedViewer
    import mne

    app, w = window
    sid = w.cur_session
    msg = w.workspace.sessions.add_message(sid, "user", "ERP")["message_id"]
    w.cur = job(w, "JOB-focus", msg)
    w.refresh()
    evoked = mne.EvokedArray(np.zeros((2, 30)), mne.create_info(["Pz", "Cz"], 100, "eeg"))
    path = w.store.root / "evoked.fif"
    panel = EvokedViewer(path, evoked=evoked)
    w._mount_workbench_panel(panel, path, type("Inspection", (), {"object_type": "evoked"}),
                             w.cur, target_spec={"artifact_id": "ART-focus"})
    panel.channel.setCurrentText("Cz")
    assert _turn_focus(w, sid) == dict(active_job_id=w.cur, default_channel="Cz", viewing_artifact_id="ART-focus")
    w.viewing_target = (str(path), None)
    assert _turn_focus(w, sid) == dict(active_job_id=None, default_channel=None, viewing_artifact_id=None)
    w.viewing_target = None
    assert _turn_focus(w, sid)["default_channel"] is None


def test_cli_question_refresh_and_supersession(window):
    from eeg_harness.desktop.cards import AskDecisionCard
    from eeg_harness.runtime.decisions import create_card, supersede_pending_cards

    app, w = window
    sessions = w.workspace.sessions
    sid = w.cur_session
    card = create_card(sessions, sid, {"questions": [{
        "id": "triage", "category": "anomaly_triage", "question": "如何处理缺失记录？",
        "options": [{"id": "skip", "label": "跳过"}, {"id": "hold", "label": "暂停"}],
    }]})
    w.refresh()
    assert isinstance(w._chat_widgets["ask:" + card["card_id"]], AskDecisionCard)
    msg = sessions.add_message(sid, "agent", "请确认", ask_decision=card)
    w.refresh()
    app.processEvents()
    key = "msg:" + msg["message_id"]
    assert set(w._chat_widgets) == {key}
    widget = w._chat_widgets[key].findChild(AskDecisionCard)
    assert widget.isEnabled()
    supersede_pending_cards(sessions, sid)
    w.refresh()
    assert not widget.isEnabled()
    assert set(w._chat_widgets) == {key}


def test_turn_ownership_reuse_and_drawer(window):
    app, w = window
    session = w.workspace.sessions
    sid = w.cur_session
    m = session.add_message(sid, "user", "第一轮")["message_id"]
    a = job(w, "JOB-a", m)
    m = session.add_message(sid, "user", "第二轮")["message_id"]
    b = job(w, "JOB-b", m)
    stray = job(w, "JOB-c", None)
    s = session.get(sid)
    s["runs"][-1]["trigger_message_id"] = "removed"
    turns, legacy = build_session_timeline(s, w.store)
    assert [t.runs[0].job_id for t in turns] == [a, b] and [
        r.job_id for r in legacy
    ] == [stray]
    w.cur = b
    w.refresh()
    app.processEvents()
    card = w._chat_widgets["run:" + a]
    card.toggle.click()
    w._show_details(a)
    w._refresh_chat()
    assert (
        w.cur == b
        and w.detail_job == a
        and w._chat_widgets["run:" + a] is card
        and card.toggle.isChecked()
    )
    assert (
        a in w.detail_label.text() and not w.chat_scroll.horizontalScrollBar().maximum()
    )


def test_desktop_resume_skips_finished_and_pending_cli_jobs(window):
    from eeg_harness.runtime.coordinator import SessionCoordinator

    _, w = window
    sid = w.cur_session
    msg = w.workspace.sessions.add_message(sid, "user", "ERP")["message_id"]
    first = job(w, "JOB-first", msg)
    waiting = job(w, "JOB-waiting", msg, "review_ica")
    done = job(w, "JOB-done", msg)
    w.store.save_job(dict(w.store.load_job(done), state="completed"))
    ready = job(w, "JOB-ready", msg)
    ctrl = SessionCoordinator(w.workspace, sid)
    ctrl.set_queue([waiting, done, ready])
    ctrl.job_started(first)
    assert ctrl.snapshot()["pending_job_queue"] == [ready]
    assert w.store.load_review(waiting, "review_ica").decision == "pending"


def test_continuous_review_real_queue_and_stale_token(window, monkeypatch):
    from eeg_harness.desktop.review_modal import ReviewFlowController
    from PySide6.QtWidgets import QMessageBox

    app, w = window
    m = w.workspace.sessions.add_message(w.cur_session, "user", "批处理")["message_id"]
    a, b = [job(w, j, m, "review_ica") for j in ("JOB-a", "JOB-b")]
    w.cur = b
    w.refresh()
    d = ReviewFlowController(w, [a, b])
    d.show()
    wait(app, lambda: d.sign_btn.isEnabled())
    assert d.bound[0] == a
    d.keep()
    d.sign_btn.click()
    assert not d.sign_btn.isEnabled() and d.idx == 1
    wait(app, lambda: w.worker is None and d.sign_btn.isEnabled())
    assert (
        w.cur == b
        and d.bound[0] == b
        and w.store.load_review(a, "review_ica").applied == {"remove": []}
    )
    assert w.store.load_job(a)["state"] == "completed"
    rv = w.store.load_review(b, "review_ica")
    rv.review_id = "REV-replaced"
    w.store.save_review(rv)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    d.sign_btn.click()
    assert warnings and w.store.load_review(b, "review_ica").decision == "pending"
    d.skip.click()
    d = ReviewFlowController(w, [b])
    d.show()
    wait(app, lambda: d.sign_btn.isEnabled())
    d.reject_btn.click()
    assert w.store.load_review(b, "review_ica").decision == "reject" and not w.worker
    assert w.runner.run(b)["state"] == "awaiting_review"


def test_group_conflicts_and_corrupt_evidence(tmp_path):
    import mne
    from eeg_harness.core.store import JobStore
    from types import SimpleNamespace

    store = JobStore(tmp_path)
    w = SimpleNamespace(store=store)
    rows = []
    for i, sub in enumerate(["S1", "S1", "S2", "S3", None]):
        jid = f"JOB-{i}"
        path = store.job_dir(jid) / "work" / "sample-ave.fif"
        path.parent.mkdir(parents=True)
        e = mne.EvokedArray(
            np.ones((1, 15)) * 1e-6, mne.create_info(["Pz"], 100, "eeg"), comment="A"
        )
        e.save(path, verbose=False)
        art = Artifact(
            "A",
            "evoked",
            path.name,
            sha256_file(path) if i != 3 else "stale",
            meta={"condition": "A"},
        )
        rows.append(
            RunCardModel(
                jid,
                "",
                {
                    "job": {"state": "completed"},
                    "config": {"identity": {"subject_id": sub}},
                    "manifest": {"artifacts": [art.to_dict()]},
                },
            )
        )
    x, y, issues = group_data(w, rows, "A", "Pz")
    assert len(eligible(rows)[1]) == 3 and y.shape == (1, 15) and len(issues) == 4


def test_scroll_keeps_visible_turn_after_height_changes(window):
    app, w = window
    messages = w.workspace.sessions
    sid = w.cur_session
    m = messages.add_message(sid, "user", "分析合成数据")["message_id"]
    job(w, "JOB-a", m)
    for i in range(45):
        messages.add_message(sid, "agent", f"第 {i+1} 轮的检查结果。")
    w.refresh()
    app.processEvents()
    sb = w.chat_scroll.verticalScrollBar()
    wait(app, lambda: sb.maximum() > 300)
    sb.setValue(sb.maximum() // 2)
    app.processEvents()
    key, widget = next(
        (k, v)
        for k, v in w._chat_widgets.items()
        if v.y() <= sb.value() < v.y() + v.height() + w.chat_flow_lay.spacing()
    )
    offset = sb.value() - widget.y()
    from eeg_harness.core.objects import Event, now_iso

    w._chat_widgets["run:JOB-a"].toggle.setChecked(True)
    app.processEvents()
    sb.setValue(widget.y() + offset)
    for i in range(8):
        w.store.append_event(
            Event(now_iso(), "JOB-a", "system", "step.finished", str(i))
        )
    w._refresh_chat()
    app.processEvents()
    app.processEvents()
    assert abs(sb.value() - widget.y() - offset) <= 1 and w._chat_widgets[key] is widget


def test_real_ica_and_autoreject_dialog_evidence(window):
    import mne
    from eeg_harness.desktop.review_modal import ReviewFlowController
    from PySide6.QtCore import Qt

    app, w = window
    sid = w.cur_session
    m = w.workspace.sessions.add_message(sid, "user", "复核这两条模拟记录")[
        "message_id"
    ]
    a, b = [
        job(w, j, m, g)
        for j, g in [("JOB-a", "review_ica"), ("JOB-b", "review_autoreject")]
    ]
    rng = np.random.default_rng(102)
    info = mne.create_info(["Fp1", "C3", "C4", "Pz"], 100, "eeg")
    raw = mne.io.RawArray(rng.laplace(size=(4, 1700)) * 1e-6, info, verbose=False)
    raw.set_montage("standard_1020")
    raw.set_annotations(
        mne.Annotations([2.0, 4.0, 8.0], [0.0] * 3, ['EH:["target"]'] * 3)
    )

    def register(j, aid, kind, name, source, parents=()):
        man = w.store.load_manifest(j)
        p = w.store.job_dir(j) / "work" / name
        p.parent.mkdir(exist_ok=True)
        source(p)
        art = Artifact(
            aid,
            kind,
            name,
            sha256_file(p),
            "detect_epoch_artifacts" if kind == "review" else kind,
            list(parents),
        )
        man.add(art)
        w.store.save_manifest(man)
        return art

    ar = register(
        a,
        "ART-a",
        "raw",
        "stage_raw.fif",
        lambda p: raw.save(p, fmt="double", verbose=False),
    )
    fit = mne.preprocessing.ICA(n_components=2, random_state=21, max_iter=40).fit(
        raw, verbose=False
    )
    af = register(
        a,
        "ART-b",
        "ica_fit",
        "fixture-ica.fif",
        lambda p: fit.save(p, verbose=False),
        [ar.artifact_id],
    )
    w.store.activate(a, "raw", ar)
    w.store.activate(a, "ica_fit", af)
    rv = w.store.load_review(a, "review_ica")
    rv.evidence["fit_artifact"] = af.artifact_id
    w.store.save_review(rv)
    ep = mne.EpochsArray(rng.normal(size=(3, 4, 100)) * 1e-6, raw.info, verbose=False)
    ae = register(
        b, "ART-c", "epochs", "fixture-epo.fif", lambda p: ep.save(p, verbose=False)
    )
    w.store.activate(b, "epochs", ae)
    import json

    proposal = {
        "bad_trials": [0],
        "interpolate": {"1": ["Pz", "C4"]},
        "epochs_id": ae.artifact_id,
    }
    blob = {
        "bad_trials": [0],
        "reasons": {"interpolate": proposal["interpolate"]},
        "epochs_id": ae.artifact_id,
    }
    pr = register(
        b,
        "ART-d",
        "review",
        "ar.json",
        lambda p: p.write_text(json.dumps(blob)),
        [ae.artifact_id],
    )
    rv = w.store.load_review(b, "review_autoreject")
    rv.proposal = {**proposal, "proposal_id": pr.artifact_id}
    w.store.save_review(rv)
    w.cur = b
    w.refresh()
    d = ReviewFlowController(w, [a, b])
    d.show()
    wait(app, lambda: d.sign_btn.isEnabled() or "无法签发" in d.info.text())
    assert d.data["cache"].before.shape[0] == 4
    assert "额极平稳段" in d.info.text() and "target" not in d.info.text()
    assert all("连续片段" in d.section.itemText(i) for i in range(d.section.count()))
    assert not d.blind.isChecked() and d.payload() == {"remove": []}
    assert "全部保留" in d.sign_btn.text() and d.items[0][1].text(1)
    assert d.triad.isVisible() and d.triad.mode.currentData() == "focus"
    d.triad.mode.setCurrentIndex(d.triad.mode.findData("panorama"))
    app.processEvents()
    assert d.triad.source.isVisible() and d.triad.overlay.isVisible()
    d.blind.setChecked(True)
    assert not d.items[0][1].text(1) and d.payload() == {"remove": []}
    d.blind.setChecked(False)
    from PySide6.QtWidgets import QCheckBox
    from eeg_harness.desktop.chat_timeline import decision_card
    from eeg_harness.desktop.ica_controller import IcaReviewController

    review = w.store.load_review(a, "review_ica")
    from eeg_harness.application.sessions import publish_review

    plan = w.store.load_plan(a)
    plan.parsed["session_id"] = sid
    publish_review(w.store, plan, review)
    card = next(c for c in w.workspace.sessions.get(sid)["pending_cards"] if c["card_id"] == review.review_id)
    inline = decision_card(w, sid, card)
    choices = inline.findChildren(QCheckBox)
    assert not any(box.isChecked() for box in choices)
    d.suggested.click()
    assert d.payload() == {"remove": [0]}
    assert choices[0].isChecked()
    choices[1].click()
    assert d.payload() == {"remove": [0, 1]}
    for fit_id, version in [("other", review.review_id), (af.artifact_id, "other")]:
        other = IcaReviewController.for_version(job_id=a, fit_artifact_id=fit_id, review_version=version)
        other.set_excluded(1, True)
        other.set_excluded(1, False)
        assert choices[1].isChecked()
    choices[1].click()
    assert d.payload() == {"remove": [0]}
    d.blind.setChecked(True)
    assert d.payload() == {"remove": [0]} and not d.items[0][1].text(1)
    d.keep()
    assert not any(box.isChecked() for box in choices)
    d.section.setCurrentIndex(1)
    d.load(1)
    wait(app, lambda: d.sign_btn.isEnabled())
    assert d.payload() == {"remove": []} and "Alpha" in d.info.text()
    d.skip.click()
    wait(app, lambda: d.sign_btn.isEnabled())
    assert d.items[0][2].findText("修补") == -1 and d.items[1][2].findText("剔除") == -1
    d.items[1][3][1][1].setCheckState(0, Qt.Unchecked)
    assert d.payload() == {"bad_trials": [0], "interpolate": {"1": ["Pz"]}}
    assert w.store.load_review(a, "review_ica").decision == "pending"
    d.skip.click()


def test_chat_context_pills_attachments_and_rail_theme_controls(window):
    from PySide6.QtWidgets import QPushButton

    app, w = window
    w.select_view("chat")
    app.processEvents()
    assert w.main_topbar.isVisible() and w.state_chip.isVisible()
    assert "未选择" in w.pill_data.text() and "新对话" in w.pill_ver.text()

    w.workspace.sessions.update_draft(
        w.cur_session, input="demo_subject.edf", config="p300.json"
    )
    w._refresh_chat_summary()
    app.processEvents()
    assert "demo_subject.edf" in w.pill_data.text()
    assert "p300.json" in w.pill_cfg.text()
    assert w.composer_attach_bar.isVisible()

    # Clicking the first attachment chip's close button clears the input draft.
    close_btns = w.composer_attach_bar.findChildren(QPushButton, "attachChipClose")
    assert len(close_btns) == 2
    close_btns[0].click()
    app.processEvents()
    assert not w.workspace.sessions.get(w.cur_session)["draft"].get("input")
    assert "未选择" in w.pill_data.text()

    # Rail quick theme/mode controls preserve unsent composer text.
    old_cfg = w.appearance.config.to_dict()
    old_settings = w.appearance.settings
    try:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QStyleOptionViewItem

        w.appearance.settings = QSettings(
            str(w.store.root.parent / "appearance_test.ini"), QSettings.IniFormat
        )
        # Custom frameless title bar is slim and present.
        assert w.win_titlebar.isVisible() and w.win_titlebar.height() <= 45
        assert not w.win_titlebar.btn_min.icon().isNull()
        assert not w.win_titlebar.btn_max.icon().isNull()
        assert not w.win_titlebar.btn_close.icon().isNull()

        # Session history delegate scales font/row size with appearance zoom.
        w.appearance.update(zoom=100)
        app.processEvents()
        idx0 = w.sess_list.model().index(0, 0)
        delegate = w.sess_list.itemDelegate()
        h_100 = delegate.sizeHint(QStyleOptionViewItem(), idx0).height()
        w.appearance.update(zoom=130)
        app.processEvents()
        h_130 = delegate.sizeHint(QStyleOptionViewItem(), idx0).height()
        assert h_130 > h_100

        w.chat_input.setPlainText("保留中的分析问题")
        before_mode = w.appearance.mode
        before_preset = w.appearance.config.preset
        w.btn_mode_toggle.click()
        w.btn_theme_cycle.click()
        app.processEvents()
        assert w.appearance.mode != before_mode
        assert w.appearance.config.preset != before_preset
        assert w.chat_input.toPlainText() == "保留中的分析问题"
    finally:
        w.appearance.update(**old_cfg)
        w.appearance.settings = old_settings



def test_study_advanced_editor_keeps_changes(window):
    from PySide6.QtWidgets import QCheckBox
    from eeg_harness.desktop.study_dialog import StudyDialog
    app, w = window
    dialog = StudyDialog(w)
    assert dialog.editor.isHidden()
    toggle = next(box for box in dialog.findChildren(QCheckBox) if "JSON" in box.text())
    toggle.setChecked(True)
    dialog.editor.setPlainText('{"metric":"P300"}')
    toggle.setChecked(False)
    toggle.setChecked(True)
    assert not dialog.editor.isHidden() and 'P300' in dialog.editor.toPlainText()
    dialog.close()


def test_intake_pair_rules_and_contrast_visible_outside_tabs(window, monkeypatch):
    import json
    from PySide6.QtWidgets import QDialog, QTabWidget, QTableWidget, QCheckBox, QDialogButtonBox
    app, w = window
    plan = Plan("JOB-rule-ui", "test", "fixture", steps=[PlanStep("erp", "compute_erp")])
    w.store.create_job(plan)
    w.cur = plan.job_id
    evidence = dict(counts={"annotations": {"1": 1, "2": 1, "9": 2}}, comparisons={}, channels=[],
                    streams={"annotations": [("1",100),("9",130),("2",300),("9",330)]}, sample_rate=100)
    folder = w.store.job_dir(w.cur) / "work"
    folder.mkdir(exist_ok=True)
    (folder / "input_evidence.json").write_text(json.dumps(evidence), encoding="utf8")
    captured = []
    monkeypatch.setattr(w.runner, "confirm_intake", lambda jid, payload: captured.append(payload))
    monkeypatch.setattr(w, "run_to_gate", lambda: None)
    def interact(dialog):
        tabs = dialog.findChild(QTabWidget)
        rules = next(t for t in dialog.findChildren(QTableWidget) if t.columnCount() == 6)
        assert not tabs.isAncestorOf(rules)
        box = next(c for c in dialog.findChildren(QCheckBox) if "A − B" in c.text())
        box.setChecked(True)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
        return dialog.result()
    monkeypatch.setattr(QDialog, "exec", interact)
    rules = [dict(name=n, anchor=[code], follow=["9"], window_s=[.1, .6]) for n, code in [("A", "1"), ("B", "2")]]
    w.review_input({"conditions": {}, "rules": rules})
    assert captured[0]["conditions"] == {} and captured[0]["contrast"]["conditions"] == ["A", "B"]


def test_gui_can_fork_an_ica_method_comparison(window, monkeypatch):
    from PySide6.QtWidgets import QDialog, QComboBox, QDoubleSpinBox
    from importlib.util import find_spec
    _, w = window
    base = job(w, "JOB-compare-base", "", "review_ica")
    w.cur = base
    monkeypatch.setattr(w, "run_to_gate", lambda: None)
    def choose(dialog):
        method, detector = dialog.findChildren(QComboBox)
        method.setCurrentIndex(method.findData("infomax"))
        if find_spec("mne_icalabel"):
            index = detector.findData("mne_icalabel")
            assert detector.model().item(index).isEnabled()
            detector.setCurrentIndex(index)
            boxes = dialog.findChildren(QDoubleSpinBox)
            assert all(b.isEnabled() for b in boxes)
            boxes[0].setValue(.92)
        return QDialog.Accepted
    monkeypatch.setattr(QDialog, "exec", choose)
    w.compare_ica_settings(base)
    assert w.cur != base
    cfg = w.store.load_config(w.cur)["ica"]
    assert cfg["method"] == "infomax"
    if find_spec("mne_icalabel"):
        assert cfg["iclabel_thresholds"]["eye blink"] == .92
    assert w.store.load_config(base)["ica"] == {"n_components": 2}


def test_report_language_and_width_after_leaving_settings(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidgetItem, QHeaderView
    from eeg_harness import i18n
    from eeg_harness.core.file_inspector import READABLE
    app, w = window
    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    sid = w.cur_session
    msg = w.workspace.sessions.add_message(sid, "user", "P300")
    w.cur = job(w, "JOB-language", msg["message_id"], "report_final")
    w.refresh()
    item = QListWidgetItem()
    item.setData(Qt.UserRole, "record.fif")
    item.setData(Qt.UserRole + 1, READABLE)
    w.wb_records.addItem(item)
    for lang, action, state, key in [("en", "Confirm report", "Readable", "Run ID"),
                                     ("zh-CN", "确认报告", "可读取", "执行 ID")]:
        w.select_view("settings")
        w.appearance.update(lang=lang)
        app.processEvents()
        assert w.wb_next.text() == action
        w.select_view("workbench")
        assert w.wb_next.text() == action and item.text().endswith(state)
        assert w.wb_params.item(0, 0).text() == key
        assert "report_final" not in w.wb_focus.text()
        assert w.wb_params.horizontalHeader().sectionResizeMode(0) == QHeaderView.ResizeToContents


def test_cli_mount_first_desktop_turn_uses_unified_planner(window, tmp_path, monkeypatch):
    from argparse import Namespace
    from eeg_harness.agent import llm
    from eeg_harness.cli import cmd_session_new
    from eeg_harness.runtime import unified_loop
    from test_workspace import _raw

    _, w = window
    _, source = _raw(tmp_path)
    result = cmd_session_new(Namespace(workspace=w.store.root, data=[source], goal="ERP", no_run=True))
    sid = result["session_id"]
    w.select_normal_session(sid)
    w.chat_use_model.setChecked(True)
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    calls = []

    def plan(workspace, session_id, text, **kwargs):
        calls.append((session_id, text))
        return {"mode": "awaiting_plan_confirm"}

    monkeypatch.setattr(unified_loop, "run_turn", plan)
    w.chat_input.setPlainText("ERP")
    w.chat_send()
    session = w.workspace.sessions.get(sid)
    assert calls == [(sid, "ERP")]
    assert session["draft"]["runtime_state"]["planner_version"] == 3
    assert not session["runs"]


def test_receipt_title_and_gate_specific_figures(window, monkeypatch):
    from eeg_harness.desktop import harness_chat
    from eeg_harness.desktop.chat_sidebar import short_title
    from eeg_harness.desktop.previews import ArtifactPreview
    _, w = window
    sid = w.cur_session
    sessions = w.workspace.sessions
    sessions.update_draft(sid, input="1_P3.set")
    def create(sid, text, *, trigger_message_id, **options):
        jid = job(w, "JOB-semantic", trigger_message_id, "report_final")
        return {"runs": [{"job_id": jid}], "warnings": ["quality note"]}
    monkeypatch.setattr(w.workspace, "create_executions", create)
    monkeypatch.setattr(harness_chat, "handle_run_turn", lambda *args: False)
    w.advance_after_send.setChecked(False)
    w.chat_input.setPlainText("请按 P300 分析这份数据，并在完成预处理和人工复核以后生成脑电分析结果")
    w.chat_send()
    session = sessions.get(sid)
    turns, _ = build_session_timeline(session, w.store)
    assert len(turns) == 1 and turns[0].runs[0].job_id == w.cur
    card = w._chat_widgets["run:" + w.cur]
    assert card.log.isHidden() and "quality note" in card.log.text()
    assert short_title(session) == "P300 ERP · demo"
    assert short_title(sessions.organize(sid, title="my exact title")) == "my exact title"
    monkeypatch.setattr(ArtifactPreview, "set_source", lambda *args: None)
    fixtures = [("ica", "figure", "ica_preview.png"), ("erp", "figure", "FIG-1.png"),
                ("metrics", "table", "MET-2.csv"), ("erp", "figure", "FIG-3.png"),
                ("epochs", "epochs", "EP-4.fif"), ("inspect_input", "event_evidence", "input_evidence.json")]
    rows = [dict(artifact_id=str(i), step=s, kind=k, path=p) for i, (s,k,p) in enumerate(fixtures)]
    for gate, state, aid in [("review_ica", "awaiting_review", "0"), ("report_final", "awaiting_review", "3"),
                             (None, "completed", "3"), ("review_epochs", "awaiting_review", "4"),
                             ("review_intake", "awaiting_review", "5")]:
        card.fig.update_rows(rows, gate, state)
        assert card.fig.variants.currentData() == aid and card.fig.tabs.count() <= 4
        assert all(not any(token in card.fig.tabs.tabText(i) for token in ("FIG-", "MET-", "EP-", "ica_preview"))
                   for i in range(card.fig.tabs.count()))


def test_saved_stats_reviews_expand_and_sign_in_chat(window, monkeypatch):
    from PySide6.QtWidgets import QPushButton, QLabel
    from eeg_harness.application.sessions import publish_review

    app, w = window
    sid = w.cur_session
    mid = w.workspace.sessions.add_message(sid, "user", "统计")['message_id']
    jobs = [job(w, f"JOB-stats-{i}", mid, "stats_decisions") for i in range(5)]
    for jid in jobs:
        review = w.store.load_review(jid, "stats_decisions")
        review.proposal = {"model": None, "correction": None, "prespecified": []}
        if jid == jobs[3]:
            review.proposal.update(model="paired_t", correction="fdr_bh")
        w.store.save_review(review)
        plan = w.store.load_plan(jid)
        plan.parsed['session_id'] = sid
        w.store.save_plan(plan)
        publish_review(w.store, plan, review)
    w.cur = jobs[0]
    w.refresh()
    key = f"cohort_review:{sid}:stats_decisions"
    group = w._chat_widgets[key]
    assert group._body.isHidden() and len(group._buttons) == 5
    assert not group._pages_by_id
    w.btn_chat_review.click()
    assert not group._body.isHidden() and w._view_key == "chat"

    def click(text):
        page = group._stack.currentWidget()
        next(b for b in page.findChildren(QPushButton) if b.text() == text).click()
        app.processEvents()

    def text():
        return " ".join(l.text() for l in group._stack.currentWidget().findChildren(QLabel))

    assert "None" not in text() and "尚未生成分析规格" in text()
    click("稍后处理")
    assert group._body.isHidden() and all(w.store.load_review(j, "stats_decisions").decision == "pending" for j in jobs)
    group._toggle.click()
    group.select_index(3)
    assert "paired_t" in text() and "fdr_bh" in text()
    resumed = []
    monkeypatch.setattr(w, "run_to_gate", lambda: resumed.append(w.cur))
    click("按当前方案继续")
    assert w._chat_widgets[key] is group and len(group._buttons) == 4
    assert w.store.load_review(jobs[3], "stats_decisions").decision == "accept"
    assert resumed == [jobs[3]] and w._view_key == "chat"
    assert group.reveal_job(jobs[1])
    click("暂不批准")
    assert w.store.load_review(jobs[1], "stats_decisions").decision == "reject"
    assert w.store.load_review(jobs[0], "stats_decisions").decision == "pending"
    assert w._view_key == "chat" and len(group._buttons) == 3


def test_live_chat_stop_is_bound_to_its_session(window, monkeypatch):
    from threading import Event
    from eeg_harness.agent import llm
    from eeg_harness.desktop import harness_chat
    app, w = window
    started, release = Event(), Event()
    late_actions = []
    def delayed_turn(**kwargs):
        kwargs["on_status"]("planning")
        started.set()
        assert release.wait(10)
        llm.check_interruption()
        late_actions.append("executed")
        return {}
    monkeypatch.setattr(harness_chat, "run_chat_turn", delayed_turn)
    w._sync_chat_for_test = False
    sid = w.cur_session
    w.chat_input.setPlainText("plan")
    w.chat_send_btn.click()
    try:
        wait(app, started.is_set)
        assert w.chat_send_btn.property("stopAction")
        w.chat_input.setPlainText("批量分流")
        w.chat_send_btn.click()
        inbox = w.workspace.sessions.get(sid)["draft"]["runtime_state"]["interjections"]
        assert inbox[-1]["text"] == "批量分流" and inbox[-1]["status"] == "received"
        w.chat_send_btn.click()
        assert not w.chat_send_btn.isEnabled()
        w.cur_session = w.workspace.new_session()["session_id"]
        w.refresh()
        assert not w.chat_send_btn.property("stopAction")
    finally:
        release.set()
        wait(app, lambda: not w._chat_turns)
    assert not late_actions
    assert w.workspace.sessions.get(sid)["messages"][-1]["text"]
    assert not w.workspace.sessions.get(w.cur_session)["messages"]
