# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from eeg_harness.desktop.app import Composer, RunWorker
from eeg_harness.core.objects import Event, now_iso
from eeg_harness.core.store import JobStore
from eeg_harness.application.sessions import SessionStore


def test_click_scrolled_chat_history_keeps_position(tmp_path, monkeypatch):
    from eeg_harness.desktop import app as desktop
    from eeg_harness.agent import llm
    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    monkeypatch.setattr(llm, "is_configured", lambda: False)
    app = QApplication.instance() or QApplication([])
    w = desktop.MainWindow()
    w.new_session()
    try:
        for i in range(55):
            w.workspace.sessions.create(f"历史对话 {i}")
        w.refresh()
        w.show()
        app.processEvents()
        hist = w.sess_list
        bar = hist.verticalScrollBar()
        bar.setValue(bar.maximum() // 2)
        app.processEvents()
        viewport = hist.viewport().rect()
        visible = [hist.item(i) for i in range(hist.count())
                   if hist.item(i).data(Qt.UserRole) != w.cur_session
                   and viewport.contains(hist.visualItemRect(hist.item(i)).center())]
        assert visible
        item = min(visible, key=lambda item: abs(hist.visualItemRect(item).center().y() - viewport.center().y()))
        pos = hist.visualItemRect(item).center()
        target = item.data(Qt.UserRole)
        before = bar.value()
        assert before > 0 and target != w.cur_session
        QTest.mouseClick(hist.viewport(), Qt.LeftButton, pos=pos)
        app.processEvents()
        assert w.cur_session == target and bar.value() == before
        assert not w.chat_use_model.isEnabled() and "未配置" in w.chat_use_model.text()
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        w.refresh()
        w.chat_use_model.click()
        assert w.chat_use_model.isChecked() and "已开启" in w.chat_use_model.text()
    finally:
        w.close()


def test_input_method_return_cannot_send():
    app = QApplication.instance() or QApplication([])
    editor = Composer()
    sent = []
    editor.submitted.connect(lambda: sent.append(editor.toPlainText()))
    app.sendEvent(editor, QInputMethodEvent("nao", []))
    QTest.keyClick(editor, Qt.Key_Return)
    assert not sent
    commit = QInputMethodEvent()
    commit.setCommitString("脑")
    app.sendEvent(editor, commit)
    QTest.keyClick(editor, Qt.Key_Return, Qt.ShiftModifier)
    QTest.keyClick(editor, Qt.Key_Return)
    assert sent == ["脑\n"]


def test_worker_notifies_after_event_is_durable(tmp_path):
    app = QApplication.instance() or QApplication([])
    store = JobStore(tmp_path)
    store.job_dir("JOB-test").mkdir(parents=True, exist_ok=True)
    class Runner:
        def run(self, job_id, max_steps):
            store.append_event(Event(now_iso(), job_id, "pipeline", "step.started"))
    runner = Runner()
    runner.store = store
    worker = RunWorker(runner, "JOB-test")
    seen = []
    worker.step_event.connect(seen.append)
    worker.start()
    assert worker.wait(5000)
    app.processEvents()
    assert seen == store.events("JOB-test") and len(seen) == 1


def test_trigger_is_shared_by_all_runs_of_one_message(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create()["session_id"]
    msg = store.add_message(session, "user", "处理目录")["message_id"]
    for job in ["a","b"]:
        store.link_run(session, {"job_id": job}, msg)
    assert [r["trigger_message_id"] for r in store.get(session)["runs"]] == [msg,msg]


def test_independent_file_does_not_offer_other_jobs_approval(tmp_path, monkeypatch):
    import mne
    import numpy as np
    from eeg_harness.desktop import app as desktop
    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    app = QApplication.instance() or QApplication([])
    window = desktop.MainWindow()
    window.new_session()
    window.cur = "JOB-other"
    window.snap = {"plan": {"input_root": str(tmp_path / "A.edf")}, "manifest": {}}
    path = tmp_path / "B-raw.fif"
    mne.io.RawArray(np.zeros((1, 200)), mne.create_info(["Cz"], 100, "eeg"),
                    verbose=False).save(path, verbose=False)
    assert window.open_path_viewer(str(path), embed=True)
    assert window.viewing_target == (str(path.resolve()), None)
    assert window.wb_next.isHidden() and not window.wb_process.isEnabled()
    assert not hasattr(window, "wb_pages") and not hasattr(window, "report_tab")
    assert not window.preview_banner.isHidden()
    window._use_preview()
    assert window.workspace.sessions.get(window.cur_session)["draft"]["input"] == str(path.resolve())
    assert not window.workspace.sessions.get(window.cur_session)["runs"]
    window.close()


def test_workbench_splitters_remain_visible_and_resizable(tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, QSettings
    from eeg_harness.desktop import app as desktop

    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.IniFormat)
    monkeypatch.setattr(desktop, "QSettings", lambda *_: settings)
    appearance = desktop.ensure_manager()
    monkeypatch.setattr(appearance, "settings", settings)
    old_zoom = appearance.config.zoom
    appearance.set_zoom(120)
    window = desktop.MainWindow()
    window.resize(1280, 820)
    window.select_view("workbench")
    window.show()
    app.processEvents()

    assert window.wb_right.isVisible()
    assert window.wb_splitter.count() == 3
    assert not window.wb_splitter.isCollapsible(0)
    assert not window.wb_splitter.isCollapsible(1)
    assert not window.wb_splitter.isCollapsible(2)
    assert not window.wb_artifact_panel.isVisible()
    window.wb_details.click()
    app.processEvents()
    assert window.wb_artifact_panel.isVisible()

    before = window.wb_splitter.sizes()
    assert before[1] > before[0]
    handle = window.wb_splitter.handle(1)
    center = handle.rect().center()
    QTest.mousePress(handle, Qt.LeftButton, pos=center)
    QTest.mouseMove(handle, center + QPoint(45, 0), 100)
    QTest.mouseRelease(handle, Qt.LeftButton, pos=center + QPoint(45, 0))
    app.processEvents()
    after = window.wb_splitter.sizes()
    assert after[0] > before[0] and after[1] < before[1]
    assert after[0] >= 190 and after[1] >= 320 and after[2] >= 274
    window.close()
    reopened = desktop.MainWindow()
    reopened.resize(1280, 820)
    reopened.select_view("workbench")
    reopened.show()
    app.processEvents()
    assert all(abs(a - b) <= 1 for a, b in zip(reopened.wb_splitter.sizes(), after))
    reopened.close()
    appearance.set_zoom(old_zoom)


def test_chat_defers_hidden_panel_refresh_until_open(tmp_path, monkeypatch):
    from eeg_harness.desktop import app as desktop
    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    app = QApplication.instance() or QApplication([])
    window = desktop.MainWindow()
    try:
        window.new_session()
        calls = []
        for key in ("workbench", "plan", "review", "results", "report", "spec"):
            monkeypatch.setattr(window, "_refresh_" + key, lambda key=key: calls.append(key))
        window.load_snapshot()
        assert calls == []
        window.select_view("review")
        assert calls == ["review"]
        window.select_view("chat")
        window.select_view("review")
        assert calls == ["review"]
        window.load_snapshot()
        assert calls == ["review", "review"]
    finally:
        window.close()
