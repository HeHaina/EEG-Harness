# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from eeg_harness.application.erp_core_demo import SUBJECTS, subject_equal
from eeg_harness.intake.profiler import channel_type


def test_equal_subject_erp_and_between_subject_sem():
    times = np.arange(8)
    waves = np.array([[times + subject, times / 2 + 2 * subject] for subject in range(5)])
    individual, mean, sem = subject_equal(waves)
    np.testing.assert_allclose(individual[:, 2], waves[:, 0] - waves[:, 1])
    np.testing.assert_allclose(mean[2], mean[0] - mean[1])
    np.testing.assert_allclose(sem[2], np.sqrt(2.5 / len(SUBJECTS)))


def test_eeglab_prefixed_ocular_channels_remain_auxiliary():
    assert channel_type("(uncorr) HEOG") == "eog"
    assert channel_type("(uncorr) VEOG") == "eog"
    assert channel_type("POz") == "eeg"


def test_golden_workbench_member_state_and_owner_isolation(tmp_path, monkeypatch):
    from eeg_harness.application import erp_core_demo
    from eeg_harness.application.delivery_basket import load_basket
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop import golden_erp

    monkeypatch.setattr(desktop, "HOME", tmp_path / "home")
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.IniFormat)
    monkeypatch.setattr(desktop, "QSettings", lambda *_: settings)
    app = QApplication.instance() or QApplication([])
    window = desktop.MainWindow()
    window.resize(1600, 900)
    window.show()
    session = window.workspace.new_session()
    members = [{"subject_id": subject, "job_id": f"JOB-{subject}"} for subject in SUBJECTS]
    for member in members:
        window.workspace.sessions.link_run(session["session_id"], {"job_id": member["job_id"]})
    root = window.workspace.store.root
    (root / erp_core_demo.DEMO_FILE).write_text("{}", encoding="utf-8")
    demo = {"schema": 1, "cohort_id": "test", "session_id": session["session_id"], "study_id": "ST-test",
            "members": members, "conditions": {}, "erp": "group.npz"}
    np.savez(root / "group.npz", times_s=np.linspace(-.2, .8, 21), channels=["Pz", "Fz"],
             waves_uv=np.ones((5, 2, 2, 21)))
    monkeypatch.setattr(erp_core_demo, "read_demo", lambda _: demo)
    monkeypatch.setattr(desktop.MainWindow, "wb_bind_golden_inspector", lambda _: None)
    monkeypatch.setattr(golden_erp.GoldenErpView, "_array_layout", lambda *_: None)
    monkeypatch.setattr("eeg_harness.core.study.StudyStore.load", lambda *_: {"payload": {"members": members}})
    monkeypatch.setattr("eeg_harness.core.study.StudyStore.read_epochs", lambda *a, **k: None)
    monkeypatch.setattr("eeg_harness.measures.common.sensor_xy", lambda _: {})
    try:
        window.cur_session = session["session_id"]
        assert window.open_golden_demo(root)
        app.processEvents()
        assert all(button.isVisible() for button in window.wb_phase_buttons)
        assert window.wb_phase == 4 and window.golden_member is None
        group_owner = window.current_basket_owner()
        window.golden_pane.wave.figure.axes[0].set_xlim(-100, 550)
        row = window.wb_records.findItems("   S03", Qt.MatchExactly)[0]
        QTest.mouseClick(window.wb_records.viewport(), Qt.LeftButton, pos=window.wb_records.visualItemRect(row).center())
        assert window.golden_member == "S03" and window.wb_phase == 4
        window.golden_pane.channel.setCurrentIndex(window.golden_pane.channel.findData("Fz"))
        window._add_workbench_asset()
        s03_owner = window.current_basket_owner()
        s03_items = load_basket(s03_owner, home=window.user_home_root())
        assert len(s03_items) == 1 and s03_items[0]["view_params"]["channel"] == "Fz"
        assert not load_basket(group_owner, home=window.user_home_root())
        QTest.mouseClick(window.wb_next_member, Qt.LeftButton)
        assert window.golden_member == "S04" and not load_basket(window.current_basket_owner(), home=window.user_home_root())
        QTest.mouseClick(window.wb_previous_member, Qt.LeftButton)
        assert window.golden_member == "S03" and window.golden_pane.channel.currentData() == "Fz"
        QTest.mouseClick(window.wb_back_to_group, Qt.LeftButton)
        assert window.golden_member is None
        assert window.golden_pane.wave.figure.axes[0].get_xlim() == (-100, 550)
    finally:
        from PySide6.QtCore import QEvent
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


def test_cold_start_lands_on_golden_homepage(tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent
    from eeg_harness.desktop import app as desktop

    monkeypatch.setattr(desktop, "HOME", tmp_path / "home")
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.IniFormat)
    monkeypatch.setattr(desktop, "QSettings", lambda *_: settings)
    app = QApplication.instance() or QApplication([])
    window = desktop.MainWindow()
    window.resize(1440, 860)
    window.show()
    app.processEvents()
    try:
        assert window._is_golden_session()
        assert window.golden_demo is not None
        assert window.sess_list.count() >= 1
        assert window.sess_list.item(0).data(Qt.UserRole) == window.golden_session_id
        assert not hasattr(window, "wb_pages") and not hasattr(window, "report_tab")
        assert window.btn_delivery_center.isVisible()
    finally:
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
