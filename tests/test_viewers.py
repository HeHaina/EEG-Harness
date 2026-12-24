# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mne
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from eeg_harness.application.manual import load_annotations
from eeg_harness.desktop.viewers import EpochsViewer, EvokedViewer, RawViewer


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _raw(path: Path):
    info = mne.create_info(["Fz", "Cz", "Pz"], 100.0, ["eeg"] * 3)
    raw = mne.io.RawArray(np.random.default_rng(7).normal(0, 1e-6, (3, 400)), info, verbose="ERROR")
    raw.set_annotations(mne.Annotations([0.5], [0.01], ["1"]))
    raw.save(path, overwrite=True, verbose="ERROR")
    return raw


def test_raw_annotation_jump_uses_relative_samples_after_crop(tmp_path, qapp, monkeypatch):
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    path = tmp_path / "cropped-raw.fif"
    raw = mne.io.RawArray(np.zeros((1, 1800)), mne.create_info(["Cz"], 100, "eeg"),
                          first_samp=1200, verbose=False)
    raw.set_annotations(mne.Annotations([2.31, 2.31, 17.94], [0.] * 3, ["1", "2", "3"]))
    raw.save(path, verbose=False)
    viewer = RawViewer(path)
    for index, sample in [(0, 231), (2, 1794)]:
        item = viewer.annotation_list.item(index)
        assert round(item.data(Qt.UserRole) * 100) == sample
        viewer.annotation_list.itemDoubleClicked.emit(item)
        for width in [2., 10.]:
            viewer.page.setValue(width)
            markers = next(c for c in viewer.canvas.figure.axes[0].collections if c.get_gid() == "raw-annotations")
            assert [round(line[0, 0] * 100) for line in markers.get_segments()] == ([231, 231] if index == 0 else [1794])
            if index == 0:
                assert "1 / 2" in [label.get_text() for label in viewer.canvas.figure.axes[0].texts]
    viewer.close()


def test_raw_annotations_persist_across_mode_and_reopen(tmp_path, qapp, monkeypatch):
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    path = tmp_path / "raw.fif"
    _raw(path)
    viewer = RawViewer(path)
    viewer.start.setValue(0.2)
    viewer.end.setValue(0.8)
    viewer.label.setText("N2")
    viewer.mode.setCurrentText("PSG")
    viewer.add_annotation()
    assert viewer.save()
    viewer.undo()
    assert viewer.annotations == []
    viewer.undo_stack.clear()
    viewer.annotations = load_annotations(path)
    assert len(viewer.annotations) == 1
    assert viewer.annotations[0]["description"] == "N2"
    assert viewer.annotations[0]["mode"] == "PSG"
    assert not Path(str(path) + ".eeg-harness-annotations.json").exists()


def test_standalone_views_leave_original_directory_untouched(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from eeg_harness.core.store import JobStore
    from eeg_harness.application.manual import save_annotations
    from eeg_harness.desktop.feature_viewers import FrozenView
    root = tmp_path / "data"
    root.mkdir()
    source = root / "record.edf"
    source.write_bytes(b"record")
    legacy = root / "record.edf.eeg-harness-annotations.json"
    legacy.write_text('{"annotations":[{"description":"original"}]}')
    def fingerprint():
        return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
                for p in root.iterdir()}
    before = fingerprint()
    store = JobStore(tmp_path / "runs")
    assert load_annotations(source, store=store) == [{"description":"original"}]
    save_annotations(source, [], {}, store=store)
    assert load_annotations(source, store=store) == []
    target = FrozenView.directory(SimpleNamespace(store=store, job_id=None, source=source, view_id="VIEW-test"))
    assert target.is_relative_to(store.root)
    (target / "selection.json").write_text("{}")
    assert fingerprint() == before


def test_waveform_canvas_receives_navigation_keys(tmp_path, qapp):
    from PySide6.QtTest import QTest
    path = tmp_path / "测试-raw.fif"
    _raw(path)
    viewer = RawViewer(path)
    viewer.set_page(1)
    viewer.set_channel_count(2)
    viewer.show()
    qapp.processEvents()
    QTest.mouseClick(viewer.canvas, Qt.LeftButton)
    assert qapp.focusWidget() is viewer.canvas
    for key, position, channel in [(Qt.Key_End, 3, 0), (Qt.Key_Home, 0, 0),
                                   (Qt.Key_Right, 0.2, 0), (Qt.Key_Down, 0.2, 1)]:
        QTest.keyClick(qapp.focusWidget(), key)
        assert viewer.position == pytest.approx(position)
        assert viewer.ch_start == channel
    viewer.close()


def test_epochs_manual_exclusion_saves_new_version(tmp_path, qapp):
    raw_path = tmp_path / "raw.fif"
    raw = _raw(raw_path)
    events = np.array([[50, 0, 1], [150, 0, 1], [250, 0, 2]])
    epochs = mne.Epochs(raw, events, {"A": 1, "B": 2}, tmin=-0.1, tmax=0.2,
                        baseline=None, preload=True, verbose="ERROR")
    path = tmp_path / "input-epo.fif"
    epochs.save(path, overwrite=True, verbose="ERROR")
    viewer = EpochsViewer(path)
    viewer.trials.item(1).setCheckState(Qt.Unchecked)
    assert viewer.dirty
    viewer.trials.item(1).setCheckState(Qt.Checked)
    assert not viewer.dirty
    viewer.trials.item(1).setCheckState(Qt.Unchecked)
    assert viewer.save()
    output = Path(viewer.status.text().split("：", 1)[1])
    reviewed = mne.read_epochs(output, preload=False, verbose="ERROR")
    assert len(reviewed) == 2
    assert output != path


def test_native_epochs_browser_filtered_click_and_keys(tmp_path, qapp):
    from matplotlib.backend_bases import MouseEvent
    from PySide6.QtTest import QTest
    raw = _raw(tmp_path / "input-raw.fif")
    events = np.array([[50, 0, 1], [150, 0, 2], [250, 0, 1], [350, 0, 2]])
    epochs = mne.Epochs(raw, events, {"A": 1, "B": 2}, tmin=-.1, tmax=.1,
                        baseline=None, preload=True, verbose="ERROR")
    epochs.drop([0])
    path = tmp_path / "input-epo.fif"
    epochs.save(path, verbose="ERROR")
    viewer = EpochsViewer(path)
    viewer.resize(900, 600)
    viewer.show()
    viewer.condition.setCurrentText("B")
    qapp.processEvents()
    canvas = viewer.canvas
    canvas.draw()
    QTest.keyClick(canvas, Qt.Key_H)
    assert viewer.browser.mne.fig_histogram is not None
    QTest.keyClick(canvas, Qt.Key_H)
    QTest.keyClick(canvas, Qt.Key_A)
    assert viewer.trials.isVisible()
    ax = viewer.browser.mne.ax_main
    x, y = ax.transAxes.transform((.75, .5))
    MouseEvent("button_press_event", canvas, x, y, button=1)._process()
    assert viewer.keep == {0: True, 1: True, 2: False}
    assert viewer.dirty
    viewer.condition.setCurrentText("全部")
    assert viewer.browser.mne.bad_epochs == [3]
    assert viewer.save()
    output = Path(viewer.status.text().split("：", 1)[1])
    assert mne.read_epochs(output, verbose=False).selection.tolist() == [1, 2]
    assert mne.read_epochs(path, verbose=False).selection.tolist() == [1, 2, 3]
    viewer.deleteLater()


def test_evoked_measurement_has_units_and_report_payload(tmp_path, qapp):
    raw_path = tmp_path / "raw.fif"
    raw = _raw(raw_path)
    events = np.array([[50, 0, 1], [150, 0, 1]])
    epochs = mne.Epochs(raw, events, {"A": 1}, tmin=-0.1, tmax=0.3,
                        baseline=None, preload=True, verbose="ERROR")
    path = tmp_path / "input-evoked.fif"
    mne.write_evokeds(path, epochs["A"].average(), overwrite=True, verbose="ERROR")
    selected = []
    viewer = EvokedViewer(path, report_callback=selected.append)
    viewer.channel.setCurrentIndex(viewer.channel.count() - 1)
    assert viewer.channel.currentData() == viewer.channel.currentText()
    viewer.start.setValue(0)
    viewer.end.setValue(200)
    viewer.save_measurement()
    assert selected and selected[0]["unit"] == "µV"
    assert Path(selected[0]["path"]).exists()


def test_main_window_has_worklist_entry_and_empty_new_session(tmp_path, qapp, monkeypatch):
    from eeg_harness.desktop import app as desktop_app

    monkeypatch.setattr(desktop_app, "HOME", tmp_path / "runs")
    window = desktop_app.MainWindow()
    assert [key for key, _ in desktop_app.VIEWS] == ["chat", "workbench", "database", "settings"]
    assert len(window.sessions) == 1
    assert window.sessions[0]["runs"] == []
    window.new_session()
    window.chat_input.setPlainText("draft")
    window.new_session()
    assert len(window.sessions) == 1
    assert window.chat_input.toPlainText() == "draft"
    assert window.cur is None and window.snap is None
    window.close()


def test_raw_channel_polarity_is_display_only(tmp_path, qapp):
    from types import SimpleNamespace
    path = tmp_path / "sample-raw.fif"
    original = _raw(path)
    viewer = RawViewer(path)
    viewer.canvas.draw()
    tick = viewer.canvas.figure.axes[0].get_yticklabels()[0].get_window_extent()
    viewer._on_dblclick(SimpleNamespace(x=(tick.x0+tick.x1)/2, y=(tick.y0+tick.y1)/2,
                                        dblclick=True, button=1, inaxes=None, xdata=None))
    assert viewer.channel_polarity == {0: -1}
    np.testing.assert_allclose(viewer._view["data"][0], -original.get_data()[0] * 1e6, rtol=2e-7)
    np.testing.assert_allclose(viewer.raw.get_data(), original.get_data(), rtol=2e-7)
    viewer.close()


def test_dual_gfp_view_does_not_need_channel_axis(tmp_path, qapp, monkeypatch):
    from eeg_harness.desktop.feature_viewers import FeatureViewer
    from eeg_harness.measures.base import FeatureResult, FeatureSpec, TensorArtifact
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    axes = [{"name": "condition", "values": ["A"]},
            {"name": "method", "values": ["evoked_gfp", "induced_gfp"]},
            {"name": "time_ms", "values": [0., 50., 100.]}]
    feature = FeatureResult(FeatureSpec("dual_gfp", {}), [],
                            TensorArtifact(np.arange(6).reshape(1, 2, 3), axes, "µV"), {"source": "a"*64})
    digest = feature.save(tmp_path)
    viewer = FeatureViewer(tmp_path / digest / "manifest.json")
    assert viewer.valid and set(viewer.controls) == {"condition", "flip"}
    assert len(viewer.canvas.figure.axes[0].lines) == 2
    viewer.close()


def test_bundled_plugins_are_explicit_and_wavelet_does_not_mutate_input(tmp_path):
    from eeg_harness.plugins import load_plugin
    pytest.importorskip("pywt")
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    data = np.random.default_rng(8).normal(0, 1e-6, (8, 512))
    raw = mne.io.RawArray(data, mne.create_info(names, 128, "eeg"), verbose="ERROR")
    with pytest.raises(ValueError):
        load_plugin("wavelet_rls", "preprocess", disabled={"wavelet_rls"})
    clean = load_plugin("wavelet_rls", "preprocess")(raw)
    np.testing.assert_array_equal(raw.get_data(), data)
    assert clean is not raw and np.isfinite(clean.get_data()).all()
    assert not np.array_equal(clean.get_data(), data)
    evoked = mne.EvokedArray(data, raw.info, tmin=0)
    plot = load_plugin("truly_topomap", "visualization")(evoked, "series", [100, 200])
    for fmt in ("svg", "pdf"):
        out = tmp_path / f"scalp.{fmt}"
        plot.savefig(out, dpi=600)
        assert out.stat().st_size > 1000


def test_locations_support_locs_and_ced(tmp_path):
    from eeg_harness.plugins.truly_topomap import read_locations
    locs = tmp_path / "sample.locs"
    locs.write_text("1 -45 .4 Fp1\n2 45 .4 Fp2\n3 180 .3 Pz\n", encoding="utf8")
    assert read_locations(locs).ch_names == ["Fp1", "Fp2", "Pz"]
    ced = tmp_path / "sample.ced"
    ced.write_text("Number labels X Y Z\n1 Fp1 1 1 .2\n2 Fp2 1 -1 .2\n3 Pz -1 0 .6\n", encoding="utf8")
    locations = read_locations(ced).get_positions()["ch_pos"]
    assert locations["Fp1"][0] < 0 < locations["Fp2"][0]
    assert locations["Pz"][1] < 0 < locations["Fp1"][1]


def test_workbench_conversation_retains_draft_and_closes_on_independent_preview(tmp_path, qapp, monkeypatch):
    from eeg_harness.desktop import app as desktop_app

    monkeypatch.setattr(desktop_app, "HOME", tmp_path / "runs")
    window = desktop_app.MainWindow()
    window.select_view("workbench")
    window.chat_input.setPlainText("draft message")
    assert window.wb_conversation.isHidden()
    window.wb_conversation_toggle.setChecked(True)
    assert window.chat_main.parentWidget() is window.wb_conversation
    assert not window.wb_conversation.isHidden()
    window.viewing_target = (str(tmp_path / "unrelated.fif"), None)
    window._refresh_workbench()
    assert window.wb_conversation.isHidden()
    assert not window.wb_conversation_toggle.isEnabled()
    window.select_view("chat")
    assert window.chat_split.indexOf(window.chat_main) == 1
    assert window.chat_input.toPlainText() == "draft message"
    window.close()


def test_erplab_read_only_workbench_opens_named_conditions_and_preserves_units(tmp_path, qapp, monkeypatch):
    from scipy.io import savemat
    from eeg_harness.desktop import app as desktop_app
    from eeg_harness.desktop.condition_erp_viewer import ConditionERPViewer

    monkeypatch.setattr(desktop_app, "HOME", tmp_path / "runs")
    file = tmp_path / "averaged.erp"
    values = np.array([[[1., 2.], [3., 5.], [6., 7.]]])
    savemat(file, {"ERP": {"nchan": 1, "pnts": 3, "nbin": 2, "bindata": values,
                          "times": [-100, 0, 100], "chanlocs": {"labels": "Pz"},
                          "bindescr": ["Control", "Target"]}})
    before = file.read_bytes()
    window = desktop_app.MainWindow()
    assert window._drop_records([file])
    viewer = window.feature_host.itemAt(0).widget()
    assert isinstance(viewer, ConditionERPViewer)
    assert viewer.condition.itemText(1) == "Target"
    assert viewer.channel.itemText(0) == "Pz"
    np.testing.assert_allclose(viewer.canvas.figure.axes[0].lines[0].get_ydata(), values[0, :, 0])
    assert not window.store.list_jobs()
    assert file.read_bytes() == before
    window.close()


def test_workbench_evidence_and_tensor_are_structured_and_read_only(tmp_path, qapp):
    import json
    from eeg_harness.core.file_inspector import inspect_file
    from eeg_harness.desktop.evidence_viewers import DlTensorViewer, IntakeCheckViewer
    from eeg_harness.desktop.viewers import create_viewer

    evidence = tmp_path / "input_evidence.json"
    evidence.write_text(json.dumps({"sample_rate": 100, "coord_status": "all_nan", "duration_s": 12,
                                    "channels": [{"name": "Cz", "type": "eeg"}],
                                    "counts": {"annotations": {"T1": 2}},
                                    "streams": {"annotations": [["T1", 0], ["T1", 100]]}}), encoding="utf8")
    intake = create_viewer(evidence)
    assert isinstance(intake, IntakeCheckViewer)
    assert len(intake.plot.figure.axes) == 2
    folder = tmp_path / "bundle"
    folder.mkdir()
    np.save(folder / "X.npy", np.arange(120).reshape(4, 2, 15))
    np.save(folder / "y.npy", np.array([0, 1, 0, 1]))
    np.save(folder / "subject_ids.npy", np.array(["A", "A", "B", "B"]))
    path = folder / "export_manifest.json"
    path.write_text(json.dumps({"folds": [{"train": [0, 1], "test": [2, 3]},
                                         {"train": [0, 2], "test": [1, 3]}]}), encoding="utf8")
    assert inspect_file(folder).object_type == "dl_tensor"
    viewer = create_viewer(path)
    assert isinstance(viewer, DlTensorViewer)
    assert viewer.fold_rows()[0][-1] == "被试零重叠"
    assert viewer.fold_rows()[1][-1] == "被试有重叠"
    viewer.trial.setValue(3)
    assert len(viewer.plot.figure.axes[0].lines) == 2
    viewer.close()
    intake.close()


def test_workbench_extracts_current_epochs_and_displays_feature_views(tmp_path, qapp, monkeypatch):
    from eeg_harness.core.objects import Artifact, Plan, sha256_file
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop.viewers import create_viewer

    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    window = desktop.MainWindow()
    job = "JOB-image-test"
    window.store.create_job(Plan(job, "features", "test"))
    work = window.store.job_dir(job) / "work"
    work.mkdir(exist_ok=True)
    path = work / "clean-epo.fif"
    names = ["Fp1", "Fp2", "F3", "F4", "Cz", "Pz"]
    info = mne.create_info(names, 128, "eeg")
    info.set_montage("standard_1020")
    data = np.random.default_rng(92).normal(0, 1e-6, (12, len(names), 192))
    events = np.column_stack([np.arange(12)*210, np.zeros(12, dtype=int), np.tile([1, 2], 6)])
    mne.EpochsArray(data, info, events, tmin=-.2, event_id={"A": 1, "B": 2}, verbose="ERROR").save(path, verbose="ERROR")
    manifest = window.store.load_manifest(job)
    artifact = manifest.add(Artifact("EP-fixture", "epochs", path.name, sha256_file(path), "epochs"))
    window.store.save_manifest(manifest)
    window.store.activate(job, "epochs", artifact)
    for kind in ("dual_gfp", "spectral", "tfr", "connectivity"):
        feature = window._save_workbench_feature(job, kind, path)
        panel = create_viewer(feature, job_id=job, store=window.store)
        assert panel.valid, (kind, panel.status.text())
        if kind == "connectivity":
            panel.controls["display"].setCurrentIndex(1)
            panel.controls["network_filter"].setValue(100)
            assert panel.valid and len(panel.canvas.figure.axes[0].lines) == 0
        panel.close()
    window.close()


def test_titlebar_dot_gesture_and_subrecord_sheet(qapp, monkeypatch):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QWidget
    from eeg_harness.desktop.titlebar import WindowTitleBar, _SignalSheet, _read_subrecord

    host = QWidget()
    host.resize(800, 600)
    bar = WindowTitleBar(host)
    bar.resize(800, 30)

    calls = []
    monkeypatch.setattr(bar, "_open_subrecord", lambda: calls.append(1))

    def send_click(ev_type):
        pt = QPointF(bar.dot.width() / 2.0, bar.dot.height() / 2.0)
        qapp.sendEvent(bar.dot, QMouseEvent(ev_type, pt, pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))

    for ev_type in (
        QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonPress,
        QEvent.MouseButtonDblClick, QEvent.MouseButtonPress, QEvent.MouseButtonDblClick,
    ):
        send_click(ev_type)
    assert calls == [] and not host.isMaximized()
    send_click(QEvent.MouseButtonPress)
    assert len(calls) == 1 and not host.isMaximized()
    send_click(QEvent.MouseButtonPress)
    assert len(calls) == 1

    text = _read_subrecord()
    assert isinstance(text, str) and len(text.encode("utf-8")) == 2134
    for tokens in (
        {"MODE": "dark", "ACCENT": "#DDA15E"},
        {"MODE": "light", "ACCENT": "#2F6F6D"},
    ):
        sheet = _SignalSheet(text, parent=host, tokens=tokens)
        sheet._scope._tick()
        qapp.processEvents()
        assert sheet._body.verticalScrollBar().value() == 0
        assert not sheet.grab().isNull()
        sheet.close()
    host.close()
