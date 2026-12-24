# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mne
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QListWidgetItem

from eeg_harness.desktop.appearance import AppearanceManager
from eeg_harness.desktop.previews import (
    ArtifactPreview, PreviewData, PreviewThumbnail, load_preview, preview_service,
)
from eeg_harness.desktop.viewers import ImageViewer


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase.families():
        import os
        fonts = os.environ.get("WINDIR")
        if fonts and (font := Path(fonts) / "Fonts" / "msyh.ttc").is_file():
            QFontDatabase.addApplicationFont(str(font))
        app.setFont(QFont("Microsoft YaHei", 10))
    return app


def _wait(app, condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)
    assert condition(), "preview did not finish"


@pytest.fixture
def files(tmp_path):
    info = mne.create_info(["Fz", "Cz", "Pz"], 100., ["eeg"] * 3)
    t = np.arange(500) / 100.
    raw = mne.io.RawArray(np.array([np.sin(t * (i + 1) * 6) * 1e-6 for i in range(3)]),
                         info, verbose="ERROR")
    # Names intentionally do not encode FIF object types.
    raw_path = tmp_path / "连续数据.fif"
    raw.save(raw_path, overwrite=True, verbose="ERROR")
    epochs = mne.Epochs(raw, np.array([[100, 0, 1], [250, 0, 1]]), {"Target": 1},
                        tmin=-.1, tmax=.3, baseline=None, preload=True, verbose="ERROR")
    epo_path = tmp_path / "试次.fif"
    epochs.save(epo_path, overwrite=True, verbose="ERROR")
    ave_path = tmp_path / "条件平均.fif"
    mne.write_evokeds(ave_path, epochs.average(), overwrite=True, verbose="ERROR")
    return {"raw": raw_path, "epochs": epo_path, "evoked": ave_path}


@pytest.mark.parametrize("kind", ["raw", "epochs", "evoked"])
def test_fif_preview_uses_real_object_and_does_not_write(files, kind, qapp):
    path = files[kind]
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_preview(path)
    assert not data.error, data.error
    assert data.kind == kind
    assert data.image is not None and not data.image.isNull()
    assert "只读预览" in data.summary
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert len(list(path.parent.iterdir())) == 3


@pytest.mark.parametrize("suffix", ["PNG", "jpg", "tiff", "webp", "gif", "bmp"])
def test_image_formats_unicode_paths_and_full_viewer(tmp_path, suffix, qapp):
    path = tmp_path / f"图片 测试.{suffix}"
    Image.new("RGB", (640, 240), "#af7541").save(path)
    data = load_preview(path)
    assert not data.error, data.error
    assert data.image.width() == 640 and data.image.height() == 240
    viewer = ImageViewer(path); viewer.resize(500, 360); viewer.show()
    qapp.processEvents(); viewer.fit_window()
    assert not viewer.pixmap_orig.isNull()
    assert viewer.label.width() <= viewer.scroll.viewport().width()
    viewer.set_zoom(2)
    assert viewer.label.width() == 1280
    viewer.close()


def test_svg_and_failed_image_are_explicit(tmp_path, qapp):
    svg = tmp_path / "plot.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="80" height="40">'
                   '<rect width="80" height="40" fill="red"/></svg>')
    assert not load_preview(svg).image.isNull()
    bad = tmp_path / "bad.png"; bad.write_bytes(b"not an image")
    assert "解码" in load_preview(bad).error
    assert load_preview(tmp_path / "missing.fif").error


def test_inline_table_and_json(tmp_path, qapp):
    table = tmp_path / "metrics.csv"; table.write_text("condition,value\nA,2\nB,3\n")
    data = load_preview(table)
    assert data.columns == ["condition", "value"]
    assert data.rows == [["A", "2"], ["B", "3"]]
    text = tmp_path / "ica.json"; text.write_text('{"remove": []}')
    assert '"remove": []' in load_preview(text).text


def test_thumbnail_async_and_resize_preserves_original(tmp_path, qapp):
    path = tmp_path / "plot.jpg"
    Image.new("RGB", (300, 100), "blue").save(path)
    thumb = PreviewThumbnail(path, "figure"); thumb.show()
    _wait(qapp, lambda: not thumb.original.isNull())
    assert thumb.pixmap() is not None and not thumb.pixmap().isNull()
    thumb.setFixedSize(90, 90); qapp.processEvents()
    assert thumb.pixmap().width() / thumb.pixmap().devicePixelRatio() <= 90
    preview_service().pool.waitForDone()
    thumb.close()


def test_old_selection_is_ignored_and_overwritten_files_refresh(tmp_path, qapp, monkeypatch):
    service = preview_service()
    service.pool.waitForDone(); qapp.processEvents()
    monkeypatch.setattr(service, "request", lambda _key: None)
    first = tmp_path / "first.png"; second = tmp_path / "second.png"
    Image.new("RGB", (60, 40)).save(first); Image.new("RGB", (80, 40)).save(second)
    panel = ArtifactPreview()
    panel.set_source(first); old_key = panel.key
    panel.set_source(second); current_key = panel.key
    panel._loaded(old_key, PreviewData(summary="stale"))
    assert panel.data is None
    panel._loaded(current_key, load_preview(second))
    assert panel.data.image.width() == 80
    Image.new("RGB", (180, 70)).save(second)
    panel.set_source(second)
    assert panel.key != current_key and panel.data is None
    panel.close()


@pytest.fixture
def window(tmp_path, qapp, monkeypatch):
    from eeg_harness.desktop import app as desktop_app

    manager = AppearanceManager(qapp, QSettings(str(tmp_path / "appearance.ini"), QSettings.IniFormat))
    monkeypatch.setattr(desktop_app, "HOME", tmp_path / "runs")
    monkeypatch.setattr(desktop_app, "ensure_manager", lambda: manager)
    win = desktop_app.MainWindow()
    win.resize(1280, 800); win.show(); qapp.processEvents()
    yield win
    preview_service().pool.waitForDone(); qapp.processEvents()
    win.close(); win.deleteLater()
    qapp.removeEventFilter(manager)
    qapp.styleHints().colorSchemeChanged.disconnect(manager._system_changed)
    manager.deleteLater()


def test_single_click_results_and_conversation_preview(window, files, qapp):
    window.cur = "preview-job"
    window.snap = {"manifest": {"artifacts": [
        {"artifact_id": kind, "kind": kind, "path": str(path), "sha256": "123abc"}
        for kind, path in files.items()]}}
    window._refresh_results(); window.select_view("results")
    item = window.art_list.item(1)
    QTest.mouseClick(window.art_list.viewport(), Qt.LeftButton,
                     pos=window.art_list.visualItemRect(item).center())
    _wait(qapp, lambda: window.art_preview.data is not None)
    assert window.art_preview.data.kind == "epochs"
    window._refresh_results()
    assert window.art_list.currentItem().data(Qt.UserRole) == "epochs"

    window.select_view("chat")
    for kind in files:
        item = QListWidgetItem(kind); item.setData(Qt.UserRole, kind)
        window.chat_artifacts.addItem(item)
    window.preview_artifact_id("evoked")
    _wait(qapp, lambda: window.chat_art_preview.data is not None)
    assert window.chat_art_preview.data.kind == "evoked"
    assert window.chat_art_preview.isVisible()
    card = window._artifact_card(window.snap["manifest"]["artifacts"][0])
    thumb = card.findChild(PreviewThumbnail)
    card.resize(650, 180); card.show(); qapp.processEvents()
    assert card.layout().itemAt(1).geometry().left() >= thumb.geometry().right()
    QTest.mouseClick(thumb, Qt.LeftButton)
    _wait(qapp, lambda: window.chat_art_preview.data is not None)
    assert window.chat_art_preview.data.kind == "raw"


def test_plugins_expand_with_wrapping_and_zoom(window, qapp):
    window.select_view("settings"); window.settings_tabs.setCurrentIndex(1)
    window.appearance.set_zoom(150)
    qapp.processEvents()
    table = window.plugin_table
    table.setColumnWidth(1, 230); qapp.processEvents(); table.fit_contents()
    assert table.rowCount() > 0
    assert table.minimumHeight() >= table.horizontalHeader().height() + sum(
        table.rowHeight(row) for row in range(table.rowCount()))
    assert min(table.rowHeight(row) for row in range(table.rowCount())) >= table.fontMetrics().height() * 2
    scroll = window.settings_tabs.widget(1)
    assert scroll.verticalScrollBar().maximum() > 0
    scroll.ensureWidgetVisible(table)
    qapp.processEvents()
    assert not table.verticalScrollBar().isVisible()
