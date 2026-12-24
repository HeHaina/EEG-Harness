# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Workspace-local preset library shared by montage and processing profiles."""
from functools import lru_cache
import json
from pathlib import Path
from uuid import uuid4

import mne
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QComboBox, QListWidget,
                               QPlainTextEdit, QLabel, QPushButton, QFileDialog, QInputDialog,
                               QMessageBox, QListWidgetItem)
from PySide6.QtCore import Qt

from ..core.store import atomic_write_json
from ..i18n import N_, tr
from ..intake.profiler import normalize_channel_name
from .viewers import FigureCanvas

_CATEGORIES = (N_("我的常用与定制"), N_("历史与自定义兼容"), N_("国际标准"), N_("标准设备布局"))
_PRESETS = (
    ("standard_1020", "10–20", 2), ("standard_1005", "10–5", 2),
    ("biosemi32", "BioSemi 32", 3), ("biosemi64", "BioSemi 64", 3),
    ("easycap-M1", "EasyCap M1", 3),
)


@lru_cache(maxsize=1)
def _cached_montage_entries():
    entries = []
    for key, title, category in _PRESETS:
        positions = mne.channels.make_standard_montage(key).get_positions()["ch_pos"]
        normalized = frozenset(normalize_channel_name(name).casefold() for name in positions)
        entries.append((key, title, category, positions, normalized))
    return tuple(entries)


def rank_layouts(names):
    labels = {normalize_channel_name(name).casefold() for name in names}
    scores = []
    for key, title, category, positions, normalized in _cached_montage_entries():
        matches = len(labels & normalized)
        similarity = matches / len(labels | normalized) if (labels or normalized) else 0.0
        scores.append((matches, similarity, key, title, category, positions))
    return sorted(scores, key=lambda row: (-row[0], -row[1], row[2]))


def open_library(window):
    dialog = QDialog(window)
    dialog.setWindowTitle(tr("定位与预处理模板"))
    dialog.resize(840, 600)
    root = QVBoxLayout(dialog)
    mode, category = QComboBox(), QComboBox()
    mode.addItem(tr("电极定位"), "locations")
    mode.addItem(tr("固定预处理管道"), "pipelines")
    for index, source in enumerate(_CATEGORIES):
        category.addItem(tr(source), index)  # i18n: dynamic
    bar = QHBoxLayout()
    for widget in (mode, category):
        bar.addWidget(widget)
    root.addLayout(bar)
    items = QListWidget()
    root.addWidget(items)
    editor = QPlainTextEdit()
    root.addWidget(editor)
    canvas = FigureCanvas(Figure(layout="constrained"))
    root.addWidget(canvas, 1)
    message = QLabel()
    message.setWordWrap(True)
    root.addWidget(message)
    panel = getattr(window, "_viewer", None)
    raw = getattr(panel, "raw", None)
    if raw is None and window.viewing_target:
        from ..io.registry import read_raw
        try:
            with read_raw(window.viewing_target[0], preload=False) as recording:
                names = recording.ch_names
        except (OSError, ValueError, RuntimeError):
            names = []
    else:
        names = list(raw.ch_names) if raw is not None else []
    ranked = rank_layouts(names)
    data_dir = Path(window.store.root) / "_presets"
    selected = {}

    def add(title, value):
        item = QListWidgetItem(title)
        item.setData(Qt.UserRole, value)
        items.addItem(item)

    def populate():
        kind, drawer = mode.currentData(), category.currentData()
        items.clear()
        editor.setVisible(kind == "pipelines")
        canvas.setVisible(kind == "locations")
        use.setVisible(True)
        load.setVisible(kind == "locations" and drawer == 1)
        for source in sorted((data_dir / kind).glob("*.json")):
            try:
                payload = json.loads(source.read_bytes())
                if payload.get("schema_version") != 1 or payload.get("category") != drawer:
                    continue
                add(payload["name"], payload)
            except (OSError, ValueError, KeyError):
                continue
        if kind == "locations":
            for count, _, key, title, group, positions in ranked:
                if group == drawer:
                    add(f"{title} · {count}/{len(names)}", {"montage": key})
            message.setText(tr("推荐前两项：{choices}", choices=" / ".join(row[3] for row in ranked[:2])) if names else "")
        if kind == "pipelines" and drawer == 2:
            for low, high in ((.1, 30), (1, 40)):
                add(f"{low:g}–{high:g} Hz", {"config": {"filter": {"l_freq": low, "h_freq": high},
                                                              "reference": "average", "epoch": {"tmin": -.2, "tmax": .8}}})
        if kind == "pipelines" and drawer == 3:
            add(tr("8 导小波去眼电 · 人工复核"), {"config": {"eog_cleanup": "wavelet_rls"}})
        if items.count():
            items.setCurrentRow(0)

    def display(item):
        if not item:
            return
        selected.clear()
        selected.update(item.data(Qt.UserRole))
        if mode.currentData() == "pipelines":
            editor.setPlainText(json.dumps(selected["config"], ensure_ascii=False, indent=2))
            return
        positions = selected.get("positions")
        if positions is None:
            positions = mne.channels.make_standard_montage(selected["montage"]).get_positions()["ch_pos"]
        figure = canvas.figure
        figure.clear()
        axis = figure.subplots()
        normalized = {normalize_channel_name(name).casefold() for name in names}
        matched = set()
        for name, xyz in positions.items():
            key = normalize_channel_name(name).casefold()
            found = key in normalized
            if found:
                matched.add(key)
            axis.scatter(*xyz[:2], s=22, facecolor="#33835d" if found else "none", edgecolor="#88949e")
            if found:
                axis.annotate(name, xyz[:2], fontsize=7)
        from ..intake.profiler import channel_type
        auxiliary = [n for n in names if channel_type(n) != "eeg"]
        unmatched = [n for n in names if channel_type(n) == "eeg" and normalize_channel_name(n).casefold() not in matched]
        axis.set_title(tr("匹配 {matched} · 辅助 {aux} · 未定位 {missing}", matched=len(matched), aux=len(auxiliary), missing=len(unmatched)))
        axis.set_aspect("equal")
        axis.axis("off")
        message.setText(tr("未定位：{names}", names=", ".join(unmatched)) if unmatched else "")
        if auxiliary:
            axis.text(.01, .02, ", ".join(auxiliary), color="#a16e18", transform=axis.transAxes)
        canvas.draw_idle()

    def save_preset(use_now=False):
        kind = mode.currentData()
        title, accepted = QInputDialog.getText(dialog, tr("另存为我的模板"), tr("模板名称"))
        if not accepted or not title.strip():
            return
        try:
            if kind == "pipelines":
                config = json.loads(editor.toPlainText())
                if not isinstance(config, dict) or not config or set(config) - {"filter", "notch", "reference", "reference_channels", "epoch", "resample", "eog_cleanup"}:
                    raise ValueError(tr("模板只接受滤波、陷波、参考、重采样和分段配置"))
                if config.get("eog_cleanup") == "wavelet_rls" and "wavelet_rls" in window.settings.value("plugins/disabled", [], type=list):
                    raise ValueError(tr("插件不可用于当前操作：{name}", name="wavelet_rls"))
                payload = {"config": config}
            else:
                payload = {key: value for key, value in selected.items() if key in {"montage", "positions"}}
                if not payload:
                    return
            path = data_dir / kind / f"{uuid4().hex}.json"
            atomic_write_json(path, {"schema_version": 1, "name": title.strip(), "category": 0, **payload})
            if use_now:
                config_path = path.with_suffix(".config.json")
                atomic_write_json(config_path, config if kind == "pipelines" else {"electrode_layout": payload})
                window.workspace.sessions.update_draft(window._ensure_session(), config=str(config_path))
                dialog.accept()
            else:
                category.setCurrentIndex(0)
                populate()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(dialog, tr("定位与预处理模板"), str(exc))

    def import_layout():
        path, _ = QFileDialog.getOpenFileName(dialog, tr("导入电极位置"), "", "EEGLAB (*.locs *.ced)")
        if path:
            from ..plugins.truly_topomap import read_locations
            try:
                positions = read_locations(path).get_positions()["ch_pos"]
                add(Path(path).stem, {"positions": {name: xyz.tolist() for name, xyz in positions.items()}})
                items.setCurrentRow(items.count()-1)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(dialog, tr("导入电极位置"), str(exc))

    actions = QHBoxLayout()
    for text, callback in ((N_("导入电极位置"), import_layout), (N_("另存为我的模板"), save_preset),
                           (N_("保存并用于后续执行"), lambda: save_preset(True))):
        button = QPushButton(tr(text))  # i18n: dynamic
        button.clicked.connect(callback)
        actions.addWidget(button)
    load, _, use = (actions.itemAt(i).widget() for i in range(3))
    root.addLayout(actions)
    items.currentItemChanged.connect(display)
    mode.currentIndexChanged.connect(populate)
    category.currentIndexChanged.connect(populate)
    category.setCurrentIndex(2)
    populate()
    dialog.exec()
