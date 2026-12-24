# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import json
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QLineEdit,
    QLabel,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QCheckBox,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib import pyplot as plt
from ..core.objects import sha256_file, new_id


def open_plot(panel, initial=""):
    e = panel._selected()
    dlg = QDialog(panel)
    install_i18n().bind_text(dlg, "ERP 地形图", prop="windowTitle")
    dlg.resize(960, 680)
    v = QVBoxLayout(dlg)
    bar = QHBoxLayout()
    v.addLayout(bar)
    mode = QComboBox()
    install_i18n().bind_combo(
        mode,
        (("single", N_("单时刻")), ("window", N_("时间窗平均")), ("series", N_("序列"))),
    )
    bar.addWidget(mode)
    points = QLineEdit(initial or str(round(e.times[len(e.times) // 2] * 1000, 3)))
    time_label = QLabel()
    install_i18n().bind_text(time_label, "时刻 (ms)")
    bar.addWidget(time_label)
    bar.addWidget(points)
    resolution = QComboBox()
    for dpi in (300, 600):
        resolution.addItem(f"{dpi} DPI", dpi)
    bar.addWidget(resolution)
    layout_path = QLineEdit()
    layout_path.setReadOnly(True)
    install_i18n().bind_text(layout_path, "自选电极位置", prop="placeholderText")
    bar.addWidget(layout_path)
    choose_layout = QPushButton(tr("导入电极位置"))
    def select_layout():
        selected, _ = QFileDialog.getOpenFileName(dlg, tr("导入电极位置"), "", "EEGLAB (*.locs *.ced)")
        if selected:
            layout_path.setText(selected)
            draw()
    choose_layout.clicked.connect(select_layout)
    bar.addWidget(choose_layout)
    state = {}
    status = QLabel()
    buttons = QHBoxLayout()

    def draw():
        try:
            ms = [float(t) for t in points.text().replace("，", ",").split(",")]
            selected = mode.currentData()
            if len(ms) > 1 and initial and mode.currentIndex() == 0 and not state:
                mode.setCurrentIndex(2)
                selected = mode.currentData()
            from ..plugins import load_plugin
            disabled = panel.appearance.settings.value("plugins/disabled", [], type=list)
            render = load_plugin("truly_topomap", "visualization", disabled=disabled)
            fig = render(e, selected, ms, layout=layout_path.text() or None)
            canvas = FigureCanvasQTAgg(fig)
            if "canvas" in state:
                state["canvas"].deleteLater()
            state.update(canvas=canvas, mode=mode.currentData(), times_ms=ms)
            v.insertWidget(1, canvas, 1)
            canvas.draw()
            status.setText("")
            save.setEnabled(True)
            report.setEnabled(bool(panel.report_callback))
        except Exception as exc:
            status.setText(str(exc))
            save.setEnabled(False)
            report.setEnabled(False)

    def export(to_report=False):
        folder = (
            panel.store.job_dir(panel.job_id) / "work" / "manual" if to_report else None
        )
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (new_id("FIG") + ".png")
        else:
            name, _ = QFileDialog.getSaveFileName(
                dlg,
                tr("导出白底图"),
                "topomap.png",
                "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
            )
            if not name:
                return
            path = Path(name)
        from .workbench_style import export_white

        export_white(state["canvas"].figure, path, panel.appearance, dpi=resolution.currentData())
        payload = dict(
            kind="figure",
            path=str(path),
            sha256=sha256_file(path),
            source_sha256=sha256_file(panel.source),
            renderer="truly_topomap",
            condition=e.comment,
            mode=state["mode"],
            times_ms=state["times_ms"],
            metadata=getattr(panel, "matrix_metadata", {}),
        )
        path.with_suffix(path.suffix + ".json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf8"
        )
        if to_report:
            panel._select_for_report(payload)
        status.setText(str(path))

    build = QPushButton()
    install_i18n().bind_text(build, "绘图")
    build.clicked.connect(draw)
    bar.addWidget(build)
    save = QPushButton()
    install_i18n().bind_text(save, "导出 PNG / SVG / PDF")
    save.clicked.connect(lambda: export())
    buttons.addWidget(save)
    report = QPushButton()
    install_i18n().bind_text(report, "加入报告")
    report.clicked.connect(lambda: export(True))
    buttons.addWidget(report)
    v.addWidget(status)
    v.addLayout(buttons)
    draw()
    dlg.exec()
