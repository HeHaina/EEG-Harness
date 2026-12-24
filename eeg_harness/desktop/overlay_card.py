# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json
import numpy as np
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtGui import QImage, QPixmap
from ..core.objects import sha256_file
from ..i18n import tr
from .i18n_qt import install as install_i18n
from .review_modal import Loader


def overlay(store, jid, path, digest, allowed):
    import mne

    if sha256_file(path) != digest:
        raise ValueError(tr("对比产物指纹不符"))
    r = json.loads(path.read_bytes())
    left, right = r.get("job_a"), r.get("job_b")
    if right != jid or {left, right} - allowed:
        raise ValueError(tr("对比不属于本轮执行"))
    row = next((v for v in r.get("evoked_compare", []) if "rmse_uv" in v), None)
    if not row:
        raise ValueError(tr("没有兼容的条件波形"))
    waves = []
    for index, j in enumerate((left, right)):
        (art,) = [
            a
            for a in store.load_manifest(j).artifacts
            if a.kind == "evoked"
            and a.meta.get("condition") == row["name"]
            and not a.meta.get("superseded")
        ]
        if row.get("evoked_sha256") and row["evoked_sha256"][index] != art.sha256:
            raise ValueError(tr("比较后波形已换版"))
        f = store.job_dir(j) / "work" / art.path
        if sha256_file(f) != art.sha256:
            raise ValueError(tr("Evoked 指纹不符"))
        waves.append(mne.read_evokeds(f, condition=0, verbose=False))
    a, b = waves
    if not np.array_equal(a.times, b.times) or a.comment != b.comment:
        raise ValueError(tr("条件或时间轴不匹配"))
    names = [
        ch
        for ch in a.ch_names
        if ch in b.ch_names
        and all(
            ch not in e.info["bads"] and e.get_channel_types(picks=[ch]) == ["eeg"]
            for e in waves
        )
    ]
    if not names:
        raise ValueError(tr("无共同好 EEG 导联"))
    ch = next((n for n in names if n.casefold() == "pz"), names[0])
    x = a.times * 1000
    y, z = [e.get_data(picks=[ch])[0] * 1e6 for e in waves]
    return row["name"], ch, x, y, z


class Overlay(QWidget):
    def __init__(self, w, jid, path, digest):
        super().__init__()
        self.w = w
        self.v = QVBoxLayout(self)
        self.image = QLabel()
        self.image.setText(tr("正在核对两版波形…"))
        self._error = None
        self._summary = None
        self._finished = False
        install_i18n().bind_refresh(self, self._retranslate)
        self.v.addWidget(self.image)
        allowed = {r["job_id"] for r in w.workspace.sessions.get(w.cur_session)["runs"]}
        worker = Loader(0, lambda: overlay(w.store, jid, path, digest, allowed))
        worker.signals.ready.connect(self.ready)
        QThreadPool.globalInstance().start(worker)

    def _retranslate(self):
        if self._error is not None:
            self.image.setText(tr("无法叠图：{error}", error=self._error))
        elif self._summary is not None:
            label, values = self._summary
            label.setText(tr("{name} · {channel} · 全分段窗 {start}～{end} ms · 平均差 {difference} µV", **values))
        elif not self._finished:
            self.image.setText(tr("正在核对两版波形…"))

    def ready(self, seq, result, error):
        self._finished = True
        if error:
            self._error = error
            self._retranslate()
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from .workbench_style import style_canvas

        name, ch, x, y, z = result
        fig = Figure(figsize=(7, 2.3), dpi=115, layout="constrained")
        agg = FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot(x, y, "--", alpha=0.7, label="Base")
        ax.plot(x, z, label="New")
        ax.set(xlabel="Time (ms)", ylabel=f"{ch} (µV)")
        ax.legend()
        style_canvas(fig, self.w.appearance.tokens)
        agg.draw()
        buf = np.asarray(agg.buffer_rgba())
        img = QImage(
            buf.data, buf.shape[1], buf.shape[0], buf.strides[0], QImage.Format_RGBA8888
        ).copy()
        self.image.setPixmap(
            QPixmap.fromImage(img).scaled(
                680, 245, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )
        caption = QLabel()
        self._summary = (caption, dict(name=name, channel=ch, start=f"{x[0]:g}", end=f"{x[-1]:g}", difference=f"{np.mean(z-y):+.3f}"))
        self.v.addWidget(caption)
        self._retranslate()
