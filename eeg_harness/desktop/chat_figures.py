# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""One cached static preview per run. Live plots exist only inside a dialog."""

from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QDialog,
    QLabel,
    QScrollArea,
    QFileDialog,
    QMessageBox,
    QSizePolicy, QTabBar,
)
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance
from .previews import ArtifactPreview


def inspect_figure(parent, path, kind):
    d = QDialog(parent)
    d.setWindowTitle(path.name)
    d.resize(980, 650)
    layout = QVBoxLayout(d)
    if kind == "figure":
        scroll = QScrollArea()
        img = QLabel()
        pm = QPixmap(str(path))
        if pm.isNull():
            raise ValueError(tr("原图不可读取"))
        img.setPixmap(pm)
        img.resize(pm.size())
        scroll.setWidget(img)
        layout.addWidget(scroll)
        zoom = QComboBox()
        install_i18n().bind_combo(zoom, (("original", N_("原始尺寸")), ("fit", N_("适应窗口")), ("150", "150%"), ("200", "200%")))
        layout.addWidget(zoom)

        def scale(i):
            size = (
                scroll.viewport().size()
                if i == 1
                else pm.size() * [1.0, 1.0, 1.5, 2.0][i]
            )
            pic = pm.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            img.setPixmap(pic)
            img.resize(pic.size())

        zoom.currentIndexChanged.connect(scale)
    elif kind in {"evoked", "epochs"}:
        import mne
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.widgets import Cursor

        src = (
            mne.read_evokeds(path, condition=0, verbose=False)
            if kind == "evoked"
            else mne.read_epochs(path, preload=False, verbose=False)
        )
        picks = mne.pick_types(src.info, eeg=True, exclude="bads")
        if not len(picks):
            raise ValueError(tr("没有可显示的有效 EEG 通道"))
        y = (
            src.data[picks] if kind == "evoked" else src[:1].get_data(picks=picks)[0]
        ) * 1e6
        x = src.times * 1000
        selector = QComboBox()
        for i in picks:
            selector.addItem(src.ch_names[i], src.ch_names[i])
        layout.addWidget(selector)
        fig = Figure(facecolor="white", layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.subplots()
        layout.addWidget(canvas, 1)
        status = QLabel()
        layout.addWidget(status)
        from .workbench_style import style_canvas, export_white
        from .appearance import ensure_manager

        appearance = ensure_manager()
        white = QPushButton()
        install_i18n().bind_text(white, "白底预览")
        white.setCheckable(True)
        layout.addWidget(white)
        (line,) = ax.plot(x, y[0], color="#4779af")

        def draw(i):
            line.set_ydata(y[i])
            ax.relim()
            ax.autoscale_view()
            style_canvas(
                fig,
                (
                    {"CARD": "#ffffff", "BODY": "#222222", "LINE": "#888888"}
                    if white.isChecked()
                    else appearance.tokens
                ),
            )
            ax.set(
                xlabel="Time (ms)",
                ylabel="EEG (µV)",
                title=selector.currentData()
                + (" · epoch 1" if kind == "epochs" else ""),
            )
            canvas.draw()

        initial = next(
            (
                i
                for i in range(selector.count())
                if selector.itemText(i).upper() == "PZ"
            ),
            0,
        )
        selector.setCurrentIndex(initial)
        draw(initial)
        selector.currentIndexChanged.connect(draw)
        white.toggled.connect(lambda *_: draw(selector.currentIndex()))
        cursor = Cursor(ax, color="gray", useblit=True)

        def move(e):
            if e.inaxes == ax and e.xdata is not None:
                j = int(np.argmin(abs(x - e.xdata)))
                status.setText(
                    f"{selector.currentData()}   {x[j]:.1f} ms   {y[selector.currentIndex(),j]:.3f} µV"
                )

        canvas.mpl_connect("motion_notify_event", move)
        export = QPushButton()
        install_i18n().bind_text(export, "导出当前白底图…")
        layout.addWidget(export)

        def save():
            dest, _ = QFileDialog.getSaveFileName(
                d, tr("导出图"), "", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"
            )
            if dest:
                cursor.lineh.set_visible(False)
                cursor.linev.set_visible(False)
                export_white(fig, dest, appearance)
                draw(selector.currentIndex())

        export.clicked.connect(save)
    elif kind in {"feature", "tfr", "cluster"}:
        from .viewers import create_viewer
        from ..core.file_inspector import inspect_file
        from matplotlib.widgets import Cursor

        panel = create_viewer(str(path), inspect_file(path))
        layout.addWidget(panel)
        if hasattr(panel, "canvas"):
            cursors = [
                Cursor(ax, useblit=True, color="gray")
                for ax in panel.canvas.figure.axes
            ]
            if getattr(panel, "kind", None) == "tfr":
                readout = QLabel()
                layout.addWidget(readout)

                def motion(e):
                    if (
                        e.inaxes is not panel.wave_ax
                        or e.xdata is None
                        or e.ydata is None
                    ):
                        return
                    ax = panel.wave_ax
                    if not ax.collections:
                        return
                    mesh = ax.collections[0]
                    values = np.asarray(mesh.get_array()).reshape(
                        len(panel.freqs), len(panel.times)
                    )
                    ti = int(np.argmin(abs(panel.times - e.xdata)))
                    fi = int(np.argmin(abs(np.asarray(panel.freqs) - e.ydata)))
                    unit = mesh.colorbar.ax.get_ylabel() if mesh.colorbar else ""
                    readout.setText(
                        f"{panel.times[ti]:.1f} ms   {panel.freqs[fi]:.2f} Hz   {values[fi,ti]:.3g} {unit}"
                    )

                panel.canvas.mpl_connect("motion_notify_event", motion)
    else:
        prev = ArtifactPreview()
        prev.set_source(path)
        layout.addWidget(prev)
    d.exec()


class JournalPreview(ArtifactPreview):
    """Cache a wide device-resolution raster; never install a scroll-consuming canvas."""

    def __init__(self, w):
        super().__init__()
        self.appearance = w.appearance
        self._raster_key = None
        connect_appearance(self, self.appearance, self.redraw_wave)

    def _loaded(self, key, data):
        super()._loaded(key, data)
        if key == self.key:
            self.open_button.hide()
            if data.series:
                self.redraw_wave()
            elif data.image is not None:
                self.summary.hide()
                self._fit_height()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.redraw_wave()
        self._fit_height()

    def _fit_height(self):
        if self.data and self.data.series is not None:
            minimum = 272
        elif self.data and self.data.image is not None:
            minimum = self.heightForWidth(self.width())
        else:
            minimum = 140
        self.stack.setMinimumHeight(minimum)
        self.image.setMinimumHeight(minimum)
        self.updateGeometry()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        if self.data and self.data.series is not None:
            return 272
        image = self.image.original
        if self.data and self.data.image is not None and not image.isNull():
            return max(140, round(width * image.height() / max(1, image.width())))
        return max(240, min(420, width // 2))

    def redraw_wave(self, *_):
        if not self.data or self.data.series is None:
            return
        from PySide6.QtGui import QImage, QPainter, QPainterPath, QColor, QPen, QFont
        from PySide6.QtCore import QRectF

        name, t, y = self.data.series
        if len(t) < 2:
            return
        width = max(320, self.width() - 8)
        height = 272
        ratio = self.devicePixelRatioF()
        colors = self.appearance.tokens
        canvas_bg = colors.get("CANVAS_BG", colors["CARD"])
        key = (self.key, width, ratio, canvas_bg, colors["BODY"])
        if self._raster_key == key:
            return
        self._raster_key = key
        im = QImage(
            round(width * ratio),
            round(height * ratio),
            QImage.Format_ARGB32_Premultiplied,
        )
        im.setDevicePixelRatio(ratio)
        im.fill(QColor(canvas_bg))
        q = QPainter(im)
        try:
            q.setRenderHint(QPainter.Antialiasing)
            font = self.font()
            font.setPixelSize(12)
            q.setFont(font)
            x0, x1, y0, y1 = 68, width - 26, 40, height - 44
            low = min(0.0, float(np.nanmin(y)))
            high = max(0.0, float(np.nanmax(y)))
            span = max(1e-6, high - low)
            pad = span * 0.14
            low -= pad
            high += pad
            xx = x0 + (t - t[0]) / max(1e-9, t[-1] - t[0]) * (x1 - x0)
            yy = y1 - (y - low) / (high - low) * (y1 - y0)
            for f in np.linspace(0, 1, 5):
                py = round(y1 - f * (y1 - y0))
                px = round(x0 + f * (x1 - x0))
                q.setPen(QColor(colors["LINE"]))
                q.drawLine(x0, py, x1, py)
                q.drawLine(px, y0, px, y1)
                q.setPen(QColor(colors["BODY"]))
                q.drawText(QRectF(4, py - 9, x0 - 12, 18), Qt.AlignVCenter | Qt.AlignRight, f"{low+f*(high-low):.2g}")
                q.drawText(QRectF(px - 28, y1 + 8, 56, 18), Qt.AlignHCenter | Qt.AlignTop, f"{1000*(t[0]+f*(t[-1]-t[0])):.0f}")
            q.setPen(QColor(colors["BODY"]))
            q.drawText(QRectF(12, 8, width - 32, 22), Qt.AlignVCenter | Qt.AlignLeft, f"{name} · EEG (µV)")
            q.drawText(QRectF(x1 - 24, height - 22, 24, 18), Qt.AlignRight | Qt.AlignBottom, "ms")
            path = QPainterPath()
            path.moveTo(float(xx[0]), float(yy[0]))
            for x, v in zip(xx[1:], yy[1:]):
                path.lineTo(float(x), float(v))
            q.setPen(QPen(QColor(colors["BLUE"]), 1.8))
            q.drawPath(path)
        finally:
            q.end()
        self.summary.hide()
        self.open_button.hide()
        self.stack.setMinimumHeight(height)
        self.image.setMinimumHeight(height)
        self.image.set_image(im)
        self.stack.setCurrentWidget(self.image)


class FigureTabs(QTabBar):
    def __init__(self):
        super().__init__()
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.ElideRight)

    def addItem(self, title, aid):
        i = self.addTab(title)
        self.setTabData(i, aid)
        self.setTabToolTip(i, title)

    def currentData(self):
        return self.tabData(self.currentIndex()) if self.currentIndex() >= 0 else None

    def findData(self, aid):
        return next((i for i in range(self.count()) if self.tabData(i) == aid), -1)

    def clear(self):
        while self.count():
            self.removeTab(0)


class FigureStrip(QWidget):
    def __init__(self, w, jid):
        super().__init__()
        self.w = w
        self.jid = jid
        self.rows = []
        v = QVBoxLayout(self)
        self.setObjectName("figureSurface")
        self.setAttribute(Qt.WA_StyledBackground)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        head = QFrame()
        head.setObjectName("figHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(12, 0, 12, 0)
        hl.setSpacing(10)
        self.tabs = FigureTabs()
        hl.addWidget(self.tabs, 1)
        hint = self.view_hint = QLabel()
        install_i18n().bind_text(hint, "点击放大 · 支持白底 300 DPI 导出")
        hint.setObjectName("lockHint")
        hl.addWidget(hint)
        v.addWidget(head)
        self.variants = QComboBox()
        self.variants.currentIndexChanged.connect(self.show_variant)
        self.variants.hide()
        v.addWidget(self.variants)

        self.preview = JournalPreview(w)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.preview.setMinimumHeight(276)
        v.addWidget(self.preview)
        self.preview.image.clicked.connect(lambda: self.act("inspect"))
        self.preview.open_requested.connect(lambda *_: self.act("inspect"))

        foot = QFrame()
        foot.setObjectName("figFoot")
        row = QHBoxLayout(foot)
        row.setContentsMargins(12, 7, 12, 7)
        row.setSpacing(6)
        row.addStretch(1)
        for title, act, style in [
            (N_("放大"), "inspect", "journalLink"),
            (N_("工作台精看"), "workbench", "journalLink"),
            (N_("入交付篮"), "report", "soft"),
        ]:
            b = QPushButton()
            install_i18n().bind_text(b, title)  # i18n: dynamic
            b.setObjectName(style)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _, a=act: self.act(a))
            row.addWidget(b)
        v.addWidget(foot)
        self.tabs.currentChanged.connect(self.select)

    @staticmethod
    def perspective(a, gate):
        step, kind = a.get("step", ""), a["kind"]
        ica = step in {"ica", "ica_review"} or Path(a["path"]).name == "ica_preview.png"
        if gate == "review_ica":
            return N_("ICA 成分") if ica and kind == "figure" else None
        if gate == "review_intake":
            return N_("入场检查") if kind == "event_evidence" else None
        if gate in {"review_epochs", "review_autoreject"}:
            return N_("试次预览") if kind in {"epochs", "evoked"} else None
        if gate == "review_eog":
            return N_("眼电复核") if "eog" in step and kind == "figure" else None
        if ica or kind not in {"figure", "evoked", "feature", "tfr", "cluster", "comparison", "table", "metrics"}:
            return None
        if "topomap" in step or a.get("meta", {}).get("role") == "topomap":
            return N_("头皮地形图")
        if step == "erp" or kind == "evoked" or (step == "report" and kind == "figure"):
            return N_("ERP 主波形")
        if kind in {"table", "metrics"}:
            return N_("指标摘要")
        return N_("差异波与特征")

    def update_rows(self, rows, pending_gate=None, state=None):
        from ..i18n import get_lang
        context = (pending_gate, state, get_lang())
        if getattr(self, "context", None) == context and rows == self.rows:
            return
        old = self.variants.currentData() if getattr(self, "context", None) == context else None
        self.rows, self.context = rows, context
        groups = {}
        for artifact in reversed(rows):
            title = self.perspective(artifact, pending_gate)
            if title:
                groups.setdefault(title, []).append(artifact)
        # Prefer a rendered main figure over its per-condition FIF sources.
        for artifacts in groups.values():
            artifacts.sort(key=lambda a: a["kind"] != "figure")
        self.groups = sorted(groups.items(), key=lambda g: {N_("ERP 主波形"): 0, N_("差异波与特征"): 1,
                                                            N_("头皮地形图"): 2, N_("指标摘要"): 3}.get(g[0], 0))
        self.tabs.blockSignals(True)
        self.tabs.clear()
        selected = 0
        for i, (title, artifacts) in enumerate(self.groups):
            self.tabs.addItem(tr(title), title)  # i18n: dynamic
            if old and any(a["artifact_id"] == old for a in artifacts):
                selected = i
        self.tabs.setCurrentIndex(selected)
        self.tabs.blockSignals(False)
        self.setVisible(bool(groups))
        self.select(selected, old)

    def select(self, i, preferred=None):
        self.variants.blockSignals(True)
        self.variants.clear()
        group = self.groups[i][1] if 0 <= i < len(self.groups) else []
        for index, artifact in enumerate(group, 1):
            name = artifact.get("meta", {}).get("condition") or Path(str(artifact.get("path") or "")).stem or f"#{index}"
            self.variants.addItem(name, artifact["artifact_id"])
        self.variants.setCurrentIndex(max(0, self.variants.findData(preferred)))
        self.variants.blockSignals(False)
        self.variants.setVisible(len(group) > 1)
        if group:
            self.show_variant(self.variants.currentIndex())
        else:
            self.preview.clear()

    def show_variant(self, index):
        if index >= 0:
            a = self.groups[self.tabs.currentIndex()][1][index]
            p = self.w.store.job_dir(self.jid) / "work" / a["path"]
            if a["kind"] == "comparison":
                import json
                from .comparison_card import comparison_card

                self.preview.clear()
                previous = getattr(self, "comparison", None)
                if previous:
                    self.preview.stack.removeWidget(previous)
                    previous.deleteLater()
                from .overlay_card import Overlay
                self.comparison = Overlay(self.w,self.jid,p,a["sha256"])
                self.preview.stack.addWidget(self.comparison)
                self.preview.stack.setCurrentWidget(self.comparison)
            else:
                self.preview.set_source(p)

    def act(self, action):
        i = self.tabs.currentIndex()
        if i < 0:
            return
        a = self.groups[i][1][self.variants.currentIndex()]
        p = self.w.store.job_dir(self.jid) / "work" / a["path"]
        if action == "inspect":
            try:
                if a["kind"] == "comparison":
                    inspect_comparison(self.w, self.jid, p)
                else:
                    inspect_figure(self, p, a["kind"])
            except Exception as exc:
                QMessageBox.warning(self, tr("查看产物"), str(exc))
        elif action == "report":
            self.w.add_to_report_id(a["artifact_id"], self.jid)
        else:
            from ..core.addressing import make_target_spec, make_view_spec
            meta = a.get("meta") or {}
            store = self.w._store_for(self.jid)
            view_spec = meta.get("view_spec") or make_view_spec(
                view_type=a.get("kind") or "erp",
                channel=meta.get("channel") or "Pz",
                conditions=meta.get("conditions") or [],
                contrast_direction=meta.get("contrast_direction"),
                branch=meta.get("branch") or "mean",
            )
            spec = make_target_spec(
                source_kind="golden" if store is getattr(self.w, "golden_store", None) else "workspace",
                store_root=str(store.root),
                job_id=self.jid,
                artifact_id=meta.get("source_artifact_id") or a["artifact_id"],
                sha256="" if meta.get("source_artifact_id") else a.get("sha256", ""),
                path=a["path"],
                object_kind=a["kind"],
                session_id=getattr(self.w, "cur_session", "") or "",
                view_spec=view_spec,
            )
            if a["kind"] == "comparison":
                if self.w._activate_chat_owner(self.jid):
                    inspect_comparison(self.w, self.jid, p)
            elif hasattr(self.w, "open_target_spec"):
                self.w.open_target_spec(spec, embed=True, preserve_session_state=True)
            elif self.w._activate_chat_owner(self.jid):
                self.w.open_path_viewer(str(p), embed=True)


def inspect_comparison(w, jid, path):
    """Only draw pairs explicitly accepted by the stored comparison."""
    import json, mne
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from .comparison_card import comparison_card
    from ..core.objects import sha256_file

    result = json.loads(path.read_bytes())
    left, right = result["job_a"], result["job_b"]
    valid = {r["job_id"] for r in w.workspace.sessions.get(w.cur_session)["runs"]}
    if jid != right or {left, right} - valid:
        raise ValueError(tr("比较不属于当前会话与派生版本"))
    d = QDialog(w)
    install_i18n().bind_text(d, "两版结果对照", prop="windowTitle")
    v = QVBoxLayout(d)
    v.addWidget(comparison_card(result))
    snapshots = [w.store.snapshot(j) for j in (left, right)]
    ref = [
        (s["config"].get("reference"), s["config"].get("reference_stage"))
        for s in snapshots
    ]
    if ref[0] != ref[1]:
        v.addWidget(QLabel(tr("参考方案不同：{before} → {after}", before=ref[0], after=ref[1])))
    usable = [r["name"] for r in result.get("evoked_compare", []) if "rmse_uv" in r]
    if usable:
        cond = QComboBox()
        for name in usable:
            cond.addItem(name, name)
        v.addWidget(cond)
        chan = QComboBox()
        v.addWidget(chan)
        fig = Figure(layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        v.addWidget(canvas)
        waves = []

        def draw():
            fig.clear()
            ax = fig.subplots()
            ch = chan.currentData()
            if ch:
                for j, e in zip((left, right), waves):
                    ax.plot(e.times * 1000, e.get_data(picks=[ch])[0] * 1e6, label=j)
                ax.legend()
                ax.set(xlabel="Time (ms)", ylabel=ch + " (µV)")
            canvas.draw_idle()

        def choose():
            waves.clear()
            chan.blockSignals(True)
            chan.clear()
            try:
                for j, s in zip((left, right), snapshots):
                    (a,) = [
                        a
                        for a in s["manifest"]["artifacts"]
                        if a["kind"] == "evoked"
                        and not a.get("meta", {}).get("superseded")
                        and (a["meta"].get("condition") or Path(a["path"]).name)
                        == cond.currentData()
                    ]
                    p = w.store.job_dir(j) / "work" / a["path"]
                    if sha256_file(p) != a["sha256"]:
                        raise ValueError(tr("产物指纹不一致"))
                    waves.append(mne.read_evokeds(p, condition=0, verbose=False))
                a, b = waves
                if a.comment != b.comment or not np.array_equal(a.times, b.times):
                    raise ValueError(tr("条件或时间轴不一致"))
                for ch in a.ch_names:
                    if (ch in b.ch_names and a.get_channel_types(picks=[ch]) == b.get_channel_types(picks=[ch]) == ["eeg"]):
                        chan.addItem(ch, ch)
            except Exception as e:
                QMessageBox.warning(d, tr("不能叠图"), str(e))
            finally:
                chan.blockSignals(False)
            draw()

        cond.currentIndexChanged.connect(choose)
        chan.currentIndexChanged.connect(draw)
        choose()
    else:
        v.addWidget(QLabel(tr("没有通过条件、通道与时间轴核对的 Evoked 对。")))
    d.resize(840, 620)
    d.exec()
