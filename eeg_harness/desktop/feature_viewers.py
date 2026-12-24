# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Mouse-driven views of frozen Layer 2/3 results."""

import json
import mne
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QPushButton,
    QDoubleSpinBox,
    QCheckBox,
    QSlider,
    QWidget,
)
from PySide6.QtCore import Qt
from .appearance import connect_appearance
from .i18n_qt import install as install_i18n
from ..i18n import N_, tr
from ..core.objects import now_iso, new_id, sha256_file
from ..core.study import _verify
from ..measures.base import FeatureResult
from ..measures.tfr import baseline
from .viewers import ViewerPanel
from .workbench_style import style_canvas


class FrozenView(ViewerPanel):
    def setup(self):
        self.root = QVBoxLayout(self)
        self.bar = QHBoxLayout()
        self.root.addLayout(self.bar)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(9, 5), layout="constrained"))
        self.root.addWidget(self.canvas, 1)
        self.status = QLabel()
        self.status.hide()
        self.root.addWidget(self.status)
        self.share = QPushButton()
        install_i18n().bind_text(self.share, "将当前图加入报告选材")
        self.root.addWidget(self.share)
        export=QPushButton()
        install_i18n().bind_text(export, "导出当前图 · PNG / PDF / SVG")
        self.root.addWidget(export)
        def export_plot():
            if not self.valid:return
            from .workbench_style import export_figure
            export_figure(self, self.canvas.figure, self.appearance, "feature.png")
        export.clicked.connect(export_plot)
        self.share.clicked.connect(self.snapshot)
        self.share.setVisible(self.report_callback is not None)
        self.share.setEnabled(self.report_callback is not None)
        self.controls = {}
        self._exact_spins: dict[str, tuple[float, float]] = {}
        self.view_id = new_id("VIEW")
        self.valid = False
        self.param_summary = QLabel()
        self.param_summary.setObjectName("journalMeta")
        self.param_summary.setWordWrap(True)
        self.param_summary.hide()
        self.root.insertWidget(1, self.param_summary)
        connect_appearance(self, self.appearance, self._theme)
        install_i18n().bind_refresh(self, lambda owner: owner.redraw(persist=False))

    def _theme(self):
        style_canvas(self.canvas.figure, self.appearance.tokens)
        self.canvas.draw_idle()

    def combo(self, key, label, values):
        box = QComboBox()
        for value in values:
            box.addItem(str(value), value)
        if key == "display":
            install_i18n().bind_combo_labels(box, {"矩阵": "矩阵", "网络": "网络"})
        caption = QLabel()
        install_i18n().bind_text(caption, label)  # i18n: dynamic
        self.bar.addWidget(caption)
        self.bar.addWidget(box)
        self.controls[key] = box
        return box

    def directory(self):
        if self.job_id and self.store:
            d = self.store.job_dir(self.job_id) / "work" / "manual"
        else:
            from ..application.manual import views_root
            d = views_root(self.store) / "selections" / self.view_id
        d.mkdir(exist_ok=True, parents=True)
        return d

    def state(self):
        out = {}
        for k, v in self.controls.items():
            if isinstance(v, QComboBox):
                out[k] = v.currentData()
            elif isinstance(v, QCheckBox):
                out[k] = v.isChecked()
            elif k in self._exact_spins and abs(float(v.value()) - self._exact_spins[k][1]) < 1e-6:
                out[k] = self._exact_spins[k][0]
            else:
                out[k] = float(v.value())
        return out

    def view_state(self):
        return self.state()

    def restore_view_state(self, state):
        for key, value in state.items():
            widget = self.controls.get(key)
            if widget is None:
                continue
            widget.blockSignals(True)
            if isinstance(widget, QComboBox):
                if (index := widget.findData(value)) >= 0:
                    widget.setCurrentIndex(index)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif hasattr(widget, "decimals"):
                exact = float(value)
                shown = round(exact, widget.decimals())
                self._exact_spins[key] = (exact, shown)
                widget.setValue(shown)
            else:
                widget.setValue(int(round(float(value))))
            widget.blockSignals(False)
        self.redraw(persist=False)

    def redraw(self, *_, persist=True):
        state = self.state()
        fig = self.canvas.figure
        fig.clear()
        try:
            self.plot(fig, state)
            self.valid = True
            self.status.hide()
        except (ValueError, KeyError, IndexError) as exc:
            fig.clear()
            self.status.setText(str(exc))
            self.status.show()
            self.valid = False
        self.share.setEnabled(self.valid and self.report_callback is not None)
        self._theme()
        if not persist:
            return
        with (self.directory() / (self.view_id + ".jsonl")).open(
            "a", encoding="utf8"
        ) as stream:
            stream.write(
                json.dumps(
                    {
                        "source_sha256": self.digest,
                        "at": now_iso(),
                        "valid": self.valid,
                        "state": state,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def apply_view_spec(self, view_spec):
        if not view_spec:
            return
        mapped = {}
        ch = str(view_spec.get("channel") or "").strip()
        if ch and "channel" in self.controls:
            mapped["channel"] = ch
        conditions = [str(c) for c in (view_spec.get("conditions") or []) if str(c)]
        direction = str(view_spec.get("contrast_direction") or "").strip()
        if not conditions and "-" in direction:
            conditions = [p.strip() for p in direction.split("-", 1) if p.strip()]
        if "condition" in self.controls and conditions:
            mapped["condition"] = conditions[0]
        if "A" in self.controls and conditions:
            mapped["A"] = conditions[0]
        if "B" in self.controls and len(conditions) >= 2:
            mapped["B"] = conditions[1]
        if "contrast" in self.controls:
            if len(conditions) >= 2 and view_spec.get("difference", True):
                mapped["contrast"] = "A−B"
            elif conditions:
                mapped["contrast"] = "A"
        if "flip" in self.controls and view_spec.get("polarity"):
            mapped["flip"] = view_spec.get("polarity") == "negative_up"
        if "method" in self.controls and view_spec.get("method"):
            mapped["method"] = str(view_spec["method"])
        if "band" in self.controls and view_spec.get("band"):
            mapped["band"] = str(view_spec["band"])
        if "display" in self.controls and view_spec.get("display_mode"):
            dm = str(view_spec["display_mode"]).lower()
            mapped["display"] = "网络" if dm in {"network", "scalp", "网络"} else ("矩阵" if dm in {"matrix", "矩阵"} else dm)
        if mapped:
            self.restore_view_state(mapped)

    def connect_controls(self):
        for v in self.controls.values():
            signal = (
                v.currentIndexChanged
                if isinstance(v, QComboBox)
                else v.toggled if isinstance(v, QCheckBox) else v.valueChanged
            )
            signal.connect(self.redraw)
        self.redraw()

    def snapshot(self):
        if not self.valid:
            return
        path = self.directory() / (new_id("FIG") + ".png")
        fig = self.canvas.figure
        try:
            style_canvas(fig, {"CARD":"#FFFFFF", "BODY":"#222222", "LINE":"#A0A0A0"})
            fig.savefig(path, dpi=300, facecolor="white")
        finally:
            self._theme()
        payload = {
            "kind": "figure",
            "path": str(path),
            "sha256": sha256_file(path),
            "source_sha256": self.digest,
            "view": self.state(),
            "view_id": self.view_id,
        }
        path.with_suffix(".json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf8"
        )
        self._select_for_report(payload)


class FeatureViewer(FrozenView):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        self.digest = self.source.parent.name
        f = FeatureResult.load(self.source.parent.parent, self.digest)
        self.kind, self.values = f.spec.kind, f.tensor.values
        a = {ax["name"]: ax["values"] for ax in f.tensor.axes}
        self.stats = f.rows
        self.params = f.spec.parameters
        self.sensor_xy = next((axis["sensor_xy"] for axis in f.tensor.axes if axis.get("sensor_xy")), {})
        if self.kind == "dual_gfp":
            self.axes = a
            self.setup()
            self.combo("condition", N_("条件"), a["condition"])
            self._check_control("flip", N_("负向朝上"), hidden=True)
            self.connect_controls()
            return
        if self.kind == "mi":
            self.axes=a;self.setup();self.combo("condition",N_("条件"),a["condition"]);self.connect_controls();return
        if self.kind in {"spectral", "connectivity"}:
            self.axes = a
            self.setup()
            self.combo("condition", N_("条件"), a["condition"])
            if self.kind == "spectral":
                self.channel = self.combo("channel", N_("电极"), a["channel"])
                self.combo("band", N_("频段"), self.params.get("bands") or ["—"])
                power = self.combo("power", N_("功率"), ("absolute_power", "relative_power"))
                install_i18n().bind_combo_labels(power, {"absolute_power": N_("绝对功率"), "relative_power": N_("相对功率")})
                self.canvas.mpl_connect("pick_event", self.pick)
            else:
                self.combo("band", N_("频段"), a["band"])
                self.combo("method", N_("指标"), a["method"])
                self.combo("display", N_("显示"), [N_("矩阵"), N_("网络")])
                mode = self.combo("graph_mode", N_("连线筛选"), ("threshold", "density"))
                install_i18n().bind_combo_labels(mode, {"threshold": N_("网络阈值"), "density": N_("连线密度")})
                slider = QSlider(Qt.Horizontal)
                slider.setRange(0, 100)
                slider.setValue(round(self.params.get("threshold", .5) * 100))
                install_i18n().bind_text(slider, "连线筛选", prop="accessibleName")
                self.bar.addWidget(slider, 1)
                self.controls["network_filter"] = slider
            self.connect_controls()
            return
        self.times = np.array(a["time_ms"])
        self.setup()
        if self.kind == "erp":
            series = a["condition_roi_channel"]
            conditions = sorted({c for c, r, n in series})
            channels = sorted({n for c, r, n in series})
            self.traces = {(c, n): self.values[i] for i, (c, r, n) in enumerate(series)}
        else:
            conditions, channels = a["condition"], a["channel"]
        if not conditions or not channels:
            raise ValueError(tr("没有可浏览的波形"))
        self.channels, self.conditions = channels, conditions
        self.combo("A", N_("条件"), conditions)
        self.channel = self.combo("channel", N_("电极"), channels)
        self.xy = next(
            (ax["sensor_xy"] for ax in f.tensor.axes if ax.get("sensor_xy")), {}
        )
        self.template = not bool(self.xy)
        if self.template:
            pos = mne.channels.make_standard_montage("standard_1020").get_positions()[
                "ch_pos"
            ]
            self.xy = {n: v[:2] for n, v in pos.items()}
        self.bar = QHBoxLayout()
        self.root.insertLayout(1, self.bar)
        if self.kind == "erp":
            self.combo("contrast", N_("显示"), ["A", "A−B", "(A−B)−(C−D)"])
            for i, key in enumerate("BCD", 1):
                self.combo(key, key, conditions).setCurrentIndex(
                    min(i, len(conditions) - 1)
                )
            flip = QCheckBox()
            install_i18n().bind_text(flip, "负向朝上")
            self.controls["flip"] = flip
            self.bar.addWidget(flip)
            self.spin("time", N_("地形图时刻"), self.times[np.abs(self.times).argmin()])
        else:
            self.methods = a["method"]
            self.freqs = a["frequency_hz"]
            self._itpc_zoomed = False
            self.combo("method", N_("指标"), self.methods)
            tfr_view = self.combo("tfr_view", N_("视图"), ("joint", "topo", "itpc_triad"))
            install_i18n().bind_combo_labels(
                tfr_view,
                {
                    "joint": N_("tfr.plot_joint() · 时频与同期地形图"),
                    "topo": N_("tfr.plot_topo() · 全脑时频阵列"),
                    "itpc_triad": N_("ITPC 全脑阵列 + 三联下钻"),
                },
            )
            self._checked_itpc_chs = {ch for ch in ("Pz", "Cz", "Fz") if ch in channels} or set(channels[:3])
            self._scalp_pick_axes = {}

            self._itpc_zoom_btn = QPushButton(tr("放大当前导联"))
            self._itpc_zoom_btn.setObjectName("soft")
            self._itpc_zoom_btn.setCheckable(True)
            self._itpc_zoom_btn.setCursor(Qt.PointingHandCursor)
            self._itpc_zoom_btn.toggled.connect(self._toggle_itpc_zoom)
            self.bar.addWidget(self._itpc_zoom_btn)

            self._tfr_params_btn = QPushButton(tr("切片与参数 ▾"))
            self._tfr_params_btn.setObjectName("soft")
            self._tfr_params_btn.setCheckable(True)
            self._tfr_params_btn.setCursor(Qt.PointingHandCursor)
            self.bar.addWidget(self._tfr_params_btn)

            # Row 2 (collapsible advanced baseline / slice / frequency controls, hidden by default)
            self._tfr_adv_host = QWidget()
            self.bar = QHBoxLayout(self._tfr_adv_host)
            self.bar.setContentsMargins(0, 2, 0, 2)
            self.bar.setSpacing(6)
            self.combo(
                "baseline", N_("基线"), ["none", "subtract", "percent", "db", "zscore"]
            )
            self.spin("start", N_("起点"), self.times[0])
            self.spin("end", N_("终点"), np.clip(0, *self.times[[0, -1]]))
            self._check_control("average", N_("多导联平均"))
            for key, source, endpoints, value, unit in (
                ("slice_start", N_("切片起点"), self.times, self.times[0], "ms"),
                ("slice_end", N_("切片终点"), self.times, self.times[-1], "ms"),
                ("freq_min", N_("频段下限"), self.freqs, self.freqs[0], "Hz"),
                ("freq_max", N_("频段上限"), self.freqs, self.freqs[-1], "Hz"),
            ):
                self.spin(key, source, value, endpoints, unit)
            self.bar.addStretch(1)
            self._tfr_adv_host.hide()
            self._tfr_params_btn.toggled.connect(self._toggle_tfr_adv_panel)
            self.root.insertWidget(1, self._tfr_adv_host)

            self.controls["method"].currentIndexChanged.connect(self._sync_tfr_mode_default)
            self.controls["tfr_view"].currentIndexChanged.connect(self._sync_itpc_zoom_btn_vis)
            self.channel.currentIndexChanged.connect(self._sync_itpc_zoom_btn_vis)
            self._sync_tfr_mode_default()
            self._sync_itpc_zoom_btn_vis()
        self.canvas.mpl_connect("pick_event", self.pick)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.connect_controls()

    def _toggle_tfr_adv_panel(self, opened: bool):
        self._tfr_adv_host.setVisible(opened)
        self._tfr_params_btn.setText(tr("切片与参数 ▴") if opened else tr("切片与参数 ▾"))

    def _toggle_itpc_zoom(self, zoomed: bool):
        self._itpc_zoomed = bool(zoomed)
        ch = self.channel.currentData() if hasattr(self, "channel") else ""
        self._itpc_zoom_btn.setText(tr("返回全脑阵列") if zoomed else tr("放大 {ch} 下钻", ch=ch or ""))
        self.redraw(persist=False)

    def _sync_itpc_zoom_btn_vis(self):
        if not hasattr(self, "_itpc_zoom_btn"):
            return
        vb = self.controls.get("tfr_view")
        is_itpc = vb is not None and vb.currentData() == "itpc_triad"
        self._itpc_zoom_btn.setVisible(is_itpc)
        ch = self.channel.currentData() if hasattr(self, "channel") else ""
        self._itpc_zoom_btn.setText(tr("返回全脑阵列") if self._itpc_zoomed else tr("放大 {ch} 下钻", ch=ch or ""))

    def _sync_tfr_mode_default(self):
        method_box = self.controls.get("method")
        view_box = self.controls.get("tfr_view")
        if method_box is None or view_box is None:
            return
        m = str(method_box.currentData() or "")
        target = "itpc_triad" if m == "itpc" else ("joint" if view_box.currentData() == "itpc_triad" else view_box.currentData())
        idx = view_box.findData(target)
        if idx >= 0 and view_box.currentIndex() != idx:
            view_box.blockSignals(True)
            view_box.setCurrentIndex(idx)
            view_box.blockSignals(False)
        self._sync_itpc_zoom_btn_vis()

    def _check_control(self, key, label, hidden=False):
        box = QCheckBox()
        install_i18n().bind_text(box, label)  # i18n: dynamic
        self.controls[key] = box
        self.bar.addWidget(box)
        box.setHidden(hidden)

    def spin(self, key, label, value, limits=None, unit="ms"):
        limits = self.times if limits is None else np.asarray(limits)
        exact = float(value)
        shown = round(exact, 1)
        spin = QDoubleSpinBox()
        spin.setDecimals(1)
        spin.setRange(np.floor(limits[0]), np.ceil(limits[-1]))
        spin.setValue(shown)
        spin.setSuffix(" " + unit)
        self._exact_spins[key] = (exact, shown)
        caption = QLabel()
        install_i18n().bind_text(caption, label)  # i18n: dynamic
        self.bar.addWidget(caption)
        self.bar.addWidget(spin)
        self.controls[key] = spin

    def click(self, event):
        picked = getattr(self, "_scalp_pick_axes", {}).get(event.inaxes)
        if picked and hasattr(self, "channel"):
            idx = self.channel.findData(picked)
            if idx >= 0:
                if getattr(event, "button", 1) == 3 and hasattr(self, "_checked_itpc_chs"):
                    if picked in self._checked_itpc_chs and len(self._checked_itpc_chs) > 1:
                        self._checked_itpc_chs.remove(picked)
                    else:
                        self._checked_itpc_chs.add(picked)
                    self.draw()
                    return
                self.channel.setCurrentIndex(idx)
                return
        if (
            self.kind == "erp"
            and event.inaxes is self.wave_ax
            and event.xdata is not None
        ):
            self.controls["time"].setValue(event.xdata)

    def pick(self, event):
        if event.artist is getattr(self, "points", None) and len(event.ind):
            self.channel.setCurrentIndex(self.channel.findData(self.visible_channels[event.ind[0]]))

    def _scalp(self, axis, names, values, positions, *, filled=False, labels=True, marker_size=42):
        from matplotlib.patches import Circle

        points = [name for name in names if name in positions and np.isfinite(values[name])]
        if not points:
            axis.text(.5, .5, tr("缺少可用电极位置"), transform=axis.transAxes, ha="center")
            axis.axis("off")
            return None, points
        xy = np.asarray([positions[name] for name in points], dtype=float)
        scale = np.linalg.norm(xy, axis=1).max() or 1.
        xy = xy / scale
        data = np.asarray([values[name] for name in points])
        axis.add_patch(Circle((0, 0), 1.06, fill=False, color=self.appearance.tokens["MUTED"]))
        if filled and len(xy) >= 3 and np.linalg.matrix_rank(xy - xy.mean(0)) >= 2 and np.ptp(data) > 0:
            try:
                axis.tripcolor(*xy.T, data, shading="gouraud", cmap="viridis")
            except (ValueError, RuntimeError):
                pass
        marks = axis.scatter(*xy.T, c=data, picker=6, s=marker_size, cmap="viridis", edgecolor="white", zorder=3)
        if labels:
            for name, pair in zip(points, xy):
                axis.annotate(name, pair, xytext=(2, 2), textcoords="offset points", fontsize=7,
                              color=self.appearance.tokens["BODY"],
                              bbox={"facecolor": self.appearance.tokens["CANVAS_BG"], "edgecolor": "none", "alpha": .75, "pad": .5})
        axis.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
        axis.axis("off")
        return marks, points

    def plot_spectrum(self, fig, picks):
        axes = self.axes
        psd, bar, scalp, details = fig.subplots(2, 2).flat
        ci, channel = axes["condition"].index(picks["condition"]), picks["channel"]
        psd.plot(axes["frequency_hz"], self.values[ci, axes["channel"].index(channel)])
        psd.set(xlabel="Hz", ylabel="µV²/Hz", title=channel)
        bands = list(self.params.get("bands") or {})
        rows = [row for row in self.stats if row["method"] == picks["power"] and row["value"] is not None]
        power = {(r["condition"], r["band"], r["roi"]): r["value"] for r in rows}
        width = .8 / len(axes["condition"])
        for i, condition in enumerate(axes["condition"]):
            bar.bar(np.arange(len(bands)) - .4 + (i + .5) * width,
                    [power.get((condition, band, channel), np.nan) for band in bands], width, label=condition)
        bar.set_xticks(range(len(bands)), bands)
        bar.set_ylabel("µV²" if picks["power"] == "absolute_power" else tr("相对功率"))
        if bands:
            bar.legend(fontsize=7)
        locations = self.sensor_xy
        if not locations:
            locations = {name: xyz[:2] for name, xyz in mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"].items()}
        values = {name: power.get((picks["condition"], picks["band"], name), np.nan) for name in axes["channel"]}
        show_labels = len(axes["channel"]) <= 12
        self.points, self.visible_channels = self._scalp(scalp, axes["channel"], values, locations, filled=True, labels=show_labels, marker_size=28 if not show_labels else 42)
        if not show_labels and channel in locations and self.visible_channels:
            pts = np.asarray([locations[n] for n in self.visible_channels], dtype=float)
            scale = np.linalg.norm(pts, axis=1).max() or 1.0
            cx, cy = np.asarray(locations[channel], dtype=float) / scale
            scalp.scatter(cx, cy, s=78, facecolors="none", edgecolor=self.appearance.tokens["GOLD"], linewidth=1.8, zorder=4)
            scalp.annotate(channel, (cx, cy), xytext=(5, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")
        scalp.set_title(str(picks["band"]))
        if self.points is not None:
            fig.colorbar(self.points, ax=scalp, shrink=.67)
        metrics = {"band_ratio": N_("频段比值"), "frontal_asymmetry": N_("前额不对称"),
                   "permutation_entropy": N_("排列熵"), "sample_entropy": N_("样本熵")}
        table = []
        for row in self.stats:
            if row["condition"] != picks["condition"] or row["method"] not in metrics or row["value"] is None:
                continue
            if row["roi"] != channel and row["method"] != "frontal_asymmetry":
                continue
            label = tr(metrics[row["method"]])  # i18n: dynamic
            table.append((label, row.get("band") or row["roi"], f"{row['value']:.3g}"))
        details.axis("off")
        if table:
            lines = [f"{lbl:<8}  {bd:<6}  {val}" for lbl, bd, val in table[:10]]
            hdr = f"{tr('指标'):<8}  {tr('频段 / 导联'):<6}  {tr('值')}"
            details.text(
                0.06, 0.90, hdr + "\n" + "─" * 28 + "\n" + "\n".join(lines),
                transform=details.transAxes, va="top", ha="left",
                fontsize=8.5, family="Microsoft YaHei",
                color=self.appearance.tokens["BODY"],
                bbox=dict(boxstyle="round,pad=0.6", fc=self.appearance.tokens["CARD"], ec=self.appearance.tokens["LINE"], lw=0.8),
            )

    def plot_connectivity(self, fig, s):
        from ..measures.connectivity import graph

        a = self.axes
        mat = self.values[a["condition"].index(s["condition"]), a["band"].index(s["band"]), a["method"].index(s["method"])]
        names = a["source"]
        if s["display"] == "矩阵":
            self.param_summary.hide()
            axis = fig.subplots()
            image = axis.imshow(mat, interpolation="nearest")
            bar_axis = axis.inset_axes([1.04, 0, .035, 1])
            fig.colorbar(image, cax=bar_axis)
            axis.tick_params(axis="both", labelsize=8)
            axis.set_xticks(range(len(names)), a["target"], rotation=90)
            axis.set_yticks(range(len(names)), names)
            axis.set_title(f"{s['condition']} · {s['band']} · {s['method']}")
            return
        fig.set_layout_engine("none")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.16], left=0.04, right=0.95, top=0.90, bottom=0.05, wspace=0.14, hspace=0.12)
        topology = fig.add_subplot(gs[0, 0])
        degrees = fig.add_subplot(gs[0, 1])
        summary_ax = fig.add_subplot(gs[1, :])
        summary_ax.axis("off")

        weights = np.asarray(mat).copy()
        np.fill_diagonal(weights, 0)
        limit = s["network_filter"] / 100.
        left, right = np.triu_indices(len(names), 1)
        valid = np.isfinite(weights[left, right])
        pairs = list(zip(left[valid], right[valid]))
        n_valid = len(pairs)
        if s["graph_mode"] == "density":
            pairs.sort(key=lambda edge: -weights[edge])
            pairs = pairs[:round(limit * n_valid)]
            filter_desc = tr("保留最强 {pct}% 的边 · {kept}/{total} 条", pct=int(round(limit * 100)), kept=len(pairs), total=n_valid)
        else:
            pairs = [edge for edge in pairs if weights[edge] > limit]
            filter_desc = tr("{method} > {th} · 保留 {kept}/{total} 条边", method=s["method"], th=f"{limit:.2f}", kept=len(pairs), total=n_valid)
        adj = np.zeros_like(weights)
        for i, j in pairs:
            adj[i, j] = adj[j, i] = 1
        degree, clustering, local, global_value = graph(adj, .5)
        positions = {name: self.sensor_xy[name] for name in names if name in self.sensor_xy}
        if len(positions) < 3:
            angles = np.arange(len(names)) * 2 * np.pi / len(names)
            positions = dict(zip(names, np.column_stack((np.cos(angles), np.sin(angles)))))
            topology.set_title(tr("圆形布局（缺坐标）· {desc}", desc=filter_desc), fontsize=9.5)
        else:
            topology.set_title(tr("头皮连接 · {desc}", desc=filter_desc), fontsize=9.5)
        scale = max(np.linalg.norm(xy) for xy in positions.values()) or 1.
        for i, j in pairs:
            if names[i] in positions and names[j] in positions:
                strength = abs(weights[i, j])
                topology.plot(*(np.array([positions[names[i]], positions[names[j]]]) / scale).T,
                              color=self.appearance.tokens["BLUE"], alpha=np.clip(strength, .13, 1), lw=.4 + 2.8 * strength)
        zero = dict.fromkeys(names, 0.)
        self._scalp(topology, names, zero, positions)
        marks, _ = self._scalp(degrees, names, dict(zip(names, degree)), positions, filled=True)
        degrees.set_title(tr("节点度"), fontsize=9.5)
        if marks is not None:
            fig.colorbar(marks, ax=degrees, shrink=.78)
        summary_line = tr(
            "{cond} · {band} · {desc}   |   全局效率 {ge} · 平均聚类系数 {cc} · 平均局部效率 {le} · 平均节点度 {md}",
            cond=s["condition"], band=s["band"], desc=filter_desc,
            ge=f"{global_value:.3f}", cc=f"{float(np.mean(clustering)):.3f}",
            le=f"{float(np.mean(local)):.3f}", md=f"{float(np.mean(degree)):.2f}",
        )
        summary_ax.text(
            0.5, 0.5, summary_line.replace("   |   ", "\n"), transform=summary_ax.transAxes, ha="center", va="center",
            fontsize=8.6, color=self.appearance.tokens["BODY"], linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.45", fc=self.appearance.tokens["CARD"], ec=self.appearance.tokens["LINE"], lw=0.8),
        )
        self.param_summary.setText(summary_line)
        self.param_summary.show()

    def plot(self, fig, s):
        if self.kind == "dual_gfp":
            axis = fig.subplots()
            values = self.values[self.axes["condition"].index(s["condition"])]
            labels = {"evoked_gfp": tr("诱发 GFP"), "induced_gfp": tr("诱导 GFP")}
            for method, wave in zip(self.axes["method"], values):
                axis.plot(self.axes["time_ms"], wave, label=labels[method])
            axis.set(xlabel=tr("时间 (ms)"), ylabel="GFP (µV)", title=s["condition"])
            if s["flip"]:
                axis.invert_yaxis()
            axis.legend()
            return
        if self.kind == "mi":
            ax=fig.subplots();ax.plot(self.axes["time_ms"],self.values[self.axes["condition"].index(s["condition"])])
            ax.set(xlabel="ms",ylabel="Left − right ERD (% points)",title=s["condition"]);return
        if self.kind == "spectral":
            self.plot_spectrum(fig, s)
            return
        if self.kind == "connectivity":
            self.plot_connectivity(fig, s)
            return
        topo, self.wave_ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
        ch = s["channel"]
        self.visible_channels = [n for n in self.channels if n in self.xy]
        colors = "lightsteelblue"
        if self.kind == "erp":
            keys = {"A": "A", "A−B": "AB", "(A−B)−(C−D)": "ABCD"}[s["contrast"]]
            if len({s[k] for k in keys}) != len(keys):
                raise ValueError(tr("请为每个对比项选择不同的条件"))
            signs = [1, -1, -1, 1]

            def wave(n):
                return sum(signs[i] * self.traces[s[k], n] for i, k in enumerate(keys))

            trace = wave(ch)
            t = np.abs(self.times - s["time"]).argmin()
            self.visible_channels = [
                n
                for n in self.visible_channels
                if all((s[k], n) in self.traces for k in keys)
            ]
            colors = [wave(n)[t] for n in self.visible_channels]
            self.wave_ax.plot(self.times, trace)
            self.wave_ax.axvline(self.times[t], color="0.6")
            self.wave_ax.set_ylabel("µV")
            if s["flip"]:
                self.wave_ax.invert_yaxis()
            title = {
                1: s["A"],
                2: f"{s['A']} − {s['B']}",
                4: f"({s['A']} − {s['B']}) − ({s['C']} − {s['D']})",
            }[len(keys)]
            self._plotted_diff = {
                "times_ms": self.times.copy(),
                "values_uv": np.asarray(trace, dtype=float).copy(),
                "channel": ch,
                "contrast_direction": f"{s['A']}-{s['B']}" if len(keys) == 2 else title,
                "conditions": [s[k] for k in keys],
                "unit": "µV",
                "polarity": "negative_up" if s["flip"] else "positive_up",
            }
            topo.set_title(f"{self.times[t]:.1f} ms")
        else:
            condition = self.conditions.index(s["A"])
            method = self.methods.index(s["method"])
            selected = self.channels.index(ch)
            cube = baseline(self.values[condition, method], self.times, s["baseline"], [s["start"], s["end"]])
            mat = np.nanmean(cube, axis=0) if s["average"] else cube[selected]
            if not np.isfinite(mat).any():
                raise ValueError(tr("所选基线无有效分母，请更换区间或模式"))
            fmask = (np.asarray(self.freqs) >= min(s["freq_min"], s["freq_max"])) & (np.asarray(self.freqs) <= max(s["freq_min"], s["freq_max"]))
            tmask = (self.times >= min(s["slice_start"], s["slice_end"])) & (self.times <= max(s["slice_start"], s["slice_end"]))
            unit = {"db": "dB", "percent": "%", "zscore": "z"}.get(
                s["baseline"], "1" if s["method"] == "itpc" else "µV²"
            )
            view_mode = s.get("tfr_view") or ("itpc_triad" if s["method"] == "itpc" else "joint")
            self.param_summary.setText(
                tr("基线 {bl} · 切片 {t0}–{t1} ms · 频段 {f0}–{f1} Hz",
                   bl=s["baseline"], t0=f"{min(s['slice_start'], s['slice_end']):.1f}",
                   t1=f"{max(s['slice_start'], s['slice_end']):.1f}",
                   f0=f"{min(s['freq_min'], s['freq_max']):.1f}", f1=f"{max(s['freq_min'], s['freq_max']):.1f}")
            )
            self.param_summary.show()
            if view_mode == "itpc_triad":
                self._sync_itpc_zoom_btn_vis()
                self._plot_itpc_triad(fig, s, ch, selected, method, fmask, unit)
                return
            if view_mode == "topo":
                self._plot_tfr_topo(fig, s, ch, cube, unit)
                return
            if view_mode == "joint":
                self._plot_tfr_joint(fig, s, ch, cube, mat, fmask, tmask, unit)
                return
            if fmask.any() and tmask.any():
                slice_values = np.nanmean(cube[:, fmask][:, :, tmask], axis=(1, 2))
                colors = [slice_values[self.channels.index(name)] for name in self.visible_channels]
                topo.set_title(tr("时频切片 · {low}–{high} Hz", low=f"{s['freq_min']:g}", high=f"{s['freq_max']:g}"))
                self.wave_ax.axvspan(self.times[tmask][0], self.times[tmask][-1], alpha=.12, color="white")
            heat = self.wave_ax.pcolormesh(self.times, self.freqs, mat, shading="auto")
            fig.colorbar(heat, ax=self.wave_ax, label=unit)
            self.wave_ax.set_ylabel("Hz")
            title = f"{s['A']} · {s['method']} · {s['baseline']}"
            if s["baseline"] != "none":
                title += f" [{s['start']:g}, {s['end']:g}] ms"
        self.points = None
        if self.visible_channels:
            xy = np.asarray([self.xy[n] for n in self.visible_channels])
            opts = {}
            if self.kind == "erp":
                limit = max(np.max(np.abs(colors)), 1e-10)
                opts = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}
                if len(xy) >= 3 and np.linalg.matrix_rank(xy - xy.mean(0)) == 2:
                    topo.tricontourf(
                        *xy.T, colors, levels=np.linspace(-limit, limit, 17), **opts
                    )
            self.points = topo.scatter(*xy.T, c=colors, s=75, picker=7, edgecolors="black", **opts)
            for n, (x, y) in zip(self.visible_channels, xy):
                topo.annotate(
                    n, (x, y), fontsize=8, fontweight="bold" if n == ch else "normal"
                )
        topo.set_aspect("equal")
        topo.set_axis_off()
        self.wave_ax.set_xlabel("ms")
        self.wave_ax.set_title(f"{ch} · {title}")
        self.status.setText(
            tr("标准模板位置 · 点击电极切换")
            if self.template
            else tr("记录电极位置 · 点击电极切换")
        )

    def _plot_tfr_joint(self, fig, s, ch, cube, mat, fmask, tmask, unit):
        from matplotlib.patches import Rectangle

        fig.clear()
        fig.set_layout_engine("constrained")
        self._scalp_pick_axes = {}
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.55], hspace=0.35, wspace=0.28)
        t0, t1 = float(self.times[0]), float(self.times[-1])
        win_specs = [
            (t0 + 0.1 * (t1 - t0), t0 + 0.32 * (t1 - t0), tr("早期窗")),
            (min(s["slice_start"], s["slice_end"]), max(s["slice_start"], s["slice_end"]), tr("当前切片窗")),
            (t0 + 0.55 * (t1 - t0), t0 + 0.85 * (t1 - t0), tr("晚期 P3 窗")),
        ]
        self.wave_ax = fig.add_subplot(gs[1, :])
        heat = self.wave_ax.pcolormesh(self.times, self.freqs, mat, shading="auto")
        fig.colorbar(heat, ax=self.wave_ax, label=unit, shrink=0.88)
        f_lo, f_hi = min(s["freq_min"], s["freq_max"]), max(s["freq_min"], s["freq_max"])
        positions = {n: self.xy[n] for n in self.visible_channels if n in self.xy}
        for col, (w_lo, w_hi, w_lbl) in enumerate(win_specs):
            tax = fig.add_subplot(gs[0, col])
            tm = (self.times >= w_lo) & (self.times <= w_hi)
            if tm.any() and fmask.any() and positions:
                vals = np.nanmean(cube[:, fmask][:, :, tm], axis=(1, 2))
                val_map = {name: vals[self.channels.index(name)] for name in positions}
                marks, _ = self._scalp(tax, list(positions.keys()), val_map, positions, filled=True, labels=False, marker_size=18)
                tax.set_aspect("equal")
            tax.axis("off")
            tax.set_title(f"{w_lbl}\n{w_lo:.0f}–{w_hi:.0f} ms", fontsize=8.5)
            rect = Rectangle(
                (w_lo, f_lo),
                max(10.0, w_hi - w_lo),
                max(1.0, f_hi - f_lo),
                fill=False,
                edgecolor=self.appearance.tokens["GOLD"] if col == 1 else self.appearance.tokens["MUTED"],
                linestyle="--" if col != 1 else "-",
                linewidth=1.5 if col == 1 else 0.9,
            )
            self.wave_ax.add_patch(rect)
        self.wave_ax.set(
            xlabel=tr("时间 (ms)"),
            ylabel="Hz",
            title=f"{ch} · tfr.plot_joint() · {s['A']} · {s['method']} ({f_lo:g}–{f_hi:g} Hz)",
        )
        self.status.setText(tr("tfr.plot_joint() · 上排为三时窗同期地形图，下方为主通道时频热力图"))

    def _plot_tfr_topo(self, fig, s, ch, cube, unit):
        from .workbench_style import resolve_scalp_boxes

        fig.clear()
        fig.set_layout_engine("none")
        self._scalp_pick_axes = {}
        positions = {n: self.xy[n][:2] for n in self.visible_channels if n in self.xy}
        boxes = resolve_scalp_boxes(positions, self.channels, 0.115, 0.11, area=(0.03, 0.08, 0.97, 0.92))
        if not boxes:
            ax = fig.subplots()
            ax.text(0.5, 0.5, tr("缺少电极坐标，无法绘制全脑时频阵列"), ha="center", va="center")
            ax.axis("off")
            self.wave_ax = ax
            return
        self.wave_ax = None
        for idx, name in enumerate(self.channels):
            pos = boxes.get(name)
            if not pos:
                continue
            ax = fig.add_axes(pos)
            self._scalp_pick_axes[ax] = name
            mat = cube[idx]
            ax.pcolormesh(self.times, self.freqs, mat, shading="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(name, fontsize=7, fontweight="bold" if name == ch else "normal", pad=1)
            if name == ch:
                self.wave_ax = ax
                for sp in ax.spines.values():
                    sp.set_color(self.appearance.tokens["GOLD"])
                    sp.set_linewidth(1.8)
        if self.wave_ax is None and fig.axes:
            self.wave_ax = fig.axes[0]
        fig.suptitle(tr("tfr.plot_topo() · {cond} 全脑时频阵列（点击电极切换到 {ch}）", cond=s["A"], ch=ch), fontsize=10)
        self.status.setText(tr("点击全脑阵列的任一导联可联动切换当前聚焦导联"))

    def _plot_itpc_triad(self, fig, s, ch, selected, method_idx, fmask, unit):
        from .workbench_style import resolve_scalp_boxes

        fig.clear()
        fig.set_layout_engine("none")
        self._scalp_pick_axes = {}
        positions = {n: self.xy[n][:2] for n in self.visible_channels if n in self.xy}
        if not fmask.any():
            fmask = np.ones(len(self.freqs), dtype=bool)

        cond_idx = self.conditions.index(s["A"])
        all_cubes = [
            baseline(self.values[ci, method_idx], self.times, s["baseline"], [s["start"], s["end"]])
            for ci in range(len(self.conditions))
        ]
        # Shared comparable color scale across conditions for selected channel
        sel_mats = [all_cubes[ci][selected] for ci in range(len(self.conditions))]
        finite_vals = np.concatenate([m[np.isfinite(m)].ravel() for m in sel_mats]) if sel_mats else np.asarray([0.0])
        if finite_vals.size:
            vmin, vmax = float(np.min(finite_vals)), float(np.max(finite_vals))
            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0.0, 1.0

        zoomed = bool(getattr(self, "_itpc_zoomed", False))
        if not zoomed:
            # Left side: Whole-scalp clickable ITPC curve array
            boxes = resolve_scalp_boxes(positions, self.channels, 0.084, 0.072, area=(0.02, 0.06, 0.45, 0.90))
            for idx, name in enumerate(self.channels):
                pos = boxes.get(name)
                if not pos:
                    continue
                ax = fig.add_axes(pos)
                self._scalp_pick_axes[ax] = name
                curve = np.nanmean(all_cubes[cond_idx][idx, fmask], axis=0)
                col = self.appearance.tokens["GOLD"] if name == ch else (
                    self.appearance.tokens["BLUE"] if name in getattr(self, "_checked_itpc_chs", set()) else self.appearance.tokens["MUTED"]
                )
                ax.plot(self.times, curve, color=col, lw=1.0 if name == ch else 0.75)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.04, 0.94, name, transform=ax.transAxes, va="top", ha="left", fontsize=6.2,
                        fontweight="bold" if name == ch else "normal",
                        color=self.appearance.tokens["GOLD"] if name == ch else self.appearance.tokens["BODY"])
                if name == ch:
                    for sp in ax.spines.values():
                        sp.set_color(self.appearance.tokens["GOLD"])
                        sp.set_linewidth(1.6)
            fig.text(0.24, 0.94, tr("全脑 ITPC 阵列（左键切换导联 / 右键勾选叠加）"), ha="center", fontsize=9.5, color=self.appearance.tokens["BODY"])
            curve_box = [0.51, 0.59, 0.28, 0.31]
            loc_box = [0.81, 0.59, 0.17, 0.31]
            hm_boxes = [[0.51 + ci * 0.24, 0.09, 0.21, 0.34] for ci in range(min(2, len(self.conditions)))]
        else:
            curve_box = [0.07, 0.58, 0.68, 0.33]
            loc_box = [0.78, 0.58, 0.19, 0.33]
            hm_boxes = [[0.07 + ci * 0.46, 0.09, 0.41, 0.35] for ci in range(min(2, len(self.conditions)))]

        # Multi-condition time course + scalp locator + comparable 2D heatmaps
        curve_ax = fig.add_axes(curve_box)
        colors = [self.appearance.tokens["BLUE"], self.appearance.tokens["GOLD"], self.appearance.tokens["TEAL"], self.appearance.tokens["RED"]]
        for ci, cname in enumerate(self.conditions):
            tr_c = np.nanmean(all_cubes[ci][selected, fmask], axis=0)
            curve_ax.plot(self.times, tr_c, color=colors[ci % len(colors)], lw=1.7, label=cname)
        curve_ax.axvline(0, color=self.appearance.tokens["LINE"], linestyle="--", lw=0.7)
        curve_ax.set_xlim(self.times[0], self.times[-1])
        if len(self.conditions) >= 1:
            curve_ax.tick_params(labelbottom=False)
        curve_ax.legend(loc="upper right", fontsize=7.8)
        curve_ax.set_title(tr("{ch} · 多条件 ITPC 时间曲线", ch=ch), fontsize=9.5)
        curve_ax.set_ylabel("ITPC")

        loc_ax = fig.add_axes(loc_box)
        from matplotlib.patches import Circle
        loc_ax.add_patch(Circle((0, 0), 1.06, fill=False, color=self.appearance.tokens["MUTED"]))
        if positions:
            pts = np.asarray(list(positions.values()), dtype=float)
            pts = pts / (np.linalg.norm(pts, axis=1).max() or 1.0)
            for pname, pair in zip(positions.keys(), pts):
                hit = pname == ch
                loc_ax.scatter(*pair, s=54 if hit else 14, color=self.appearance.tokens["GOLD"] if hit else self.appearance.tokens["MUTED"], zorder=4 if hit else 2)
        loc_ax.set(xlim=(-1.18, 1.18), ylim=(-1.18, 1.18), aspect="equal")
        loc_ax.axis("off")
        loc_ax.set_title(tr("{ch} 定位", ch=ch), fontsize=8.8)

        n_hm = min(2, len(self.conditions))
        self.wave_ax = None
        for ci in range(n_hm):
            hm_ax = fig.add_axes(hm_boxes[ci])
            mesh = hm_ax.pcolormesh(self.times, self.freqs, all_cubes[ci][selected], shading="auto", vmin=vmin, vmax=vmax)
            hm_ax.set_xlim(self.times[0], self.times[-1])
            hm_ax.set_ylim(self.freqs[0], self.freqs[-1])
            hm_ax.set_title(f"{self.conditions[ci]} · ITPC", fontsize=8.8)
            hm_ax.set_xlabel("ms", fontsize=8)
            if ci == 0:
                hm_ax.set_ylabel("Hz", fontsize=8)
                self.wave_ax = hm_ax
            else:
                hm_ax.set_yticks([])
            fig.colorbar(mesh, ax=hm_ax, shrink=0.82)
        self.param_summary.setText(
            tr("已放大 {ch} 下钻视图 · 同一时间轴与共享色标 [{lo}, {hi}]", ch=ch, lo=f"{vmin:.2f}", hi=f"{vmax:.2f}")
            if zoomed
            else tr("ITPC 全脑阵列 + 三联下钻：左键切聚焦导联，右击切叠加 · 共享色标 [{lo}, {hi}]", lo=f"{vmin:.2f}", hi=f"{vmax:.2f}")
        )
        self.param_summary.show()


class ClusterViewer(FrozenView):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        obj = _verify(json.loads(self.source.read_bytes()), "RT", self.source.stem)
        self.digest, self.data = obj["sha256"], obj["payload"]
        self.setup()
        if "channel" in self.data["axes"]:
            self.combo("channel", N_("电极"), self.data["axes"]["channel"])
        self.connect_controls()

    def plot(self, fig, s):
        d = self.data
        axes = d["axes"]
        time = np.array(axes["time_ms"])
        y = np.array(d["mean_contrast"])
        grey = np.array(d["p_uncorrected"]) < 0.05
        red = np.zeros(y.shape, bool)
        for cluster in d["clusters"]:
            if cluster["p_cluster"] < 0.05:
                red[tuple(np.array(cluster["indices"]).T)] = True
        ax = fig.subplots()
        if "channel" in axes:
            i = axes["channel"].index(s["channel"])
            y, grey, red = y[:, i], grey[:, i], red[:, i]
        if y.ndim == 1:
            ax.plot(time, y)
            mid = (time[1:] + time[:-1]) / 2
            edges = np.r_[
                time[0] - (mid[0] - time[0]) if mid.size else time[0] - 0.5,
                mid,
                time[-1] + (time[-1] - mid[-1]) if mid.size else time[-1] + 0.5,
            ]
            for mask, color in [(grey, "gray"), (red, "red")]:
                for i in np.flatnonzero(mask):
                    ax.axvspan(edges[i], edges[i + 1], color=color, alpha=0.24)
        else:
            freq = axes["frequency_hz"]
            fig.colorbar(ax.pcolormesh(time, freq, y, shading="auto"), ax=ax)
            from matplotlib.colors import ListedColormap

            for mask, color in [(grey, "gray"), (red, "red")]:
                ax.pcolormesh(
                    time,
                    freq,
                    np.ma.masked_where(~mask, mask.astype(float)),
                    shading="auto",
                    cmap=ListedColormap([color]),
                    alpha=0.35,
                )
        ax.set_xlabel("ms")
        weights = d["spec"]["weights"]
        ax.set_title(
            "Group contrast · " + " ".join(f"{w:+g} × {k}" for k, w in weights.items())
        )
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color="gray", alpha=0.35, label="Pointwise (uncorrected)"),
                Patch(color="red", alpha=0.35, label="Cluster FWER p < .05"),
            ]
        )
        self.status.setText(
            tr("被试组对比（n={count}） · 灰：逐点未校正 p<.05 · 红：cluster-level p<.05", count=len(d["subjects"]))
        )
