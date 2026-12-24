# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Native group ERP and per-record scalp drill-down in the workbench canvas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QMenu, QPushButton, QSplitter, QVBoxLayout, QWidget

from ..application.erp_core_demo import SUBJECTS, demo_path
from ..i18n import N_, tr
from .appearance import connect_appearance
from .i18n_qt import install as install_i18n
from .workbench_style import export_figure, style_canvas

CONDITION_LABELS = (N_("靶刺激"), N_("非靶刺激"), N_("靶减非靶"))
CONDITION_COLORS = ("#4398c9", "#ce9b53", "#429c85")


class GoldenErpView(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.root_dir = self.demo = self.subject = None
        self.negative = False
        self.by_subject = {}
        self.axes_by_channel = {}
        self.zoom = None
        style = install_i18n()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        bar = QHBoxLayout()
        self.title = QLabel(); self.title.setWordWrap(True)
        bar.addWidget(self.title, 1)
        self.branch = QComboBox()
        self.branch.addItem(tr("算术平均"), "mean")
        self.branch.currentIndexChanged.connect(self._branch_changed)
        bar.addWidget(self.branch)
        self.overlay = QCheckBox()
        style.bind_text(self.overlay, "叠加个体曲线")
        self.overlay.toggled.connect(self.redraw)
        bar.addWidget(self.overlay)
        self.channel = QComboBox(); style.bind_text(self.channel, "导联", prop="accessibleName")
        self.channel.currentIndexChanged.connect(self._channel_changed)
        bar.addWidget(self.channel)
        self.compare_channel = QComboBox(); style.bind_text(self.compare_channel, "对比通道 B", prop="accessibleName")
        self.compare_channel.currentIndexChanged.connect(self.redraw)
        bar.addWidget(self.compare_channel)
        export = QPushButton(); style.bind_text(export, "导出图")
        export.clicked.connect(lambda: export_figure(self, self.wave.figure, window.appearance, "ERP.png"))
        bar.addWidget(export)
        layout.addLayout(bar)
        self.splitter = QSplitter(Qt.Horizontal)
        self.array = FigureCanvasQTAgg(Figure(figsize=(7, 6)))
        self.array.mpl_connect("button_press_event", self._select_array_channel)
        self.splitter.addWidget(self.array)
        detail = QWidget(); side = QVBoxLayout(detail); side.setContentsMargins(0, 0, 0, 0)
        self.wave = FigureCanvasQTAgg(Figure(figsize=(5, 4), layout="constrained"))
        self.toolbar = NavigationToolbar2QT(self.wave, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * .66)
        side.addWidget(self.toolbar)
        side.addWidget(self.wave, 1)
        self.metric = QLabel(); self.metric.setWordWrap(True)
        side.addWidget(self.metric)
        self.splitter.addWidget(detail)
        self.splitter.setStretchFactor(0, 3); self.splitter.setStretchFactor(1, 2)
        layout.addWidget(self.splitter, 1)
        connect_appearance(self, window.appearance, self.redraw)
        style.bind_refresh(self, self._retranslate)

    def _retranslate(self):
        self.branch.setItemText(0, tr("算术平均"))
        if self.branch.count() > 1:
            self.branch.setItemText(1, tr("KDE 稳健聚合"))
        if self.compare_channel.count():
            self.compare_channel.setItemText(0, tr("无"))
        self.redraw()

    def _key(self):
        return self.root_dir, self.subject

    def remember(self):
        if self.demo and self.wave.figure.axes:
            axis = self.wave.figure.axes[0]
            self.by_subject[self._key()] = (self.channel.currentData(), self.compare_channel.currentData(),
                                          self.branch.currentData(), self.overlay.isChecked(), axis.get_xlim(), axis.get_ylim())

    def bind(self, directory, demo, subject, coords=None):
        self.remember()
        self.root_dir, self.demo, self.subject = Path(directory), demo, subject
        self.coords = coords or {}
        state = self.by_subject.get(self._key(), ("Pz", None, "mean", False, None, None))
        self.overlay.blockSignals(True); self.overlay.setChecked(state[3]); self.overlay.blockSignals(False)
        self.branch.blockSignals(True)
        if self.branch.count() > 1:
            self.branch.removeItem(1)
        if "kde" in demo:
            self.branch.addItem(tr("KDE 稳健聚合"), "kde")
        self.branch.setCurrentIndex(max(0, self.branch.findData(state[2])))
        self.branch.blockSignals(False)
        self._load()
        for combo in (self.channel, self.compare_channel):
            combo.blockSignals(True); combo.clear()
        self.compare_channel.addItem(tr("无"), None)
        for name in self.channels:
            self.channel.addItem(name, name)
            self.compare_channel.addItem(name, name)
        self.channel.setCurrentIndex(max(0, self.channel.findData(state[0])))
        self.compare_channel.setCurrentIndex(max(0, self.compare_channel.findData(state[1])))
        for combo in (self.channel, self.compare_channel):
            combo.blockSignals(False)
        self.compare_channel.setVisible(subject is not None)
        self.overlay.setVisible(subject is None)
        self.array.setVisible(subject is not None)
        self.zoom = state[4:]
        self.redraw()

    def _load(self):
        is_kde = self.branch.currentData() == "kde"
        source = self.demo["kde"]["erp"] if is_kde else self.demo["erp"]
        with np.load(demo_path(self.root_dir, source), allow_pickle=False) as archive:
            self.times = archive["times_s"] * 1000
            self.channels = list(map(str, archive["channels"]))
            values = archive["waves_uv"]
        self.waves = np.concatenate([values, (values[:, 0] - values[:, 1])[:, None]], axis=1)

    def set_branch_and_channel(self, *, branch: str = "mean", channel: str = "Pz", subject: str | None = None, root_dir: Path | None = None) -> None:
        key_root = Path(root_dir) if root_dir is not None else self.root_dir
        key_subj = subject if subject is not None or root_dir is not None else self.subject
        self.by_subject[(key_root, key_subj)] = (channel, None, branch, False, None, None)

    def _branch_changed(self, *_):
        if self.demo:
            self._load()
            self.redraw()
            if hasattr(self.window, "_update_delivery_badge"):
                self.window._update_delivery_badge()

    def _channel_changed(self, *_):
        self.zoom = None
        self.redraw()

    def set_polarity(self, negative):
        if self.negative != negative:
            self.negative = negative
            self.zoom = None
            self.redraw()

    def _select_array_channel(self, event):
        channel = self.axes_by_channel.get(event.inaxes)
        if channel is None:
            return
        if event.button == 1:
            self.channel.setCurrentIndex(self.channel.findData(channel))
        elif event.button == 3:
            menu = QMenu(self)
            menu.addAction(tr("设为对比通道 B"), lambda: self.compare_channel.setCurrentIndex(self.compare_channel.findData(channel)))
            for source, dimension in ((N_("当前导联试次热图"), -1), (N_("时频功率与 ITPC"), 1), (N_("频谱"), 5)):
                menu.addAction(tr(source), lambda checked=False, dim=dimension: self.window._open_golden_channel_evidence(channel, dim))  # i18n: dynamic
            from PySide6.QtGui import QCursor
            menu.exec(QCursor.pos())

    @staticmethod
    def _resolve_array_boxes(coords: dict[str, tuple[float, float]], channels: list[str], box_w: float, box_h: float):
        """Place 2D scalp subplots using anatomical coordinates plus pairwise collision resolution."""
        from .workbench_style import resolve_scalp_boxes

        return resolve_scalp_boxes(coords, channels, box_w, box_h, area=(0.01, 0.11, 0.99, 0.96))

    def _array_layout(self, selected, subject_values):
        fig = self.array.figure
        if fig.get_figwidth() * fig.dpi < 4 or fig.get_figheight() * fig.dpi < 4:
            fig.set_size_inches(7.0, 6.0, forward=False)
        fig.clear(); self.axes_by_channel.clear()
        coords = {key: self.coords[key] for key in self.channels if key in self.coords}
        box_w, box_h = 0.092, 0.082
        boxes = self._resolve_array_boxes(coords, self.channels, box_w, box_h)
        missing = [name for name in self.channels if name not in boxes]
        for idx, label in enumerate(self.channels):
            if label in boxes:
                position = boxes[label]
            else:
                position = [.03 + .93 * missing.index(label) / max(len(missing), 8), .015, .085, .078]
            ax = fig.add_axes(position)
            self.axes_by_channel[ax] = label
            for color, values in zip(CONDITION_COLORS, subject_values[:, idx]):
                ax.plot(self.times, values, color=color, lw=.65)
            ax.axvline(0, lw=.45, color="#888888")
            ax.set_title(label, fontsize=7, fontweight="bold" if label == selected else "normal", pad=1)
            ax.set_xticks([]); ax.set_yticks([])
            if self.negative:
                ax.invert_yaxis()
        style_canvas(fig, self.window.appearance.tokens)
        for ax, channel in self.axes_by_channel.items():
            if channel == selected:
                for spine in ax.spines.values():
                    spine.set_color(self.window.appearance.tokens["GOLD"])
                    spine.set_linewidth(1.7)
        self.array.draw_idle()

    def redraw(self, *_):
        if not self.demo or not self.channel.count():
            return
        fig = self.wave.figure
        if fig.get_figwidth() * fig.dpi < 4 or fig.get_figheight() * fig.dpi < 4:
            fig.set_size_inches(5.4, 4.0, forward=False)
        fig.clear()
        ax = fig.add_subplot()
        selected = self.channel.currentData()
        data = self.waves[:, :, self.channels.index(selected)]
        labels = [tr(label) for label in CONDITION_LABELS]  # i18n: dynamic
        if self.subject:
            member = SUBJECTS.index(self.subject)
            values = data[member]
            self._array_layout(selected, self.waves[member])
            for color, label, value in zip(CONDITION_COLORS, labels, values):
                ax.plot(self.times, value, color=color, label=label)
            other = self.compare_channel.currentData()
            if other and other != selected:
                b = self.waves[member, 2, self.channels.index(other)]
                ax.plot(self.times, b, "--", color="#9872c3", label=other)
                ax.plot(self.times, values[2] - b, ":", color="#a47c88", label=f"{selected} − {other}")
            self.title.setText(tr("{subject} · {channel} · 事件锁时 ERP", subject=self.subject, channel=selected))
        else:
            values = data.mean(axis=0)
            sem = data.std(axis=0, ddof=1) / np.sqrt(len(data))
            for color, label, value, error in zip(CONDITION_COLORS, labels, values, sem):
                ax.plot(self.times, value, color=color, label=label)
                ax.fill_between(self.times, value - error, value + error, alpha=.16, color=color)
            if self.overlay.isChecked():
                for subject, wave in zip(SUBJECTS, data[:, 2]):
                    ax.plot(self.times, wave, lw=.6, alpha=.55, label=subject)
            self.title.setText(tr("ERP CORE · P3 · {n} 位被试 · {channel} · 被试间 SEM", n=len(data), channel=selected))
        measure = (self.times >= 300) & (self.times <= 600)
        self.metric.setText(tr("{channel} · 300–600 ms · 靶减非靶均值 {value} µV", channel=selected,
                               value=f"{values[2, measure].mean():.2f}"))
        ax.set(xlabel=tr("时间 (ms)"), ylabel="µV")
        ax.axvline(0, color="#888888", linestyle="--", lw=.7)
        ax.axhline(0, color="#888888", lw=.5)
        if self.negative:
            ax.invert_yaxis()
        ax.legend(loc="best", fontsize=8, ncols=2)
        if self.zoom:
            xlim, ylim = self.zoom
            if xlim and ylim:
                ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        style_canvas(fig, self.window.appearance.tokens)
        self.toolbar.update()
        self.wave.draw_idle()


def fill_records(window):
    from PySide6.QtWidgets import QListWidgetItem

    records = window.wb_records
    records.clear()

    def heading(source):
        row = QListWidgetItem(tr(source))  # i18n: dynamic
        row.setData(Qt.UserRole + 3, source)
        row.setFlags(Qt.NoItemFlags)
        row.setFont(window._workbench_heading_font())
        records.addItem(row)

    def item(text, scope):
        row = QListWidgetItem(text)
        row.setToolTip(text.strip())
        row.setData(Qt.UserRole + 4, scope)
        records.addItem(row)

    heading(N_("研究队列"))
    item(tr("ERP CORE · P3 五人示范"), "group")
    sessions = getattr(window, "sessions", None) or []
    for subject in SUBJECTS:
        item(f"   {subject}", subject)
        for sess in sessions:
            for run in sess.get("runs") or []:
                jid = run.get("job_id")
                if not jid or not window.store.exists(jid):
                    continue
                subj_tag = run.get("subject_id") or ""
                if not subj_tag:
                    try:
                        parsed = (window.store.load_plan(jid).parsed or {})
                        subj_tag = parsed.get("golden_subject") or (parsed.get("parent_ref") or {}).get("subject_id") or ""
                    except Exception:
                        subj_tag = ""
                if subj_tag != subject:
                    continue
                child = QListWidgetItem(f"      ↳ {jid[-8:]} · {Path(run.get('input_root') or '').name or subject}")
                child.setToolTip(f"{sess.get('title', '')} · {jid}")
                child.setData(Qt.UserRole + 5, (sess["session_id"], jid))
                records.addItem(child)
    original = window.golden_demo.get("original_example")
    if original and original.get("path") and Path(str(original["path"])).is_file():
        heading(N_("单记录"))
        row = QListWidgetItem(tr("S01 · 原始数据入场 · 1024 Hz"))
        row.setData(Qt.UserRole, original["path"])
        row.setData(Qt.UserRole + 2, True)
        records.addItem(row)
    if window._golden_recent:
        heading(N_("最近查看的队列成员"))
        for subject in window._golden_recent:
            item(subject, subject)
    paths = window._external_records if hasattr(window, "_external_records") else []
    if paths:
        heading(N_("外部独立记录"))
        for path in paths:
            row = QListWidgetItem(Path(path).name)
            row.setData(Qt.UserRole, path)
            row.setData(Qt.UserRole + 2, True)
            records.addItem(row)
    window._sync_golden_single_selection()


def group_table(window):
    """Summaries retain real member IDs and drill into the same workbench phase."""
    import csv
    from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem, QTabWidget

    page = QWidget()
    layout = QVBoxLayout(page)
    phase, dimension = window.wb_phase, window.golden_dimension
    members = window.golden_demo["members"]
    if window.golden_member:
        members = [m for m in members if m["subject_id"] == window.golden_member]
    title = QLabel(tr("整批总览") if not window.golden_member else window.golden_member)
    layout.addWidget(title)

    def make_table(headers, rows):
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().hide()
        for index, (subject, values) in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value)); item.setToolTip(str(value))
                item.setData(Qt.UserRole, subject)
                table.setItem(index, col, item)
        table.cellDoubleClicked.connect(lambda row, col: drill(table.item(row, 0).data(Qt.UserRole)))
        table.resizeRowsToContents()
        return table

    def drill(subject):
        if subject in SUBJECTS:
            if phase == 4 and dimension == 4:
                window.golden_dimension = 0
            window._show_golden_member(subject)

    def add(headers, getter):
        layout.addWidget(make_table([tr("受试者编号"), *headers],
                                    [(m["subject_id"], (m["subject_id"], *getter(m))) for m in members]), 1)

    if phase == 0:
        add([tr("采样率"), tr("有效坐标"), tr("靶刺激"), tr("非靶刺激")],
            lambda m: (f"{m['input']['sfreq']:g} Hz", len(m['input']['located_channels']),
                       m['conditions']['Target']['raw_markers'], m['conditions']['NonTarget']['raw_markers']))
        note = QLabel(tr("事件延迟校正、256 Hz 降采样、单极重参考及高通滤波")); note.setWordWrap(True); layout.addWidget(note)
    elif phase == 1:
        add([tr("ICA 分解"), tr("建议剔除"), tr("复核状态")],
            lambda m: (window.golden_demo['recipe']['ica']['n_components'], len(m['ica_suggestions']),
                       tr("演示策略；待人工审签")))
    elif phase == 2:
        headers = [tr("受试者编号"), tr("条件"), tr("原始触发"), tr("规则匹配"), tr("重叠试次"), tr("最终保留")]
        rows = [(m["subject_id"], (m["subject_id"], tr(label), c["raw_markers"], c["matched"], c["shared"], c["initial_kept"]))  # i18n: dynamic
                for m in members for label, c in zip(CONDITION_LABELS, m["conditions"].values())]
        layout.addWidget(make_table(headers, rows), 1)
        layout.addWidget(QLabel(tr("去重后物理试次：{n}", n=sum(m["physical_trials"] for m in members))))
    elif phase == 3:
        add([tr("总时长 (s)"), tr("采样率")],
            lambda m: (f"{m['input']['samples'] / m['input']['sfreq']:.1f}", f"{m['input']['sfreq']:g} Hz"))
    elif dimension == 4:
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        metrics = demo_path(window.golden_root, Path(window.golden_demo["erp"]).with_suffix(".csv"))
        with metrics.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        chosen = {m["subject_id"] for m in members}
        rows = [r for r in rows if r["subject_id"] in chosen or (not window.golden_member and not r["job_id"])]
        cols = [tr("受试者编号"), tr("靶刺激"), tr("非靶刺激"), tr("靶减非靶")]
        def display_subject(s):
            labels = {"mean": N_("组均值"), "between_subject_sem": N_("被试间 SEM")}
            return tr(labels[s]) if s in labels else s  # i18n: dynamic
        tabs.addTab(make_table(cols, [(r["subject_id"], (display_subject(r["subject_id"]),
                      *(f"{float(r[key]):.3f} µV" for key in ("target_uv", "nontarget_uv", "difference_uv")))) for r in rows]),
                    tr("表 1 · 条件测量与描述统计"))
        tabs.addTab(make_table([cols[0], cols[-1]], [(r["subject_id"], (display_subject(r["subject_id"]),
                     f"{float(r['difference_uv']):.3f} µV")) for r in rows]), tr("表 2 · 被试内配对差值"))
        if kde := window.golden_demo.get("kde"):
            with demo_path(window.golden_root, kde["comparison"]).open(encoding="utf-8", newline="") as stream:
                comparison = [r for r in csv.DictReader(stream) if r["subject_id"] in chosen]
            sensitivity = make_table([cols[0], tr("算术平均"), tr("KDE 稳健聚合"), tr("差值")],
                                      [(r["subject_id"], (r["subject_id"], *(f"{float(r[key]):.3f} µV" for key in
                                       ("mean_300_600_uv", "kde_300_600_uv", "kde_minus_mean_300_600_uv")))) for r in comparison])
        else:
            sensitivity = QLabel(tr("当前阶段没有已生成的视图"))
        tabs.addTab(sensitivity, tr("表 3 · 参数敏感性"))
        unavailable = QLabel(tr("缺少协变量、独立分组和重复观测。当前只提供条件测量、配对差值与描述统计。"))
        unavailable.setWordWrap(True)
        tabs.addTab(unavailable, tr("表 4 · 关联与推断边界"))
        layout.addWidget(QLabel(tr("Pz · 300–600 ms · 各被试等权")))
    elif dimension == 3:
        layout.addWidget(QLabel(tr("五折验证在整批总览中查看。")))
        back = QPushButton(tr("返回整批总览")); back.clicked.connect(lambda: window._show_golden_member(None)); layout.addWidget(back)
    else:
        for member in members:
            subject = member["subject_id"]
            row = QHBoxLayout()
            button = QPushButton(subject)
            button.clicked.connect(lambda checked=False, key=subject: window._show_golden_member(key))
            row.addWidget(button)
            if dimension == 1:
                psd = QPushButton(tr("频谱"))
                psd.clicked.connect(lambda checked=False, key=subject: (window._show_golden_member(key), window._select_dimension(5)))
                row.addWidget(psd)
            row.addStretch()
            layout.addLayout(row)
        layout.addStretch()
    return page


GALLERY_CATALOG = (
    (0, None, "sensors", N_("3D 球面电极核验")),
    (0, None, "filter_psd", N_("滤波 PSD 滚降对比")),
    (0, None, "band_topo", N_("分频段头皮功率")),
    (1, None, "scores", N_("ICA 异常成分排序评分")),
    (1, None, "properties", N_("单成分四联诊断卡")),
    (2, None, "drop_log", N_("试次丢弃原因统计")),
    (2, None, "trial_image", N_("单通道试次热图")),
    (4, 0, "evoked_joint", N_("波形与多时刻地形联图")),
    (4, 0, "evoked_gfp", N_("空间着色蝴蝶图与 GFP")),
    (4, 0, "evoked_image", N_("通道 × 时间电位热图")),
    (4, 1, "psd", N_("分频段频谱 PSD")),
    (4, 1, "tfr_joint", N_("时频窗选地形联图")),
    (4, 1, "itpc", N_("ITPC 导联下钻")),
    (4, 2, "conn_matrix", N_("脑网络连接矩阵")),
    (4, 2, "conn_network", N_("头皮连接与节点度")),
)


def gallery(window):
    if not window.golden_member:
        if window.wb_phase == 4 and window.golden_dimension == 0:
            return [(tr("组平均与标准误"), "group_erp"), (tr("查看首位成员"), "first_member")]
        return [(tr("查看首位成员"), "first_member")]
    job, store = window.cur, window._store_for(window.cur)
    has_raw = bool(store and job and store.active_path(job, "raw"))
    has_ica = bool(store and job and store.active_path(job, "ica_fit"))
    has_epochs = bool(store and job and store.active_path(job, "epochs"))
    active_dim = 1 if window.golden_dimension == 5 else window.golden_dimension
    out = []
    for phase, dim, key, label in GALLERY_CATALOG:
        if phase != window.wb_phase:
            continue
        if phase == 4 and dim != active_dim:
            continue
        if key in {"sensors", "filter_psd", "band_topo"} and not has_raw:
            continue
        if key in {"scores", "properties"} and not (has_raw and has_ica):
            continue
        if key in {"drop_log", "trial_image", "evoked_joint", "evoked_gfp", "evoked_image"} and not has_epochs:
            continue
        out.append((tr(label), key))  # i18n: dynamic
    return out


def open_gallery_item(window, key):
    import mne
    from PySide6.QtWidgets import QDialog
    from ..measures.erp import select_condition
    from ..pipeline.strategies import evoked_aggregator

    title = next((tr(label) for _p, _d, k, label in GALLERY_CATALOG if k == key), key)  # i18n: dynamic
    if key in {"group_erp", "first_member", "psd", "tfr_joint", "itpc", "conn_matrix", "conn_network"} and hasattr(window, "_remember_gallery_return"):
        window._remember_gallery_return(title)
    if key == "group_erp":
        window.wb_phase = 4
        window._select_dimension(0)
        return
    if key == "first_member":
        window._show_golden_member(SUBJECTS[0])
        return
    if key in {"psd", "tfr_joint", "itpc"}:
        window._remember_golden_feature_state()
        window._golden_prefer_tfr = (key != "psd")
        window._select_dimension(1)
        host = window.golden_other_layout.itemAt(0).widget() if window.golden_other_layout.count() else None
        if host is not None and hasattr(host, "_select_sub"):
            host._select_sub("spectral" if key == "psd" else ("itpc" if key == "itpc" else "tfr"))
        panel = host.active_viewer() if host is not None and hasattr(host, "active_viewer") else None
        view_box = getattr(panel, "controls", {}).get("tfr_view") if panel is not None else None
        if view_box is not None and key in {"tfr_joint", "itpc"}:
            target_v = "itpc_triad" if key == "itpc" else "joint"
            if view_box.findData(target_v) >= 0:
                view_box.setCurrentIndex(view_box.findData(target_v))
        return
    if key in {"conn_matrix", "conn_network"}:
        window._remember_golden_feature_state()
        window._select_dimension(2)
        panel = window.golden_other_layout.itemAt(0).widget() if window.golden_other_layout.count() else None
        disp = getattr(panel, "controls", {}).get("display") if panel is not None else None
        target_d = "矩阵" if key == "conn_matrix" else "网络"
        if disp is not None and disp.findData(target_d) >= 0:
            disp.setCurrentIndex(disp.findData(target_d))
        return
    job, store = window.cur, window._store_for(window.cur)
    raw_path = store.active_path(job, "raw")
    epochs_path = store.active_path(job, "epochs")
    channel = window.golden_pane.channel.currentData() or "Pz"
    if key in {"sensors", "filter_psd", "band_topo", "scores", "properties"}:
        raw = mne.io.read_raw_fif(raw_path, preload=False, verbose="ERROR")
        if key == "sensors":
            figures = raw.plot_sensors(kind="3d", show=False, ch_type="eeg")
        elif key == "band_topo":
            figures = raw.compute_psd(fmin=1, fmax=45, picks="eeg", verbose="ERROR").plot_topomap(show=False)
        elif key == "filter_psd":
            subset = raw.copy().crop(0, min(raw.times[-1], 45)).load_data().pick("eeg")
            lowpass = subset.copy().filter(None, 30, verbose="ERROR")
            fig = Figure(figsize=(7, 4), layout="constrained"); ax = fig.subplots()
            for source, label in ((subset, tr("源数据")), (lowpass, tr("30 Hz 低通预览"))):
                spectrum = source.compute_psd(fmin=1, fmax=45, verbose="ERROR")
                ax.plot(spectrum.freqs, 10 * np.log10(spectrum.get_data().mean(axis=0) * 1e12), label=label)
            ax.set(xlabel="Hz", ylabel="dB (µV²/Hz)"); ax.legend()
            figures = fig
        else:
            fit = mne.preprocessing.read_ica(store.active_path(job, "ica_fit"), verbose="ERROR")
            panel = window.wb_canvas_host.itemAt(0).widget()
            triad = getattr(panel, "triad", None)
            component = (triad.ic.currentData() or 0) if triad else 0
            art = next(a for a in store.load_manifest(job).by_kind("raw") if a.step == "preprocess")
            raw = mne.io.read_raw_fif(store.job_dir(job) / "work" / art.path, preload=True, verbose="ERROR")
            if key == "properties":
                figures = fit.plot_properties(raw, picks=[component], show=False)
            else:
                proposal = store.load_review(job, "review_ica").proposal
                scores = np.zeros(fit.n_components_)
                for item in proposal.get("metrics", []):
                    scores[item["component"]] = item.get("eog_corr", item.get("corr", 0))
                figures = fit.plot_scores(scores, exclude=proposal.get("remove", []), show=False)
    else:
        epochs = mne.read_epochs(epochs_path, preload=True, verbose="ERROR")
        if key == "drop_log":
            figures = epochs.plot_drop_log(show=False)
        elif key == "trial_image":
            figures = epochs.plot_image(picks=[channel], combine=None, show=False)
        else:
            evoked = evoked_aggregator(window.golden_pane.branch.currentData() or "mean").aggregate(select_condition(epochs, "Target"))
            if window.wb_polarity.isChecked():
                evoked.data *= -1
            if key == "evoked_joint":
                figures = evoked.plot_joint(times=[.3, .45, .6], show=False)
            elif key == "evoked_image":
                figures = evoked.plot_image(show=False)
            else:
                figures = evoked.plot(gfp=True, spatial_colors=True, show=False)
    if not isinstance(figures, list):
        figures = [figures]
    dialog = QDialog(window)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.setWindowTitle(tr(next(label for _phase, _dim, item, label in GALLERY_CATALOG if item == key)))  # i18n: dynamic
    layout = QVBoxLayout(dialog)
    for fig in figures:
        from matplotlib import pyplot as plt
        plt.close(fig)
        canvas = FigureCanvasQTAgg(fig)
        layout.addWidget(NavigationToolbar2QT(canvas, dialog)); layout.addWidget(canvas, 1)
    dialog.resize(900, 680)
    dialog.show()


class GoldenRebuild(QThread):
    result = Signal(str, str)

    def __init__(self, source, destination, parent):
        super().__init__(parent)
        self.source, self.destination = Path(source), Path(destination)

    def run(self):
        from ..application.erp_core_demo import build_demo, build_features, derive_kde

        try:
            build_demo(self.source, self.destination)
            build_features(self.destination)
            derive_kde(self.destination)
        except Exception as exc:
            self.result.emit("", f"{type(exc).__name__}: {exc}")
        else:
            self.result.emit(str(self.destination), "")
