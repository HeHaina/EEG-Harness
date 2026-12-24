# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read-only, structured evidence and tensor checks for the workbench."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QScrollArea, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..i18n import N_, tr
from .i18n_qt import install
from .viewers import ViewerPanel, FigureCanvas
from .workbench_style import style_canvas


def _table(headers, rows):
    widget = QTableWidget(len(rows), len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setEditTriggers(QTableWidget.NoEditTriggers)
    widget.verticalHeader().hide()
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    widget.setMinimumWidth(0)
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            widget.setItem(row, column, item)
    widget.resizeColumnsToContents()
    hdr = widget.horizontalHeader()
    hdr.setMinimumSectionSize(58)
    if len(headers) > 4:
        hdr.setStretchLastSection(False)
        for col in range(len(headers)):
            hdr.setSectionResizeMode(col, QHeaderView.Interactive)
            if widget.columnWidth(col) < 76:
                widget.setColumnWidth(col, 86)
    else:
        hdr.setStretchLastSection(True)
    return widget


def _evidence_source(data, selected=None):
    counts = data.get("counts", {})
    return selected if selected in counts else next((key for key, values in counts.items() if values), None)


def event_rows(data, selected=None):
    """Observed event counts and per-code ISI for one source."""
    from ..pipeline.intake import isi_summary

    selected = _evidence_source(data, selected)
    if selected is None:
        return []
    streams = data.get("streams", {}).get(selected, [])
    sample_rate = data.get("sample_rate")
    result = []
    for code, count in data["counts"][selected].items():
        timing = isi_summary([row for row in streams if str(row[0]) == str(code)], sample_rate) if sample_rate else {}
        result.append((code, count, timing.get("min_isi_ms"), timing.get("median_isi_ms")))
    return result


def coordinates_text(key):
    labels = {"valid": N_("坐标有效"), "partial": N_("部分导联有坐标"), "all_nan": N_("原始坐标均为 NaN"),
              "all_zero": N_("原始坐标全为零"), "coincident": N_("原始坐标重叠"), "missing": N_("无有效坐标")}
    return tr(labels.get(key, labels["missing"]))  # i18n: dynamic


def _duration(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"


class FilterPsdPreviewDialog(QDialog):
    """On-demand Stage-1 before/after filter + Welch PSD comparison dialog."""

    def __init__(self, raw_path: Path, config: dict, appearance, parent=None):
        super().__init__(parent)
        self.raw_path = raw_path
        self.config = config or {}
        self.appearance = appearance
        self.setWindowTitle(tr("滤波与 PSD 对比（按需计算 · 只读原档）"))
        self.resize(900, 620)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(QLabel(tr("高通 (Hz)")))
        self.hp = QDoubleSpinBox()
        self.hp.setRange(0.0, 20.0)
        self.hp.setDecimals(2)
        self.hp.setValue(float((config.get("filter") or {}).get("l_freq") or 0.1))
        bar.addWidget(self.hp)

        bar.addWidget(QLabel(tr("低通 (Hz)")))
        self.lp = QDoubleSpinBox()
        self.lp.setRange(0.0, 200.0)
        self.lp.setDecimals(1)
        self.lp.setValue(float((config.get("filter") or {}).get("h_freq") or 30.0))
        bar.addWidget(self.lp)

        bar.addWidget(QLabel(tr("工频陷波")))
        self.notch = QComboBox()
        self.notch.addItem(tr("关闭"), None)
        self.notch.addItem("50 Hz", 50.0)
        self.notch.addItem("60 Hz", 60.0)
        n_cfg = (config.get("notch") or [None])[0] if isinstance(config.get("notch"), (list, tuple)) else config.get("notch")
        idx_n = self.notch.findData(float(n_cfg)) if n_cfg else 0
        self.notch.setCurrentIndex(max(0, idx_n))
        bar.addWidget(self.notch)

        bar.addWidget(QLabel(tr("对比导联")))
        self.ch_combo = QComboBox()
        bar.addWidget(self.ch_combo)

        apply_btn = QPushButton(tr("重新计算对比"))
        apply_btn.setObjectName("primary")
        apply_btn.clicked.connect(self._recompute)
        bar.addWidget(apply_btn)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.canvas = FigureCanvas(Figure(figsize=(8.2, 4.8), layout="constrained"))
        lay.addWidget(self.canvas, 1)

        self._raw = None
        self._load_excerpt()
        self._recompute()

    def _load_excerpt(self):
        from ..io.registry import read_raw
        import mne

        with read_raw(self.raw_path, preload=False) as raw:
            dur = float(raw.times[-1] - raw.times[0]) if raw.n_times > 1 else 0.0
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")[:12]
            sec = raw.copy().crop(0.0, min(dur, 30.0)).pick(picks).load_data()
            self._raw = sec
            self.ch_combo.blockSignals(True)
            for name in sec.ch_names:
                self.ch_combo.addItem(name, name)
            pz = self.ch_combo.findText("Pz", Qt.MatchFixedString)
            self.ch_combo.setCurrentIndex(max(0, pz))
            self.ch_combo.blockSignals(False)
            self.ch_combo.currentIndexChanged.connect(self._recompute)

    def _recompute(self):
        if self._raw is None or not self.ch_combo.count():
            return
        from scipy.signal import welch

        ch = self.ch_combo.currentData() or self._raw.ch_names[0]
        raw_before = self._raw
        raw_after = raw_before.copy()
        l_freq = self.hp.value() or None
        h_freq = self.lp.value() or None
        sf = float(raw_before.info["sfreq"])
        if h_freq and h_freq >= sf / 2.0:
            h_freq = None
        if l_freq or h_freq:
            raw_after.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")
        notch_hz = self.notch.currentData()
        if notch_hz and notch_hz < sf / 2.0:
            raw_after.notch_filter(freqs=[notch_hz], verbose="ERROR")

        t = raw_before.times
        mask = t <= min(t[-1], 6.0)
        y_b = raw_before.get_data(picks=[ch])[0] * 1e6
        y_a = raw_after.get_data(picks=[ch])[0] * 1e6
        nperseg = min(len(y_b), max(32, int(round(4.0 * sf))))
        f_b, p_b = welch(y_b, fs=sf, nperseg=nperseg)
        f_a, p_a = welch(y_a, fs=sf, nperseg=nperseg)

        fig = self.canvas.figure
        fig.clear()
        ax_w, ax_p = fig.subplots(2, 1)
        ax_w.plot(t[mask], y_b[mask], "--", color=self.appearance.tokens["MUTED"], lw=0.9, label=tr("滤波前"))
        ax_w.plot(t[mask], y_a[mask], color=self.appearance.tokens["BLUE"], lw=1.1, label=tr("滤波后预览"))
        ax_w.set(xlabel=tr("时间 (s)"), ylabel="µV", title=tr("{ch} · 时域连续滤波前后对照", ch=ch))
        ax_w.legend(loc="upper right", fontsize=8, ncols=2)

        fmax = min(65.0, sf / 2.0)
        fm = f_b <= fmax
        ax_p.plot(f_b[fm], 10 * np.log10(np.maximum(p_b[fm], 1e-12)), "--", color=self.appearance.tokens["MUTED"], lw=1.0, label=tr("滤波前 PSD"))
        ax_p.plot(f_a[fm], 10 * np.log10(np.maximum(p_a[fm], 1e-12)), color=self.appearance.tokens["GOLD"], lw=1.2, label=tr("滤波后 PSD"))
        if notch_hz and notch_hz <= fmax:
            ax_p.axvline(notch_hz, color=self.appearance.tokens["RED"], linestyle=":", lw=1.0)
        ax_p.set(xlabel="Hz", ylabel="dB (µV²/Hz)", title=tr("功率谱密度 (PSD) 对照"))
        ax_p.legend(loc="upper right", fontsize=8, ncols=2)
        style_canvas(fig, self.appearance.tokens)
        self.canvas.draw_idle()


class IntakeCheckViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        self.data = json.loads(self.source.read_bytes())
        self.snapshot = self.store.snapshot(self.job_id) if self.job_id and self.store else {}
        self.record = next(iter((self.snapshot.get("input_manifest") or {}).get("records", [])), {})
        self.config = self.snapshot.get("config") or {}
        self.root = QVBoxLayout(self)
        self.plot = FigureCanvas(Figure(figsize=(8, 3), layout="constrained"))
        install().bind_refresh(self, self.refresh)
        self.refresh()

    def refresh(self):
        while self.root.count():
            widget = self.root.takeAt(0).widget()
            if widget is not self.plot:
                widget.deleteLater()
        self.root.addWidget(QLabel(tr("数据入场与体检")))
        state = coordinates_text(self.data.get("coord_status"))
        montage = (self.config.get("electrode_layout") or {}).get("montage")
        if montage:
            state += f" · {montage}"
        elif self.data.get("coord_status") != "valid":
            state += " · " + tr("示意图使用标准 10–20 布局")
        suffix = Path(self.record.get("path", "")).suffix.lstrip(".").upper() or "—"
        self.root.addWidget(QLabel(tr("格式 {format} · {rate} Hz · {duration} s · {coordinates}", format=suffix,
                                       rate=self.data.get("sample_rate", "—"), duration=_duration(self.data.get("duration_s")),
                                       coordinates=state)))
        configured = self.config.get("confirmed_intake") or {}
        drops = set(configured.get("drop", [])) | set(self.data.get("bids_bad_channels", []))
        channels = {item["name"]: item for item in self.data.get("channels", [])}
        groups = Counter("drop" if name in drops or row.get("drop_reason") else row.get("type", "misc")
                         for name, row in channels.items())
        eeg = groups.pop("eeg", 0)
        bad = groups.pop("drop", 0)
        self.root.addWidget(QLabel(tr("头皮 EEG {eeg} · 辅助通道 {aux} · 剔除或建议剔除 {bad}",
                                       eeg=eeg, aux=sum(groups.values()), bad=bad)))
        self.root.addWidget(self.plot, 1)
        events = event_rows(self.data, configured.get("source"))
        self._build_event_pool_and_mapping(events, configured)
        self._build_filter_preview_bar()
        stream = _evidence_source(self.data, configured.get("source"))
        gaps = self.data.get("isi", {}).get(stream, {}).get("large_gaps_s", [])
        if gaps:
            self.root.addWidget(QLabel(tr("长间隔（秒）：{gaps}", gaps=", ".join(_duration(gap["seconds"]) for gap in gaps[:8]))))
        figure = self.plot.figure
        figure.clear()
        scalp, bars = figure.subplots(1, 2)
        self._plot_shape(scalp, channels, drops, self.config.get("electrode_layout"))
        bars.barh(list(range(len(events))), [item[1] for item in events], color=self.appearance.tokens["BLUE"])
        shown = max(1, len(events) // 9 + 1)
        indices = range(0, len(events), shown)
        bars.set_yticks(list(indices), [str(events[index][0]) for index in indices])
        bars.set_title(tr("事件分布"))
        style_canvas(figure, self.appearance.tokens)
        self.plot.draw_idle()

    def _build_event_pool_and_mapping(self, events, configured):
        counts_map = {str(code): int(cnt) for code, cnt, *_ in events}
        pool_text = " · ".join(f"{code} ({cnt})" for code, cnt in counts_map.items()) if counts_map else tr("无外部事件标记（静息态等距分段模式）")
        self.pool_label = QLabel(tr("只读原始事件池（共 {n} 类）：{pool}", n=len(counts_map), pool=pool_text))
        self.pool_label.setWordWrap(True)
        self.root.addWidget(self.pool_label)

        self.mapping_summary = QLabel()
        self.mapping_summary.setWordWrap(True)
        self.root.addWidget(self.mapping_summary)

        conds = configured.get("conditions") or {}
        if not conds and events:
            conds = {str(code): [str(code)] for code, *_ in events[:6]}
        rows = []
        for idx, (cond_name, codes) in enumerate(conds.items(), 1):
            code_str = " ".join(str(c) for c in (codes if isinstance(codes, (list, tuple)) else [codes]))
            rows.append((chr(64 + idx) if idx <= 26 else f"C{idx}", str(cond_name), code_str))

        self.mapping_table = QTableWidget(len(rows), 5)
        self.mapping_table.setHorizontalHeaderLabels([
            tr("代号"), tr("分析条件"), tr("原始事件码（空格分隔，可跨条件复用）"), tr("命中试次"), ""
        ])
        self.mapping_table.verticalHeader().hide()
        self.mapping_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        hdr = self.mapping_table.horizontalHeader()
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self._filling_map = True
        try:
            for r, (alias, cname, cstr) in enumerate(rows):
                self.mapping_table.setItem(r, 0, QTableWidgetItem(alias))
                self.mapping_table.setItem(r, 1, QTableWidgetItem(cname))
                self.mapping_table.setItem(r, 2, QTableWidgetItem(cstr))
                hit_item = QTableWidgetItem("")
                hit_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.mapping_table.setItem(r, 3, hit_item)
                del_btn = QPushButton("✕")
                del_btn.setMaximumWidth(28)
                del_btn.clicked.connect(lambda _=False, row=r: self._remove_mapping_row(row))
                self.mapping_table.setCellWidget(r, 4, del_btn)
        finally:
            self._filling_map = False
        self.mapping_table.setMaximumHeight(165)
        self._counts_map = counts_map
        self.mapping_table.itemChanged.connect(lambda *_: self._recompute_mapping_hits())
        self._recompute_mapping_hits()
        self.root.addWidget(self.mapping_table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton(tr("＋ 新增条件映射行"))
        add_btn.setObjectName("soft")
        add_btn.clicked.connect(self._add_mapping_row)
        btn_row.addWidget(add_btn)
        btn_row.addStretch(1)
        host_w = QWidget()
        host_w.setLayout(btn_row)
        self.root.addWidget(host_w)

    def _add_mapping_row(self):
        r = self.mapping_table.rowCount()
        self._filling_map = True
        try:
            self.mapping_table.insertRow(r)
            alias = chr(65 + r) if r < 26 else f"C{r+1}"
            self.mapping_table.setItem(r, 0, QTableWidgetItem(alias))
            self.mapping_table.setItem(r, 1, QTableWidgetItem(tr("条件 {n}", n=r + 1)))
            self.mapping_table.setItem(r, 2, QTableWidgetItem(""))
            hit_item = QTableWidgetItem("0")
            hit_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.mapping_table.setItem(r, 3, hit_item)
            del_btn = QPushButton("✕")
            del_btn.setMaximumWidth(28)
            del_btn.clicked.connect(lambda _=False, rw=r: self._remove_mapping_row(rw))
            self.mapping_table.setCellWidget(r, 4, del_btn)
        finally:
            self._filling_map = False
        self._recompute_mapping_hits()

    def _remove_mapping_row(self, row: int):
        if 0 <= row < self.mapping_table.rowCount():
            self.mapping_table.removeRow(row)
            self._recompute_mapping_hits()

    def _recompute_mapping_hits(self):
        if getattr(self, "_filling_map", False) or not hasattr(self, "mapping_table"):
            return
        self._filling_map = True
        try:
            rows_codes = []
            code_to_rows: dict[str, list[str]] = {}
            for r in range(self.mapping_table.rowCount()):
                alias_item = self.mapping_table.item(r, 0)
                code_item = self.mapping_table.item(r, 2)
                alias = alias_item.text().strip() if alias_item else f"C{r+1}"
                tokens = [tok for tok in (code_item.text() if code_item else "").split() if tok]
                rows_codes.append(tokens)
                for tok in dict.fromkeys(tokens):
                    code_to_rows.setdefault(tok, []).append(alias)
            shared_total = sum(1 for owners in code_to_rows.values() if len(owners) > 1)
            for r, tokens in enumerate(rows_codes):
                hits = sum(self._counts_map.get(tok, 0) for tok in dict.fromkeys(tokens))
                shared = sorted({o for tok in tokens for o in code_to_rows.get(tok, []) if o != (self.mapping_table.item(r, 0).text().strip() if self.mapping_table.item(r, 0) else "")})
                txt = f"{hits}" + (tr(" · 复用 {s}", s=",".join(shared)) if shared else "")
                hit_item = self.mapping_table.item(r, 3)
                if hit_item:
                    hit_item.setText(txt)
            self.mapping_summary.setText(
                tr("多对多事件映射表 · {n} 条件 · 跨条件复用码 {shared} 个", n=len(rows_codes), shared=shared_total)
            )
        finally:
            self._filling_map = False

    def _build_filter_preview_bar(self):
        bar = QHBoxLayout()
        btn = QPushButton(tr("预览滤波与 PSD 对比…"))
        btn.setObjectName("soft")
        btn.clicked.connect(self.open_filter_preview_dialog)
        bar.addWidget(btn)
        bar.addStretch(1)
        host = QWidget()
        host.setLayout(bar)
        self.root.addWidget(host)

    def open_filter_preview_dialog(self):
        path = self.record.get("path")
        if (not path or not Path(path).is_file()) and self.store and self.job_id:
            active_raw = self.store.active_path(self.job_id, "raw")
            if active_raw:
                path = str(active_raw)
        if not path or not Path(path).is_file():
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, tr("滤波与 PSD 对比"), tr("当前对象缺少可读取的连续原始记录，无法绘制滤波对比。"))
            return
        dlg = FilterPsdPreviewDialog(Path(path), self.config, self.appearance, parent=self)
        dlg.exec()

    def _plot_shape(self, axis, channels, drops, layout):
        from matplotlib.patches import Circle
        import mne
        from ..intake.profiler import normalize_channel_name

        positions = {}
        path = self.record.get("path")
        if path and Path(path).exists():
            from ..io.registry import read_raw
            try:
                with read_raw(path, preload=False) as raw:
                    montage = raw.get_montage()
                    if montage and self.data.get("located_channels"):
                        positions = montage.get_positions()["ch_pos"]
            except (OSError, ValueError, RuntimeError, ImportError):
                pass
        if not positions:
            standard = mne.channels.make_standard_montage((layout or {}).get("montage", "standard_1020"))
            names = {name.casefold(): xy for name, xy in standard.get_positions()["ch_pos"].items()}
            positions = {name: names[key] for name in channels if (key := normalize_channel_name(name).casefold()) in names}
        scale = max((np.linalg.norm(xy[:2]) for xy in positions.values() if np.isfinite(xy).all()), default=1.) or 1.
        axis.add_patch(Circle((0, 0), 1.04, fill=False, color=self.appearance.tokens["MUTED"]))
        for name, xy in positions.items():
            if name not in channels or not np.isfinite(xy).all():
                continue
            row = channels[name]
            color = "RED" if name in drops or row.get("drop_reason") else "TEAL" if row.get("type") == "eeg" else "WAIT"
            axis.scatter(*(xy[:2] / scale), s=27, color=self.appearance.tokens[color])
            if len(positions) <= 45:
                axis.annotate(name, xy[:2] / scale, fontsize=6, xytext=(2, 2), textcoords="offset points")
        axis.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17), aspect="equal")
        axis.axis("off")


class EpochQcViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        self.data = json.loads(self.source.read_bytes())
        self.snapshot = self.store.snapshot(self.job_id) if self.job_id and self.store else {}
        self._saved_focus: tuple[str | None, str | None] = (None, None)
        self.root = QVBoxLayout(self)
        install().bind_refresh(self, self.refresh)
        self.refresh()

    def refresh(self):
        while self.root.count():
            w = self.root.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        if self.job_id and self.store:
            self.snapshot = self.store.snapshot(self.job_id)
        self.root.addWidget(QLabel(tr("分段与试次质控（概览账本）")))
        props = self.data
        if self._add_trial_evidence():
            self._add_epochs_button()
            return
        bad_trials = props.get("bad_trials", [])
        self.root.addWidget(QLabel(tr("建议排除 {trials} 个试次 · {channels} 个通道需核对",
                                       trials=len(bad_trials), channels=len(props.get("bad_channels", [])))))
        artifacts = self.snapshot.get("manifest", {}).get("artifacts", [])
        source = next((item for item in reversed(artifacts) if item["kind"] == "epochs"
                       and "n_anchor_events" in item.get("meta", {})), None)
        meta = source.get("meta", {}) if source else {}
        if meta:
            anchors = meta["n_anchor_events"]
            before = meta.get("excluded_before_epoching", 0)
            kept = meta["n_epochs"]
            plot = FigureCanvas(Figure(figsize=(6, 3), layout="constrained"))
            axis = plot.figure.subplots()
            axis.barh(range(3), [anchors + before, anchors, kept], color=self.appearance.tokens["TEAL"])
            axis.set_yticks(range(3), [tr("初始锚点"), tr("送入分段"), tr("保留试次")])
            axis.invert_yaxis()
            style_canvas(plot.figure, self.appearance.tokens)
            self.root.addWidget(plot, 1)
            self.root.addWidget(_table([tr("条件"), tr("保留试次")], list(meta.get("condition_counts", {}).items())), 1)
        self._add_epochs_button()
        if self.source.name == "ica_proposal.json":
            codes = ", ".join(f"IC{n:02d}" for n in props.get("remove", []))
            self.root.insertWidget(1, QLabel(tr("建议剔除成分：{components}", components=codes or "—")))

    def _add_epochs_button(self):
        if self.store and self.job_id and self.store.active_path(self.job_id, "epochs"):
            button = QPushButton(tr("打开试次波形"))
            button.clicked.connect(lambda: self.open_epochs())
            self.root.addWidget(button)

    def _add_trial_evidence(self):
        if not self.store or not self.job_id:
            return False
        from ..pipeline.trial_review import condition_retention

        manifest = self.store.load_manifest(self.job_id)
        candidates = [a for a in reversed(manifest.artifacts) if a.step == "epoch_quality"]
        work = self.store.job_dir(self.job_id) / "work"
        selected = next((a for a in candidates if (work / a.path).resolve() == self.source.resolve()), None)
        if not (selected or candidates):
            return False
        try:
            for artifact in [selected] if selected else candidates:
                evidence = condition_retention(self.store, self.job_id, artifact)
                if selected or evidence["follows_active_version"]:
                    break
            else:
                return False
        except (OSError, ValueError) as exc:
            self.root.addWidget(QLabel(str(exc)))
            return True
        active_id = self.store.active_id(self.job_id, "epochs") or "—"
        note = QLabel(
            tr(
                "当前版本（{aid}）· 保留 {kept} 段（按物理试次去重，共匹配 {matched} 段；同一试次可计入多个条件）",
                aid=active_id,
                kept=evidence["unique_kept"],
                matched=evidence["unique_matched"],
            )
        )
        note.setWordWrap(True)
        self.root.addWidget(note)
        if not evidence["follows_active_version"]:
            self.root.addWidget(QLabel(tr("注意：当前显示历史分段版本的证据，非最新激活分段")))
        headers = [tr("条件"), tr("原始标记"), tr("规则匹配"), tr("条件间共用"), tr("分段时剔除"),
                   tr("自动质控剔除"), tr("人工剔除"), tr("其他剔除"), tr("保留试次")]
        fields = ("raw_markers", "matched", "shared", "epoch_dropped", "automatic_dropped",
                  "manual_dropped", "other_dropped", "kept")
        summary = _table(headers, [[name, *(row[key] for key in fields)]
                                   for name, row in evidence["conditions"].items()])
        summary.setMinimumHeight(98)
        self._build_stage3_strategy_panel(summary)
        self.root.addWidget(summary, 1)
        details = QTreeWidget()
        details.setHeaderLabels([tr("原始采样点"), tr("分段索引"), tr("核查结果")])
        self.root.addWidget(details, 2)

        def show_details(row, *_):
            details.clear()
            item = summary.item(row, 0)
            if item is None:
                return
            name = item.text()
            self._saved_focus = (name, self._saved_focus[1])
            info = evidence["conditions"][name]
            for missed in info["unmatched"]:
                row_item = QTreeWidgetItem([str(missed["sample"]), "—",
                    tr("规则未匹配：{reason}（无对应分段，不能打开波形）", reason=missed["outcome"])])
                row_item.setData(0, Qt.UserRole, None)
                row_item.setData(0, Qt.UserRole + 1, name)
                row_item.setData(0, Qt.UserRole + 2, missed["outcome"])
                details.addTopLevelItem(row_item)
            for trial in evidence["trials"]:
                if name not in trial["conditions"]:
                    continue
                exclusion = trial["exclusion"]
                if exclusion:
                    reason = tr("已在版本 {artifact} 中剔除（无现行波形）", artifact=exclusion["artifact_id"])
                else:
                    reason = ", ".join(trial["drop_reasons"]) or tr("保留（双击打开试次波形）")
                row_item = QTreeWidgetItem([str(trial["sample"]), str(trial["trial_index"]), reason])
                row_item.setData(0, Qt.UserRole, trial["trial_index"] if trial["uid"] and not exclusion else None)
                row_item.setData(0, Qt.UserRole + 1, name)
                row_item.setData(0, Qt.UserRole + 2, reason)
                details.addTopLevelItem(row_item)

        def open_retained(item, _column):
            cond_name = item.data(0, Qt.UserRole + 1)
            self._saved_focus = (cond_name, item.text(0))
            trial_index = item.data(0, Qt.UserRole)
            if trial_index is None:
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.information(self, tr("分段与试次质控"), item.data(0, Qt.UserRole + 2) or tr("当前记录没有可打开的有效分段波形。"))
                return
            self.open_epochs(trial_index, condition_name=cond_name)

        details.itemDoubleClicked.connect(open_retained)
        summary.currentCellChanged.connect(show_details)
        saved_cond, saved_sample = self._saved_focus
        target_row = 0
        if saved_cond:
            for r in range(summary.rowCount()):
                if summary.item(r, 0) and summary.item(r, 0).text() == saved_cond:
                    target_row = r
                    break
        if summary.rowCount():
            summary.setCurrentCell(target_row, 0)
            show_details(target_row)
            if saved_sample:
                for i in range(details.topLevelItemCount()):
                    if details.topLevelItem(i).text(0) == saved_sample:
                        details.setCurrentItem(details.topLevelItem(i))
                        break
        return True

    def _build_stage3_strategy_panel(self, summary_table):
        bar_host = QWidget()
        bar = QHBoxLayout(bar_host)
        bar.setContentsMargins(0, 2, 0, 2)
        bar.setSpacing(6)
        bar.addWidget(QLabel(tr("阈值策略预览：")))
        self.qc_engine = QComboBox()
        # Only expose real AutoReject artifact option if a saved review proposal exists on active epochs
        manifest = self.store.load_manifest(self.job_id) if self.store and self.job_id else None
        active_ep = self.store.active_id(self.job_id, "epochs") if self.store and self.job_id else None
        has_ar = bool(manifest and active_ep and any(
            a.kind == "review" and a.step == "detect_epoch_artifacts" and not a.meta.get("superseded") and active_ep in (a.parents or [])
            for a in manifest.artifacts
        ))
        opts = []
        if has_ar:
            opts.append(("autoreject_artifact", N_("AutoReject 产物建议")))
        opts.extend([
            ("ptp150", N_("±150 µV 峰峰值阈值预览")),
            ("ptp100", N_("±100 µV 峰峰值阈值预览")),
            ("manual", N_("人工复核")),
        ])
        for key, lbl in opts:
            self.qc_engine.addItem(tr(lbl), key)  # i18n: dynamic
        bar.addWidget(self.qc_engine)

        bar.addWidget(QLabel(tr("试次聚合：")))
        self.agg_method = QComboBox()
        for key, lbl in (("mean", N_("算术平均 (Mean)")), ("kde", N_("KDE 稳健聚合")), ("trimmed_mean", N_("截尾均值")), ("median", N_("中位数"))):
            self.agg_method.addItem(tr(lbl), key)  # i18n: dynamic
        self.agg_method.setCurrentIndex(1)
        bar.addWidget(self.agg_method)

        self.stage3_ch = QComboBox()
        bar.addWidget(self.stage3_ch)

        self.stage3_status = QLabel()
        self.stage3_status.setObjectName("journalMeta")
        self.stage3_status.setWordWrap(True)
        bar.addWidget(self.stage3_status, 1)
        self.root.addWidget(bar_host)

        self.stage3_compare_canvas = FigureCanvas(Figure(figsize=(7.5, 2.0), layout="constrained"))
        self.stage3_compare_canvas.setMinimumHeight(145)
        self.root.addWidget(self.stage3_compare_canvas)

        self._stage3_epochs = None
        ep_path = self.store.active_path(self.job_id, "epochs") if self.store and self.job_id else None
        if ep_path and Path(ep_path).is_file():
            import mne
            try:
                ep = mne.read_epochs(ep_path, preload=True, verbose="ERROR")
                self._stage3_epochs = ep
                eeg = [ep.ch_names[i] for i in mne.pick_types(ep.info, eeg=True, exclude="bads")]
                for ch in eeg:
                    self.stage3_ch.addItem(ch, ch)
                pz = self.stage3_ch.findData("Pz")
                if pz < 0:
                    pz = next((i for i in range(self.stage3_ch.count()) if self.stage3_ch.itemData(i).upper() == "PZ"), 0)
                self.stage3_ch.setCurrentIndex(max(0, pz))
            except Exception:
                pass
        self.qc_engine.currentIndexChanged.connect(self._update_stage3_compare)
        self.agg_method.currentIndexChanged.connect(self._update_stage3_compare)
        self.stage3_ch.currentIndexChanged.connect(self._update_stage3_compare)
        self._update_stage3_compare()

    def _update_stage3_compare(self):
        if not hasattr(self, "stage3_compare_canvas"):
            return
        from .workbench_style import plot_epoch_agg_compare, preview_epoch_qc

        ep = getattr(self, "_stage3_epochs", None)
        if ep is None or not len(ep) or not self.stage3_ch.count():
            plot_epoch_agg_compare(
                self.stage3_compare_canvas.figure, None, "", "mean", "", self.appearance.tokens
            )
            self.stage3_compare_canvas.draw_idle()
            return

        engine = self.qc_engine.currentData() or "ptp150"
        method = self.agg_method.currentData() or "kde"
        ch = self.stage3_ch.currentData() or ep.ch_names[0]
        res = preview_epoch_qc(ep, engine, job_id=self.job_id, store=self.store)
        if res["zero_passed"]:
            msg = tr("{eng}：0/{total} 段通过（{flagged} 段待查），暂停绘制平均波",
                     eng=res["label"], total=res["total"], flagged=res["flagged"])
            self.stage3_status.setText(msg)
            plot_epoch_agg_compare(
                self.stage3_compare_canvas.figure,
                None,
                ch,
                method,
                self.agg_method.currentText(),
                self.appearance.tokens,
                empty_reason=tr("0/{total} 段通过当前阈值，已暂停绘制平均波；请调高阈值或打开试次波形核查", total=res["total"]),
            )
        else:
            kept_ep = ep[np.flatnonzero(res["keep_mask"])]
            self.stage3_status.setText(
                tr("{eng}：{passed} 段通过，{flagged} 段待查",
                   eng=res["label"], passed=res["passed"], flagged=res["flagged"])
            )
            plot_epoch_agg_compare(
                self.stage3_compare_canvas.figure,
                kept_ep,
                ch,
                method,
                self.agg_method.currentText(),
                self.appearance.tokens,
            )
        self.stage3_compare_canvas.draw_idle()

    def open_epochs(self, trial_index=None, condition_name=None):
        from .viewers import EpochsViewer, ViewerDialog
        path = self.store.active_path(self.job_id, "epochs")
        if path:
            before_id = self.store.active_id(self.job_id, "epochs")
            panel = EpochsViewer(path, job_id=self.job_id, store=self.store)
            if type(trial_index) is int:
                panel.focus_source_trial(trial_index, condition_name=condition_name)
            elif condition_name:
                idx = panel.condition.findData(condition_name)
                if idx >= 0:
                    panel.condition.setCurrentIndex(idx)
            dialog = ViewerDialog(panel, self)
            saved_new = dialog.exec() == QDialog.Accepted
            after_id = self.store.active_id(self.job_id, "epochs")
            if saved_new or after_id != before_id:
                self.refresh()


class DlTensorViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        folder = self.source if self.source.is_dir() else self.source.parent
        manifest = folder / "export_manifest.json"
        self.data = json.loads(manifest.read_bytes()) if manifest.exists() else {}
        self.x = np.load(folder / "X.npy", mmap_mode="r", allow_pickle=False)
        self.y = np.load(folder / "y.npy", mmap_mode="r", allow_pickle=False) if (folder / "y.npy").exists() else None
        if self.x.ndim != 3 or any(n < 1 for n in self.x.shape) or self.x.dtype.kind not in "fiu" or (self.y is not None and self.y.shape != (len(self.x),)):
            raise ValueError(tr("张量必须是非空的试次 × 通道 × 采样点数组，标签须逐试次匹配。"))
        self.subjects = np.load(folder / "subject_ids.npy", allow_pickle=False) if (folder / "subject_ids.npy").exists() else None
        self.root = QVBoxLayout(self)
        self.plot = FigureCanvas(Figure(figsize=(8, 3), layout="constrained"))
        self.trial = QSpinBox()
        self.trial.setRange(1, len(self.x))
        self.trial.valueChanged.connect(self.draw)
        install().bind_refresh(self, self.refresh)
        self.refresh()

    def fold_rows(self, include_intersection=False):
        if self.subjects is None or self.subjects.shape != (len(self.x),):
            return []
        result = []
        for fold, assignments in enumerate(self.data.get("folds", []), 1):
            train, test = (np.asarray(assignments.get(name, [])) for name in ("train", "test"))
            if any(indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0
                   or indices.min() < 0 or indices.max() >= len(self.x) for indices in (train, test)):
                result.append((fold, "—", "—", tr("索引有误")))
                continue
            one, two = (set(map(str, self.subjects[indices])) for indices in (train, test))
            status = tr("被试有重叠") if one & two else tr("被试零重叠")
            overlap = sorted(one & two)
            if overlap and include_intersection:
                status += " · " + ", ".join(overlap)
            result.append((fold, ", ".join(sorted(one)), ", ".join(sorted(two)), status))
        return result

    def refresh(self):
        while self.root.count():
            widget = self.root.takeAt(0).widget()
            if widget not in (self.plot, self.trial):
                widget.deleteLater()
        self.root.addWidget(QLabel(tr("DL 张量查验 · {trials} 试次 × {channels} 通道 × {samples} 点",
                                       trials=self.x.shape[0], channels=self.x.shape[1], samples=self.x.shape[2])))
        spec = self.data.get("spec", {})
        times = self.data.get("times_s", [])
        self.root.addWidget(QLabel(tr("采样率 {rate} Hz · 时间窗 {start} 至 {stop} s · {unit}",
                                       rate=spec.get("sfreq", "—"), start=_duration(times[0] if times else None),
                                       stop=_duration(times[-1] if times else None), unit=self.data.get("unit", "—"))))
        if self.y is not None:
            counts = " · ".join(f"{label}: {count}" for label, count in sorted(Counter(self.y.tolist()).items()))
            self.root.addWidget(QLabel(tr("标签分布：{counts}", counts=counts)))
        folds = self.fold_rows(include_intersection=True)
        if folds:
            self.root.addWidget(_table([tr("折"), tr("训练被试"), tr("验证被试"), tr("隔离核验")], folds), 1)
        else:
            reason = (tr("仅一位被试，可查验张量，无法按被试分折。") if spec.get("folds") == 0
                      else tr("缺少折分与被试信息，无法核验隔离。"))
            self.root.addWidget(QLabel(reason))
        self.trial.setPrefix(tr("试次") + " ")
        self.root.addWidget(self.trial)
        self.root.addWidget(self.plot, 1)
        self.draw()

    def draw(self):
        figure = self.plot.figure
        figure.clear()
        axis = figure.subplots()
        times = np.asarray(self.data.get("times_s", []))
        axis.set_xlabel(tr("时间 (ms)") if times.shape == (self.x.shape[2],) else tr("采样点序号"))
        if times.shape == (self.x.shape[2],):
            times = times * 1000.
        else:
            times = np.arange(self.x.shape[2])
        names = self.data.get("spec", {}).get("channels", [])
        values = np.asarray(self.x[self.trial.value() - 1, :12], dtype=float)
        spacing = max(float(np.nanmax(np.abs(values))) * 2, 1e-9)
        for index, series in enumerate(values):
            axis.plot(times, series + index * spacing, linewidth=.8)
        axis.set_yticks(np.arange(len(values)) * spacing, names[:len(values)] if len(names) >= len(values)
                        else list(map(str, range(1, len(values) + 1))))
        style_canvas(figure, self.appearance.tokens)
        self.plot.draw_idle()


class JsonEvidenceViewer(ViewerPanel):
    def __init__(self, source, inspection=None, **kwargs):
        super().__init__(source, **kwargs)
        if self.source.stat().st_size > 1024 * 1024:
            raise ValueError(tr("结构化预览只读取不超过 1 MiB 的文件。"))
        tree = QTreeWidget()
        install().bind_headers(tree, ("参数", "值"))
        tree.setColumnWidth(0, 220)
        QVBoxLayout(self).addWidget(tree)

        def add(parent, label, value):
            rows = value.items() if isinstance(value, dict) else enumerate(value, 1) if isinstance(value, list) else None
            item = QTreeWidgetItem(parent, [str(label), "" if rows is not None else str(value)])
            if rows is not None:
                for index, (key, child) in enumerate(rows):
                    if index >= 250:
                        break
                    add(item, key, child)

        content = json.loads(self.source.read_bytes())
        if isinstance(content, dict):
            for key, value in content.items():
                add(tree, key, value)
