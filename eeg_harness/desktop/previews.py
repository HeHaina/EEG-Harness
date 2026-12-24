# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read-only asynchronous artifact previews; no processing or source writes."""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QLabel, QPlainTextEdit, QPushButton,
    QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.file_inspector import inspect_file
from ..i18n import N_, get_lang, tr
from .i18n_qt import install as install_i18n
from .image_utils import read_image


@dataclass
class PreviewData:
    kind: str = ""
    summary: str = ""
    image: QImage | None = None
    text: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    error: str = ""
    series: tuple | None = None  # (channel, seconds, microvolts) for a real EEG trace


def _wave_image(values, times, names, title, lang=None) -> QImage:
    """Draw an explicitly labelled excerpt, independently scaled per channel."""
    image = QImage(1200, 640, QImage.Format_ARGB32_Premultiplied)
    image.fill(QColor("#F0ECE3"))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor("#1C2644"))
        font = painter.font(); font.setPixelSize(22); painter.setFont(font)
        painter.drawText(24, 34, title)
        font.setPixelSize(16); painter.setFont(font)
        left, right, top, bottom = 110, 1175, 65, 570
        for i in range(6):
            x = left + (right - left) * i / 5
            painter.setPen(QPen(QColor("#D8D1C2"), 1))
            painter.drawLine(int(x), top, int(x), bottom)
            painter.setPen(QColor("#5A6270"))
            t = times[0] + (times[-1] - times[0]) * i / 5
            painter.drawText(int(x) - 25, bottom + 27, f"{t:.2f}")
        height = (bottom - top) / max(1, len(values))
        xcoords = np.linspace(left, right, len(times))
        for row, (name, data) in enumerate(zip(names, values)):
            center = top + (row + .5) * height
            data = np.nan_to_num(np.asarray(data, dtype=float), nan=0., posinf=0., neginf=0.)
            data = data - np.median(data)
            level = max(float(np.percentile(np.abs(data), 99)), np.finfo(float).eps)
            ycoords = center - np.clip(data / level, -1.2, 1.2) * height * .32
            painter.setPen(QColor("#1C2644"))
            painter.drawText(8, int(center) + 5, str(name)[:13])
            path = QPainterPath(); path.moveTo(float(xcoords[0]), float(ycoords[0]))
            for x, y in zip(xcoords[1:], ycoords[1:]):
                path.lineTo(float(x), float(y))
            painter.setPen(QPen(QColor("#1C2644"), 1.3)); painter.drawPath(path)
        painter.setPen(QColor("#5A6270"))
        painter.drawText(24, 625, tr("时间 (s) · 预览片段 · 通道独立缩放", lang=lang))
    finally:
        painter.end()
    return image


def _summarize_json_preview(path: Path, kind: str, info, lang=None) -> str:
    payload: dict = {}
    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
        loaded = json.loads(raw_text)
        if isinstance(loaded, dict):
            payload = loaded
    except Exception:
        payload = {}
    lines: list[str] = []
    if kind == "intake_check":
        src = next(iter(payload.get("sources") or []), None)
        ch_count = payload.get("n_channels") or (src.get("n_channels") if isinstance(src, dict) else None)
        sfreq = payload.get("sfreq") or (src.get("sfreq") if isinstance(src, dict) else None)
        dur = payload.get("duration_s") or (src.get("duration_s") if isinstance(src, dict) else None)
        if ch_count or sfreq or dur:
            lines.append(tr(
                "通道：{channels} · 采样率：{rate} Hz · 时长：{duration} s",
                channels=ch_count or "—", rate=f"{sfreq:g}" if isinstance(sfreq, (int, float)) else "—",
                duration=f"{dur:.2f}" if isinstance(dur, (int, float)) else "—", lang=lang,
            ))
        coord = payload.get("coord_status") or (src.get("coord_status") if isinstance(src, dict) else "")
        if coord:
            lines.append(tr("电极坐标状态：{coord}", coord=coord, lang=lang))
        ev_map = payload.get("events") or (src.get("event_counts") if isinstance(src, dict) else None)
        if isinstance(ev_map, dict) and ev_map:
            top = ", ".join(f"{k}:{v}" for k, v in list(ev_map.items())[:8])
            lines.append(tr("事件计数（前 8 项）：{events}", events=top, lang=lang))
        sq = payload.get("signal_quality") or (src.get("signal_quality") if isinstance(src, dict) else {})
        if isinstance(sq, dict) and sq.get("alerts"):
            lines.append(tr("质检告警：{alerts}", alerts="；".join(map(str, sq["alerts"][:4])), lang=lang))
    elif kind == "ica_evidence":
        comp_list = payload.get("components") or []
        rem = payload.get("remove") or []
        lines.append(tr(
            "独立成分总数：{total} · 建议剔除：{removed} · 检测器：{detector}",
            total=payload.get("n_components") or len(comp_list) or "—",
            removed=", ".join(f"IC{c}" for c in rem) if rem else tr("无", lang=lang),
            detector=payload.get("detector") or payload.get("method") or "—", lang=lang,
        ))
    elif kind == "epoch_qc":
        bad = payload.get("bad_epochs") or payload.get("reject") or []
        total = payload.get("n_epochs") or payload.get("total_epochs")
        lines.append(tr(
            "总试次：{total} · 建议剔除试次：{bad} · 保留率：{kept}",
            total=total if total is not None else "—",
            bad=len(bad),
            kept=f"{((total - len(bad)) / total * 100):.1f}%" if isinstance(total, int) and total > 0 else "—",
            lang=lang,
        ))
    elif kind == "dl_tensor":
        shape = payload.get("shape") or payload.get("x_shape")
        axes = payload.get("axes")
        lines.append(tr(
            "张量维度：{shape} · 轴定义：{axes}",
            shape=shape or "—", axes=" / ".join(map(str, axes)) if isinstance(axes, list) else (axes or "—"),
            lang=lang,
        ))
    elif kind == "feature":
        lines.append(tr(
            "分析类型：{ftype} · 通道：{channels} · 指标数：{metrics}",
            ftype=payload.get("feature_kind") or payload.get("kind") or path.stem,
            channels=len(payload.get("ch_names") or []) or payload.get("n_channels") or "—",
            metrics=len(payload.get("metrics") or payload.get("values") or {}) or "—",
            lang=lang,
        ))
    if not lines and info.metadata:
        lines.append(json.dumps(info.metadata, ensure_ascii=False, indent=2)[:800])
    if not lines and payload:
        preview_keys = ", ".join(list(payload.keys())[:10])
        lines.append(tr("包含字段：{keys}", keys=preview_keys, lang=lang))
    lines.append(tr("可双击列表项或点击上方「打开文件 / 完整查看器」交互审阅。", lang=lang))
    return "\n".join(lines)


def load_preview(source: str | Path, lang=None) -> PreviewData:
    """Worker-side bounded reads. Inspection, rather than suffix, resolves FIF."""
    path = Path(source)
    try:
        info = inspect_file(path)
        if not info.readable:
            return PreviewData(error=info.reason)
        kind = info.object_type
        summaries = {"intake_check": N_("数据入场与体检"), "epoch_qc": N_("分段与试次质控"),
                     "ica_evidence": N_("ICA 分解"), "dl_tensor": N_("DL 张量查验"),
                     "feature": N_("四维分析产物")}
        if kind in summaries:
            return PreviewData(kind, tr(summaries[kind], lang=lang), text=_summarize_json_preview(path, kind, info, lang=lang))  # i18n: dynamic
        if kind == "figure":
            return PreviewData(kind, path.name, read_image(path, QSize(1600, 1000)))
        if kind in {"raw", "epochs", "evoked"}:
            import mne

            if kind == "raw":
                raw = mne.io.read_raw(path, preload=False, verbose="ERROR")
                try:
                    picks = list(range(min(8, len(raw.ch_names))))
                    stop = min(raw.n_times, max(1, int(raw.info["sfreq"] * 10)))
                    values, times = raw.get_data(picks=picks, start=0, stop=stop, return_times=True)
                    names = [raw.ch_names[i] for i in picks]
                    summary = tr("Raw · {channels} 通道 · {rate} Hz · {duration} s\n前 {seconds} s，前 {shown} 通道", channels=len(raw.ch_names), rate=f"{raw.info['sfreq']:g}", duration=f"{raw.n_times / raw.info['sfreq']:.2f}", seconds=f"{stop / raw.info['sfreq']:.2f}", shown=len(picks), lang=lang)
                finally:
                    raw.close()
            elif kind == "epochs":
                epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
                if len(epochs) == 0:
                    return PreviewData(kind, tr("Epochs · 0 个试次", lang=lang), text=tr("没有可显示的试次", lang=lang))
                picks = list(range(min(8, len(epochs.ch_names))))
                values = epochs[:1].get_data(picks=picks, copy=True, verbose="ERROR")[0]
                times = epochs.times
                names = [epochs.ch_names[i] for i in picks]
                summary = tr("Epochs · {trials} 个试次 · {channels} 通道\n第 1 个试次 · 条件：{conditions}", trials=len(epochs), channels=len(epochs.ch_names), conditions=" / ".join(epochs.event_id), lang=lang)
            else:
                evokeds = mne.read_evokeds(path, verbose="ERROR")
                evoked = evokeds[0]
                values, times, names = evoked.data[:8], evoked.times, evoked.ch_names[:8]
                summary = tr("Evoked · {conditions} 个条件 · {channels} 通道\n条件：{condition} · n={count}", conditions=len(evokeds), channels=len(evoked.ch_names), condition=evoked.comment or "1", count=evoked.nave, lang=lang)
            stride = max(1, int(np.ceil(len(times) / 1800)))
            image = _wave_image(values[:, ::stride], times[::stride], names, f"{kind.upper()} · {path.name}", lang=lang)
            data=PreviewData(kind, summary + "\n" + tr("只读预览；各通道独立缩放，完整操作请打开交互查看器。", lang=lang), image)
            if kind in {"evoked","epochs"}:
                obj=evoked if kind=="evoked" else epochs
                eeg=[i for i in mne.pick_types(obj.info,eeg=True,exclude="bads")]
                if eeg:
                    pick=next((i for i in eeg if obj.ch_names[i].upper()=="PZ"),eeg[0])
                    trace=(obj.data[pick] if kind=="evoked" else obj[:1].get_data(picks=[pick])[0,0])
                    data.series=(obj.ch_names[pick],times[::stride],trace[::stride]*1e6)
            return data
        if kind == "metrics":
            import pandas as pd

            if path.suffix.lower() in {".xlsx", ".xls"}:
                frame = pd.read_excel(path, nrows=50)
            else:
                frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", nrows=50)
            return PreviewData(kind, tr("表格 · {count} 行 · 预览前 50 行", count=info.metadata.get("n_rows", len(frame)), lang=lang),
                               columns=list(map(str, frame.columns)),
                               rows=[["" if pd.isna(v) else str(v) for v in row]
                                     for row in frame.itertuples(index=False, name=None)])
        if kind == "text":
            with path.open(encoding="utf-8-sig", errors="replace") as stream:
                text = stream.read(128 * 1024)
            if path.suffix.lower() == ".json":
                try:
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                except ValueError:
                    pass
            return PreviewData(kind, tr("文本预览（最多 128 KB）", lang=lang), text=text)
        if kind == "report" and path.suffix.lower() == ".docx":
            from docx import Document

            doc = Document(path)
            text = "\n\n".join(p.text for p in doc.paragraphs[:200] if p.text.strip())
            return PreviewData(kind, tr("报告正文摘录；完整排版请打开文件", lang=lang), text=text)
        return PreviewData(kind, f"{kind} · {path.name}",
                           text=json.dumps(info.metadata, ensure_ascii=False, indent=2)
                           + "\n\n" + tr("请打开完整查看器。", lang=lang))
    except Exception as exc:
        return PreviewData(error=tr("预览失败：{kind}: {error}", kind=type(exc).__name__, error=exc, lang=lang))


class _WorkerSignals(QObject):
    done = Signal(object, object)


class _PreviewWorker(QRunnable):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.signals = _WorkerSignals()

    def run(self):
        self.signals.done.emit(self.key, load_preview(self.key[0], lang=self.key[3]))


class PreviewService(QObject):
    ready = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self); self.pool.setMaxThreadCount(2)
        self.cache = OrderedDict()
        self.pending = {}

    @staticmethod
    def key(source):
        path = Path(source).resolve()
        try:
            stat = path.stat()
            return str(path), stat.st_mtime_ns, stat.st_size, get_lang()
        except OSError:
            return str(path), None, None, get_lang()

    def request(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            data = self.cache[key]
            QTimer.singleShot(0, lambda: self.ready.emit(key, data))
        elif key not in self.pending:
            worker = _PreviewWorker(key)
            self.pending[key] = worker
            worker.signals.done.connect(self._finished)
            self.pool.start(worker)

    @Slot(object, object)
    def _finished(self, key, data):
        self.pending.pop(key, None)
        # Retry failures on later requests (e.g. a file still being written).
        if not data.error:
            self.cache[key] = data
            while len(self.cache) > 24:
                self.cache.popitem(last=False)
        self.ready.emit(key, data)


def preview_service() -> PreviewService:
    app = QApplication.instance()
    if not hasattr(app, "eeg_previews"):
        app.eeg_previews = PreviewService(app)
        app.aboutToQuit.connect(app.eeg_previews.pool.waitForDone)
    return app.eeg_previews


class FitImage(QLabel):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original = QImage()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def set_image(self, image):
        self.original = image
        self._fit()

    def _fit(self):
        if not self.original.isNull():
            size = self.size() * self.devicePixelRatioF()
            pix = QPixmap.fromImage(self.original).scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pix.setDevicePixelRatio(self.devicePixelRatioF())
            self.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class PreviewThumbnail(FitImage):
    def __init__(self, source, fallback="", parent=None):
        super().__init__(parent)
        self.setFixedSize(140, 86)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setProperty("appearanceFixedSize", [140, 86])
        self.setText(tr("加载预览…"))
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("单击预览"))
        self.fallback = fallback
        service = preview_service()
        self.key = service.key(source)
        service.ready.connect(self._loaded)
        service.request(self.key)
        install_i18n().bind_refresh(self, self._retranslate)

    def _retranslate(self):
        service = preview_service()
        self.key = service.key(self.key[0])
        self.setText(tr("加载预览…"))
        self.setToolTip(tr("单击预览"))
        service.request(self.key)

    @Slot(object, object)
    def _loaded(self, key, data):
        if key != self.key:
            return
        if data.image is not None:
            self.set_image(data.image)
        else:
            self.setText(tr("预览不可用") if data.error else self.fallback)
        self.setToolTip(data.error or data.summary or tr("单击预览"))


class ArtifactPreview(QWidget):
    """Single selection displays a read-only image/waveform/table/text in place."""
    open_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.key = None
        self.data = None
        root = QVBoxLayout(self); root.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.message = QLabel(tr("单击产物即可预览")); self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignCenter)
        self.image = FitImage()
        self.text = QPlainTextEdit(); self.text.setReadOnly(True)
        self.table = QTableWidget(); self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for widget in (self.message, self.image, self.text, self.table):
            self.stack.addWidget(widget)
        root.addWidget(self.stack, 1)
        self.summary = QLabel(); self.summary.setWordWrap(True)
        self.summary.setObjectName("hint")
        root.addWidget(self.summary)
        self.open_button = QPushButton()
        install_i18n().bind_text(self.open_button, "打开完整查看器")
        self.open_button.clicked.connect(lambda: self.open_requested.emit(self.key[0]) if self.key else None)
        self.open_button.hide(); root.addWidget(self.open_button)
        self.setMinimumWidth(0)
        preview_service().ready.connect(self._loaded)
        install_i18n().bind_refresh(self, self._retranslate)

    def _retranslate(self):
        if self.key:
            self.set_source(self.key[0])
        else:
            self.message.setText(tr("单击产物即可预览"))

    def clear(self):
        self.key = None; self.data = None
        self.image.original = QImage(); self.image.clear()
        self.message.setText(tr("单击产物即可预览"))
        self.stack.setCurrentWidget(self.message)
        self.summary.clear(); self.open_button.hide()

    def set_source(self, source):
        service = preview_service()
        key = service.key(source)
        if key == self.key and self.data is not None and not self.data.error:
            return
        self.clear(); self.key = key
        self.message.setText(tr("正在加载预览…"))
        service.request(key)

    @Slot(object, object)
    def _loaded(self, key, data):
        if key != self.key:
            return  # A slower previous selection must never replace the current one.
        self.data = data
        self.summary.setText(data.summary)
        self.open_button.setVisible(not bool(data.error))
        if data.error:
            self.message.setText(data.error); self.stack.setCurrentWidget(self.message)
        elif data.image is not None:
            self.image.set_image(data.image); self.stack.setCurrentWidget(self.image)
        elif data.columns:
            self.table.clear(); self.table.setColumnCount(len(data.columns))
            self.table.setHorizontalHeaderLabels(data.columns); self.table.setRowCount(len(data.rows))
            for r, row in enumerate(data.rows):
                for c, value in enumerate(row):
                    self.table.setItem(r, c, QTableWidgetItem(value))
            self.stack.setCurrentWidget(self.table)
        else:
            self.text.setPlainText(data.text or data.summary); self.stack.setCurrentWidget(self.text)
