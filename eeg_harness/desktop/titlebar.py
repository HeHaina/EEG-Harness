# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Custom frameless window title bar with vector line icons and native Windows edge resize."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import html
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Callable
import zlib

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QDialog, QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QPushButton,
    QTextBrowser, QVBoxLayout, QWidget,
)

from ..i18n import N_, tr
from .i18n_qt import install as install_i18n

_MAXIMIZE = N_("最大化")
_RESTORE = N_("还原")


def _win_icon(kind: str, color: str) -> QIcon:
    bodies = {
        "min": '<line x1="3.5" y1="8.5" x2="12.5" y2="8.5"/>',
        "max": '<rect x="3.5" y="3.5" width="9" height="9" rx="1.4"/>',
        "restore": (
            '<rect x="3" y="5" width="7.5" height="7.5" rx="1.2"/>'
            '<path d="M5.5 5V3.8A1.2 1.2 0 0 1 6.7 2.6h5.5a1.2 1.2 0 0 1 1.2 1.2v5.5a1.2 1.2 0 0 1-1.2 1.2H11"/>'
        ),
        "close": '<path d="M4 4l8 8M12 4l-8 8"/>',
    }
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" '
        f'stroke="{color}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.35">'
        f'{bodies[kind]}</svg>'
    )
    pix = QPixmap()
    pix.loadFromData(svg.encode(), "SVG")
    return QIcon(pix)


class _CloseButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._normal_icon = QIcon()
        self._hover_icon = _win_icon("close", "#FFFFFF")

    def set_theme_color(self, color: str) -> None:
        self._normal_icon = _win_icon("close", color)
        self.setIcon(self._hover_icon if self.underMouse() else self._normal_icon)

    def enterEvent(self, event):
        self.setIcon(self._hover_icon)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.setIcon(self._normal_icon)
        super().leaveEvent(event)


class _TapCounter:
    """Sliding time-window tap counter for unobtrusive read-only gestures."""

    def __init__(
        self,
        required: int = 7,
        window_sec: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._required = max(1, int(required))
        self._window_sec = float(window_sec)
        self._clock = clock
        self._taps: list[float] = []

    def record(self) -> bool:
        now = float(self._clock())
        self._taps = [t for t in self._taps if (now - t) <= self._window_sec]
        self._taps.append(now)
        if len(self._taps) >= self._required:
            self._taps.clear()
            return True
        return False

    def reset(self) -> None:
        self._taps.clear()


class _TraceDot(QLabel):
    """Unobtrusive title-bar dot that absorbs left-clicks for a local sequence."""

    def __init__(self, text: str, on_tap: Callable[[], None], parent: QWidget | None = None):
        super().__init__(text, parent)
        self._on_tap = on_tap

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_tap()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_tap()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


def _read_subrecord() -> str | None:
    """Read optional archival text embedded in the bundled KDE reference array."""
    path = Path(__file__).resolve().parents[1] / "resources" / "erp_core_p3" / "group-kde.npz"
    if not path.is_file():
        return None
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            if "waves_uv" not in data.files:
                return None
            waves = np.ascontiguousarray(data["waves_uv"], dtype=np.float64)
        u = waves.ravel().view(np.uint64)
        if u.size < 48:
            return None
        hdr = np.packbits((u[:48] & np.uint64(1)).astype(np.uint8)).tobytes()
        if hdr[:4] != b"TAL0":
            return None
        length = struct.unpack(">H", hdr[4:6])[0]
        end = 48 + length * 8
        if length <= 0 or end > u.size:
            return None
        raw = np.packbits((u[48:end] & np.uint64(1)).astype(np.uint8)).tobytes()
        return zlib.decompress(raw).decode("utf-8")
    except Exception:
        return None


def _sheet_palette(tokens: dict[str, str] | None) -> dict[str, str]:
    t = tokens or {}
    is_dark = t.get("MODE") != "light"
    if is_dark:
        accent = t.get("ACCENT") or "#DDA15E"
        return {
            "dark": "1",
            "card_bg": "#151618",
            "header_bg": "#181A1D",
            "border": "#2C2E33",
            "divider": "#26282C",
            "body": "#E4E0D8",
            "lead": "#F4F0E8",
            "muted": "#8B8E94",
            "accent": accent,
            "pill_bg": "#1D2024",
            "pill_border": "#33373E",
            "btn_bg": "#23252A",
            "btn_hover": "#2E3138",
            "scroll": "#34373E",
            "scope_bg": "#0D1116",
            "scope_border": "#252B33",
            "scope_grid_minor": "#151D26",
            "scope_grid_major": "#212D3A",
            "scope_trace": "#5EEAD4" if accent.upper() in ("#2F6F6D", "#3B8C88") else accent,
            "scope_ref": "#3E5266",
            "scope_text": "#6B7C8E",
            "close_fg": "#A8ABB2",
        }
    accent = t.get("ACCENT") or "#2F6F6D"
    return {
        "dark": "0",
        "card_bg": "#FBF9F5",
        "header_bg": "#F5F1EA",
        "border": "#DCD5C9",
        "divider": "#E5DFD5",
        "body": "#322F2A",
        "lead": "#1D1B18",
        "muted": "#7C766C",
        "accent": accent,
        "pill_bg": "#F1ECE3",
        "pill_border": "#D7CFC2",
        "btn_bg": "#EFEAE1",
        "btn_hover": "#E5DED2",
        "scroll": "#CFC7B9",
        "scope_bg": "#12181E",
        "scope_border": "#26303A",
        "scope_grid_minor": "#1A232C",
        "scope_grid_major": "#263442",
        "scope_trace": "#68D3C8" if accent.upper() in ("#2F6F6D", "#2B6CB0") else accent,
        "scope_ref": "#3E5266",
        "scope_text": "#798B9E",
        "close_fg": "#5E5950",
    }


def _format_sheet_html(text: str, pal: dict[str, str]) -> str:
    """Format archival plain text into editorial HTML without embedding literal text."""
    parts: list[str] = []
    blocks = [b.rstrip() for b in text.replace("\r\n", "\n").strip().split("\n\n") if b.strip()]
    first_para = True
    for block in blocks:
        stripped = block.strip()
        if stripped == "---":
            parts.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin-top:16px;margin-bottom:18px;">'
                f'<tr><td width="40%"></td>'
                f'<td width="20%" style="border-top:1px solid {pal["accent"]};font-size:1px;">&nbsp;</td>'
                f'<td width="40%"></td></tr></table>'
            )
            continue
        if block.startswith("    ") and len(stripped.split()) == 1:
            escaped = html.escape(stripped)
            parts.append(
                f'<table align="center" cellspacing="0" cellpadding="0" '
                f'style="margin-top:14px;margin-bottom:16px;">'
                f'<tr><td bgcolor="{pal["pill_bg"]}" '
                f'style="border:1px solid {pal["pill_border"]};padding:8px 18px;'
                f'font-family:Consolas,\'Cascadia Mono\',monospace;font-size:12px;'
                f'letter-spacing:1.2px;color:{pal["accent"]};">'
                f'{escaped}</td></tr></table>'
            )
            continue
        if stripped.startswith("\u2014 "):
            escaped = html.escape(stripped)
            parts.append(
                f'<p style="margin-top:16px;margin-bottom:6px;text-align:right;'
                f'font-style:italic;font-size:14px;color:{pal["muted"]};'
                f'letter-spacing:0.4px;">{escaped}</p>'
            )
            continue
        escaped = html.escape(stripped).replace("\n", "<br/>")
        color = pal["lead"] if first_para else pal["body"]
        weight = "600" if first_para else "normal"
        size = "15px" if first_para else "14px"
        parts.append(
            f'<p style="margin-top:0px;margin-bottom:13px;color:{color};'
            f'font-weight:{weight};font-size:{size};line-height:178%;">{escaped}</p>'
        )
        first_para = False
    return (
        '<html><body style="font-family:Georgia,Cambria,\'Times New Roman\',\'Segoe UI\',serif;'
        f'margin:0px;padding:0px;">{"".join(parts)}</body></html>'
    )


class _ScopeStrip(QWidget):
    """Animated EEG oscilloscope strip with phosphor persistence and calibration pulse."""

    def __init__(self, pal: dict[str, str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = pal
        self._sweep = 0.68
        self._elapsed = 2.31
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self.setFixedHeight(132)
        self.setMinimumWidth(520)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)

    def _tick(self) -> None:
        dt = 0.033
        self._elapsed += dt
        self._sweep = (self._sweep + dt / 3.4) % 1.0
        self.update()

    def _sample(self, u: float, phase: float) -> float:
        t_sec = u * 0.85
        alpha = 0.14 * math.sin(2.0 * math.pi * 10.0 * t_sec + phase * 0.8)
        drift = 0.05 * math.sin(2.0 * math.pi * 1.5 * t_sec + phase * 0.25)
        ripple = 0.035 * math.sin(2.0 * math.pi * 21.0 * t_sec - phase * 1.2)
        n200 = -0.34 * math.exp(-((u - 0.24) / 0.038) ** 2)
        p300 = 0.94 * math.exp(-((u - 0.37) / 0.064) ** 2)
        rebound = -0.15 * math.exp(-((u - 0.54) / 0.08) ** 2)
        return alpha + drift + ripple + n200 + p300 + rebound

    def _draw_glow_path(self, painter: QPainter, path: QPainterPath, base_color: QColor) -> None:
        for width, alpha in ((6.5, 28), (3.2, 78), (1.65, 245)):
            c = QColor(base_color)
            c.setAlpha(alpha)
            pen = QPen(c, width)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

        painter.setPen(QPen(QColor(self._pal["scope_border"]), 1.0))
        painter.setBrush(QColor(self._pal["scope_bg"]))
        painter.drawRoundedRect(rect, 8.0, 8.0)

        left = 14.0
        right = rect.width() - 14.0
        top = 24.0
        bottom = rect.height() - 22.0
        cal_w = 34.0
        trace_left = left + cal_w + 10.0
        trace_w = max(10.0, right - trace_left)
        mid_y = top + (bottom - top) * 0.56
        amp = max(12.0, (bottom - top) * 0.38)

        # Minor & major oscilloscope grid
        painter.setPen(QPen(QColor(self._pal["scope_grid_minor"]), 1.0))
        for i in range(1, 20):
            gx = trace_left + trace_w * (i / 20.0)
            painter.drawLine(QPointF(gx, top), QPointF(gx, bottom))
        for row in (0.2, 0.4, 0.72, 0.9):
            gy = top + (bottom - top) * row
            painter.drawLine(QPointF(left, gy), QPointF(right, gy))

        painter.setPen(QPen(QColor(self._pal["scope_grid_major"]), 1.0))
        painter.drawLine(QPointF(left, mid_y), QPointF(right, mid_y))
        for i in range(0, 6):
            gx = trace_left + trace_w * (i / 5.0)
            painter.drawLine(QPointF(gx, top), QPointF(gx, bottom))

        # 10 uV calibration square pulse on the left
        cal_path = QPainterPath()
        cal_h = amp * 0.55
        cal_path.moveTo(left, mid_y)
        cal_path.lineTo(left + 7.0, mid_y)
        cal_path.lineTo(left + 7.0, mid_y - cal_h)
        cal_path.lineTo(left + cal_w - 7.0, mid_y - cal_h)
        cal_path.lineTo(left + cal_w - 7.0, mid_y)
        cal_path.lineTo(left + cal_w, mid_y)
        cal_color = QColor(self._pal["scope_trace"])
        cal_color.setAlpha(155)
        painter.setPen(QPen(cal_color, 1.25))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(cal_path)

        # Subtle secondary harmonic reference wave
        ref_path = QPainterPath()
        samples = 220
        for i in range(samples + 1):
            u = i / samples
            y = mid_y - (0.09 * math.sin(2.0 * math.pi * 6.0 * u + self._elapsed * 0.45)) * amp
            x = trace_left + u * trace_w
            if i == 0:
                ref_path.moveTo(x, y)
            else:
                ref_path.lineTo(x, y)
        ref_color = QColor(self._pal["scope_ref"])
        ref_color.setAlpha(110)
        painter.setPen(QPen(ref_color, 1.0))
        painter.drawPath(ref_path)

        # Primary sweeping phosphor trace with erase gap ahead of scan head
        trace_color = QColor(self._pal["scope_trace"])
        gap = 0.058
        sweep = self._sweep
        current_path: QPainterPath | None = None
        head_pt: QPointF | None = None
        phase = self._elapsed * 0.9

        for i in range(samples + 1):
            u = i / samples
            dist_ahead = (u - sweep) % 1.0
            if 0.0 < dist_ahead < gap:
                if current_path is not None:
                    self._draw_glow_path(painter, current_path, trace_color)
                    current_path = None
                continue
            val = self._sample(u, phase)
            pt = QPointF(trace_left + u * trace_w, mid_y - val * amp)
            if current_path is None:
                current_path = QPainterPath(pt)
            else:
                current_path.lineTo(pt)
        if current_path is not None:
            self._draw_glow_path(painter, current_path, trace_color)

        head_val = self._sample(sweep, phase)
        head_pt = QPointF(trace_left + sweep * trace_w, mid_y - head_val * amp)
        glow = QRadialGradient(head_pt, 11.0)
        c_mid = QColor(trace_color)
        c_mid.setAlpha(155)
        c_out = QColor(trace_color)
        c_out.setAlpha(0)
        glow.setColorAt(0.0, QColor("#FFFFFF"))
        glow.setColorAt(0.28, c_mid)
        glow.setColorAt(1.0, c_out)
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(head_pt, 11.0, 11.0)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(head_pt, 2.2, 2.2)

        # Telemetry annotations
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSizeF(7.8)
        painter.setFont(mono)
        painter.setPen(QColor(self._pal["scope_text"]))
        painter.drawText(
            QRectF(left, 5.0, rect.width() * 0.6, 15.0),
            Qt.AlignLeft | Qt.AlignVCenter,
            "CH 00  \u00b7  256 Hz  \u00b7  ARCHIVE",
        )
        painter.drawText(
            QRectF(rect.width() * 0.6, 5.0, right - rect.width() * 0.6, 15.0),
            Qt.AlignRight | Qt.AlignVCenter,
            f"00:{self._elapsed % 60.0:05.2f} s",
        )
        painter.drawText(
            QRectF(left - 2.0, bottom + 3.0, cal_w + 4.0, 15.0),
            Qt.AlignCenter,
            "10 \u00b5V",
        )
        painter.drawText(
            QRectF(trace_left + 4.0, bottom + 3.0, 120.0, 15.0),
            Qt.AlignLeft | Qt.AlignVCenter,
            "200 ms / div",
        )
        painter.drawText(
            QRectF(right - 120.0, bottom + 3.0, 120.0, 15.0),
            Qt.AlignRight | Qt.AlignVCenter,
            "NON-CLINICAL",
        )
        painter.end()


class _SignalSheet(QDialog):
    """Frameless theme-matched archival sheet with live EEG scope strip."""

    def __init__(
        self,
        text: str,
        parent: QWidget | None = None,
        tokens: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._drag_pos: QPoint | None = None
        self._pal = _sheet_palette(tokens)
        self.resize(652, 668)
        self.setMinimumSize(600, 560)
        if parent is not None:
            geo = parent.frameGeometry()
            self.move(
                geo.center().x() - self.width() // 2,
                geo.center().y() - self.height() // 2,
            )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)

        self._card = QFrame(self)
        self._card.setObjectName("signalSheetCard")
        self._card.setStyleSheet(
            f"#signalSheetCard {{"
            f"  background-color: {self._pal['card_bg']};"
            f"  border: 1px solid {self._pal['border']};"
            f"  border-radius: 12px;"
            f"}}"
        )
        shadow = QGraphicsDropShadowEffect(self._card)
        shadow.setBlurRadius(26)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 115 if self._pal["dark"] == "1" else 55))
        self._card.setGraphicsEffect(shadow)
        outer.addWidget(self._card)

        card_lay = QVBoxLayout(self._card)
        card_lay.setContentsMargins(1, 1, 1, 1)
        card_lay.setSpacing(0)

        # Slim draggable header (rounded top corners match card frame)
        self._header = QFrame(self._card)
        self._header.setObjectName("signalSheetHeader")
        self._header.setFixedHeight(44)
        self._header.setStyleSheet(
            f"#signalSheetHeader {{ background: {self._pal['header_bg']}; "
            f"border: none; border-bottom: 1px solid {self._pal['divider']}; "
            f"border-top-left-radius: 11px; border-top-right-radius: 11px; }}"
        )
        hdr_lay = QHBoxLayout(self._header)
        hdr_lay.setContentsMargins(18, 0, 8, 0)
        hdr_lay.setSpacing(8)

        dot = QLabel("\u25cf", self._header)
        dot.setStyleSheet(f"color: {self._pal['accent']}; font-size: 9px; border: none; background: transparent;")
        hdr_lay.addWidget(dot)

        title = QLabel("EDF+C  \u00b7  ARCHIVE SUB-RECORD", self._header)
        tfont = QFont("Consolas")
        tfont.setStyleHint(QFont.Monospace)
        tfont.setPointSizeF(8.5)
        tfont.setLetterSpacing(QFont.AbsoluteSpacing, 1.1)
        title.setFont(tfont)
        title.setStyleSheet(f"color: {self._pal['muted']}; border: none; background: transparent;")
        hdr_lay.addWidget(title)
        hdr_lay.addStretch(1)

        close_x = _CloseButton(self._header)
        close_x.setFixedSize(34, 28)
        close_x.setIconSize(QSize(11, 11))
        close_x.setCursor(Qt.PointingHandCursor)
        close_x.setFocusPolicy(Qt.NoFocus)
        close_x.set_theme_color(self._pal["close_fg"])
        close_x.setStyleSheet(
            "QPushButton { border: none; border-radius: 6px; background: transparent; }"
            "QPushButton:hover { background: #C42B1C; }"
        )
        close_x.clicked.connect(self.reject)
        hdr_lay.addWidget(close_x)
        card_lay.addWidget(self._header)

        # Delicate accent hairline directly under header
        accent_line = QFrame(self._card)
        accent_line.setFixedHeight(1)
        accent_line.setStyleSheet(f"background: {self._pal['accent']}; border: none;")
        card_lay.addWidget(accent_line)

        # Oscilloscope strip
        scope_wrap = QWidget(self._card)
        scope_lay = QVBoxLayout(scope_wrap)
        scope_lay.setContentsMargins(20, 16, 20, 10)
        self._scope = _ScopeStrip(self._pal, scope_wrap)
        scope_lay.addWidget(self._scope)
        card_lay.addWidget(scope_wrap)

        # Quiet metadata line
        meta = QLabel("27-NOV-2026  \u00b7  EDF+C v1.0  \u00b7  NON-CLINICAL", self._card)
        mfont = QFont("Consolas")
        mfont.setStyleHint(QFont.Monospace)
        mfont.setPointSizeF(7.6)
        mfont.setLetterSpacing(QFont.AbsoluteSpacing, 0.9)
        meta.setFont(mfont)
        meta.setAlignment(Qt.AlignCenter)
        meta.setStyleSheet(
            f"color: {self._pal['muted']}; padding: 4px 20px 10px 20px; "
            f"border: none; background: transparent;"
        )
        card_lay.addWidget(meta)

        # Editorial letter view (always starts scrolled to top)
        self._body = QTextBrowser(self._card)
        self._body.setReadOnly(True)
        self._body.setOpenExternalLinks(False)
        self._body.setFrameShape(QFrame.NoFrame)
        self._body.setStyleSheet(
            f"QTextBrowser {{"
            f"  background: transparent; color: {self._pal['body']};"
            f"  border: none; padding: 2px 26px 12px 26px;"
            f"}}"
            f"QScrollBar:vertical {{"
            f"  background: transparent; width: 6px; margin: 6px 2px 6px 0px;"
            f"}}"
            f"QScrollBar::handle:vertical {{"
            f"  background: {self._pal['scroll']}; border-radius: 3px; min-height: 28px;"
            f"}}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
            f"QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}"
        )
        self._body.setViewportMargins(0, 0, 0, 4)
        self._body.setHtml(_format_sheet_html(text, self._pal))
        self._body.verticalScrollBar().setValue(0)
        card_lay.addWidget(self._body, 1)

        # Clean footer
        footer = QFrame(self._card)
        footer.setObjectName("signalSheetFooter")
        footer.setFixedHeight(50)
        footer.setStyleSheet(
            f"#signalSheetFooter {{ background: {self._pal['header_bg']}; "
            f"border: none; border-top: 1px solid {self._pal['divider']}; "
            f"border-bottom-left-radius: 11px; border-bottom-right-radius: 11px; }}"
        )
        ftr_lay = QHBoxLayout(footer)
        ftr_lay.setContentsMargins(20, 0, 18, 0)

        hint = QLabel("ESC TO CLOSE", footer)
        hfont = QFont("Consolas")
        hfont.setStyleHint(QFont.Monospace)
        hfont.setPointSizeF(7.6)
        hfont.setLetterSpacing(QFont.AbsoluteSpacing, 0.9)
        hint.setFont(hfont)
        hint.setStyleSheet(f"color: {self._pal['muted']}; border: none; background: transparent;")
        ftr_lay.addWidget(hint)
        ftr_lay.addStretch(1)

        close_btn = QPushButton("Close", footer)
        close_btn.setFixedHeight(30)
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.setFocusPolicy(Qt.NoFocus)
        close_btn.setStyleSheet(
            f"QPushButton {{"
            f"  background: {self._pal['btn_bg']}; color: {self._pal['body']};"
            f"  border: 1px solid {self._pal['border']}; border-radius: 15px;"
            f"  padding: 0px 20px; font-size: 12px;"
            f"}}"
            f"QPushButton:hover {{ background: {self._pal['btn_hover']}; }}"
        )
        close_btn.clicked.connect(self.reject)
        ftr_lay.addWidget(close_btn)
        card_lay.addWidget(footer)

        self._fade_anim: QPropertyAnimation | None = None
        QTimer.singleShot(0, self._reset_scroll)

    def _reset_scroll(self) -> None:
        self._body.verticalScrollBar().setValue(0)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._reset_scroll()
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and self._fade_anim is None:
            self.setWindowOpacity(0.0)
            anim = QPropertyAnimation(self, b"windowOpacity", self)
            anim.setDuration(220)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.OutCubic)
            anim.start()
            self._fade_anim = anim

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.reject()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            if event.position().y() <= self._header.height() + 18:
                self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_pos = None
        super().mouseReleaseEvent(event)


class WindowTitleBar(QFrame):
    """Slim 30px title bar fused seamlessly into the app shell."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self._win = window
        self._drag_pos: QPoint | None = None
        self._icon_color = "#B9B2A7"
        self._theme_tokens: dict[str, str] = {}
        self._dot_counter = _TapCounter(required=7, window_sec=3.0)
        self.setObjectName("winTitleBar")
        self.setFixedHeight(30)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 0, 0)
        lay.setSpacing(6)

        self.dot = _TraceDot("●", self._on_dot_tap, self)
        self.dot.setObjectName("winTitleDot")
        lay.addWidget(self.dot)

        self.title_label = QLabel("EEG-Harness")
        self.title_label.setObjectName("winTitleText")
        lay.addWidget(self.title_label)

        self.sub_label = QLabel("ANALYSIS · REVIEW · TRACE")
        self.sub_label.setObjectName("winTitleSub")
        lay.addWidget(self.sub_label)
        lay.addStretch(1)

        self.btn_min = QPushButton()
        self.btn_min.setObjectName("winCtrlBtn")
        bridge = install_i18n()
        bridge.bind_text(self.btn_min, "最小化", prop="toolTip")
        bridge.bind_text(self.btn_min, "最小化", prop="accessibleName")
        self.btn_min.setFocusPolicy(Qt.NoFocus)
        self.btn_min.setCursor(Qt.PointingHandCursor)
        self.btn_min.setFixedSize(42, 30)
        self.btn_min.setIconSize(QSize(12, 12))
        self.btn_min.clicked.connect(window.showMinimized)
        lay.addWidget(self.btn_min)

        self.btn_max = QPushButton()
        self.btn_max.setObjectName("winCtrlBtn")
        self.btn_max.setFocusPolicy(Qt.NoFocus)
        self.btn_max.setCursor(Qt.PointingHandCursor)
        self.btn_max.setFixedSize(42, 30)
        self.btn_max.setIconSize(QSize(12, 12))
        self.btn_max.clicked.connect(self.toggle_maximize)
        lay.addWidget(self.btn_max)

        self.btn_close = _CloseButton(self)
        self.btn_close.setObjectName("winCloseBtn")
        bridge.bind_text(self.btn_close, "关闭", prop="toolTip")
        bridge.bind_text(self.btn_close, "关闭", prop="accessibleName")
        self.btn_close.setFocusPolicy(Qt.NoFocus)
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.setFixedSize(44, 30)
        self.btn_close.setIconSize(QSize(12, 12))
        self.btn_close.clicked.connect(window.close)
        lay.addWidget(self.btn_close)

        bridge.bind_refresh(self, self.sync_state)
        self.sync_state()

    def toggle_maximize(self) -> None:
        if self._win.isMaximized():
            self._win.showNormal()
        else:
            self._win.showMaximized()
        self.sync_state()

    def sync_theme(self, tokens: dict[str, str]) -> None:
        self._theme_tokens = dict(tokens)
        is_dark = tokens.get("MODE") == "dark"
        self._icon_color = "#C4BDB2" if is_dark else tokens.get("BODY", "#4A4640")
        self.btn_min.setIcon(_win_icon("min", self._icon_color))
        self.btn_close.set_theme_color(self._icon_color)
        self.sync_state()

    def _on_dot_tap(self) -> None:
        if self._dot_counter.record():
            self._open_subrecord()

    def _open_subrecord(self) -> None:
        text = _read_subrecord()
        if text:
            _SignalSheet(text, parent=self._win, tokens=self._theme_tokens).exec()

    def sync_state(self) -> None:
        maximized = self._win.isMaximized()
        self.btn_max.setIcon(_win_icon("restore" if maximized else "max", self._icon_color))
        label = tr(_RESTORE if maximized else _MAXIMIZE)  # i18n: dynamic
        self.btn_max.setToolTip(label)
        self.btn_max.setAccessibleName(label)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            handle = self._win.windowHandle()
            if handle is not None and handle.startSystemMove():
                event.accept()
                return
            self._drag_pos = event.globalPosition().toPoint() - self._win.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            if self._win.isMaximized():
                self._win.showNormal()
            self._win.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)


def handle_win32_nchittest(window: QWidget, event_type, message, margin: int = 6) -> tuple[bool, int]:
    """Handle WM_NCHITTEST for native frameless edge/corner resize on Windows (zero event-filter cost)."""
    if sys.platform != "win32" or event_type != b"windows_generic_MSG":
        return False, 0
    if window.isMaximized() or window.isFullScreen():
        return False, 0
    try:
        msg = wintypes.MSG.from_address(int(message))
    except (TypeError, ValueError, OSError):
        return False, 0
    if msg.message != 0x0084:  # WM_NCHITTEST
        return False, 0
    x = ctypes.c_short(msg.lParam & 0xFFFF).value
    y = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(msg.hWnd, ctypes.byref(rect)):
        return False, 0
    border = max(5, round(margin * window.devicePixelRatioF()))
    left = rect.left <= x < rect.left + border
    right = rect.right - border <= x <= rect.right
    top = rect.top <= y < rect.top + border
    bottom = rect.bottom - border <= y <= rect.bottom
    if top and left:
        return True, 13  # HTTOPLEFT
    if top and right:
        return True, 14  # HTTOPRIGHT
    if bottom and left:
        return True, 16  # HTBOTTOMLEFT
    if bottom and right:
        return True, 17  # HTBOTTOMRIGHT
    if left:
        return True, 10  # HTLEFT
    if right:
        return True, 11  # HTRIGHT
    if top:
        return True, 12  # HTTOP
    if bottom:
        return True, 15  # HTBOTTOM
    return False, 0
