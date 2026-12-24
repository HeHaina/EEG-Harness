# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Unified version-bound ICA review state controller and non-blocking 4-quadrant properties dialog."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..i18n import tr
from .appearance import connect_appearance, ensure_manager
from .workbench_style import style_canvas


class IcaReviewController(QObject):
    """Shared interactive ICA review state scoped strictly by (job_id, fit_artifact_id, review_version)."""

    selectionChanged = Signal(list)
    focusChanged = Signal(int)
    viewChanged = Signal()
    blindChanged = Signal(bool)
    runtimeChanged = Signal()

    _registry: dict[tuple[str, str, str], "IcaReviewController"] = {}

    @classmethod
    def for_version(
        cls,
        *,
        job_id: str,
        fit_artifact_id: str,
        review_version: str = "",
    ) -> "IcaReviewController":
        key = (str(job_id or ""), str(fit_artifact_id or ""), str(review_version or ""))
        ctrl = cls._registry.get(key)
        if ctrl is None:
            ctrl = cls(key)
            cls._registry[key] = ctrl
        return ctrl

    @classmethod
    def clear_registry(cls) -> None:
        cls._registry.clear()

    def __init__(self, version_key: tuple[str, str, str], parent=None):
        super().__init__(parent)
        self.version_key = version_key
        self.exclude_set: set[int] = set()
        self.manual_indices: set[int] = set()
        self._selection_initialized = False
        self._signed = False
        self.focused_ic: int = 0
        self.start_s: float = 0.0
        self.window_s: float = 5.0
        self.gain_uv: float = 60.0
        self.ch_page: int = 0
        self.ch_per_page: int = 14
        self.mode: str = "focus"  # "focus" | "coaxial" | "triwin"
        self.display_negative: bool = False
        self.blind: bool = False
        self.runtime: dict[str, Any] = {}
        self._props_raw = None
        self._props_dialog: "IcPropertiesDialog | None" = None

    def bind_runtime(self, **kwargs: Any) -> None:
        updated = False
        for k, v in kwargs.items():
            if v is not None and self.runtime.get(k) is not v:
                self.runtime[k] = v
                updated = True
        if updated:
            self._props_raw = None
            self.runtimeChanged.emit()

    def seed_excluded(self, indices: list[int] | tuple[int, ...], *, signed: bool = False) -> None:
        # Another entry point can sign a different selection while this draft is open.
        if not self._selection_initialized or (signed and not self._signed):
            self._signed = signed
            self.reset_excluded(indices)

    def reset_excluded(self, indices: list[int] | tuple[int, ...]) -> None:
        self.manual_indices.clear()
        self.replace_excluded(indices, user=False)

    def replace_excluded(self, indices: list[int] | tuple[int, ...] | set[int], *, user: bool = True) -> None:
        nxt = {int(i) for i in indices}
        self._selection_initialized = True
        if user:
            self.manual_indices.update(self.exclude_set ^ nxt)
        if nxt != self.exclude_set:
            self.exclude_set = nxt
            self.selectionChanged.emit(sorted(self.exclude_set))

    def set_excluded(self, ic: int, removed: bool, *, user: bool = True) -> None:
        ic = int(ic)
        self._selection_initialized = True
        if user:
            self.manual_indices.add(ic)
        nxt = (self.exclude_set | {ic}) if removed else (self.exclude_set - {ic})
        if nxt != self.exclude_set:
            self.exclude_set = nxt
            self.selectionChanged.emit(sorted(self.exclude_set))

    def toggle_excluded(self, ic: int, *, user: bool = True) -> bool:
        removed = int(ic) not in self.exclude_set
        self.set_excluded(ic, removed, user=user)
        return removed

    def set_focus(self, ic: int) -> None:
        ic = int(ic)
        if ic != self.focused_ic:
            self.focused_ic = ic
            self.focusChanged.emit(ic)

    def set_mode(self, mode: str) -> None:
        if mode in {"focus", "coaxial", "triwin"} and mode != self.mode:
            self.mode = mode
            self.viewChanged.emit()

    def set_start_s(self, start_s: float) -> None:
        val = max(0.0, float(start_s))
        if abs(val - self.start_s) > 1e-6:
            self.start_s = val
            self.viewChanged.emit()

    def set_window_s(self, window_s: float) -> None:
        val = max(1.0, float(window_s))
        if abs(val - self.window_s) > 1e-6:
            self.window_s = val
            self.viewChanged.emit()

    def set_gain_uv(self, gain_uv: float) -> None:
        val = max(5.0, float(gain_uv))
        if abs(val - self.gain_uv) > 1e-6:
            self.gain_uv = val
            self.viewChanged.emit()

    def set_ch_page(self, page: int, total_pages: int | None = None) -> None:
        val = max(0, int(page))
        if total_pages is not None and total_pages > 0:
            val = min(val, total_pages - 1)
        if val != self.ch_page:
            self.ch_page = val
            self.viewChanged.emit()

    def set_ch_per_page(self, count: int) -> None:
        val = max(1, int(count))
        if val != self.ch_per_page:
            self.ch_per_page = val
            self.ch_page = 0
            self.viewChanged.emit()

    def set_polarity(self, negative: bool) -> None:
        flag = bool(negative)
        if flag != self.display_negative:
            self.display_negative = flag
            self.viewChanged.emit()

    def set_blind(self, blind: bool) -> None:
        flag = bool(blind)
        if flag != self.blind:
            self.blind = flag
            self.blindChanged.emit(flag)

    def properties_raw(self):
        if self._props_raw is not None:
            return self._props_raw
        session = self.runtime.get("window_session")
        raw = getattr(session, "raw", None) or self.runtime.get("raw")
        if raw is None and (raw_path := self.runtime.get("raw_path")) and Path(raw_path).is_file():
            import mne
            raw = mne.io.read_raw_fif(raw_path, preload=False, verbose="ERROR")
        if raw is None:
            return None
        dur = float(raw.times[-1] - raw.times[0]) if raw.n_times > 1 else 0.0
        if dur > 45.0:
            self._props_raw = raw.copy().crop(0.0, 45.0).load_data()
        elif not raw.preload:
            self._props_raw = raw.copy().load_data()
        else:
            self._props_raw = raw
        return self._props_raw

    def open_properties(self, parent=None, ic: int | None = None) -> "IcPropertiesDialog | None":
        if ic is not None:
            self.set_focus(ic)
        fit = self.runtime.get("fit")
        if fit is None:
            return None
        dlg = self._props_dialog
        if dlg is not None:
            try:
                dlg.refresh_plot()
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
                return dlg
            except RuntimeError:
                self._props_dialog = None
        dlg = IcPropertiesDialog(self, parent=parent)
        self._props_dialog = dlg
        dlg.finished.connect(lambda *_: setattr(self, "_props_dialog", None))
        dlg.show()
        return dlg


class IcPropertiesDialog(QDialog):
    """Non-blocking MNE fit.plot_properties() four-quadrant inspector synchronized with controller."""

    def __init__(self, controller: IcaReviewController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.appearance = ensure_manager()
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setModal(False)
        self.resize(860, 620)
        self.setWindowTitle(tr("ICA 成分四联属性 · fit.plot_properties"))

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        bar = QHBoxLayout()
        self.head_lbl = QLabel()
        self.head_lbl.setWordWrap(True)
        bar.addWidget(self.head_lbl, 1)
        self.prev_btn = QPushButton(tr("← 上一成分"))
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.next_btn = QPushButton(tr("下一成分 →"))
        self.next_btn.clicked.connect(lambda: self._step(1))
        self.exclude_chk = QCheckBox(tr("拟剔除当前成分"))
        self.exclude_chk.toggled.connect(self._on_toggle)
        close_btn = QPushButton(tr("关闭"))
        close_btn.clicked.connect(self.close)
        for w in (self.prev_btn, self.next_btn, self.exclude_chk, close_btn):
            bar.addWidget(w)
        root.addLayout(bar)

        self.canvas = FigureCanvas(Figure(figsize=(8.2, 5.4), layout="constrained"))
        root.addWidget(self.canvas, 1)

        controller.focusChanged.connect(self._on_ctrl_refresh)
        controller.selectionChanged.connect(self._on_ctrl_sync)
        controller.blindChanged.connect(self._on_ctrl_refresh)
        connect_appearance(self, self.appearance, self._on_ctrl_refresh)
        self.refresh_plot()

    def _on_ctrl_refresh(self, *_args) -> None:
        from shiboken6 import isValid
        if not isValid(self) or not isValid(self.exclude_chk):
            return
        self.refresh_plot()

    def _on_ctrl_sync(self, *_args) -> None:
        from shiboken6 import isValid
        if not isValid(self) or not isValid(self.exclude_chk):
            return
        self._sync_check()

    def closeEvent(self, event) -> None:
        for sig, slot in (
            (self.controller.focusChanged, self._on_ctrl_refresh),
            (self.controller.selectionChanged, self._on_ctrl_sync),
            (self.controller.blindChanged, self._on_ctrl_refresh),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        super().closeEvent(event)

    def _step(self, delta: int) -> None:
        fit = self.controller.runtime.get("fit")
        n = int(getattr(fit, "n_components_", 0))
        if n > 0:
            self.controller.set_focus((self.controller.focused_ic + delta) % n)

    def _on_toggle(self, checked: bool) -> None:
        self.controller.set_excluded(self.controller.focused_ic, checked, user=True)

    def _sync_check(self) -> None:
        ic = self.controller.focused_ic
        self.exclude_chk.blockSignals(True)
        self.exclude_chk.setChecked(ic in self.controller.exclude_set)
        self.exclude_chk.blockSignals(False)

    def refresh_plot(self) -> None:
        fit = self.controller.runtime.get("fit")
        raw_inst = self.controller.properties_raw()
        ic = self.controller.focused_ic
        self._sync_check()
        if fit is None or ic >= int(getattr(fit, "n_components_", 0)):
            return
        eog = self.controller.runtime.get("eog_scores") or {}
        scores = eog.get("scores")
        score_txt = ""
        if not self.controller.blind and scores is not None and ic < len(scores):
            best_ch = (eog.get("best_channel") or [""] * len(scores))[ic]
            ch_note = f" ({best_ch})" if best_ch else ""
            score_txt = tr(" · EOG 得分 r={score}{ch}", score=f"{float(scores[ic]):.3f}", ch=ch_note)
        elif self.controller.blind:
            score_txt = tr(" · 盲审模式（已隐藏评分与建议）")
        self.head_lbl.setText(f"IC{ic:02d}{score_txt}")

        fig = self.canvas.figure
        fig.clear()
        if raw_inst is not None:
            import matplotlib.pyplot as plt
            try:
                figs = fit.plot_properties(raw_inst, picks=[ic], show=False, verbose="ERROR")
                if figs:
                    src_fig = figs[0]
                    # Transfer MNE's real 4 axes cleanly or render its offscreen buffer without leaking plt figs
                    src_fig.set_size_inches(max(6.5, fig.get_figwidth()), max(4.5, fig.get_figheight()))
                    src_fig.canvas.draw()
                    import numpy as np
                    rgba = np.asarray(src_fig.canvas.buffer_rgba())
                    ax = fig.subplots()
                    ax.imshow(rgba)
                    ax.axis("off")
                    plt.close(src_fig)
                    self.canvas.draw_idle()
                    return
            except Exception:
                pass
        ax = fig.subplots()
        ax.text(0.5, 0.5, tr("当前对象缺少连续 Raw 信号，无法绘制完整四联属性"), ha="center", va="center")
        ax.axis("off")
        style_canvas(fig, self.appearance.tokens)
        self.canvas.draw_idle()
