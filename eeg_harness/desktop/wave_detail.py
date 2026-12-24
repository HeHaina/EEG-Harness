# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Native, resizable detail views of numerical waveform products."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from ..i18n import tr
from .appearance import ensure_manager
from .workbench_style import style_canvas


def resizable(dialog):
    dialog.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
    dialog.setSizeGripEnabled(True)


class WaveDetail(QDialog):
    """Read one trace at a time. Providers return the selected page or epoch."""

    def __init__(self, parent, title, labels, read, *, unit='ms', pages=1, first=0, negative=False, epoch=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        resizable(self)
        self.resize(900, 540)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.read = read
        self.unit = unit
        self.negative = negative
        layout = QVBoxLayout(self)
        self.controls = QHBoxLayout()
        layout.addLayout(self.controls)
        self.selector = QComboBox()
        self.selector.addItems(labels)
        self.controls.addWidget(self.selector)
        self.page = QSpinBox(self)
        self.page.setRange(1, pages)
        self.page.setValue(first + 1)
        self.page.setVisible(pages > 1 or epoch)
        if pages > 1 or epoch:
            self.controls.addWidget(QLabel(tr('试次') if epoch else tr('波形页')))
            self.controls.addWidget(self.page)
            for delta, caption in [(-1, tr('上一页')), (1, tr('下一页'))]:
                button = QPushButton(caption)
                self.controls.addWidget(button)
                button.clicked.connect(lambda _, step=delta: self.page.stepBy(step))
        self.controls.addStretch(1)
        self.canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        self.ax = self.canvas.figure.subplots()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.readout = QLabel()
        layout.addWidget(self.readout)
        self.selector.currentIndexChanged.connect(self.draw)
        self.page.valueChanged.connect(self.draw)
        self.canvas.mpl_connect('motion_notify_event', self.hover)
        self.canvas.mpl_connect('button_press_event', self.measure)
        self.canvas.mpl_connect('scroll_event', self.zoom)
        self.draw()

    def draw(self, *_):
        self.times, self.values = self.read(self.selector.currentIndex(), self.page.value() - 1)
        self.points = []
        self.marks = []
        self.measurement = ''
        self.ax.clear()
        tokens = ensure_manager().tokens
        self.ax.plot(self.times, self.values, color=tokens['BODY'], lw=1)
        self.ax.set(xlabel=tr('时间 (s)') if self.unit == 's' else tr('时间 (ms)'), ylabel=tr('幅值 (µV)'))
        if self.negative:
            self.ax.invert_yaxis()
        style_canvas(self.canvas.figure, tokens)
        self.toolbar.update()
        self.toolbar.push_current()
        self.canvas.draw_idle()
        self.readout.setText(tr('滚轮缩放，移动读数，单击两处测量间隔与峰峰值'))

    def index(self, event):
        if event.inaxes is self.ax and event.xdata is not None and len(self.times):
            return int(np.abs(self.times - event.xdata).argmin())
        return None

    def hover(self, event):
        i = self.index(event)
        if i is not None:
            self.readout.setText(f'{self.times[i]:.3f} {self.unit}  ·  {self.values[i]:+.2f} µV   {self.measurement}')

    def measure(self, event):
        i = self.index(event)
        if i is None or event.button != 1 or self.toolbar.mode:
            return
        if len(self.points) == 2:
            for mark in self.marks:
                mark.remove()
            self.points.clear()
            self.marks.clear()
            self.measurement = ''
        self.points.append(i)
        self.marks.append(self.ax.axvline(self.times[i], color='#ce8454', lw=1))
        if len(self.points) == 2:
            start, stop = sorted(self.points)
            dt = self.times[stop] - self.times[start]
            peak_to_peak = np.ptp(self.values[start:stop + 1])
            self.measurement = f'Δt {dt:.3f} {self.unit}  ·  Vpp {peak_to_peak:.2f} µV'
            if dt > 0:
                hz = (1 if self.unit == 's' else 1000) / dt
                self.measurement += f'  ·  1/Δt {hz:.2f} Hz'
        self.hover(event)
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes is self.ax and event.xdata is not None:
            left, right = self.ax.get_xlim()
            x = event.xdata
            scale = 0.8 if event.step > 0 else 1.25
            self.ax.set_xlim(x + (left - x) * scale, x + (right - x) * scale)
            self.toolbar.push_current()
            self.canvas.draw_idle()


def _single_epoch(parent, epochs, title, negative, trial=0, channel=0):
    def read(ch, i):
        data = epochs.get_data(item=[i], picks=[ch], verbose=False)
        return epochs.times * 1000, data[0, 0] * 1e6

    dialog = WaveDetail(parent, title, epochs.ch_names, read, pages=len(epochs), first=trial,
                        epoch=True, negative=negative)
    dialog.controls.insertWidget(0, QLabel(tr('保留 {count} 个试次', count=len(epochs))))
    dialog.selector.setCurrentIndex(channel)
    dialog.show()
    return dialog


class RetainedEpochOverview(QDialog):
    """Use MNE's epoch browser for navigation and reserve waveform clicks for inspection."""

    def __init__(self, parent, epochs, title, negative):
        import mne
        from matplotlib import pyplot as plt

        super().__init__(parent)
        self.setWindowTitle(title)
        resizable(self)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(1100, 680)
        self.epochs = epochs
        self.negative = negative
        self.trial = self.channel = 0
        display = epochs
        if negative:
            display = epochs.copy().load_data().apply_function(np.negative, picks='data', verbose=False)
        with mne.viz.use_browser_backend('matplotlib'), plt.ioff():
            figure = display.plot(show=False, block=False, picks='data', scalings='auto',
                                  n_epochs=min(16, len(epochs)), n_channels=20, title=title)
        self.figure = figure
        self.canvas = figure.canvas
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        self.selection = QLabel()
        header.addWidget(self.selection, 1)
        zoom = QPushButton(tr('单波放大'))
        zoom.clicked.connect(self.open_single)
        header.addWidget(zoom)
        layout.addWidget(self.canvas, 1)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setFocus()
        # Replace the browser's edit gestures. Scrolling and display shortcuts still use MNE.
        state = figure.mne
        for event in ('button_press_event', 'pick_event', 'key_press_event'):
            self.canvas.mpl_disconnect(state._callback_ids[event])
        self.canvas.mpl_connect('button_press_event', self.select_trace)
        self.canvas.mpl_connect('key_press_event', self.navigation_key)
        if state.button_help is not None:
            state.button_help.ax.set_visible(False)
        self.destroyed.connect(lambda *_: plt.close(figure))
        self.channel = int(state.picks[0])
        self.update_selection()

    def navigation_key(self, event):
        if event.key in {'left', 'right', 'up', 'down', 'shift+left', 'shift+right', 'pageup',
                         'pagedown', 'home', 'end', '+', '=', '-', 's'}:
            self.figure._keypress(event)

    def update_selection(self):
        self.selection.setText(tr('已保留试次 {trial}/{count} · {channel} · 双击波形放大',
                                  trial=self.trial + 1, count=len(self.epochs),
                                  channel=self.epochs.ch_names[self.channel]))

    def select_trace(self, event):
        state = self.figure.mne
        if event.button != 1:
            return
        if event.inaxes in (state.ax_hscroll, state.ax_vscroll):
            self.figure._buttonpress(event)
            return
        if event.inaxes is not state.ax_main or event.xdata is None or event.ydata is None:
            return
        # The scrollbar labels use the original event indices. The retained FIF is indexed densely.
        trial = np.searchsorted(state.boundary_times[1:], event.xdata, side='right')
        self.trial = int(np.clip(trial, 0, len(self.epochs) - 1))
        distances = []
        for line in state.traces[:len(state.picks)]:
            xs, ys = line.get_data()
            i = np.searchsorted(np.ma.getdata(xs), event.xdata).clip(0, len(ys) - 1)
            distances.append(abs(ys[i] - event.ydata))
        self.channel = int(state.picks[np.argmin(distances)])
        self.update_selection()
        if event.dblclick:
            self.open_single()

    def open_single(self):
        return _single_epoch(self, self.epochs, self.windowTitle(), self.negative, self.trial, self.channel)


def retained_epochs(parent, path, *, single=False):
    import mne
    epochs = mne.read_epochs(path, preload=False, verbose=False)
    title = f"{tr('质控后分段')} · {path.name}"
    if single:
        return _single_epoch(parent, epochs, title, parent.display_negative)
    dialog = RetainedEpochOverview(parent, epochs, title, parent.display_negative)
    dialog.show()
    return dialog
