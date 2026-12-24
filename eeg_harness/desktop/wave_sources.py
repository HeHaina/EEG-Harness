# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Linked, read-only waveform sources for one workbench recording."""
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QPushButton, QToolButton, QMenu, QWidget

from ..i18n import N_, tr
from ..io.registry import detect_format, read_raw
from .i18n_qt import install as install_i18n

LABELS = {'raw': N_('原始 raw'), 'filter_raw': N_('滤波 filter_raw'), 'clean_raw': N_('清洗 clean_raw')}


def stage_sources(snap, work):
    """Follow the active Raw's lineage, not the last file with a matching suffix."""
    paths = {}
    if not snap:
        return paths, None
    rows = {r['artifact_id']: r for r in snap['manifest']['artifacts']}
    active = snap['job'].get('active_artifacts', {})
    records = (snap.get('input_manifest') or {}).get('records') or []
    source = snap['plan'].get('input_root')
    if not source or not Path(source).is_file():
        source = records[0].get('path') if len(records) == 1 else None
    if source and Path(source).is_file() and detect_format(source) != "unknown":
        paths['raw'] = Path(source).resolve()
    def ancestry(slot):
        todo = [(active.get(slot) or {}).get('id')]; seen = set()
        while todo:
            key = todo.pop(0)
            if key in seen or key not in rows:
                continue
            seen.add(key); row = rows[key]
            yield row
            todo.extend(row.get('parents') or [])
    chain = list(ancestry('raw'))
    roles = {'apply_ica': 'clean_raw', 'apply_wavelet_eog': 'clean_raw',
             'preprocess': 'filter_raw', 'refilter': 'filter_raw'}
    # Older runs lack active slots. Accept only unambiguous, non-superseded stages.
    legacy = not (active.get('raw') or {}).get('id')
    if legacy:
        live = [r for r in rows.values() if r['kind'] == 'raw' and not (r.get('meta') or {}).get('superseded')]
        chain = [r for r in live if sum(roles.get(s['step']) == roles.get(r['step']) for s in live) == 1]
    for r in chain:
        key = roles.get(r['step'])
        if key and key not in paths and r['kind'] == 'raw':
            p = (work / r['path']).resolve()
            if p.is_file():
                paths[key] = p
    ep = rows.get((active.get('epochs') or {}).get('id'))
    if legacy and not (active.get('epochs') or {}).get('id'):
        candidates = [r for r in rows.values() if r['kind'] == 'epochs' and not (r.get('meta') or {}).get('superseded')]
        ep = candidates[0] if len(candidates) == 1 else None
    review = next((r for r in reversed(snap.get('reviews', [])) if r.get('gate') == 'review_epochs'), None)
    if not (review and review.get('decision') in ('accept','modify') and ep and
            (review.get('applied') or {}).get('artifact_id') == ep['artifact_id']):
        ep = None
    if ep and ep['kind'] == 'epochs' and not (ep.get('meta') or {}).get('superseded'):
        p = (work / ep['path']).resolve()
        if p.is_file():
            return paths, p
    return paths, None


class WaveSourceBar(QWidget):
    def __init__(self, panel, paths, epoch, open_source, open_epoch, locate=None):
        super().__init__(panel)
        self.panel = panel
        self.paths = paths
        self.current = next(k for k, p in paths.items() if p == panel.source)
        self.peer = None
        self.buttons = {}
        bridge = install_i18n()
        row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0)
        for key, caption in LABELS.items():
            button = QPushButton(); button.setObjectName("phasePill")
            row.addWidget(button); self.buttons[key] = button
            bridge.bind_text(button, caption)  # i18n: dynamic
            button.setCheckable(True); button.setChecked(key == self.current)
            button.setEnabled(key in paths or (key == "raw" and locate is not None))
            if key in paths:
                button.setToolTip(str(paths[key]))
            elif key == 'raw' and locate:
                bridge.bind_text(button, '定位并校验本记录的原始文件', prop='toolTip')
            else:
                bridge.bind_text(button, '当前记录没有此信号版本', prop='toolTip')
            def select(_checked, k=key, b=button):
                b.setChecked(k == self.current)
                if k == 'raw' and k not in paths and locate:
                    linked = locate()
                    if linked: paths[k] = linked
                if k in paths and k != self.current:
                    open_source(k)
            button.clicked.connect(select)
        self.epochs = QToolButton(self)
        self.epochs.setPopupMode(QToolButton.MenuButtonPopup)
        bridge.bind_text(self.epochs, '质控后分段')
        self.epochs.clicked.connect(lambda: open_epoch())
        menu = QMenu(self.epochs)
        overview = menu.addAction('')
        bridge.bind_action(overview, '多导联试次总览')
        overview.triggered.connect(lambda: open_epoch())
        single = menu.addAction('')
        bridge.bind_action(single, '单波放大')
        single.triggered.connect(lambda: open_epoch(single=True))
        self.epochs.setMenu(menu)
        self.epochs.setEnabled(epoch is not None)
        if epoch is None:
            bridge.bind_text(self.epochs, '当前版本尚无已确认的正式分段结果', prop='toolTip')
        row.addWidget(self.epochs)
        self.overlay = QCheckBox(); bridge.bind_text(self.overlay, '双版本叠图'); row.addWidget(self.overlay)
        self.compare = QComboBox(); row.addWidget(self.compare)
        options = [(k, LABELS[k]) for k in ('filter_raw', 'clean_raw', 'raw') if k in paths and k != self.current]
        if options:
            bridge.bind_combo(self.compare, options)  # i18n: dynamic
        self.overlay.setEnabled(bool(options)); self.compare.hide()
        self.overlay.toggled.connect(self._change); self.compare.currentIndexChanged.connect(self._change)
        row.addStretch(1)

    def _change(self, *_):
        self.peer = None
        self.compare.setVisible(self.overlay.isChecked())
        if self.overlay.isChecked():
            try:
                other = read_raw(self.paths[self.compare.currentData()], preload=False)
                a, b = self.panel.raw, other
                tol = 1.1 / min(a.info['sfreq'], b.info['sfreq'])
                if (abs(a.first_time - b.first_time) > tol or
                    abs(a.n_times/a.info['sfreq'] - b.n_times/b.info['sfreq']) > tol):
                    raise ValueError(tr('时间轴不一致，无法叠加'))
                mapping = {n.casefold(): (i,t) for i,(n,t) in enumerate(zip(b.ch_names,b.get_channel_types()))}
                ix = {i: mapping[n.casefold()][0] for i,(n,t) in enumerate(zip(a.ch_names,a.get_channel_types()))
                      if n.casefold() in mapping and mapping[n.casefold()][1] == t}
                if not ix:
                    raise ValueError(tr('没有同类型的共同导联，无法叠加'))
                self.peer = other, ix
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self.overlay.setChecked(False); self.panel.status.setText(str(exc)); return
        self.panel.draw()

    def plot_peer(self, ax, indices, times, spacing, sign):
        if self.peer is None:
            return
        other, ix = self.peer
        fs = other.info['sfreq']; shift = other.first_time - self.panel.raw.first_time
        start = max(0, int(np.ceil((times[0]-shift)*fs-1e-7)))
        stop = min(other.n_times, int(np.floor((times[-1]-shift)*fs+1e-7))+1)
        rows = [(row, i) for row, i in enumerate(indices) if i in ix]
        if not rows or stop <= start:
            ax.set_title(tr('当前窗口没有可叠加的共同数据'), loc='right'); return
        volts = other.get_data(picks=[ix[i] for _, i in rows], start=start, stop=stop)
        seconds = np.arange(start, stop)/fs + shift
        for n, (row, i) in enumerate(rows):
            factor = sign*self.panel.channel_polarity.get(i, 1)*self.panel.channel_gain.get(i, 1.)*1e6
            ax.plot(seconds, volts[n]*factor + (len(indices)-row-1)*spacing, '--', lw=.9,
                    color='#D78843', label=self.compare.currentText() if n == 0 else None)
        ax.legend(loc='upper right', fontsize=8)
