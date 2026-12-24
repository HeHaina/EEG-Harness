# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Continuous versions are a single owner's signals, not four unrelated plots."""
import os
from pathlib import Path

import mne
import numpy as np
import pytest


def test_overlay_uses_named_channels_and_real_samples(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.viewers import RawViewer
    from eeg_harness.desktop.wave_sources import WaveSourceBar
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('EEG_HARNESS_HOME', str(tmp_path))
    app = QApplication.instance() or QApplication([])
    paths = {}
    for key, names, fs, uv in [('raw', ['Fz', 'Pz'], 200, [3, 8]), ('filter_raw', ['Pz', 'Fz'], 100, [5, 1])]:
        p = tmp_path / (key + '-raw.fif')
        mne.io.RawArray(np.repeat(np.array(uv)[:,None], fs*10, axis=1)*1e-6,
                        mne.create_info(names,fs,'eeg'), verbose=False).save(p,verbose=False)
        paths[key] = p
    panel = RawViewer(paths['raw'])
    bar = WaveSourceBar(panel, paths, None, lambda k: None, lambda: None)
    panel.source_bar = bar; panel.layout().insertWidget(0, bar)
    assert not bar.epochs.isEnabled() and not bar.buttons['clean_raw'].isEnabled()
    panel.set_page(2); panel.navigate(3); bar.overlay.click()
    lines = [l for l in panel.canvas.figure.axes[0].lines if l.get_linestyle() == '--']
    assert len(lines) == 2 and bar.compare.currentData() == 'filter_raw'
    assert lines[0].get_xdata()[0] == 3 and len(lines[0].get_xdata()) == 200
    np.testing.assert_allclose(lines[0].get_ydata() - panel.amplitude.value(), 1, atol=1e-5)
    np.testing.assert_allclose(lines[1].get_ydata(), 5, atol=1e-5)
    bar.overlay.click(); assert panel.canvas.figure.axes[0].get_legend() is None
    detail = panel.magnify()
    detail.selector.setCurrentIndex(1)
    np.testing.assert_allclose(detail.values, 8, atol=1e-5)
    from types import SimpleNamespace
    event = SimpleNamespace(inaxes=detail.ax, xdata=detail.times[10], button=1, step=1)
    left, right = detail.ax.get_xlim()
    detail.zoom(event)
    assert np.ptp(detail.ax.get_xlim()) < right-left
    detail.measure(event)
    event.xdata = detail.times[30]
    detail.measure(event)
    assert '0.100 s' in detail.measurement
    detail.close(); panel.close()


def test_retained_epoch_overview_uses_saved_trials_and_preserves_disk(tmp_path, monkeypatch):
    import hashlib
    from matplotlib.backend_bases import MouseEvent
    from PySide6.QtWidgets import QApplication, QWidget
    from eeg_harness.desktop.wave_detail import WaveDetail, retained_epochs
    from matplotlib import pyplot as plt
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    plt.switch_backend('QtAgg')
    info = mne.create_info(['Fz', 'Pz'], 100, 'eeg')
    data = np.random.default_rng(24).normal(0, 1e-6, (8, 2, 51))
    epochs = mne.EpochsArray(data, info, tmin=-0.1, verbose=False)
    epochs.drop([1, 3], verbose=False)
    path = tmp_path / 'reviewed-epo.fif'
    epochs.save(path, verbose=False)
    signature = hashlib.sha256(path.read_bytes()).digest()
    parent = QWidget()
    parent.display_negative = True
    overview = retained_epochs(parent, path)
    app.processEvents()
    overview.canvas.draw()
    state = overview.figure.mne
    trial, ch = 3, 1
    x = np.mean(state.boundary_times[trial:trial + 2])
    xs, ys = state.traces[ch].get_data()
    y = ys[np.searchsorted(np.ma.getdata(xs), x)]
    pixel = state.ax_main.transData.transform((x, y))
    click = MouseEvent('button_press_event', overview.canvas, *pixel, button=1, dblclick=True)
    overview.canvas.callbacks.process('button_press_event', click)
    detail = overview.findChild(WaveDetail)
    assert overview.trial == trial and overview.epochs.selection[trial] == 5
    assert detail.page.value() == trial + 1 and detail.ax.yaxis_inverted()
    np.testing.assert_allclose(detail.values, data[5, ch] * 1e6, atol=1e-6)
    assert not state.bad_epochs
    detail.close()
    overview.close()
    app.processEvents()
    assert hashlib.sha256(path.read_bytes()).digest() == signature


def test_full_golden_member_four_sources(tmp_path, monkeypatch):
    from eeg_harness.application.erp_core_demo import discover_golden_demo
    if discover_golden_demo()[2] != 'full_local':
        pytest.skip('Full golden pack unavailable')
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop.wave_detail import WaveDetail, RetainedEpochOverview
    from eeg_harness.desktop.delivery_dialog import DeliveryCenterDialog
    from PySide6.QtCore import Qt
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(desktop, 'HOME',tmp_path/'sessions')
    win=desktop.MainWindow(); win.resize(1536,825); win.show()
    for member, count in [('S01',195),('S02',198)]:
        win.open_golden_member_workbench(member, channel='Pz',branch='mean')
        win.show_workbench_phase(3)
        def current(): return win.wb_canvas_host.itemAt(0).widget()
        panel=current(); assert panel.source_bar.current=='clean_raw'
        panel.navigate(24-panel.position); panel.set_page(5); panel.set_amplitude(60)
        panel.source_bar.overlay.click()
        for key in ('filter_raw','raw','clean_raw'):
            current().source_bar.buttons[key].click(); panel=current()
            assert panel.job_id == win.cur and panel.source_bar.current == key
            assert (panel.position,panel.page.value(),panel.amplitude.value())==(24,5,60)
            assert len(panel.canvas.figure.axes[0].get_legend().get_texts())==2
        if root := os.getenv('EEH_WAVE_TEST_SCREENSHOTS'):
            app.processEvents(); assert win.grab().save(str(Path(root)/f'{member}-wave.png'))
        panel.source_bar.epochs.click()
        overview = panel.findChild(RetainedEpochOverview)
        assert current() is panel and win.wb_phase == 3 and win.golden_member == member
        assert len(overview.epochs) == count
        app.processEvents()
        overview.canvas.draw()
        from matplotlib.backend_bases import MouseEvent, KeyEvent
        state = overview.figure.mne
        assert state.n_epochs > 1 and state.n_channels > 1
        overview.canvas.callbacks.process('key_press_event', KeyEvent('key_press_event', overview.canvas, key='right'))
        assert state.t_start > 0
        trial = 4
        channel = int(state.picks[2])
        x = (state.boundary_times[trial] + state.boundary_times[trial + 1]) / 2
        xs, ys = state.traces[2].get_data()
        y = ys[np.searchsorted(np.ma.getdata(xs), x)]
        xy = state.ax_main.transData.transform((x, y))
        mouse = MouseEvent('button_press_event', overview.canvas, *xy, button=1, dblclick=True)
        overview.canvas.callbacks.process('button_press_event', mouse)
        detail = overview.findChild(WaveDetail)
        assert state.bad_epochs == [] and detail.page.value() == trial + 1
        assert detail.selector.currentIndex() == channel
        np.testing.assert_allclose(detail.values, overview.epochs.get_data(item=[trial], picks=[channel])[0, 0] * 1e6)
        if root := os.getenv('EEH_WAVE_TEST_SCREENSHOTS'):
            assert overview.grab().save(str(Path(root)/f'{member}-epochs-overview.png'))
        detail.close(); overview.close()
        panel.source_bar.epochs.menu().actions()[1].trigger()
        direct = next(d for d in panel.findChildren(WaveDetail) if d.isVisible())
        assert direct.page.maximum() == count
        direct.page.setValue(count)
        assert len(direct.times) == len(direct.values) and len(direct.times) > 1
        direct.close()
    center = DeliveryCenterDialog(win, initial_tab=1)
    center.show()
    assert center.windowFlags() & Qt.WindowMaximizeButtonHint
    owner = win.current_basket_owner()
    item = {'kind': 'erp', 'view_type': 'golden_erp', 'view_params': {'channel':'Cz', 'branch':'mean'},
            'item_id':'test-cz', 'title':'Cz ERP', 'enabled':True}
    from eeg_harness.application.delivery_basket import add_basket_item
    add_basket_item(owner, item, home=win.user_home_root())
    center.refresh()
    assert center.basket_list.count() == 1
    center.resize(1040, 760)
    app.processEvents()
    initial_preview = center.vec_thumb_label.pixmap().size()
    center.resize(1460, 900)
    app.processEvents()
    assert center.vec_thumb_label.pixmap().width() > initial_preview.width()
    center.showMaximized(); app.processEvents()
    assert center.isMaximized() and center.vec_zoom.isEnabled()
    center.showNormal(); app.processEvents()
    assert not center.isMaximized()
    center.vec_zoom.click()
    erp = center.findChild(WaveDetail)
    assert erp.selector.count() == 3 and len(erp.ax.lines) == 1
    erp.selector.setCurrentIndex(2)
    with np.load(win.golden_root / win.golden_demo['erp']) as archive:
        channels = list(archive['channels'])
        target, other = archive['waves_uv'][1,:,channels.index('Cz')]
        np.testing.assert_allclose(erp.values, target-other, atol=1e-5)
    erp.showMaximized(); app.processEvents(); assert erp.isMaximized()
    if root := os.getenv('EEH_WAVE_TEST_SCREENSHOTS'):
        assert erp.grab().save(str(Path(root)/'delivery-Cz-detail.png'))
        erp.close(); center.showMaximized(); app.processEvents()
        assert center.grab().save(str(Path(root)/'delivery-center.png'))
    else:
        erp.close()
    center.close(); win.close()
