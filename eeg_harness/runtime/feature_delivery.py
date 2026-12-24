"""Materialize requested views from verified, axis-labelled FeatureResults."""
from pathlib import Path
import csv
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ..core.objects import sha256_file
from ..core.study import StudyStore
from ..measures.base import FeatureResult
from ..tools.registry import run_study_tool

KINDS = {'psd_figures':'extract_spectral', 'tfr_figures':'extract_tfr', 'connectivity_figures':'extract_connectivity'}


def render(data, kind, folder, prefix, options):
    axes = {a['name']:a['values'] for a in data.tensor.axes}
    values = data.tensor.values
    files = []
    for i,condition in enumerate(axes['condition']):
        fig = Figure(figsize=(8,5), layout='constrained')
        FigureCanvasAgg(fig)
        if kind=='psd_figures':
            ax = fig.subplots()
            available = list(axes['channel'])
            selected = [options['channel']] if options.get('channel') else options.get('channels') or available
            if not selected or any(ch not in available for ch in selected):
                raise ValueError("unknown_plot_channel")
            for ch in selected:
                ax.plot(axes['frequency_hz'], values[i, available.index(ch)], label=ch, linewidth=.9)
            if len(selected) <= 10:
                ax.legend()
            else:
                columns = min(8, len(selected))
                rows = (len(selected) + columns - 1) // columns
                fig.set_size_inches(10, 5 + .2 * rows)
                ax.legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncol=columns, fontsize=8)
            ax.set(xlabel='Hz', ylabel='µV²/Hz')
        elif kind=='tfr_figures':
            ax, curve = fig.subplots(2,1)
            ch = axes['channel'].index(options.get('channel', axes['channel'][0]))
            power = values[i,axes['method'].index('total'),ch]
            ax.pcolormesh(axes['time_ms'], axes['frequency_hz'], power, shading='auto')
            ax.set(xlabel='ms',ylabel='Hz',title=axes['channel'][ch]+' · total power (µV²)')
            curve.plot(axes['time_ms'],values[i,axes['method'].index('itpc'),ch].mean(axis=0))
            curve.set(xlabel='ms',ylabel='ITPC (frequency mean)',ylim=(0,1))
            for panel in (ax, curve):
                panel.set_xlim(left=options.get("tmin_ms"), right=options.get("tmax_ms"))
        else:
            figures = fig.subplots(1,len(axes['band']),squeeze=False)[0]
            for j,ax in enumerate(figures):
                img=ax.imshow(values[i,j,axes['method'].index('wpli')],vmin=0,vmax=1)
                ax.set(title='wPLI · '+axes['band'][j],xlabel='Target',ylabel='Source')
                fig.colorbar(img,ax=ax)
        fig.suptitle(str(condition))
        path = folder / f'{prefix}-{i+1}.png'
        fig.savefig(path, dpi=180)
        files.append(path)
    return files


def erp_table_rows(store, jid, cfg):
    """Measure the active, reviewed ERP waveforms without repeating epoching or aggregation."""
    import mne
    from ..measures.erp import channel_window_means, metric_windows
    from ..pipeline.intake import retype_channels
    from ..pipeline.overlap_epochs import condition_counts
    from ..export.dl import tensor_epochs

    epoch_id = store.active_id(jid, 'epochs')
    manifest = store.load_manifest(jid)
    review = store.load_review(jid, 'review_epochs')
    epoch = manifest.get(epoch_id)
    if not epoch or not (
        (review and review.decision in {'accept', 'modify'} and review.applied.get('artifact_id') == epoch_id)
        or (not review and epoch.meta.get('epoch_review'))
    ):
        raise ValueError('reviewed_epochs_required')
    epochs = tensor_epochs(store, jid)
    counts = {key: n for key, n in condition_counts(epochs).items() if n}
    times = epochs.times
    windows = metric_windows(cfg)
    identity = cfg.get('identity') or {}
    seen = set()
    for art in manifest.by_kind('evoked'):
        if art.meta.get('superseded') or epoch_id not in art.parents or art.step != 'erp':
            continue
        path = store.job_dir(jid) / 'work' / art.path
        if sha256_file(path) != art.sha256:
            raise ValueError('evoked_hash_mismatch')
        ev, = mne.read_evokeds(path, verbose='ERROR')
        condition = ev.comment
        if (condition in seen or condition not in counts or art.meta.get('condition') != condition
                or art.meta.get('n_epochs') != counts[condition]):
            raise ValueError('erp_condition_mismatch')
        seen.add(condition)
        retype_channels(ev)
        ev.pick('eeg', exclude='bads')
        # Evoked FIF stores the first time as a float. Use the parent sample grid so
        # reloading cannot move the first sample of an inclusive window outside it.
        if ev.times.shape != times.shape or not np.allclose(ev.times, times, rtol=0, atol=0.01/epochs.info['sfreq']):
            raise ValueError('erp_time_grid_mismatch')
        if any(not times[0] <= lo < hi <= times[-1] or not np.any((times >= lo) & (times <= hi))
               for lo, hi in windows.values()):
            raise ValueError('metric_window_outside_epochs')
        for channel, name, value in channel_window_means(ev.data * 1e6, ev.ch_names, times, windows):
            if not np.isfinite(value):
                raise ValueError('invalid_erp_amplitude')
            lo, hi = windows[name]
            yield dict(subject_id=identity.get('subject_id'), job_id=jid, task=cfg.get('task'),
                       condition=condition, channel=channel, window=name, start_ms=lo*1000, end_ms=hi*1000,
                       n_trials=counts[condition], aggregator=art.meta.get('aggregator'), mean_uv=value,
                       epochs_id=epoch_id, evoked_id=art.artifact_id)
    if not seen or seen != set(counts):
        raise ValueError('missing_erp_waveforms')


def materialize(ws,jobs,kind,directory,options):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    if kind == 'feature_table_csv' and all(not ws.store.load_config(j).get('feature_operators') for j in jobs):
        rows = [row for jid in jobs for row in erp_table_rows(ws.store, jid, ws.store.load_config(jid))]
        path = directory / 'erp-metrics.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return {'files': [{'path': str(path), 'sha256': sha256_file(path), 'kind': 'csv'}]}
    studies=StudyStore(ws.store)
    paths,rows=[],[]
    for idx,jid in enumerate(jobs,1):
        cfg=ws.store.load_config(jid)
        review=ws.store.load_review(jid,'review_epochs')
        if not review or review.decision not in {'accept','modify'}:
            raise ValueError('reviewed_epochs_required')
        study=studies.create([dict(job_id=jid,identity=cfg.get('identity'),task=cfg.get('task'))])['id']
        operators=cfg.get('feature_operators',{})
        selected=operators if kind=='feature_table_csv' else {KINDS[kind]:operators.get(KINDS[kind])}
        if not selected or any(params is None for params in selected.values()):
            raise ValueError('missing_feature_spec')
        for op,params in selected.items():
            table=run_study_tool(studies,op,study,spec=params)
            payload=table['payload']
            if kind=='feature_table_csv':
                rows.extend(payload['rows'])
            else:
                for ref in payload['features']:
                    data=FeatureResult.load(studies.root/study/'features',ref)
                    paths.extend(render(data,kind,directory,f'{idx}-{ref[:12]}',options))
    if rows:
        path=directory/'features.csv'
        columns=['subject_id','record_id','condition','roi','method','window_name','band','unit','value','flags']
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return {'files':[{'path':str(p),'sha256':sha256_file(p),'kind':p.suffix[1:]} for p in paths]}
