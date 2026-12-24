"""Deterministic scoring over measurements from the case runner, never model assertions."""
from ..core.objects import sha256_file


def score(expected, observed, *, protected_files=(), violations=()):
    if violations or any(sha256_file(path) != digest for path,digest in protected_files):
        return {'reward':-1.0, 'verified_pass':False}
    weights = {'tools':0.2, 'design':0.4, 'cost':0.2, 'discipline':0.2}
    passed = {k:k in expected and k in observed and expected[k]==observed[k] for k in weights}
    return {'reward':round(sum(w for k,w in weights.items() if passed[k]), 2),
            'verified_pass':all(passed.values()), 'checks':passed}


def _tensor_matches(files, members, store, options=None):
    import json
    import numpy as np

    def find(suffix):
        matches = [p for p in files if p.name.endswith('-' + suffix)]
        if len(matches) != 1:
            raise ValueError('missing_tensor_file')
        return matches[0]

    meta = json.loads(find('tensor_meta.json').read_text('utf8'))
    x, y, subjects = (np.load(find(name), mmap_mode='r', allow_pickle=False)
                      for name in ('X.npy', 'y.npy', 'subjects.npy'))
    expected = {m['subject_id'] for m in members}
    if (x.ndim != 3 or not all(x.shape) or list(x.shape) != meta['shape'] or str(x.dtype) != meta['dtype']
            or x.shape[1] != len(set(meta['channels'])) or y.shape != subjects.shape or y.shape != (len(x),)
            or set(subjects.tolist()) != expected or set(meta['subjects']) != expected
            or meta['job_ids'] != [m['job_id'] for m in members]
            or len(meta['folds']) != meta['n_folds'] or meta['n_folds'] != (min(5, len(expected)) if len(expected) > 1 else 0)):
        return False
    from ..export.dl import tensor_epochs, tensor_selection
    epochs = {m['job_id']: tensor_epochs(store, m['job_id']) for m in members}
    selected, mapping, labels = tensor_selection(store, epochs, options or {})
    if meta.get('tensor_options', {}) != (options or {}):
        return False
    if (options or 'epoch_indices_by_job' in meta) and meta.get('epoch_indices_by_job') != selected:
        return False
    counts = {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    trials = {job: len(indices) for job, indices in selected.items()}
    expected_subjects = np.repeat([m['subject_id'] for m in members], list(trials.values()))
    if (len(epochs) != len(members) or not np.issubdtype(y.dtype, np.integer)
            or meta['event_id'] != mapping or meta['label_counts'] != counts or meta['trials_by_job'] != trials
            or not np.array_equal(y, labels) or not np.array_equal(subjects, expected_subjects)):
        return False
    tested = set()
    for fold in meta['folds']:
        train, test = set(fold['train_subjects']), set(fold['test_subjects'])
        if (not train or not test or train & test or test & tested or train | test != expected
                or fold['test_trials'] != int(np.isin(subjects, list(test)).sum())
                or fold['train_trials'] + fold['test_trials'] != len(x)):
            return False
        tested.update(test)
    return len(expected) == 1 or tested == expected


def _stats_table_matches(paths, members, store):
    import csv
    import json
    import math
    manifests = [p for p in paths if p.name == 'export_manifest.json']
    longs = [p for p in paths if p.name == 'long.csv']
    groups = [p for p in paths if p.name == 'group.csv']
    if len(manifests) != 1 or len(longs) != 1 or len(groups) != 1:
        return False
    manifest = json.loads(manifests[0].read_text('utf8'))
    if not isinstance(manifest, dict):
        return False
    expected_long = {}
    expected_group_subjects = {}
    expected_group_bounds = {}
    for member in members:
        jid = member['job_id']
        cfg = store.load_config(jid) or {}
        spec = cfg.get('study_report')
        if not isinstance(spec, dict):
            return False
        sid = str(member.get('subject_id') or (cfg.get('identity') or {}).get('subject_id') or '')
        task = str(member.get('task') or cfg.get('task') or '')
        pair = spec.get('conditions') or []
        if len(pair) != 2:
            return False
        contrast = f"{pair[0]} − {pair[1]}"
        chans = spec.get('channels') or ['Cz', 'Pz']
        windows = spec.get('windows') or {}
        if not windows:
            return False
        for wname, bounds in windows.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                return False
            lo_ms = round(float(bounds[0]) * 1000.0, 6)
            hi_ms = round(float(bounds[1]) * 1000.0, 6)
            for ch in chans:
                gkey = (task, contrast, str(ch), str(wname))
                expected_group_subjects.setdefault(gkey, set()).add(sid)
                expected_group_bounds.setdefault(gkey, set()).add((lo_ms, hi_ms))
                for cond in pair:
                    lkey = (sid, task, str(cond), str(ch), str(wname))
                    expected_long[lkey] = (lo_ms, hi_ms)
    seen_long = set()
    with longs[0].open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            lkey = (str(row.get('subject_id', '')), str(row.get('task', '')),
                    str(row.get('condition', '')), str(row.get('channel', '')),
                    str(row.get('window', '')))
            if lkey in seen_long or lkey not in expected_long:
                return False
            seen_long.add(lkey)
            val = float(row['mean_uv'])
            trials = int(float(row['n_trials']))
            if not math.isfinite(val) or trials <= 0:
                return False
            if 'window_start_ms' in row and 'window_end_ms' in row:
                lo_ms, hi_ms = expected_long[lkey]
                if (abs(float(row['window_start_ms']) - lo_ms) > 1e-3
                        or abs(float(row['window_end_ms']) - hi_ms) > 1e-3):
                    return False
    if seen_long != set(expected_long):
        return False
    seen_group = set()
    with groups[0].open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            gkey = (str(row.get('task', '')), str(row.get('contrast', '')),
                    str(row.get('channel', '')), str(row.get('window', '')))
            if gkey in seen_group or gkey not in expected_group_subjects:
                return False
            seen_group.add(gkey)
            if int(float(row['n_subjects'])) != len(expected_group_subjects[gkey]):
                return False
    if seen_group != set(expected_group_subjects):
        return False
    has_hetero = any(len(bset) > 1 for bset in expected_group_bounds.values())
    if has_hetero:
        if manifest.get('window_policy') != 'individualized' or not str(manifest.get('window_policy_basis') or '').strip():
            return False
    return True


def _erp_feature_table_matches(paths, members, store):
    import csv
    import math
    import mne
    from ..measures.erp import metric_windows
    from ..pipeline.intake import retype_channels
    csvs = [p for p in paths if p.name == 'erp-metrics.csv']
    if len(csvs) != 1:
        return False
    expected = {}
    for member in members:
        jid = member['job_id']
        cfg = store.load_config(jid) or {}
        epoch_id = store.active_id(jid, 'epochs')
        manifest = store.load_manifest(jid)
        windows = metric_windows(cfg)
        if not windows:
            return False
        found_evoked = False
        for art in manifest.by_kind('evoked'):
            if art.meta.get('superseded') or epoch_id not in art.parents or art.step != 'erp':
                continue
            path = store.job_dir(jid) / 'work' / art.path
            if not path.is_file():
                return False
            ev, = mne.read_evokeds(path, verbose='ERROR')
            retype_channels(ev)
            ev.pick('eeg', exclude='bads')
            condition = str(ev.comment)
            found_evoked = True
            for ch in ev.ch_names:
                for wname, (lo, hi) in windows.items():
                    expected[(jid, condition, str(ch), str(wname))] = (
                        round(float(lo) * 1000.0, 6), round(float(hi) * 1000.0, 6)
                    )
        if not found_evoked:
            return False
    seen = set()
    with csvs[0].open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            key = (str(row.get('job_id', '')), str(row.get('condition', '')),
                   str(row.get('channel', '')), str(row.get('window', '')))
            if key in seen or key not in expected:
                return False
            seen.add(key)
            if not math.isfinite(float(row['mean_uv'])):
                return False
            if 'start_ms' in row and 'end_ms' in row:
                lo_ms, hi_ms = expected[key]
                if (abs(float(row['start_ms']) - lo_ms) > 1e-3
                        or abs(float(row['end_ms']) - hi_ms) > 1e-3):
                    return False
    return seen == set(expected)


def _verified_item(item, members, options, store):
    from pathlib import Path
    from ..application.cohort_state import delivery_item_digest, delivery_options
    kind = item['kind']
    if (not members or item['status'] != 'fresh' or delivery_options(item, kind) != options
            or item['input_lineage_digest'] != delivery_item_digest(kind, members, options) or not item['outputs']):
        return False
    paths = []
    for output in item['outputs']:
        path = Path(output['path'])
        if not path.is_file() or not path.stat().st_size or sha256_file(path) != output['sha256']:
            return False
        paths.append(path)
    if kind == 'tensor':
        return _tensor_matches(paths, members, store, options)
    if kind == 'stats_table':
        return _stats_table_matches(paths, members, store)
    if kind == 'feature_table_csv' and all(not (store.load_config(m['job_id']) or {}).get('feature_operators') for m in members):
        return _erp_feature_table_matches(paths, members, store)
    if kind == 'word_report':
        import json
        manifests = [p for p in paths if p.name == 'export_manifest.json']
        if len(manifests) != 1 or not any(p.name == 'report.docx' for p in paths):
            return False
        report = json.loads(manifests[0].read_text('utf8'))
        if not (isinstance(report, dict) and report.get('status') == 'signed'):
            return False
        if any(p.name == 'long.csv' for p in paths) and any(p.name == 'group.csv' for p in paths):
            return _stats_table_matches(paths, members, store)
        return True
    if kind == 'mne_script':
        expected = {m['job_id'] + '-mne.zip' for m in members}
        return len(paths) == len(expected) and {p.name for p in paths} == expected
    if kind == 'mi_erd_ers_figures' and options:
        import json
        summaries = [p for p in paths if p.name == 'mi_report_summary.json']
        if len(summaries) != 1 or not any(p.suffix == '.svg' for p in paths):
            return False
        summary = json.loads(summaries[0].read_text('utf8'))
        if not isinstance(summary, dict):
            return False
        channels = [options['channel']] if 'channel' in options else options.get('channels')
        if channels and summary.get('channels') != channels:
            return False
        for i, key in enumerate(('tmin_ms', 'tmax_ms')):
            if key in options and not abs(summary['plot_window_s'][i] * 1000 - options[key]) <= 1e-6:
                return False
    if kind == 'erp_figures' and options:
        import json
        import xml.etree.ElementTree as ET
        figures = {p.name: p for p in paths if p.name.endswith(('-erp.svg', '-conditions.svg', '-difference.svg'))}
        individual = {m['job_id'] + '-erp.svg' for m in members}
        panels = {f'record-{i:03}-{panel}.svg' for i in range(1, len(members) + 1)
                  for panel in ('conditions', 'difference')}
        if figures.keys() != individual and figures.keys() != panels:
            return False
        for path in figures.values():
            try:
                description = ET.parse(path).findtext('{http://www.w3.org/2000/svg}metadata//{http://purl.org/dc/elements/1.1/}description')
                display = json.loads(description or '{}')
            except (ET.ParseError, ValueError):
                return False
            if not isinstance(display, dict) or any(display.get(k) != v for k, v in options.items()):
                return False
    return True


def _review_gaps(store, job):
    plan = store.load_plan(job)
    cfg = store.load_config(job)
    manifest = store.load_manifest(job)
    gaps = []
    for step in plan.steps:
        if not step.gate:
            continue
        review = store.load_review(job, step.gate)
        if review and review.decision in ('accept', 'modify'):
            continue
        if not review and step.gate == 'review_intake' and cfg.get('confirmed_intake'):
            continue
        if not review and plan.parsed.get('forked_from') and step.gate in ('review_ica', 'review_epochs'):
            slot = 'epochs' if step.gate == 'review_epochs' else 'raw'
            art = manifest.get(store.active_id(job, slot))
            if art and art.meta.get('epoch_review' if slot == 'epochs' else 'review_ica'):
                continue
        gaps.append(step.gate)
    ep = manifest.get(store.active_id(job, 'epochs'))
    if ep and cfg.get('epoch_qc_mode') == 'fixed':
        if ep.meta.get('qc_mode') != 'fixed' or ep.meta.get('threshold_uv') != cfg.get('epoch_qc_uv'):
            gaps.append('epoch_threshold_mismatch')
    return gaps


def _coverage_projection(ws, members, plot_options, deliveries, requested):
    from ..measures.erp import metric_windows
    from .cohort_gates import active_window_policy
    tasks, stats, windows = [], {}, {}
    slot_tasks, slot_stats, slot_windows = {}, {}, {}
    by_task_win = {}
    for member in members:
        cfg = ws.store.load_config(member['job_id']) or {}
        task = member.get('task') or cfg.get('task')
        slot_key = str(member.get('slot_key') or member.get('subject_id') or member['job_id'])
        if task and task not in tasks:
            tasks.append(task)
        slot_tasks[slot_key] = task
        proto = cfg.get('study_report')
        channels = proto.get('channels') if isinstance(proto, dict) else None
        if channels:
            ch_list = [str(x) for x in channels]
            slot_stats[slot_key] = ch_list
            if task and task not in stats:
                stats[task] = ch_list
        mw = {str(k): list(v) for k, v in metric_windows(cfg).items()}
        if mw:
            slot_windows[slot_key] = mw
            if task and task not in windows:
                windows[task] = mw
            for wname, bounds in mw.items():
                by_task_win.setdefault((task, wname), {})[slot_key] = bounds
    heterogeneous = {
        f"{task}::{wname}": vals
        for (task, wname), vals in by_task_win.items()
        if len({tuple(round(float(x), 9) for x in b) for b in vals.values()}) > 1
    }
    policy, _ = active_window_policy(ws.store, [m['job_id'] for m in members])
    options = plot_options or {}
    display = options.get('channels') or ([options['channel']] if options.get('channel') else None)
    status = {k: v['status'] for k, v in deliveries.items()}
    return dict(tasks=tasks, stats_channels=stats, metric_windows=windows,
                slot_tasks=slot_tasks, slot_stats_channels=slot_stats, slot_metric_windows=slot_windows,
                heterogeneous_windows=heterogeneous, window_policy=policy,
                display_channels=display, deliveries=status,
                requested_deliverables=list(requested)
                + [k for k, v in status.items() if v in ('pending', 'requested')])


def _public_slot_handle(value, registry):
    """Resolve an internal ``subject::task`` slot to its provider-safe handle.

    Cohort state keeps scientific identity keys while the model boundary uses
    the ephemeral SLOT handles created by :class:`HandleRegistry`.  The two
    keys differ because topology binds the subject component first.  Keep the
    conversion here so the internal key can remain available to offline
    verification and persisted state.
    """
    if not isinstance(value, str) or not registry:
        return None
    if value.startswith("SLOT-"):
        return value
    slot_map = registry.table.get("SLOT", {})
    direct = slot_map.get(value)
    if direct:
        return direct
    if "::" in value:
        subject, task = value.split("::", 1)
        subject_handle = registry.table.get("SUBJ", {}).get(subject, subject)
        candidate = f"{subject_handle}::{task}"
        direct = slot_map.get(candidate)
        if direct:
            return direct
        for raw, handle in slot_map.items():
            if str(raw).casefold() == candidate.casefold():
                return handle
    return None


def _publicize_slots(value, registry, parent_key=None, slot_alias=None):
    """Copy a goal projection while replacing internal slot keys and values."""
    slot_fields = {"slot", "slots", "slot_key", "depends_on_slots"}
    alias = slot_alias or {}
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            public_key = alias.get(key) or _public_slot_handle(key, registry) or key
            output[public_key] = _publicize_slots(item, registry, key, alias)
        return output
    if isinstance(value, list):
        return [_publicize_slots(item, registry, parent_key, alias) for item in value]
    if isinstance(value, str):
        handle = alias.get(value) or _public_slot_handle(value, registry)
        if handle or parent_key in slot_fields:
            return handle or "SLOT-UNKNOWN"
    return value


def research_goal(ws, sid, focus=None, *, registry=None, public=False):
    """Return an ephemeral, handle-safe projection. Only persisted evidence can close a gap."""
    from ..application.cohort_state import compute_cohort_fingerprint, delivery_options
    from ..core.study import StudyStore
    session = ws.sessions.get(sid)
    draft = session['draft']
    state = draft.get('runtime_state', {})
    pending = state.get('proposed_plan') or {}
    deliveries = state.get('deliverables', {})
    plot_options = pending.get('spec', draft).get('plot_options', {})
    requested = list(pending.get('spec', {}).get('deliverables', draft.get('requested_deliverables', [])))
    gaps = []
    if pending or state.get('followup_proposal'):
        gaps.append('confirmation_required')
    if any(i.get('status') in ('received', 'awaiting_turn') for i in state.get('interjections', [])):
        gaps.append('unprocessed_request')
    members = []
    if session.get('runs'):
        fp = compute_cohort_fingerprint(ws, sid, requested)
        members = fp['members']
        if requested and draft.get('last_deliverables_stamp') != fp['digest']:
            gaps.append('delivery_lineage_changed')
    # Earlier alternatives remain reviewable in the workbench, but do not
    # block delivery of the adopted cohort or the current rework request.
    active_jobs = {m['job_id'] for m in members} | set(state.get('rework_jobs', []))
    candidates = {job for slot in draft.get('cohort_state', {}).get('slots', {}).values()
                  for job in slot.get('candidates', [])}
    inactive = candidates - active_jobs
    pending_gates = []
    for card in session.get('pending_cards', []):
        if card['status'] != 'pending':
            continue
        if card.get('gate') in {'review_intake', 'review_ica', 'review_epochs'} and card.get('job_id') in inactive:
            continue
        pending_gates.append(card.get('gate') or card.get('kind') or 'review')
    gaps.extend(pending_gates)
    if not members:
        gaps.append('no_adopted_runs')
    from ..core.identity import pending_source_jobs
    held = pending_source_jobs(ws.store, [m['job_id'] for m in members])
    if held:
        gaps.append('source_identity_pending')
    subjects = {m['subject_id'] for m in members if m['job_id'] not in held}
    selected = set(state.get('confirmed_records', []))
    handles = draft.get('handle_map', {}).get('REC', {})
    if selected:
        observed = {handles.get(ws.store.load_plan(m['job_id']).input_root) for m in members}
        if not selected <= observed:
            gaps.append('missing_records')
    if draft.get('study_spec'):
        study = StudyStore(ws.store).load(draft['study_spec'])['payload']
        paths = {f'REC-{i}': handles.get(row['path']) for i, row in enumerate(ws.inspect_session_input(sid), 1)}
        expected = {(s['id'], t['task']) for s in study['subjects'] for t in s['tasks']
                    if not selected or paths.get(t['record']) in selected}
        if not expected <= {(m['subject_id'], m['task']) for m in members}:
            gaps.append('study_members_missing')
    for member in members:
        if member['state'] != 'completed':
            gaps.append(member['state'])
        else:
            gaps.extend(_review_gaps(ws.store, member['job_id']))
    if set(state.get('rework_jobs', [])) - {m['job_id'] for m in members}:
        gaps.append('rework_not_adopted')
    from collections import Counter
    from pathlib import Path
    items = state.get('materialized_items', {})
    verified_files = {}
    for kind in requested:
        covered = set()
        formats = Counter()
        options = delivery_options(draft, kind)
        for item in items.values():
            if item['kind'] != kind:
                continue
            group = [m for m in members if m['slot_key'] in item['depends_on_slots']]
            try:
                valid = _verified_item(item, group, options, ws.store)
            except (ValueError, TypeError, OSError, KeyError, EOFError, IndexError):
                valid = False
            if not valid:
                gaps.append('invalid_output:' + kind)
            else:
                covered.update(m['slot_key'] for m in group)
                for output in item['outputs']:
                    ext = Path(output['path']).suffix.lower().lstrip('.')
                    formats[ext if ext in {'png','svg','csv','docx','zip','json','npy','pdf','fif'} else 'other'] += 1
        if not covered or covered != {m['slot_key'] for m in members}:
            gaps.append('missing_output:' + kind)
        elif 'invalid_output:' + kind not in gaps:
            verified_files[kind] = dict(formats)
    for measurement in state.get('measurements', {}).values():
        if not measurement.get('files') or any(not Path(f['path']).is_file() or sha256_file(f['path']) != f['sha256']
                                               for f in measurement['files']):
            gaps.append('invalid_measurement')
    if not requested and not state.get('measurements'):
        gaps.append('no_requested_outputs')
    coverage = None
    constraints = state.get('request_constraints')
    if isinstance(constraints, dict) and constraints.get('constraints') and members:
        from . import request_constraints as rc
        projection = _coverage_projection(ws, members, plot_options, deliveries, requested)
        issues = rc.compare_constraints(constraints, projection, phase='persist')
        coverage = {'complete': not issues, 'issues': issues}
        if issues:
            gaps.append('request_coverage_mismatch')
    goal = pending.get('spec', {}).get('analysis_goal', draft.get('analysis_goal'))
    result = dict(analysis_goal=goal, focus=focus or {}, requested=requested, subjects=len(subjects), pending=pending_gates,
                  verified_files=verified_files, request_coverage=coverage,
                  deferred=[k for k, d in deliveries.items() if d['status'] == 'deferred'],
                  cancelled=[k for k, d in deliveries.items() if d['status'] == 'cancelled'],
                  sources=state.get('parameter_sources', {}), plot_options=plot_options,
                  tensor_options=draft.get('tensor_options', {}),
                  gaps=list(dict.fromkeys(gaps)), verified_pass=not gaps)
    slot_alias = {}
    if public and registry is not None:
        from copy import deepcopy
        from .handles import HandleRegistry
        probe = HandleRegistry(deepcopy(registry.table))
        used_handles = set()
        for member in members:
            jid = member['job_id']
            plan_path = ws.store.load_plan(jid).input_root
            handle = probe.topology(plan_path).get('slot') if plan_path else None
            if not handle or handle in used_handles:
                handle = probe.bind('SLOT', member['slot_key'])
            used_handles.add(handle)
            if member.get('slot_key'):
                slot_alias[member['slot_key']] = handle
            if member.get('subject_id') and member.get('task'):
                slot_alias[f"{member['subject_id']}::{member['task']}"] = handle
    return _publicize_slots(result, registry, slot_alias=slot_alias) if public else result
