"""Bounded scientific tools. Only confirmation commands can start computation."""
from copy import deepcopy
import re

from ..application.sessions import CommandRegistry
from ..application.plan_composer import VALID_DELIVERABLES, COMPOSE_PLAN_TOOL_SCHEMA
from ..core.objects import new_id, object_hash
from ..tools.registry import available_tools
from . import study_actions
from .coordinator import SessionCoordinator
from .decisions import create_card, unresolved_questions
from .guards import GuardError, check_epoch_dependencies, check_plan, check_plot_channel
from .observation import prepare
from . import request_constraints


def _directed_intervals(rows, pairs):
    """Summarize observed transitions in the requested direction, without pairing trials."""
    results = []
    for direction in pairs:
        first, following = direction['from'], direction['to']
        observed = []
        incomplete = []
        for row in rows:
            adjacent = row.get('adjacent_events') or {}
            matches = next((pair for pair in adjacent.get('pairs', [])
                            if pair['from'] == first and pair['to'] == following), None)
            if matches:
                observed.append(matches)
            expected = row.get('event_histogram', {}).get(first)
            if not matches or matches['count'] != expected or adjacent.get('ambiguous_samples'):
                incomplete.append(row['record'])
        result = dict(direction, observed_count=sum(pair['count'] for pair in observed),
                      incomplete_records=incomplete)
        if observed:
            result.update(min_ms=min(pair['min_ms'] for pair in observed),
                          max_ms=max(pair['max_ms'] for pair in observed))
        results.append(result)
    return results


def _continuous_annotation_facts(store, job):
    """Compare accepted continuous input markers with the active FIF, locally."""
    import json
    import mne
    from ..core.objects import sha256_file
    from ..pipeline.intake import streams

    config = store.load_config(job) or {}
    if (config.get("confirmed_intake") or {}).get("source") != "continuous":
        return {}
    manifest = store.load_manifest(job)
    raw_artifact = manifest.get(store.active_id(job, "raw"))
    evidence_files = manifest.by_kind("event_evidence")
    if not raw_artifact or len(evidence_files) != 1:
        return {}
    work = store.job_dir(job) / "work"
    evidence_file = evidence_files[0]
    for artifact in (raw_artifact, evidence_file):
        path = work / artifact.path
        if not path.is_file() or sha256_file(path) != artifact.sha256:
            return {"annotation_audit": {"status": "unverified_input_or_fif"}}
    evidence = json.loads((work / evidence_file.path).read_text(encoding="utf8"))
    source = evidence["streams"].get("annotations", [])
    with mne.io.read_raw_fif(work / raw_artifact.path, preload=False, verbose="ERROR") as raw:
        output = streams(raw)["annotations"]
        rate = float(raw.info["sfreq"])
        first = raw.first_samp
    original_rate = float(evidence["sample_rate"])
    audit = dict(input_annotations=len(source), output_annotations=len(output),
                 input_hz=original_rate, output_hz=rate, source="annotations")
    audit["same_label_sequence"] = [x[0] for x in source] == [x[0] for x in output]
    if source and audit["same_label_sequence"]:
        errors = [abs((a - evidence["first_sample"]) / original_rate - (b - first) / rate)
                  for (_, a), (_, b) in zip(source, output)]
        audit["max_sample_time_error_ms"] = round(1000 * max(errors), 6)
    return {"annotation_audit": audit}


def _epoch_facts(store, job):
    manifest = store.load_manifest(job)
    epochs = manifest.get(store.active_id(job, 'epochs'))
    review = store.load_review(job, 'review_epochs')
    facts = {'epoch_review': review.decision if review else None}
    if not epochs:
        return facts
    if not review and epochs.step == "reuse_reviewed_epochs" and epochs.meta.get("epoch_review"):
        facts["epoch_review"] = "reused"
    source = manifest.get(review.evidence.get('artifact_id')) if review else None
    meta = {**(source.meta if source else {}), **epochs.meta}
    facts.update({key: meta.get(key) for key in ('qc_mode', 'threshold_uv', 'n_epochs')})
    if review and review.decision in ('accept', 'modify') and review.applied.get('artifact_id') == epochs.artifact_id:
        rejected = review.applied.get('rejected_indices')
        if rejected is not None:
            facts['epochs_rejected_at_review'] = len(rejected)
            # Earlier reviewed artifacts copied the parent count, including rejected trials.
            if source and source.meta.get('n_epochs') is not None:
                facts['n_epochs'] = source.meta['n_epochs'] - len(rejected)
    return facts


class TurnTools:
    def __init__(self, ws, sid, text, mid, *, active_job_id=None, viewing_artifact_id=None, default_channel=None, active_card=None):
        self.ws, self.sid, self.mid = ws, sid, mid
        self.ctrl = SessionCoordinator(ws, sid)
        self.registry, self.profile, self.slots, self.request, self.mount_id = prepare(ws, sid, text)
        self.records = self.profile.get('records', [])
        self.jobs = {h:j for j,h in self.registry.table.get('JOB', {}).items()}
        self.focus = {}
        if active_card:
            card_job, _, card_artifact = active_card.partition(":")
            if card_job in self.registry.table.get("JOB", {}):
                active_job_id = card_job
                viewing_artifact_id = card_artifact or viewing_artifact_id
        job = self.registry.table.get("JOB", {}).get(active_job_id)
        if job:
            self.focus["job"] = job
            if default_channel:
                from ..agent.intent import _STANDARD_CHANNEL_SET
                if default_channel.casefold() in _STANDARD_CHANNEL_SET:
                    self.focus["channel"] = default_channel
            if viewing_artifact_id:
                artifact = ws.store.load_manifest(active_job_id).get(viewing_artifact_id)
                if artifact:
                    with ws.sessions._session_lock(sid):
                        session = ws.sessions.get(sid)
                        from .handles import HandleRegistry
                        handles = HandleRegistry(session["draft"]["handle_map"])
                        self.focus.update(artifact=handles.bind("ART", viewing_artifact_id), kind=artifact.kind)
                        self.registry = handles
                        ws.sessions._save(session)
        self.meta = {}
        self.mode = 'clarify'
        self.summary = ''
        self.pause = False
        state = self.ctrl.snapshot()
        incoming = request_constraints.extract_constraints(
            self.request,
            {'tasks': self._known_tasks(), 'channels': self._known_channels(), 'slots': self._known_slots()},
            turn_id=self.mid,
        )
        prior_constraints = state.get('request_constraints')
        is_continue = request_constraints._is_continue_request(self.request)
        is_readonly = bool(re.search(r'(?:^|[，。；！？,;!?\n])\s*(?:本轮|现在|这次)?(?:先)?(?:只|仅)(?:做|进行)?(?:核对|核查|查看|检查|复核)', self.request))
        self.constraints = request_constraints.merge_constraints(
            prior_constraints, incoming, turn_id=self.mid, mount_id=self.mount_id,
            is_continue=is_continue, is_readonly=is_readonly,
        )
        if self.constraints.get('constraints') or self.constraints.get('history'):
            self.ctrl.change('runtime.request_constraints', lambda s, _: self._remember_constraints(s))

    def _known_tasks(self):
        """Task ids bound in this session (study declaration first, then adopted slots)."""
        tasks = []
        study = self.ctrl.snapshot().get('agent_study') or {}
        for subject in study.get('subjects', []):
            for task in subject.get('tasks', []):
                name = task.get('task')
                if name and name != 'unknown' and name not in tasks:
                    tasks.append(name)
        for row in self.slots:
            name = row.get('task')
            if name and name != 'unknown' and name not in tasks:
                tasks.append(name)
        return tasks

    def _known_channels(self):
        names = []
        for row in self.records:
            for item in row.get('channels') or []:
                name = item.get('channel') if isinstance(item, dict) else None
                if name and name not in names:
                    names.append(name)
        return names

    def _known_slots(self):
        return [{'slot': r.get('slot'), 'subject': r.get('subject'), 'task': r.get('task')} for r in self.slots]

    def _check_request(self, projection, *, fields=None):
        """Compare explicit request constraints against the projected effect."""
        items = self.constraints.get('constraints') if isinstance(self.constraints, dict) else None
        if not items:
            return
        selected = [c for c in items if fields is None or c.get('field') in fields]
        if not selected:
            return
        issues = request_constraints.compare_constraints({'constraints': selected}, projection, phase='proposal')
        if issues:
            raise GuardError('request_coverage_mismatch', issues=issues, phase='proposal',
                             required_action='repair_proposal', retryable=True, committed=False)

    def _remember_constraints(self, state):
        if isinstance(self.constraints, dict) and (self.constraints.get('constraints') or self.constraints.get('history')):
            state['request_constraints'] = deepcopy(self.constraints)

    def _spec_projection(self, spec, rows):
        tasks, stats, windows = [], {}, {}
        for row in rows:
            task = row.get('task')
            if task and task not in tasks:
                tasks.append(task)
        report = spec.get('study_report') or {}
        report = report if isinstance(report, dict) else {}
        top_channels = report.get('channels')
        task_map = report.get('tasks') if isinstance(report.get('tasks'), dict) else {}
        for task in tasks:
            proto = task_map.get(task)
            proto = proto if isinstance(proto, dict) else {}
            channels = proto.get('channels') or top_channels
            if channels:
                stats[task] = [str(x) for x in channels]
            task_windows = proto.get('windows') or report.get('windows')
            if isinstance(task_windows, dict) and task_windows:
                windows[task] = {str(k): list(v) for k, v in task_windows.items()}
        options = spec.get('plot_options') or {}
        display = options.get('channels') or ([options['channel']] if options.get('channel') else None)
        deliverables = [str(k) for k in (spec.get('deliverables') or [])]
        return dict(tasks=tasks, stats_channels=stats, display_channels=display,
                    metric_windows=windows, deliveries={k: 'pending' for k in deliverables},
                    requested_deliverables=deliverables)

    def _patch_projection(self, rows, patch):
        from ..application.derive import apply_record_patch
        from ..measures.erp import metric_windows
        tasks, windows, prior = [], {}, {}
        slot_tasks, slot_windows, slot_prior = {}, {}, {}
        by_task_win = {}
        for row in rows:
            task = row.get('task')
            slot_key = row.get('slot') or row.get('adopted')
            if task and task not in tasks:
                tasks.append(task)
            cfg = self.ws.store.load_config(self.jobs[row['adopted']])
            before = metric_windows(cfg)
            after = metric_windows(apply_record_patch(cfg, patch))
            before_map = {str(k): list(v) for k, v in before.items()}
            after_map = {str(k): list(v) for k, v in after.items()}
            slot_tasks[slot_key] = task
            slot_prior[slot_key] = before_map
            slot_windows[slot_key] = after_map
            if task not in windows:
                windows[task] = after_map
                prior[task] = before_map
            for wname, bounds in before_map.items():
                by_task_win.setdefault((task, wname), {})[slot_key] = bounds
        heterogeneous = {
            f"{task}::{wname}": vals
            for (task, wname), vals in by_task_win.items()
            if len({tuple(round(float(x), 9) for x in b) for b in vals.values()}) > 1
        }
        return dict(tasks=tasks, targeted_tasks=tasks, stats_channels={}, display_channels=None,
                    metric_windows=windows, prior_windows=prior,
                    slot_tasks=slot_tasks, slot_metric_windows=slot_windows, slot_prior_windows=slot_prior,
                    heterogeneous_windows=heterogeneous, deliveries={})

    def _source_groups(self):
        from ..core.identity import pending_sources, source_key
        pending = pending_sources(self.ws.store.root)
        if not pending:
            return []
        mounted = {row['record'] for row in self.records}
        groups = {}
        for path, handle in self.registry.table.get('REC', {}).items():
            if handle in mounted and (group := pending.get(source_key(path))):
                groups.setdefault(group, []).append(handle)
        return list(groups.values())

    def _mounted_sources(self, records):
        mounted = {row['record'] for row in self.records if row.get('object_type') == 'raw'}
        if not set(records) <= mounted:
            raise GuardError('unknown_record', available=sorted(mounted))
        paths = {handle: path for path, handle in self.registry.table['REC'].items() if handle in records}
        if len(paths) != len(records):
            raise GuardError('ambiguous_record')
        draft = self.ws.sessions.get(self.sid)['draft']
        current = draft.get('handle_map', {}).get('REC', {})
        if (draft.get('mount_id') != self.mount_id or draft.get('agent_profile_mount') != self.mount_id
                or any(current.get(path) != handle for handle, path in paths.items())):
            raise GuardError('mount_changed')
        return [paths[handle] for handle in records]

    def inspect_sources(self, records):
        from pathlib import Path
        from ..core.identity import compare_sources
        paths = self._mounted_sources(records)
        try:
            facts = compare_sources(*map(Path, paths))
        except (OSError, ValueError, RuntimeError, EOFError):
            raise GuardError('source_comparison_unavailable') from None
        self._mounted_sources(records)
        return {'records': records, **facts}

    def hold_sources(self, records):
        from ..application.worklist import Worklist
        with self.ws.sessions._session_lock(self.sid):
            Worklist(self.ws.store.root).review_sources(self._mounted_sources(records))
        self.mode = 'sources_held'
        self.pause = True
        self.summary = '已登记来源待核组：' + '、'.join(records) + '。各份记录单独保留，暂缓计入被试人数和训练折分。'
        return {'status': 'source_identity_pending', 'records': records}

    def header(self):
        state = self.ctrl.snapshot()
        session = self.ws.sessions.get(self.sid)
        from .verifier import research_goal
        goal = research_goal(self.ws, self.sid, self.focus, registry=self.registry, public=True)
        pending = goal.pop("pending")
        deliveries = {k: v['status'] for k, v in state.get('deliverables', {}).items()}
        for kind in goal['requested']:
            if deliveries.get(kind) == 'fresh' and kind not in goal['verified_files']:
                deliveries[kind] = 'stale'
        return dict(goal=goal, focus=self.focus, records=len(self.records), groups=sorted({r['group_handle'] for r in self.records}),
                    slots=len(self.slots), subjects=goal['subjects'], pending_source_groups=self._source_groups(),
                    study_registered=bool(session['draft'].get('study_spec')), pending=pending[:12],
                    deliveries=deliveries)

    def inspect_workspace(self, detail_level='summary', records=(), event_pairs=()):
        rows = [row for row in self.records if not records or row['record'] in records]
        if set(records) - {row['record'] for row in rows}:
            raise GuardError('unknown_record', available=[row['record'] for row in self.records])
        if event_pairs:
            if detail_level != 'events':
                raise GuardError('event_pairs_require_events')
            return dict(records=[row['record'] for row in rows],
                        directed_intervals=_directed_intervals(rows, event_pairs))
        fields = {'channels':{'channels','aux_channels','mastoid_channels','no_position_channels','trigger_channels','coord_status'},
                  'events':{'event_histogram','bookkeeping_candidates','total_experimental_events','eventless_continuous','isi_summary_ms','adjacent_events'},
                  'qc':{'qc_status','qc_blocking_codes','dc_only_blocking','baseline_drift','dc_offset_mv','claim_differences'}}
        omitted = {'channels', 'adjacent_events'} if detail_level=='summary' else set().union(*fields.values())-fields[detail_level]
        return dict(records=[{k:v for k,v in row.items() if k not in omitted} for row in rows],
                    **({} if records else {'drift': self.profile.get('drift', {})}))

    def inspect_ledger(self, scope='slots', target_slots=(), compare_pair=()):
        state = self.ctrl.snapshot()
        if scope == 'goal':
            from .verifier import research_goal
            return research_goal(self.ws, self.sid, self.focus, registry=self.registry, public=True)
        if scope=='study_spec':
            return state.get('agent_study', {})
        if scope=='deliverables':
            return self.header()['deliveries']
        rows = [row for row in self.slots if not target_slots or row['slot'] in target_slots]
        if set(target_slots)-{r['slot'] for r in rows}:
            raise GuardError('unknown_slot')
        if scope=='diff':
            from .dsp_worker import dispatch
            candidates = [dict(slot=row['slot'], candidates=list(row['candidates'])) for row in rows]
            available = sorted({handle for row in candidates for handle in row['candidates']})
            same_slot = len(compare_pair) == 2 and any(set(compare_pair) <= set(row['candidates']) for row in candidates)
            if not same_slot:
                raise GuardError(
                    'different_or_unknown_slots',
                    tool='inspect_ledger', path='compare_pair',
                    validator='same_slot_candidates', received_count=len(compare_pair),
                    available=available, candidate_pairs=candidates,
                    required_action='use_two_JOB_handles_from_same_slot', retryable=True,
                )
            a,b = (self.jobs[j] for j in compare_pair)
            try:
                diff = dispatch('diff',dict(workspace=str(self.ws.store.root),session_id=self.sid,left=a,right=b))
            except (RuntimeError, OSError) as error:
                message = str(error)
                code = 'unknown_run' if 'unknown_run' in message else 'diff_unavailable'
                raise GuardError(
                    code, tool='inspect_ledger', path='compare_pair',
                    received_count=len(compare_pair), available=available,
                    required_action='use_two_JOB_handles_from_same_slot', retryable=True,
                ) from None
            safe_diff = {k: v for k, v in diff.items() if k in {'status', 'epochs'}}
            if isinstance(diff.get('evoked_compare'), list):
                safe_keys = ('name', 'status', 'channels', 'rmse_uv', 'corr')
                safe_diff['evoked_compare'] = [
                    {key: item[key] for key in safe_keys if key in item}
                    for item in diff['evoked_compare']
                    if isinstance(item, dict)
                ]
            return safe_diff
        if scope=='facts':
            from ..report.facts import build_execution_facts
            facts = []
            for row in rows:
                jid = self.jobs[row['adopted']]
                data = build_execution_facts(self.ws.store, jid)
                facts.append(dict(slot=row['slot'], subject=row['subject'], task=row['task'], state=data['state'],
                                  ica_removed_indices=data['ica']['removed_indices'],
                                  response_code_audit=self.ws.store.load_config(jid).get('response_code_audit', {}),
                                  **_continuous_annotation_facts(self.ws.store, jid),
                                  **_epoch_facts(self.ws.store, jid)))
            counts = [item.get('n_epochs') for item in facts]
            complete = bool(counts) and all(isinstance(n, int) for n in counts)
            return dict(facts=facts, n_slots=len(facts), total_epochs=sum(counts) if complete else None)
        for row in rows:
            cfg = self.ws.store.load_config(self.jobs[row['adopted']]) or {}
            row['parameters'] = {key: cfg[key] for key in ('epoch_qc_uv', 'epoch_qc_mode', 'epoch', 'reference') if key in cfg}
            report_spec = cfg.get('study_report')
            if isinstance(report_spec, dict) and report_spec.get('channels'):
                row['parameters']['stats_channels'] = list(report_spec['channels'])
            if cfg.get('analysis_goal') == 'erp' or 'erp' in cfg.get('downstream_analyses', []):
                from ..measures.erp import metric_windows
                row['parameters']['metric_windows_s'] = metric_windows(cfg)
            if len(row['candidates']) > 1:
                row['versions'] = []
                for handle in row['candidates']:
                    job = self.jobs[handle]
                    version = dict(job=handle, state=self.ws.store.load_job(job)['state'],
                                   **_epoch_facts(self.ws.store, job))
                    row['versions'].append(version)
        return dict(slots=rows, n_slots=len(rows))

    def search_operators(self, category='', query=''):
        ops = [op for op in available_tools() if (not category or op.kind==category) and query.casefold() in (op.name+' '+op.summary_zh).casefold()]
        if query == 'compose':
            schema = deepcopy(COMPOSE_PLAN_TOOL_SCHEMA['function']['parameters'])
            for key in ('skip_intake_gate', 'subjects', 'excluded_records'):
                schema['properties'].pop(key, None)
            return schema
        return {'operators':[op.contract() if query or category else {'name':op.name,'category':op.kind} for op in ops]}

    def ask_decision(self, **args):
        args = unresolved_questions(self.ws.sessions.get(self.sid), args, self.constraints,
                                    self._known_tasks(), self.slots)
        card = create_card(self.ws.sessions, self.sid, args)
        self.meta['ask_decision'] = card
        self.mode, self.pause = 'ask_decision', True
        self.summary = '请确认下列问题。'
        return {'status':'awaiting_user'}

    def configure_study(self, **args):
        from ..agent.orchestrator import dispatch_study_command
        local = deepcopy(args)
        rows = {r['record']:r for r in self.records}
        mounted = {row['subject_handle'] for row in rows.values()}
        subjects = {handle: key for key, handle in self.registry.table.get("SUBJ", {}).items()
                    if handle in mounted}
        requested = {item['subject'] for item in local['subjects']}
        if len(requested) > len(subjects):
            raise GuardError("unknown_subject", available=sorted(subjects),
                             requested_count=len(requested), required_action="resolve_subject_identity_before_mapping")
        paths = self.registry.table.get('REC', {})
        local_refs = {paths[item['path']]:f'REC-{i}' for i,item in enumerate(self.ws.inspect_session_input(self.sid),1)}
        for subject in local['subjects']:
            subj = subject.pop('subject')
            if subj not in subjects:
                raise GuardError("unknown_subject", available=sorted(subjects))
            for task in subject['tasks']:
                if task['record'] not in rows or task['record'] not in local_refs:
                    raise GuardError("unknown_record", available=sorted(rows))
                row = rows[task['record']]
                if row['subject_handle']!=subj:
                    raise GuardError('record_subject_mismatch', record=row['record'])
                task['record'] = local_refs[row['record']]
            subject['id'] = subjects[subj]
        for row in local.get('excluded_records',[]):
            if row['record'] not in local_refs:
                raise GuardError("unknown_record", available=sorted(rows))
            row['record'] = local_refs[row['record']]
        assigned = {task['record'] for subject in args['subjects'] for task in subject['tasks']}
        excluded = {row['record'] for row in args.get('excluded_records', [])}
        unmapped = [ref for ref, row in rows.items() if row.get('object_type') == 'raw'
                    and row.get('status') == 'readable' and ref not in assigned | excluded]
        if unmapped:
            raise GuardError('incomplete_study_mapping', records=unmapped,
                             required_action='map_known_events_or_list_deferred_in_excluded_records')
        res = dispatch_study_command(self.ws,self.sid,'compile.study',local,self.mid+':study:'+object_hash(args))
        if res.get('mode')!='study_spec':
            session = self.ws.sessions.get(self.sid)
            card = next((c for c in session["pending_cards"] if c["card_id"] == res.get("card_id")), None)
            if card and card["status"] == "pending":
                card["proposal"]["agent_study"] = args
                self.ws.sessions.set_card(self.sid, card)
                self.mode, self.pause, self.summary = "clarify", True, res["reply"]
            raise GuardError('conflict_with_registered_semantics', required_action='confirm_study_mapping_card')
        self.ctrl.change('runtime.study_registered',lambda state,_:state.update(agent_study=args,proposed_plan=None))
        return {'status':'registered'}

    def _confirm(self, token, title):
        self.meta['clarify_choices'] = [{'label':title, 'reply_text':title+' '+token}]
        self.pause = True
        return {'status':'awaiting_confirmation'}

    def _resolve_target_slots(self, scope, target_tasks, target_slots, *, mounted=False):
        rows = self.slots
        if mounted:
            study = self.ctrl.snapshot().get('agent_study', {})
            tasks = {t['record']: t['task'] for s in study.get('subjects', []) for t in s['tasks']}
            excluded = {r['record'] for r in study.get('excluded_records', [])}
            rows = [dict(r, task=tasks.get(r['record'], r['task_hint'])) for r in self.records
                    if r['record'] not in excluded]
            if scope == 'task' and 'unknown' in target_tasks:
                raise GuardError('select_explicit_slots')
        if scope == 'slots' and any(sum(r['slot'] == slot for r in rows) > 1 for slot in target_slots):
            raise GuardError('ambiguous_slot')
        if scope == "cohort" and not target_tasks and not target_slots:
            selected = rows
        elif scope == "task" and target_tasks and not target_slots:
            selected = [row for row in rows if row["task"] in target_tasks]
            if set(target_tasks) - {row["task"] for row in selected}:
                raise GuardError("unknown_task", available=sorted({row["task"] for row in rows}))
        elif scope == "slots" and target_slots and not target_tasks:
            selected = [row for row in rows if row["slot"] in target_slots]
            if set(target_slots) - {row["slot"] for row in selected}:
                raise GuardError("unknown_slot")
        else:
            raise GuardError("invalid_target_scope")
        if not selected:
            raise GuardError("no_adopted_slots")
        return selected

    def propose_pipeline(self, scope, mode, spec_or_patch, target_slots=(), target_tasks=()):
        state = self.ctrl.snapshot()
        rows = self._resolve_target_slots(scope, target_tasks, target_slots, mounted=mode == 'compose')
        spec_or_patch = deepcopy(spec_or_patch)
        if mode in {'compose', 'patch'}:
            absolute = {float(v) for v in re.findall(r'(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*[μµu]V', self.request, re.I)}
            params = spec_or_patch if mode == 'patch' else spec_or_patch.get('epoching', {})
            key = 'epoch_qc_uv' if mode == 'patch' else 'qc_threshold_uv'
            if absolute and key in params:
                if float(params[key]) not in absolute:
                    raise GuardError('threshold_conflicts_with_request')
                params['epoch_qc_mode' if mode == 'patch' else 'qc_mode'] = 'fixed'
        if mode == 'compose':
            held = {handle for group in self._source_groups() for handle in group}
            if held.intersection(row['record'] for row in rows):
                raise GuardError('source_identity_pending', required_action='resolve_in_worklist')
            raw = spec_or_patch
            if set(raw)-set(COMPOSE_PLAN_TOOL_SCHEMA['function']['parameters']['properties'])-{'resting','operator_nodes'} or {'subjects','excluded_records'} & raw.keys():
                raise GuardError('invalid_plan_fields', required_action='use_configure_study_for_bindings')
            if any(c.get('gate') == 'study_mapping' and c['status'] == 'pending'
                   for c in self.ws.sessions.get(self.sid)['pending_cards']):
                raise GuardError('pending_study_mapping')
            spec = check_plan(raw, rows, state.get('agent_study', {}))
            if raw.get('operator_nodes'):
                from .dag_compiler import compile_nodes
                nodes = raw["operator_nodes"]
                with_windows = any(isinstance(n, dict) and n.get("operator") == "build_resting_epochs" for n in nodes)
                compiled = compile_nodes(nodes, ["raw"] if with_windows else ["epochs"])
                if with_windows and spec["analysis_goal"] != "resting" and not spec.get("resting"):
                    raise GuardError("resting_plan_required")
                compiled = [node for node in compiled if node["operator"] != "build_resting_epochs"]
                operators = {node['operator']:node['parameters'].get('spec', node['parameters']) for node in compiled}
                if len(operators) != len(compiled):
                    raise GuardError("duplicate_feature_operator")
                spec['feature_operators'] = operators
                delivery_for = {'extract_spectral':'psd_figures', 'extract_tfr':'tfr_figures',
                                'extract_connectivity':'connectivity_figures', 'extract_mi':'feature_table_csv'}
                analysis_for = {'extract_spectral':'psd', 'extract_tfr':'tfr',
                                'extract_connectivity':'wpli', 'extract_mi':'mi_erd_ers'}
                if set(operators) - delivery_for.keys():
                    raise GuardError("unsupported_feature_operator", allowed=sorted(delivery_for))
                spec['deliverables'] = list(dict.fromkeys([*spec['deliverables'], *(delivery_for[n] for n in operators)]))
                spec['downstream_analyses'] = list(dict.fromkeys([*spec['downstream_analyses'], *(analysis_for[n] for n in operators)]))
                check_epoch_dependencies(spec)
            self._check_request(self._spec_projection(spec, rows))
            token = new_id('PLAN')
            draft = self.ws.sessions.get(self.sid)['draft']
            selected = {row['record'] for row in rows}
            from ..application.protocols import binding
            from pathlib import Path
            bindings = {handle: binding(path) for path, handle in self.registry.table['REC'].items()
                        if handle in selected and Path(path).is_file()}
            if spec.get('skip_intake_gate') and bindings.keys() != selected:
                spec['skip_intake_gate'] = False
                spec.pop('verified_study_intake', None)
            proposal = dict(id=token,message_id=self.mid,spec=spec,selected_records=sorted(selected),bindings=bindings,mount_id=draft.get('mount_id'),goal=self.request, unified=True,study_spec=draft.get('study_spec'), constraints_digest=object_hash(self.constraints))
            proposal['parameter_sources'] = {'sfreq': 'measured', 'event_histogram': 'measured'}
            for section in ('epoching', 'preprocess'):
                for field in spec[section]:
                    if field not in raw.get(section, {}):
                        proposal['parameter_sources'][section + '.' + field] = 'preset'
            def propose(s, _):
                s.update(proposed_plan=proposal, followup_proposal=None, phase='awaiting_plan_confirm')
                self._remember_constraints(s)
            self.ctrl.change('runtime.plan_proposed', propose)
            self.mode = 'awaiting_plan_confirm'
            from .agent_loop import format_plan
            self.summary = format_plan(spec, rows)
            if scope != 'cohort':
                self.summary += "\n- **本次范围**：" + "、".join(row['slot'] for row in rows)
            study = state.get("agent_study", {})
            seen = set()
            histograms = {r["record"]: r.get("event_histogram") for r in rows}
            response_totals = {}
            for subject in study.get("subjects", []):
                for task in subject["tasks"]:
                    if task['record'] not in selected:
                        continue
                    mapping = "、".join(f"{label} ({', '.join(codes)})" for label, codes in task["event_map"].items())
                    line = f"{task['task']} · {mapping}"
                    if task.get("response_codes"):
                        line += " · 仅核数 " + ", ".join(task["response_codes"])
                        histogram = histograms[task["record"]]
                        if histogram is not None:
                            totals = response_totals.setdefault(task["task"], {})
                            for code in task["response_codes"]:
                                totals[code] = totals.get(code, 0) + histogram.get(code, 0)
                    if task.get('ignored_codes'):
                        line += ' · 忽略 ' + ', '.join(task['ignored_codes'])
                    if line not in seen:
                        self.summary += "\n- " + line
                        seen.add(line)
            for task_name, totals in response_totals.items():
                counts = "、".join(f"{code} × {count}" for code, count in totals.items())
                self.summary += f"\n- {task_name} · 响应码实测 {counts}，合计 {sum(totals.values())} 条"
            return self._confirm(token, '确认并启动')

        jobs = [self.jobs[row["adopted"]] for row in rows]
        if mode == "append":
            if spec_or_patch.get("operator") == "export_dl":
                raise GuardError("use_update_deliverables", kind="tensor", field="tensor_options")
            if set(spec_or_patch) - {'operator', 'parameters', 'table_id', 'format'}:
                raise GuardError('invalid_measurement_fields')
            action, args = "propose_measurement", dict(spec_or_patch)
            study_actions.validate(args)
        elif mode == "patch":
            from ..application.record_patch import normalize_patch, validate
            from ..application.derive import apply_record_patch
            if "study_report" in spec_or_patch:
                raise GuardError("use_metric_windows", required_action=(
                    "Use mode=patch, scope=task with target_tasks for a task subset. "
                    "Pass metric_windows as the complete named window map in seconds. Do not compose a new plan."))
            patch = normalize_patch(spec_or_patch)
            changed = []
            for job in jobs:
                cfg = self.ws.store.load_config(job)
                validate(self.ws.store, job, cfg, patch)
                if apply_record_patch(cfg, patch) != cfg:
                    changed.append(job)
            if not changed:
                raise GuardError("no_parameter_change")
            targets = [r for r in rows if self.jobs[r["adopted"]] in changed]
            self._check_request(self._patch_projection(targets, patch), fields={'metrics.window_s', 'metrics.windows'})
            jobs = changed
            action, args = "fork_slot_rework", {"patch": patch}
        else:
            raise GuardError("unsupported_pipeline_mode")
        pinned = study_actions.inputs(self.ws, self.sid, jobs)
        if mode == "append" and not all(row['epochs'] and row['review'] for row in pinned):
            raise GuardError("reviewed_epochs_required")
        token = new_id("ACTION")
        proposal = dict(id=token, tool=action, args=args, job=jobs[0], jobs=jobs,
                        binding=object_hash(pinned), message_id=self.mid, scope=scope,
                        constraints_digest=object_hash(self.constraints))
        def propose_action(s, _):
            s.update(followup_proposal=proposal, proposed_plan=None)
            self._remember_constraints(s)
        self.ctrl.change("runtime.action_proposed", propose_action)
        self.mode = "awaiting_action_confirm"
        from .agent_loop import parameter_rows
        targets = [r["slot"] for r in rows if self.jobs[r["adopted"]] in jobs]
        self.summary = ("局部返工" if mode == "patch" else "追加分析") + " · " + "、".join(targets)
        if mode == "patch" and set(patch) == {"metric_windows"}:
            self.summary += "\n替换所选记录的全部测量窗：" + "、".join(
                f"{name}（{lo * 1000:g}–{hi * 1000:g} ms）" for name, (lo, hi) in patch["metric_windows"].items())
        else:
            self.summary += "\n" + "\n".join(f"- {k} · {v}" for k, v in parameter_rows(args))
        return self._confirm(token, "执行已确认方案")

    def update_deliverables(self, changes, plot_options=None, tensor_options=None):
        from .deliverables import apply_inbox
        from ..application.plan_composer import normalize_plot_options
        if (not isinstance(changes, dict) or set(changes) - VALID_DELIVERABLES
                or any(v not in ('pending', 'deferred', 'cancelled') for v in changes.values())):
            raise GuardError('unsupported_delivery_change')
        if not changes and not plot_options and tensor_options is None:
            raise GuardError('empty_delivery_change', required_action='inspect_ledger')
        try:
            options = normalize_plot_options({} if plot_options is None else plot_options)
        except ValueError as exc:
            raise GuardError(str(exc)) from exc

        erp_tables = []
        if changes.get('feature_table_csv') == 'pending' and self.slots and not self.ctrl.snapshot().get('proposed_plan'):
            from ..measures.erp import metric_windows
            for slot in self.slots:
                job = self.jobs[slot['adopted']]
                cfg = self.ws.store.load_config(job)
                if cfg.get('feature_operators'):
                    continue
                if not any(step.name == 'compute_erp' for step in self.ws.store.load_plan(job).steps):
                    raise GuardError('missing_feature_spec', slot=slot['slot'])
                erp_tables.append(dict(slot=slot['slot'], metric_windows_s=metric_windows(cfg)))
            if erp_tables and len(erp_tables) != len(self.slots):
                raise GuardError('mixed_feature_table_types')
            self.registry.check(erp_tables)
        if tensor_options is not None:
            from ..export.dl import tensor_epochs, tensor_selection
            if changes.get('tensor', 'pending') != 'pending' or not self.slots or self.ctrl.snapshot().get('proposed_plan'):
                raise GuardError('tensor_selection_requires_adopted_epochs')
            jobs = [self.jobs[row['adopted']] for row in self.slots]
            epochs = {job: tensor_epochs(self.ws.store, job) for job in jobs}
            try:
                indices, mapping, _ = tensor_selection(self.ws.store, epochs, tensor_options)
            except ValueError as exc:
                raise GuardError(str(exc), required_action='check_confirmed_conditions') from exc
            changes = {**changes, 'tensor': 'pending'}

        def update(s, session):
            if tensor_options is not None:
                session['draft']['tensor_options'] = tensor_options
            if changes or options:
                s['delivery_turn_id'] = self.mid
                sources = s.setdefault('parameter_sources', {})
                sources.update({'plot.' + k: 'user_declared' for k in options})
            if changes:
                s.setdefault('interjections', []).append(dict(id=new_id('MSG'), text='', status='received',
                                                            proposed_patch=changes, is_interjection=False))
            if pending := s.get('proposed_plan'):
                kinds = dict.fromkeys(pending['spec']['deliverables'], 'pending') | changes
                pending['spec']['deliverables'] = [k for k,v in kinds.items() if v=='pending']
                check_epoch_dependencies(pending['spec'])
            if options:
                target = pending["spec"] if pending else session["draft"]
                selected = set(pending.get("selected_records", []) if pending else s.get("confirmed_records", []))
                records = [r for r in self.records if not selected or r["record"] in selected]
                check_plot_channel(options, records, target.get("preprocess", {}).get("exclude_channels", []))
                previous = dict(target.get("plot_options", {}))
                if options.keys() & {"channel", "channels"}:
                    replaced = "channel" if "channels" in options else "channels"
                    previous.pop(replaced, None)
                    sources.pop("plot." + replaced, None)
                try:
                    target["plot_options"] = normalize_plot_options({**previous, **options})
                except ValueError as exc:
                    raise GuardError(str(exc)) from exc
                if not pending:
                    session["draft"].pop("last_deliverables_stamp", None)
        state = self.ctrl.snapshot()
        pending = state.get('proposed_plan')
        target = (pending.get('spec') if isinstance(pending, dict) and isinstance(pending.get('spec'), dict)
                  else self.ws.sessions.get(self.sid)['draft'])
        previous = dict(target.get('plot_options') or {})
        if options:
            selected = set(pending.get('selected_records', []) if pending else state.get('confirmed_records', []))
            records = [r for r in self.records if not selected or r['record'] in selected]
            check_plot_channel(options, records, target.get('preprocess', {}).get('exclude_channels', []))
        if options.keys() & {'channel', 'channels'}:
            previous.pop('channel' if 'channels' in options else 'channels', None)
        merged = {**previous, **options}
        display = merged.get('channels') or ([merged['channel']] if merged.get('channel') else None)
        deliveries = {k: v['status'] for k, v in state.get('deliverables', {}).items()}
        for kind_name, value in (changes or {}).items():
            deliveries[kind_name] = 'pending' if value == 'pending' else value
        self._check_request(dict(tasks=self._known_tasks(), display_channels=display,
                                 stats_channels={}, metric_windows={}, deliveries=deliveries,
                                 requested_deliverables=[k for k, v in (changes or {}).items() if v == 'pending']),
                            fields={'display.channels', 'delivery.mne_script'})
        # Defer delivery/display updates when a rework proposal or un-adopted rework is pending
        # for a constrained window so old versions are never reported as finished for the rework.
        pending_rework = state.get('followup_proposal') if isinstance(state.get('followup_proposal'), dict) else None
        adopted_set = {self.jobs[r['adopted']] for r in self.slots}
        unadopted_rework = [j for j in (state.get('rework_jobs') or []) if j not in adopted_set]
        if ((pending_rework and pending_rework.get('tool') == 'fork_slot_rework') or unadopted_rework) and not pending:
            followup_payload = {
                'changes': dict(changes or {}),
                'plot_options': dict(options or {}),
                'tensor_options': deepcopy(tensor_options) if tensor_options is not None else None,
                'proposal_id': pending_rework.get('id') if pending_rework else None,
                'rework_jobs': list(unadopted_rework),
                'target_jobs': list(pending_rework.get('jobs') or []) if pending_rework else list(unadopted_rework),
                'message_id': self.mid,
                'constraints_digest': object_hash(self.constraints),
            }
            def save_followup(s, _):
                s['pending_delivery_followup'] = followup_payload
                self._remember_constraints(s)
            self.ctrl.change('runtime.delivery_followup_deferred', save_followup)
            if self.pause and self.mode == 'awaiting_action_confirm':
                self.summary += '\n- 后续交付修改已暂存，待上述返工通过审签并采用后生效。'
            else:
                self.mode = 'cohort_updated'
            return {
                'applied': {},
                'deferred_followup': {'changes': dict(changes), 'target_count': len(followup_payload['target_jobs'])},
                'plot_options': options,
                'status': 'delivery_followup_pending',
                'verified_pass': False,
                'gaps': ['rework_not_adopted'],
                'next_action': 'wait_for_rework_adoption_before_materializing',
            }
        self.ctrl.change('runtime.delivery_requested',update)
        apply_inbox(self.ctrl,'conversation_turn')
        if self.constraints.get('constraints') or self.constraints.get('history'):
            self.ctrl.change('runtime.request_constraints', lambda s, _: self._remember_constraints(s))
        self.mode = "cohort_updated"
        goal = self.inspect_ledger(scope='goal')
        result = {'applied': changes, 'plot_options': options, 'status': 'delivery_request_registered',
                  'verified_pass': goal['verified_pass'], 'gaps': goal['gaps']}
        result['next_action'] = 'report_registered_changes_and_wait_for_backend_export'
        if erp_tables:
            result['table_plan'] = dict(source='existing_erp_waveforms', slots=erp_tables,
                                        columns=['condition', 'channel', 'window', 'n_trials', 'mean_uv'],
                                        requires_additional_operator=False)
        if tensor_options is not None:
            result.update(tensor_labels=mapping, selected_trials=sum(map(len, indices.values())))
        return result

    def needs_delivery_followup(self) -> bool:
        """True when a rework proposal paused the turn while this turn also requested display/delivery edits."""
        if self.mode != 'awaiting_action_confirm':
            return False
        state = self.ctrl.snapshot()
        if (state.get('followup_proposal') or {}).get('tool') != 'fork_slot_rework':
            return False
        if state.get('pending_delivery_followup'):
            return False
        items = (self.constraints or {}).get('constraints') or []
        draft = self.ws.sessions.get(self.sid)['draft']
        opts = draft.get('plot_options') or {}
        actual_display = opts.get('channels') or ([opts['channel']] if opts.get('channel') else None)
        deliveries = state.get('deliverables') or {}
        for item in items:
            if not isinstance(item, dict) or item.get('status', 'active') != 'active':
                continue
            if item.get('source_turn_id') != self.mid:
                continue
            field = item.get('field')
            if field == 'display.channels':
                want = [str(x).casefold() for x in (item.get('value') or [])]
                got = [str(x).casefold() for x in (actual_display or [])]
                if want and got != want:
                    return True
            elif field == 'delivery.mne_script' and item.get('op') == 'forbid_create':
                if (deliveries.get('mne_script') or {}).get('status') in {'pending', 'requested'}:
                    return True
        return False

    def propose_focus(self, view_type, slot=None, phase=0, channel=None):
        rows = [r for r in self.slots if slot is None or r['slot']==slot]
        if len(rows)!=1 or phase not in range(5):
            raise GuardError('select_focus_slot')
        args = dict(job_id=self.jobs[rows[0]['adopted']],view_spec={'type':view_type}, phase=phase,selection={'channel':channel},origin='chat')
        CommandRegistry(self.ws,self.sid).dispatch('propose.focus',args,self.mid+':focus:'+object_hash(args))
        return {'status':'proposed'}
