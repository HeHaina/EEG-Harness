"""Regression tests spanning V3 approval, rework, interruption and delivery boundaries."""
import json
from pathlib import Path

import pytest

from eeg_harness.agent import llm
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.plan_composer import materialize_session_deliverables
from eeg_harness.cli import _service
from eeg_harness.runtime.agent_loop import confirm_plan
from eeg_harness.runtime.coordinator import SessionCoordinator
from eeg_harness.runtime.decisions import create_card
from eeg_harness.runtime.guards import GuardError, check_plan
from eeg_harness.runtime.trajectory import export_verified
from eeg_harness.runtime.turn_tools import TurnTools
from eeg_harness.runtime.unified_loop import run_queued_turn
from eeg_harness.runtime.verifier import research_goal
from test_minimal_cost_rework import _make_erp_fif, _run_completed_wideband_erp_job


@pytest.fixture
def mounted(tmp_path):
    paths = [_make_erp_fif(tmp_path / 'data' / task / subject / f'{subject}_{task}-raw.fif', seed=i)
             for i, (task, subject) in enumerate([('gonogo', 'S03'), ('1back', 'S27')])]
    _, ws = _service(tmp_path / 'ws')
    sid = ws.sessions.create()['session_id']
    ws.sessions.update_draft(sid, input=str(tmp_path / 'data'), worklist_paths=list(map(str, paths)))
    ctrl = SessionCoordinator(ws, sid)
    ctrl.change('runtime.enabled', lambda s, _: s.update(planner_version=3))
    return ws, sid, ctrl, paths


def test_scoped_initial_plan_and_intake_evidence(mounted):
    ws, sid, ctrl, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', '只处理 gonogo')['message_id']
    tools = TurnTools(ws, sid, '只处理 gonogo', mid)
    subjects = [dict(subject=r['subject_handle'], tasks=[dict(task=r['task_hint'], record=r['record'],
                event_map={'target': ['11'], 'standard': ['22']})]) for r in tools.records]
    with pytest.raises(GuardError, match='unknown_subject'):
        tools.configure_study(subjects=[dict(subjects[0], subject='SUBJ-99')])
    extra = dict(subjects[0], subject='SUBJ-99')
    tools.registry.table['SUBJ']['previous-mount'] = extra['subject']
    with pytest.raises(GuardError, match='unknown_subject') as conflict:
        tools.configure_study(subjects=[*subjects, extra])
    assert conflict.value.receipt['requested_count'] == 3
    assert conflict.value.receipt['available'] == sorted(s['subject'] for s in subjects)
    assert not ctrl.snapshot().get('agent_study')
    with pytest.raises(GuardError, match='unknown_record'):
        tools.configure_study(subjects=subjects, excluded_records=[dict(record='REC-99', reason='bad')])
    with pytest.raises(GuardError, match='incomplete_study_mapping') as missing:
        tools.configure_study(subjects=subjects[:1])
    assert missing.value.receipt['records'] == [tools.records[1]['record']]
    tools.configure_study(subjects=subjects)
    raw = dict(analysis_goal='erp', epoching=dict(qc_threshold_uv=80), deliverables=['erp_figures'])
    blocked = [dict(row, qc_blocking_codes=['unit_calibration_required']) for row in tools.records]
    with pytest.raises(GuardError, match='signal_qc_blocked') as qc:
        check_plan(raw, blocked, dict(subjects=subjects))
    assert [item['record'] for item in qc.value.receipt['blocked']] == [r['record'] for r in blocked]
    tools.propose_pipeline('task', 'compose', raw, target_tasks=['gonogo'])
    pending = ctrl.snapshot()['proposed_plan']
    assert len(pending['selected_records']) == 1
    assert pending['spec']['skip_intake_gate'] and pending['spec']['epoching']['qc_mode'] == 'fixed'
    with pytest.raises(GuardError, match='human_gate_mandatory'):
        check_plan(dict(raw, skip_intake_gate=True), tools.records, {})
    assert not check_plan(raw, [dict(tools.records[0], qc_status='unknown')], dict(subjects=subjects))['skip_intake_gate']
    result = confirm_plan(ws, sid, pending)
    assert len(result['runs']) == 1
    job = result['runs'][0]['job_id']
    assert ws.store.load_plan(job).input_root == str(paths[0])
    ws.runner.run_to_next_gate(job)
    assert ws.store.load_review(job, 'review_ica').decision == 'pending'
    assert 'plan_confirmed' in ws.sessions.get(sid)['agent_ledger'][-1]['content']


def test_queued_turn_retains_identity_and_expires_old_card(mounted, monkeypatch):
    ws, sid, ctrl, _ = mounted
    create_card(ws.sessions, sid, dict(questions=[dict(id='x', question='确认？', options=[dict(id='a', label='A')])]))
    mid = ctrl.enqueue('先核对数据，再决定怎么处理', use_model=True)
    assert ctrl.checkpoint('before_step')
    assert ctrl.pending_turn()['id'] == mid
    def model(messages, **kwargs):
        if messages[-1]['role'] == 'tool':
            return dict(content='已核对。')
        return dict(content='正在核对。', reasoning_content='synthetic provider field',
                    tool_calls=[dict(function=dict(name='inspect_workspace', arguments='{}'))])
    monkeypatch.setattr(llm, 'chat', model)
    assert run_queued_turn(ws, sid, mid)['user_message_id'] == mid
    assert not run_queued_turn(ws, sid, mid)
    session = ws.sessions.get(sid)
    assert session['pending_cards'][0]['status'] == 'expired'
    assert len([m for m in session['messages'] if m['role'] == 'user']) == 1
    assert '正在核对。' in [m['content'] for m in session['agent_ledger']]
    assert 'synthetic provider field' not in json.dumps(session['agent_ledger'])
    assert not export_verified(ws, sid)


def test_verified_outputs_and_batch_actions(mounted, monkeypatch):
    ws, sid, ctrl, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', 'ERP')['message_id']
    jobs = [_run_completed_wideband_erp_job(ws, sid, path, path.parent.name, path.parent.parent.name, mid) for path in paths]
    ws.sessions.update_draft(sid, requested_deliverables=['erp_figures', 'tensor'])
    assert any('review_ica' in m['content'] and 'remove' in m['content'] for m in ws.sessions.get(sid)['agent_ledger'])
    monkeypatch.setattr(llm, 'is_configured', lambda: True)
    def model(messages, **kwargs):
        if messages[-1]['role'] == 'tool':
            return dict(content='已更新绘图参数。')
        args = dict(changes={}, plot_options=dict(channel='Cz', tmin_ms=-100, tmax_ms=400))
        return dict(tool_calls=[dict(function=dict(name='update_deliverables', arguments=json.dumps(args)))])
    monkeypatch.setattr(llm, 'chat', model)
    assert run_chat_turn(ws, sid, '波形图改为Cz，范围 -100 到400 ms', use_model=True)['mode']=='cohort_updated'
    assert not research_goal(ws, sid)['verified_pass']
    materialize_session_deliverables(ws, sid)
    goal = research_goal(ws, sid)
    assert goal['verified_pass'], goal['gaps']
    assert not export_verified(ws, sid)
    tools = TurnTools(ws, sid, '补复现脚本', mid)
    assert tools.header()['goal']['verified_files']['erp_figures'] == {'svg': 2, 'png': 2}
    receipt = tools.update_deliverables({'mne_script': 'pending'})
    assert not receipt['verified_pass'] and 'missing_output:mne_script' in receipt['gaps']
    tools.update_deliverables({'mne_script': 'cancelled'})
    assert len((ws.store.root / '_trajectories' / 'sft_gold.jsonl').read_text('utf8').splitlines()) == 1
    svg = next(Path(f['path']) for f in ctrl.snapshot()['materialized_items']['erp_figures']['outputs'] if f['path'].endswith('.svg'))
    svg.write_text('changed', encoding='utf8')
    assert 'invalid_output:erp_figures' in research_goal(ws, sid)['gaps']
    assert 'erp_figures' not in tools.header()['goal']['verified_files']
    assert tools.inspect_ledger('deliverables')['erp_figures'] == 'stale'
    tools = TurnTools(ws, sid, '±80 µV', mid)
    selection = [row['slot'] for row in tools.slots]
    tools.propose_pipeline('slots', 'append', dict(operator='extract_spectral', parameters={}, format='csv'), target_slots=selection)
    assert set(ctrl.snapshot()['followup_proposal']['jobs']) == set(jobs)
    tools.propose_pipeline('slots', 'patch', dict(epoch_qc_uv=80, epoch_qc_mode='adaptive'), target_slots=selection)
    pending = ctrl.snapshot()['followup_proposal']
    assert pending['args']['patch']['epoch_qc_mode'] == 'fixed'
    assert len(run_chat_turn(ws, sid, '执行已确认方案 ' + pending['id'], use_model=False)['runs']) == 2
    assert 'action_confirmed' in ws.sessions.get(sid)['agent_ledger'][-1]['content']


def test_resume_erp_table_from_reviewed_waveforms(mounted):
    import mne
    import numpy as np
    import pandas as pd
    from eeg_harness.core.objects import sha256_file
    from eeg_harness.runtime.decisions import supersede_pending_cards

    ws, sid, ctrl, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', 'ERP')['message_id']
    job = _run_completed_wideband_erp_job(ws, sid, paths[0], 'S03', 'gonogo', mid)
    ws.sessions.update_draft(sid, requested_deliverables=['erp_figures', 'feature_table_csv'])
    tools = TurnTools(ws, sid, '先只交图', mid)
    tools.update_deliverables({'feature_table_csv': 'deferred'})
    materialize_session_deliverables(ws, sid)
    first = ctrl.snapshot()['materialized_items']
    assert set(first) == {'erp_figures'}
    directory = ws.store.job_dir(job)
    events = sha256_file(directory / 'events.jsonl')
    epoch = ws.store.active_id(job, 'epochs')
    receipt = tools.update_deliverables({'feature_table_csv': 'pending'})
    assert not receipt['table_plan']['requires_additional_operator']
    create_card(ws.sessions, sid, dict(questions=[dict(id='window', question='窗口', options=[dict(id='a', label='A')])]))
    assert materialize_session_deliverables(ws, sid) is None
    supersede_pending_cards(ws.sessions, sid)
    materialize_session_deliverables(ws, sid)
    items = ctrl.snapshot()['materialized_items']
    assert items['erp_figures'] == first['erp_figures']
    assert ws.store.active_id(job, 'epochs') == epoch
    assert sha256_file(directory / 'events.jsonl') == events
    table = pd.read_csv(items['feature_table_csv']['outputs'][0]['path'])
    assert len(table) == 2 * 8 * 2 and set(table.n_trials) == {10}
    assert set(table.epochs_id) == {epoch}
    for artifact in ws.store.load_manifest(job).by_kind('evoked'):
        ev, = mne.read_evokeds(directory / 'work' / artifact.path, verbose=False)
        for row in table[table.evoked_id == artifact.artifact_id].itertuples():
            assert ev.comment == row.condition
            lo, hi = {'early': (0, .3), 'late': (.3, .6)}[row.window]
            first, last = ev.time_as_index([lo, hi], use_rounding=True)
            raw_uv = ev.data[ev.ch_names.index(row.channel), first:last + 1] * 1e6
            assert len(raw_uv) == 76
            assert row.mean_uv == pytest.approx(np.mean(raw_uv))
    tools.update_deliverables({'feature_table_csv': 'deferred'})
    materialize_session_deliverables(ws, sid)
    tools.update_deliverables({'feature_table_csv': 'pending'})
    materialize_session_deliverables(ws, sid)
    assert ctrl.snapshot()['deliverables']['feature_table_csv']['status'] == 'fresh'
    assert ctrl.snapshot()['materialized_items'] == items
    assert research_goal(ws, sid)['verified_pass']


def test_source_review_is_persistent_and_scoped_to_mount(mounted, monkeypatch):
    from eeg_harness.application.worklist import Worklist
    ws, sid, _, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', '待核')['message_id']
    tools = TurnTools(ws, sid, '待核', mid)
    records = [r['record'] for r in tools.records]
    with pytest.raises(GuardError, match='unknown_record'):
        tools.hold_sources([records[0], 'REC-99'])
    monkeypatch.setattr(llm, 'is_configured', lambda: True)
    evidence = tools.inspect_sources(records[::-1])
    assert evidence['records'] == records[::-1]
    assert evidence['common_normalized_eeg'] > 0 and evidence['same_file_hash'] is False
    assert evidence['same_code_sequence'] and evidence['max_onset_delta_ms'] == 0
    assert not tools.header()['pending_source_groups']
    call = dict(name='hold_sources', arguments=json.dumps(dict(records=records)))
    monkeypatch.setattr(llm, 'chat', lambda *args, **kwargs: dict(tool_calls=[dict(function=call)]))
    result = run_chat_turn(ws, sid, '这两份登记来源待核', use_model=True)
    assert result['mode'] == 'sources_held'
    assert not ws.sessions.get(sid)['runs']
    worklist = Worklist(ws.store.root)
    worklist.rebuild()
    first = worklist.review_sources(paths)
    assert worklist.review_sources(paths[::-1]) == first
    assert len(worklist.rows()) == 2 and not any(r['pseudo_id'] for r in worklist.rows())
    assert tools.header()['pending_source_groups'] == [records]
    with pytest.raises(GuardError, match='source_identity_pending'):
        tools.propose_pipeline('cohort', 'compose', {'analysis_goal': 'erp'})
    with pytest.raises(ValueError):
        ws.create_executions(sid, 'ERP', guided=True)
    with pytest.raises(ValueError):
        worklist.review_sources([paths[0], paths[1].parent])
    with pytest.raises(ValueError):
        worklist.review_sources([paths[0], paths[1].parent], resolve=True)
    worklist.review_sources(paths, resolve=True)
    assert tools.header()['pending_source_groups'] == []
    ws.sessions.update_draft(sid, input=str(paths[0]), worklist_paths=[str(paths[0])])
    with pytest.raises(GuardError, match='mount_changed'):
        tools.hold_sources(records)


def test_source_review_blocks_prior_study_and_cli_export(mounted, tmp_path):
    from argparse import Namespace
    from eeg_harness.application.cohort_state import unique_subject_count
    from eeg_harness.application.worklist import Worklist
    from eeg_harness.cli import cmd_export
    from eeg_harness.core.study import StudyStore
    from eeg_harness.export.dl import export_dl, tensor_epochs
    ws, sid, _, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', 'ERP')['message_id']
    job = _run_completed_wideband_erp_job(ws, sid, paths[0], 'S03', 'gonogo', mid)
    studies = StudyStore(ws.store)
    members = [dict(job_id=job, identity={'subject_id': 'S03'})]
    study = studies.create(members)
    assert unique_subject_count(ws, sid) == 1
    worklist = Worklist(ws.store.root)
    worklist.review_sources(paths)
    assert unique_subject_count(ws, sid) == 0
    assert 'source_identity_pending' in research_goal(ws, sid)['gaps']
    with pytest.raises(ValueError):
        studies.create(members)
    with pytest.raises(ValueError):
        materialize_session_deliverables(ws, sid)
    with pytest.raises(ValueError, match='source_identity_pending'):
        tensor_epochs(ws.store, job)
    with pytest.raises(ValueError, match='source_identity_pending'):
        export_dl(studies, study['id'], dict(channels=['Cz'], sfreq=250, labels={'11': 0}))
    with pytest.raises(ValueError, match='source_identity_pending'):
        cmd_export(Namespace(workspace=ws.store.root, session=sid, job_id=job, type='tensor', out=tmp_path / 'out'))
    assert not (tmp_path / 'out').exists()
    worklist.review_sources(paths, resolve=True)
    assert unique_subject_count(ws, sid) == 1
    assert 'source_identity_pending' not in research_goal(ws, sid)['gaps']


def test_desktop_ica_retry_from_cli_preserves_receipt(mounted):
    from eeg_harness.application.sessions import submit_gate
    from eeg_harness.cli import build_parser, cmd_review_submit
    ws, sid, _, paths = mounted
    mid = ws.sessions.add_message(sid, 'user', 'ERP')['message_id']
    job = _run_completed_wideband_erp_job(ws, sid, paths[0], 'S03', 'gonogo', mid)
    from eeg_harness.cli import cmd_export
    import xml.etree.ElementTree as ET
    export = build_parser().parse_args([
        'export', '--workspace', str(ws.store.root), '--session', sid, '--job-id', job, '--type', 'plot',
        '--plot-options', json.dumps(dict(channel='Cz', tmin_ms=-100, tmax_ms=400)),
        '--out', str(ws.store.root / 'cz'),
    ])
    output = cmd_export(export)
    svg = next(item['path'] for item in output['files'] if item['path'].endswith('.svg'))
    meta = json.loads(ET.parse(svg).findtext('.//{*}description'))
    assert meta == dict(channel='Cz', channels=['Cz'], tmin_ms=-100, tmax_ms=400)
    ws.runner.undo_ica_removal(job)
    receipt = submit_gate(ws, sid, job, 'review_ica', 'modify', {'remove': []}, note='checked', advance=False)
    before = ws.sessions.get(sid)
    job_before = ws.store.load_job(job)
    args = ['review', 'submit', '--workspace', str(ws.store.root), '--session', sid, '--job-id', job,
            '--gate', 'review_ica', '--decision', 'modify', '--run', '--remove']
    result = cmd_review_submit(build_parser().parse_args(args))
    assert result['replayed'] and result['card_id'] == receipt['card_id']
    with pytest.raises(ValueError, match='stale_card'):
        cmd_review_submit(build_parser().parse_args(args + ['0']))
    assert ws.sessions.get(sid) == before
    assert ws.store.load_job(job) == job_before


def test_directed_intervals_are_scoped_and_do_not_use_reverse_gaps(mounted):
    ws, sid, _, _ = mounted
    mid = ws.sessions.add_message(sid, 'user', 'Check timing')['message_id']
    tools = TurnTools(ws, sid, 'Check timing', mid)
    direction = {'from': 'cue', 'to': 'response'}
    tools.records = [
        {'record': 'REC-01', 'event_histogram': {'cue': 2}, 'adjacent_events': {'pairs': [
            {'from': 'response', 'to': 'cue', 'count': 1, 'min_ms': 400, 'max_ms': 400},
            dict(direction, count=2, min_ms=120, max_ms=160)]}},
        {'record': 'REC-02', 'event_histogram': {'cue': 2}, 'adjacent_events': {'pairs': [
            dict(direction, count=1, min_ms=90, max_ms=90)]}},
        {'record': 'REC-03', 'adjacent_events': {'pairs': [], 'omitted_pairs': 1}},
    ]
    selected = tools.inspect_workspace('events', ['REC-01'], [direction])
    assert selected['directed_intervals'] == [dict(direction, observed_count=2, min_ms=120,
                                                    max_ms=160, incomplete_records=[])]
    combined = tools.inspect_workspace('events', event_pairs=[direction])
    assert combined['directed_intervals'] == [dict(direction, observed_count=3, min_ms=90,
                                                    max_ms=160, incomplete_records=['REC-02', 'REC-03'])]
    with pytest.raises(GuardError, match='unknown_record'):
        tools.inspect_workspace('events', ['REC-99'], [direction])


def test_review_only_turn_refuses_unrequested_pipeline_or_delivery(mounted, monkeypatch):
    from eeg_harness.runtime.unified_loop import run_turn, _turn_tools
    ws, sid, ctrl, _ = mounted
    attempts = []

    def chat(history, tools, **kwargs):
        attempts.append({tool['function']['name'] for tool in tools})
        if len(attempts) == 1:
            return {'tool_calls': [{'function': {'name': name, 'arguments': '{}'}}
                                   for name in ('propose_pipeline', 'update_deliverables')]}
        assert all(json.loads(item['content'])['error_code'] == 'outside_requested_scope'
                   for item in history[-2:])
        return {'content': '缺少已复核分段。'}

    monkeypatch.setattr(llm, 'chat', chat)
    run_turn(ws, sid, '只冻结已核对的队列，暂不做组间分析。')
    assert len(attempts) == 2 and not {'propose_pipeline', 'update_deliverables'} & attempts[0]
    assert not ctrl.snapshot().get('proposed_plan') and not ws.sessions.get(sid)['runs']
    assert 'propose_pipeline' in {t['function']['name'] for t in _turn_tools('只核对前两人，然后导出两人的图')}
    assert 'configure_study' in {t['function']['name'] for t in _turn_tools('只登记研究映射')}
