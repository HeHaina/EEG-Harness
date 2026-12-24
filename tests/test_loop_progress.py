"""Loop progress detection and structured tool-validation errors (V3 batch 3)."""
from __future__ import annotations

import json

import pytest

from eeg_harness.agent import llm
from eeg_harness.runtime import request_constraints, tools_schema, trace, trajectory, verifier
from eeg_harness.runtime.turn_tools import TurnTools
from eeg_harness.runtime.decisions import answer_card
from eeg_harness.runtime.guards import GuardError
from eeg_harness.runtime.study_actions import validate as validate_measure
from eeg_harness.runtime.unified_loop import run_turn
from test_declaration_routing import conversation  # noqa: F401


def _trace_last(ws, sid):
    path = ws.sessions._path(sid).with_name('runtime_trace.jsonl')
    rows = [json.loads(line) for line in path.read_text('utf8').splitlines() if line.strip()]
    return rows[-1]


def test_identical_failing_call_is_deduped_and_loop_stops_early(conversation, monkeypatch):
    ws, sid, folder, _ = conversation
    rounds = []

    def model(messages, **kwargs):
        rounds.append(messages[-1])
        return {'tool_calls': [{'function': {'name': 'inspect_ledger',
                                             'arguments': json.dumps({'scope': 'bogus'})}}]}

    monkeypatch.setattr(llm, 'chat', model)
    result = run_turn(ws, sid, '查一下账本')
    assert len(rounds) == 3
    assert '已达上限' not in result['reply'] and '进展' in result['reply']
    assert json.loads(rounds[-1]['content'])['previous_error_code'] == 'invalid_tool_arguments'
    trace = _trace_last(ws, sid)['final_message']
    assert trace['stop_reason'] == 'no_progress'
    assert trace['deduplicated'] >= 2
    assert trace['tool_calls'] == 3


def test_budget_exhaustion_reports_stop_reason_and_round_count(conversation, monkeypatch):
    ws, sid, folder, _ = conversation
    queries = iter(['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta'])
    monkeypatch.setattr(TurnTools, 'search_operators', lambda self, query: {'operators': [{'name': query}]})

    def model(messages, **kwargs):
        query = next(queries, 'omega')
        if query == 'theta':
            assert any(m['role'] == 'system' and '剩余' in m['content'] and '1' in m['content']
                       for m in messages)
        return {'tool_calls': [{'function': {'name': 'search_operators',
                                             'arguments': json.dumps({'query': query})}}]}

    monkeypatch.setattr(llm, 'chat', model)
    result = run_turn(ws, sid, '查算子')
    assert '已达上限' in result['reply']
    trace = _trace_last(ws, sid)['final_message']
    assert trace['stop_reason'] == 'budget_exhausted'
    assert trace['rounds'] == 8
    assert trace['deduplicated'] == 0


def _call(name, **args):
    return {'function': {'name': name, 'arguments': json.dumps(args)}}


@pytest.mark.parametrize('operators,rounds', [([], 2), ([{'name': 'compute_erp'}], 3)])
def test_synonyms_need_new_evidence(conversation, monkeypatch, operators, rounds):
    ws, sid, *_ = conversation
    seen = []
    def search(self, query):
        seen.append(query)
        return {'operators': operators}
    monkeypatch.setattr(TurnTools, 'search_operators', search)
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: {
        'tool_calls': [_call('search_operators', query='query' + str(len(seen)))]})
    result = run_turn(ws, sid, '查一下能否逐试次截止')
    assert len(seen) == rounds and '已达上限' not in result['reply']
    assert _trace_last(ws, sid)['final_message']['stop_reason'] == 'no_progress'


def test_retry_after_registration_even_with_identical_arguments(conversation, monkeypatch):
    ws, sid, *_ = conversation
    calls = []
    def read(self, **kwargs):
        calls.append(1)
        if not self.ctrl.snapshot().get('agent_study'):
            raise GuardError('study_required', retryable=True)
        return {'status': 'registered'}
    def register(self, **kwargs):
        self.ctrl.change('runtime.study_registered', lambda s, _: s.update(agent_study={'subjects': [1]}))
        return {'status': 'registered'}
    monkeypatch.setattr(TurnTools, 'inspect_ledger', read)
    monkeypatch.setattr(TurnTools, 'configure_study', register)
    read_call = _call('inspect_ledger', scope='study_spec')
    registration = _call('configure_study', subjects=[dict(subject='SUBJ-01', tasks=[
        dict(task='erp', record='REC-01', event_map={'target': ['1']})])])
    responses = iter([{'tool_calls': [read_call, read_call, registration, read_call]}, {'content': '已核对。'}])
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: next(responses))
    run_turn(ws, sid, '登记后再核对')
    assert len(calls) == 2
    assert _trace_last(ws, sid)['final_message']['deduplicated'] == 1


def test_nonretryable_failure_can_retry_after_business_state_change(conversation, monkeypatch):
    ws, sid, *_ = conversation
    calls = []

    def blocked_read(self, **kwargs):
        calls.append('read')
        raise GuardError('fixed_block', retryable=False)

    def state_change(self, **kwargs):
        self.ctrl.change('test.state_changed', lambda s, _: s.update(agent_study={'changed': True}))
        return {'status': 'changed'}

    monkeypatch.setattr(TurnTools, 'inspect_ledger', blocked_read)
    monkeypatch.setattr(TurnTools, 'propose_focus', state_change)
    replies = iter([
        {'tool_calls': [
            _call('inspect_ledger', scope='facts'),
            _call('propose_focus', view_type='erp'),
            _call('inspect_ledger', scope='facts'),
        ]},
        {'content': '已记录。'},
    ])
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: next(replies))
    run_turn(ws, sid, '先核对，再更新状态后重试')
    assert calls == ['read', 'read']
    receipts = [json.loads(m['content']) for m in ws.sessions.get(sid)['agent_ledger'] if m['role'] == 'tool']
    assert [r.get('error_code') for r in receipts] == ['fixed_block', None, 'fixed_block']


def test_delivery_once_then_read_only_summary(conversation, monkeypatch):
    ws, sid, *_ = conversation
    call = _call('update_deliverables', changes={'tensor': 'pending'})
    rounds = []
    def model(messages, tools, **kwargs):
        rounds.append([t['function']['name'] for t in tools])
        if len(rounds) == 1:
            return {'tool_calls': [call, call]}
        return {'tool_calls': [_call('inspect_ledger', scope='deliverables'), call]}
    monkeypatch.setattr(llm, 'chat', model)
    result = run_turn(ws, sid, '补一份张量')
    assert len(rounds) == 2 and rounds[1] == ['inspect_ledger']
    assert '登记' in result['reply'] and '已达上限' not in result['reply']
    state = ws.sessions.get(sid)['draft']['runtime_state']
    assert len(state['interjections']) == 1
    ledger = ws.sessions.get(sid)['agent_ledger']
    receipts = [json.loads(m['content']) for m in ledger if m['role'] == 'tool']
    assert len(receipts) == 4 and receipts[2]['tensor'] == 'pending'
    assert receipts[1]['error_code'] == receipts[3]['error_code'] == 'delivery_already_registered'


def _question(key, label, **extra):
    return dict(id=key, question=label, options=[dict(id='yes', label='确认')], **extra)


def test_only_unresolved_decisions_and_changed_evidence(conversation):
    ws, sid, folder, _ = conversation
    env = TurnTools(ws, sid, f'"{folder}" 图只画 C3，统计 C3 和 C4，P300 窗改为 300–500 ms', 'm1')
    known = [_question('plot', '图要画哪些通道？'), _question('stats', '统计通道选哪些？'),
             _question('win', 'P300 时间窗是多少？')]
    other = _question('ref', '参考方式如何选择？')
    env.ask_decision(questions=known + [other])
    card = env.meta['ask_decision']
    assert card['questions'] == [other]
    answer_card(ws.sessions, sid, card['card_id'], {'ref': {'options': ['yes']}})
    again = TurnTools(ws, sid, '继续', 'm2')
    with pytest.raises(GuardError, match='decision_already_resolved'):
        again.ask_decision(questions=[dict(other, id='reference')])
    assert not again.pause
    conflict = _question('conflict', '图要画哪些通道？', category='declaration_conflict')
    again.ask_decision(questions=[conflict, _question('n2', 'N200 时间窗是多少？')])
    assert len(again.meta['ask_decision']['questions']) == 2
    ws.sessions.update_draft(sid, input=str(folder / 'sample-raw.fif'))
    changed = TurnTools(ws, sid, '继续', 'm3')
    changed.ask_decision(questions=[other])
    assert changed.pause


@pytest.mark.parametrize('reason', ['short_test', 'blind_test', 'proxy_review', 'rescue',
                                    'unbound', 'changed', 'incomplete', 'missing_coverage'])
def test_gold_requires_eligible_bound_turn(conversation, monkeypatch, reason):
    ws, sid, folder, _ = conversation
    if reason in {'short_test', 'blind_test', 'proxy_review', 'rescue'}:
        monkeypatch.setenv('EEG_HARNESS_RUN_PURPOSE', reason)
    monkeypatch.setattr(llm, 'chat', lambda messages, **kw: (
        {'content': '已登记'} if messages[-1]['role'] == 'tool' else
        {'tool_calls': [_call('update_deliverables', changes={'erp_figures': 'pending'},
                              plot_options={'channel': 'C3'})]}))
    run_turn(ws, sid, f'"{folder}" 图只画 C3')
    monkeypatch.delenv('EEG_HARNESS_RUN_PURPOSE', raising=False)
    root = ws.store.root / '_trajectories'
    path = root / 'sft_trajectories.jsonl'
    row = json.loads(path.read_text('utf8'))
    if reason == 'unbound':
        row.pop('request_binding', None)
        path.write_text(json.dumps(row) + '\n', 'utf8')
    with ws.sessions._session_lock(sid):
        session = ws.sessions.get(sid)
        session['draft']['last_deliverables_stamp'] = 'verified'
        if reason == 'changed':
            session['draft']['runtime_state']['request_constraints']['constraints'][0]['value'] = ['C4']
        ws.sessions._save(session)
    coverage = None if reason == 'missing_coverage' else {'complete': reason != 'incomplete', 'issues': []}
    monkeypatch.setattr(verifier, 'research_goal', lambda *a: {
        'verified_pass': True, 'request_coverage': coverage, 'verified_files': {'erp_figures': {'svg': 1}}})
    assert not trajectory.export_verified(ws, sid)
    assert not (root / 'sft_gold.jsonl').exists()


def test_new_trace_codes_are_whitelisted():
    codes = {'heterogeneous_metric_windows', 'delivery_followup_pending', 'stale_plan',
             'delivery_already_registered', 'decision_already_resolved', 'delivery_request_registered'}
    assert codes <= trace.VALUES


def test_direction_and_record_scope_survive_deduplication(conversation, monkeypatch):
    ws, sid, *_ = conversation
    calls = [_call('inspect_workspace', detail_level='events', records=[record],
                   event_pairs=[{'from': a, 'to': b}])
             for record in ['REC-01', 'REC-02'] for a, b in [('3', '13'), ('13', '3')]]
    replies = iter([*({'tool_calls': [c]} for c in calls), {'content': '已核对方向。'}])
    monkeypatch.setattr(TurnTools, 'inspect_workspace', lambda self, **kwargs: {'count': 0})
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: next(replies))
    assert run_turn(ws, sid, '核对两个方向')['reply'] == '已核对方向。'
    assert _trace_last(ws, sid)['final_message']['rounds'] == 5


def test_scoped_question_and_known_semantics(conversation):
    ws, sid, *_ = conversation
    env = TurnTools(ws, sid, '继续', 'm1')
    env.constraints = {'constraints': [dict(field='stats.channels', tasks=['oddball'], value=['Cz'])]}
    env.slots = [dict(slot='SLOT-01', task='oddball'), dict(slot='SLOT-02', task='flanker')]
    with ws.sessions._session_lock(sid):
        session = ws.sessions.get(sid)
        session['draft']['declared_semantics'] = {'reference': {'method': 'average'}}
        ws.sessions._save(session)
    known = _question('x', '选哪些通道？', field='stats.channels', tasks=['oddball'])
    unknown = dict(known, id='y', tasks=['flanker'])
    env.ask_decision(questions=[known, unknown, _question('ref', '参考方式？', field='reference')])
    assert env.meta['ask_decision']['questions'] == [unknown]


def test_empty_edit_does_not_lock_out_valid_write(conversation, monkeypatch):
    ws, sid, *_ = conversation
    replies = iter([{'tool_calls': [_call('update_deliverables', changes={}),
                                    _call('update_deliverables', changes={'tensor': 'pending'})]},
                    {'content': '张量已经全部完成。'}])
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: next(replies))
    result = run_turn(ws, sid, '导出张量')
    assert '全部完成' not in result['reply'] and '待交付' in result['reply']
    assert ws.sessions.get(sid)['draft']['requested_deliverables'] == ['tensor']
    assert _trace_last(ws, sid)['final_message']['error_codes'] == ['empty_delivery_change']


def test_display_time_edit_never_replaces_scientific_windows():
    context = {'tasks': ['oddball'], 'channels': ['Cz', 'Pz']}
    for text in ('波形图只改显示，先画 Pz 和 Cz，时间窗改为 0 到 2 秒。',
                 '把图的显示窗调整为 -100 到 700 毫秒。'):
        items = request_constraints.extract_constraints(text, context)['constraints']
        assert not any(c['field'].startswith('metrics.') for c in items)
    mixed = '图只改显示，时间窗改为 0 到 2 秒。另把 P300 窗改为 300–500 ms。'
    items = request_constraints.extract_constraints(mixed, context)['constraints']
    assert [c['value'] for c in items if c['field'] == 'metrics.window_s'] == [[.3, .5]]


def test_summary_keeps_measured_windows_even_on_model_overclaim(conversation, monkeypatch):
    ws, sid, *_ = conversation
    def register(self, **kwargs):
        return {'status': 'delivery_request_registered', 'applied': kwargs['changes'],
                'table_plan': {'slots': [{'metric_windows_s': {'early': [0, .25], 'late': [.25, .6]}}]}}
    monkeypatch.setattr(TurnTools, 'update_deliverables', register)
    responses = iter([{'tool_calls': [_call('update_deliverables', changes={'feature_table_csv': 'pending'})]},
                      {'content': '已生成报告，全部完成。'}])
    monkeypatch.setattr(llm, 'chat', lambda *a, **kw: next(responses))
    reply = run_turn(ws, sid, '查现有指标窗，并补平均波幅长表。')['reply']
    assert '0–250 ms' in reply and '250–600 ms' in reply and '全部完成' not in reply


def test_tool_argument_errors_expose_path_and_allowed_values():
    with pytest.raises(GuardError) as err:
        tools_schema.validate('inspect_ledger', {'scope': 'bogus'})
    receipt = err.value.receipt
    assert receipt['error_code'] == 'invalid_tool_arguments'
    assert receipt['tool'] == 'inspect_ledger'
    assert receipt['path'] == 'scope' and receipt['validator'] == 'enum'
    assert 'slots' in receipt['allowed'] and receipt['required_action'] == 'fix_arguments'
    assert 'scope' in receipt['properties']
    with pytest.raises(GuardError) as unknown:
        tools_schema.validate('inspect_intake', {})
    assert unknown.value.receipt['error_code'] == 'unknown_tool'
    assert 'inspect_workspace' in unknown.value.receipt['allowed']


def test_measurement_errors_are_distinct_and_actionable():
    with pytest.raises(GuardError) as operator:
        validate_measure({'operator': 'not_an_operator', 'parameters': {}, 'format': 'csv'})
    assert operator.value.receipt['error_code'] == 'unknown_operator'
    assert 'extract_tfr' in operator.value.receipt['allowed']
    with pytest.raises(GuardError) as params:
        validate_measure({'operator': 'extract_tfr', 'parameters': {'bogus': 1}, 'format': 'csv'})
    assert params.value.receipt['error_code'] == 'unknown_parameters'
    assert params.value.receipt['parameters'] == ['bogus'] and params.value.receipt['allowed']
    with pytest.raises(GuardError) as output:
        validate_measure({'operator': 'extract_tfr', 'parameters': {}, 'format': 'json'})
    assert output.value.receipt['error_code'] == 'unsupported_output'
    assert output.value.receipt['allowed'] == ['csv']
    with pytest.raises(GuardError) as missing:
        validate_measure({'operator': 'extract_tfr', 'format': 'csv'})
    assert missing.value.receipt['error_code'] == 'missing_parameters'
