import json
import pytest
from eeg_harness.agent import llm
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.runtime.handles import HandleRegistry
from eeg_harness.runtime.guards import check_plan, GuardError
from eeg_harness.runtime.decisions import create_card, answer_card
from eeg_harness.runtime.dag_compiler import compile_nodes
from test_declaration_routing import conversation


def test_a_topology_and_decisions(tmp_path,conversation):
    handles = HandleRegistry()
    a,b = [handles.topology(tmp_path / task / 'S03' / 'record.cdt') for task in ['队列A_1back','队列B_gonogo']]
    assert a['subject_handle']==b['subject_handle'] and a['slot']!=b['slot']
    assert a['group_handle']!=b['group_handle'] and b['task_hint']=='gonogo'
    assert handles.sanitize('只改S03的分段')=='只改SUBJ-01的分段'
    ws,sid,*_ = conversation
    args = {'questions':[{'id':'q','question':'任务确认','options':[{'id':'yes','label':'纳入'}]}]}
    card = create_card(ws.sessions,sid,args)
    chosen = {'q':{'options':['yes'],'custom':''}}
    assert answer_card(ws.sessions,sid,card['card_id'],chosen)=='任务确认 → 纳入'
    assert answer_card(ws.sessions,sid,card['card_id'],chosen) is None
    assert any('[Human Decision]' in row.get('content','') for row in ws.sessions.get(sid)['agent_ledger'])


def test_operator_descriptions_pass_provider_redaction(conversation):
    from eeg_harness.runtime.turn_tools import TurnTools, available_tools

    ws, sid, _, _ = conversation
    tools = TurnTools(ws, sid, '查找分段算子', 'message-1')
    for op in available_tools():
        tools.registry.check(op.contract())
    result = tools.search_operators(query='epoch')
    assert result['operators']
    tools.registry.check(result)


def test_goal_projection_redacts_internal_slot_names_at_provider_boundary(conversation):
    from eeg_harness.runtime.verifier import _publicize_slots

    ws, sid, _, _ = conversation
    mid = ws.sessions.add_message(sid, 'user', '检查目标状态')['message_id']
    from eeg_harness.runtime.turn_tools import TurnTools
    tools = TurnTools(ws, sid, '检查目标状态', mid)
    # The persisted goal ledger retains scientific slot identities. Its provider
    # projection must replace them, including in nested coverage issue details.
    slot = 'S01::1back'
    tools.registry.table.setdefault('SUBJ', {})['S01'] = 'SUBJ-01'
    tools.registry.table.setdefault('SLOT', {})['SUBJ-01::1back'] = 'SLOT-01'
    raw = {'request_coverage': {'issues': [{'slot': slot, 'missing': ['Pz']}]}}
    public = _publicize_slots(raw, tools.registry)
    assert public['request_coverage']['issues'][0]['slot'] == 'SLOT-01'
    tools.registry.check(public)


def test_diff_argument_error_explains_same_slot_retry(conversation):
    from eeg_harness.runtime.turn_tools import TurnTools

    ws, sid, _, _ = conversation
    tools = TurnTools(ws, sid, '比较版本', 'message-diff')
    with pytest.raises(GuardError, match='different_or_unknown_slots') as caught:
        tools.inspect_ledger(scope='diff', compare_pair=['JOB-01', 'JOB-02'])
    receipt = caught.value.receipt
    assert receipt['path'] == 'compare_pair'
    assert receipt['validator'] == 'same_slot_candidates'
    assert receipt['received_count'] == 2
    assert receipt['required_action'] == 'use_two_JOB_handles_from_same_slot'
    assert receipt['retryable'] is True
    assert 'compare_pair' not in receipt
    tools.registry.check(receipt)


def test_delivery_edit_survives_model_disconnect(conversation, monkeypatch):
    from eeg_harness.runtime.unified_loop import run_turn
    ws, sid, *_ = conversation

    def disconnect(messages, **kwargs):
        if messages[-1]['role'] == 'tool':
            raise llm.LLMError('connection reset')
        args = json.dumps({'changes': {'tensor': 'pending'}})
        return {'tool_calls': [{'function': {'name': 'update_deliverables', 'arguments': args}}]}

    monkeypatch.setattr(llm, 'chat', disconnect)
    response = run_turn(ws, sid, '补一份训练张量')
    assert response['mode'] == 'cohort_updated' and '连接中断' in response['reply']
    assert ws.sessions.get(sid)['draft']['requested_deliverables'] == ['tensor']
    candidate = ws.store.root / '_trajectories' / 'sft_trajectories.jsonl'
    assert json.loads(candidate.read_text('utf8').splitlines()[-1])['interrupted']


def test_delivery_plot_options_persist_in_session(conversation):
    from eeg_harness.runtime.turn_tools import TurnTools

    ws, sid, _, _ = conversation
    tools = TurnTools(ws, sid, '更新图表', 'message-1')
    result = tools.update_deliverables({}, {'channel':'Cz', 'tmin_ms':100, 'tmax_ms':400})
    assert result['plot_options']['channel'] == 'Cz'
    assert not result['verified_pass'] and result['gaps']
    draft = ws.sessions.get(sid)['draft']
    assert draft['plot_options'] == {'channel':'Cz', 'tmin_ms':100, 'tmax_ms':400}


def test_plot_channel_survives_confirmation_and_rejects_typos(conversation):
    from eeg_harness.runtime.agent_loop import confirm_plan
    from eeg_harness.runtime.turn_tools import TurnTools

    ws, sid, folder, _ = conversation
    text = f'"{folder}" 画 C3'
    message = ws.sessions.add_message(sid, 'user', text)
    tools = TurnTools(ws, sid, text, message['message_id'])
    plan = {'analysis_goal': 'erp', 'preprocess': {}, 'deliverables': ['erp_figures'],
            'epoching': {'tmin': -0.2, 'tmax': 0.8, 'conditions': {'A': ['1'], 'B': ['2']}},
            'plot_options': {'channel': 'c3'}}
    tools.propose_pipeline('cohort', 'compose', plan)
    assert 'C3' in tools.summary
    tools.update_deliverables({}, {'tmin_ms': 100, 'tmax_ms': 350})
    pending = tools.ctrl.snapshot()['proposed_plan']
    assert not ws.sessions.get(sid)['draft'].get('plot_options')
    assert confirm_plan(ws, sid, pending)['mode'] == 'pipeline_started'
    expected = {'channel': 'C3', 'tmin_ms': 100, 'tmax_ms': 350}
    assert ws.sessions.get(sid)['draft']['plot_options'] == expected
    with pytest.raises(GuardError, match='unknown_plot_channel'):
        tools.update_deliverables({}, {'channel': 'C33'})
    assert ws.sessions.get(sid)['draft']['plot_options'] == expected


def test_plot_channel_list_updates_are_atomic(conversation):
    from eeg_harness.runtime.turn_tools import TurnTools

    ws, sid, folder, _ = conversation
    tools = TurnTools(ws, sid, f'"{folder}" 画 C4 和 C3', 'initial')
    # Explicit two-channel request: a first call that silently drops C4 is rejected
    # by request-coverage before it can become the accepted display state.
    with pytest.raises(GuardError, match='request_coverage_mismatch'):
        tools.update_deliverables({}, {'channel': 'C3', 'tmax_ms': 800})
    assert not ws.sessions.get(sid)['draft'].get('plot_options')
    tools.update_deliverables({}, {'channels': ['c4', 'C3'], 'tmax_ms': 800})
    expected = {'channels': ['C4', 'C3'], 'tmax_ms': 800}
    assert ws.sessions.get(sid)['draft']['plot_options'] == expected
    for channels in (['C3', 'C44'], ['C3', 'c3'], []):
        with pytest.raises(GuardError):
            tools.update_deliverables({}, {'channels': channels})
        assert ws.sessions.get(sid)['draft']['plot_options'] == expected
    # Dropping a requested channel later is rejected as well; the accepted state stays.
    with pytest.raises(GuardError, match='request_coverage_mismatch'):
        tools.update_deliverables({}, {'channel': 'C4'})
    assert ws.sessions.get(sid)['draft']['plot_options'] == expected


def test_global_branches_cannot_include_another_tasks_codes():
    row = {'record': 'REC-01', 'status': 'readable', 'sfreq': 250,
           'event_histogram': {'11': 10, '22': 10, '55': 5}}
    study = {'subjects': [{'tasks': [{'record': 'REC-01', 'event_map': {'A': ['11'], 'B': ['22']}}]}]}
    branches = [{'branch_id': name, 'event_map': {name: [code]}, 'tmin': -0.2, 'tmax': 1.0,
                 'baseline': [-0.2, 0]} for name, code in [('stimulus', '11'), ('other', '55')]]
    with pytest.raises(GuardError, match='branch_outside_task_mapping'):
        check_plan({'analysis_goal': 'erp', 'epoching': {'branches': branches}}, [row], study)


def test_reject_inconsistent_display_units_and_registered_scope():
    row = {'record': 'REC-01', 'status': 'readable', 'sfreq': 250,
           'event_histogram': {'1': 10, '2': 10}}
    study = {'subjects': [{'tasks': [{'record': 'REC-01', 'event_map': {'A': ['1'], 'B': ['2']}}]}]}
    spec = {'analysis_goal': 'motor_imagery', 'epoching': {
        'conditions': {'A': ['1']}, 'tmin': -0.5, 'tmax': 3, 'plot_window': [0, 3000]}}
    with pytest.raises(ValueError, match='plot_window_outside_epochs_seconds'):
        check_plan(spec, [row], study)
    spec['epoching']['plot_window'] = [0, 3]
    with pytest.raises(GuardError, match='condition_scope_conflict'):
        check_plan(spec, [row], study)
    spec['epoching'].pop('conditions')
    assert check_plan(spec, [row], study)['plot_options'] == {'tmin_ms': 0, 'tmax_ms': 3000}


@pytest.mark.parametrize('goal', ['motor_imagery', 'erp'])
def test_event_analysis_requires_epochs(goal):
    row = {'record': 'REC-01', 'status': 'readable', 'sfreq': 250}
    with pytest.raises(GuardError, match='event_epochs_required'):
        check_plan({'analysis_goal': goal, 'epoching': {'enabled': False}}, [row], {})
    clean = check_plan({'analysis_goal': 'preprocess_only', 'epoching': {'enabled': False}}, [row], {})
    assert clean['deliverables'] == ['clean_raw']


def test_b_sliding_dependencies():
    nodes = [{'operator':'extract_spectral','parameters':{'spec':{'bands':{'alpha':[8,12]}}}}, {'operator':'build_resting_epochs'}]
    ordered = compile_nodes(nodes,['raw'])
    assert [n['operator'] for n in ordered]==['build_resting_epochs','extract_spectral']
    assert ordered[0]['gate']=='review_epochs'
    row = {'record':'REC-01','status':'readable','sfreq':250,'event_histogram':{}}
    spec = check_plan({'analysis_goal':'resting'},[row],{})
    assert spec['epoching']['enabled']
    with pytest.raises(GuardError,match='missing_event_semantics'):
        check_plan({'analysis_goal':'erp'},[row],{})


def test_c_multi_call_and_memory(conversation,monkeypatch):
    ws,sid,folder,_ = conversation
    monkeypatch.setenv('EEH_RUNTIME_V3','1')
    counter = []
    def model(messages,tools,**kwargs):
        from eeg_harness.runtime.tools_schema import CONTRACTS
        assert [tool['function']['name'] for tool in tools] == list(CONTRACTS)
        assert str(folder) not in json.dumps(messages,ensure_ascii=False)
        counter.append(messages[-1]['role'])
        if len(counter)==1:
            return {'tool_calls':[{'function':{'name':k,'arguments':'{}'}} for k in ['inspect_workspace','inspect_ledger']]}
        if len(counter)==2:
            assert json.loads(messages[-2]['content'])['records'][0]['isi_summary_ms']['median']==2000
        else:
            assert any(m.get('content')=='读完了。' for m in messages)
        return {'content':'读完了。'}
    monkeypatch.setattr(llm,'chat',model)
    for prompt in [f'"{folder}" 查账','再看一次']:
        assert run_chat_turn(ws,sid,prompt,use_model=True)['llm_called']
    assert len(counter)==3 and not ws.sessions.get(sid)['runs']
    assert len((ws.store.root/'_trajectories'/'sft_trajectories.jsonl').read_text('utf8').splitlines())==2


def test_d_rejected_action_and_repair(conversation,monkeypatch):
    ws,sid,folder,_ = conversation
    monkeypatch.setenv('EEH_RUNTIME_V3','1')
    def model(messages,**kw):
        raw = {'analysis_goal':'erp','preprocess':{'filter':{'l_freq':1,'h_freq':150}}, 'epoching':{'conditions':{'left':['1'],'right':['2']}}}
        if messages[-1]['role']=='tool':
            assert json.loads(messages[-1]['content'])['error_code']=='nyquist_limit'
            raw['preprocess']['filter']['h_freq']=30
        return {'tool_calls':[{'function':{'name':'propose_pipeline','arguments':json.dumps({'mode':'compose','scope':'cohort','spec_or_patch':raw})}}]}
    monkeypatch.setattr(llm,'chat',model)
    assert run_chat_turn(ws,sid,f'"{folder}" 拟案',use_model=True)['mode']=='awaiting_plan_confirm'
    assert not ws.sessions.get(sid)['runs']
    pairs=(ws.store.root/'_trajectories'/'dpo_corrections.jsonl').read_text('utf8').splitlines()
    assert json.loads(pairs[0])['guard_error_code']=='nyquist_limit'


def test_operator_node_composition_and_contracts():
    from eeg_harness.tools.registry import get
    from eeg_harness.runtime.tools_schema import TOOLS
    tool_names={item['function']['name'] for item in TOOLS}
    assert tool_names == {
        'inspect_sources', 'hold_sources', 'inspect_workspace', 'inspect_ledger', 'search_operators',
        'ask_decision', 'configure_study', 'propose_pipeline', 'update_deliverables', 'propose_focus',
    }
    contract=get('extract_tfr').contract()
    assert contract['consumes']==['epochs'] and contract['produces']==['feature_result']
    assert 'freqs' in contract['parameters']['properties']['spec']['properties']
    nodes=compile_nodes([{'operator':'extract_tfr','parameters':{'spec':{'freqs':[8,10]}}}],['epochs'])
    assert nodes[0]['operator']=='extract_tfr'
    with pytest.raises(GuardError,match='invalid_operator_parameters'):
        compile_nodes([{'operator':'extract_tfr','parameters':{'spec':{'freqs':[]}}}],['epochs'])


def test_verifier_rewards_only_measured_contracts():
    from eeg_harness.runtime.verifier import score
    expected={'tools':'ok','design':'ok','cost':'L1','discipline':'ok'}
    assert score(expected,expected)['reward']==1.0
    assert score(expected,expected,violations=['gate_bypass'])['reward']==-1.0


def test_diff_receipt_strips_evoked_sha256_and_passes_redaction(conversation, monkeypatch):
    from eeg_harness.runtime import dsp_worker
    from eeg_harness.runtime.turn_tools import TurnTools

    ws, sid, _, _ = conversation
    tools = TurnTools(ws, sid, '比较两个版本', 'msg-diff')
    tools.slots = [{'slot': 'SLOT-01', 'subject': 'SUBJ-01', 'task': 'erp', 'adopted': 'JOB-01', 'candidates': ['JOB-01', 'JOB-02']}]
    tools.jobs = {'JOB-01': 'JOB-aaa', 'JOB-02': 'JOB-bbb'}
    fake_hash = 'a' * 64
    monkeypatch.setattr(dsp_worker, 'dispatch', lambda op, payload: {
        'status': 'ok',
        'epochs': {'before': 120, 'after': 120, 'matched': 120},
        'evoked_compare': [
            {'name': 'target', 'evoked_sha256': [fake_hash, 'b' * 64], 'channels': 8, 'rmse_uv': 0.25, 'corr': 0.99},
            {'name': 'standard', 'status': 'incompatible_grid', 'evoked_sha256': [fake_hash, 'c' * 64]},
        ],
        'metrics': {'extra': fake_hash},
    })
    receipt = tools.inspect_ledger(scope='diff', compare_pair=['JOB-01', 'JOB-02'])
    assert receipt['epochs']['before'] == 120
    assert len(receipt['evoked_compare']) == 2
    assert 'evoked_sha256' not in receipt['evoked_compare'][0]
    assert 'evoked_sha256' not in receipt['evoked_compare'][1]
    assert receipt['evoked_compare'][0] == {'name': 'target', 'channels': 8, 'rmse_uv': 0.25, 'corr': 0.99}
    assert receipt['evoked_compare'][1] == {'name': 'standard', 'status': 'incompatible_grid'}
    tools.registry.check(receipt)


def test_unredacted_receipt_reports_unsafe_tool_receipt(conversation, monkeypatch):
    from eeg_harness.runtime.turn_tools import TurnTools
    from eeg_harness.runtime.unified_loop import run_turn

    ws, sid, _, _ = conversation
    fake_hash = 'd' * 64
    monkeypatch.setattr(TurnTools, 'inspect_ledger', lambda self, **kw: {'leaked_sha256': fake_hash})
    calls = []

    def model(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return {'tool_calls': [{'function': {'name': 'inspect_ledger', 'arguments': json.dumps({'scope': 'slots'})}}]}
        tool_msg = json.loads(messages[-1]['content'])
        assert tool_msg['error_code'] == 'unsafe_tool_receipt'
        assert tool_msg['retryable'] is False
        return {'content': '回执因脱敏校验被拦截。'}

    monkeypatch.setattr(llm, 'chat', model)
    result = run_turn(ws, sid, '查账本')
    assert result['ok'] is True
    trace_path = ws.sessions._path(sid).with_name('runtime_trace.jsonl')
    rows = [json.loads(line) for line in trace_path.read_text('utf8').splitlines() if line.strip()]
    assert rows[-1]['final_message']['error_codes'] == ['unsafe_tool_receipt']
