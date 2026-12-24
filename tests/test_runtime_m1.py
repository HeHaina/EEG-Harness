"""Exercise the runtime via the same entry points used by the desktop."""
import json

import pytest

from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.agent import llm
from eeg_harness.cli import _service
from eeg_harness.runtime.coordinator import SessionCoordinator
from eeg_harness.runtime.deliverables import apply_inbox
from test_declaration_routing import conversation


@pytest.mark.parametrize('goal,output', [('erp','erp_figures'), ('motor_imagery','mi_erd_ers_figures')])
@pytest.mark.parametrize('drag', [False, True])
def test_mount_inspect_and_plan(conversation, monkeypatch, goal, output, drag):
    ws, sid, folder, _ = conversation
    monkeypatch.setenv('EEH_RUNTIME_V2', '1')
    names = iter(['inspect_inputs', 'query_capabilities', 'propose_plan'])
    def transport(messages, tools, tool_choice):
        assert str(folder) not in json.dumps(messages, ensure_ascii=False)
        name = next(names)
        if name != 'inspect_inputs':
            assert messages[-1]['role'] == 'tool'
        args = {} if name != 'propose_plan' else {'analysis_goal':goal,'preprocess':{},
            'epoching':{'tmin':-.2,'tmax':.8,'conditions':{'left':['1'],'right':['2']}},'deliverables':[output,'clean_raw']}
        return {'role':'assistant','tool_calls':[{'id':name,'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}
    monkeypatch.setattr(llm,'chat',transport)
    if drag:
        ws.sessions.update_draft(sid, input=str(folder))
    text = (' ' if drag else f'"{folder}" ') + f'EEG {goal}，事件 1=左，2=右。'
    result = run_chat_turn(ws,sid,text,use_model=True)
    assert result['mode'] == 'awaiting_plan_confirm'
    state = SessionCoordinator(ws,sid).snapshot()
    proposal = state['proposed_plan']
    assert proposal['spec']['deliverables'] == [output,'clean_raw']
    assert not ws.sessions.get(sid)['runs']
    path = ws.sessions._path(sid).with_name('runtime_trace.jsonl')
    trace = [json.loads(line) for line in path.read_text('utf8').splitlines()]
    assert [r['model_tool_calls'][0]['name'] for r in trace if r['model_tool_calls']] == ['inspect_inputs','query_capabilities','propose_plan']
    assert trace[-1]['final_message']
    assert str(folder) not in path.read_text('utf8')
    result = run_chat_turn(ws,sid,'确认并启动 ' + proposal['id'],use_model=False)
    assert result['mode'] == 'pipeline_started' and len(result['runs']) == 1


def test_inbox_survives_restart(tmp_path):
    _, ws = _service(tmp_path)
    sid = ws.sessions.create()['session_id']
    ws.sessions.update_draft(sid,requested_deliverables=['word_report','stats_table','erp_figures'])
    control = SessionCoordinator(ws,sid)
    control.enqueue('先别出 Word，表照常给我')
    control.request_stop()
    _, ws = _service(tmp_path)
    control = SessionCoordinator(ws,sid)
    assert control.snapshot()['interjections'][0]['status']=='received'
    apply_inbox(control,'before_export')
    assert control.snapshot()['interjections'][0]['status']=='applied'
    assert ws.sessions.get(sid)['draft']['requested_deliverables']==['stats_table','erp_figures']
    assert control.is_cancelled()
    control.resume()
    assert not control.is_cancelled()


def test_reviewed_exports_follow_inbox_and_reopen(tmp_path, monkeypatch):
    from pathlib import Path
    from test_interaction_contracts import make_raw, setup_study, process, sign
    from eeg_harness.application.plan_composer import materialize_session_deliverables
    from eeg_harness.application.sessions import CommandRegistry
    from eeg_harness.runtime.dsp_worker import dispatch
    from eeg_harness.core.objects import sha256_file

    task = 'visual'
    mapping = {'rare': ['11'], 'usual': ['22']}
    path = make_raw(tmp_path/'inputs'/'P09'/task, 3, ['C3','C4','Cz','Pz','Fz','Oz'], ['eeg']*6, [11,22]*5)
    original = sha256_file(path)
    protocol = {'tasks': {task: {'conditions': list(mapping), 'windows': {'peak': [.2,.3]}}}}
    ws, sid, jobs, _ = setup_study(tmp_path, [path], [('P09',task,mapping)], {'study_report': protocol})
    jid, = jobs
    cfg = ws.store.load_config(jid)
    cfg['cohort_stats_session'] = sid
    ws.store.save_config(jid, cfg)
    plan = ws.store.load_plan(jid)
    for step in plan.steps:
        if step.gate == 'stats_decisions':
            step.gate = None
    ws.store.save_plan(plan)
    ws.sessions.update_draft(sid, requested_deliverables=['erp_figures','stats_table','word_report'])
    control = SessionCoordinator(ws, sid)
    control.change('runtime.jobs_bound', lambda state, _: state.update(active_job_ids=jobs))
    control.enqueue('先别出 Word，表照常给我')
    control.request_stop()
    root = ws.store.root
    receipt = dispatch('run', {'workspace':str(root), 'session_id':sid, 'job_id':jid, 'max_steps':50})
    assert receipt['state'] == 'paused'
    _, ws = _service(root)
    result = run_chat_turn(ws, sid, '接着跑', use_model=False)
    assert [r['job_id'] for r in result['runs']] == jobs
    process(ws,sid,jid)
    sign(ws,sid,jid,'review_epochs')
    waiting = materialize_session_deliverables(ws,sid)
    assert waiting['mode'] == 'awaiting_cohort_stats'
    assert materialize_session_deliverables(ws,sid)['waiting_for'] == waiting['waiting_for']
    CommandRegistry(ws,sid).dispatch('review.submit', {'card_id':waiting['waiting_for'], 'decision':'accept'}, 'approve-cohort')
    out = materialize_session_deliverables(ws,sid)['deliverable_card_data']
    assert not out['errors']
    folder = Path(out['directory'])
    assert list(folder.rglob('long.csv')) and list(folder.rglob('*.png'))
    assert not list(folder.rglob('*.docx'))
    assert materialize_session_deliverables(ws,sid) is None
    assert sha256_file(path) == original

    # A new measurement on the reviewed epochs uses the same tool loop and actual DSP child.
    monkeypatch.setenv('EEH_RUNTIME_V2','1')
    monkeypatch.setattr(llm,'is_configured',lambda: True)
    measurement = {'operator':'extract_tfr','parameters':{'freqs':[12,16], 'n_cycles':2,
        'channels':['Pz'],'windows':{'late':[200,400]},'baseline_mode':'subtract','baseline_ms':[-150,0]},'format':'csv'}
    calls = iter([('read_ledger',{}),('query_capabilities',{}),('propose_measurement',measurement)])
    def model(messages, **kwargs):
        name, args = next(calls)
        return {'tool_calls':[{'type':'function','id':name,'function':{'name':name,'arguments':json.dumps(args)}}]}
    monkeypatch.setattr(llm,'chat',model)
    result = run_chat_turn(ws,sid,'沿用已确认分段计算时频，只出指标长表 CSV。',use_model=True)
    assert result['mode'] == 'awaiting_action_confirm'
    pending = SessionCoordinator(ws,sid).snapshot()['followup_proposal']
    result = run_chat_turn(ws,sid,'执行已确认方案 '+pending['id'],use_model=False)
    assert result['mode'] == 'delivered'
    files = next(iter(SessionCoordinator(ws,sid).snapshot()['measurements'].values()))['files']
    assert Path(files[0]['path']).name == 'MT.csv' and sha256_file(files[0]['path']) == files[0]['sha256']
    assert len(ws.sessions.get(sid)['runs']) == 1


def test_boundary_stop_preserves_completed_steps(tmp_path,monkeypatch):
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.pipeline.runner import STEP_REGISTRY
    store,ws = _service(tmp_path)
    sid = ws.sessions.create()['session_id']
    ctrl = SessionCoordinator(ws,sid)
    jid = 'JOB-restart'
    steps = [PlanStep(name,'checkpoint_probe') for name in ('one','two')]
    store.create_job(Plan(jid,'probe','test',steps=steps))
    performed = []
    def operator(ctx):
        performed.append(store.load_job(jid)['current_step'])
        if len(performed)==1:
            ctrl.request_stop()
    monkeypatch.setitem(STEP_REGISTRY,'checkpoint_probe',operator)
    ctrl.change('runtime.jobs_bound',lambda state,_:state.update(active_job_ids=[jid]))
    assert ws.runner.run(jid,cancel_token=ctrl)['completed_steps']==['one']
    _, reopened = _service(tmp_path)
    assert run_chat_turn(reopened,sid,'接着跑',use_model=False)['runs']==[{'job_id':jid}]
    assert reopened.runner.run(jid,cancel_token=SessionCoordinator(reopened,sid))['state']=='completed'
    assert performed==['one','two']


def test_policy_scope_revocation_and_receipt(tmp_path):
    from eeg_harness.runtime.automation import apply, grant, revoke
    from eeg_harness.core.objects import Plan, ReviewDecision
    store,ws = _service(tmp_path)
    sid=ws.sessions.create()['session_id']
    mid=ws.sessions.add_message(sid,'user','test')['message_id']
    jid='JOB-policy'
    store.create_job(Plan(jid,'','erp'))
    ws.sessions.link_run(sid,{'job_id':jid},mid)
    gate=ReviewDecision('REV-policy',jid,'review_ica','test','agent',proposal={},evidence={
        'fit_artifact':'ART-fit','components':[{'component':i,'iclabel_probs':{'eye blink':.99,'brain':.01}} for i in range(4)]})
    assert not apply(ws.runner,sid,gate)
    grant(ws,sid,[jid]);revoke(ws,sid)
    assert not apply(ws.runner,sid,gate)
    grant(ws,sid,[jid])
    assert apply(ws.runner,sid,gate)
    reviewed=store.load_review(jid,'review_ica')
    assert reviewed.decided_by=='policy' and reviewed.applied['review_level']=='policy_automated'
    assert ws.sessions.get(sid)['pending_cards'][-1]['receipt']['policy_id']==reviewed.applied['policy_id']
