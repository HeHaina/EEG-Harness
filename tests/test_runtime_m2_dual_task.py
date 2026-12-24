"""Conversation-level version selection must be independent of names and cohort size."""
import json
from eeg_harness.agent import llm
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.cohort_state import get_adopted_slots, unique_subject_count
from eeg_harness.runtime.coordinator import SessionCoordinator
from eeg_harness.cli import _service
from eeg_harness.core.objects import Plan, object_hash


def test_ten_slots_keep_copy_and_replace(tmp_path, monkeypatch):
    store,ws = _service(tmp_path/'workspace')
    sid = ws.sessions.create()['session_id']
    trigger = ws.sessions.add_message(sid,'user','study')['message_id']
    slots = {}
    for i in range(5):
        for task in ('oddball','stroop'):
            subject = f'P{i+7:02d}'
            jid = 'JOB-'+subject+'-'+task
            plan = Plan(jid,'','erp',parsed={'session_id':sid},input_root=str(tmp_path/subject/task/'record.cdt'))
            store.create_job(plan)
            store.save_config(jid,{'identity':{'subject_id':subject},'task':task,'epoch_qc_uv':100.,'epoch_qc_mode':'fixed'})
            job = store.load_job(jid)
            store.save_job({**job,'state':'completed'})
            ws.sessions.link_run(sid,{'job_id':jid},trigger)
            slots[subject+'::'+task] = jid
    monkeypatch.setenv('EEH_RUNTIME_V2','1')
    monkeypatch.setattr(llm,'is_configured',lambda:True)
    ctrl = SessionCoordinator(ws,sid)
    key = 'P09::stroop'
    old = slots[key]
    before = {j:object_hash([store.load_job(j),store.events(j)]) for j in slots.values() if j!=old}
    def command(name,args,question):
        def model(*a,**kw):
            return {'tool_calls':[{'id':'act','type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}
        monkeypatch.setattr(llm,'chat',model)
        result = run_chat_turn(ws,sid,question,use_model=True)
        assert result['mode']=='awaiting_action_confirm'
        return run_chat_turn(ws,sid,'执行已确认方案 '+ctrl.snapshot()['followup_proposal']['id'],use_model=False)
    result = command('fork_slot_rework',{'run':'run_6','patch':{'epoch_qc_uv':120}},'P09 的 stroop 坏段阈值改为 120 µV')
    child = result['runs'][0]['job_id']
    assert store.load_config(child)['epoch_qc_uv']==120
    assert ws.runner.run(child)['state']=='completed'
    for mode in ('keep_copy','replace'):
        command('adopt_slot_version',{'run':'run_11','mode':mode},mode)
        adopted = {s['slot_key']:s['adopted_job_id'] for s in get_adopted_slots(ws,sid)}
        assert adopted == (slots if mode=='keep_copy' else {**slots,key:child})
        assert unique_subject_count(ws,sid)==5
    assert {j:object_hash([store.load_job(j),store.events(j)]) for j in before}==before
