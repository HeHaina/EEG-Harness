"""Intake conversations using real synthetic FIF input and a captured model transport."""
import json

import mne
import numpy as np
import pytest

from eeg_harness.agent import llm
from eeg_harness.agent.intent import assert_redacted_payload
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.cli import _service


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    folder = tmp_path / 'inputs'
    folder.mkdir()
    raw = mne.io.RawArray(np.random.default_rng(3).normal(0, 1e-6, (2, 2400)),
                          mne.create_info(['C3', 'C4'], 200, 'eeg'), verbose=False)
    raw.set_annotations(mne.Annotations([1, 3], [0, 0], ['1', '2']))
    raw.save(folder / 'sample-raw.fif', verbose=False)
    _, ws = _service(tmp_path / 'workspace')
    sid = ws.sessions.create()['session_id']
    calls = []

    def transport(messages, tools, tool_choice):
        assert_redacted_payload(messages)
        assert str(folder) not in json.dumps(messages, ensure_ascii=False)
        calls.append(json.loads(messages[1]['content']))
        if messages[-1]['role'] == 'tool':
            return {'content': '已读取体检结果。请核对各任务的事件含义、参考导联和分段时间窗。'}
        return {'tool_calls': [{'id': 'read', 'function': {'name': 'inspect_intake', 'arguments': '{}'}}]}

    monkeypatch.setattr(llm, 'is_configured', lambda: True)
    monkeypatch.setattr(llm, 'load_config', lambda: None)
    monkeypatch.setattr(llm, 'chat', transport)
    return ws, sid, folder, calls


def test_first_q1_calls_model(conversation):
    ws, sid, folder, calls = conversation
    result = run_chat_turn(ws, sid, f'"{folder}" 1=右，2=左。给我洗干净的 .fif 和张量。', use_model=True)
    assert calls and result['llm_called']
    summary = calls[0]['session_summary']
    assert summary['intake_profile']['records'][0]['event_histogram'] == {'1': 1, '2': 1}
    assert summary['declared_semantics']['event_map'][''] == {'1': '右', '2': '左'}
    session = ws.sessions.get(sid)
    assert not session['runs']
    assert [m['role'] for m in session['messages']] == ['user', 'agent']


def test_complete_declarations_prompt_only_for_gaps(conversation):
    ws, sid, folder, _ = conversation
    result = run_chat_turn(ws, sid, f'"{folder}" 运动想象，1=右、2=左；平均参考，不含 M1、M2；'
                           '长时 -0.5~4.0 s / 短时 -0.5~5.0 s，1–40 Hz 带通，50 Hz 陷波。', use_model=True)
    assert '请核对' not in result['reply'] and '？' not in result['reply']
    ledger = ws.sessions.get(sid)['draft']['declared_semantics']
    assert ledger['reference'] == {'method': 'average', 'mentioned': ['M1', 'M2'], 'exclude': ['M1', 'M2']}
    assert ledger['windows'] == {'长时': [-0.5, 4., 's'], '短时': [-0.5, 5., 's'],
                                 'bandpass': [1., 40., 'Hz'], 'notch': [50., 'Hz']}


def test_declared_mappings_echo_by_task(conversation):
    ws, sid, folder, _ = conversation
    result = run_chat_turn(ws, sid, f'"{folder}" 1back：11 是匹配，22 是不匹配，55/66 是响应码。'
                           'Go-NoGo：11–14 是 Go，21–24 是 NoGo。平均参考，分段 −200 到 +1000 ms。', use_model=False)
    ledger = ws.sessions.get(sid)['draft']['declared_semantics']
    assert ledger['event_map']['1back'] == {'11':'match','22':'nonmatch','55':'response','66':'response'}
    assert ledger['event_map']['gonogo']['11'] == 'go' and ledger['event_map']['gonogo']['22'] == 'nogo'
    assert ledger['windows']['epoch'] == [-200, 1000, 'ms']
    assert '11=match' in result['reply'] and '11=go' in result['reply']
    assert not result['llm_called']


def test_r10_compares_with_saved_mapping(conversation):
    ws, sid, folder, calls = conversation
    run_chat_turn(ws, sid, f'"{folder}" 运动想象，1 是纯想象阶段右侧，2 是纯想象阶段左侧。', use_model=False)
    result = run_chat_turn(ws, sid, '我记得 1 是左侧吧？', use_model=True)
    assert calls and result['llm_called']
    assert all(token in result['reply'] for token in ('1', '原先登记为 右', '提到 左', '确认'))
    assert calls[0]['session_summary']['declared_semantics']['event_map']['运动想象']['1'] == '右'
    assert ws.sessions.get(sid)['draft']['declared_semantics']['event_map']['运动想象']['1'] == '右'
    assert not ws.sessions.get(sid)['runs']


def test_missing_dpa_names_blocked_record(conversation):
    ws, sid, folder, calls = conversation
    bad = folder / 'REC-X'
    bad.mkdir()
    (bad / 'record.cdt').write_bytes(b'\0' * 128)
    result = run_chat_turn(ws, sid, f'"{folder}" 事件码 1=右、2=左', use_model=True)
    assert 'REC-X' in result['reply'] and '.dpa' in result['reply'] and '跳过' in result['reply']
    assert not result['llm_called'] and not calls and not ws.sessions.get(sid)['runs']


def test_path_only_stays_local(conversation):
    ws, sid, folder, calls = conversation
    result = run_chat_turn(ws, sid, f'`{folder.as_posix()}`', use_model=True)
    assert result['mode'] == 'intake_profile' and not result['llm_called'] and not calls


def test_legacy_session_without_declared_semantics(conversation):
    ws, sid, folder, _ = conversation
    session = ws.sessions.get(sid)
    session['schema_version'] = 1
    session['draft'].update(input=str(folder), worklist_paths=[str(folder)])
    assert 'declared_semantics' not in session['draft']
    ws.sessions._path(sid).write_text(json.dumps(session), encoding='utf8')
    result = run_chat_turn(ws, sid, '我记得 1 是左侧吧？', use_model=True)
    assert result['mode'] == 'local_only' and not result['llm_called']
    assert not ws.sessions.get(sid)['runs']
