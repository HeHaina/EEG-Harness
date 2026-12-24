"""Store public tool transcripts and verified correction pairs in the workspace."""
import json
import os
from pathlib import Path
from filelock import FileLock
from ..core.objects import object_hash


def _purpose(root):
    """Only local run configuration can exclude a workspace from training."""
    value = os.environ.get('EEG_HARNESS_RUN_PURPOSE', 'production')
    if value == 'production' and (Path(root) / '_evaluation.json').exists():
        return 'evaluation'
    return value if value in {'production', 'short_test', 'blind_test', 'proxy_review', 'rescue'} else 'evaluation'


def request_binding(mount_id, ledger):
    # A read-only turn can mark entries inherited without changing their meaning.
    ledger = ledger or {}
    active = [{k: v for k, v in item.items() if k != 'inherited'}
              for item in ledger.get('constraints', [])]
    return object_hash({'mount': mount_id, 'constraints': active, 'unresolved': ledger.get('unresolved', [])})


def append(root, filename, data):
    folder = Path(root) / '_trajectories'
    folder.mkdir(exist_ok=True, parents=True)
    with FileLock(str(folder / 'append.lock')):
        with (folder / filename).open('a', encoding='utf8') as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')


def save(root, registry, tools, messages, *, session_id, turn_id, reasoning=(), interrupted=False,
         request_binding=None):
    registry.check(messages)
    public = [{k:v for k,v in m.items() if k in {'role','content','tool_calls','tool_call_id'}} for m in messages]
    identity = dict(session_id=session_id, turn_id=turn_id, run_purpose=_purpose(root),
                    request_binding=request_binding)
    append(root, 'sft_trajectories.jsonl', dict(**identity, tools=tools, messages=public, verified_pass=False, interrupted=interrupted))
    if reasoning:
        registry.check(reasoning)
        append(root, "reasoning_candidates.jsonl", dict(**identity, steps=reasoning))
    pending, calls = {}, {}
    for msg in public:
        if msg['role']=='assistant':
            calls.update({c['id']:c['function'] for c in msg.get('tool_calls',[])})
        if msg['role']!='tool':
            continue
        action = calls[msg['tool_call_id']]
        result = json.loads(msg['content'])
        if isinstance(result, dict) and result.get('error_code'):
            pending[action['name']] = (action,result['error_code'])
        elif action['name'] in pending:
            rejected, error = pending.pop(action['name'])
            if rejected!=action:
                append(root, 'dpo_corrections.jsonl',dict(**identity, rejected=rejected, guard_error_code=error, chosen=action))


def export_verified(ws, sid):
    """Promote a bound, error-free turn once, after checking the live session and files."""
    from .verifier import research_goal
    from .handles import HandleRegistry
    folder = Path(ws.store.root) / '_trajectories'
    candidates = folder / 'sft_trajectories.jsonl'
    gold = folder / 'sft_gold.jsonl'
    if not candidates.is_file() or _purpose(ws.store.root) != 'production':
        return False
    session = ws.sessions.get(sid)
    state = session['draft'].get('runtime_state', {})
    turn_id = state.get('delivery_turn_id')
    ledger = state.get('request_constraints') or {}
    mount = session['draft'].get('mount_id')
    if (not turn_id or ledger.get('unresolved') or state.get('pending_delivery_followup')
            or ledger.get('mount_id', mount) != mount or not session['draft'].get('last_deliverables_stamp')):
        return False
    goal = research_goal(ws, sid)
    coverage = goal.get('request_coverage') or {}
    if (not goal['verified_pass'] or not goal.get('verified_files') or goal.get('gaps')
            or (ledger.get('constraints') and coverage.get('complete') is not True)
            or coverage.get('complete') is False or coverage.get('issues')):
        return False
    registry = HandleRegistry(session['draft'].get('handle_map', {}))
    with FileLock(str(folder / 'append.lock')):
        def matching(path):
            if path.is_file():
                with path.open(encoding='utf8') as stream:
                    for line in stream:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if row.get('session_id') == sid and row.get('turn_id') == turn_id:
                            yield row
        if next(matching(gold), None):
            return False
        row = next(matching(candidates), None)
        if (not row or row.get('interrupted') is not False or row.get('verified_pass') is not False
                or row.get('run_purpose') != 'production'
                or row.get('request_binding') != request_binding(mount, ledger)):
            return False
        calls = [c['function']['name'] for m in row['messages'] for c in m.get('tool_calls', [])]
        if not {'propose_pipeline', 'update_deliverables'}.intersection(calls):
            return False
        if any('error_code' in json.loads(m['content']) for m in row['messages'] if m['role'] == 'tool'):
            return False
        registry.check(row['messages'])
        current = ws.sessions.get(sid)
        if current.get('journal_head') != session.get('journal_head') or _purpose(ws.store.root) != 'production':
            return False
        row.update(verified_pass=True, evidence_digest=session['draft']['last_deliverables_stamp'],
                   request_coverage=coverage)
        with gold.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        return True
