"""Delivery edits are independent of computational prerequisites and review decisions."""
import re

NAMES = {
    "word_report": ("Word", "docx", "报告"), "erp_figures": ("ERP图", "ERP图包"),
    "mi_erd_ers_figures": ("ERD/ERS图",), "stats_table": ("统计表", "长表", "CSV", "表"),
    "clean_raw": ("净波", "fif", "干净fif", "预处理fif"), "tensor": ("张量", "npy", "队列张量"), "mne_script": ("复现脚本",),
}
ALL_DELIVERABLE_KINDS = frozenset(NAMES) | {"psd_figures", "tfr_figures", "connectivity_figures", "feature_table_csv"}


def edit_request(text, kinds):
    """0B grammar only accepts complete, unambiguous delivery-only clauses."""
    edits = {}
    for clause in filter(None, re.split(r"[，,。；;！!]", text)):
        clause = re.sub(r"\s+", "", clause)
        matched = False
        for kind in kinds:
            for name in NAMES.get(kind, ()):
                suffix = re.escape(name) + r"(?:报告|文件)?"
                if re.fullmatch(r"(?:先别|别|不要|取消|不必|不用)(?:给我|给|出|生成|导出)?" + suffix, clause, re.I):
                    edits[kind] = "cancelled"
                elif re.fullmatch(r"(?:暂缓|暂时搁置)" + suffix, clause, re.I):
                    edits[kind] = "deferred"
                elif re.fullmatch(suffix + r"(?:照常|照旧)(?:给我|导出|出)?", clause, re.I):
                    pass
                elif re.fullmatch(r"(?:恢复|重新启用|追加|新增|补导|补出|再给我|给我|还要|需要)(?:一份|一个|每人一份|队列)?" + suffix, clause, re.I):
                    edits[kind] = "pending"
                else:
                    continue
                matched = True
                break
            if matched:
                break
        if not matched:
            return None
    return edits or None


def propose_edits(text, kinds):
    from ..agent import llm
    from ..agent.intent import sanitize_research_prompt
    import json
    request = sanitize_research_prompt(text)
    if not request or not llm.is_configured():
        return None
    props = {k:{'type':'string','enum':['pending','cancelled','deferred']} for k in sorted(kinds)}
    tool = {'type':'function','function':{'name':'update_deliverables','description':'Change only explicitly requested items (including adding new deliverables such as clean_raw or tensor as pending). Omit unaffected items. If ambiguous, ask for clarification.',
            'parameters':{'type':'object','properties':props,'additionalProperties':False}}}
    response = llm.chat([{'role':'system','content':'Interpret a delivery edit request. Only issue a tool call for explicit additions, cancellations, or deferrals.'},
                         {'role':'user','content':request}],tools=[tool],tool_choice='auto')
    calls = response.get('tool_calls') or []
    if len(calls) != 1 or calls[0]['function']['name'] != 'update_deliverables':
        return None
    edits = json.loads(calls[0]['function']['arguments'])
    if isinstance(edits,dict) and edits and set(edits) <= set(kinds) and all(v in ('pending','cancelled','deferred') for v in edits.values()):
        return edits
    return None


def apply_inbox(control, boundary):
    if not any(i['status'] == 'received' for i in control.snapshot().get('interjections', [])):
        return
    # Planning is outside the session lock. Recheck message status and ledger keys at commit.
    session = control.sessions.get(control.sid)
    snapshot = session['draft'].get('runtime_state', {})
    known = set(ALL_DELIVERABLE_KINDS) | set(session['draft'].get('requested_deliverables', [])) | set(snapshot.get('deliverables', {}))
    proposals = {}
    queue = set()
    unified = snapshot.get('planner_version') == 3 or session.get('draft_runtime_version') == 3
    for item in snapshot.get('interjections', []):
        if item['status'] != 'received':
            continue
        edits = item.get('proposed_patch') or edit_request(item['text'], known)
        if not edits and unified and item.get('use_model'):
            queue.add(item['id'])
        elif not edits and item.get('use_model'):
            try:
                edits = propose_edits(item['text'], known)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError):
                edits = None
        proposals[item['id']] = edits
    def apply(state, session):
        draft = session['draft']
        kinds = draft.get('requested_deliverables', [])
        ledger = state.setdefault('deliverables', {})
        for kind in kinds:
            ledger.setdefault(kind, {'kind': kind, 'status': 'pending', 'outputs': []})
        valid_kinds = set(ALL_DELIVERABLE_KINDS) | set(ledger)
        applied_any = False
        for item in state.get('interjections', []):
            if item['status'] != 'received' or item['id'] not in proposals:
                continue
            edits = proposals[item['id']]
            if edits and (not set(edits) <= valid_kinds or any(v not in {'cancelled','pending','deferred'} for v in edits.values())):
                edits = None
            status = 'applied' if edits else 'deferred'
            if item['id'] in queue:
                status = 'awaiting_turn'
            item.update(status=status, applied_boundary=boundary, mutation_patch=edits or {})
            if edits:
                applied_any = True
                if unified and item.get('is_interjection', True):
                    session.setdefault('agent_ledger', []).append({
                        'role': 'system', 'content': '[Human Action] ' + ', '.join(f'{k}={v}' for k, v in edits.items())})
                for kind, status in edits.items():
                    ledger.setdefault(kind, {'kind': kind, 'status': 'pending', 'outputs': []})['status'] = status
            if item.get('is_interjection', True):
                msg = next((m for m in session['messages'] if m['message_id'] == item['id']), None)
                if msg is not None:
                    msg['interjection'] = item['status']
        draft['requested_deliverables'] = [k for k,v in ledger.items() if v['status'] not in {'cancelled','deferred'}]
        if applied_any:
            draft.pop('last_deliverables_stamp', None)
    control.change('runtime.inbox_processed', apply)
