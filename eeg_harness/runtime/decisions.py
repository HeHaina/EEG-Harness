"""Persist decision provenance in the session journal under its write lock."""
import re
from ..core.objects import new_id, object_hash
from ..agent.intent import sanitize_research_prompt
from .tools_schema import validate
from .guards import GuardError
from . import request_constraints as rc


def _evidence(draft):
    state = draft.get('runtime_state', {})
    from .trajectory import request_binding
    return object_hash([draft.get('mount_id'), draft.get('study_spec'), draft.get('declared_semantics'),
                        request_binding(draft.get('mount_id'), state.get('request_constraints')),
                        {k: s.get('adopted_job_id') for k, s in (draft.get('cohort_state') or {}).get('slots', {}).items()},
                        state.get('agent_study'), state.get('confirmed_records'), state.get('active_job_ids')])


def _decision_key(q):
    # Option IDs and question IDs may be regenerated on every model call.
    return object_hash([q.get(key) for key in ('field', 'tasks', 'slots', 'window', 'reason', 'category')]
                       + [re.sub(r'\s+|[？?。]', '', q['question']), [o['label'] for o in q['options']]])


def _resolved(q, constraints, tasks, slots, semantics):
    text = q['question']
    field = q.get('field')
    if not field:
        if re.search(r'通道|导联|电极', text):
            if bool(rc._STATS.search(text)) != bool(rc._DISPLAY.search(text)):
                field = 'stats.channels' if rc._STATS.search(text) else 'display.channels'
        elif '窗' in text and not re.search(r'基线|分段|画图|显示', text):
            field = 'metrics.window_s'
    conflict_text = text + ' ' + str(q.get('reason') or '')
    if not field or re.search(
        r'冲突|不存在|缺失|缺少|没有|无该|无法|不可用|未找到|替代|变更|是否改|不一致|异构|不同|口径|conflict|missing|unavailable|heterogeneous|mismatch',
        conflict_text,
        re.I,
    ):
        return False
    targets = set(q.get('tasks') or rc._tasks_in(text, tasks) or tasks)
    selected = set(q.get('slots') or re.findall(r'SLOT-\d+', text))
    if not selected:
        selected = {s['slot'] for s in slots if not targets or s['task'] in targets}
    if field == 'reference':
        return bool((semantics.get('reference') or {}).get('method'))
    if field == 'event_map':
        maps = semantics.get('event_map', {})
        codes = set(re.findall(r'(?<![\w-])\d+(?![\w-])', text, re.ASCII))
        return bool(codes) and all(codes <= set(maps.get(t, {})) for t in targets or [''])
    name = re.search(r'([a-zA-Z]+\d+)\s*(?:时间|测量)?窗', text)
    window = q.get('window') or (name[1] if name else '')
    if field == 'metrics.window_s' and not window:
        return False
    for item in constraints.get('constraints', []):
        if item.get('field') != field or not item.get('value') or item.get('status', 'active') != 'active':
            continue
        if item.get('tasks') and (not targets or not targets <= set(item['tasks'])):
            continue
        if item.get('slots') and (not selected or not selected <= set(item['slots'])):
            continue
        if window and window.casefold() != str(item.get('name', '')).casefold():
            continue
        return True
    return False


def unresolved_questions(session, args, constraints, tasks, slots):
    validate('ask_decision', args)
    draft = session['draft']
    evidence = _evidence(draft)
    answered = {_decision_key(q) for card in session.get('pending_cards', [])
                if card.get('kind') == 'ask_decision' and card.get('status') == 'acted'
                and card.get('evidence_digest') == evidence for q in card['questions']}
    remaining = []
    for q in args['questions']:
        if (q.get('category') not in {'declaration_conflict', 'anomaly_triage'}
                and (_decision_key(q) in answered or
                     _resolved(q, constraints, tasks, slots, draft.get('declared_semantics') or {}))):
            continue
        remaining.append(q)
    if not remaining:
        raise GuardError('decision_already_resolved', required_action='use_confirmed_values', retryable=True)
    return {**args, 'questions': remaining}


def create_card(sessions, sid, args):
    validate("ask_decision", args)
    questions = args["questions"]
    for rows in [questions, *(q["options"] for q in questions)]:
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("duplicate_decision_id")
    card = dict(args, card_id=new_id("CARD"), kind="ask_decision", status="pending")
    with sessions._session_lock(sid):
        session = sessions.get(sid)
        card['evidence_digest'] = _evidence(session['draft'])
        cards = session.setdefault("pending_cards", [])
        for old in cards:
            if old.get("kind") == "ask_decision" and old["status"] == "pending":
                old["status"] = "expired"
        cards.append(card)
        sessions._save(session, "card.pending", {"card_id":card["card_id"]})
    return card


def supersede_pending_cards(sessions, sid):
    """Expire any open ask_decision cards when the user replies directly via chat."""
    with sessions._session_lock(sid):
        session = sessions.get(sid)
        changed = False
        for card in session.get("pending_cards", []):
            if card.get("kind") == "ask_decision" and card.get("status") == "pending":
                card["status"] = "expired"
                card["reason"] = "superseded_by_user_reply"
                changed = True
        if changed:
            sessions._save(session, "card.superseded")
    return changed


def answer_card(sessions, sid, card_id, answers):
    with sessions._session_lock(sid):
        session = sessions.get(sid)
        card = next((c for c in session.get("pending_cards", []) if c["card_id"] == card_id), None)
        if not card or card["status"] != "pending" or card.get("kind") != "ask_decision":
            return None
        if set(answers) != {q["id"] for q in card["questions"]}:
            raise ValueError("incomplete_decision")
        lines = []
        for q in card["questions"]:
            values = answers[q["id"]]
            ids = values["options"]
            labels = {opt["id"]:opt["label"] for opt in q["options"]}
            custom = values.get("custom", "")
            if (not ids and not custom or set(ids)-labels.keys() or custom and not q.get("allow_custom")
                    or not q.get("multiple") and len(ids) + bool(custom) > 1):
                raise ValueError("invalid_selection")
            lines.append(q["question"] + " → " + "、".join([*(labels[i] for i in ids), *([custom] if custom else [])]))
        card.update(status="acted", answers=answers)
        safe_action = sanitize_research_prompt("; ".join(lines))
        ledger = session.setdefault("agent_ledger", [])
        ledger.append({"role":"system", "content":f"[Human Decision] card={card_id} {safe_action}"})
        sessions._save(session, "card.acted", {"card_id":card_id, "answers":answers})
        return "\n".join(lines)
