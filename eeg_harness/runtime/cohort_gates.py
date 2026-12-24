"""A single statistics decision bound to every adopted task and reviewed epoch version."""
from ..core.objects import object_hash
from ..pipeline.reuse import epoch_review_id

VALID_WINDOW_POLICIES = frozenset({"uniform", "individualized"})


def detect_heterogeneous_windows(store, jobs):
    """Return {task::window: {subject_id: [start_ms, end_ms]}} where bounds differ across subjects."""
    by_task_window = {}
    for jid in jobs:
        cfg = store.load_config(jid) or {}
        spec = cfg.get("study_report") or {}
        windows = spec.get("windows") if isinstance(spec, dict) else None
        if not isinstance(windows, dict) or not windows:
            continue
        task = str(cfg.get("task") or "").strip() or "default"
        sid = str((cfg.get("identity") or {}).get("subject_id") or jid)
        for name, bounds in windows.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            try:
                lo_ms = round(float(bounds[0]) * 1000.0, 6)
                hi_ms = round(float(bounds[1]) * 1000.0, 6)
            except (TypeError, ValueError):
                continue
            by_task_window.setdefault((task, str(name)), {})[sid] = [lo_ms, hi_ms]
    conflicts = {}
    for (task, name), subj_map in sorted(by_task_window.items()):
        distinct = {tuple(v) for v in subj_map.values()}
        if len(distinct) > 1:
            conflicts[f"{task}::{name}"] = dict(sorted(subj_map.items()))
    return conflicts


def bindings(store, jobs):
    result = {}
    for jid in jobs:
        cfg = store.load_config(jid)
        review_id = epoch_review_id(store, jid)
        if not review_id:
            raise ValueError('epochs_review_required')
        result[jid] = {'epochs': store.active_id(jid, 'epochs'), 'epoch_review': review_id,
                       'protocol': cfg.get('study_report'), 'erp': cfg.get('erp'), 'task': cfg.get('task'),
                       'subject': (cfg.get('identity') or {}).get('subject_id')}
    return result


def ensure_stats_gate(workspace, sid, jobs):
    inputs = bindings(workspace.store, jobs)
    conflicts = detect_heterogeneous_windows(workspace.store, jobs)
    sessions = workspace.sessions
    with sessions._session_lock(sid):
        return _ensure_card(sessions, sid, inputs, conflicts)


def _ensure_card(sessions, sid, inputs, conflicts=None):
    cid = 'COHORT-STATS-' + object_hash(inputs)
    session = sessions.get(sid)
    match = None
    prior = False
    for card in session.get('pending_cards', []):
        if card.get('gate') != 'cohort_stats_confirm':
            continue
        if card.get('evidence', {}).get('bindings') == inputs:
            prior = True
            if card['status'] != 'expired':
                match = card
        elif card['status'] == 'pending':
            sessions.set_card(sid, {**card, 'status': 'expired'})
    if match:
        if conflicts and not match.get('evidence', {}).get('heterogeneous_windows'):
            updated = {**match, 'evidence': {**match['evidence'], 'heterogeneous_windows': conflicts}}
            return sessions.set_card(sid, updated)
        return match
    if prior:
        cid += '-' + str(session['journal_head']['sequence'])
    evidence = {'bindings': inputs}
    if conflicts:
        evidence['heterogeneous_windows'] = conflicts
    return sessions.set_card(sid, {'card_id': cid, 'job_id': None, 'gate': 'cohort_stats_confirm', 'scope': 'cohort',
        'status': 'pending', 'evidence': evidence, 'upstream_stamp': {'inputs': object_hash(inputs)}})


def confirm_stats_gate(workspace, sid, card, decision, actor, *, note="", window_policy=None, window_policy_basis=""):
    from ..application.cohort_state import get_adopted_job_ids
    if decision not in {'accept', 'reject'} or actor not in {'user', 'cli-user'}:
        raise ValueError('invalid_cohort_decision')
    if card['status'] == 'acted':
        return card['receipt']
    jobs = get_adopted_job_ids(workspace, sid)
    current = bindings(workspace.store, jobs)
    if current != card['evidence']['bindings']:
        raise ValueError('statistics_review_stale')
    conflicts = detect_heterogeneous_windows(workspace.store, jobs)
    policy = str(window_policy or 'uniform').strip().lower()
    if policy not in VALID_WINDOW_POLICIES:
        raise ValueError('invalid_window_policy')
    basis = str(window_policy_basis or note or '').strip()
    if decision == 'accept' and conflicts:
        if policy != 'individualized' or not basis:
            raise ValueError('heterogeneous_metric_windows_require_policy')
    receipt = dict(card_id=card['card_id'], decision=decision, decided_by=actor,
                   review_level='human_verified', window_policy=policy)
    if basis:
        receipt['window_policy_basis'] = basis
    if note:
        receipt['note'] = note
    workspace.sessions.set_card(sid, {**card, 'status': 'acted', 'receipt': receipt})
    return receipt


def active_window_policy(store, jobs):
    """Resolve authorized (window_policy, window_policy_basis) from accepted stats gate or job config."""
    from ..application.sessions import SessionStore
    if not jobs:
        return "uniform", ""
    cfg0 = store.load_config(jobs[0]) or {}
    if cfg0.get("cohort_stats_session"):
        try:
            sessions = SessionStore(store.root / '_sessions')
            session = sessions.get(cfg0['cohort_stats_session'])
            from ..application.cohort_state import get_adopted_job_ids
            from ..application.workspace import WorkspaceService
            current = bindings(store, get_adopted_job_ids(WorkspaceService(store), session['session_id']))
            for card in session.get('pending_cards', []):
                if (card.get('gate') == 'cohort_stats_confirm'
                        and card.get('evidence', {}).get('bindings') == current
                        and card.get('status') == 'acted'
                        and (card.get('receipt') or {}).get('decision') == 'accept'):
                    receipt = card['receipt']
                    return (
                        str(receipt.get('window_policy') or 'uniform'),
                        str(receipt.get('window_policy_basis') or receipt.get('note') or ''),
                    )
        except (ValueError, KeyError, OSError):
            pass
    policies = set()
    bases = []
    for jid in jobs:
        spec = (store.load_config(jid) or {}).get('study_report') or {}
        if isinstance(spec, dict) and spec.get('window_policy'):
            policies.add(str(spec['window_policy']))
            if spec.get('window_policy_basis'):
                bases.append(str(spec['window_policy_basis']))
    if len(policies) == 1:
        policy = next(iter(policies))
        if policy in VALID_WINDOW_POLICIES:
            return policy, bases[0] if bases else ""
    return "uniform", ""


def review_identity(store, jid):
    from ..application.sessions import SessionStore
    cfg = store.load_config(jid)
    if not cfg.get('cohort_stats_session'):
        review = store.load_review(jid, 'stats_decisions')
        if not review or review.decision not in {'accept', 'modify'} or review.decided_by not in {'user', 'cli-user'}:
            raise ValueError('statistics_review_required')
        if review.evidence.get('protocol_hash') != object_hash(cfg.get('study_report')) or review.evidence.get('epochs_id') != store.active_id(jid, 'epochs'):
            raise ValueError('statistics_review_stale')
        return review.review_id
    sessions = SessionStore(store.root / '_sessions')
    session = sessions.get(cfg['cohort_stats_session'])
    from ..application.cohort_state import get_adopted_job_ids
    from ..application.workspace import WorkspaceService
    current = bindings(store, get_adopted_job_ids(WorkspaceService(store), session['session_id']))
    for card in session['pending_cards']:
        if card.get('gate') == 'cohort_stats_confirm' and card.get('evidence', {}).get('bindings') == current and jid in current and card.get('status') == 'acted' and card['receipt']['decision'] == 'accept':
            return card['card_id']
    raise ValueError('statistics_review_required')
