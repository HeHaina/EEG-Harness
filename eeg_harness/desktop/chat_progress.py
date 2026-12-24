"""Project the active session's saved plan and live workers into the chat controls."""
from ..i18n import N_, tr


_PHASES = {
    'discover_records': N_('数据体检'), 'inspect_input': N_('数据体检'), 'inspect_events': N_('数据体检'),
    'preprocess': N_('预处理与 ICA'), 'ica_review': N_('预处理与 ICA'), 'apply_ica': N_('预处理与 ICA'),
    'build_epochs': N_('分段质控'), 'build_resting_epochs': N_('分段质控'),
    'compute_metrics': N_('指标汇总'), 'run_stats': N_('统计方案'), 'generate_report': N_('报告'),
}


def activity(window):
    sid = window.cur_session
    dsp = getattr(window, 'worker', None)
    if dsp and getattr(dsp, 'session_id', None) == sid:
        return 'run', dsp
    chat = getattr(window, '_chat_turns', {}).get(sid)
    if chat:
        return 'chat', chat
    delivery = getattr(window, '_deliv_worker', None)
    if delivery and delivery.session_id == sid:
        return 'delivery', delivery
    return '', None


def update_controls(window):
    kind, worker = activity(window)
    text = bool(window.chat_input.toPlainText().strip())
    stopping = bool(getattr(worker, 'stopping', False))
    stoppable = bool(kind)
    stop_button = stoppable and not text
    caption = tr('发送')
    if stop_button:
        caption = tr('正在暂停…') if stopping else tr('■ 停止')
    elif stoppable:
        caption = tr('插话')
    send = window.chat_send_btn
    send.setText(caption)
    send.setEnabled(not (stop_button and stopping))
    if send.property('stopAction') != stop_button:
        send.setProperty('stopAction', stop_button)
        send.style().unpolish(send)
        send.style().polish(send)
    window.chat_cancel_btn.setVisible(stoppable and text)
    window.chat_cancel_btn.setEnabled(not stopping)


def refresh_progress(window, session, *, live=False):
    from .app import step_description, state_label
    from .chat_timeline import gate_label
    kind, worker = activity(window)
    session = session or {}
    draft = session.get('draft', {})
    runs = session.get('runs', [])
    cache = window._timeline_reader.cached
    snapshots = {r['job_id']: cache[r['job_id']][1] for r in runs if r['job_id'] in cache}
    pending = next((j for j, s in snapshots.items() if s['job']['state'] == 'awaiting_review'), None)
    jid = worker.job_id if kind == 'run' else pending or window.cur
    snap = snapshots.get(jid, {})
    job = snap.get('job', {})
    if live and snap:
        job = window.store.load_job(jid)
    steps = snap.get('plan', {}).get('steps', [])
    phases = []
    stage = ''
    detail = ''
    if steps:
        done = set(job.get('completed_steps') or [])
        current = job.get('current_step') or next((s['id'] for s in steps if s['id'] not in done), steps[-1]['id'])
        index = 0
        for step in steps:
            phase = N_('统计方案') if step.get('gate') == 'stats_decisions' else _PHASES.get(step['name'])
            name = tr(phase) if phase else step_description(step['name'])  # i18n: dynamic
            if not phases or phases[-1] != name:
                phases.append(name)
            if step['id'] == current:
                index = len(phases) - 1
                stage = step_description(step['name'])
                if job['state'] == 'awaiting_review' and step.get('gate'):
                    stage = gate_label(step['gate'])
        if draft.get('requested_deliverables'):
            phases.append(tr('队列交付'))
            if kind == 'delivery' or all(s['job']['state'] == 'completed' for s in snapshots.values()):
                index = len(phases) - 1
        target = (snap.get('config', {}).get('identity') or {}).get('subject_id') or jid
        status = state_label(job['state'])
        if index == len(phases) - 1 and phases[-1] == tr('队列交付'):
            ledger = draft.get('runtime_state', {}).get('deliverables', {})
            target = tr('队列交付')
            status = tr('等待交付')
            if any(c.get('gate') == 'cohort_stats_confirm' and c['status'] == 'pending' for c in session.get('pending_cards', [])):
                status = tr('队列统计确认')
            elif ledger and all(v.get('status') in {'fresh', 'deferred', 'cancelled'} for v in ledger.values()):
                status = state_label('completed')
        detail = f'Step {index + 1} / {len(phases)}   ·   {target}   ·   {status}'
        if len(snapshots) > 1:
            states = [s['job']['state'] for s in snapshots.values()]
            detail += '   ·   ' + tr('{done}/{total} 条完成，{waiting} 条待审', done=states.count('completed'), total=len(states), waiting=states.count('awaiting_review'))
        track = '   →   '.join(('▸ ' if i == index else '') + name for i, name in enumerate(phases))
        detail += '\n' + track
    if kind == 'chat':
        stage = getattr(worker, 'stage', '') or tr('正在思考与规划…')
    elif kind == 'delivery':
        stage = tr('正在核对并刷新队列交付…')
    if getattr(worker, 'stopping', False):
        stage = tr('正在暂停…')
    window.chat_steps.setText(detail or stage)
    window.chat_steps.setVisible(bool(detail or stage))
    window._set_chat_thinking(bool(kind), stage)
    update_controls(window)
