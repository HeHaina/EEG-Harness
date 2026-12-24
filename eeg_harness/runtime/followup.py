"""Bounded dialogue for an existing session. Mutations bind to the observed adopted versions."""
import json
from ..agent import llm
from ..agent.intent import sanitize_research_prompt
from ..application.cohort_state import get_adopted_slots, adopt_and_sync, register_cohort_snapshot
from ..application.derive import fork_run_with_patch
from ..core.objects import new_id, object_hash
from . import study_actions
from .coordinator import SessionCoordinator
from .dsp_worker import dispatch


_DELIVERABLE_ZH = {
    'mi_erd_ers_figures': '个人与群体 ERD/ERS 图',
    'erp_figures': 'ERP 条件与差异波图',
    'clean_raw': '每人一份干净预处理 .fif',
    'tensor': '队列机器学习张量 (X, y, subjects)',
    'stats_table': '统计长表与组汇总',
    'word_report': 'Word 研究报告',
    'mne_script': 'MNE 复现脚本',
}
_STATUS_ZH = {'pending': '待生成', 'cancelled': '已取消', 'deferred': '暂缓'}


def _format_deliverable_changes(args: dict) -> str:
    added = [_DELIVERABLE_ZH.get(k, k) for k, v in args.items() if v == 'pending']
    cancelled = [_DELIVERABLE_ZH.get(k, k) for k, v in args.items() if v == 'cancelled']
    deferred = [_DELIVERABLE_ZH.get(k, k) for k, v in args.items() if v == 'deferred']
    parts = []
    if added:
        parts.append('新增/待导出：' + '、'.join(added))
    if cancelled:
        parts.append('已取消：' + '、'.join(cancelled))
    if deferred:
        parts.append('已暂缓：' + '、'.join(deferred))
    summary = '；'.join(parts) if parts else '已按最新要求调整交付清单'
    suffix = '，正在按当前采用的队列版本为你导出。' if added else '。'
    return f'已更新本次队列的交付要求（{summary}）{suffix}'


def _format_action_proposal(name: str, args: dict, slot: dict | None, job: str | None) -> str:
    subj = (slot or {}).get('subject_id') or (slot or {}).get('slot_key') or ''
    task = (slot or {}).get('task') or ''
    target = f'{subj}（{task}）' if subj and task else (subj or '当前队列')
    if name == 'fork_slot_rework':
        patch = args.get('patch') or {}
        bits = []
        if isinstance(patch.get('filter'), dict):
            fl = patch['filter']
            bits.append(f"带通滤波调整为 {fl.get('l_freq', '—')}–{fl.get('h_freq', '—')} Hz")
        if isinstance(patch.get('ica'), dict):
            ic = patch['ica']
            if 'n_components' in ic:
                nv = ic['n_components']
                nv_s = f'{nv * 100:.0f}% 方差' if isinstance(nv, float) and 0 < nv < 1 else f'{nv} 个成分'
                bits.append(f'ICA 成分数调整为 {nv_s}')
            if 'method' in ic:
                bits.append(f"ICA 算法调整为 {ic['method']}")
            if 'iclabel_thresholds' in ic:
                bits.append('更新 ICLabel 建议阈值')
        if isinstance(patch.get('epoch'), dict):
            ep = patch['epoch']
            bits.append(f"分段窗口调整为 {ep.get('tmin', '—')}–{ep.get('tmax', '—')} s")
        if 'epoch_qc_uv' in patch:
            bits.append(f"坏段阈值调整为 ±{patch['epoch_qc_uv']} µV")
        if not bits:
            bits.append('按指定参数派生新版本（原版本保持不变）')
        return f'已拟定单记录局部返工方案（对象：{target}，仅重算该记录，其余成员保持原版）：\n- ' + '\n- '.join(bits)
    if name == 'adopt_slot_version':
        mode_txt = '保留为独立对照副本' if args.get('mode') == 'keep_copy' else '替换为当前队列采用版本并刷新下游交付'
        return f'已拟定版本采用操作（对象：{target}）：{mode_txt}。确认后立即执行。'
    if name == 'propose_measurement':
        op = args.get('operator') or ''
        op_zh = {
            'extract_spectral': '功率谱密度（PSD）特征表',
            'extract_tfr': '时频（TFR）特征表',
            'summarize_tfr': '时频窗汇总表',
            'extract_mi': '运动想象 ERD/ERS 指标表',
            'extract_connectivity': '脑电功能连接（wPLI）指标表',
        }.get(op, '指标长表')
        return f'已拟定队列指标计算方案：生成「{op_zh}」并导出 CSV 长表（基于当前已采用的队列分段，不改动预处理结果）。确认后立即执行。'
    return '已拟定变更方案，请确认后执行。'


def _format_diff_summary(diff: dict) -> str:
    if not isinstance(diff, dict):
        return str(diff)
    lines = ['已对比同一记录的两个版本差异：']
    if diff.get('config_diff'):
        lines.append('- 参数变更：' + '；'.join(f'{k}: {v}' for k, v in list(diff['config_diff'].items())[:8]))
    if diff.get('metrics_diff') or diff.get('summary'):
        lines.append('- 结果变化：' + str(diff.get('summary') or diff.get('metrics_diff')))
    if len(lines) == 1:
        lines.append('- 两版配置与关键质控指标无显著差异。')
    return '\n'.join(lines)


def tool(name, description, properties, required=()):
    return {'type':'function','function':{'name':name,'description':description,'parameters':{
        'type':'object','properties':properties,'required':list(required),'additionalProperties':False}}}


def turn(ws, sid, text, *, active=None, use_model=None):
    ctrl = SessionCoordinator(ws,sid)
    state = ctrl.snapshot()
    pending = state.get('followup_proposal')
    explicit = pending and text.strip() == '执行已确认方案 ' + pending['id']
    if not explicit and (use_model is False or not llm.is_configured()):
        return None
    sess = ws.sessions.get(sid)
    if not sess.get('runs'):
        return None
    slots = get_adopted_slots(ws,sid)
    jobs = {f'run_{i}':r['job_id'] for i,r in enumerate(sess['runs'],1)}
    alias = {v:k for k,v in jobs.items()}
    targets = pending.get("jobs") if explicit else None
    adopted = {row["adopted_job_id"] for row in slots}
    stale = targets is not None and (not set(targets) <= adopted or (pending.get("scope") == "cohort" and pending["tool"] == "propose_measurement" and set(targets) != adopted))
    binding = None if stale else object_hash(study_actions.inputs(ws, sid, targets))
    from .trace import write
    msg = ws.sessions.add_message(sid,'user',text)
    def reply(mode, body, *, runs=None, **meta):
        write(ws.sessions,sid,msg['message_id'],message={'mode':mode,'request':sanitize_research_prompt(body)})
        answer = ws.sessions.add_message(sid,'agent',body,**meta)
        return dict(ok=True, mode=mode, reply=body, session_id=sid, llm_called=not explicit,
                    user_message_id=msg['message_id'], reply_message_id=answer['message_id'], runs=runs or [])
    if explicit:
        if pending['binding'] != binding:
            return reply('stale_proposal','采用记录或分段已更新，请按当前版本重新拟案。')
        action, args = pending['tool'], pending['args']
        def accepted(state, session):
            state.pop("followup_proposal", None)
            if action == 'fork_slot_rework':
                rework_ids = [r['job_id'] for r in results]
                state['rework_jobs'] = rework_ids
                pf = state.get('pending_delivery_followup')
                if isinstance(pf, dict) and pf.get('proposal_id') == pending['id']:
                    pf['rework_jobs'] = list(rework_ids)
                state.setdefault('parameter_sources', {}).update({k: 'confirmed_decision' for k in args['patch']})
            if action in ('fork_slot_rework', 'propose_measurement'):
                state['delivery_turn_id'] = pending['message_id']
            session.setdefault("agent_ledger", []).append({
                "role": "system", "content": f"[Human Action] action_confirmed {action} jobs={len(targets or [pending['job']])}"})
        if action == 'fork_slot_rework':
            from ..application.record_patch import validate
            from ..application.derive import apply_record_patch
            from ..measures.erp import metric_windows
            jobs_to_fork = targets or [pending["job"]]
            for base in jobs_to_fork:
                validate(ws.store, base, ws.store.load_config(base), args["patch"])
            constraints = state.get('request_constraints')
            if isinstance(constraints, dict) and constraints.get('constraints'):
                from . import request_constraints as rc
                slot_by_job = {s['adopted_job_id']: s for s in slots}
                tasks, slot_tasks, slot_windows, slot_prior = [], {}, {}, {}
                for base in jobs_to_fork:
                    cfg = ws.store.load_config(base) or {}
                    slot_info = slot_by_job.get(base) or {}
                    tname = slot_info.get('task') or cfg.get('task')
                    skey = slot_info.get('slot_key') or base
                    if tname and tname not in tasks:
                        tasks.append(tname)
                    slot_tasks[skey] = tname
                    slot_prior[skey] = {str(k): list(v) for k, v in metric_windows(cfg).items()}
                    slot_windows[skey] = {str(k): list(v) for k, v in metric_windows(apply_record_patch(cfg, args["patch"])).items()}
                win_items = [c for c in constraints['constraints']
                             if isinstance(c, dict) and c.get('field') in {'metrics.window_s', 'metrics.windows'}]
                if win_items:
                    issues = rc.compare_constraints(
                        {'constraints': win_items},
                        dict(tasks=tasks, targeted_tasks=tasks, slot_tasks=slot_tasks,
                             slot_metric_windows=slot_windows, slot_prior_windows=slot_prior),
                        phase='confirm',
                    )
                    if issues:
                        return reply('request_coverage_mismatch', '当前需求约束已更新，待确认方案未完全覆盖，请重新拟案。')
            results = []
            for base in jobs_to_fork:
                previous = next((r for r in sess["runs"] if r.get("forked_from") == base
                                 and r.get("trigger_message_id") == pending["message_id"]), None)
                if previous:
                    results.append(previous)
                else:
                    results.append(fork_run_with_patch(ws, sid, base, args["patch"], trigger_message_id=pending["message_id"]))
            ctrl.change('runtime.rework_started', accepted)
            return reply('pipeline_started', f'已创建 {len(results)} 条返工版本。', runs=results)
        if action == 'adopt_slot_version':
            slot = next(r for r in slots if pending['job'] in r['candidates'])
            if args['mode'] == 'keep_copy':
                versions = {r['slot_key']:r['adopted_job_id'] for r in slots}
                versions[slot['slot_key']] = pending['job']
                register_cohort_snapshot(ws,sid,pending['id'],'副本 '+pending['id'],versions,activate=False)
            else:
                adopt_and_sync(ws,sid,slot['slot_key'],pending['job'],auto_materialize=False)
                # Activate deferred delivery follow-up only once all target rework jobs are adopted.
                pf = ctrl.snapshot().get('pending_delivery_followup')
                if isinstance(pf, dict):
                    rework_targets = set(pf.get('rework_jobs') or pf.get('target_jobs') or [])
                    adopted_now = {r['adopted_job_id'] for r in get_adopted_slots(ws, sid)}
                    if rework_targets and pending['job'] not in rework_targets:
                        ctrl.change('runtime.delivery_followup_invalidated',
                                    lambda s, session: (s.pop('pending_delivery_followup', None),
                                                        session.setdefault('agent_ledger', []).append({
                                                            'role': 'system',
                                                            'content': '[System] pending_delivery_followup invalidated due to adopting non-target version'})))
                    elif rework_targets and rework_targets <= adopted_now:
                        from .deliverables import apply_inbox
                        from ..application.plan_composer import normalize_plot_options
                        def apply_deferred(s, session):
                            data = s.pop('pending_delivery_followup', None)
                            if not data:
                                return
                            if data.get('changes'):
                                s.setdefault('interjections', []).append({
                                    'id': new_id('MSG'), 'text': '', 'status': 'received',
                                    'proposed_patch': data['changes'], 'is_interjection': False,
                                })
                            opts = data.get('plot_options') or {}
                            if opts:
                                prev = dict(session['draft'].get('plot_options') or {})
                                if opts.keys() & {'channel', 'channels'}:
                                    prev.pop('channel' if 'channels' in opts else 'channels', None)
                                session['draft']['plot_options'] = normalize_plot_options({**prev, **opts})
                                session['draft'].pop('last_deliverables_stamp', None)
                            if data.get('tensor_options') is not None:
                                session['draft']['tensor_options'] = data['tensor_options']
                            s['delivery_turn_id'] = data.get('message_id') or pending['message_id']
                        ctrl.change('runtime.delivery_followup_activated', apply_deferred)
                        apply_inbox(ctrl, 'rework_adopted')
            ctrl.change('runtime.adoption_resolved', accepted)
            return reply('cohort_updated' if args['mode']=='replace' else 'cohort_copied','已保存选择的队列版本。')
        result = dispatch('measure',dict(workspace=str(ws.store.root),session_id=sid,action=args,binding=binding,jobs=targets))
        def finish(s,session):
            accepted(s, session)
            s.setdefault('measurements',{})[result['table_id']] = result
        ctrl.change('runtime.measurement_delivered',finish)
        return reply('delivered','指标长表 CSV 已生成。',deliverable_card_data={**result,'scope':'cohort','export_type':'stats','sections':[]})
    request = sanitize_research_prompt(text)
    selected = [alias[s['adopted_job_id']] for s in slots if s['subject_id'].casefold() in text.casefold() and
                (not s['task'] or s['task'].casefold() in text.casefold())]
    pending_by_job = {c.get('job_id'): c.get('gate') for c in (sess.get('pending_cards') or []) if c.get('status') == 'pending'}
    slot_rows = []
    for idx_s, s in enumerate(slots, 1):
        ajid = s['adopted_job_id']
        jrec = ws.store.load_job(ajid) or {}
        slot_rows.append({
            'slot': f'slot_{idx_s}',
            'task': s.get('task') or 'default',
            'adopted': alias[ajid],
            'state': jrec.get('state') or 'unknown',
            'pending_gate': pending_by_job.get(ajid),
            'candidates': [alias[j] for j in s['candidates'] if j in alias],
        })
    ledger = {'active':alias.get(active),'mentioned':selected,'n_slots':len(slot_rows),'slots':slot_rows,
              'requested':sess['draft'].get('requested_deliverables',[]),'tables':[{'id':k,'source':v.get('operator','unknown')} for k,v in state.get('measurements',{}).items() if v['binding']==binding]}
    ref = {'type':'string','enum':list(jobs)}
    kinds = set(ledger['requested']) | set(state.get('deliverables', {})) | {'erp_figures', 'mi_erd_ers_figures', 'clean_raw', 'tensor', 'stats_table', 'word_report'}
    tools = [tool('update_deliverables','Change requested delivery items independently. Preserve calculations and all omitted outputs.',
                  {k:{'type':'string','enum':['pending','cancelled','deferred']} for k in sorted(kinds)}),tool('read_ledger','Read adopted versions, active record, slot states and measurements.',{}),
        tool('query_capabilities','Read all available pipeline capabilities (preprocess/ICA/epoching/figures/export) and study measurement tools.',{}),
        tool('fork_slot_rework','Propose a parameter patch (filter/notch/reference/ICA/epoching/qc) to one identified record.',{'run':ref,'patch':{'type':'object'}},['run','patch']),
        tool('adopt_slot_version','Propose replacing one adopted version or saving an independent cohort.',{'run':ref,'mode':{'enum':['replace','keep_copy'],'type':'string'}},['run','mode']),
        tool('diff_results','Compare two versions of the same recording.',{'left':ref,'right':ref},['left','right']),
        tool('propose_measurement','Propose a measurement of the adopted cohort or reuse an existing table. Confirmation executes the operator AND the CSV export. No active individual record required.',{
             'operator':{'type':'string','enum':sorted(study_actions.MEASURES)},'parameters':{'type':'object'},'format':{'type':'string','enum':['csv']},'table_id':{'type':'string'}},['operator','parameters','format'])]
    history = [{'role':'assistant' if m['role']=='agent' else 'user','content':sanitize_research_prompt(m.get('text',''))} for m in sess['messages'][-6:] if m['role'] in {'user','agent'}]
    messages = [{'role':'system','content':'You are the EEG-Harness scientific assistant. Work only with registered EEG tools. Inspect the ledger and capabilities first. Preprocessing (filter/notch/reference/ICA/epoching) and plotting/export deliverables (including adding clean_raw .fif or tensor X.npy/y.npy/subjects.npy) ARE supported via fork_slot_rework and update_deliverables; post-epoch feature tables are supported via propose_measurement. Ask only when target or scientific parameters are genuinely ambiguous. No causal attribution. Propose changes for confirmation. STYLE RULE: Always reply in clean, concise, researcher-facing Chinese (no internal function/tool names like fork_slot_rework, update_deliverables, apply_removal_decision, detect_epoch_artifacts; no raw internal IDs like run_1/slot_1/REC-1/S1::hand_mi; no raw JSON dictionaries).'}, *[m for m in history if m['content']],
                {'role':'user','content':json.dumps({'request':request,'active':ledger['active'],'mentioned':selected},ensure_ascii=False)}]
    for _ in range(6):
        response = llm.chat(messages,tools=tools,tool_choice='auto')
        calls = response.get('tool_calls') or []
        if not calls:
            return reply('clarify',response.get('content') or '请说明要处理的记录和结果。')
        messages.append({k:response[k] for k in ('content','reasoning_content','tool_calls') if k in response} | {'role':'assistant'})
        for call in calls:
            name = call['function']['name']
            args = {}
            try:
                args = json.loads(call['function']['arguments'])
                if name == 'read_ledger' and not args:
                    receipt = ledger
                elif name == 'query_capabilities' and not args:
                    receipt = {n:t.summary_zh for n,t in study_actions.capabilities().items()}
                    receipt['pipeline_capabilities'] = {
                        'preprocess': '滤波(bandpass)、陷波(notch)、重采样(resample)、平均参考(average)与通道排除(drop_channels)',
                        'ica': 'Infomax(extended)/FastICA 分解与 MNE-ICALabel 眼电/肌电建议（人工确认）',
                        'epoching': '事件映射分段、基线校正、自适应/固定阈值坏段标记（人工确认）',
                        'deliverables': ['mi_erd_ers_figures', 'erp_figures', 'clean_raw', 'tensor', 'stats_table', 'word_report'],
                    }
                    receipt['accepted_parameter_keys'] = {n:list(study_actions.parameter_names(n)) for n in study_actions.MEASURES if n in receipt}
                    receipt['parameters'] = {'extract_tfr': 'freqs (Hz), baseline_mode, baseline_ms, windows (name to ms pair)',
                        'summarize_tfr': 'Existing source table goes in top-level table_id. parameters: mode (subtract/db/percent/zscore/none), bounds (ms pair), windows (name to ms pair). Omitted bands and rois inherit existing values.'}
                elif name == 'update_deliverables' and len(calls)==1 and args and set(args)<=kinds and all(v in ('pending','cancelled','deferred') for v in args.values()):
                    from .deliverables import apply_inbox
                    def enqueue_patch(state, session):
                        state.setdefault('interjections',[]).append({'id':msg['message_id'],'text':text,'status':'received','proposed_patch':args,'is_interjection':False})
                    ctrl.change('runtime.interjection_received',enqueue_patch)
                    apply_inbox(ctrl, 'conversation_turn')
                    write(ws.sessions,sid,msg['message_id'],observation=ledger,calls=[(name,args)],receipts=[{'status':'applied'}])
                    return reply('cohort_updated', _format_deliverable_changes(args))
                elif name == 'diff_results':
                    a,b = jobs[args['left']],jobs[args['right']]
                    if not any({a,b} <= set(s['candidates']) for s in slots):
                        raise ValueError('different_slots')
                    difference = dispatch('diff', dict(workspace=str(ws.store.root), session_id=sid,left=a,right=b))
                    return reply('comparison', _format_diff_summary(difference))
                elif name in {'fork_slot_rework','adopt_slot_version','propose_measurement'} and len(calls)==1:
                    job = None
                    if name == 'propose_measurement':
                        study_actions.validate(args)
                    else:
                        job = jobs[args['run']]
                        if name == 'fork_slot_rework':
                            from ..application.record_patch import validate
                            validate(ws.store,job,ws.store.load_config(job),args['patch'])
                        elif args['mode'] not in {'keep_copy','replace'} or ws.store.load_job(job)['state'] != 'completed':
                            raise ValueError('completed_version_required')
                    token = new_id('ACTION')
                    proposal = dict(id=token,tool=name,args=args,job=job,binding=binding,message_id=msg['message_id'])
                    ctrl.change('runtime.action_proposed',lambda s,_:s.update(followup_proposal=proposal))
                    slot = next((s for s in slots if job in s['candidates']), None) if job else None
                    summary = _format_action_proposal(name, args, slot, job)
                    write(ws.sessions,sid,msg['message_id'],observation=ledger,calls=[(name,args)],receipts=[{'status':'proposed'}])
                    return reply('awaiting_action_confirm',summary,clarify_choices=[{'label':'确认执行','reply_text':'执行已确认方案 '+token}])
                else:
                    raise ValueError('unknown_tool')
            except (KeyError,TypeError,ValueError):
                receipt = {'error':'invalid_request_or_target'}
                if name == 'propose_measurement' and isinstance(args,dict) and args.get('operator') in study_actions.MEASURES:
                    receipt['accepted_parameter_keys'] = list(study_actions.parameter_names(args['operator']))
            write(ws.sessions,sid,msg['message_id'],observation={'request':request},calls=[(name if name in {t['function']['name'] for t in tools} else 'unknown',args if isinstance(args,dict) else {})],receipts=[receipt])
            messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(receipt,ensure_ascii=False)})
    return reply('clarify','请确认本轮希望改变的参数和交付项。')
