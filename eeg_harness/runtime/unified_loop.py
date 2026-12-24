"""A single bounded tool loop for planning, ongoing work, and follow-up questions."""
import json
import re
from ..agent import llm
from ..core.objects import object_hash
from . import trajectory
from .guards import GuardError, check_authority
from .tools_schema import TOOLS, validate
from .turn_tools import TurnTools
from .decisions import supersede_pending_cards
from . import trace

SYSTEM = ('你是 EEG 科研助手。只依据已测事实、已登记的任务语义和人工决定。先查挂载体检或账本，需要参数契约时检索算子，'
          '当用户要求先看可行性或先核对时，用 inspect_workspace 汇报各组可用范围和阻塞原因，等用户决定后再登记和提案。'
          '跨组比较先分清被试、记录所属任务和任务内事件条件。只比较已确认的共同任务，逐阶段核对标记、时序、基线与测量口径。'
          '次数相同不足以认定范式版本。待核的版本或身份不能冻结、合并或用占位身份代替。挂载推断与用户组表矛盾时暂停并指出冲突。'
          '涉及时序或截止点时先查 inspect_workspace 的 events。已知起止码时按目标 records 和有向 event_pairs 查证，'
          '只按回执中的方向和范围报告，不能用结束到下一起点的间隔。相邻事件本身不证明配对语义。'
          '对比日志时区分每个条件的次数与阶段试次总数，避免将同一试次的多个标记重复计数。'
          '现有契约无法表达的要求应停止该项并说明具体缺口，避免反复搜索近义词。'
          '用户拒绝近似时，直接说明实测差异和限制，禁止提交替代或部分方案。'
          '汇报分段数时查 inspect_ledger 的 facts，分清单槽 n_epochs 和所查范围 total_epochs。仅汇报 goal.verified_files 中的已验证交付。'
          '搜索 compose 可查看组装方案的字段。首次规划或返工都用 propose_pipeline。只计算用户要求的内容。'
          '不要猜事件码、诊断疾病、作因果推断、代签或把拟案说成已执行。只有真缺项时才用 ask_decision 合并询问。'
          '核查两份记录是否重复采集时用 inspect_sources 对照通道、事件时间轴与文件，身份需人工确认。'
          '仅当用户明确要求将多份来源登记待核时调用 hold_sources，无需事件映射。以工具回执和 pending_source_groups 为准。'
          '用 goal.gaps 核对未完成项，当前参数可从 slots 读取。只有比较同一槽位的两个版本才使用 diff。'
          '用户指代当前选中通道时以本轮 focus.channel 为准，缺少选中通道时先追问。'
          '已有采用版本时，仅增减交付物或修改图形用 update_deliverables，一次提交本轮全部交付修改。后端会自动处理导出与必要审签。成功登记后直接汇报待交付项。'
          '若同一句话既要局部返工（propose_pipeline mode=patch）又要改绘图通道或交付物状态，请同时调用 propose_pipeline 和 update_deliverables（同轮先提案再改交付，或在系统提示下一轮补调），后端会将交付改动暂存为待采用后生效。'
          '若工具回执为 request_coverage_mismatch，按 issues 在同一轮补齐或修正方案，不得忽略用户列出的通道、任务与窗口，也不得把旧版交付当作本轮完成。'
          '响应码仅核数。只使用本会话句柄。在确认前，参数变化必须是提案。用简洁中文给出实际结果或下一项需要研究者的决定。')


def _turn_tools(request):
    """Restrict explicit review-only turns even if a provider emits a hidden call."""
    limit = re.search(r'(?:^|[，。；！？,;!?\n])\s*(?:本轮|现在|这次)?(?:先)?(?:只|仅)(?:做|进行)?'
                      r'(核对|核查|查看|检查|复核|登记|冻结|锁定)', request)
    if not limit:
        return TOOLS
    # A second, explicit downstream instruction makes this a compound request.
    if re.search(r'(?:并且|并|然后|再|同时|接着|[，。；,;\n])\s*(?:请|帮我|继续|直接)?'
                 r'(?:处理|重跑|运行|分析|生成|画|导出|交付|出图|给出方案|给我|追加|补做)', request[limit.end():]):
        return TOOLS
    allowed = {'inspect_workspace', 'inspect_sources', 'inspect_ledger', 'search_operators', 'ask_decision'}
    if limit[1] == '登记':
        allowed.update({'configure_study', 'hold_sources'})
    return [tool for tool in TOOLS if tool['function']['name'] in allowed]


def compact(ledger):
    turns = [i for i,m in enumerate(ledger) if m['role']=='user']
    cutoff = turns[-10] if len(turns)>12 else 0
    read_ids = set()
    result = []
    for i,m in enumerate(ledger):
        if i<cutoff:
            read_ids.update(c['id'] for c in m.get('tool_calls',[]) if c['function']['name'].startswith(('inspect_', 'search_')))
            if m.get('tool_call_id') in read_ids and len(m['content'])>512:
                m = dict(m,content='{"archived_read":true}')
        result.append(m)
    return result


def _business_state(env):
    """Exclude journal sequence, tool IDs and timestamps from the retry boundary."""
    session = env.ws.sessions.get(env.sid)
    draft = session['draft']
    state = draft.get('runtime_state', {})
    return object_hash({
        'draft': {k: draft.get(k) for k in ('mount_id', 'study_spec', 'plot_options', 'tensor_options',
                                            'requested_deliverables', 'last_deliverables_stamp')},
        'state': {k: state.get(k) for k in ('agent_study', 'confirmed_records', 'active_job_ids',
                                            'request_constraints', 'rework_jobs')},
        'deliveries': {k: v.get('status') for k, v in state.get('deliverables', {}).items()},
        'runs': [(r.get('job_id'), r.get('adopted'), r.get('state')) for r in session.get('runs', [])],
        'adopted': {k: row.get('adopted_job_id') for k, row in
                    (draft.get('cohort_state') or {}).get('slots', {}).items()},
        'gates': [(c.get('gate'), c.get('status')) for c in session.get('pending_cards', []) if c.get('gate')],
    })


def _new_evidence(seen, name, args, receipt):
    if name == 'search_operators':
        # A new query or a subset of previously seen contracts is not a discovery.
        items = receipt.get('operators', [receipt])
        keys = {(name, object_hash(item)) for item in items}
    else:
        keys = {(name, object_hash(args), object_hash(receipt))}
    new = bool(keys - seen)
    seen.update(keys)
    return new


def _delivery_summary(env, receipt):
    if receipt['status'] == 'delivery_followup_pending':
        return '交付修改已暂存，待目标返工通过审签并采用后再处理。'
    parts = ['本轮交付修改已登记。']
    plot = receipt.get('plot_options') or {}
    channels = plot.get('channels') or ([plot['channel']] if plot.get('channel') else [])
    if channels:
        parts.append('绘图通道为' + '、'.join(channels) + '。')
    if 'tmin_ms' in plot and 'tmax_ms' in plot:
        parts.append(f"显示范围为 {plot['tmin_ms']:g}–{plot['tmax_ms']:g} ms。")
    if receipt.get('selected_trials') is not None:
        parts.append(f"训练张量已选定 {receipt['selected_trials']} 段。")
    slots = (receipt.get('table_plan') or {}).get('slots', [])
    if slots:
        windows = [s['metric_windows_s'] for s in slots]
        if all(w == windows[0] for w in windows):
            bounds = '、'.join(f'{name} {lo*1000:g}–{hi*1000:g} ms' for name, (lo, hi) in windows[0].items())
            parts.append('沿用已有 ERP 波形，指标窗为 ' + bounds + '。')
        else:
            parts.append('各记录的指标窗不同，将分别沿用原窗。')
    parts.extend([_turn_state_summary(env), '文件和待审状态请查看交付中心。'])
    return ''.join(parts)


def _turn_state_summary(env):
    """Backend-generated state sentence used when the loop stops on budget."""
    from .deliverables import NAMES
    state = env.ctrl.snapshot()
    parts = []
    if state.get('proposed_plan'):
        parts.append('有待确认方案')
    if state.get('followup_proposal'):
        parts.append('有待确认的局部返工或追加方案')
    deliveries = {k: (v or {}).get('status') for k, v in (state.get('deliverables') or {}).items()}
    pending = sorted(k for k, v in deliveries.items() if v in ('pending', 'requested'))
    if pending:
        labels = {'feature_table_csv': '特征长表', 'psd_figures': '功率谱图', 'tfr_figures': '时频图',
                  'connectivity_figures': '连接矩阵图'}
        parts.append('待交付：' + '、'.join(labels.get(k) or NAMES[k][0] for k in pending if k in labels or k in NAMES))
    if any(item.get('status') == 'received' for item in state.get('interjections', [])):
        parts.append('有未处理请求')
    if not parts:
        return ''
    return '；'.join(parts) + '。'


def run_queued_turn(ws, sid, mid, *, on_status=None):
    from .coordinator import SessionCoordinator
    ctrl = SessionCoordinator(ws, sid)
    def claim(state, session):
        for item in state.get('interjections', []):
            if item['status'] in ('processing', 'awaiting_turn'):
                if item['id'] != mid or item['status'] != 'awaiting_turn':
                    return None
                item['status'] = 'processing'
                return item
    item = ctrl.change('runtime.interjection_claimed', claim)
    if not item:
        return {}
    try:
        result = run_turn(ws, sid, item['text'], on_status=on_status, queued_mid=mid, **item.get('focus', {}))
    except Exception:
        ctrl.settle(mid, 'deferred', 'conversation_error')
        raise
    ctrl.settle(mid, 'deferred' if result['mode'] == 'stopped' else 'processed', 'conversation_turn')
    return result


def run_turn(ws, sid, text, *, on_status=None, queued_mid=None, **focus):
    sessions = ws.sessions
    user = {'message_id': queued_mid} if queued_mid else sessions.add_message(sid, 'user', text)
    env = TurnTools(ws, sid, text, user["message_id"], **focus)
    supersede_pending_cards(sessions, sid)
    initial_tools = tools = _turn_tools(env.request)
    allowed = {tool['function']['name'] for tool in tools}
    observation = env.header()
    if tools is not TOOLS:
        observation['turn_constraint'] = '只进行本轮指定的核查或登记。冻结需要实际快照回执，缺少条件时说明缺口并暂停，不能以处理提案替代。'
    env.registry.check(observation)
    trace.write(sessions, sid, env.mid, observation=observation, message={"mode": "v3_started"})
    old = sessions.get(sid).get('agent_ledger', [])
    header = {'role':'system','content':json.dumps(observation, ensure_ascii=False)}
    start = {'role':'user','content':env.request}
    history = [{'role':'system','content':SYSTEM}, *compact(old), header, start]
    current = [start]
    body = ''
    called = False
    reasoning = []
    interrupted = False
    stop_reason = 'unknown'
    rounds = 0
    tool_calls_count = 0
    dedupe_count = 0
    failures = {}
    permanent_failures = {}
    seen = set()
    delivery = None
    delivery_followup_prompted = False
    error_codes = []
    no_progress = 0
    for step in range(8):
        rounds = step + 1
        if env.ctrl.is_cancelled():
            env.mode, body = 'stopped', '已停止规划。'
            stop_reason = 'cancelled'
            break
        if callable(on_status):
            on_status(f'正在分析 · {step+1}/8')
        summarizing = bool(delivery) and not delivery_followup_prompted
        hint = ''
        if delivery_followup_prompted:
            tools = [tool for tool in initial_tools if tool['function']['name'] == 'update_deliverables']
            hint = '局部返工提案已生成。本轮用户同时提出了绘图通道或交付物限制/修改，请立即调用 update_deliverables 将本轮交付改动暂存为 pending_delivery_followup（返工采用前不会提前出图）。'
        elif summarizing:
            tools = [tool for tool in tools if tool['function']['name'] == 'inspect_ledger']
            hint = '交付请求已记录。仅总结本轮登记、待处理和待审事项，禁止再次写入。'
        if step == 7:
            gaps = env.inspect_ledger(scope='goal').get('gaps', [])
            hint += '剩余 1 次模型往返，请根据已核实的事实收束。当前缺口：' + json.dumps(gaps[:8], ensure_ascii=False)
        prompt = [dict(history[0], content=SYSTEM + hint), *history[1:]] if hint else history
        env.registry.check(prompt)
        called = True
        try:
            response = llm.chat(prompt, tools=tools, tool_choice="auto")
        except (llm.LLMError, OSError) as exc:
            trace.write(sessions, sid, env.mid, step=step, message={"mode": "model_error", "error": type(exc).__name__})
            if not delivery:
                raise
            interrupted = True
            stop_reason = 'model_error'
            body = '模型连接中断。' + _delivery_summary(env, delivery)
            break
        if response.get("reasoning_content"):
            try:
                reasoning.append({"step": step, "text": env.registry.sanitize(response["reasoning_content"])})
            except ValueError:
                pass
        llm.check_interruption()
        calls = response.get('tool_calls') or []
        if not calls:
            if delivery_followup_prompted and env.pause:
                body = env.summary
                stop_reason = 'awaiting_user'
            else:
                body = (_delivery_summary(env, delivery) if delivery else
                        env.registry.sanitize(response.get('content') or '请补充分析目标。'))
                stop_reason = 'model_finished'
            break
        # Canonical call IDs are unique across archived turns and safe to export.
        public_calls = []
        replies = []
        progressed = False
        for i, call in enumerate(calls[:16]):
            fn = call.get('function') or {}
            name = fn.get('name', '')
            call_id = f'c{len(old)}_{step}_{i}'
            args = {}
            signature = None
            try:
                args = json.loads(fn.get('arguments', '{}'))
                json.dumps(args, allow_nan=False)
                env.registry.check(args)
            except (ValueError, TypeError):
                args = {}
                receipt = {'error_code':'invalid_or_unredacted_arguments'}
            else:
                action = (name, object_hash(args))
                signature = (*action, _business_state(env))
                if env.pause and not (
                    name == 'update_deliverables'
                    and env.mode == 'awaiting_action_confirm'
                    and (env.ctrl.snapshot().get('followup_proposal') or {}).get('tool') == 'fork_slot_rework'
                ):
                    receipt = {'error_code': 'awaiting_user'}
                elif delivery and not (name == 'inspect_ledger' and isinstance(args, dict)
                                     and args.get('scope') in {'deliverables', 'goal', 'facts', 'slots'}):
                    dedupe_count += 1
                    receipt = {'error_code': 'delivery_already_registered', 'status': delivery['status'],
                               'required_action': 'summarize_registered_changes', 'retryable': False}
                elif signature in failures or signature in permanent_failures:
                    # Identical failing call: do not replay it; suggest a different path.
                    dedupe_count += 1
                    receipt = {'error_code': 'repeated_failed_call',
                               'previous_error_code': failures.get(signature) or permanent_failures[signature],
                               'required_action': 'change_arguments_or_ask_decision_or_report_gap',
                               'retryable': False}
                else:
                    try:
                        if name not in allowed and tools is not TOOLS:
                            raise GuardError('outside_requested_scope', allowed=sorted(allowed))
                        check_authority(args)
                        validate(name,args)
                        receipt = getattr(env,name)(**args)
                    except GuardError as error:
                        receipt = error.receipt
                    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
                        code = str(error)
                        receipt = {'error_code':code if re.fullmatch('[a-z_:.]{1,96}',code) else 'invalid_tool_arguments'}
            try:
                env.registry.check(receipt)
            except ValueError:
                receipt = {
                    'error_code': 'unsafe_tool_receipt',
                    'required_action': 'report_receipt_redaction_block_or_use_other_scope',
                    'retryable': False,
                }
            tool_calls_count += 1
            code = receipt.get('error_code') if isinstance(receipt, dict) else None
            if code:
                error_codes.append(str(code))
                if signature and signature not in failures and code != 'repeated_failed_call':
                    failures[signature] = str(code)
                    if receipt.get('retryable') is False:
                        # A non-retryable result is only final for this business
                        # state.  Registration, adoption, or another state change
                        # may make the same call valid on a later round.
                        permanent_failures[signature] = str(code)
                    progressed |= _new_evidence(seen, name, {}, receipt)
            else:
                if name == 'update_deliverables' and receipt.get('status') in {
                        'delivery_request_registered', 'delivery_followup_pending'}:
                    delivery = receipt
                progressed |= _new_evidence(seen, name, args, receipt)
            public_calls.append({'id':call_id,'type':'function','function':{'name':name if name in {t['function']['name'] for t in TOOLS} else 'unknown', 'arguments':json.dumps(args,ensure_ascii=False)}})
            replies.append({'role':'tool','tool_call_id':call_id,'content':json.dumps(receipt,ensure_ascii=False)})
        trace.write(sessions, sid, env.mid, step=step,
                    calls=[(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in public_calls],
                    receipts=[json.loads(r["content"]) for r in replies])
        content = env.registry.sanitize(response.get("content") or "")
        additions = [{"role": "assistant", "content": content, "tool_calls": public_calls}, *replies]
        current.extend(additions)
        history.extend(additions)
        if env.pause:
            if not delivery_followup_prompted and step < 7 and env.needs_delivery_followup():
                delivery_followup_prompted = True
                continue
            body = env.summary
            stop_reason = 'awaiting_user'
            break
        if summarizing or (delivery and step == 7):
            body = _delivery_summary(env, delivery)
            stop_reason = delivery['status']
            break
        no_progress = 0 if progressed else no_progress + 1
        if no_progress >= 2:
            stop_reason = 'no_progress'
            interrupted = True
            body = '连续两轮未取得新进展，已暂停。'
            if all(c['function']['name'] == 'search_operators' for c in public_calls):
                body += '检索未发现新的可用算子，尚未确认能满足这项要求。'
            elif error_codes:
                body += '工具调用未解决当前问题，已保留错误记录。'
            body += _turn_state_summary(env)
            break
    if not body:
        interrupted = True
        stop_reason = 'budget_exhausted'
        body = '本轮工具调用已达上限，已保留核对记录。' + _turn_state_summary(env)
    # Summaries used for training remain in handle space. UI may resolve local names.
    final = {'role':'assistant','content':env.registry.sanitize(body)}
    current.append(final)
    with sessions._session_lock(sid):
        session = sessions.get(sid)
        session.setdefault('agent_ledger', []).extend(current)
        sessions._save(session,'runtime.turn_completed')
    trajectory.save(ws.store.root, env.registry, initial_tools, [history[0], header, *current],
                    session_id=sid, turn_id=env.mid, reasoning=reasoning,
                    interrupted=interrupted or stop_reason == 'cancelled',
                    request_binding=trajectory.request_binding(env.mount_id, env.constraints))
    trace.write(sessions, sid, env.mid, message={
        "mode": env.mode, "llm_called": called, "stop_reason": stop_reason,
        "rounds": rounds, "tool_calls": tool_calls_count, "deduplicated": dedupe_count,
        "error_codes": sorted(set(error_codes))})
    answer = sessions.add_message(sid,'agent',env.registry.display(final['content']),**env.meta)
    return dict(ok=True,command='chat',session_id=sid,mode=env.mode,llm_called=called,reply=answer['text'],user_message_id=user['message_id'],reply_message_id=answer['message_id'])
