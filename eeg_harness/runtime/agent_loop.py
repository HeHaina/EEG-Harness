"""Bounded planning turns. Tool results return to the same model before a proposal is frozen."""
import copy
import json

from ..agent import llm
from ..agent.intent import sanitize_research_prompt
from ..application.plan_composer import COMPOSE_PLAN_TOOL_SCHEMA, normalize_plan_spec, parse_general_intent_spec
from ..core.objects import new_id, object_hash
from ..tools.registry import available_tools
from .coordinator import SessionCoordinator


def _reader(name, description):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}


def parameter_rows(values, prefix=""):
    """Present nested protocol fields without dropping units, ranges or task names."""
    for key, value in values.items():
        field = f"{prefix} › {key}" if prefix else str(key)
        if isinstance(value, dict):
            yield from parameter_rows(value, field)
        elif isinstance(value, list) and any(isinstance(v, dict) for v in value):
            yield from parameter_rows(dict(enumerate(value, 1)), field)
        else:
            display = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
            yield field, display


def plan_turn(workspace, sid, text, *, use_model, on_status=None):
    from ..agent.orchestrator import _mount_from_message, _profile_existing_mount
    sessions = workspace.sessions
    ctrl = SessionCoordinator(workspace, sid)
    draft = sessions.get(sid)["draft"]
    evidence = None
    if not draft.get("input"):
        evidence = _mount_from_message(workspace, sid, text)
    elif not draft.get("intake_profile"):
        evidence = _profile_existing_mount(workspace, sid, text)
    draft = sessions.get(sid)["draft"]
    message = sessions.add_message(sid, "user", text)
    called = False

    def reply(mode, content, **extra):
        from .trace import write
        write(sessions,sid,message['message_id'],message={'mode':mode,'request':sanitize_research_prompt(content)})
        answer = sessions.add_message(sid, "agent", content, **extra)
        return dict(ok=True, command="chat", session_id=sid, mode=mode, llm_called=called, reply=content,
                    user_message_id=message["message_id"], reply_message_id=answer["message_id"])

    model_enabled = use_model is not False and llm.is_configured()
    intake_card_data = evidence.get("intake_card_data") if evidence else None
    if evidence and (not evidence.get("request") or (not model_enabled and (evidence.get("blocked") or evidence.get("needs_triage")))):
        return reply("intake_profile", evidence["reply"], intake_card_data=intake_card_data)
    profile = draft.get("intake_profile") or {}
    if not profile.get("records"):
        return reply("clarify", "请先挂载本次分析的记录或目录。")
    state = ctrl.snapshot()
    original = state.get("raw_user_goal", "") if state.get("mount_id") == draft.get("mount_id") else ""
    goal = "\n".join(filter(None, [original, text]))
    ctrl.change("runtime.goal_updated", lambda s, _: s.update(planner_version=2, raw_user_goal=goal, mount_id=draft.get("mount_id"), phase="inspecting", proposed_plan=None))
    schema = copy.deepcopy(COMPOSE_PLAN_TOOL_SCHEMA)
    schema["function"].update(name="propose_plan", description="Draft a plan for human confirmation. Include only requested outputs. No execution.")
    tools = [_reader("inspect_inputs", "Read measured cohort properties and known event codes."),
             _reader("query_capabilities", "Read the available registered operators."), schema]
    _SAFE_RECORD_KEYS = (
        "record", "sfreq", "n_channels", "status", "subject_handle", "group_handle", "slot", "task_hint",
        "scalp_count", "mastoid_channels", "no_position_channels", "aux_channels", "trigger_channels",
        "coord_status", "pre_filtered_lowpass_hz", "total_experimental_events", "eventless_continuous",
        "isi_summary_ms", "bookkeeping_candidates", "missing_extensions", "qc_status", "qc_blocking_codes",
        "dc_only_blocking", "claim_differences",
    )
    safe_records = [{k: row[k] for k in _SAFE_RECORD_KEYS if k in row} for row in profile["records"]]
    request = sanitize_research_prompt(goal)
    observation = {"request": request, "records": safe_records, "drift": profile.get("drift", {})}
    system_prompt = (
        "You are the EEG-Harness scientific planner. Read input facts with inspect_inputs and capabilities with query_capabilities, "
        "then call propose_plan once you have enough information. "
        "Follow user-declared event code mappings, channels to exclude, filter/notch/reference/ICA settings, epoch/baseline windows, and requested deliverables faithfully. "
        "IMPORTANT: When the user specifies an analysis window starting at 0 s (e.g. 0-4 s) AND a pre-stimulus baseline (e.g. -0.2 to 0 s), "
        "set epoching.tmin = -0.2 (so the epoch includes the baseline) and epoching.tmax = 4.0 with baseline = [-0.2, 0.0] — this is standard EEG convention, NOT a contradiction. "
        "Only ask clarification questions for genuinely missing event meanings or real anomalies/preset conflicts. Never claim execution completed. "
        "STYLE RULE: Write notes and clarification replies in concise, well-organized researcher-facing Chinese. "
        "NEVER mention internal function/tool names (such as apply_removal_decision, detect_epoch_artifacts, propose_plan, inspect_inputs, compose_analysis_plan), "
        "raw code identifiers (tmin/tmax, snake_case keys), or raw JSON; refer to records by subject index (e.g. 第 3 条记录) rather than raw handles. "
        "Keep propose_plan.notes brief (1-3 short factual caveats only; do not repeat the full parameter list that is already shown in the structured plan card)."
    )
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(observation, ensure_ascii=False)}]
    spec = None
    if model_enabled:
        for index in range(6):
            if ctrl.is_cancelled():
                return reply("stopped", "规划已停止，挂载记录已保留。")
            if callable(on_status):
                on_status(f"正在规划 · {index + 1}/6")
            called = True
            response = llm.chat(messages, tools=tools, tool_choice="auto")
            llm.check_interruption()
            calls = response.get("tool_calls") or []
            if not calls:
                from ..agent.orchestrator import _clean_user_facing_text
                inspections = workspace.inspect_session_input(sid)
                clean_msg = _clean_user_facing_text(
                    response.get("content") or "请补充本次分析的目标。",
                    inspections=inspections,
                    profile=profile,
                )
                return reply("clarify", clean_msg)
            messages.append({k: response[k] for k in ("role", "content", "tool_calls", "reasoning_content") if k in response} | {"role": "assistant"})
            for call in calls:
                name = call["function"]["name"]
                args = {}
                try:
                    args = json.loads(call["function"]["arguments"])
                    if name == "inspect_inputs" and not args:
                        receipt = {"records": safe_records, "numeric_event_counts": [{str(k):v for k,v in r.get("event_histogram", {}).items() if str(k).isdigit()} for r in profile["records"]]}
                    elif name == "query_capabilities" and not args:
                        receipt = {"operators": sorted(t.name for t in available_tools())}
                    elif name == "propose_plan" and len(calls) == 1:
                        spec = normalize_plan_spec(args, text=goal)
                        receipt = {"status": "awaiting_confirmation", "deliverables": spec["deliverables"]}
                    else:
                        raise ValueError("unknown_or_mixed_tool")
                except (ValueError, KeyError, TypeError):
                    receipt = {"error": "invalid_tool_arguments"}
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(receipt, ensure_ascii=False)})
                from .trace import write
                write(sessions,sid,message['message_id'],step=index,observation=observation,
                      calls=[(name if name in {t['function']['name'] for t in tools} else 'unknown',args)],receipts=[receipt])
            if spec:
                break
    else:
        spec = parse_general_intent_spec(goal, profile, draft.get("declared_semantics"))
    if not spec:
        return reply("clarify", "尚未形成可执行方案，请补充事件含义、分段范围或交付要求。")
    ep_spec = spec.get("epoching") or {}
    has_explicit_conditions = bool(ep_spec.get("conditions") or spec.get("subjects"))
    # Respect user-confirmed event mappings or preprocess_only (no epoching) so jobs don't stall on empty review_intake!
    spec["skip_intake_gate"] = bool(has_explicit_conditions or not ep_spec.get("enabled", True))
    llm.check_interruption()
    token = new_id("PLAN")
    ctrl.change("runtime.plan_proposed", lambda s, _: s.update(phase="awaiting_plan_confirm", proposed_plan={
        "id": token, "message_id": message["message_id"], "spec": spec, "mount_id": draft.get("mount_id"), "goal": goal}))
    label = "确认并启动 " + token
    content = format_plan(spec, safe_records)
    return reply("awaiting_plan_confirm", content, clarify_choices=[{"label": "确认并启动", "reply_text": label}])


def format_plan(spec, safe_records):
    epoch = spec.get('epoching') or {}
    goal_labels = {
        'motor_imagery': '运动想象（ERD/ERS）',
        'erp': '事件相关电位（ERP）',
        'tfr': '时频分析（TFR）',
        'resting': '静息态频谱（PSD）',
        'connectivity': '功能连接（wPLI）',
        'preprocess_only': '连续波预处理',
    }
    labels = {'erp_figures':'ERP 结果图','stats_table':'统计表','word_report':'Word 报告','mi_erd_ers_figures':'运动想象 ERD/ERS 图','clean_raw':'每人一份干净 .fif','tensor':'队列张量 (X, y, subjects)','mne_script':'MNE 复现脚本'}
    labels.update(psd_figures="功率谱图", tfr_figures="时频图", connectivity_figures="连接矩阵图", feature_table_csv="特征长表")
    goal_zh = goal_labels.get(str(spec.get('analysis_goal', '')), str(spec.get('analysis_goal', '')))
    lines = ['### 请核对本次分析方案', f'- **分析目标**：{goal_zh}', f'- **纳入数据**：{len(safe_records)} 条记录']
    if spec.get("resting") or spec.get("analysis_goal") == "resting":
        from ..application.wizard import resting_window_summary
        lines.append(f"- **分段窗口**：{resting_window_summary(spec)}")
    elif epoch.get('enabled'):
        bl = epoch.get('baseline')
        bl_txt = f"，基线 {bl[0]:g}~{bl[1]:g} s" if isinstance(bl, (list, tuple)) and len(bl) == 2 else ""
        lines.append(f"- **分段窗口**：{epoch.get('tmin')} 至 {epoch.get('tmax')} s{bl_txt}")
        conds = epoch.get('conditions') or {}
        if conds:
            cond_txt = "；".join(f"{name}（码 {', '.join(map(str, codes))}）" for name, codes in conds.items())
            lines.append(f"- **条件映射**：{cond_txt}")
    prep = spec.get('preprocess') or {}
    prep_bits = []
    filt = prep.get('filter') or {}
    if filt.get('l_freq') is not None or filt.get('h_freq') is not None:
        prep_bits.append(f"带通 {filt.get('l_freq', '—')}–{filt.get('h_freq', '—')} Hz")
    if prep.get('notch'):
        prep_bits.append("陷波 " + "/".join(f"{x:g} Hz" for x in prep['notch']))
    if prep.get('resample'):
        prep_bits.append(f"重采样 {float(prep['resample']):g} Hz")
    if prep.get('reference'):
        prep_bits.append("平均参考" if prep['reference'] == 'average' else f"参考 {prep['reference']}")
    if prep.get('exclude_channels'):
        prep_bits.append(f"排除非头皮/辅助导 {len(prep['exclude_channels'])} 路")
    if prep.get('run_ica', True):
        from ..application.ica_spec import format_ica_spec_brief
        prep_bits.append(format_ica_spec_brief(prep) + " · 人工确认")
    if prep_bits:
        lines.append("- **预处理口径**：" + " · ".join(prep_bits))
    lines.append('- **计划交付**：' + '、'.join(labels.get(k, k) for k in spec['deliverables']))
    options = spec.get("plot_options", {})
    channels = [options["channel"]] if "channel" in options else options.get("channels", [])
    if channels:
        lines.append("- **绘图电极**：" + "、".join(channels))
    if "tmin_ms" in options or "tmax_ms" in options:
        lines.append(f"- **绘图窗口**：{options.get('tmin_ms', '起点')} 至 {options.get('tmax_ms', '终点')} ms")
    if spec.get("study_report"):
        lines.append("\n### 统计口径")
        lines.extend(f"- {field}：{value}" for field, value in parameter_rows(spec["study_report"]))
    if epoch.get("qc_mode"):
        mode = "固定绝对振幅" if epoch["qc_mode"] == "fixed" else "自适应峰峰值下限"
        lines.append(f"- **分段质控**：{mode} {epoch['qc_threshold_uv']:g} µV")
    if spec.get("notes"):
        lines.append(spec["notes"])
    return "\n".join(lines)


def confirm_plan(workspace, sid, pending):
    from ..agent.orchestrator import _execute_tool_call
    session = workspace.sessions.get(sid)
    runtime_state = session['draft'].get('runtime_state', {})
    current_pending = runtime_state.get('proposed_plan')
    if not isinstance(current_pending, dict) or current_pending.get('id') != pending.get('id'):
        raise ValueError('stale_plan')
    if session['draft'].get('mount_id') != pending['mount_id']:
        raise ValueError('study_mount_changed')
    if pending.get('unified') and pending.get('study_spec') != session['draft'].get('study_spec'):
        raise ValueError('study_mapping_changed')
    if pending.get('unified') and any(c.get('gate') == 'study_mapping' and c['status'] == 'pending'
                                      for c in session.get('pending_cards', [])):
        raise ValueError('pending_study_mapping')
    if pending.get('unified'):
        from .guards import check_epoch_dependencies
        check_epoch_dependencies(pending['spec'])
        constraints = runtime_state.get('request_constraints')
        if isinstance(constraints, dict) and constraints.get('constraints'):
            from . import request_constraints as rc
            spec = pending['spec']
            study = runtime_state.get('agent_study') or {}
            selected = set(pending.get('selected_records') or [])
            tasks = []
            for subject in study.get('subjects', []):
                for task in subject.get('tasks', []):
                    if selected and task.get('record') not in selected:
                        continue
                    tname = task.get('task')
                    if tname and tname not in tasks:
                        tasks.append(tname)
            report = spec.get('study_report') if isinstance(spec.get('study_report'), dict) else {}
            top_channels = report.get('channels')
            task_map = report.get('tasks') if isinstance(report.get('tasks'), dict) else {}
            stats, windows = {}, {}
            for tname in tasks:
                proto = task_map.get(tname) if isinstance(task_map.get(tname), dict) else {}
                ch = proto.get('channels') or top_channels
                if ch:
                    stats[tname] = [str(x) for x in ch]
                tw = proto.get('windows') or report.get('windows')
                if isinstance(tw, dict) and tw:
                    windows[tname] = {str(k): list(v) for k, v in tw.items()}
            opts = spec.get('plot_options') or {}
            display = opts.get('channels') or ([opts['channel']] if opts.get('channel') else None)
            deliv = [str(k) for k in (spec.get('deliverables') or [])]
            projection = dict(tasks=tasks, stats_channels=stats, display_channels=display,
                              metric_windows=windows, deliveries={k: 'pending' for k in deliv},
                              requested_deliverables=deliv)
            issues = rc.compare_constraints(constraints, projection, phase='confirm')
            if issues:
                raise ValueError('request_coverage_mismatch')
    output = _execute_tool_call('compose_analysis_plan', pending['spec'], ws=workspace, store=workspace.store,
        sid=sid, text='EEG' if pending.get('unified') else pending['goal'], umsg_id=pending['message_id'], origin_store=workspace.store, origin_jid=None,
        golden_store=None, alias_map={}, redacted_hint={}, constraints={}, default_ch='Pz', confirm=False, planner_note='')
    if output.get('mode') == 'pipeline_started':
        jobs = [r['job_id'] for r in output['runs']]
        def confirmed(state, session):
            state.update(deliverables={k: dict(kind=k, id=k, status="pending", outputs=[])
                                       for k in pending["spec"]["deliverables"]},
                         phase="running", proposed_plan=None, active_job_ids=jobs,
                         pending_job_queue=jobs[1:], stop_requested=False)
            if pending.get("unified"):
                sources = dict(pending.get('parameter_sources', {}))
                for section in ('epoching', 'preprocess'):
                    for key in pending['spec'][section]:
                        sources.setdefault(section + '.' + key, 'confirmed_decision')
                for key in pending['spec'].get('plot_options', {}):
                    sources.setdefault('plot.' + key, 'confirmed_decision')
                state.update(confirmed_records=pending.get('selected_records', []), parameter_sources=sources,
                             delivery_turn_id=pending['message_id'], rework_jobs=[])
                session.setdefault("agent_ledger", []).append({
                    "role": "system", "content": f"[Human Action] plan_confirmed jobs={len(jobs)}"})
        SessionCoordinator(workspace, sid).change("runtime.plan_confirmed", confirmed)
    return {**output, 'command': 'chat', 'session_id': sid, 'llm_called': False}
