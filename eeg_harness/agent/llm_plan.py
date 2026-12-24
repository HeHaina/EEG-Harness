# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""让模型用 function calling 产出可执行计划。

模型只做两件事：
  1. 从已注册工具里挑步骤、给参数；
  2. 声明哪些步骤要人复核。
它不能新增工具、不能删掉必要闸门、不能写"已完成"。

产出的计划与规则解析走同一个 Plan 结构，交给现有 runner 执行，
因此对话/工作台/API 看到的都是同一份任务对象。
"""
from __future__ import annotations

import json
from typing import Any

from ..core.objects import Plan, PlanStep, new_id
from ..i18n import tr
from ..tools import registry
from . import llm
from .planner import UNSET_INPUT, find_paths, parse_request

# 只允许模型选择"有执行步骤"的工具；parse_config / report_select 这类是交互项，不进计划
GATE_BY_STEP = {
    "ica_review": "review_ica",
    "run_stats": "stats_decisions",
    "generate_report": "report_final",
}
ALLOWED_GATES = set(GATE_BY_STEP.values())

_SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "提交本次 EEG 分析任务的执行计划。只提交计划，不执行。",
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "description": "一句话概括任务目标"},
                "steps": {
                    "type": "array",
                    "description": "按执行顺序排列的工具调用",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string", "description": "工具名（必须在给定列表内）"},
                            "args": {"type": "object", "description": "该工具的参数；没有就留空对象"},
                            "why": {"type": "string", "description": "为什么需要这一步（简短）"},
                        },
                        "required": ["tool"],
                        "additionalProperties": False,
                    },
                },
                "gates": {
                    "type": "array",
                    "description": "需要人工复核的步骤名（review_ica / stats_decisions / report_final）",
                    "items": {"type": "string"},
                },
                "missing": {
                    "type": "array",
                    "description": "还缺、需要向用户确认的信息",
                    "items": {"type": "string"},
                },
                "notes": {"type": "string"},
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    },
}


def catalog() -> list[dict[str, Any]]:
    """可用工具清单（喂给模型的那份）。"""
    out = []
    for name, spec in registry.REGISTRY.items():
        if not spec.step or spec.step == "wide_table_audit":
            continue
        if getattr(spec, "unavailable_reason", None):
            continue
        out.append({
            "tool": name,
            "step": spec.step,
            "kind": spec.kind,
            "summary": spec.summary_zh,
            "params": {k: getattr(v, "__name__", str(v)) for k, v in (spec.params or {}).items()},
            "optional": {k: getattr(v, "__name__", str(v)) for k, v in (spec.optional_params or {}).items()},
            "produces": spec.produces,
            "modes": list(spec.modes or ()),
        })
    return out


def _system_prompt(cat: list[dict]) -> str:
    lines = [
        "你是 EEG/ERP 分析的计划器。用户用自然语言提出任务，你只输出可执行计划。",
        "",
        "硬规则：",
        "1. 只能使用下面列出的工具；不要发明工具名或参数。",
        "2. 按执行顺序排列；需要分段就先 preprocess，需要条件平均就先 build_epochs。",
        "3. 闸门只能从 review_ica / stats_decisions / report_final 里选；不要删除必要的复核。",
        "4. 参数缺失时不要编造默认值，把缺项写进 missing。",
        "5. 用户没要报告就不要加 generate_report；只要求看图就不要加 run_stats。",
        "6. 不要声称任何步骤已完成。",
        "",
        "可用工具：",
    ]
    for t in cat:
        params = ", ".join([*(f"{k}:{v}" for k, v in t["params"].items()),
                            *(f"{k}:{v}（可选）" for k, v in t["optional"].items())]) or "无"
        lines.append(f"- {t['tool']}（step={t['step']}，类={t['kind']}）：{t['summary']}；参数 {params}")
    return "\n".join(lines)


def _parse_submit(message: dict) -> dict:
    """从 tool_calls 或 content 里取出 submit_plan 的 JSON。"""
    for call in message.get("tool_calls") or []:
        fn = (call.get("function") or {})
        if fn.get("name") == "submit_plan":
            return json.loads(fn.get("arguments") or "{}")
    content = (message.get("content") or "").strip()
    if content:
        if content.startswith("```"):
            content = content.strip("`")
            content = content[content.find("{"):]
        return json.loads(content)
    raise ValueError(tr("模型没有返回计划（无 tool_calls，也无 JSON 内容）"))


def _build_plan(data: dict, text: str, default_input: str, *, projected_text: str = "") -> tuple[Plan, list[str]]:
    from .intent import assert_redacted_payload

    issues: list[str] = []
    cat = {t["tool"]: t for t in catalog()}
    raw_steps = data.get("steps") or []
    if not raw_steps:
        raise ValueError(tr("计划为空"))

    paths0 = find_paths(text)
    input_root0 = (paths0[0] if paths0 else default_input) or ""

    steps: list[PlanStep] = []
    for i, item in enumerate(raw_steps):
        tool = str(item.get("tool") or "").strip()
        args = dict(item.get("args") or {})
        spec = cat.get(tool)
        if spec is None:
            issues.append(tr("模型选择了未注册工具：{tool}", tool=tool))
            continue
        # 路径属于任务级参数：工具契约要求 input_root 但模型没写时，从计划级注入
        for need in (spec.get("params") or {}):
            if need in {"input_root", "root"} and not args.get(need) and input_root0:
                args[need] = input_root0
        errs = registry.check_call(tool, args if isinstance(args, dict) else {})
        if errs:
            # 缺必需参数时：核心统计步骤允许走执行器默认值；其余步骤跳过并说明
            if tool == "run_stats" and errs == [tr("缺少参数 {name}", name="metrics_path")]:
                pass
            else:
                issues.append(tr("{tool} 缺必需参数，已跳过该步：{errors}", tool=tool, errors=errs))
                continue
        steps.append(PlanStep(id=f"step{i + 1}", name=spec["step"], params=args if isinstance(args, dict) else {}))
    if not steps:
        raise ValueError(tr("没有可执行步骤（全部未注册或参数不合法）"))

    declared = [g for g in (data.get("gates") or []) if g in ALLOWED_GATES]
    required = []
    for st in steps:
        gate = GATE_BY_STEP.get(st.name)
        if gate and gate not in required:
            required.append(gate)
    # 必要闸门不能由模型删除；它声明的合法闸门也不能凭空丢失
    gates = sorted(set(required) | set(declared), key=lambda g: ["review_ica", "stats_decisions", "report_final"].index(g))

    for st in steps:
        st.gate = GATE_BY_STEP.get(st.name) if GATE_BY_STEP.get(st.name) in gates else None

    input_root = input_root0
    parsed = parse_request(text, default_input)
    safe_intent = str(data.get("intent") or "").strip()
    try:
        assert_redacted_payload(safe_intent)
    except ValueError:
        safe_intent = parsed.intent
    safe_missing = []
    for item in (data.get("missing") or []):
        try:
            assert_redacted_payload(str(item))
            safe_missing.append(str(item))
        except ValueError:
            continue
    parsed.missing = safe_missing

    plan = Plan(
        job_id=new_id("JOB"),
        raw_request=text,
        intent=safe_intent or parsed.intent,
        source="llm",
        input_root=input_root,
        profile_id=parsed.profile_id,
        steps=steps,
        requires_review=gates,
        parsed={
            "intent": safe_intent or parsed.intent,
            "profile": parsed.profile_id,
            "input": input_root or UNSET_INPUT,
            "gates": len(gates),
            "gates_list": gates,
            "steps": len(steps),
            "source": "llm",
            "missing": safe_missing,
            "projected_request": projected_text,
        },
    )
    return plan, issues


def plan_with_model(text: str, default_input: str = "") -> dict:
    """模型出计划；严格投影外发载荷，任何失败均在本地退回规则计划。"""
    from .intent import assert_redacted_payload, project_plan_request

    cfg = llm.load_config()
    if cfg is None:
        return _fallback(text, default_input, tr("未配置模型（规则模式）"))

    projected = project_plan_request(text)
    if not projected:
        return _fallback(text, default_input, tr("未检测到可外发的工作流规划指令，已在本地生成规则计划。"))

    cat = catalog()
    sys_prompt = _system_prompt(cat)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": projected},
    ]
    json_hint = (
        "请只输出 JSON（不要解释、不要代码块），结构：\n"
        '{"intent":"一句话目标","steps":[{"tool":"工具名","args":{},"why":"原因"}],'
        '"gates":["review_ica"],"missing":[],"notes":""}\n'
        "工具必须来自上面的列表。"
    )
    try:
        assert_redacted_payload([m for m in messages if m.get("role") != "system"])
        msg = llm.chat(messages, tools=[_SUBMIT_TOOL],
                       tool_choice={"type": "function", "function": {"name": "submit_plan"}},
                       cfg=cfg)
        data = _parse_submit(msg)
    except llm.LLMError as first:
        # 有些模型（如 deepseek-flash）不支持 function calling：仅使用安全投影重发纯 JSON 输出，绝不拼回原文。
        try:
            retry_messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"{projected}\n\n{json_hint}"},
            ]
            assert_redacted_payload([m for m in retry_messages if m.get("role") != "system"])
            msg = llm.chat(retry_messages, cfg=cfg)
            data = _parse_submit(msg)
        except (llm.LLMError, ValueError, json.JSONDecodeError) as second:
            code = getattr(first, "status", None) or getattr(second, "status", None) or type(second).__name__
            return _fallback(
                text,
                default_input,
                tr("模型不可用（{reason}），已降级为本地规则计划。", reason=str(code)),
            )
    except (ValueError, json.JSONDecodeError) as exc:
        return _fallback(text, default_input, tr("模型输出不可用（{reason}），已降级为本地规则计划。", reason=type(exc).__name__))

    try:
        plan, issues = _build_plan(data, text, default_input, projected_text=projected)
    except (ValueError, KeyError) as exc:
        return _fallback(text, default_input, tr("模型计划不可用（{reason}），已降级为本地规则计划。", reason=type(exc).__name__))
    warnings = []
    if plan.parsed.get("missing"):
        warnings.append(tr("需要确认：{items}", items="；".join(str(m) for m in plan.parsed["missing"])))
    safe_notes = str(data.get("notes") or "")
    try:
        assert_redacted_payload(safe_notes)
    except ValueError:
        safe_notes = ""
    return {
        "plan": plan,
        "warnings": warnings,
        "issues": issues,
        "source": "llm",
        "degraded": False,
        "trace": {
            "model": msg.get("model"),
            "usage": msg.get("usage"),
            "gates_declared": data.get("gates") or [],
            "notes": safe_notes,
        },
    }


def _fallback(text: str, default_input: str, reason: str) -> dict:
    from ..tools import registry

    parsed = parse_request(text, default_input)
    plan = parsed.to_plan(text)
    step_names = {spec.step for spec in registry.REGISTRY.values() if spec.step}
    issues = []
    for s in plan.steps:
        if s.name not in step_names:
            issues.append(f"步骤 {s.name} 没有对应的注册工具，不允许执行")
    return {
        "plan": plan,
        "warnings": list(parsed.warnings) + [reason],
        "issues": issues,
        "source": parsed.parsed.get("source", "rule"),
        "degraded": True,
        "trace": {"fallback_reason": reason},
    }
