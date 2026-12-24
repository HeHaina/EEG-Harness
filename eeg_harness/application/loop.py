# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Agent 工具循环（规则模式优先）：理解 → 计划 → 工具契约校验 → 执行/等待。

模型不可直接写任务完成状态或伪造结果（§7）；计划中每个步骤必须对应
已注册工具，缺失即报告而不是默默执行。LLM 未配置时明确显示"规则模式"。
"""
from __future__ import annotations

from typing import Any


def plan_from_text(text: str, default_input: str = "") -> dict:
    """自然语言 → 计划 + 工具契约校验结果 + 降级说明。"""
    from ..agent.planner import parse_with_llm
    from ..tools import registry

    parsed = parse_with_llm(text, default_input)
    plan = parsed.to_plan(text)
    step_names = {spec.step for spec in registry.REGISTRY.values() if spec.step}
    issues = []
    for s in plan.steps:
        if s.name not in step_names:
            issues.append(f"步骤 {s.name} 没有对应的注册工具，不允许执行")
    run_params = next((s.params for s in plan.steps if s.name == "run_stats"), None)
    if run_params and run_params.get("metrics_path"):
        errs = registry.check_call("run_stats", {"metrics_path": run_params["metrics_path"]})
        issues.extend(errs)
        from pathlib import Path
        for key in ("metrics_path", "subject_table_path"):
            cand = run_params.get(key)
            if cand and not Path(cand).exists():
                issues.append(f"输入不存在：{key}={cand}（不回退默认配置执行）")
    return {
        "plan": plan,
        "warnings": list(parsed.warnings),
        "issues": issues,
        "source": parsed.parsed.get("source", "rule"),
        "degraded": bool(parsed.parsed.get("llm_fallback")),
    }


def batch_queue(store, job_id: str) -> dict:
    """记录队列语义（E10）：扫描记录，按记录追踪状态；汇总不静默排除。

    当前执行器面向单记录；队列层负责把"全部记录"拆成可暂停的逐记录单元，
    待复核/失败的记录明确出现在汇总里，而不是消失。
    """
    im = store.load_input_manifest(job_id) or {}
    records = im.get("records") or []
    state_path = store.job_dir(job_id) / "batch_state.json"
    import json
    saved = {}
    if state_path.exists():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    by_id = {r["name"]: r for r in records}
    entries = []
    for name, rec in by_id.items():
        entries.append({
            "record": name,
            "sha256": rec.get("sha256"),
            "status": saved.get(name, "pending"),   # pending|running|awaiting_review|done|failed|excluded
        })
    # 已从目录消失的旧条目不再隐匿
    for name, status in saved.items():
        if name not in by_id:
            entries.append({"record": name, "sha256": None, "status": "missing_from_input"})
    summary = {
        "total": len(entries),
        "pending": sum(1 for e in entries if e["status"] == "pending"),
        "awaiting_review": sum(1 for e in entries if e["status"] == "awaiting_review"),
        "done": sum(1 for e in entries if e["status"] == "done"),
        "failed": sum(1 for e in entries if e["status"] == "failed"),
        "excluded": sum(1 for e in entries if e["status"].startswith(("excluded", "missing"))),
    }
    return {"entries": entries, "summary": summary,
            "note": ("目录内多条记录：当前执行器逐条处理；待复核/失败记录保留在队列中，"
                     "汇总不静默排除") if len(entries) > 1 else ""}
