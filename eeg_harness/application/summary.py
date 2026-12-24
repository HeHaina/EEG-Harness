# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""任务摘要：对话与点选共用的同一份任务对象视图（01_开发规格.md §3.2）。

每个字段带 value 与 source（来源：request/数据/配置/待定），不存在对应配置时
标为待定，不渲染虚假默认值。编辑进入同一 schema，由调用方写回 plan/spec。
"""
from __future__ import annotations

from typing import Any

_FIELDS = ["data_scope", "config", "goal", "mode", "review_stages", "outputs"]


def build_summary(store, job_id: str) -> dict:
    """从 plan/spec/config/manifest 生成任务摘要（不猜、不补默认）。"""
    snap = store.snapshot(job_id)
    plan, spec = snap["plan"], snap.get("spec") or {}
    pending = [r["gate"] for r in snap.get("reviews") or [] if r["decision"] == "pending"]

    step_names = {s["name"] for s in plan["steps"]}
    outputs = []
    if "build_epochs" in step_names:
        outputs.append("分段结果（Epochs）")
    if "compute_erp" in step_names:
        outputs.append("条件平均与 ERP 图")
    if "run_stats" in step_names:
        outputs.append("统计表与森林图")
    if "generate_report" in step_names:
        outputs.append("Word 报告草稿")
    if {"plot_gfp", "plot_itpc"} & step_names:
        outputs.append("GFP/ITPC 图")

    review_stages = [s["gate"] for s in plan["steps"] if s["gate"]]
    external = next(
        (s.get("params", {}).get("metrics_path") for s in plan["steps"]
         if s["name"] == "run_stats" and s.get("params", {}).get("metrics_path")),
        None)

    return {
        "task_id": job_id,
        "data_scope": {"value": plan.get("input_root") or None,
                       "source": "request" if plan.get("input_root") else "pending",
                       "note": "" if plan.get("input_root") else "未在请求中找到数据目录"},
        "config": {"value": plan.get("profile_id") or None,
                   "source": "config" if plan.get("profile_id") else "pending",
                   "note": f"处理档案；外部指标表：{external or '未指定'}"},
        "goal": {"value": plan.get("intent"), "source": "request",
                 "note": plan.get("raw_request", "")[:80]},
        "mode": {"value": "semi_auto" if review_stages else "auto",
                 "source": "derived",
                 "note": "存在复核阶段 → 半自动；可整任务设置并逐阶段覆盖"},
        "review_stages": {"value": review_stages, "source": "plan",
                          "note": f"当前待人工：{', '.join(pending) or '无'}"},
        "outputs": {"value": outputs, "source": "plan", "note": ""},
        "versions": {"plan_hash": plan["plan_hash"],
                     "spec_hash": (spec.get("spec_hash") or "")[:16] if spec else None,
                     "spec_version": spec.get("version")},
    }


def apply_edits(summary: dict, patch: dict[str, Any]) -> tuple[dict, list[str]]:
    """把点选/自然语言修改并入摘要对象；返回 (新摘要, 需要回写 plan/spec 的提示)。

    本函数只改摘要对象本身；plan/spec 的持久化由调用方用现有 API 完成
    （自然语言与 GUI 编辑同一份任务对象，不另立真相）。
    """
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in summary.items()}
    errs = []
    for k, v in patch.items():
        if k not in _FIELDS:
            errs.append(f"未知摘要字段：{k}")
            continue
        if k == "review_stages" and not isinstance(v, list):
            errs.append("review_stages 应为阶段名数组")
            continue
        if isinstance(out[k], dict):
            out[k]["value"] = v
            out[k]["source"] = "user"
        else:
            out[k] = {"value": v, "source": "user"}
    return out, errs
