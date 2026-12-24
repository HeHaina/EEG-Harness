# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""自然语言 → 结构化计划。

设计原则：
  - 解析结果必须落成可核对的字段（INTERPRETED AS），不是一段散文；
  - 无 LLM 也能工作（规则解析）；有 LLM 时只替换"意图识别"这一层，
    输出的仍是同一份 plan.json schema；
  - agent 不直接执行任何东西，只产出计划。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from ..core.objects import AnalysisSpec, Plan, PlanStep, new_id

# 步骤库：名称 → 需要的关键参数说明
STEP_CATALOG = {
    "inspect_wide_stats": "核对宽表分组、因素和比较家族",
    "wide_table_audit": "执行已复核的宽表检验并交付所选结果",
    "discover_records": "扫描输入目录、登记文件哈希",
    "inspect_events": "检查通道、采样率、事件",
    "preprocess": "滤波 / 重参考 / 降采样",
    "ica_review": "ICA 分解 + 成分复核（人工闸门）",
    "apply_ica": "按人工决定剔除成分",
    "build_epochs": "构建分段",
    "compute_erp": "条件平均与 ERP 图",
    "compute_metrics": "输出 long-format 指标表",
    "run_stats": "按分析规格跑统计",
    "generate_report": "生成报告草稿",
}

DEFAULT_STEPS = [
    "discover_records", "inspect_events", "preprocess", "ica_review", "apply_ica",
    "build_epochs", "compute_erp", "compute_metrics", "run_stats", "generate_report",
]

STATS_ONLY_STEPS = ["run_stats", "generate_report"]
EPOCHS_ONLY_STEPS = [
    "discover_records", "inspect_events", "preprocess", "ica_review", "apply_ica",
    "build_epochs",
]

# 协议哨兵：会写进 plan.json 并参与 plan_hash，属于数据契约，永远不跟随界面语言。
# 界面若要展示，应在渲染层自行翻译，不得改动这里的取值。
UNSET_INPUT = "(未指定)"
UNSET_RECORDS = "(扫描后确定)"

_PIPE = [
    ("review_ica", ["ica", "ICA", "成分", "伪迹", "眼电"]),
    ("stats_decisions", ["统计", "模型", "校正", "q值", "q 值", "FDR", "预设"]),
    ("report_final", ["签署", "签发", "交付", "sign", "确认报告"]),
]


@dataclass
class ParsedRequest:
    intent: str
    input_root: str
    profile_id: str
    steps: list[str]
    gates: list[str]
    parsed: dict[str, Any]
    warnings: list[str]
    metrics_path: str = ""

    def to_plan(self, raw: str) -> Plan:
        steps = []
        for i, name in enumerate(self.steps):
            params: dict[str, Any] = {}
            if name == "run_stats" and self.metrics_path:
                params["metrics_path"] = self.metrics_path
            steps.append(PlanStep(
                id=f"step{i + 1}",
                name=name,
                params=params,
                gate=_gate_for(name, self.gates),
            ))
        return Plan(
            job_id=new_id("JOB"),
            raw_request=raw,
            intent=self.intent,
            source="nl",
            input_root=self.input_root,
            profile_id=self.profile_id,
            steps=steps,
            requires_review=[g for g in self.gates],
            parsed=self.parsed,
        )


def _gate_for(name: str, gates: list[str]) -> str | None:
    mapping = {
        "ica_review": "review_ica",
        "run_stats": "stats_decisions",
        "generate_report": "report_final",
    }
    g = mapping.get(name)
    if g in ("review_ica", "review_eog", "stats_decisions"):
        # 必要闸门：即使请求里要求跳过也保留（由人工复核，不由解析层放行）
        return g
    return g if g in gates else None


def find_paths(text: str) -> list[str]:
    """抓取路径：Windows 盘符路径、引号内路径、带扩展名的相对路径。"""
    out = []
    for m in re.finditer(r'["“]([^"”]+)["”]', text):
        out.append(m.group(1))
    for m in re.finditer(r'[A-Za-z]:[\\/][^\s，。；;"\'“”]+', text):
        out.append(m.group(0))
    for m in re.finditer(r'(?<![\w:/])((?:[\w.\-]+/)+[\w.\-]+\.(?:csv|fif|edf|set|vhdr|cnt|raw|bdf|json))', text, re.I):
        out.append(m.group(1))
    for m in re.finditer(r'(?<![\w:])(data/[^\s，。；;]+)', text):
        out.append(m.group(1))
    import os
    seen, uniq = set(), []
    for p in out:
        key = os.path.normcase(os.path.normpath(p)).rstrip("\\")
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def parse_request(text: str, default_input: str = "") -> ParsedRequest:
    """规则解析。返回可核对的字段 + 计划。"""
    t = text.strip()
    paths = find_paths(t)
    csv_paths = [p for p in paths if p.lower().endswith(".csv")]
    eeg_paths = [p for p in paths if not p.lower().endswith(".csv")]
    metrics_path = csv_paths[0] if (csv_paths and re.search(r"统计|指标|stats|ANOVA|相关|模型|分析", t, re.I)) else ""
    input_root = eeg_paths[0] if eeg_paths else (default_input or ("" if metrics_path else (paths[0] if paths else "")))
    warnings = []

    # 意图（显式否定优先于关键词命中）
    stats_hit = bool(re.search(r"统计|stats|anova|方差|相关|模型|分析|指标|\bpermutation\b|\binference\b", t, re.I))
    eeg_hit = bool(re.search(r"eeg|erp|p300|预处理|ica|分段|epoch|滤波", t, re.I))
    epochs_only_hit = bool(re.search(r"只(要|需要)?(保存)?(分?段|epoch)", t, re.I)) or \
        (bool(re.search(r"不要统计|不出统计|不做统计", t)) and
         bool(re.search(r"不要报告|不出报告|不做报告", t)))
    epochs_only_hit = epochs_only_hit or bool(re.search(r"\bepochs?\s+only\b|\bonly\s+epochs?\b", t, re.I))
    only_figures_hit = bool(re.search(r"只(要|需要|输出).{0,12}(图|时频)|只输出时频图", t))
    no_report_hit = (not epochs_only_hit) and bool(
        re.search(r"不要报告|不出报告|不做报告|不要出报告|不出报告", t) or re.search(r"\b(?:without|no)\s+(?:a\s+)?report\b", t, re.I) or only_figures_hit)
    if epochs_only_hit:
        intent, steps = "run_epochs_only", list(EPOCHS_ONLY_STEPS)
    elif stats_hit and not eeg_hit:
        intent, steps = "run_stats_only", list(STATS_ONLY_STEPS)
    elif stats_hit and eeg_hit:
        intent, steps = "run_erp_with_stats", list(DEFAULT_STEPS)
    else:
        intent, steps = "run_erp_pipeline", list(DEFAULT_STEPS)
    if no_report_hit and "generate_report" in steps:
        steps = [s for s in steps if s != "generate_report"]
    if only_figures_hit:
        steps = [s for s in steps if s not in {"run_stats", "generate_report"}]
        if not re.search(r"ERP|条件平均|平均波", t, re.I):
            steps = [s for s in steps if s not in {"compute_erp", "compute_metrics"}]

    if re.search(r"\b(?:GFP|ITPC)\b|时频|time.?frequency", t, re.I):
        warnings.append("GFP 与时频图请在工作台的已复核分段中查看，当前计划不会自动出图。")
    if re.search(r"小波\s*[-+＋–]?\s*RLS|\bwavelet[_ -]rls\b", t, re.I):
        warnings.append("当前版本不支持小波–RLS；请从工作台确认可用处理策略。")

    # 显著对比图：提到 差异波/显著对比 时在 run_stats 之后出图
    if re.search(r"差异波|显著(对比|差异)|对比图|\bdifference\s+wave\b|\bcontrast\b", t, re.I) and "run_stats" in steps:
        i = steps.index("run_stats") + 1
        steps = steps[:i] + ["plot_diff_wave"] + steps[i:]

    # 配置档案
    profile = "p300_default" if re.search(r"p300|oddball", t, re.I) else "erp_default"

    # 闸门：默认总是保留 ICA 与统计决策两个；报告签署按需
    gates = []
    for gate, keys in _PIPE:
        if any(k in t for k in keys):
            gates.append(gate)
    if not gates:
        gates = ["review_ica", "stats_decisions"]
    if ("report_final" not in gates and re.search(r"报告|report", t, re.I)
            and not re.search(r"\b(?:without|no)\s+(?:a\s+)?report\b", t, re.I)):
        gates.append("report_final")

    parsed = {
        "intent": intent,
        "profile": profile,
        "input": input_root or UNSET_INPUT,
        "records": UNSET_RECORDS,
        "gates": len(gates),
        "gates_list": gates,
        "steps": len(steps),
        "source": "rule",
    }
    if metrics_path:
        parsed["metrics_path"] = metrics_path
    if not input_root and not metrics_path:
        warnings.append("未在请求中找到输入路径，计划创建后需补充")
    if len(paths) > 1:
        warnings.append(f"请求中出现 {len(paths)} 个路径，仅使用第一个")
    if metrics_path:
        warnings.append(f"CSV 已绑定到 run_stats.params.metrics_path：{metrics_path}")
    if re.search(r"和(上次|之前|以前)(一样|相同)?|照(上次|原来)|按原来的", t):
        warnings.append("「和上次一样」在规则模式下无法解析到具体配置；请在摘要中选择配置候选，不取最近文件猜测")
    if re.search(r"全部|整批|所有记录|所有被试", t):
        warnings.append("「全部记录」需批处理队列支持（按记录暂停、汇总不静默排除）；当前执行面向单记录")
    if re.search(r"左右手|组别|交互", t) and stats_hit:
        warnings.append("研究设计不能由一句话自动创建；请在统计分析页确认组间/被试内因素后再执行统计")

    return ParsedRequest(intent, input_root, profile, steps, gates, parsed, warnings, metrics_path)


def default_spec(kind: str = "hand") -> AnalysisSpec:
    """给统计步骤的默认规格（对应 manu8.5 的手任务设计）。"""
    return AnalysisSpec(
        spec_id=new_id("SPEC"),
        dv="value",
        between=["group"],
        within=["side", "channel", "window"],
        subject="sid",
        model="mixed_anova",
        correction="gg",
        fdr_family="bh",
        alpha=0.05,
        simple_effects=True,
        primary_endpoint="alpha/mu suppression",
        prespecified=[
            "group main effect",
            "group × side × channel interaction",
            "simple effects within each side × channel × window",
        ],
        review_gates=["stats_decisions"],
    )


# ---------------------------------------------------------------- LLM 适配
def llm_available() -> bool:
    return bool(os.environ.get("EEG_HARNESS_LLM_ENDPOINT"))


def parse_with_llm(text: str, default_input: str = "") -> ParsedRequest:
    """可选：让模型只做意图识别，输出被强制约束成同一 schema；外发前严格投影。"""
    if not llm_available():
        return parse_request(text, default_input)

    from .intent import assert_redacted_payload, project_plan_request

    projected = project_plan_request(text)
    if not projected:
        return parse_request(text, default_input)

    import urllib.request

    endpoint = os.environ["EEG_HARNESS_LLM_ENDPOINT"]
    prompt = (
        "把下面的 EEG 分析请求解析为 JSON，字段：intent(enum: run_erp_pipeline|"
        "run_erp_with_stats|run_stats_only)、profile(erp_default|p300_default)、"
        "input(字符串)、gates(数组，元素枚举 review_ica|stats_decisions|report_final)。"
        "只输出 JSON。请求：" + projected
    )
    payload = {"prompt": prompt}
    try:
        assert_redacted_payload(payload)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = json.loads(data.get("text", "{}"))
    except Exception as exc:
        parsed = parse_request(text, default_input)
        parsed.warnings.append(f"LLM 解析失败（{type(exc).__name__}），已降级为规则解析")
        parsed.parsed["llm_fallback"] = True
        parsed.parsed["source"] = "rule"
        return parsed

    parsed = parse_request(text, default_input)
    if raw.get("intent") in {"run_erp_pipeline", "run_erp_with_stats", "run_stats_only"}:
        parsed.intent = raw["intent"]
        parsed.steps = STATS_ONLY_STEPS if parsed.intent == "run_stats_only" else DEFAULT_STEPS
    if raw.get("profile") in {"erp_default", "p300_default"}:
        parsed.profile_id = raw["profile"]
    if isinstance(raw.get("gates"), list) and raw["gates"]:
        valid = [g for g in raw["gates"] if g in {"review_ica", "stats_decisions", "report_final"}]
        if valid:
            parsed.gates = valid
        else:
            # 闸门不能交给模型决定：全部非法时保留必要闸门并明示
            parsed.warnings.append("LLM 返回的闸门名全部非法，已保留必要闸门 review_ica/stats_decisions")
    if raw.get("input"):
        parsed.input_root = raw["input"]
    parsed.parsed.update({"intent": parsed.intent, "profile": parsed.profile_id,
                          "input": parsed.input_root or UNSET_INPUT, "gates": len(parsed.gates),
                          "source": "llm"})
    return parsed
