# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Compile model requests into the local, reviewed Raw workflow."""
import re

from ..agent import llm
from ..agent.llm_plan import plan_with_model
from ..agent.planner import parse_request
from ..core.objects import PlanStep


def redact(text):
    return re.sub(r"""["'](?:[A-Za-z]:[\\/]|\\\\|/)[^"'\r\n]+["']|(?:[A-Za-z]:[\\/]|\\\\)[^\s，。；]+|(?<![\w:])/(?:[^\s，。；/]+/)+[^\s，。；]+""",
                  "[本地资料]", text)


def draft_plan(text, input_path, send=False):
    if send and llm.is_configured():
        res = plan_with_model(redact(text), "")
        model = res["plan"]
        model.input_root = input_path
        model.raw_request = text
        model.parsed["planner_model"] = (res.get("trace") or {}).get("model")
        return model, res.get("warnings", []) + res.get("issues", [])
    parsed = parse_request(text, input_path)
    return parsed.to_plan(text), list(parsed.warnings)


def compile_raw(plan, *, mode="semi_auto", explicit_spec=False, outputs=()):
    text = plan.raw_request
    choices = {s.name: s.params for s in plan.steps}
    plan.parsed.update(guided=True, object_type="raw", mode=mode)
    plan.parsed["intake_proposal"] = normalize_intake(choices.get("inspect_input", {}))
    steps = []

    def add(name, gate=None, params=None):
        steps.append(PlanStep(id=f"guided_{name}", name=name, gate=gate, params=params or {}))

    add("discover_records")
    add("inspect_input", "review_intake")
    add("preprocess")
    add("ica_review", "review_ica")
    add("apply_ica")
    add("build_epochs", "review_epochs")
    epochs_only = bool(re.search(r"只(要|需要)?(保存)?(分段|epochs)|\bepochs?\s+only\b|\bonly\s+epochs?\b", text, re.I))
    if not epochs_only:
        add("compute_erp")
        add("compute_metrics")
        if "describe_contrast" in choices:
            add("describe_contrast", params=choices["describe_contrast"])
        elif re.search(r"差异|差值|比较|\bdifference\s+wave\b|\bcontrast\b", text, re.I):
            add("describe_contrast")
        infer = explicit_spec or (bool(re.search(r"推断|显著|方差分析|置换检验|配对检验|组间比较|\b(?:anova|permutation|inference)\b", text, re.I))
                                  and not bool(re.search(r"(?:不做|不要|无需)(?:组间)?(?:推断|显著性检验|统计检验)|\b(?:no|without)\s+(?:inference|statistics)\b", text, re.I)))
        if infer:
            add("inference_pending")
        if "report" in outputs or (("generate_report" in choices or re.search(r"出报告|生成报告|\bgenerate\s+(?:a\s+)?report\b", text, re.I))
                                  and not re.search(r"不(?:要|用|出|生成).{0,4}报告|\b(?:without|no)\s+(?:a\s+)?report\b", text, re.I)):
            add("generate_report", "report_final")
    plan.steps = steps
    plan.requires_review = [s.gate for s in steps if s.gate]
    return plan


def normalize_intake(proposal):
    clean = {}
    source = proposal.get("source")
    if isinstance(source, str):
        source = {"annotation": "annotations", "标注": "annotations", "Status": "stim:Status",
                  "status": "stim:Status"}.get(source, source)
        clean["source"] = source
    mapping = proposal.get("conditions")
    if isinstance(mapping, dict) and mapping:
        if all(isinstance(v, list) for v in mapping.values()):
            clean["conditions"] = mapping
        elif all(isinstance(v, str) and v.strip() for v in mapping.values()):
            conditions = {}
            for code, name in mapping.items():
                conditions.setdefault(name, []).append(code)
            clean["conditions"] = conditions
    return clean
