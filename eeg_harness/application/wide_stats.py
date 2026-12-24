# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Compile chat and workbench requests into the same local statistics plan."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from ..agent import llm
from ..agent.planner import find_paths
from ..core.objects import Event, Plan, PlanStep, new_id, now_iso, sha256_file
from ..i18n import tr
from ..pipeline.runner import create_job
from ..stats.wide_workflow import GATE, LAYOUTS, OUTPUTS, TESTS, options
from .guided import redact


def config_for(path, layout=None):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(tr("请选择 CSV 宽表"))
    sidecar = path.with_suffix(".columns.json")
    if sidecar.is_file():
        raw = sidecar.read_bytes()
        import hashlib
        digest = hashlib.sha256(raw).hexdigest()
        schema = json.loads(raw)
        csv_hash = sha256_file(path)
        manifest = path.parent / "export_manifest.json"
        if manifest.is_file():
            from ..core.objects import object_hash
            bundle = json.loads(manifest.read_bytes())
            receipt = bundle.pop("sha256",None)
            if (object_hash(bundle) != receipt or bundle["files"].get(sidecar.name) != digest
                    or bundle["files"].get(path.name) != csv_hash):
                raise ValueError(tr("导出清单与列字典或宽表不一致"))
        if schema.get("schema_version") != 1 or schema.get("csv_sha256") != csv_hash:
            raise ValueError(tr("列字典不属于当前宽表版本"))
        if (not isinstance(schema.get("columns"),list) or not schema["columns"]
            or not isinstance(schema.get("row_keys"),list) or not {"subject_id","group_code"} <= set(schema["row_keys"])
            or not isinstance(schema.get("group_labels"),dict) or set(schema["group_labels"])!={"0","1"}
            or not isinstance(schema.get("factors"),list) or not schema["factors"]
            or any(not isinstance(c,dict) or not {"variable",*schema["factors"]}<=c.keys()
                   for c in schema["columns"])):
            raise ValueError(tr("此双组统计需要含被试、两组组码和测量维度的完整列字典"))
        if schema.get("row_grain") != "subject":
            raise ValueError(tr("当前分析要求每人一行；多访视须先确认纵向设计"))
        return dict(path=str(path),name=path.name,table=None,layout="dictionary",sha256=csv_hash,
                    dictionary=schema,dictionary_sha256=digest)
    if layout == "dictionary":
        raise ValueError(tr("缺少同名 .columns.json 列字典"))
    if layout not in LAYOUTS:
        raise ValueError(tr("{name} 需要在统计配置中选择列名布局", name=path.name))
    return dict(path=str(path), name=path.name, table=None, layout=layout, sha256=sha256_file(path))


def build_request(files, spec):
    if not files:
        raise ValueError(tr("至少选择一张宽表"))
    items = [config_for(path, layout) for path, layout in files]
    if len({item["path"].casefold() for item in items}) != len(items):
        raise ValueError(tr("同一张表重复选择"))
    if any("dictionary" in item for item in items) and not all("dictionary" in item for item in items):
        raise ValueError(tr("请分别核对字典表和未声明组别的旧表"))
    for item in items:
        if "dictionary" in item:
            labels = item["dictionary"]["group_labels"]
            if spec.get("group_labels",labels) != labels:
                raise ValueError(tr("组别标签与冻结列字典不一致"))
            spec = {**spec, "group_labels":labels}
    spec = options(spec)
    return {"options": spec, "inputs": items, "references": {}}


def _rule_options(text):
    tests = [key for key, regex in [
        ("between", r"组间|student|welch|独立样本"),
        ("paired", r"组内|配对|paired"),
        ("anova", r"anova|方差分析"),
    ] if re.search(regex, text, re.I)]
    outputs = [key for key, regex in [
        ("tables", r"结果表|统计表|csv 输出|导出表|\btables\b"),
        ("figures", r"出图|画图|图形|差值图|检验图|figure|plot"),
        ("report", r"报告|report"),
    ] if re.search(regex, text, re.I)]
    explicitly_disabled = set()
    for key, regex in [
        ("between", r"组间|student|welch|独立样本"), ("paired", r"组内|配对|paired"),
        ("anova", r"anova|方差分析"), ("tables", r"结果表|统计表"),
        ("figures", r"出图|画图|检验图"), ("report", r"报告|report"),
    ]:
        if re.search(r"(?:不做|不要|不需要|不用|无需)\s*" + "(?:" + regex + ")", text, re.I):
            explicitly_disabled.add(key)
    tests = [key for key in tests if key not in explicitly_disabled]
    outputs = [key for key in outputs if key not in explicitly_disabled]
    patch = {}
    directions = re.findall(r"(?:组(?:码)?\s*)?([01])\s*[−–减-]\s*(?:组(?:码)?\s*)?([01])(?![\d.])", text)
    if directions and re.search(r"方向|组码|组间差值|组\s*[01]\s*[−–减-]",text):
        if len(set(directions)) != 1 or directions[0][0] == directions[0][1]:
            raise ValueError(tr("差值方向不明确，请在工作台确认"))
        patch["contrast"] = [int(k) for k in directions[0]]
    if re.search(r"(?:组名|对照组|干预组)\s*[=：:]",text,re.I):
        raise ValueError(tr("请在工作台核对组码、真实组名与差值方向后建立计划"))
    if tests or explicitly_disabled.intersection(TESTS):
        patch["tests"] = tests or [key for key in TESTS if key not in explicitly_disabled]
    if outputs or explicitly_disabled.intersection(OUTPUTS):
        patch["outputs"] = outputs
        if ("tables" not in explicitly_disabled and "tables" not in outputs
                and (not outputs or not re.search(r"只(要|出|生成|看|输出)|only", text, re.I))):
            outputs.insert(0, "tables")
    if re.search(r"welch", text, re.I):
        patch["estimator"] = "student" if re.search(r"student|合并方差|pooled", text, re.I) else "welch"
    if re.search(r"无需校正|不校正|不做(?:多重)?校正|原始\s*p", text, re.I):
        patch["correction"] = "none"
    elif re.search(r"\bBH\b|FDR", text, re.I):
        patch["correction"] = "bh"
    if re.search(r"不用\s*GG|不做\s*GG|不做球形", text, re.I):
        patch["gg"] = False
    elif re.search(r"\bGG\b|Greenhouse", text, re.I):
        patch["gg"] = True
    if alpha := re.search(r"(?:α|alpha|显著性阈值)\s*[=：:为]\s*(\d*\.?\d+)", text, re.I):
        patch["alpha"] = float(alpha[1])
    return patch


def _model_options(text, layouts, fixed, cfg):
    from ..agent.intent import assert_redacted_payload

    prompt = (
        "你只负责为本地宽表统计插件起草配置，不执行运算。仅返回 JSON 对象。"
        "可选字段：tests（between/paired/anova 的非空数组），outputs（tables/figures/report 的非空数组），"
        "estimator（student/welch，指组间主口径，两套都会输出），correction（bh/none），gg（布尔），"
        "alpha（0到1）。只填写请求支持的字段，不补充路径、数据或其他检验。"
    )
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(
        {"request": text, "layouts": layouts, "explicit_options": fixed}, ensure_ascii=False)}]
    assert_redacted_payload({"messages": messages})
    for attempt in range(2):
        assert_redacted_payload({"messages": messages})
        msg = llm.chat(messages, cfg=replace(cfg, timeout=min(cfg.timeout, 25)), force_json=True)
        try:
            proposal = json.loads(msg["content"])
            if set(proposal) - {"tests","outputs","estimator","correction","gg","alpha"}:
                raise ValueError(tr("模型不能设置组别或对比方向"))
            options(proposal)
            return {**proposal, **fixed}, msg.get("model") or cfg.model
        except (ValueError, TypeError):
            if attempt:
                raise
            messages.append({"role": "user", "content": "上次配置不符合给定字段与取值范围。请重发合法 JSON。"})


def from_chat(text, selected_input, send_model):
    """Return None for existing non-wide workflows; never turn a directory into unchecked jobs."""
    from ..agent.intent import project_plan_request

    source = Path(selected_input).expanduser() if selected_input else None
    paths = [Path(s) for s in find_paths(text)]
    terms = redact(text)
    if not re.search(r"宽表|wide.table", terms, re.I):
        return None
    csv_paths = [p.resolve() for p in paths if p.suffix.lower() == ".csv"]
    if source and source.suffix.lower() == ".csv":
        csv_paths.append(source.resolve())
    csv_paths = list(dict.fromkeys(csv_paths))
    if len(csv_paths) != 1 or not csv_paths[0].with_suffix(".columns.json").is_file():
        raise ValueError(tr("请挂载一张带 .columns.json 列字典的 CSV，或到工作台选择列名布局。"))
    files = [(csv_paths[0], "dictionary")]
    fixed = _rule_options(terms)
    model, notes, draft = "", [], fixed
    if send_model:
        cfg = llm.load_config()
        if cfg:
            safe_text = project_plan_request(text)
            try:
                if safe_text:
                    draft, model = _model_options(safe_text, [config_for(p, x)["layout"] for p, x in files], fixed, cfg)
            except (ValueError, TypeError, llm.LLMError, OSError):
                notes.append("外部模型未返回有效配置，已使用本地规则；请复核检验和输出。")
        else:
            notes.append("未配置外部模型，已使用本地规则。")
    request = build_request(files, draft)
    return request, model, notes


def create_execution(workspace, session_id, text, request, *, model="", manual=False, trigger_message_id=None):
    mode = workspace.sessions.get(session_id)["draft"].get("mode") or "semi_auto"
    plan = Plan(
        job_id=new_id("JOB"), raw_request=text, intent="wide_table_stats",
        source="manual" if manual else "nl", profile_id="erp_default",
        input_root=str(Path(request["inputs"][0]["path"]).parent),
        steps=[PlanStep("wide_design", "inspect_wide_stats", {"request": request}, gate=GATE),
               PlanStep("wide_results", "wide_table_audit", depends_on=["wide_design"])],
        requires_review=[GATE], parsed={"source": "manual" if manual else ("llm" if model else "rule"),
                                       "planner_model": model, "object_type": "metrics",
                                       "mode": "manual" if manual else mode, "session_id": session_id},
    )
    create_job(workspace.store, plan)
    workspace.store.append_event(Event(now_iso(), plan.job_id, "user", "plan.confirmed",
                                       detail={"tables": [item["name"] for item in request["inputs"]],
                                               "review": GATE, "source": plan.parsed["source"]}))
    run = {"job_id": plan.job_id, "request": text, "input_root": plan.input_root,
           "created_at": now_iso(), "inspection": None}
    workspace.sessions.link_run(session_id, run, trigger_message_id)
    workspace.sessions.update_draft(session_id, goal=text)
    return run
