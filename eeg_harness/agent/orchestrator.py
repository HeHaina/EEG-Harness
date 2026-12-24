# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Unified agent orchestrator for Desktop GUI and headless CLI chat."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from itertools import combinations
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..application.derive import INVALIDATE_FROM, deep_merge, diff_dicts
from ..application.record_patch import validate as validate_record_patch
from ..control.dispatcher import bind_record_action
from ..core.addressing import (
    freeze_card_envelope,
    make_view_spec,
    resolve_parent_lineage,
    resolve_store_for_spec,
)
from ..core.objects import (
    Plan,
    PlanStep,
    ReviewDecision,
    new_id,
    now_iso,
    object_hash,
    sha256_file,
)
from ..core.store import JobStore
from ..i18n import ENV_LANG, localized_job_error, source_language_scope, tr
from ..pipeline.runner import create_job


def _state_label(state: str) -> str:
    return {
        "created": tr("已创建"),
        "running": tr("运行中"),
        "awaiting_review": tr("待人工复核"),
        "completed": tr("已完成"),
        "cancelled": tr("已中止"),
        "failed": tr("失败"),
    }.get(str(state or ""), str(state or ""))
from ..tools.registry import project_capabilities
from . import llm
from .harness_loop import search_eeh_docs
from .intent import (
    Intent,
    IntentError,
    _apply_local_aliases,
    _find_lineage_filter_state,
    _strip_identifying_clauses,
    analyze_request_constraints,
    assert_redacted_payload,
    compile_intent,
    detect_target_conflict,
    parse_text_to_intent,
    project_redacted_context,
    project_user_request,
)

# 10 high-level semantic tools exposed to the model (plus submit_intent compatibility).
SEMANTIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_session_and_data",
            "description": "Read-only check of mounted EEG handles, quality/calibration alerts, schema drift, progress, and pending review gates. Call when the user asks about current status, what is mounted, or why something is blocked.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["summary", "channels", "events", "quality", "gates", "artifacts"],
                        "description": "Which facet to inspect; default 'summary'.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_or_compare",
            "description": "Read-only diagnosis of failure/pause reasons, or comparison of two derived versions (parameters and trial retention).",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["diagnose", "compare"]},
                    "base_ref": {"type": "string"},
                    "other_ref": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_capabilities_and_docs",
            "description": "Read-only query of enabled EEG-Harness tools/plugins and methodology documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_pipeline",
            "description": "Start a full or partial EEG analysis pipeline (ERP, 0-event resting-state sliding epochs + PSD, or skip preprocessing from epochs/pre-filtered raw).",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["erp", "resting", "epochs_only", "skip_preprocess"]},
                    "profile": {"type": "string"},
                    "win_len_s": {"type": "number"},
                    "overlap": {"type": "number"},
                    "features": {"type": "array", "items": {"type": "string"}},
                    "filter": {"type": "object"},
                    "reference": {"type": "string"},
                    "epoch": {"type": "object"},
                    "conditions": {"type": "object"},
                    "calibration": {"type": "object"},
                    "notch": {"type":"array", "items":{"type":"number"}},
                    "resample": {"type":"number"},
                    "exclude_from_eeg": {"type":"array", "items":{"type":"string"}},
                    "drop_channels": {"type":"array", "items":{"type":"string"}},
                    "review_gates": {"type":"array", "items":{"type":"string"}},
                    "epoch_branches": {"type":"array", "items":{"type":"object"}},
                    "missing_question": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_fork_patch",
            "description": (
                "Propose a parameter-fork confirmation card with diff. Never silently executes. "
                "REQUIRED nested `patch` formats: "
                "ERP aggregation -> {'erp': {'aggregator': 'kde'}} or {'erp': {'aggregator': 'trimmed_mean'}} or {'erp': {'aggregator': 'mean'}}; "
                "Filter -> {'filter': {'l_freq': 1.0, 'h_freq': 30.0}}; "
                "ICA -> {'ica': {'n_components': 0.99}}; "
                "Baseline -> {'epoch': {'baseline': [-0.2, 0.0]}}; "
                "Reference -> {'reference': 'linked_mastoids', 'reference_channels': ['M1', 'M2']}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_ref": {"type": "string", "description": "Use 'active' or 'cited_1'."},
                    "patch": {
                        "type": "object",
                        "description": "Nested config patch dict, e.g. {'erp': {'aggregator': 'kde'}} or {'filter': {'l_freq': 1.0, 'h_freq': 30.0}}.",
                    },
                    "compare": {"type": "boolean"},
                    "view_channel": {"type": "string"},
                    "reason": {"type": "string"},
                    "scope": {"type": "string", "enum": ["single", "cohort"], "description": "Use 'cohort' ONLY when applying the parameter change across all adopted cohort members together; otherwise 'single'."},
                },
                "required": ["patch"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_append_analysis",
            "description": (
                "Run downstream analysis on already-reviewed epochs WITHOUT rerunning preprocess/ICA. "
                "Use analysis_type='contrast' for condition difference waves / significance requests "
                "(e.g. 'Target vs NonTarget, Pz, 300-500ms' -> conditions=['Target','NonTarget'], channel='Pz', window_ms=[300,500]). "
                "Other types: 'alpha_wpli' (connectivity matrix), 'tfr' (time-frequency), 'psd' (power spectrum), 'mi' (motor imagery)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_ref": {"type": "string", "description": "Use 'active' or 'cited_1'."},
                    "analysis_type": {"type": "string", "enum": ["alpha_wpli", "tfr", "psd", "mi", "contrast"]},
                    "channel": {"type": "string", "description": "EEG channel such as 'Pz' or 'Cz'."},
                    "display_mode": {"type": "string", "enum": ["network", "matrix"]},
                    "conditions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Condition names for contrast; 2 or more, matched case-insensitively.",
                    },
                    "window_ms": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Analysis window in milliseconds, e.g. [300, 500].",
                    },
                },
                "required": ["analysis_type"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_or_guide_review",
            "description": "ONLY for locating/opening a human review gate UI (review_intake, review_ica, review_epochs, review_autoreject, stats_decisions, report_final). NEVER use this for parameter changes, aggregator switches, or analysis requests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gate": {
                        "type": "string",
                        "enum": ["review_intake", "review_ica", "review_epochs", "review_autoreject", "stats_decisions", "report_final"],
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_review_proposal",
            "description": "When user verbally authorizes submitting a review gate (e.g. remove IC 1 and continue), prepare an explicit confirmation action card (requires user click or CLI --confirm; never auto-approves silently).",
            "parameters": {
                "type": "object",
                "properties": {
                    "gate": {"type": "string"},
                    "decision": {"type": "string", "enum": ["accept", "modify", "reject"]},
                    "remove": {"type": "array", "items": {"type": "integer"}},
                    "note": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_view",
            "description": "Read-only visualization (continuous raw, epoch_image single-trial heatmap, topomap, erp waveform comparison, or existing connectivity).",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_ref": {"type": "string"},
                    "view_type": {"type": "string", "enum": ["continuous", "epoch_image", "topomap", "erp", "connectivity"]},
                    "channel": {"type": "string"},
                    "display_mode": {"type": "string"},
                },
                "required": ["view_type"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_deliverable",
            "description": "Export reviewed deliverables via export gates (word, plot, stats, mne, tensor, clean_raw).",
            "parameters": {
                "type": "object",
                "properties": {
                    "export_type": {"type": "string", "enum": ["word", "plot", "stats", "mne", "tensor"]},
                },
                "required": ["export_type"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retry_failed_job",
            "description": "Retry ONLY failed execution run(s) in the current session without touching or re-running completed sibling records.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_ref": {"type": "string", "description": "Optional handle for a specific failed run; omit to retry failed runs in session."},
                },
                "additionalProperties": False,
            },
        },
    },
]

_LEGACY_TOOL_NAMES = {tool["function"]["name"] for tool in SEMANTIC_TOOLS}


def _seam(name, description, properties, required=()):
    return {"type":"function", "function":{"name":name,"description":description,
            "parameters":{"type":"object", "properties":properties,"required":list(required),"additionalProperties":False}}}


from ..application.plan_composer import COMPOSE_PLAN_TOOL_SCHEMA

_START_FIELDS = dict(next(t["function"]["parameters"]["properties"] for t in SEMANTIC_TOOLS if t["function"]["name"] == "start_pipeline"))
_TEXT = {"type":"string"}
_OBJECT = {"type":"object"}
_NUMBERS = {"type":"array","items":{"type":"number"}}
_MODEL_TOOLS = [
    COMPOSE_PLAN_TOOL_SCHEMA,
    _seam("inspect_intake","Inspect mounted records and QC, diagnose a failure, or compare versions.", {"scope":{"enum":["summary","diagnose","compare","capabilities"]}}),
    _seam("compile_study_spec","Draft separate condition maps for each task from explicit user evidence. Ask about unknown meanings; retain subject identity across tasks. Use excluded_records to quarantine unreadable or code-mismatched records.",
          {"subjects":{"type":"array","items":{"type":"object","properties":{"id":_TEXT,"tasks":{"type":"array","items":{"type":"object","properties":{"task":_TEXT,"record":_TEXT,"event_map":_OBJECT},"required":["task","record","event_map"]}}},"required":["id","tasks"]}},
           "excluded_records":{"type":"array","items":{"type":"object","properties":{"record":_TEXT,"reason":_TEXT},"required":["record"]}}}, ["subjects"]),
    _seam("apply_template","Propose a parameter-fork confirmation card on an existing run (operation='fork') or locate a review gate (operation='review'). For starting ANY new analysis pipeline, ALWAYS use compose_analysis_plan instead.",
          {**_START_FIELDS,"operation":{"enum":["fork","review"]},"template":{"enum":["motor-1"]},"patch":_OBJECT,"compare":{"type":"boolean"},"gate":_TEXT,"study_report":_OBJECT,"metric_windows":_OBJECT,"template_version":_TEXT,"epoch_qc_uv":{"type":"number"}}),
    _seam("run_measure","Compute on reviewed epochs. For motor imagery supply branch_id, C3/C4 and confirmed windows in seconds. For contrast supply conditions, channel and window_ms.",
          {"analysis_type":{"enum":["tfr","mi","psd","contrast","alpha_wpli"]},"branch_id":_TEXT,"channel":_TEXT,"channels":{"type":"array","items":_TEXT},"conditions":{"type":"array","items":_TEXT}, **{k:_NUMBERS for k in ("window_ms","freqs","baseline","task","transition","rebound")}},["analysis_type"]),
    _seam("run_stats","Run the signed study analysis, or inspect a frozen study through the tool registry.", {"operation":{"enum":["report","overview"]}}),
    _seam("export_deliverable","Write reviewed deliverables to the local session delivery folder.", {"export_type":{"enum":["clean_raw","tensor","study_report","mi_report","word","mne","stats","plot"]},"branch_id":_TEXT},["export_type"]),
    _seam("propose_focus","Offer a workbench view. The user accepts or dismisses the handoff.", {"view_spec":_OBJECT,"phase":{"type":"integer","minimum":0,"maximum":4},"selection":_OBJECT}),
    _seam("retry_failed_job","Retry a single failed recording.", {"target_ref":_TEXT}),
]
_SEAM_COMMANDS = dict(zip([t["function"]["name"] for t in _MODEL_TOOLS],
                    ("compose.plan","inspect.intake","compile.study","apply.template","run.measure","run.stats","export.deliverable","propose.focus","retry.job")))

_READ_ONLY_TOOLS = {
    "inspect_session_and_data",
    "diagnose_or_compare",
    "list_capabilities_and_docs",
}

_SYSTEM_PROMPT = (
    "You operate a local EEG research workbench. Respond concisely in the user's language. "
    "Use compose_analysis_plan to dynamically assemble ANY requested EEG pipeline (motor imagery, ERP, face/building, 1-back/Go-NoGo, TFR, resting, connectivity, clean_raw, tensor). "
    "ONLY include downstream_analyses and deliverables explicitly requested by the user — NEVER add word_report or erp unless asked. "
    "Group multiple event codes freely into named conditions (e.g. {'face': ['11','21','31','41'], 'building': ['51','52','53','54']}). "
    "Set skip_intake_gate=true whenever the user has clearly defined event meanings and excluded channels so they are not asked to confirm them again. "
    "Only pause to ask the user when there is a real blocking decision (unreadable files, unknown codes with no user explanation, or conflicting mappings); do NOT ask trivial clarifying questions. "
    "Use apply_template(operation=fork) for parameter-fork changes on cited cards, run_measure for explicit follow-up analyses, export_deliverable for exports, and propose_focus to suggest views. "
    "Preserve negations. Human review of ICA/epochs requires explicit local action. Never invent data or report artifacts before receiving a tool receipt."
)

_DOMAIN_SIGNAL_RE = re.compile(
    r"(?:eeg|erp|p300|p3|n170|n400|mmn|ern|ica|eog|psd|tfr|wpli|plv|coh|mi|kde|trimmed|anova|fdr|lmm|mne|csv|docx|fif|bdf|edf|"
    r"脑电|预处理|滤波|低通|高通|带通|陷波|重参考|乳突|平均参考|降采样|坏导|坏道|插值|坏段|分段|切片|试次|基线|"
    r"成分|伪迹|眼电|剔除|撤销|重选|复核|审签|签发|签署|统计|差异波|显著|检验|报告|导出|图包|张量|脚本|"
    r"连续波|波形|热图|地形图|功率谱|频谱|时频|连接|功能连接|事件|归类|触发|静息态|滑窗|校准|标定|单位|偏置|直流|"
    r"对比|比较|诊断|为什么|失败|报错|暂停|能力|插件|文档|跳过|继续|查看|看看|显示|打开|运行|执行|创建|分析|方案|"
    r"Pz|Cz|Fz|Fp1|Fp2|C3|C4|O1|O2|T7|T8|P7|P8|Target|NonTarget|channel_|condition_|active|cited_1)",
    re.I,
)


def _collect_session_secrets(workspace, session: dict, origin_store=None, origin_jid: str | None = None) -> list[str]:
    """Collect dynamic mounted file names/paths/subject strings so outbound text never leaks them."""
    secrets: list[str] = []
    draft = session.get("draft") or {}
    for raw_p in [draft.get("input"), *(draft.get("worklist_paths") or []), draft.get("config")]:
        if not raw_p:
            continue
        p = Path(str(raw_p))
        secrets.append(str(p))
        if p.name:
            secrets.append(p.name)
        if p.stem and len(p.stem) >= 3 and p.stem.casefold() not in {"erp", "eeg", "raw"}:
            secrets.append(p.stem)
    mounted = [Path(p) for p in draft.get("worklist_paths", [])]
    for label in draft.get("intake_aliases", {}).get("record", {}):
        record = Path(label)
        if record.is_absolute():
            for root in mounted:
                if record.is_relative_to(root):
                    secrets.extend(record.relative_to(root).parts[:-1])
    for run in session.get("runs") or []:
        if run.get("job_id"):
            secrets.append(str(run["job_id"]))
        if run.get("input_root"):
            p = Path(str(run["input_root"]))
            secrets.append(str(p))
            if p.name:
                secrets.append(p.name)
            if p.stem and len(p.stem) >= 3:
                secrets.append(p.stem)
    if origin_store and origin_jid and origin_store.exists(origin_jid):
        cfg = origin_store.load_config(origin_jid) or {}
        ident = cfg.get("identity") or {}
        for k in ("subject_id", "patient_name", "name", "mrn", "notes"):
            val = str(ident.get(k) or "").strip()
            if val and len(val) >= 2:
                secrets.append(val)
    return sorted({s for s in secrets if s}, key=len, reverse=True)


def sanitize_outbound_text(
    text: str,
    *,
    alias_map: dict[str, Any] | None = None,
    session_secrets: list[str] | None = None,
) -> str:
    """Strip PII/paths/IDs/custom identifiers while preserving natural Chinese instructions."""
    for raw, replacement in sorted((alias_map or {}).get("record_labels", {}).items(), key=lambda pair: -len(pair[0])):
        text = re.sub(re.escape(raw), lambda _: replacement, text, flags=re.I)
    for replacement, raw in sorted((alias_map or {}).get("intake_labels", {}).items(), key=lambda pair: -len(pair[1])):
        text = re.sub(re.escape(raw), lambda _: replacement, text, flags=re.I)
    out = _strip_identifying_clauses(text)
    out = _apply_local_aliases(out, alias_map)
    for secret in session_secrets or []:
        if secret:
            out = re.sub(re.escape(secret), " [REDACTED] ", out, flags=re.I)
    # A standalone file-format suffix describes an export, not a local filename.
    out = re.sub(r"(?<![\w./\\])\.(fif|edf|bdf|set|csv|docx|png)\b", r"\1", out, flags=re.I)
    # Strip Chinese surname/person clauses right before clinical keywords (e.g. "李明 病历号 ...")
    out = re.sub(
        r"(?:^|[\s，,;；])[\u4e00-\u9fff]{2,4}(?=\s*(?:病历|患者|病人|先生|女士|同学|老师|受试者|被试|病例|住院|门诊|路径|备注))",
        " [REDACTED] ",
        out,
    )
    out = re.sub(r"\b(?:EEG|MRN|PAT|SUB|SUBJ)[_-][A-Za-z0-9_-]{2,}\b", "[REDACTED]", out, flags=re.I)
    # Strip unknown mixed alphanumeric identifiers containing underscores (custom clinic/ward tokens)
    def _scrub_ident(match: re.Match) -> str:
        tok = match.group(0)
        low = tok.casefold()
        if low in {"cited_1", "no_position", "no_coordinates", "epoch_image", "fork_kde", "trim_mean", "trimmed_mean", "eyes_open", "eyes_closed"} or low.startswith(("channel_", "condition_", "rec-", "ch_custom_", "ev_text_")):
            return tok
        return "[REDACTED]"

    out = re.sub(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", _scrub_ident, out)
    out = re.sub(r"\b(?:FakePatient|CustomClinic|CustomNote|Patient|ClinicNote)[A-Za-z0-9_-]*\b", "[REDACTED]", out, flags=re.I)
    # Bare 4+ digit numbers (e.g. 998123) not immediately followed by physical unit;
    # preserve observed numeric event codes (e.g. 800000/800001) so EEG markers are not turned into [REDACTED].
    known_ev = {str(c) for c in ((alias_map or {}).get("known_event_codes") or set())}
    def _scrub_digits(m: re.Match) -> str:
        return m.group(0) if m.group(0) in known_ev else "[REDACTED]"
    out = re.sub(r"(?<![.\d-])\b\d{4,}\b(?!\s*(?:Hz|ms|s|uV|µV|mV|%|％))", _scrub_digits, out, flags=re.I)
    # Normalize channel aliases if custom channel name matches alias_map
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _clean_user_facing_text(
    text: str,
    *,
    inspections: list[dict[str, Any]] | None = None,
    profile: dict[str, Any] | None = None,
) -> str:
    """Translate internal handles and stray code identifiers into clean researcher-facing Chinese."""
    out = str(text or "").strip()
    if not out:
        return ""
    if inspections and profile:
        out = _dealias_inbound_reply(out, inspections, profile)
    elif inspections:
        from ..application.wizard import record_display_name
        for idx, item in enumerate(inspections, 1):
            p = item.get("path")
            if p:
                disp = record_display_name(str(p))
                out = re.sub(rf"\bREC-{idx}\b", disp, out)
    replacements = (
        (r"\bapply_removal_decision\b", "人工确认剔除"),
        (r"\bdetect_epoch_artifacts\b", "自动坏段检测"),
        (r"\bcompose_analysis_plan\b", "方案编排"),
        (r"\bpropose_plan\b", "拟定方案"),
        (r"\binspect_inputs\b", "只读体检"),
        (r"\bquery_capabilities\b", "能力核查"),
        (r"\bfork_slot_rework\b", "单记录局部返工"),
        (r"\bupdate_deliverables\b", "更新交付清单"),
        (r"\bcohort_schema_drift\s*[：:]\s*", "跨文件参数提示："),
        (r"\bunit_calibration_required\s*[：:]\s*", "直流偏置校准提示："),
        (r"\btmin\s*=\s*(-?\d+(?:\.\d+)?)\s*/\s*tmax\s*=\s*(-?\d+(?:\.\d+)?)", r"分段窗口 \1 至 \2 s"),
        (r"\bfigure\s*组织", "图表组织"),
    )
    for pat, repl in replacements:
        out = re.sub(pat, repl, out)
    # Remove awkward empty parentheses left behind after replacing function names like "(人工确认剔除)"
    out = re.sub(r"[（(]\s*(?:人工确认剔除|自动坏段检测)\s*[）)]", "", out)
    return out.strip()


def _dealias_inbound_reply(text: str, items: list[dict[str, Any]] | None, profile: dict[str, Any] | None) -> str:
    """Translate anonymized REC-k handles back into human-readable folder/subject labels for local display."""
    if not text or not items or not profile:
        return text
    from ..application.wizard import record_display_name
    rec_map: dict[str, str] = {}
    raw_paths = [Path(it["path"]) for it in items if it.get("object_type") == "raw" and it.get("path")]
    grandparents = {p.parent.parent.name for p in raw_paths if p.parent and p.parent.parent and p.parent.parent.name}
    show_group = len(grandparents) > 1
    for item, row in zip(items, profile.get("records") or []):
        rec = str(row.get("record") or "")
        if not rec or not item.get("path"):
            continue
        p = Path(item["path"])
        disp = record_display_name(str(p))
        if show_group and p.parent and p.parent.parent and p.parent.parent.name and p.parent.parent.name != disp:
            human = f"{p.parent.parent.name}/{disp}"
        else:
            human = disp
        rec_map[rec] = f"{human} ({rec})"
    if not rec_map:
        return text
    def _rep(m: re.Match) -> str:
        tok = m.group(0)
        return rec_map.get(tok, tok)
    return re.sub(r"\bREC-\d+\b", _rep, text)


def _extract_clarify_choices(
    reply_text: str,
    items: list[dict[str, Any]] | None,
    profile: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build clickable ChoiceCard options from subfolder cohorts or numbered LLM choices."""
    from ..application.wizard import record_display_name
    choices: list[dict[str, str]] = []
    # 1. If mounted root contains >=2 distinct raw subdirectories (e.g. 队列A vs 队列B), offer direct cohort buttons
    if items and profile:
        groups: dict[str, list[tuple[str, str]]] = {}
        for item, row in zip(items, profile.get("records") or []):
            if item.get("object_type") != "raw" or item.get("status") != "readable":
                continue
            p = Path(item["path"])
            grp = p.parent.parent.name if p.parent and p.parent.parent and p.parent.parent.name else ""
            if grp:
                groups.setdefault(grp, []).append((row["record"], record_display_name(str(p))))
        if len(groups) >= 2 and re.search(r"两组|配对|哪一组|10\s*条|5\s*个人|选择|选\s*1", reply_text or ""):
            for grp_name, members in groups.items():
                recs = [r for r, _ in members]
                subs = [s for _, s in members]
                sub_preview = f"{subs[0]}–{subs[-1]}" if len(subs) > 2 else "、".join(subs)
                choices.append({
                    "label": tr("仅分析「{group}」（{subs}，共 {n} 条）", group=grp_name, subs=sub_preview, n=len(members)),
                    "reply_text": tr("只分析「{group}」里的 {recs}（共 {n} 条），其余记录排除，按刚才确认的方案直接开始。",
                                     group=grp_name, recs="、".join(recs), n=len(members)),
                })
            total_raw = sum(len(v) for v in groups.values())
            choices.append({
                "label": tr("全部 {n} 条记录合并分析", n=total_raw),
                "reply_text": tr("全部 {n} 条脑电记录都纳入分析，按刚才确认的方案直接开始。", n=total_raw),
            })
            return choices

    # 2. Otherwise extract explicit numbered options (1. ... / 2. ...) from the LLM clarify reply
    found: list[tuple[str, str]] = []
    for line in str(reply_text or "").splitlines():
        m = re.match(r"^\s*([1-4])[.、)）]\s*(.+)$", line.strip())
        if m:
            num, desc = m.group(1), re.sub(r"[*`]", "", m.group(2)).strip()
            if len(desc) >= 4:
                found.append((num, desc[:72]))
    if 2 <= len(found) <= 4:
        for num, desc in found:
            choices.append({
                "label": f"{num}. {desc}",
                "reply_text": tr("选方案 {num}（{desc}），按这个继续。", num=num, desc=desc),
            })
    return choices


def _has_eeg_task_signal(sanitized_text: str, *, alias_map: dict[str, Any] | None = None,
                         declared=None, channels=()) -> bool:
    stripped = re.sub(r"\[REDACTED\]", " ", sanitized_text or "").strip()
    if not stripped:
        return False
    if _looks_like_declaration_query(stripped, declared, channels) or _DOMAIN_SIGNAL_RE.search(stripped):
        return True
    if parse_text_to_intent(stripped) is not None:
        return True
    if alias_map:
        for t in alias_map.values():
            if isinstance(t, dict):
                for key in ("channel_map", "condition_map"):
                    if any(alias in stripped for alias in (t.get(key) or {})):
                        return True
    return False


def _build_redacted_session_summary(
    workspace,
    session_id: str,
    *,
    origin_store: JobStore | None,
    origin_jid: str | None,
    redacted_ctx: dict[str, Any],
    alias_map: dict[str, dict[str, Any]],
    session_secrets: list[str],
) -> dict[str, Any]:
    """Construct strictly redacted session state summary (counts, alerts, progress, 6-turn history)."""
    sess = workspace.sessions.get(session_id)
    summary = workspace.session_summary(session_id)
    inspections = workspace.inspect_session_input(session_id)
    mounted_handles = []
    for idx, item in enumerate(inspections, 1):
        meta = item.get("metadata") or {}
        qc = meta.get("signal_quality") or {}
        mounted_handles.append({
            "handle": f"REC-{idx}",
            "object_type": item.get("object_type"),
            "format": item.get("format"),
            "status": item.get("status"),
            "sfreq": meta.get("sfreq"),
            "n_eeg_channels": meta.get("n_eeg_channels", meta.get("n_channels")),
            "coord_status": meta.get("coord_status"),
            "duration_s": round(float(meta.get("duration_s") or 0.0), 2),
            "n_annotations": meta.get("n_annotations", 0),
            "quality_status": qc.get("status", "unknown"),
            "blocking_codes": list(qc.get("blocking_codes") or []),
            "partial_flat_count": len(qc.get("flat_channels") or []),
        })
    drift = summary.get("cohort_schema_drift") or {}
    active_info: dict[str, Any] = {
        "handle": "active" if origin_jid else None,
        "golden_readonly": bool(origin_store is not None and origin_store.root.resolve() != workspace.store.root.resolve()),
        "available_channels": list(redacted_ctx.get("available_channels") or []),
        "conditions": list(redacted_ctx.get("conditions") or []),
        "capabilities": redacted_ctx.get("capabilities") or project_capabilities({}),
    }
    if origin_store and origin_jid and origin_store.exists(origin_jid):
        snap = origin_store.snapshot(origin_jid)
        job = snap.get("job") or {}
        plan = snap.get("plan") or {}
        steps = plan.get("steps") or []
        completed = set(job.get("completed_steps") or [])
        reviews = snap.get("reviews") or []
        pending_gates = [r["gate"] for r in reviews if r.get("decision") == "pending"]
        arts = [
            a["kind"]
            for a in (snap.get("manifest") or {}).get("artifacts", [])
            if not (a.get("meta") or {}).get("superseded")
        ]
        active_info.update({
            "state": job.get("state"),
            "progress": f"{len(completed)}/{len(steps)}",
            "pending_gates": pending_gates,
            "artifact_kinds": sorted(set(arts)),
            "active_artifacts": sorted((job.get("active_artifacts") or {}).keys()),
            "error_code": (job.get("error") or "").split(":", 1)[0][:64] if job.get("error") else "",
        })
    history = []
    for m in (sess.get("messages") or [])[-6:]:
        role = "user" if m.get("role") == "user" else "assistant"
        body = sanitize_outbound_text(str(m.get("text") or ""), alias_map=alias_map, session_secrets=session_secrets)
        if body:
            history.append({"role": role, "text": body[:300]})
    from ..application.cohort_state import get_adopted_slots

    return {
        "session_handle": "active_session",
        "mounted_count": len(mounted_handles),
        "adopted_slot_count": len(get_adopted_slots(workspace, session_id)),
        "mounted_files": mounted_handles,
        "isolated_companions_count": len(summary.get("isolated_companions") or []),
        "cohort_schema_drift": {
            "detected": bool(drift.get("detected")),
            "reasons": list(drift.get("reasons") or []),
        },
        "active_record": active_info,
        "recent_turns": history,
        "declared_semantics": _registered_semantics(sess["draft"]),
        "original_request": sanitize_outbound_text((sess.get("draft") or {}).get("pending_request", ""), alias_map=alias_map, session_secrets=session_secrets),
        "intake_profile": (sess.get("draft") or {}).get("intake_profile") or {},
    }


def _provider_name(cfg_llm: Any) -> str:
    if cfg_llm is None:
        return "rules"
    base = str(getattr(cfg_llm, "base_url", "") or "").strip()
    if not base:
        return "rules"
    return urlparse(base).netloc or base


def _stamp(store: JobStore, jid: str) -> tuple[str, str]:
    return (
        object_hash(store.load_config(jid)),
        object_hash([store.load_job(jid), [r.to_dict() for r in store.load_reviews(jid)], store.load_plan(jid).plan_hash]),
    )


def _build_proposal_payload(
    store: JobStore,
    sid: str,
    msg_id: str,
    turn: dict,
    reason: str,
    *,
    target_store: JobStore | None = None,
    origin_view_spec: dict | None = None,
) -> dict:
    jid = turn["base"]
    base_store = target_store or store
    config_hash, state_hash = _stamp(base_store, jid)
    patch = turn["patch"]
    gates = set().union(*(INVALIDATE_FROM.get(k, INVALIDATE_FROM["filter"])[1] for k in patch))
    plan = base_store.load_plan(jid)
    if any(s.name == "detect_epoch_artifacts" for s in plan.steps):
        gates.add("review_autoreject")
    subject_id = str(turn.get("subject_id") or "")
    is_golden = base_store.root.resolve() != store.root.resolve()
    source_kind = "golden" if is_golden else "workspace"
    envelope = freeze_card_envelope(
        origin_session_id=sid,
        origin_message_id=msg_id,
        origin_job_id=jid,
        origin_source_kind=source_kind,
        origin_store_root=base_store.root,
        origin_subject_id=subject_id,
        origin_branch=str((patch.get("erp") or {}).get("aggregator") or "mean"),
        view_spec=origin_view_spec or turn.get("view_spec") or make_view_spec(channel="Pz"),
    )
    return {
        "proposal_id": new_id("PR"),
        "base_job_id": jid,
        "base_config_hash": config_hash,
        "base_state": state_hash,
        "changes": turn["changes"],
        "patch": patch,
        "compare": bool(turn.get("compare", True)),
        "reason": reason,
        "restart_from": (
            "build_epochs"
            if "epoch" in patch
            else "compute_erp" if "erp" in patch else "ica_review" if set(patch) == {"ica"} else "preprocess"
        ),
        "invalidated_gates": sorted(gates.intersection(plan.gates)),
        "trigger_message_id": msg_id,
        "origin_session_id": sid,
        "origin_source_kind": source_kind,
        "origin_store_root": str(base_store.root.resolve()),
        "origin_subject_id": subject_id,
        "origin_envelope": envelope,
        "view_spec": envelope["view_spec"],
        "status": "pending",
        "derived_job_id": None,
    }


def _extract_conditions_hint(text: str) -> dict[str, list[str]]:
    # Parse hints like "1=Target, 2=NonTarget" or "按 1/2/3 分组"
    pairs = re.findall(r"(\d+)\s*[=:：]\s*([A-Za-z\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff-]*)", text)
    if pairs:
        out: dict[str, list[str]] = {}
        for code, name in pairs:
            out.setdefault(name, []).append(code)
        return out
    return {}


def _missing_params_question(text: str, summary: dict[str, Any], active_record: dict[str, Any]) -> str | None:
    """Detect genuinely underspecified multi-turn requests to ask natural Chinese questions."""
    if (
        re.search(r"差异波|difference\s+wave", text, re.I)
        and re.search(r"显著|显不显著|significan", text, re.I)
        and not re.search(r"\d+\s*(?:ms|毫秒|s|秒)", text, re.I)
    ):
        return tr("请明确要比较的条件、电极与时间窗；尚未创建统计任务。")
    if re.search(r"还不确定|还没定|不知道|怎么选|帮我推荐|缺参数", text) and re.search(r"电极|通道|基线|事件|条件|时间窗", text):
        missing = []
        if re.search(r"电极|通道", text):
            avail = active_record.get("available_channels") or []
            hint = f"（当前可用导联示例：{', '.join(avail[:6])}）" if avail else "（常见 P300 用 Pz/Cz，N170 用 P7/P8）"
            missing.append(tr("目标分析导联{hint}", hint=hint))
        if re.search(r"基线|时间窗", text):
            missing.append(tr("分段与基线时间窗（如 -200~800 ms，基线 [-200, 0] ms）"))
        if re.search(r"事件|条件", text):
            missing.append(tr("事件编码与条件映射（如 1=Target, 2=NonTarget）"))
        return tr("可以继续为您配置。请补充以下参数后我立即生成可执行计划：\n- {items}", items="\n- ".join(missing))
    return None


def _resolve_restricted_view_shared(
    ws,
    store: JobStore,
    sid: str,
    text: str,
    *,
    umsg_id: str,
    origin_store: JobStore | None,
    origin_jid: str | None,
    alias_map: dict[str, dict],
    constraints: dict,
    default_ch: str,
    planner_note: str,
    golden_store=None,
) -> dict[str, Any]:
    eff_store = origin_store or store
    if not origin_jid or not eff_store.exists(origin_jid):
        msg = f"{planner_note}\n{tr('已保留本地限制；当前未选定可查看的已有记录，未执行任何计算或派生。')}".strip()
        reply = ws.sessions.add_message(sid, "agent", msg)
        return {"ok": True, "mode": "negated_gate", "reply": msg, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": None}

    ch = str(constraints.get("allowed_view_channel") or default_ch or "Pz")
    ch_map = (alias_map.get("active") or {}).get("channel_map") or {}
    if ch.startswith("channel_") and ch in ch_map:
        ch = ch_map[ch]

    if constraints.get("wants_existing_result"):
        man = eff_store.load_manifest(origin_jid)
        if constraints.get("prefer_existing_kind") == "connectivity":
            conn = next(
                (a for a in man.artifacts if a.kind in {"connectivity", "matrix"} or (a.meta or {}).get("method") == "wpli"),
                None,
            )
            if conn is not None:
                note = f"{planner_note}\n{tr('已跳过追加计算，仅打开已有结果视图。')}".strip()
                reply = ws.sessions.add_message(sid, "agent", note, kind="action_delivery")
                vspec = make_view_spec(view_type="connectivity", channel=ch, method="wpli", band="alpha")
                binding = {
                    "action": "existing_result",
                    "read_only": True,
                    "job_id": origin_jid,
                    "params": {"channel": ch},
                    "artifact_id": conn.artifact_id,
                    "view_spec": vspec,
                }
                ws.sessions.update_message(
                    sid,
                    reply["message_id"],
                    target_spec={
                        "job_id": origin_jid,
                        "store_root": str(eff_store.root.resolve()),
                        "artifact_id": conn.artifact_id,
                        "view_spec": vspec,
                    },
                    action_binding=binding,
                )
                return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": binding}
            note = f"{planner_note}\n{tr('已跳过追加计算；当前记录尚无已有的 Alpha wPLI 结果，未启动新计算。')}".strip()
            reply = ws.sessions.add_message(sid, "agent", note)
            return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": None}

        ev_id = eff_store.active_id(origin_jid, "evoked")
        if ev_id and not re.search(r"热图|heatmap", text, re.I):
            note = f"{planner_note}\n{tr('已按只读限制跳过重算与派生，仅查看 {ch} 的已有结果。', ch=ch)}".strip()
            reply = ws.sessions.add_message(sid, "agent", note, kind="action_delivery")
            vspec = make_view_spec(view_type="erp", channel=ch)
            binding = {
                "action": "existing_result",
                "read_only": True,
                "job_id": origin_jid,
                "params": {"channel": ch},
                "artifact_id": ev_id,
                "view_spec": vspec,
            }
            ws.sessions.update_message(
                sid,
                reply["message_id"],
                target_spec={
                    "job_id": origin_jid,
                    "store_root": str(eff_store.root.resolve()),
                    "artifact_id": ev_id,
                    "view_spec": vspec,
                },
                action_binding=binding,
            )
            return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": binding}

        if eff_store.active_id(origin_jid, "epochs"):
            compiled = compile_intent(
                Intent("epoch_image", target_ref="active", view_params={"channel": ch}, origin="rules"),
                workspace=ws,
                session_id=sid,
                job_id=origin_jid,
                target_store=eff_store,
                golden_store=golden_store,
                alias_map=alias_map,
            )
            note = f"{planner_note}\n{tr('已按只读限制跳过重算与派生，仅查看 {ch} 的已有试次视图。', ch=ch)}".strip()
            reply = ws.sessions.add_message(sid, "agent", note, kind="record_action")
            ws.sessions.update_message(sid, reply["message_id"], action_binding=compiled["binding"], intent=compiled["intent"])
            return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": compiled["binding"], "intent": compiled["intent"]}

        note = f"{planner_note}\n{tr('已按只读限制跳过计算或派生；当前记录尚无可用的 {ch} 已有结果。', ch=ch)}".strip()
        reply = ws.sessions.add_message(sid, "agent", note)
        return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": None}

    note = f"{planner_note}\n{tr('已保留本地否定限制，未执行被禁止的动作；如需其它操作请进一步明确。')}".strip()
    reply = ws.sessions.add_message(sid, "agent", note)
    return {"ok": True, "mode": "negated_gate", "reply": note, "user_message_id": umsg_id, "reply_message_id": reply["message_id"], "action_binding": None}


def _offline_select_tool(
    text: str,
    *,
    session_summary: dict[str, Any],
    origin_jid: str | None,
    origin_store: JobStore | None,
    default_ch: str,
) -> tuple[str, dict[str, Any]]:
    """Deterministic Chinese rule router matching the 10 semantic tools."""
    t = text.strip()
    # 0. Single/failed job retry (never re-run completed siblings)
    if re.search(r"(?:仅|只)?(?:重试|重新运行|重跑).{0,16}(?:失败|异常|报错)|retry\s+(?:the\s+)?failed", t, re.I):
        jm = re.search(r"\b(JOB-[A-Za-z0-9]+)\b", t)
        return "retry_failed_job", ({"job_ref": jm.group(1)} if jm else {})

    # 1. Explicit intent schema matches (epoch_image, alpha_wpli, fork_kde, fork_lowpass)
    rule_intent = parse_text_to_intent(t, default_channel=default_ch)
    if rule_intent is not None:
        if rule_intent.action_id in {"fork_kde", "fork_lowpass"}:
            patch: dict[str, Any] = (
                {"erp": {"aggregator": "kde"}}
                if rule_intent.action_id == "fork_kde"
                else {"filter": dict(rule_intent.compute_params)}
            )
            return "propose_fork_patch", {"target_ref": rule_intent.target_ref, "patch": patch, "compare": True, "view_channel": rule_intent.view_params.get("channel") or default_ch}
        if rule_intent.action_id == "alpha_wpli":
            return "run_append_analysis", {
                "target_ref": rule_intent.target_ref,
                "analysis_type": "alpha_wpli",
                "channel": rule_intent.view_params.get("channel") or default_ch,
                "display_mode": rule_intent.view_params.get("display_mode") or "network",
            }
        if rule_intent.action_id == "epoch_image":
            return "open_view", {"target_ref": rule_intent.target_ref, "view_type": "epoch_image", "channel": rule_intent.view_params.get("channel") or default_ch}

    # 2. Additional fork patches (KDE, trimmed_mean, ICA n_components, baseline, bandpass, reference)
    # Detect whether user explicitly asked for a whole-cohort parameter fork vs single record
    adopted_cnt = int(session_summary.get("adopted_slot_count") or 0)
    is_cohort_fork = bool(
        adopted_cnt > 1
        and re.search(r"全队|整队|所有人|全队列|整个队列|全组|统一(?:改|调|重跑)|(?:全部|每人|每位|5\s*个人|五个人|3\s*个人|三个人).*(?:改|调|重跑)", t)
        and not re.search(r"REC-\d+|cited_\d+|sub-[A-Za-z0-9_-]+", t, re.I)
    )
    fork_scope_kw = {"scope": "cohort"} if is_cohort_fork else {}

    # Try composite multi-parameter fork first (e.g. "全队带通改为 1-30 Hz，ICA 改为 25 成分，其他不变")
    combo_patch: dict[str, Any] = {}
    if m_bp := re.search(r"(?:带通|滤波).*?(\d+(?:\.\d+)?)\s*[-~到至]\s*(\d+(?:\.\d+)?)\s*Hz", t, re.I):
        combo_patch["filter"] = {"l_freq": float(m_bp.group(1)), "h_freq": float(m_bp.group(2))}
    if m_ica := re.search(r"ICA.*?(?:改成|改为|设为|调成)\s*(0\.\d+|\d+)(?:\s*(?:个|%|％))?", t, re.I):
        raw_val = float(m_ica.group(1))
        if "%" in m_ica.group(0) or "％" in m_ica.group(0):
            n_comp: int | float = round(raw_val / 100.0, 4)
        else:
            n_comp = raw_val if raw_val < 1.0 else int(raw_val)
        combo_patch["ica"] = {"n_components": n_comp}
    if m_bl := re.search(r"基线.*?(?:改成|改为|设为|调整为)\s*(-?\d+(?:\.\d+)?)\s*[~～到至-]\s*(-?\d+(?:\.\d+)?)\s*(ms|s)?", t, re.I):
        a, b = float(m_bl.group(1)), float(m_bl.group(2))
        if (m_bl.group(3) or "ms").lower() == "ms":
            a, b = a / 1000.0, b / 1000.0
        combo_patch["epoch"] = {"baseline": [a, b]}
    if re.search(r"(?:关闭|不用|取消|禁用|不要)\s*KDE|算术平均|普通平均|改回\s*mean", t, re.I):
        combo_patch["erp"] = {"aggregator": "mean"}
    elif re.search(r"\bKDE\b|核密度", t, re.I) and re.search(r"改|换|用|切|设|开启|打开|启用|switch|change|use", t, re.I):
        combo_patch["erp"] = {"aggregator": "kde"}
    elif re.search(r"trimmed[_ ]?mean|截尾平均|删尾均值", t, re.I):
        combo_patch["erp"] = {"aggregator": "trimmed_mean"}
    if len(combo_patch) >= 2:
        return "propose_fork_patch", {"target_ref": "active", "patch": combo_patch, "compare": True, **fork_scope_kw}

    if "erp" in combo_patch:
        return "propose_fork_patch", {"target_ref": "active", "patch": {"erp": combo_patch["erp"]}, "compare": True, "view_channel": default_ch, **fork_scope_kw}
    if "ica" in combo_patch:
        return "propose_fork_patch", {"target_ref": "active", "patch": {"ica": combo_patch["ica"]}, "compare": True, **fork_scope_kw}
    if "epoch" in combo_patch:
        return "propose_fork_patch", {"target_ref": "active", "patch": {"epoch": combo_patch["epoch"]}, "compare": True, **fork_scope_kw}
    if "filter" in combo_patch:
        return "propose_fork_patch", {"target_ref": "active", "patch": {"filter": combo_patch["filter"]}, "compare": True, **fork_scope_kw}
    if m := re.search(r"(?:高通|high[- ]?pass)\s*(?:滤波)?\s*(?:改成|改为|改到|设为|调到|调至|换为|换成|to)\s*(\d+(?:\.\d+)?)\s*(?:Hz)?", t, re.I):
        cur_f = (origin_store.load_config(origin_jid) or {}).get("filter") or {} if (origin_store and origin_jid and origin_store.exists(origin_jid)) else {}
        hf = cur_f.get("h_freq", 30.0)
        return "propose_fork_patch", {"target_ref": "active", "patch": {"filter": {"l_freq": float(m.group(1)), **({"h_freq": float(hf)} if hf is not None else {})}}, "compare": True, **fork_scope_kw}
    if m := re.search(r"(?:低通|low[- ]?pass)\s*(?:滤波)?\s*(?:改成|改为|改到|设为|调到|调至|放宽到|放宽至|换为|换成|to)\s*(\d+(?:\.\d+)?)\s*(?:Hz)?", t, re.I):
        cur_f = (origin_store.load_config(origin_jid) or {}).get("filter") or {} if (origin_store and origin_jid and origin_store.exists(origin_jid)) else {}
        lf = cur_f.get("l_freq", 0.1)
        return "propose_fork_patch", {"target_ref": "active", "patch": {"filter": {"l_freq": float(lf), "h_freq": float(m.group(1))}}, "compare": True, **fork_scope_kw}
    if re.search(r"重参考.*?(?:平均|average)|平均参考", t, re.I) and origin_jid:
        return "propose_fork_patch", {"target_ref": "active", "patch": {"reference": "average"}, "compare": True, **fork_scope_kw}
    if re.search(r"重参考.*?(?:乳突|M1|M2|TP9|TP10|mastoids?)", t, re.I) and origin_jid:
        pair = ["TP9", "TP10"] if re.search(r"TP9|TP10", t, re.I) else ["M1", "M2"]
        return "propose_fork_patch", {
            "target_ref": "active",
            "patch": {"reference": "linked_mastoids", "reference_channels": pair},
            "compare": True,
            **fork_scope_kw,
        }

    # 3. Diagnose / Compare
    if re.search(r"(为什么|为何|为啥).*(停|失败|报错|卡)|失败原因|报错原因|诊断|diagnos", t, re.I):
        return "diagnose_or_compare", {"mode": "diagnose"}
    if re.search(r"(对比|比较).*(两版|两个版本|上一版|差异|结果|试次)", t, re.I) and origin_jid:
        return "diagnose_or_compare", {"mode": "compare"}

    # 4. Capabilities / Docs
    if re.search(r"能力|插件|支持哪些|有哪些工具|文档|方法学|怎么用|help|capabilit", t, re.I):
        return "list_capabilities_and_docs", {"query": t}

    # 5. Inspect session & data (including channel checks / drift / quality)
    if re.search(r"体检|质检|漂移|检查数据|看看数据|有哪些文件|通道一致|对比.*通道|通道.*差异|当前进度|待审|状态", t, re.I):
        return "inspect_session_and_data", {"scope": "summary"}

    # 6. Export deliverable
    if re.search(r"导出|export|生成.*(?:报告|曲线|ERD|ERS|张量)", t, re.I):
        et = "word"
        if re.search(r"ERD|ERS|运动想象|mi_report|MI.*报告", t, re.I):
            et = "mi_report"
        elif re.search(r"研究报告|汇总.*报告|双任务.*报告|study_report|全套.*报告", t, re.I):
            et = "study_report"
        elif re.search(r"干净.*fif|clean.*raw|净波|clean_raw", t, re.I):
            et = "clean_raw"
        elif re.search(r"张量|tensor|\.npy|GroupKFold", t, re.I):
            et = "tensor"
        elif re.search(r"mne|脚本|复现脚本", t, re.I):
            et = "mne"
        elif re.search(r"图包|svg|矢量|图", t, re.I):
            et = "plot"
        elif re.search(r"统计表|csv|指标表", t, re.I):
            et = "stats"
        return "export_deliverable", {"export_type": et}

    # 7. Review submission proposal (explicit verbal authorization) vs opening review
    if re.search(r"(按推荐|确认|通过|同意|批准|签署|签发).*(剔除|ICA|IC|分段|统计|报告|继续|入场|事件|通道|复核)|(剔除)\s*IC\s*\d+", t, re.I):
        ics = [int(x) for x in re.findall(r"IC\s*(\d+)", t, re.I)]
        gate = "review_ica" if (ics or re.search(r"ICA|成分|剔除", t, re.I)) else (
            "review_intake" if re.search(r"入场|事件|通道", t, re.I) else (
            "stats_decisions" if re.search(r"统计|规格", t) else (
                "review_epochs" if re.search(r"分段|试次", t) else (
                    "report_final" if re.search(r"报告", t) else ""
                )
            )
        )
        )
        args: dict[str, Any] = {"decision": "modify" if ics else "accept", "note": "chat_authorized"}
        if gate:
            args["gate"] = gate
        if ics:
            args["remove"] = ics
        return "submit_review_proposal", args

    if re.search(r"打开.*复核|去复核|复核ICA|复核分段|复核事件|复核统计|核对事件", t, re.I):
        gate = "review_ica" if re.search(r"ICA|成分", t, re.I) else (
            "review_intake" if re.search(r"事件|入场|通道", t) else (
                "stats_decisions" if re.search(r"统计|方案", t) else "review_epochs"
            )
        )
        return "open_or_guide_review", {"gate": gate}

    # 8. Append analysis on existing epochs (TFR, PSD, MI, N170/3-group contrast, Alpha wPLI)
    has_epochs = bool(origin_store and origin_jid and origin_store.exists(origin_jid) and origin_store.active_id(origin_jid, "epochs"))
    if has_epochs and re.search(r"追加|补算|N170|三组对比|差异波|对比|contrast|wPLI|时频|TFR|PSD|功率谱|频谱|互信息|\bMI\b", t, re.I) and not re.search(r"预处理|滑窗|从头|导入|两版|上一版|刚才那版", t):
        ch_m = re.search(r"\b(Fp1|Fp2|Fz|Cz|Pz|Oz|C3|C4|P3|P4|P7|P8|O1|O2)\b", t, re.I)
        ch = ch_m.group(1) if ch_m else default_ch
        if re.search(r"wPLI", t, re.I):
            return "run_append_analysis", {"analysis_type": "alpha_wpli", "channel": ch, "display_mode": "matrix" if re.search(r"矩阵|matrix", t, re.I) else "network"}
        if re.search(r"时频|TFR", t, re.I):
            return "run_append_analysis", {"analysis_type": "tfr", "channel": ch}
        if re.search(r"PSD|功率谱|频谱", t, re.I):
            return "run_append_analysis", {"analysis_type": "psd", "channel": ch}
        if re.search(r"互信息|\bMI\b", t, re.I):
            return "run_append_analysis", {"analysis_type": "mi", "channel": ch}
        contrast_args: dict[str, Any] = {"analysis_type": "contrast", "channel": ch}
        if win_m := re.search(r"(\d+(?:\.\d+)?)\s*[-~～到至]\s*(\d+(?:\.\d+)?)\s*(?:ms|毫秒)", t, re.I):
            contrast_args["window_ms"] = [float(win_m.group(1)), float(win_m.group(2))]
        if pair_m := re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s*(?:对比|减|-|vs\.?)\s*([A-Za-z][A-Za-z0-9_-]*)", t, re.I):
            contrast_args["conditions"] = [pair_m.group(1), pair_m.group(2)]
        return "run_append_analysis", contrast_args

    # 9. View only (continuous raw, heatmap, topomap, ERP)
    if re.search(r"只看|查看|看看|显示|先看", t) and not re.search(r"预处理|开始|执行|流水线|归类|分段|滑窗|PSD", t):
        ch_m = re.search(r"\b(Fp1|Fp2|Fz|Cz|Pz|Oz|C3|C4|P3|P4|P7|P8|O1|O2)\b", t, re.I)
        ch = ch_m.group(1) if ch_m else default_ch
        if re.search(r"热图|heatmap", t, re.I):
            return "open_view", {"view_type": "epoch_image", "channel": ch}
        if re.search(r"地形图|topomap", t, re.I):
            return "open_view", {"view_type": "topomap", "channel": ch}
        if re.search(r"连续波|raw", t, re.I):
            return "open_view", {"view_type": "continuous", "channel": ch}
        return "open_view", {"view_type": "erp", "channel": ch}

    # 10. Start pipeline (resting-state 0-event + PSD, skip preprocess, or full ERP/preprocess)
    if re.search(r"静息|resting|0\s*事件|零事件|滑窗", t, re.I):
        win_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|秒)\s*滑窗|滑窗\s*(\d+(?:\.\d+)?)\s*(?:s|秒)", t, re.I)
        win_len = float(win_m.group(1) or win_m.group(2)) if win_m else 2.0
        feats = ["spectral"] if re.search(r"PSD|功率谱|频谱|特征", t, re.I) else ["spectral"]
        return "start_pipeline", {"mode": "resting", "win_len_s": win_len, "overlap": 0.5, "features": feats}

    if re.search(r"跳过预处理|半成品|已(?:经)?(?:滤过?波|预处理|ICA)", t, re.I):
        hp = re.search(r"(?:已|做了|存在)?\s*(\d+(?:\.\d+)?)\s*Hz\s*(?:低通|lowpass)", t, re.I)
        flt = {"l_freq": 0.1, "h_freq": float(hp.group(1))} if hp else {}
        return "start_pipeline", {"mode": "skip_preprocess", "filter": flt}

    if re.search(r"预处理|事件归类|分段|ERP|P300|N170|跑一遍|执行|开始分析|处理|导入", t, re.I):
        conds = _extract_conditions_hint(t)
        prof = "p300_default" if re.search(r"p300|oddball", t, re.I) else "erp_default"
        return "start_pipeline", {"mode": "erp", "profile": prof, "conditions": conds}

    return "inspect_session_and_data", {"scope": "summary"}


def _execute_inspect(workspace, session_id: str, origin_store: JobStore | None, origin_jid: str | None) -> str:
    summary = workspace.session_summary(session_id)
    inspections = workspace.inspect_session_input(session_id)
    lines: list[str] = []
    if inspections:
        lines.append(tr("已挂载 {n} 份输入记录：", n=len(inspections)))
        for idx, item in enumerate(inspections[:8], 1):
            meta = item.get("metadata") or {}
            qc = meta.get("signal_quality") or {}
            lines.append(
                f"- #{idx} {Path(item['path']).name} · {item.get('object_type')} · {meta.get('sfreq', '?')} Hz · {meta.get('n_eeg_channels', meta.get('n_channels', '?'))} ch · QC={qc.get('status', 'ok')}"
            )
    else:
        lines.append(tr("当前会话尚未挂载数据文件。"))
    companions = summary.get("isolated_companions") or []
    if companions:
        lines.append(tr("已隔离伴生/纯事件文件：{n} 份", n=len(companions)))
    drift = summary.get("cohort_schema_drift") or {}
    if drift.get("detected"):
        lines.append(drift["message"])
    for alert in summary.get("quality_alerts") or []:
        for iss in alert.get("issues") or []:
            lines.append(iss["message"])
    if origin_store and origin_jid and origin_store.exists(origin_jid):
        snap = origin_store.snapshot(origin_jid)
        job = snap.get("job") or {}
        pending = [r["gate"] for r in snap.get("reviews", []) if r.get("decision") == "pending"]
        lines.append(
            tr("当前执行 {jid}：状态 {state}（步骤 {done}/{total}）",
               jid=origin_jid, state=_state_label(job.get("state") or "created"),
               done=len(job.get("completed_steps") or []),
               total=len((snap.get("plan") or {}).get("steps") or []))
        )
        if pending:
            lines.append(tr("待人工审签闸门：{gates}", gates="、".join(pending)))
        if job.get("error"):
            lines.append(tr("异常说明：{err}", err=localized_job_error(job)))
    return "\n".join(lines)


def _execute_diagnose_or_compare(workspace, session_id: str, args: dict[str, Any], origin_store: JobStore | None, origin_jid: str | None) -> tuple[str, dict[str, Any] | None]:
    mode = args.get("mode") or "diagnose"
    store = origin_store or workspace.store
    sess = workspace.sessions.get(session_id)
    run_ids = [r["job_id"] for r in sess.get("runs") or [] if r.get("job_id") and workspace.store.exists(r["job_id"])]
    if mode == "compare" or (args.get("other_ref") and len(run_ids) >= 2):
        if len(run_ids) < 2 and not (origin_jid and store.exists(origin_jid)):
            return tr("当前对话少于两个可对比的执行版本，请先派生或运行对照版本。"), None
        a_id = run_ids[-2] if len(run_ids) >= 2 else origin_jid
        b_id = run_ids[-1] if len(run_ids) >= 2 else origin_jid
        if a_id == b_id:
            return tr("当前仅有一个执行版本，暂无参数差异对比；先通过派生生成新版本即可对比。"), None
        from ..application.derive import compare_runs
        cmp = compare_runs(workspace.store, a_id, b_id)
        return json.dumps(cmp, ensure_ascii=False, indent=2), cmp
    if not origin_jid or not store.exists(origin_jid):
        return _execute_inspect(workspace, session_id, origin_store, origin_jid), None
    snap = store.snapshot(origin_jid)
    job = snap.get("job") or {}
    pending = [r["gate"] for r in snap.get("reviews", []) if r.get("decision") == "pending"]
    reason = localized_job_error(job) or (
        tr("当前停在待人工复核闸门：{gates}", gates="、".join(pending)) if pending else tr("当前状态：{state}", state=_state_label(job.get("state") or ""))
    )
    return f"{origin_jid} · {reason}", None


def _execute_capabilities_and_docs(args: dict[str, Any], redacted_ctx: dict[str, Any]) -> str:
    caps = redacted_ctx.get("capabilities") or project_capabilities(redacted_ctx)
    avail = [f"- {c['plugin_id']} ({c['action_class']}): " + (tr("可用") if c.get("available", True) else tr("暂不可用({r})", r=c.get("reason_code"))) for c in caps]
    docs = search_eeh_docs(str(args.get("query") or "ICA ERP"), limit=2)
    doc_lines = [f"【{title}】\n{snippet[:320]}" for _, title, snippet in docs]
    return "\n".join([tr("当前可用能力："), *avail, *(["", tr("相关文档摘录："), *doc_lines] if doc_lines else [])])


def _execute_start_pipeline(
    workspace,
    session_id: str,
    text: str,
    trigger_message_id: str,
    args: dict[str, Any],
    origin_store: JobStore | None,
    origin_jid: str | None,
) -> dict[str, Any]:
    mode = str(args.get("mode") or "erp")
    sess = workspace.sessions.get(session_id)
    draft = sess.get("draft") or {}
    if args.get("template") == "motor-1":
        if not draft.get("study_spec"):
            raise ValueError("confirm_task_event_map_before_template")
        filename = Path(__file__).parents[1] / "config" / "presets" / "study_template_motor.json"
        template = json.loads(filename.read_text(encoding="utf8"))
        args = {**template["parameters"], **args, "template_version": template["template_version"]}
    selected_input = draft.get("input") or ""
    inspections = workspace.inspect_session_input(session_id)
    runnable = [i for i in inspections if i.get("status") == "readable" and i.get("object_type") in {"raw", "epochs"}]

    if not selected_input and not (origin_jid and origin_store and origin_store.exists(origin_jid)):
        return {
            "ok": False,
            "mode": "clarify",
            "reply": tr("当前会话尚未选择数据文件或目录，请先拖入脑电记录后我再启动流程。"),
        }

    # Check if 0-event continuous raw without explicit resting request
    if mode == "erp" and runnable and all((i.get("metadata") or {}).get("n_annotations", 0) == 0 for i in runnable):
        raw_ev_zero = True
        for i in runnable:
            chs = (i.get("metadata") or {}).get("channel_types") or {}
            if chs.get("stim", 0) > 0:
                raw_ev_zero = False
        if raw_ev_zero and not args.get("conditions") and not re.search(r"事件|归类|P300|ERP", text, re.I):
            mode = "resting"

    if mode == "resting":
        target_items = [i for i in runnable if i.get("object_type") == "raw"] or ([None] if not runnable else [])
        if not target_items:
            return {"ok": False, "mode": "clarify", "reply": tr("静息态滑窗需要连续 Raw 记录，请先挂载连续脑电文件。")}
        win_len = float(args.get("win_len_s") or 2.0)
        overlap = float(args.get("overlap") if args.get("overlap") is not None else 0.5)
        feats = list(args.get("features") or ["spectral"])
        runs = []
        for item in target_items:
            steps = [
                PlanStep("step1", "discover_records"),
                PlanStep("step2", "inspect_events"),
                PlanStep("step3", "preprocess"),
                PlanStep("step4", "ica_review", gate="review_ica"),
                PlanStep("step5", "apply_ica"),
                PlanStep("step6", "build_resting_epochs"),
                PlanStep("step7", "paradigm_features"),
            ]
            plan = Plan(
                job_id=new_id("JOB"),
                raw_request=text,
                intent="resting_psd",
                source="nl",
                input_root=item["path"] if item else selected_input,
                profile_id="erp_default",
                steps=steps,
                requires_review=["review_ica"],
                parsed={"intent": "resting_psd", "features": feats, "continuous_windows": True, "session_id": session_id},
            )
            cfg = workspace.runner._build_config(plan)
            cfg["resting"] = {"win_len_s": win_len, "overlap": overlap, "reject_by_annotation": True}
            if args.get("filter"):
                cfg["filter"] = {**(cfg.get("filter") or {}), **args["filter"]}
            if args.get("calibration"):
                cfg["calibration"] = dict(args["calibration"])
            workspace.store.create_job(plan)
            workspace.store.save_config(plan.job_id, cfg)
            run = {"job_id": plan.job_id, "request": text, "input_root": plan.input_root, "inspection": item, "created_at": now_iso()}
            workspace.sessions.link_run(session_id, run, trigger_message_id)
            runs.append(run)
        reply = tr("已创建 {n} 条静息态滑窗分段（{win} s 窗，重叠 {ov}）+ 频谱（PSD）分析任务；将在 ICA 复核闸门暂停等您确认。",
                   n=len(runs), win=f"{win_len:g}", ov=f"{overlap:.0%}")
        return {"ok": True, "mode": "pipeline_started", "runs": runs, "reply": reply}

    if mode == "skip_preprocess":
        # Partial resume from epochs OR pre-filtered/pre-ICA raw without re-running preprocess/ICA
        target_item = runnable[0] if runnable else None
        if target_item and target_item.get("object_type") == "epochs":
            steps = [PlanStep("step1", "compute_erp"), PlanStep("step2", "compute_metrics"), PlanStep("step3", "run_stats", gate="stats_decisions")]
            plan = Plan(
                job_id=new_id("JOB"),
                raw_request=text,
                intent="continue_epochs",
                source="nl",
                input_root=target_item["path"],
                steps=steps,
                requires_review=["stats_decisions"],
                parsed={"intent": "continue_epochs", "object_type": "epochs", "session_id": session_id},
            )
            workspace.store.create_job(plan)
            workspace.runner._build_config(plan)
            run = {"job_id": plan.job_id, "request": text, "input_root": plan.input_root, "inspection": target_item, "created_at": now_iso()}
            workspace.sessions.link_run(session_id, run, trigger_message_id)
            return {"ok": True, "mode": "pipeline_started", "runs": [run], "reply": tr("已跳过预处理与 ICA，直接从已分段 Epochs 接续生成 ERP、指标与统计规格。")}

        # Pre-filtered continuous raw: skip filter/preprocess/ICA and go straight to epochs/ERP while locking upstream filter limit!
        in_path = (target_item["path"] if target_item else selected_input)
        filt = dict(args.get("filter") or {})
        sfreq = float(((target_item or {}).get("metadata") or {}).get("sfreq") or 250.0)
        steps = [
            PlanStep("step1", "discover_records"),
            PlanStep("step2", "inspect_events"),
            PlanStep("step3", "build_epochs"),
            PlanStep("step4", "compute_erp"),
            PlanStep("step5", "compute_metrics"),
        ]
        plan = Plan(
            job_id=new_id("JOB"),
            raw_request=text,
            intent="resume_prefiltered",
            source="nl",
            input_root=in_path,
            steps=steps,
            requires_review=[],
            parsed={"intent": "resume_prefiltered", "prefiltered": True, "session_id": session_id},
        )
        workspace.store.create_job(plan)
        cfg = workspace.runner._build_config(plan)
        if filt:
            cfg["filter"] = filt
        workspace.store.save_config(plan.job_id, cfg)
        workspace.store.save_input_manifest(
            plan.job_id,
            {"records": [{"path": in_path, "name": Path(in_path).name, "sfreq": sfreq, **({"pre_filtered_h_freq": filt["h_freq"]} if filt.get("h_freq") is not None else {})}]},
        )
        run = {"job_id": plan.job_id, "request": text, "input_root": in_path, "inspection": target_item, "created_at": now_iso()}
        workspace.sessions.link_run(session_id, run, trigger_message_id)
        return {"ok": True, "mode": "pipeline_started", "runs": [run], "reply": tr("已跳过滤波预处理与 ICA，直接从当前半成品接续分段与 ERP 计算。")}

    # Standard / ERP pipeline via WorkspaceService.create_executions
    from ..application.wizard import format_human_plan_summary, infer_subject_and_task
    declared = (sess.get("draft") or {}).get("study_spec")
    task_bindings = {}
    excluded_records: list[dict[str, Any]] = list((sess.get("draft") or {}).get("excluded_records") or [])
    excluded_paths: set[str] = set()
    if declared:
        from ..core.study import StudyStore
        study = StudyStore(workspace.store).load(declared)
        for subject in study["payload"]["subjects"]:
            for entry in subject["tasks"]:
                task_bindings[entry["record"]] = (subject["id"], entry)
        excluded_records = list(study["payload"].get("excluded_records") or excluded_records)
        excluded_handles = {str(e.get("record") or "") for e in excluded_records}
        for index, item in enumerate(inspections, 1):
            rec_handle = f"REC-{index}"
            if rec_handle in excluded_handles or (task_bindings and item["object_type"] == "raw" and item["status"] == "readable" and rec_handle not in task_bindings):
                excluded_paths.add(item["path"])
        pins = study["payload"].get("record_bindings")
        if pins:
            from ..application.protocols import binding
            current = {f"REC-{index}": binding(item["path"]) for index, item in enumerate(inspections, 1)
                       if item["object_type"] == "raw" and item["status"] == "readable"}
            if current != pins:
                raise ValueError("study_mount_changed")
    requested = set(args.get("review_gates", []))
    if requested - {"review_intake", "review_ica", "review_epochs", "stats_decisions", "report_final"}:
        raise ValueError("unsupported_review_gate")
    if "stats_decisions" in requested and not args.get("study_report") and not draft.get("config"):
        raise ValueError("statistics_protocol_required")
    created = workspace.create_executions(
        session_id,
        text,
        guided=True,
        send_model=False,
        trigger_message_id=trigger_message_id,
        deduplicate=True,
        exclude_paths=excluded_paths or None,
    )
    runs = created.get("runs") or []
    issues = created.get("issues") or []
    warnings = created.get("warnings") or []
    for run in runs:
        jid = run["job_id"]
        cfg = workspace.store.load_config(jid) or {}
        cfg.update({key:args[key] for key in ("filter", "notch", "resample", "reference", "epoch", "exclude_from_eeg", "drop_channels", "review_gates", "epoch_branches", "calibration", "metric_windows", "template_version") if key in args})
        cfg["template_version"] = args.get("template_version") or "interactive-1"
        cfg["epoch_qc_uv"] = args.get("epoch_qc_uv", 100.0)
        cfg["event_id"] = {}
        intake = cfg.setdefault("intake", {})
        if args.get("conditions"):
            intake["conditions"] = args["conditions"]
        matched_binding = False
        for index, item in enumerate(inspections, 1):
            if item["path"] == run["input_root"] and f"REC-{index}" in task_bindings:
                subject, entry = task_bindings[f"REC-{index}"]
                cfg.update(identity={"subject_id":subject}, task=entry["task"])
                intake["conditions"] = entry["event_map"]
                cfg["response_code_audit"] = {k:entry[k] for k in ("response_codes", "ignored_codes") if k in entry}
                matched_binding = True
                break
        if not matched_binding and not (cfg.get("identity") or {}).get("subject_id"):
            inf_subj, inf_task = infer_subject_and_task(run.get("input_root") or "")
            if inf_subj:
                cfg.setdefault("identity", {})["subject_id"] = inf_subj
            if inf_task and not cfg.get("task"):
                cfg["task"] = inf_task
        if args.get("study_report"):
            protocol = args["study_report"]
            cfg["study_report"] = protocol.get("tasks", {}).get(cfg.get("task"), protocol)
            cfg["metric_windows"] = cfg["study_report"]["windows"]
            plan = workspace.store.load_plan(jid)
            plan.steps = [step for step in plan.steps if step.name not in {"inference_pending", "run_stats", "generate_report"}]
            metrics = next((step for step in plan.steps if step.name == "compute_metrics"), None)
            if metrics is None:
                metrics = PlanStep("study_statistics", "compute_metrics")
                plan.steps.append(metrics)
            metrics.gate = "stats_decisions"
            plan.requires_review = [step.gate for step in plan.steps if step.gate]
            plan.plan_hash = ""
            plan.plan_hash = object_hash(plan.to_dict())
            cfg["plan_hash"] = plan.plan_hash
            workspace.store.save_plan(plan)
        if requested:
            plan = workspace.store.load_plan(jid)
            if "report_final" in requested and not args.get("study_report") and "report_final" not in plan.gates:
                plan.steps.append(PlanStep("final_report", "generate_report", gate="report_final"))
            if "review_epochs" in requested and "review_epochs" not in plan.gates:
                step = next((step for step in plan.steps if step.name == "build_epochs"), None)
                if step is not None and not step.gate:
                    step.gate = "review_epochs"
            if "stats_decisions" in requested and "stats_decisions" not in plan.gates:
                plan.steps.append(PlanStep("statistics", "run_stats", gate="stats_decisions"))
            plan.requires_review = plan.gates
            plan.plan_hash = ""
            plan.plan_hash = object_hash(plan.to_dict())
            cfg["plan_hash"] = plan.plan_hash
            workspace.store.save_plan(plan)
        cfg["require_event_semantics"] = True
        workspace.store.save_config(jid, cfg)
    if not runs:
        return {"ok": False, "mode": "clarify", "issues": issues, "warnings": warnings, "reply": "\n".join(issues or [tr("没有可创建的执行任务，请检查输入数据。")])}
    msg, plan_card = format_human_plan_summary(
        workspace.store,
        runs,
        excluded_records=excluded_records,
        inspections=inspections,
    )
    if warnings:
        msg += "\n" + "\n".join(warnings)
    return {"ok": True, "mode": "pipeline_started", "runs": runs, "warnings": warnings, "plan_summary_card": plan_card, "reply": msg}


def _execute_composed_plan(
    workspace,
    session_id: str,
    text: str,
    trigger_message_id: str,
    raw_args: dict[str, Any],
    origin_store: JobStore | None,
    origin_jid: str | None,
    *,
    skip_compile: bool = False,
) -> dict[str, Any]:
    """Execute a dynamically composed AnalysisPlanSpec with ONLY requested operators & deliverables."""
    from ..application.plan_composer import apply_composed_plan_to_job, normalize_plan_spec
    from ..application.wizard import format_human_plan_summary, infer_subject_and_task
    from ..core.study import StudyStore

    spec = normalize_plan_spec(raw_args, text=text)
    sess = workspace.sessions.get(session_id)
    draft = sess.get("draft") or {}
    inspections = workspace.inspect_session_input(session_id)

    # Compile study spec if multi-task subjects or excluded_records were supplied
    if spec.get("subjects") and not skip_compile:
        compiled = dispatch_study_command(
            workspace,
            session_id,
            "compile.study",
            {"subjects": spec["subjects"], "excluded_records": spec.get("excluded_records") or []},
            trigger_message_id + ":compose_study",
        )
        if compiled.get("mode") != "study_spec":
            return compiled
        sess = workspace.sessions.get(session_id)
        draft = sess.get("draft") or {}

    # Persist requested deliverables & goal on session draft for post-completion cohort summary
    workspace.sessions.update_draft(
        session_id,
        analysis_goal=spec["analysis_goal"],
        downstream_analyses=spec["downstream_analyses"],
        requested_deliverables=spec["deliverables"],
        plot_options=spec.get("plot_options", {}),
        tensor_options=spec.get("tensor_options", {}),
    )

    task_bindings: dict[str, tuple[str, dict[str, Any]]] = {}
    excluded_records: list[dict[str, Any]] = list(spec.get("excluded_records") or draft.get("excluded_records") or [])
    excluded_paths: set[str] = set()
    declared_spec_id = draft.get("study_spec")
    if declared_spec_id:
        study = StudyStore(workspace.store).load(declared_spec_id)
        for subject in study["payload"]["subjects"]:
            for entry in subject["tasks"]:
                task_bindings[entry["record"]] = (subject["id"], entry)
        excluded_records = list(study["payload"].get("excluded_records") or excluded_records)

    excluded_handles = {str(e.get("record") or "") for e in excluded_records}
    pending = draft.get('runtime_state', {}).get('proposed_plan') or {}
    selected = set(pending.get('selected_records', [])) if pending.get('message_id') == trigger_message_id else set()
    records = draft.get('handle_map', {}).get('REC', {})
    if selected and not selected <= {records.get(item['path']) for item in inspections}:
        raise ValueError('study_mount_changed')
    for idx, item in enumerate(inspections, 1):
        rec_handle = f"REC-{idx}"
        handle = records.get(item['path'])
        if selected and handle not in selected:
            excluded_paths.add(item['path'])
            continue
        if selected and handle in pending.get('bindings', {}):
            from ..application.protocols import binding
            expected = pending['bindings'][handle]
            if binding(item['path']) != expected or (declared_spec_id and
                    study['payload'].get('record_bindings', {}).get(rec_handle, expected) != expected):
                raise ValueError('study_input_changed')
        if rec_handle in excluded_handles or (
            task_bindings and item["object_type"] == "raw" and item["status"] == "readable" and rec_handle not in task_bindings
        ):
            excluded_paths.add(item["path"])

    created = workspace.create_executions(
        session_id,
        text,
        guided=True,
        send_model=False,
        trigger_message_id=trigger_message_id,
        deduplicate=True,
        exclude_paths=excluded_paths or None,
    )
    runs = created.get("runs") or []
    issues = created.get("issues") or []
    warnings = created.get("warnings") or []
    if not runs:
        return {
            "ok": False,
            "mode": "clarify",
            "issues": issues,
            "warnings": warnings,
            "reply": "\n".join(issues or [tr("没有可创建的执行任务，请检查输入数据。")]),
        }

    for run in runs:
        jid = run["job_id"]
        plan = workspace.store.load_plan(jid)
        cfg = workspace.store.load_config(jid) or {}
        # Resolve per-record subject & task binding before applying composed plan
        matched_binding = False
        for idx, item in enumerate(inspections, 1):
            if item["path"] == run["input_root"] and f"REC-{idx}" in task_bindings:
                subject, entry = task_bindings[f"REC-{idx}"]
                cfg.update(identity={"subject_id": subject}, task=entry["task"])
                cfg.setdefault("intake", {})["conditions"] = entry["event_map"]
                cfg["response_code_audit"] = {k: entry[k] for k in ("response_codes", "ignored_codes") if k in entry}
                matched_binding = True
                break
        if not matched_binding and not (cfg.get("identity") or {}).get("subject_id"):
            inf_subj, inf_task = infer_subject_and_task(run.get("input_root") or "")
            if inf_subj:
                cfg.setdefault("identity", {})["subject_id"] = inf_subj
            if inf_task and not cfg.get("task"):
                cfg["task"] = inf_task
        if spec.get("study_report"):
            cfg["cohort_stats_session"] = session_id
        plan, cfg = apply_composed_plan_to_job(plan, cfg, spec)
        workspace.store.save_plan(plan)
        workspace.store.save_config(jid, cfg)

    msg, plan_card = format_human_plan_summary(
        workspace.store,
        runs,
        excluded_records=excluded_records,
        inspections=inspections,
    )
    deliv_labels = {
        "mi_erd_ers_figures": tr("个人与群体 ERD/ERS 图"),
        "erp_figures": tr("ERP 条件与差异波图"),
        "clean_raw": tr("每人一份干净 .fif"),
        "tensor": tr("队列张量 (X, y, subjects)"),
        "stats_table": tr("统计长表与组汇总"),
        "word_report": tr("Word 研究报告"),
        "psd_figures": tr("功率谱图"),
        "tfr_figures": tr("时频功率与相位锁定图"),
        "connectivity_figures": tr("功能连接矩阵图"),
        "feature_table_csv": tr("特征长表 CSV"),
        "mne_script": tr("MNE 复现脚本"),
    }
    if spec.get("deliverables"):
        d_txt = "、".join(deliv_labels.get(d, d) for d in spec["deliverables"])
        msg += "\n" + tr("计划交付物：{items}（未请求项不会生成）。", items=d_txt)
        plan_card["deliverables"] = [deliv_labels.get(d, d) for d in spec["deliverables"]]
    if spec.get("notes"):
        cleaned_notes = _clean_user_facing_text(spec["notes"], inspections=inspections)
        if cleaned_notes:
            msg += "\n" + cleaned_notes
    if warnings:
        clean_warns = [_clean_user_facing_text(w, inspections=inspections) for w in warnings]
        msg += "\n" + "\n".join(w for w in clean_warns if w)
    return {
        "ok": True,
        "mode": "pipeline_started",
        "runs": runs,
        "warnings": warnings,
        "plan_summary_card": plan_card,
        "reply": msg,
    }


def _normalize_fork_patch(raw_patch: dict[str, Any] | None, cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize flat or shorthand LLM patch dicts into canonical nested EEH config patches."""
    if not isinstance(raw_patch, dict):
        return {}
    patch: dict[str, Any] = {}
    cur_filt = cfg.get("filter") or {}

    def _norm_agg(val: Any) -> str:
        low = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
        if low in {"kde", "kernel_density", "kernel_density_estimation"}:
            return "kde"
        if low in {"trimmed_mean", "trim_mean", "trimmed"}:
            return "trimmed_mean"
        if low in {"mean", "average", "avg"}:
            return "mean"
        return low

    for k, v in raw_patch.items():
        lk = str(k).strip().lower()
        if lk == "erp" and isinstance(v, dict):
            erp_d = dict(v)
            if "aggregator" in erp_d:
                erp_d["aggregator"] = _norm_agg(erp_d["aggregator"])
            elif "method" in erp_d:
                erp_d["aggregator"] = _norm_agg(erp_d.pop("method"))
            elif "aggregation" in erp_d:
                erp_d["aggregator"] = _norm_agg(erp_d.pop("aggregation"))
            patch.setdefault("erp", {}).update(erp_d)
        elif lk in {"aggregator", "evoked_aggregator", "erp_aggregator", "trial_aggregator", "aggregation", "aggregation_method", "erp.aggregator"}:
            patch.setdefault("erp", {})["aggregator"] = _norm_agg(v)
        elif lk == "filter" and isinstance(v, dict):
            f_d: dict[str, Any] = {}
            for fk, fv in v.items():
                lfk = str(fk).strip().lower()
                if lfk in {"l_freq", "highpass", "high_pass", "low_cut", "hp"}:
                    f_d["l_freq"] = float(fv)
                elif lfk in {"h_freq", "lowpass", "low_pass", "high_cut", "lp"}:
                    f_d["h_freq"] = float(fv)
                else:
                    f_d[fk] = fv
            patch.setdefault("filter", {}).update(f_d)
        elif lk in {"bandpass", "band_pass"} and isinstance(v, (list, tuple)) and len(v) == 2:
            patch.setdefault("filter", {}).update({"l_freq": float(v[0]), "h_freq": float(v[1])})
        elif lk in {"l_freq", "highpass", "high_pass", "filter.l_freq"}:
            patch.setdefault("filter", {})["l_freq"] = float(v)
        elif lk in {"h_freq", "lowpass", "low_pass", "filter.h_freq"}:
            patch.setdefault("filter", {})["h_freq"] = float(v)
        elif lk == "ica" and isinstance(v, dict):
            patch.setdefault("ica", {}).update(v)
        elif lk in {"n_components", "ica_n_components", "ica.n_components"}:
            patch.setdefault("ica", {})["n_components"] = v
        elif lk == "epoch" and isinstance(v, dict):
            patch.setdefault("epoch", {}).update(v)
        elif lk in {"baseline", "epoch.baseline"}:
            patch.setdefault("epoch", {})["baseline"] = v
        elif lk in {"review_gates", "run_ica", "deliverables", "downstream_analyses", "operation", "compare", "target_ref", "reprocess", "rerun"}:
            continue
        else:
            patch[k] = v

    if isinstance(patch.get("filter"), dict):
        if "l_freq" not in patch["filter"] and cur_filt.get("l_freq") is not None:
            patch["filter"]["l_freq"] = float(cur_filt["l_freq"])
        if "h_freq" not in patch["filter"] and cur_filt.get("h_freq") is not None:
            patch["filter"]["h_freq"] = float(cur_filt["h_freq"])
    # Drop keys whose value already equals current cfg so multi-field LLM echoes don't cause false patch rejections
    for k in list(patch.keys()):
        if k in cfg and patch[k] == cfg[k] and len(patch) > 1:
            patch.pop(k, None)
    return patch


def _execute_propose_fork(
    ws,
    store: JobStore,
    sid: str,
    umsg_id: str,
    text: str,
    args: dict[str, Any],
    *,
    origin_store: JobStore,
    origin_jid: str | None,
    golden_store,
    alias_map: dict[str, dict],
    redacted_hint: dict[str, Any],
    default_ch: str,
    constraints: dict[str, Any],
    planner_note: str,
) -> dict[str, Any]:
    tref = str(args.get("target_ref") or "active")
    if tref not in alias_map and origin_jid:
        tref = "active"
    target_meta = alias_map.get(tref) or {}
    eff_jid = str(target_meta.get("job_id") or origin_jid or "")
    eff_store = resolve_store_for_spec(target_meta, origin_store, golden_store) if target_meta else origin_store
    if not eff_jid or not eff_store.exists(eff_jid):
        raise IntentError("invalid_target_ref", tr("请先选定有效的执行记录后再修改参数"))

    cfg = eff_store.load_config(eff_jid) or {}
    patch = _normalize_fork_patch(args.get("patch"), cfg)
    if not patch:
        inferred = parse_text_to_intent(text, default_channel=default_ch)
        if inferred and inferred.action_id == "fork_kde":
            patch = {"erp": {"aggregator": "kde"}}
        elif inferred and inferred.action_id == "fork_lowpass" and inferred.compute_params:
            patch = _normalize_fork_patch({"filter": inferred.compute_params}, cfg)
    # Validate filter bounds & irreversible upstream lowpass
    if isinstance(patch.get("filter"), dict):
        chain = resolve_parent_lineage(eff_store, eff_jid, workspace_store=store, golden_store=golden_store)
        lin = _find_lineage_filter_state(chain, golden_store)
        cur_filt = cfg.get("filter") or {}
        fpatch = patch["filter"]
        l_freq = float(fpatch.get("l_freq") if fpatch.get("l_freq") is not None else cur_filt.get("l_freq", 0.1))
        h_freq = fpatch.get("h_freq") if fpatch.get("h_freq") is not None else cur_filt.get("h_freq")
        sfreq = float(lin["sfreq"] or 256.0)
        if h_freq is not None:
            h_freq = float(h_freq)
            if not (0.0 <= l_freq < h_freq < sfreq / 2.0):
                raise IntentError("invalid_filter_range", tr("带通须满足 0 ≤ 下限 < 上限 < 实际采样率的一半（当前 {sfreq} Hz）", sfreq=f"{sfreq:g}"))
            src_lp = lin.get("source_lowpass_hz")
            if src_lp is not None and h_freq > float(src_lp) + 1e-3 and not lin["has_high_bw_raw"]:
                raise IntentError(
                    "missing_high_bandwidth_raw",
                    tr("当前链路已存在 {prev} Hz 低通且无更宽带原始连续记录，无法恢复到 {target} Hz。", prev=f"{float(src_lp):g}", target=f"{h_freq:g}"),
                )
            if cur_filt.get("h_freq") is not None and h_freq > float(cur_filt["h_freq"]) and not lin["has_high_bw_raw"]:
                raise IntentError(
                    "missing_high_bandwidth_raw",
                    tr("当前链路已存在 {prev} Hz 低通且无更宽带原始连续记录，无法恢复到 {target} Hz。", prev=f"{float(cur_filt['h_freq']):g}", target=f"{h_freq:g}"),
                )
            patch["filter"] = {"l_freq": l_freq, "h_freq": h_freq}
        other_keys = {k: v for k, v in patch.items() if k != "filter"}
        if other_keys:
            validate_record_patch(eff_store, eff_jid, cfg, other_keys)
    else:
        validate_record_patch(eff_store, eff_jid, cfg, patch)

    new_cfg = deep_merge(cfg, patch)
    changes = diff_dicts(cfg, new_cfg)
    if not changes:
        raise IntentError("no_op_patch", tr("所选参数与当前版本一致，无需派生新版本"))

    from ..application.cohort_state import get_adopted_job_ids

    adopted_runs = get_adopted_job_ids(ws, sid)
    req_scope = str(args.get("scope") or "").strip().lower()
    is_cohort_scope = bool(
        len(adopted_runs) > 1
        and (
            req_scope == "cohort"
            or (
                req_scope != "single"
                and re.search(r"全队|整队|所有人|全队列|整个队列|全组|统一(?:改|调|重跑)", text)
                and not re.search(r"REC-\d+|cited_\d+|sub-[A-Za-z0-9_-]+", text, re.I)
            )
        )
    )

    ch = str(args.get("view_channel") or default_ch or "Pz")
    vspec = make_view_spec(view_type="erp", channel=ch, branch=str((patch.get("erp") or {}).get("aggregator") or "mean"))
    compiled = {
        "mode": "fork_proposal",
        "base": eff_jid,
        "subject_id": str((cfg.get("identity") or {}).get("subject_id") or ""),
        "patch": patch,
        "changes": changes,
        "compare": bool(args.get("compare", True)),
        "view_spec": vspec,
    }
    safe_reason = project_user_request(text, redacted_hint, alias_map=alias_map) or str(args.get("reason") or "fork_patch")
    payload = _build_proposal_payload(
        store, sid, umsg_id, compiled, safe_reason, target_store=eff_store, origin_view_spec=vspec,
    )
    if is_cohort_scope:
        payload["scope"] = "cohort"
        payload["cohort_count"] = len(adopted_runs)
    else:
        payload["scope"] = "single"
    if constraints.get("proposal_only"):
        payload["proposal_only"] = True
    amsg = ws.sessions.add_message(sid, "agent", planner_note or tr("请核对派生参数变更并确认执行："), kind="patch_proposal")
    ws.sessions.update_message(sid, amsg["message_id"], proposal=payload)
    return {
        "ok": True,
        "mode": "fork_proposal",
        "proposal_id": payload["proposal_id"],
        "proposal": payload,
        "user_message_id": umsg_id,
        "reply_message_id": amsg["message_id"],
    }


def _execute_append_analysis(
    ws,
    store: JobStore,
    sid: str,
    umsg_id: str,
    args: dict[str, Any],
    *,
    origin_store: JobStore,
    origin_jid: str | None,
    golden_store,
    alias_map: dict[str, dict],
    default_ch: str,
    planner_note: str,
) -> dict[str, Any]:
    if not origin_jid or not origin_store.exists(origin_jid):
        raise IntentError("invalid_target_ref", tr("请先选定已有执行记录再追加分析"))
    is_golden = golden_store is not None and origin_store.root.resolve() == golden_store.root.resolve()
    atype = str(args.get("analysis_type") or "alpha_wpli")
    ch = str(args.get("channel") or default_ch or "Pz")
    if is_golden:
        raise IntentError("golden_readonly", tr("黄金示范工程为只读锁，不能原地追加计算产物；请先派生到本工作区后再分析。"))

    slot = f"epochs:{args['branch_id']}" if args.get("branch_id") else "epochs"
    ep_id = origin_store.active_id(origin_jid, slot)
    if (origin_store.load_config(origin_jid) or {}).get("require_event_semantics"):
        review = origin_store.load_review(origin_jid, "review_epochs")
        if not review or review.decision not in {"accept", "modify"}:
            raise ValueError("epochs_review_required")
        branch = args.get("branch_id")
        signed = review.applied.get("branches", {}).get(branch, {}) if branch else review.applied
        if signed.get("artifact_id") != ep_id:
            raise ValueError("epochs_review_stale")
    if not ep_id:
        raise IntentError("missing_epochs", tr("当前记录尚无可用分段（Epochs），无法在分段上追加分析。"))

    if atype == "alpha_wpli":
        binding = bind_record_action(origin_store, origin_jid, "alpha_wpli", {})
        binding["source_kind"] = "workspace"
        binding["store_root"] = str(origin_store.root.resolve())
        binding["origin_session_id"] = sid
        binding["compute_params"] = {"band": "alpha", "fmin": 8.0, "fmax": 13.0}
        binding["view_spec"] = make_view_spec(
            view_type="connectivity", channel=ch, method="wpli", band="alpha",
            display_mode=str(args.get("display_mode") or "network"),
        )
        amsg = ws.sessions.add_message(sid, "agent", planner_note or tr("已绑定 Alpha wPLI 追加分析（复用当前已复核分段，不重跑上游）。"), kind="record_action")
        ws.sessions.update_message(sid, amsg["message_id"], action_binding=binding)
        return {"ok": True, "mode": "record_action", "action_binding": binding, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    import mne
    import pandas as pd

    ep_path = origin_store.active_path(origin_jid, slot)
    epochs = mne.read_epochs(ep_path, preload=True, verbose="ERROR")
    man = origin_store.load_manifest(origin_jid)
    work = origin_store.job_dir(origin_jid) / "work"
    cfg = origin_store.load_config(origin_jid) or {}
    identity = cfg.get("identity") or {}
    member = {
        "subject_id": identity.get("subject_id") or origin_jid,
        "record_id": origin_jid,
        "session_id": sid,
        "group": identity.get("group"),
        "job_id": origin_jid,
        "epochs_artifact_id": ep_id,
        "epochs_files": {Path(ep_path).name: sha256_file(ep_path)},
    }

    if atype == "contrast":
        from ..measures.erp import difference_wave
        from ..pipeline.overlap_epochs import list_conditions

        avail_conds = list(list_conditions(epochs))
        _cond_lookup = {str(c).casefold(): c for c in avail_conds}
        raw_requested = args.get("conditions")
        req_conds: list[str] = []
        for raw_c in (raw_requested or []):
            canon = _cond_lookup.get(str(raw_c).casefold())
            if canon and canon not in req_conds:
                req_conds.append(canon)
        unresolved = [str(c) for c in (raw_requested or []) if _cond_lookup.get(str(c).casefold()) is None]
        if unresolved:
            raise IntentError(
                "unknown_condition",
                tr(
                    "未找到条件 {bad}。当前分段可用条件：{conds}。请指明要对比的两个条件名称。",
                    bad=", ".join(unresolved),
                    conds=", ".join(avail_conds) or tr("无"),
                ),
            )
        if not req_conds:
            # Never guess pairwise contrast when more than two conditions exist.
            if len(avail_conds) == 2:
                req_conds = list(avail_conds)
            else:
                raise IntentError(
                    "insufficient_conditions",
                    tr(
                        "请指明要对比的两个条件（当前可用：{conds}）；不会自动猜测条件组合。",
                        conds=", ".join(avail_conds) or tr("无"),
                    ),
                )
        if len(req_conds) < 2:
            raise IntentError(
                "insufficient_conditions",
                tr("对比分析至少需要 2 个条件（当前可用：{conds}）", conds=", ".join(avail_conds) or tr("无")),
            )
        pick_ch = next((c for c in epochs.ch_names if c.casefold() == ch.casefold()), None)
        if not pick_ch:
            pick_ch = next((c for c in ("Pz", "Cz", "P7", "P8") if c in epochs.ch_names), epochs.ch_names[0])
        _win = args.get("window_ms")
        if isinstance(_win, (list, tuple)) and len(_win) == 2 and all(isinstance(v, (int, float)) for v in _win) and float(_win[0]) < float(_win[1]):
            win_ms = [float(_win[0]), float(_win[1])]
        else:
            win_ms = [max(float(epochs.times[0]) * 1000.0, 100.0), min(float(epochs.times[-1]) * 1000.0, 400.0)]
        pairs = list(combinations(req_conds, 2))
        summary_rows = []
        created_arts = []
        for a, b in pairs:
            times, delta, counts, val = difference_wave(epochs, [a, b], pick_ch, win_ms)
            tag = new_id("DIFF")
            rel = f"versions/{tag}.csv"
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"time_ms": times, "difference_uv": delta}).to_csv(work / rel, index=False, encoding="utf-8")
            art_meta = {"conditions": [a, b], "channel": pick_ch, "window_ms": list(win_ms), "n_trials": counts, "mean_difference_uv": float(val), "append_only": True}
            from ..core.objects import Artifact
            art = Artifact(new_id("ART"), "table", rel, sha256_file(work / rel), "describe_contrast", parents=[ep_id], meta=art_meta)
            man.add(art)
            created_arts.append(art.artifact_id)
            summary_rows.append(tr("{a} - {b} ({ch}): 均值差 {v} µV（试次 {ca}/{cb}）", a=a, b=b, ch=pick_ch, v=f"{float(val):.2f}", ca=counts[0], cb=counts[1]))
        origin_store.save_manifest(man)
        reply_text = tr("已在当前分段（{ep_id}）上追加 {n} 组条件对比（未重跑上游预处理）：\n", ep_id=ep_id, n=len(pairs)) + "\n".join(summary_rows)
        amsg = ws.sessions.add_message(sid, "agent", reply_text)
        return {"ok": True, "mode": "append_analysis", "analysis_type": "contrast", "artifacts": created_arts, "reply": reply_text, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    from ..measures import mi, spectral, tfr
    from ..core.objects import Artifact

    mod_map = {"psd": ("spectral", spectral), "tfr": ("tfr", tfr), "mi": ("mi", mi)}
    measure_name, mod = mod_map[atype]
    opts: dict[str, Any] = {}
    if measure_name == "spectral":
        opts = {"bands": {"alpha": [8, 13], "beta": [13, 30], "theta": [4, 8]}}
    if measure_name == "tfr":
        opts = {k:args[k] for k in ("freqs", "channels", "baseline_ms", "baseline_mode", "n_cycles") if k in args}
        opts.setdefault("freqs", [hz for hz in (6, 8, 10, 13, 20, 30) if hz < epochs.info["sfreq"] / 2])
    if measure_name == "mi":
        opts = {k:args[k] for k in ("channels", "baseline", "task", "transition", "rebound") if k in args}
    res = mod.feature(epochs, member, **opts)
    digest = res.save(work / "features")
    f_rel = f"features/{digest}/tensor.npz"
    t_rel = f"features/{digest}/mt.json"
    f_art = Artifact(new_id("ART"), "feature", f_rel, sha256_file(work / f_rel), "paradigm_features", parents=[ep_id], meta={"measure": measure_name, "feature_sha256": digest, "append_only": True})
    t_art = Artifact(new_id("ART"), "table", t_rel, sha256_file(work / t_rel), "paradigm_features", parents=[f_art.artifact_id], meta={"measure": measure_name, "append_only": True})
    man.add(f_art)
    man.add(t_art)
    origin_store.save_manifest(man)
    reply_text = tr("已在当前分段（{ep_id}）上追加计算 {name}（未重跑上游预处理/ICA），产物已保存：{aid}。", ep_id=ep_id, name=measure_name.upper(), aid=f_art.artifact_id)
    amsg = ws.sessions.add_message(sid, "agent", reply_text)
    return {"ok": True, "mode": "append_analysis", "analysis_type": atype, "artifacts": [f_art.artifact_id, t_art.artifact_id], "reply": reply_text, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}


def _execute_submit_review_proposal(
    ws,
    store: JobStore,
    sid: str,
    umsg_id: str,
    args: dict[str, Any],
    *,
    origin_store: JobStore,
    origin_jid: str | None,
    golden_store,
    confirm: bool,
) -> dict[str, Any]:
    if not origin_jid or not origin_store.exists(origin_jid):
        return {"ok": False, "mode": "clarify", "reply": tr("当前未选定可执行记录，无法提交人工审签。"), "user_message_id": umsg_id}
    if golden_store is not None and origin_store.root.resolve() == golden_store.root.resolve():
        raise IntentError("golden_readonly", tr("黄金示范工程为只读锁，禁止写入或更改人工审签状态。"))

    pending = [r for r in origin_store.load_reviews(origin_jid) if r.decision == "pending"]
    if not pending:
        return {"ok": False, "mode": "clarify", "reply": tr("当前执行 {jid} 没有待审签的人工闸门。", jid=origin_jid), "user_message_id": umsg_id}

    wanted_gate = str(args.get("gate") or "")
    target_rev = next((r for r in pending if r.gate == wanted_gate), None) if wanted_gate else pending[0]
    if target_rev is None:
        raise ValueError("gate_not_pending")
    decision = str(args.get("decision") or "accept")
    note = str(args.get("note") or "chat_authorized")
    applied: dict[str, Any] = {}
    if target_rev.gate == "review_ica":
        rem = args.get("remove")
        if rem is None:
            rem = list((target_rev.proposal or {}).get("remove") or [])
        applied = {"remove": [int(x) for x in rem]}
        decision = "modify" if "remove" in args or rem else decision
    elif target_rev.gate == "report_final" and decision == "accept":
        applied = {"status": "signed_off"}

    if target_rev.gate == "review_intake":
        applied = dict(target_rev.proposal or {})
        cfg = origin_store.load_config(origin_jid) or {}
        if (not cfg.get("require_event_semantics") and not applied.get("conditions")
                and not applied.get("rules") and applied.get("source") != "continuous"):
            evidence = json.loads((origin_store.job_dir(origin_jid) / "work/input_evidence.json").read_bytes())
            codes = evidence.get("counts", {}).get(applied.get("source"), {})
            applied["conditions"] = {str(code): [str(code)] for code in codes}

    payload = {
        "proposal_id": new_id("RVPR"),
        "proposal_type": "review_submit",
        "base_job_id": origin_jid,
        "review_id": target_rev.review_id,
        "gate": target_rev.gate,
        "decision": decision,
        "applied": applied or dict(target_rev.proposal or {}),
        "note": note,
        "trigger_message_id": umsg_id,
        "status": "pending",
    }

    if not confirm:
        msg_txt = tr(
            "已根据您的授权生成审签确认卡（未静默自批）：\n- 闸门：{gate}\n- 决定：{decision}\n- 详情：{detail}\n请点击「确认审签并继续」或在终端附加 `--confirm` 后执行。",
            gate=target_rev.gate, decision=decision, detail=json.dumps(payload["applied"], ensure_ascii=False),
        )
        amsg = ws.sessions.add_message(sid, "agent", msg_txt, kind="review_confirm_card")
        ws.sessions.update_message(sid, amsg["message_id"], proposal=payload)
        return {
            "ok": True,
            "mode": "review_confirm_required",
            "requires_confirmation": True,
            "proposal_id": payload["proposal_id"],
            "proposal": payload,
            "user_message_id": umsg_id,
            "reply_message_id": amsg["message_id"],
            "reply": msg_txt,
        }

    from ..application.sessions import submit_gate
    if target_rev.gate == "review_intake":
        if not applied.get("conditions") and not applied.get("rules") and applied.get("source") != "continuous":
            raise ValueError("missing_event_semantics")
    submit_gate(ws,sid,origin_jid,target_rev.gate,decision,applied,note=note,card_id=target_rev.review_id)
    job = origin_store.load_job(origin_jid)
    payload["status"] = "accepted"
    receipt_txt = tr(
        "已显式确认并签发 {gate}（{jid}），当前状态：{state}。",
        gate=target_rev.gate, jid=origin_jid, state=_state_label(job.get("state") or ""),
    )
    amsg = ws.sessions.add_message(sid, "agent", receipt_txt)
    ws.sessions.update_message(sid, amsg["message_id"], proposal=payload)
    return {
        "ok": True,
        "mode": "review_submitted",
        "gate": target_rev.gate,
        "job_id": origin_jid,
        "job_state": job.get("state"),
        "proposal_id": payload["proposal_id"],
        "reply": receipt_txt,
        "user_message_id": umsg_id,
        "reply_message_id": amsg["message_id"],
    }


def _execute_tool_call(
    tool_name: str,
    args: dict[str, Any],
    *,
    ws,
    store: JobStore,
    sid: str,
    text: str,
    umsg_id: str,
    origin_store: JobStore,
    origin_jid: str | None,
    golden_store,
    alias_map: dict[str, dict],
    redacted_hint: dict[str, Any],
    constraints: dict[str, Any],
    default_ch: str,
    confirm: bool,
    planner_note: str,
) -> dict[str, Any]:
    from .llm import check_interruption
    check_interruption()
    # Hard safety gate at tool execution layer: NEVER mutate/compute when negated or read-only!
    mutating_tools = {"compile_study_spec", "run_stats", "export_deliverable", "propose_fork_patch", "run_append_analysis", "start_pipeline", "submit_review_proposal"}
    forbidden = constraints.get("forbidden_actions") or set()
    proposal_only = bool(constraints.get("proposal_only"))
    blocked_by_negation = False
    if tool_name == "run_append_analysis" and args.get("analysis_type") == "alpha_wpli" and "alpha_wpli" in forbidden:
        blocked_by_negation = True
    elif tool_name == "propose_fork_patch":
        patch = args.get("patch") or {}
        if (patch.get("erp") or {}).get("aggregator") == "kde" and "fork_kde" in forbidden:
            blocked_by_negation = True
        elif "filter" in patch and "fork_lowpass" in forbidden:
            blocked_by_negation = True
    if (constraints.get("read_only") and not proposal_only and tool_name in mutating_tools) or blocked_by_negation:
        note = planner_note or tr("已拦截与本地限制冲突的模型动作，改按用户限定执行。")
        res = _resolve_restricted_view_shared(
            ws, store, sid, text, umsg_id=umsg_id, origin_store=origin_store, origin_jid=origin_jid,
            alias_map=alias_map, constraints=constraints, default_ch=default_ch,
            planner_note=note, golden_store=golden_store,
        )
        res["gate_blocked"] = True
        return res

    if tool_name == "compose_analysis_plan":
        from ..application.plan_composer import normalize_plan_spec
        from ..application.sessions import CommandRegistry
        spec_pre = normalize_plan_spec(args, text=text)
        if spec_pre.get("subjects"):
            compiled = dispatch_study_command(
                ws,
                sid,
                "compile.study",
                {"subjects": spec_pre["subjects"], "excluded_records": spec_pre.get("excluded_records") or []},
                umsg_id + ":compose_study",
            )
            if compiled.get("mode") != "study_spec":
                amsg = ws.sessions.add_message(sid, "agent", compiled["reply"])
                return {**compiled, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}
        registry = CommandRegistry(ws, sid, {
            "compose.plan": lambda values: _execute_composed_plan(ws, sid, text, umsg_id, values, origin_store, origin_jid, skip_compile=True)
        })
        res = registry.dispatch("compose.plan", args, umsg_id + ":compose")
        if planner_note:
            res["reply"] = planner_note + "\n" + res["reply"]
        extra_meta = {"plan_summary_card": res["plan_summary_card"]} if res.get("plan_summary_card") else {}
        amsg = ws.sessions.add_message(sid, "agent", res["reply"], **extra_meta)
        return {**res, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name in {"compile_study_spec", "propose_focus", "run_stats"}:
        result = dispatch_study_command(ws, sid, _SEAM_COMMANDS[tool_name], args, umsg_id, origin_jid)
        msg = ws.sessions.add_message(sid,"agent",result["reply"])
        return {**result,"user_message_id":umsg_id,"reply_message_id":msg["message_id"]}
    if tool_name == "export_deliverable" and (ws.sessions.get(sid)["draft"].get("study_spec") or args.get("export_type") in {"clean_raw","study_report","mi_report","tensor"}):
        result = dispatch_study_command(ws,sid,"export.deliverable",args,umsg_id,origin_jid)
        extra_meta = {"deliverable_card_data": result["deliverable_card_data"]} if result.get("deliverable_card_data") else {}
        msg = ws.sessions.add_message(sid,"agent",result["reply"], **extra_meta)
        return {**result,"user_message_id":umsg_id,"reply_message_id":msg["message_id"]}
    if tool_name == "inspect_session_and_data":
        reply = _execute_inspect(ws, sid, origin_store, origin_jid)
        if planner_note:
            reply = f"{planner_note}\n{reply}"
        amsg = ws.sessions.add_message(sid, "agent", reply)
        return {"ok": True, "mode": "inspect", "reply": reply, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "diagnose_or_compare":
        reply, cmp_data = _execute_diagnose_or_compare(ws, sid, args, origin_store, origin_jid)
        kind = "comparison" if cmp_data and "config_diff" in cmp_data else "text"
        if planner_note and kind == "text":
            reply = f"{planner_note}\n{reply}"
        amsg = ws.sessions.add_message(sid, "agent", reply, kind=kind)
        return {"ok": True, "mode": "diagnose_or_compare", "reply": reply, "comparison": cmp_data, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "list_capabilities_and_docs":
        reply = _execute_capabilities_and_docs(args, redacted_hint)
        amsg = ws.sessions.add_message(sid, "agent", reply)
        return {"ok": True, "mode": "capabilities", "reply": reply, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "start_pipeline":
        draft = ws.sessions.get(sid)['draft']
        ledger = _registered_semantics(draft)
        if ledger and args.get('mode', 'erp') == 'erp':
            try:
                explicit = _declared_settings(ledger)
            except ValueError as exc:
                reply = tr("方案尚未创建，请明确这些参数：{fields}。", fields=str(exc))
                amsg = ws.sessions.add_message(sid, 'agent', reply)
                return dict(ok=False, mode='clarify', reply=reply, reply_message_id=amsg['message_id'])
            args = {**args, **explicit}
            if explicit.get('epoch_branches') and not draft.get('study_spec'):
                rows = draft['intake_profile']['records']
                subjects = [{'id': row['record'], 'tasks': [{'task': 'motor', 'record': row['record'],
                             'event_map': explicit['conditions']}]} for row in rows]
                compiled = dispatch_study_command(ws, sid, 'compile.study', {'subjects': subjects}, umsg_id + ':study')
                if compiled.get('mode') != 'study_spec':
                    return compiled
        q = args.get("missing_question")
        if q:
            amsg = ws.sessions.add_message(sid, "agent", str(q))
            return {"ok": True, "mode": "clarify", "reply": str(q), "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}
        from ..application.sessions import CommandRegistry
        registry = CommandRegistry(ws,sid,{"apply.template":lambda values: _execute_start_pipeline(ws,sid,text,umsg_id,values,origin_store,origin_jid)})
        res = registry.dispatch("apply.template",args,umsg_id+":start")
        if planner_note:
            res['reply'] = planner_note + "\n" + res['reply']
        extra_meta = {"plan_summary_card": res["plan_summary_card"]} if res.get("plan_summary_card") else {}
        amsg = ws.sessions.add_message(sid, "agent", res["reply"], **extra_meta)
        return {**res, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "propose_fork_patch":
        return _execute_propose_fork(
            ws, store, sid, umsg_id, text, args, origin_store=origin_store, origin_jid=origin_jid,
            golden_store=golden_store, alias_map=alias_map, redacted_hint=redacted_hint,
            default_ch=default_ch, constraints=constraints, planner_note=planner_note,
        )

    if tool_name == "run_append_analysis":
        from ..application.sessions import CommandRegistry
        registry = CommandRegistry(ws,sid,{"run.measure":lambda values: _execute_append_analysis(
            ws,store,sid,umsg_id,values,origin_store=origin_store,origin_jid=origin_jid,golden_store=golden_store,
            alias_map=alias_map,default_ch=default_ch,planner_note=planner_note)})
        return registry.dispatch("run.measure",args,umsg_id+":measure")

    if tool_name == "open_or_guide_review":
        gate = str(args.get("gate") or "")
        pending = [r.gate for r in origin_store.load_reviews(origin_jid)] if (origin_jid and origin_store.exists(origin_jid)) else []
        target_gate = gate or (pending[0] if pending else "review_ica")
        reply = tr("请打开「{gate}」进行人工复核（工作台右上角可直达，或运行 CLI `review list / review submit`）。", gate=target_gate)
        amsg = ws.sessions.add_message(sid, "agent", reply)
        return {
            "ok": True,
            "mode": "review_guide",
            "review_target": {"job_id": origin_jid, "gate": target_gate},
            "reply": reply,
            "user_message_id": umsg_id,
            "reply_message_id": amsg["message_id"],
        }

    if tool_name == "submit_review_proposal":
        return _execute_submit_review_proposal(
            ws, store, sid, umsg_id, args, origin_store=origin_store, origin_jid=origin_jid,
            golden_store=golden_store, confirm=confirm,
        )

    if tool_name == "open_view":
        vtype = str(args.get("view_type") or "erp")
        ch = str(args.get("channel") or default_ch or "Pz")
        if vtype == "epoch_image":
            compiled = compile_intent(
                Intent("epoch_image", target_ref=str(args.get("target_ref") or "active"), view_params={"channel": ch}, origin="rules"),
                workspace=ws, session_id=sid, job_id=origin_jid or "", target_store=origin_store, golden_store=golden_store, alias_map=alias_map,
            )
            amsg = ws.sessions.add_message(sid, "agent", planner_note, kind="record_action")
            ws.sessions.update_message(sid, amsg["message_id"], action_binding=compiled["binding"], intent=compiled["intent"])
            return {"ok": True, "mode": "record_action", "action_binding": compiled["binding"], "intent": compiled["intent"], "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}
        reply = tr("已定位只读视图（{vtype} · {ch}），可在工作台画布中查看。", vtype=vtype, ch=ch)
        if planner_note:
            reply = f"{planner_note}\n{reply}"
        amsg = ws.sessions.add_message(sid, "agent", reply)
        return {"ok": True, "mode": "open_view", "view_spec": make_view_spec(view_type=vtype, channel=ch), "reply": reply, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "export_deliverable":
        etype = str(args.get("export_type") or "word")
        reply = tr("导出请求已确认（类型：{etype}）。请通过交付中心或 `eeg_harness.cli export --type {etype}` 指定输出目录导出。", etype=etype)
        amsg = ws.sessions.add_message(sid, "agent", reply)
        return {"ok": True, "mode": "export_guide", "export_type": etype, "reply": reply, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    if tool_name == "retry_failed_job":
        return _execute_retry_failed_job(ws, store, sid, umsg_id, args, text, origin_jid)

    raise ValueError(f"Unsupported tool: {tool_name}")


def _execute_retry_failed_job(
    ws,
    store: JobStore,
    sid: str,
    umsg_id: str,
    args: dict[str, Any],
    text: str,
    origin_jid: str | None,
) -> dict[str, Any]:
    sess = ws.sessions.get(sid)
    runs = sess.get("runs") or []
    explicit = str(args.get("target_ref") or args.get("job_ref") or "").strip()
    if not explicit:
        jm = re.search(r"\b(JOB-[A-Za-z0-9]+)\b", text)
        explicit = jm.group(1) if jm else ""
    candidates: list[str] = []
    skipped_completed: list[str] = []
    for r in runs:
        jid = r.get("job_id")
        if not jid or not store.exists(jid):
            continue
        st = store.load_job(jid).get("state")
        if st == "completed":
            skipped_completed.append(jid)
        if explicit:
            if jid == explicit:
                if st != "failed":
                    msg = tr("任务 {jid} 当前状态为「{state}」，非失败状态，未重跑已完成或进行中的记录。", jid=jid, state=_state_label(st or ""))
                    amsg = ws.sessions.add_message(sid, "agent", msg)
                    return {"ok": False, "mode": "retry_skipped", "reply": msg, "skipped_completed": skipped_completed, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}
                candidates.append(jid)
        elif st == "failed":
            candidates.append(jid)
    if not candidates:
        if explicit:
            msg = tr("当前会话中未找到失败任务 {jid}。", jid=explicit)
        else:
            msg = tr("当前会话中没有失败状态的执行任务可重试。")
        amsg = ws.sessions.add_message(sid, "agent", msg)
        return {"ok": False, "mode": "retry_skipped", "reply": msg, "skipped_completed": skipped_completed, "user_message_id": umsg_id, "reply_message_id": amsg["message_id"]}

    retried: list[dict[str, Any]] = []
    lines: list[str] = []
    for jid in candidates:
        ws.retry(sid, jid)
        try:
            job = ws.runner.run(jid)
        except Exception as exc:
            job = store.load_job(jid)
            if not job.get("error"):
                job["error"] = str(exc)
        st = job.get("state") or "failed"
        retried.append({"job_id": jid, "state": st, "error": job.get("error")})
        err_part = f"（{localized_job_error(job)}）" if job.get("error") else ""
        lines.append(f"- {jid}：{_state_label(st)}{err_part}")
    header = tr("已仅重试 {n} 条失败任务（已保留 {k} 条已完成记录未重跑）：", n=len(retried), k=len(skipped_completed))
    reply = "\n".join([header, *lines])
    amsg = ws.sessions.add_message(sid, "agent", reply)
    return {
        "ok": True,
        "mode": "retry_failed_job",
        "retried": retried,
        "skipped_completed": skipped_completed,
        "reply": reply,
        "user_message_id": umsg_id,
        "reply_message_id": amsg["message_id"],
    }


def _map_submit_intent_to_tool(raw_args: dict[str, Any], default_ch: str) -> tuple[str, dict[str, Any]]:
    """Map legacy `submit_intent` mock tool call cleanly into the 10-tool schema."""
    aid = str(raw_args.get("action_id") or "")
    tref = str(raw_args.get("target_ref") or "active")
    cp = dict(raw_args.get("compute_params") or {})
    vp = dict(raw_args.get("view_params") or {})
    ch = str(vp.get("channel") or default_ch or "Pz")
    if aid == "fork_kde":
        return "propose_fork_patch", {"target_ref": tref, "patch": {"erp": {"aggregator": "kde"}}, "compare": True, "view_channel": ch}
    if aid == "fork_lowpass":
        return "propose_fork_patch", {"target_ref": tref, "patch": {"filter": cp}, "compare": True, "view_channel": ch}
    if aid == "alpha_wpli":
        return "run_append_analysis", {"target_ref": tref, "analysis_type": "alpha_wpli", "channel": ch, "display_mode": str(vp.get("display_mode") or "network")}
    if aid == "epoch_image":
        return "open_view", {"target_ref": tref, "view_type": "epoch_image", "channel": ch}
    raise ValueError(f"Unknown action_id: {aid}")


_UNSET = object()


def _run_readonly_tool_text(
    tname: str,
    targs: dict[str, Any],
    *,
    workspace,
    session_id: str,
    origin_store: JobStore | None,
    origin_jid: str | None,
    redacted_hint: dict[str, Any],
) -> str:
    if tname == "inspect_session_and_data":
        return _execute_inspect(workspace, session_id, origin_store, origin_jid)
    if tname == "diagnose_or_compare":
        txt, _ = _execute_diagnose_or_compare(workspace, session_id, targs, origin_store, origin_jid)
        return txt
    if tname == "list_capabilities_and_docs":
        return _execute_capabilities_and_docs(targs, redacted_hint)
    return ""


def dispatch_study_command(ws, sid, command, args, key, jid=None):
    from ..application.sessions import CommandRegistry
    from ..core.study import StudyStore
    from ..tools.registry import run_study_tool
    from argparse import Namespace
    from ..cli import cmd_export
    from ..application.cohort_state import get_adopted_job_ids

    study_store = StudyStore(ws.store)
    session = ws.sessions.get(sid)
    runs = get_adopted_job_ids(ws, sid) or [r["job_id"] for r in session["runs"]]
    def compile_spec(values):
        from ..application.protocols import binding
        import copy
        values = copy.deepcopy(values)
        inspections = ws.inspect_session_input(sid)
        all_mounted = {f"REC-{i}": item["path"] for i, item in enumerate(inspections, 1)}
        mounted = {f"REC-{i}": item["path"] for i, item in enumerate(inspections, 1)
                   if item["status"] == "readable" and item["object_type"] == "raw"}
        handles = {task["record"] for subject in values["subjects"] for task in subject["tasks"]}
        excluded_list = list(values.get("excluded_records") or [])
        excluded_handles = {str(item.get("record") or "") for item in excluded_list}
        if not handles:
            raise ValueError("empty_study_mapping")
        if not handles <= mounted.keys():
            raise ValueError("invalid_record_handle")
        from ..core.identity import pending_sources, source_key
        pending = pending_sources(ws.store.root)
        if pending and any(source_key(mounted[h]) in pending for h in handles):
            raise ValueError("source_identity_pending")
        if not excluded_handles <= all_mounted.keys():
            raise ValueError("invalid_record_handle")
        if handles & excluded_handles:
            raise ValueError("overlapping_excluded_record")
        if not (mounted.keys() <= (handles | excluded_handles)):
            raise ValueError("incomplete_study_mapping")
        reverse = {v:k for k,v in (session["draft"].get("intake_aliases",{}).get("event",{})).items()}
        for sub in values["subjects"]:
            for task in sub["tasks"]:
                task["event_map"] = {label:[reverse.get(str(c),str(c)) for c in codes] for label,codes in task["event_map"].items()}
        obj = study_store.compile_spec(
            values["subjects"],
            record_bindings={h: binding(p) for h, p in mounted.items()},
            excluded_records=excluded_list,
        )
        old = session["draft"].get("study_spec")
        if old and old != obj["id"]:
            card = {"card_id":new_id("CARD"),"job_id":None,"gate":"study_mapping","status":"pending",
                    "upstream_stamp":{"study":old},"proposal":{"study":obj["id"],"subjects":values["subjects"],"excluded_records":excluded_list},
                    "evidence":{"subjects":study_store.load(old)["payload"]["subjects"]}}
            ws.sessions.set_card(sid,card)
            return {"ok":True,"mode":"clarify","card_id":card["card_id"],"reply":tr("这与已登记的任务或事件含义不同，请核对原映射与新提案后确认。")}
        ws.sessions.update_draft(sid, study_spec=obj["id"], excluded_records=excluded_list)
        if excluded_list:
            return {"ok":True,"mode":"study_spec","study_id":obj["id"],"excluded_records":excluded_list,"reply":tr("已登记 {n} 位受试者的任务映射，并隔离 {m} 条异常记录。", n=len(values["subjects"]), m=len(excluded_list))}
        return {"ok":True,"mode":"study_spec","study_id":obj["id"],"reply":tr("已登记任务级事件映射，执行前将逐条复核。")}
    def export(values):
        kind = values.get("export_type", "study_report")
        if not runs:
            raise ValueError("missing_reviewed_runs")
        result = cmd_export(Namespace(workspace=str(ws.store.root),session=sid,job_id=jid or runs[0],job_ids=runs,
                            type=kind,branch=values.get("branch_id"),out=str(ws.store.root/"_deliveries"/sid)))
        files = list(result.get("files") or [])
        deliverable_card = {
            "export_type": kind,
            "directory": str(Path(files[0]["path"]).parent) if files else str(ws.store.root / "_deliveries" / sid),
            "files": files,
            "card_id": result.get("card_id"),
            "status": result.get("status"),
            "summary": result.get("summary") or {},
        }
        return {**result,"mode":"exported","deliverable_card_data":deliverable_card,"reply":tr("交付文件已生成，可在下方卡片预览或前往本地工作区查看。")}
    def statistics(values):
        if values.get("operation") == "overview":
            members = [{"job_id":j,"identity":(ws.store.load_config(j) or {}).get("identity")} for j in runs]
            obj = study_store.create(members)
            return {"ok":True,"mode":"overview","overview":run_study_tool(study_store,"study_overview", obj["id"]),"reply":tr("已汇总固定分段与各条件试次数。")}
        return export({"export_type":"study_report"})
    def start(values):
        original = session["draft"].get("pending_request") or session["draft"].get("goal") or "ERP"
        msg=ws.sessions.add_message(sid,"user",original)
        return _execute_start_pipeline(ws,sid,original,msg["message_id"],values,ws.store,jid)
    def measure(values):
        target=values.pop("job_id",jid)
        if target not in runs:
            raise ValueError("invalid_target_ref")
        return _execute_append_analysis(ws,ws.store,sid,key,values,origin_store=ws.store,origin_jid=target,
                  golden_store=None,alias_map={},default_ch="Pz",planner_note="")
    registry = CommandRegistry(ws,sid,{"compile.study":compile_spec,"export.deliverable":export,"run.stats":statistics,
                               "apply.template":start,"run.measure":measure,
                               "retry.job":lambda a: _execute_retry_failed_job(ws,ws.store,sid,key,a,"",jid),
                               "inspect.intake":lambda a: {"ok":True,"intake_profile":session["draft"].get("intake_profile"),"reply":_execute_inspect(ws,sid,ws.store,jid)}})
    if command == "propose.focus":
        target = jid or (session.get("focus") or {}).get("job_id")
        if target not in runs:
            raise ValueError("invalid_target_ref")
        args = {**args, "job_id": target, "origin": "model"}
        if args.get("phase") is None:
            args["artifact_id"] = ws.store.active_id(target, "epochs")
    result = registry.dispatch(command,args,key)
    if command == "propose.focus":
        return {**result,"ok":True,"mode":"handoff","reply":tr("已提出视图切换，请在工作台确认。")}
    return result


_TASK = re.compile(r"1[ -]?back|go[/ -]?no[ -]?go|运动想象", re.I)
_STAGE = re.compile(r"长时|短时|Stage\s*[12]|阶段", re.I)
_LABEL = r"不匹配|非\s*match|non[- ]?match|匹配|match|no[- ]?go|go|左侧?|右侧?|left|right|按键响应码|响应码"
_BINDING = re.compile(
    rf"(?<![A-Za-z0-9_.])([0-9]{{1,6}})(?:\s*([/、~–-])\s*([0-9]{{1,6}}))?\s*"
    rf"(?:[=＝:：]|(?:应该|应当)?是|代表|表示|对应)\s*"
    rf"(?:(?:纯想象|先想后动|同一|这一|的|规划|执行提示|阶段|刺激|试次|条件)\s*)*({_LABEL})(?![a-z])", re.I,
)
_TIME_RANGE = re.compile(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*(?:[~～–—至到→-])\s*([+-]?\d+(?:\.\d+)?)\s*(Hz|ms|毫秒|秒|s)?", re.I)
_QUERY_CUE = re.compile(r"我记得|是不是|应该是|对吧|我之前说|我前面说|刚才说")


def _task_name(value):
    return re.sub(r"[ /-]", "", value.lower())


def _event_meanings(text):
    # The task in effect at each binding matters: code 11 may mean two different things.
    mappings = {}
    task = ""
    cursor = 0
    for binding in _BINDING.finditer(text):
        for mention in _TASK.finditer(text, cursor, binding.start()):
            task = _task_name(mention[0])
        cursor = binding.end()
        first, separator, last, value = binding.groups()
        label = re.sub(r"[- ]", "", value.lower())
        label = {"左侧": "左", "右侧": "右", "left": "左", "right": "右", "不匹配": "nonmatch",
                 "非match": "nonmatch", "匹配": "match", "按键响应码": "response", "响应码": "response"}.get(label, label)
        codes = [first]
        if separator in ("/", "、"):
            codes.append(last)
        elif separator:
            if not 0 <= int(last) - int(first) <= 128:
                continue
            codes = [str(i) for i in range(int(first), int(last) + 1)]
        mappings.setdefault(task, {}).update(dict.fromkeys(codes, label))
    return mappings


def _declarations(text):
    # Only canonical labels, bounded numeric bindings and units enter this ledger.
    clean = text.translate(str.maketrans({"−": "-", "`": None, "*": None}))
    tasks = list(dict.fromkeys(_task_name(m[0]) for m in _TASK.finditer(clean)))
    stages = list(dict.fromkeys(m[0].replace(" ", "") for m in _STAGE.finditer(clean)))
    reference = {}
    if re.search(r"平均参考|average\s+reference", clean, re.I):
        reference['method'] = 'average'
    elif re.search(r"(?:重?参考(?:用|为|选|到)?\s*(?:双侧)?(?:乳突|M1\s*[/、和]\s*M2)|(?:双侧乳突|M1\s*[/、和]\s*M2)\s*重?参考)", clean, re.I):
        reference['method'] = 'mastoids'
    mastoids = sorted(set(re.findall(r"(?<![A-Za-z0-9])M[12](?![A-Za-z0-9])", clean.upper())))
    if mastoids:
        reference['mentioned'] = mastoids
        for sentence in re.split(r"[。；;\n]", clean):
            if re.search(r"不含|排除|别当|不许进|不参与|不纳入|exclude", sentence, re.I):
                excluded = [ch for ch in mastoids if ch in sentence.upper()]
                if excluded:
                    reference['exclude'] = sorted(set(reference.get('exclude', [])) | set(excluded))
    windows = {}
    for m in _TIME_RANGE.finditer(clean):
        start, end, unit = m.groups()
        prefix = re.split(r"[，,。；;\n]", clean[:m.start()])[-1]
        if unit and unit.lower() == 'hz':
            kind = 'bandpass' if re.search('带通|bandpass', prefix + clean[m.end():m.end()+5], re.I) else 'frequency'
        elif '基线' in prefix:
            kind = 'baseline'
        elif start.startswith('-') or re.search(r'分段|时间窗|长时|短时|Stage\s*[12]', prefix, re.I):
            names = re.findall(r'长时|短时|Stage\s*[12]', prefix, re.I)
            kind = names[-1] if names else 'epoch'
        else:
            continue
        if kind in ('长时', '短时') and kind in windows and '分段' not in prefix and '时间窗' not in prefix:
            continue  # A later sub-window for ERD does not replace the epoch limits.
        windows[kind] = [float(start), float(end), {'毫秒':'ms','秒':'s'}.get(unit, unit or '')]
    notch = re.search(r"(?:陷波\s*(\d+(?:\.\d+)?)\s*Hz|(\d+(?:\.\d+)?)\s*Hz\s*陷波)", clean, re.I)
    if notch:
        windows['notch'] = [float(notch[1] or notch[2]), 'Hz']
    extra = {}
    rate = re.search(r'(?:降(?:采样)?到|降采样(?:至|为)?|重采样(?:至|到|为)?)\s*(\d+(?:\.\d+)?)\s*Hz', clean, re.I)
    if rate:
        extra['resample'] = float(rate[1])
    groups = {}
    for clause in re.split('[。；;\n]', clean):
        for part in re.split(r'(?=长时|短时|Stage\s*[12])', clause, flags=re.I):
            stage = re.match(r'长时|短时|Stage\s*[12]', part, re.I)
            if not stage:
                continue
            key = 'long' if stage[0] == '长时' or stage[0].endswith('1') else 'short'
            codes = list(_event_meanings(part).get('', {}))
            if not codes:
                pair = re.search(r'[（(]\s*(\d+)\s*/\s*(\d+)\s*[)）]', part)
                codes = list(pair.groups()) if pair else []
            if codes:
                groups[key] = list(dict.fromkeys(codes))
    if groups:
        extra['branch_codes'] = groups
    for excluded in re.finditer(r'(?:排除|不含|exclude)\s*([A-Za-z][A-Za-z0-9]*(?:\s*[/、,，]\s*[A-Za-z][A-Za-z0-9]*)*)', clean, re.I):
        from .intent import _STANDARD_CHANNEL_SET
        names = re.split(r'\s*[/、,，]\s*', excluded[1])
        safe = [_STANDARD_CHANNEL_SET.get(name.casefold()) for name in names]
        if all(safe):
            reference['exclude'] = list(dict.fromkeys([*reference.get('exclude', []), *safe]))
        else:
            extra['unresolved_exclusion'] = True
    # Capture explicitly excluded / ignored codes (e.g. "13 和 14 是执行提示，这次不用；800000 和 800001 是记账码，排除")
    excluded_codes: list[str] = []
    for sent in re.split(r"[。；;\n]", clean):
        if re.search(r"不用|排除|忽略|不参与|记账码|执行提示|响应码", sent, re.I):
            for m_ex in re.finditer(r"(?<![A-Za-z0-9_.])(\d{1,6})(?:\s*(?:和|、|/|与|,|，)\s*(\d{1,6}))*\s*(?:是|为)?[^，,。；;\n]{0,14}(?:不用|排除|忽略|不参与|记账码|执行提示|响应码)", sent, re.I):
                for num in re.findall(r"\d{1,6}", m_ex.group(0)):
                    if num not in excluded_codes:
                        excluded_codes.append(num)
    if excluded_codes:
        extra["excluded_codes"] = excluded_codes
    return dict(**extra, event_map=_event_meanings(clean), reference=reference, windows=windows, stages=stages, tasks=tasks)


def _merge_declarations(previous, current):
    merged = {**previous, **current}
    for key in ('windows', 'reference', 'branch_codes'):
        if key in previous or key in current:
            merged[key] = {**previous.get(key, {}), **current.get(key, {})}
    for key in ('tasks', 'stages', 'excluded_codes'):
        merged[key] = list(dict.fromkeys(previous.get(key, []) + current.get(key, [])))
    events = {task: dict(mapping) for task, mapping in previous.get('event_map', {}).items()}
    for task, mapping in current['event_map'].items():
        if not task and len(merged['tasks']) == 1:
            task = merged['tasks'][0]
        events.setdefault(task, {}).update(mapping)
    merged['event_map'] = events
    return merged


def _declared_settings(declared):
    windows = declared.get('windows', {})
    reference = declared.get('reference', {})
    args = {}
    if declared.get('unresolved_exclusion'):
        raise ValueError('exclude_from_eeg')
    if 'bandpass' in windows:
        lo, hi, _ = windows['bandpass']
        if not 0 <= lo < hi:
            raise ValueError('filter')
        args['filter'] = {'l_freq': lo, 'h_freq': hi}
    if 'notch' in windows:
        args['notch'] = [windows['notch'][0]]
    if 'resample' in declared:
        args['resample'] = declared['resample']
    if reference.get('method'):
        args['reference'] = reference['method']
    if reference.get('exclude'):
        args['exclude_from_eeg'] = reference['exclude']
        args['drop_channels'] = reference['exclude']

    def seconds(name):
        if name not in windows:
            raise ValueError(name)
        start, end, unit = windows[name]
        if start >= end or unit not in ('s', 'ms', ''):
            raise ValueError(name)
        scale = 1000 if unit == 'ms' else 1
        return [start / scale, end / scale]

    if 'epoch' in windows:
        lo, hi = seconds('epoch')
        args['epoch'] = {'tmin': lo, 'tmax': hi}
    if 'baseline' in windows:
        args.setdefault('epoch', {})['baseline'] = seconds('baseline')
    groups = declared.get('branch_codes', {})
    has_dual_windows = '长时' in windows and '短时' in windows
    if has_dual_windows or (groups and any(s in windows for s in ('长时', '短时'))):
        branches = []
        meanings = declared['event_map'].get('运动想象') or declared['event_map'].get('', {})
        for key, stage in [('long', '长时'), ('short', '短时')]:
            lo, hi = seconds(stage)
            baseline = seconds('baseline')
            if not lo <= baseline[0] < baseline[1] <= hi or not groups.get(key):
                raise ValueError(stage + ' baseline/event_map')
            labels = {}
            for code in groups[key]:
                side = {'右': 'right', '左': 'left'}.get(meanings.get(code))
                if not side:
                    raise ValueError(stage + ' event_map ' + code)
                labels.setdefault(f'{key}_{side}', []).append(code)
            branches.append(dict(branch_id=key, tmin=lo, tmax=hi, baseline=baseline, event_map=labels))
        args['epoch_branches'] = branches
        args['epoch'] = {k: branches[0][k] for k in ('tmin', 'tmax', 'baseline')}
        args['conditions'] = {k:v for branch in branches for k,v in branch['event_map'].items()}
        args['review_gates'] = ['review_intake', 'review_ica', 'review_epochs']
    elif 'epoch' in args and (groups or '运动想象' in declared.get('tasks', [])):
        # Revised single-window motor imagery (e.g. -0.5~4.0s shared across pure 1/2 and move 3/4)
        meanings = declared['event_map'].get('运动想象') or declared['event_map'].get('', {})
        if groups:
            conds = {}
            for key, prefix in (('long', 'pure'), ('short', 'move')):
                for code in groups.get(key) or []:
                    side = {'右': 'right', '左': 'left'}.get(meanings.get(code))
                    if side:
                        conds.setdefault(f'{prefix}_{side}', []).append(code)
            if conds:
                args['conditions'] = conds
        elif meanings:
            conds = {}
            for code, lbl in meanings.items():
                if str(lbl).lower() not in {'response', 'button'}:
                    side = {'右': 'right', '左': 'left'}.get(lbl, str(lbl))
                    conds.setdefault(f'c{code}_{side}', []).append(str(code))
            if conds:
                args['conditions'] = conds
        args['review_gates'] = ['review_intake', 'review_ica', 'review_epochs']
    elif 'epoch' in args:
        args.setdefault('review_gates', ['review_intake', 'review_ica', 'review_epochs'])
    return args


def _registered_semantics(draft):
    if draft.get('declaration_mount') != draft.get('mount_id'):
        return {}
    return draft.get('declared_semantics') or {}


def _looks_like_declaration_query(text, declared=None, channels=()):
    if not _QUERY_CUE.search(text) or not declared:
        return False
    terms = set(declared.get('tasks', [])) | set(declared.get('stages', [])) | set(channels)
    for mapping in declared.get('event_map', {}).values():
        terms.update(mapping)
    terms.update(declared.get('reference', {}).get('mentioned', []))
    if declared.get('reference'):
        terms.update(('参考', '乳突'))
    if declared.get('windows'):
        terms.update(('时间窗', '分段', '基线', '陷波', '带通'))
    return any(re.search(r'(?<![A-Za-z0-9_.])'+re.escape(t)+r'(?![A-Za-z0-9_.])', text, re.I) for t in terms if t)


def _declaration_reply(declared, profile):
    lines = []
    facts = []
    for task, mapping in declared['event_map'].items():
        bindings = ', '.join(f'{k}={v}' for k,v in mapping.items())
        facts.append(f'{task} {bindings}'.strip())
    ref = declared['reference']
    if ref.get('method') == 'average':
        facts.append(tr("平均参考"))
    elif ref.get('method') == 'mastoids':
        facts.append(tr("乳突参考"))
    if ref.get('exclude'):
        facts.append(tr("参考排除 {channels}", channels='/'.join(ref['exclude'])))
    for name, values in declared['windows'].items():
        interval = ' ~ '.join(f'{v:g}' for v in values[:-1])
        facts.append(f'{name} {interval} {values[-1]}'.strip())
    if facts:
        lines.append(tr("已记录你的声明：{facts}。", facts='；'.join(facts)))
    readable = [r for r in profile['records'] if 'event_histogram' in r]
    if not readable:
        return lines
    for task in declared['tasks'] or ['']:
        if not (declared['event_map'].get(task) or declared['event_map'].get('')):
            observed = sorted({k for r in readable for k in r['event_histogram'] if k not in r['bookkeeping_candidates']})
            if observed:
                lines.append(tr("{task} 的事件码 {codes} 各代表什么条件？", task=task, codes='/'.join(observed)))
    if not ref.get('method'):
        lines.append(tr("预处理使用哪种重参考？"))
    epochs = set(declared['windows']) - {'notch','frequency','bandpass','baseline'}
    missing = [s for s in declared['stages'] if s in ('长时','短时') and s not in epochs]
    if not epochs or (missing and 'epoch' not in epochs):
        lines.append(tr("{stages}分段从提示前多少秒到提示后多少秒？", stages='/'.join(missing)))
    return lines


def _intake_decisions(items, profile, declared):
    from ..application.wizard import collect_response_codes, infer_subject_and_task, record_display_name
    lines = []
    blocked = False
    readable = [r for item, r in zip(items, profile['records']) if item.get('object_type', 'raw') == 'raw' and 'event_histogram' in r]
    response_codes = collect_response_codes(declared)
    # Compare experimental codes only. Recording boundary markers & declared response/excluded codes do not define a new scheme.
    def codes(row):
        return set(row['event_histogram']) - set(row['bookkeeping_candidates']) - response_codes
    declared_sets = {
        task: {k for k, v in mapping.items() if str(v).lower() not in {"response", "button", "excluded", "ignored"}}
        for task, mapping in declared['event_map'].items()
        if mapping
    }
    declared_sets = {task: s for task, s in declared_sets.items() if s}
    cohort_counts = Counter(frozenset(codes(row)) for row in readable)
    common = cohort_counts.most_common(1)
    missing_by_rec = (profile.get('drift') or {}).get('missing_channels_by_record') or {}
    dc_records = []
    missing_summary: dict[str, list[str]] = {}
    unknown_summary: dict[str, list[str]] = {}
    for item, row in zip(items, profile['records']):
        if item.get('object_type') in {'metrics', 'table', 'companion', 'events_only'}:
            continue
        path = Path(item['path'])
        subj, inf_task = infer_subject_and_task(str(path))
        disp = record_display_name(str(path), task=inf_task, subject_id=subj)
        name = f"{disp} ({row['record']})"
        if item['status'] != 'readable':
            blocked = True
            if path.suffix.lower() == '.cdt' and item['status'] == 'missing_companion' and not any(Path(p).suffix.lower() in {'.dpa','.dpo'} for p in item['companions']):
                lines.append(tr("{record} 缺 .dpa 或 .dpo 参数文件，无法读取。是否跳过？", record=name))
            else:
                lines.append(tr("{record} 无法读取（{reason}）。是否跳过？", record=name, reason=item.get('reason') or item['status']))
            continue
        if 'event_histogram' not in row:
            continue
        if row.get('dc_only_blocking'):
            dc_records.append(disp)
        if row['record'] in missing_by_rec:
            key_m = '/'.join(missing_by_rec[row['record']])
            missing_summary.setdefault(key_m, []).append(disp)
        observed = codes(row)
        task = _TASK.search(str(path.parent))
        task_key = _task_name(task[0]) if task else inf_task
        candidates = list(declared_sets.values())
        if task_key and task_key in declared_sets:
            candidates = [declared_sets[task_key]]
        if not candidates and common and common[0][1] > len(readable)/2:
            candidates = [common[0][0]]
        known = set().union(*candidates) if candidates else set()
        if known and observed - known and (len(cohort_counts) > 1 or observed.isdisjoint(known)):
            lines.append(tr("{record} 的码 {actual} 与队列码 {expected} 不同。要单独映射还是先隔离？", record=name,
                            actual='/'.join(sorted(observed - known)), expected='/'.join(sorted(known))))
        elif known and observed - known:
            key_u = '/'.join(sorted(observed - known))
            unknown_summary.setdefault(key_u, []).append(disp)
        elif not known and len(cohort_counts) > 1:
            lines.append(tr("{record} 的实验码为 {codes}。请说明不同记录是否共用同一码表。",
                            record=name, codes='/'.join(sorted(observed))))
    if missing_summary:
        parts_m = [tr("{recs} 缺少 {chs}", recs="、".join(recs), chs=chs) for chs, recs in missing_summary.items()]
        lines.append(tr("导联差异：{items}（详见下方体检表）。", items="；".join(parts_m)))
    elif 'n_channels' in profile['drift']:
        lines.append(tr("本批脑电导联数存在差异（{counts} 导），详见下方体检表。", counts='/'.join(map(str, profile['drift']['n_channels']))))
    if unknown_summary:
        for ucodes, recs in unknown_summary.items():
            lines.append(tr("{recs} 中出现未说明的事件码 {codes}，请确认含义或是否排除。", recs="、".join(recs[:5]) + (" 等" if len(recs) > 5 else ""), codes=ucodes))
    if dc_records:
        lines.append(tr("{records} 检测到纯直流偏置（交流幅值正常），预处理时将在工作区副本高通滤波前自动去直流，原文件保持只读。", records="、".join(dc_records)))
    return lines, blocked


def _mount_from_message(workspace, sid, text):
    from .planner import find_paths
    from ..application.wizard import build_intake_card_data, detect_triage_state, record_display_name
    from ..intake.profiler import intake_profile_v2
    paths = []
    request = text
    for token in find_paths(text.replace("`", '"')):
        path = Path(token.strip()).expanduser()
        if path.is_absolute() and path.exists():
            request = re.sub(re.escape(token), ' ', request, flags=re.I)
            if str(path) not in paths:
                paths.append(str(path))
    if not paths:
        return None
    mount = workspace.sessions.update_draft(sid, input=paths[0], worklist_paths=paths)["draft"]["mount_id"]
    claims = {}
    for key, pattern in (("n_channels", r"(\d+)\s*导(?:设备|联)?"), ("sfreq", r"(?:设备[、，, ]*|采样率[为是 :：]*)(\d+(?:\.\d+)?)\s*[Hh][Zz]")):
        match = re.search(pattern, text)
        if match:
            claims[key] = float(match[1])
    items = workspace.inspect_session_input(sid)
    profile, aliases = intake_profile_v2(items, claims)
    aliases["record"] = {}
    for item,row in zip(items,profile["records"]):
        path = Path(item["path"])
        for token in (str(path), path.name, path.stem):
            aliases["record"].setdefault(token,row["record"])

    request = request.strip(' `"“”\t\r\n,，;；。')
    declared = _declarations(request)
    # Commit the profile and its declarations together through the snapshot/journal writer.
    sessions = workspace.sessions
    with sessions._session_lock(sid):
        session = sessions.get(sid)
        if session['draft'].get('mount_id') != mount:
            raise ValueError('study_mount_changed')
        session['draft'].update(intake_profile=profile, intake_aliases=aliases, pending_request=text,
                                declared_semantics=declared, declaration_mount=mount)
        sessions._save(session)

    decisions, blocked = _intake_decisions(items, profile, declared)
    intake_card_data = build_intake_card_data(items, profile, declared, decisions)
    triage = detect_triage_state(items, profile, declared)
    triage_card_id = None
    if triage["needs_triage"]:
        triage_card = {
            "card_id": new_id("CARD"),
            "job_id": None,
            "gate": "study_triage",
            "status": "pending",
            "proposal": {
                "action_label": tr("跳过缺文件并隔离码不一致记录，其余 {n} 条继续", n=len(triage["included"])),
                "reply_text": tr("缺文件的跳过，码不同的先隔离，其余照跑"),
                "excluded_records": [
                    {"record": e["record"], "reason": e.get("triage_reason") or "quarantined"}
                    for e in triage["mismatched"]
                ],
            },
            "evidence": {
                "unreadable": [{"record": e["record"], "display_name": e["display_name"], "reason": e.get("triage_reason")} for e in triage["unreadable"]],
                "mismatched": [{"record": e["record"], "display_name": e["display_name"], "reason": e.get("triage_reason")} for e in triage["mismatched"]],
                "included_count": len(triage["included"]),
                "unique_subjects": triage["unique_subjects"],
            },
        }
        sessions.set_card(sid, triage_card)
        triage_card_id = triage_card["card_id"]

    lines = [tr("已只读挂载 {total} 条记录并完成体检（可读 {ok} 条，受试者 {subs} 位）。",
                total=intake_card_data["total_records"],
                ok=intake_card_data["readable_count"],
                subs=len(intake_card_data["unique_subjects"]) or intake_card_data["readable_count"])]
    lines.extend(_declaration_reply(declared, profile))
    lines.extend(decisions)
    for item, row in zip(items, profile["records"]):
        if "channels" in row and row.get("claim_differences"):
            disp = record_display_name(item["path"])
            diffs = "；".join(f"{k}: 声明 {v['claimed']} / 实测 {v['observed']}" for k, v in row["claim_differences"].items())
            lines.append(tr("{record} 声明与实测差异：{differences}", record=disp, differences=diffs))
    return {
        "profile": profile,
        "reply": "\n".join(lines),
        "request": request,
        "blocked": blocked,
        "intake_card_data": intake_card_data,
        "triage_card_id": triage_card_id,
    }


def _compare_declaration(text, declared):
    proposed = _declarations(text)['event_map']
    messages = []
    for task, bindings in declared.get('event_map', {}).items():
        for code, meaning in bindings.items():
            value = proposed.get(task, {}).get(code) or proposed.get('', {}).get(code)
            if value and value != meaning:
                messages.append(tr("{task} 事件码 {code} 原先登记为 {old}，这次提到 {new}。请确认是否要更改。",
                                   task=task, code=code, old=meaning, new=value))
    return "\n".join(messages)


def _profile_existing_mount(workspace, sid, text):
    """Profile already-mounted GUI directories/files that haven't been profiled yet."""
    from ..application.wizard import build_intake_card_data, detect_triage_state, record_display_name
    from ..intake.profiler import intake_profile_v2

    session = workspace.sessions.get(sid)
    draft = session.get("draft") or {}
    if not draft.get("input"):
        return None
    mount = draft.get("mount_id") or workspace.sessions.update_draft(sid, input=draft["input"])["draft"]["mount_id"]
    claims = {}
    for key, pattern in (("n_channels", r"(\d+)\s*导(?:设备|联)?"), ("sfreq", r"(?:设备[、，, ]*|采样率[为是 :：]*)(\d+(?:\.\d+)?)\s*[Hh][Zz]")):
        match = re.search(pattern, text or "")
        if match:
            claims[key] = float(match[1])
    items = workspace.inspect_session_input(sid)
    if not items:
        return None
    profile, aliases = intake_profile_v2(items, claims)
    aliases["record"] = {}
    for item, row in zip(items, profile["records"]):
        path = Path(item["path"])
        for token in (str(path), path.name, path.stem):
            aliases["record"].setdefault(token, row["record"])

    clean_req = re.sub(r"^\s*(?:&gt;|>)\s*", "", str(text or ""), flags=re.M).strip()
    declared = _declarations(clean_req)
    sessions = workspace.sessions
    with sessions._session_lock(sid):
        latest = sessions.get(sid)
        latest["draft"].update(
            intake_profile=profile,
            intake_aliases=aliases,
            pending_request=text,
            declared_semantics=declared,
            declaration_mount=latest["draft"].get("mount_id") or mount,
        )
        sessions._save(latest)

    decisions, blocked = _intake_decisions(items, profile, declared)
    intake_card_data = build_intake_card_data(items, profile, declared, decisions)
    triage = detect_triage_state(items, profile, declared)
    triage_card_id = None
    if triage["needs_triage"]:
        triage_card = {
            "card_id": new_id("CARD"),
            "job_id": None,
            "gate": "study_triage",
            "status": "pending",
            "proposal": {
                "action_label": tr("跳过缺文件并隔离码不一致记录，其余 {n} 条继续", n=len(triage["included"])),
                "reply_text": tr("缺文件的跳过，码不同的先隔离，其余照跑"),
                "excluded_records": [
                    {"record": e["record"], "reason": e.get("triage_reason") or "quarantined"}
                    for e in triage["mismatched"]
                ],
            },
            "evidence": {
                "unreadable": [{"record": e["record"], "display_name": e["display_name"], "reason": e.get("triage_reason")} for e in triage["unreadable"]],
                "mismatched": [{"record": e["record"], "display_name": e["display_name"], "reason": e.get("triage_reason")} for e in triage["mismatched"]],
                "included_count": len(triage["included"]),
                "unique_subjects": triage["unique_subjects"],
            },
        }
        sessions.set_card(sid, triage_card)
        triage_card_id = triage_card["card_id"]

    lines = [tr("已只读挂载 {total} 条记录并完成体检（可读 {ok} 条，受试者 {subs} 位）。",
                total=intake_card_data["total_records"],
                ok=intake_card_data["readable_count"],
                subs=len(intake_card_data["unique_subjects"]) or intake_card_data["readable_count"])]
    lines.extend(_declaration_reply(declared, profile))
    lines.extend(decisions)
    for item, row in zip(items, profile["records"]):
        if "channels" in row and row.get("claim_differences"):
            disp = record_display_name(item["path"])
            diffs = "；".join(f"{k}: 声明 {v['claimed']} / 实测 {v['observed']}" for k, v in row["claim_differences"].items())
            lines.append(tr("{record} 声明与实测差异：{differences}", record=disp, differences=diffs))
    return {
        "profile": profile,
        "reply": "\n".join(lines),
        "request": clean_req,
        "blocked": blocked,
        "needs_triage": triage["needs_triage"],
        "intake_card_data": intake_card_data,
        "triage_card_id": triage_card_id,
    }


def run_chat_turn(
    workspace,
    session_id: str,
    text: str,
    *,
    active_job_id: Any = _UNSET,
    active_card: str | None = None,
    use_model: bool | None = None,
    confirm: bool = False,
    default_channel: str | None = None,
    golden_store=None,
    viewing_artifact_id: str | None = None,
    on_status=None,
) -> dict[str, Any]:
    """Single shared conversational orchestrator entry for Desktop GUI and CLI."""
    from ..runtime.coordinator import SessionCoordinator
    control = SessionCoordinator(workspace, session_id)
    state = control.snapshot()
    if state.get("stop_requested") and text.strip() in {"接着跑", "续跑", "继续运行", "resume"}:
        jobs = control.resumable_jobs(workspace.store)
        if jobs:
            control.resume()
            workspace.sessions.add_message(session_id, "user", text)
            return {"ok": True, "mode": "pipeline_started", "llm_called": False, "session_id": session_id,
                    "reply": "从已保存的步骤继续。", "runs": [{"job_id": jid} for jid in jobs]}
        if state.get("deliverables"):
            control.resume()
            workspace.sessions.add_message(session_id, "user", text)
            return {"ok": True, "mode": "delivery_resumed", "session_id": session_id, "llm_called": False}
    session = workspace.sessions.get(session_id)
    runtime_v2 = os.environ.get("EEH_RUNTIME_V2") == "1" or state.get("planner_version") == 2
    stripped_cmd = str(text or "").strip()
    unified = state.get("planner_version") == 3 or session.get("draft_runtime_version") == 3 or os.environ.get("EEH_RUNTIME_V3") == "1"
    pending = state.get("proposed_plan")
    if unified and pending and stripped_cmd == "确认并启动 " + pending["id"]:
        from ..runtime.agent_loop import confirm_plan
        return confirm_plan(workspace, session_id, pending)
    if unified and state.get("followup_proposal") and stripped_cmd == "执行已确认方案 " + state["followup_proposal"]["id"]:
        from ..runtime.followup import turn
        return turn(workspace, session_id, text, use_model=False)
    if unified and use_model is not False and llm.is_configured():
        from ..runtime.unified_loop import run_turn
        return run_turn(workspace, session_id, text, on_status=on_status,
                        active_job_id=None if active_job_id is _UNSET else active_job_id,
                        viewing_artifact_id=viewing_artifact_id, default_channel=default_channel,
                        active_card=active_card)
    default_channel = default_channel or "Pz"
    runtime_v2 = runtime_v2 or unified
    if runtime_v2 and session.get("runs") and stripped_cmd.startswith("确认并启动 PLAN-"):
        msg = workspace.sessions.add_message(session_id, "user", text)
        notice = tr(
            "该方案已确认并创建了 {n} 条任务，无需重复启动。请直接处理下方待审卡片，或直接输入新的参数修改要求。",
            n=len(session.get("runs") or []),
        )
        ans = workspace.sessions.add_message(session_id, "agent", notice)
        return {
            "ok": True,
            "command": "chat",
            "session_id": session_id,
            "mode": "already_confirmed",
            "llm_called": False,
            "reply": notice,
            "user_message_id": msg["message_id"],
            "reply_message_id": ans["message_id"],
        }
    if runtime_v2 and session.get("runs"):
        from ..runtime.followup import turn
        result = turn(workspace,session_id,text,active=active_job_id,use_model=use_model)
        if result is not None:
            return result
    if runtime_v2 and not session.get("runs"):
        from ..runtime.agent_loop import plan_turn, confirm_plan
        pending = state.get("proposed_plan")
        if pending and text.strip() == "确认并启动 " + pending["id"]:
            return confirm_plan(workspace, session_id, pending)
        return plan_turn(workspace, session_id, text, use_model=use_model, on_status=on_status)
    def _emit(stage: str) -> None:
        if callable(on_status):
            try:
                on_status(stage)
            except Exception:
                pass

    use_zh_scope = bool(
        re.search(r"[\u4e00-\u9fff]", str(text or "")) and not os.environ.get(ENV_LANG)
    )
    ctx_mgr = source_language_scope() if use_zh_scope else nullcontext()
    with ctx_mgr:
        mounted = None
        premounted_intake = None
        cur_draft = workspace.sessions.get(session_id).get("draft") or {}
        # If the user already mounted a parent folder (e.g. test1) AND explicitly named a subfolder/file
        # strictly INSIDE that mounted sandbox (e.g. test1/队列A_有事件背景), narrow scope cleanly to that subfolder!
        if cur_draft.get("input") and not (workspace.sessions.get(session_id).get("runs") or []):
            from .planner import find_paths
            mounted_roots = [Path(p).resolve() for p in (cur_draft.get("worklist_paths") or [cur_draft["input"]]) if p]
            narrowed: list[str] = []
            for tok in find_paths(str(text or "").replace("`", '"')):
                cand = Path(tok.strip()).expanduser()
                if cand.is_absolute() and cand.exists():
                    rc = cand.resolve()
                    if any(rc != root and rc.is_relative_to(root) for root in mounted_roots):
                        if str(rc) not in narrowed:
                            narrowed.append(str(rc))
            if narrowed:
                workspace.sessions.update_draft(session_id, input=narrowed[0], worklist_paths=narrowed)
                cur_draft = workspace.sessions.get(session_id).get("draft") or {}
        if not cur_draft.get("input"):
            _emit(tr("正在扫描并只读体检输入数据…"))
            mounted = _mount_from_message(workspace, session_id, text)
        elif cur_draft.get("mount_id") and not cur_draft.get("intake_profile"):
            _emit(tr("正在只读体检已挂载的数据目录…"))
            prof_res = _profile_existing_mount(workspace, session_id, text)
            if prof_res is not None:
                if prof_res.get("blocked") or prof_res.get("needs_triage") or not prof_res.get("request"):
                    mounted = prof_res
                else:
                    premounted_intake = prof_res
        return _run_chat_turn_inner(
            workspace,
            session_id,
            text,
            active_job_id=active_job_id,
            active_card=active_card,
            use_model=use_model,
            confirm=confirm,
            default_channel=default_channel,
            golden_store=golden_store,
            viewing_artifact_id=viewing_artifact_id,
            mounted=mounted,
            premounted_intake=premounted_intake,
            on_status=_emit,
        )


def _run_chat_turn_inner(
    workspace,
    session_id: str,
    text: str,
    *,
    active_job_id: Any = _UNSET,
    active_card: str | None = None,
    use_model: bool | None = None,
    confirm: bool = False,
    default_channel: str = "Pz",
    golden_store=None,
    viewing_artifact_id: str | None = None,
    mounted=None,
    premounted_intake=None,
    on_status=None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    store: JobStore = workspace.store
    sess = workspace.sessions.get(session_id)
    runs = sess.get("runs") or []
    if active_job_id is _UNSET:
        origin_jid = runs[-1]["job_id"] if runs else None
    else:
        origin_jid = active_job_id
    if origin_jid and golden_store is not None and golden_store.exists(origin_jid) and not store.exists(origin_jid):
        origin_store = golden_store
    else:
        origin_store = store

    # Resolve cited references
    if active_card:
        if ":" in active_card:
            cj, ca = active_card.split(":", 1)
        else:
            cj, ca = active_card, ""
        cfg_c = store.load_config(cj) if store.exists(cj) else {}
        cited_refs = [{
            "job_id": cj,
            "store_root": str(store.root.resolve()),
            "artifact_id": ca,
            "subject_id": str((cfg_c.get("identity") or {}).get("subject_id") or ""),
        }]
    else:
        cited_refs = list((sess.get("draft") or {}).get("artifact_refs") or sess.get("artifact_refs") or [])

    active_context = None
    if origin_jid and origin_store.exists(origin_jid):
        cfg_act = origin_store.load_config(origin_jid) or {}
        active_context = {
            "job_id": origin_jid,
            "subject_id": str((cfg_act.get("identity") or {}).get("subject_id") or ""),
        }

    # 1. Local target conflict gate BEFORE any remote LLM call
    if conflict := detect_target_conflict(text, cited_refs, active_context=active_context):
        umsg = workspace.sessions.add_message(session_id, "user", text)
        choices_txt = "\n".join(f"- {c['label']}" for c in conflict["choices"])
        reply_text = f"{conflict['reason']}\n{choices_txt}"
        amsg = workspace.sessions.add_message(session_id, "agent", reply_text, kind="text", clarify_choices=conflict["choices"])
        return {
            "ok": True,
            "command": "chat",
            "session_id": session_id,
            "mode": "clarify",
            "llm_called": False,
            "provider": "rules",
            "model": "",
            "intent_origin": "local_gate",
            "user_message_id": umsg["message_id"],
            "reply_message_id": amsg["message_id"],
            "reply": reply_text,
            "choices": conflict["choices"],
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    # 2. Build ephemeral alias_map and strictly redacted context
    if origin_jid and origin_store.exists(origin_jid):
        redacted_hint, alias_map = project_redacted_context(
            origin_store, origin_jid, golden_store=golden_store, cited_refs=cited_refs, default_channel=default_channel,
        )
    else:
        alias_map = {}
        if cited_refs:
            c = cited_refs[-1]
            alias_map["cited_1"] = {
                "job_id": c.get("job_id") or "",
                "store_root": c.get("store_root") or str(store.root.resolve()),
                "artifact_id": c.get("artifact_id") or "",
                "subject_id": str(c.get("subject_id") or ""),
            }
        redacted_hint = {"available_channels": [], "default_channel": default_channel, "capabilities": project_capabilities({})}

    local_aliases = (sess.get("draft") or {}).get("intake_aliases", {})
    if local_aliases:
        alias_map["intake_labels"] = {alias: raw for kind, names in local_aliases.items() if kind != "record" for raw, alias in names.items()}
        alias_map["record_labels"] = local_aliases.get("record", {})
    prof_ev_codes: set[str] = set()
    for row in ((sess.get("draft") or {}).get("intake_profile") or {}).get("records") or []:
        prof_ev_codes.update(str(k) for k in (row.get("event_histogram") or {}).keys())
        prof_ev_codes.update(str(k) for k in (row.get("bookkeeping_candidates") or []))
    if prof_ev_codes:
        alias_map["known_event_codes"] = prof_ev_codes
    constraints = analyze_request_constraints(text, alias_map=alias_map)
    session_secrets = _collect_session_secrets(workspace, sess, origin_store=origin_store, origin_jid=origin_jid)
    sanitized_text = sanitize_outbound_text(text, alias_map=alias_map, session_secrets=session_secrets)

    model_configured = bool(llm.is_configured())
    should_use_model = model_configured if use_model is None else bool(use_model and model_configured)
    cfg_llm = llm.load_config() if model_configured else None
    model_name = str(getattr(cfg_llm, "model", "") or "")
    provider_name = _provider_name(cfg_llm) if should_use_model else "rules"

    umsg = workspace.sessions.add_message(session_id, "user", text)
    if premounted_intake and premounted_intake.get("intake_card_data"):
        workspace.sessions.add_message(
            session_id,
            "agent",
            premounted_intake["reply"],
            intake_profile=premounted_intake["profile"],
            intake_card_data=premounted_intake["intake_card_data"],
        )

    draft = sess['draft']
    declared = _registered_semantics(draft)
    profile = draft.get('intake_profile') or {}
    channels = {ch['channel'] for row in profile.get('records', []) for ch in row.get('channels', [])}
    query = _looks_like_declaration_query(sanitized_text, declared, channels)
    mismatch = _compare_declaration(text, declared) if query else ''
    # A new mount and a question about an existing declaration are read-only turns.
    readonly_turn = mounted is not None or query
    if mounted and (mounted['blocked'] or not mounted['request']):
        should_use_model = False
    start_requested = bool(profile and re.search(r'建(?:立|分析)?任务|建任务|创建.{0,12}任务|按.{0,12}方案.{0,6}(?:开始|执行|跑)', text))
    if not readonly_turn and declared and not constraints.get('read_only') and not constraints.get('forbidden_actions'):
        updates = _declarations(text)
        if any(updates.values()):
            with workspace.sessions._session_lock(session_id):
                latest = workspace.sessions.get(session_id)
                if latest['draft'].get('mount_id') != draft.get('mount_id'):
                    raise ValueError('study_mount_changed')
                declared = _merge_declarations(_registered_semantics(latest['draft']), updates)
                latest['draft']['declared_semantics'] = declared
                workspace.sessions._save(latest)

    # Local-Wizard-First: deterministic handling of intake triage replies (e.g. "X01 跳过，X02 先隔离，其余照跑")
    if not readonly_turn and profile and not runs and not constraints.get('read_only') and not constraints.get('forbidden_actions'):
        from ..application.wizard import build_erp_study_report_protocol, parse_triage_reply
        items_now = workspace.inspect_session_input(session_id)
        triage_reply = parse_triage_reply(text, items_now, profile, declared)
        if triage_reply is not None:
            # Resolve any pending study_triage card cleanly
            latest_sess = workspace.sessions.get(session_id)
            for c in latest_sess.get("pending_cards") or []:
                if c.get("gate") == "study_triage" and c.get("status") == "pending":
                    workspace.sessions.set_card(session_id, {
                        **c,
                        "status": "acted",
                        "receipt": {"card_id": c["card_id"], "gate": "study_triage", "decision": "accept", "review_level": "human_verified"},
                    })
            if triage_reply["missing_tasks"]:
                reply_txt = tr("已记录隔离名单（{m} 条）。请先补充以下任务的事件码含义：{tasks}。",
                               m=len(triage_reply["excluded_records"]),
                               tasks="、".join(triage_reply["missing_tasks"]))
                amsg = workspace.sessions.add_message(session_id, "agent", reply_txt)
                return {
                    "ok": True, "command": "chat", "session_id": session_id, "mode": "clarify",
                    "llm_called": False, "provider": "rules", "model": "", "intent_origin": "local_wizard",
                    "user_message_id": umsg["message_id"], "reply_message_id": amsg["message_id"],
                    "reply": reply_txt, "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                }
            compiled = dispatch_study_command(
                workspace,
                session_id,
                "compile.study",
                {"subjects": triage_reply["subjects"], "excluded_records": triage_reply["excluded_records"]},
                umsg["message_id"] + ":triage_compile",
            )
            if compiled.get("mode") != "study_spec":
                amsg = workspace.sessions.add_message(session_id, "agent", compiled["reply"])
                return {
                    **compiled, "command": "chat", "session_id": session_id, "llm_called": False,
                    "provider": "rules", "model": "", "intent_origin": "local_wizard",
                    "user_message_id": umsg["message_id"], "reply_message_id": amsg["message_id"],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                }
            if triage_reply["should_start"]:
                try:
                    explicit_args = _declared_settings(declared)
                except ValueError as exc:
                    reply_txt = compiled["reply"] + "\n" + tr("方案尚未创建，请明确这些参数：{fields}。", fields=str(exc))
                    amsg = workspace.sessions.add_message(session_id, "agent", reply_txt)
                    return {
                        "ok": True, "command": "chat", "session_id": session_id, "mode": "clarify",
                        "llm_called": False, "provider": "rules", "model": "", "intent_origin": "local_wizard",
                        "user_message_id": umsg["message_id"], "reply_message_id": amsg["message_id"],
                        "reply": reply_txt, "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                    }
                erp_proto = build_erp_study_report_protocol(declared, triage_reply["subjects"], text + "\n" + (draft.get("pending_request") or ""))
                if erp_proto and "study_report" not in explicit_args:
                    explicit_args["study_report"] = erp_proto
                if "epoch" not in explicit_args and erp_proto:
                    explicit_args["epoch"] = {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]}
                explicit_args.setdefault("review_gates", ["review_intake", "review_ica", "review_epochs"])
                res_start = _execute_start_pipeline(workspace, session_id, text, umsg["message_id"], explicit_args, origin_store, origin_jid)
                extra_meta = {"plan_summary_card": res_start["plan_summary_card"]} if res_start.get("plan_summary_card") else {}
                amsg = workspace.sessions.add_message(session_id, "agent", res_start["reply"], **extra_meta)
                return {
                    **res_start, "command": "chat", "session_id": session_id, "llm_called": False,
                    "provider": "rules", "model": "", "intent_origin": "local_wizard",
                    "user_message_id": umsg["message_id"], "reply_message_id": amsg["message_id"],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                }
            amsg = workspace.sessions.add_message(session_id, "agent", compiled["reply"])
            return {
                **compiled, "command": "chat", "session_id": session_id, "llm_called": False,
                "provider": "rules", "model": "", "intent_origin": "local_wizard",
                "user_message_id": umsg["message_id"], "reply_message_id": amsg["message_id"],
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
            }
    signal = start_requested or _has_eeg_task_signal(sanitized_text, alias_map=alias_map, declared=declared, channels=channels)
    if mounted and any(declared.values()):
        signal = True
    if mounted and not signal:
        # A generic follow-up on a fresh mount can use the safe profile alone.
        # Do not forward unrelated free text just because a file was attached.
        usable = sanitize_outbound_text(mounted["request"], alias_map=alias_map, session_secrets=session_secrets)
        if not re.search(r"[\w]", usable.replace("[REDACTED]", "")):
            should_use_model = False
        sanitized_text = ""
        signal = True
    if should_use_model and not signal:
        note = tr("未检测到明确的脑电分析或操作指令，已保留本地记录，本次未发送至模型。")
        amsg = workspace.sessions.add_message(session_id, "agent", note)
        return {
            "ok": True,
            "command": "chat",
            "session_id": session_id,
            "mode": "local_only",
            "llm_called": False,
            "provider": provider_name,
            "model": model_name,
            "intent_origin": "local_gate",
            "user_message_id": umsg["message_id"],
            "reply_message_id": amsg["message_id"],
            "reply": note,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    # Check if user explicitly mentions missing parameters -> prompt clarifying question cleanly
    if readonly_turn:
        session_summary = {"intake_profile": profile, "declared_semantics": declared}
    else:
        session_summary = _build_redacted_session_summary(
            workspace, session_id, origin_store=origin_store, origin_jid=origin_jid,
            redacted_ctx=redacted_hint, alias_map=alias_map, session_secrets=session_secrets,
        )

    intake_context = {"intake_profile": profile, "declared_semantics": declared,
                      "excluded_records": list(draft.get("excluded_records") or []),
                      "record_handles": [r['record'] for r in profile.get('records', []) if r.get('status') == 'readable'],
                      "next_tools": ["compose_analysis_plan", "compile_study_spec"]}
    if profile:
        session_summary.update(intake_context)
    llm_called = False
    planner_note = ""
    chosen_tool: tuple[str, dict[str, Any]] | None = None
    clarify_reply: str | None = None
    intent_origin = "rules"
    readonly_trace: list[tuple[str, dict[str, Any]]] = []

    if should_use_model:
        if callable(on_status):
            on_status(tr("正在调用模型 {model} 规划算子与交付清单…", model=model_name or "LLM"))
        try:
            outbound_messages: list[dict[str, Any]] = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"request": sanitized_text, "session_summary": session_summary, "context": redacted_hint},
                        ensure_ascii=False,
                    ),
                },
            ]
            tools = _MODEL_TOOLS
            if readonly_turn:
                tools = [t for t in tools if t['function']['name'] == 'inspect_intake']
                outbound_messages[0]['content'] = (
                    "This turn is read-only. Answer the user's question from the explicit declarations for each task "
                    "and measured intake profile. Do not change an event mapping or execute anything. "
                    "On first mount, briefly interpret the findings. The application will list missing decisions. "
                    "Local code renders all counts, measurements and pending decisions. Do not repeat tables, add decisions or guess meanings."
                )
            assert_redacted_payload({"messages": outbound_messages, "tools": tools})
            seen_readonly: set[str] = set()
            schema_retried = False
            max_steps = 4
            for step_idx in range(max_steps):
                llm_called = True
                # After repeated read-only calls on the final step, ask for a concise natural-language reply.
                use_tools = tools if step_idx < max_steps - 1 else None
                resp = llm.chat(
                    messages=outbound_messages,
                    tools=use_tools,
                    tool_choice="auto" if use_tools else None,
                )
                tcalls = resp.get("tool_calls") or []
                if tcalls:
                    # Acknowledge every parallel inspection with its own provider call ID.
                    inspections = [call for call in tcalls if (call.get('function') or {}).get('name') == 'inspect_intake']
                    if profile and len(inspections) == len(tcalls):
                        outbound_messages.append({'role': 'assistant', 'content': '', 'tool_calls': inspections})
                        for call in inspections:
                            outbound_messages.append({'role': 'tool', 'tool_call_id': call['id'], 'name': 'inspect_intake',
                                                      'content': json.dumps(intake_context, ensure_ascii=False)})
                        assert_redacted_payload(outbound_messages)
                        readonly_trace.append(('inspect_session_and_data', {}))
                        if readonly_turn or len(readonly_trace) > 1:
                            break
                        continue
                    if len(tcalls) > 1:
                        # Parallel writes have no defined dependency order. Request a serial plan.
                        outbound_messages.append({'role': 'user', 'content': 'Issue one action at a time, after inspections.'})
                        continue
                    call0 = tcalls[0]
                    fn = call0.get("function") or {}
                    tname = str(fn.get("name") or "")
                    call_id = str(call0.get("id") or f"call_{step_idx}")
                    try:
                        raw_args = (
                            json.loads(fn.get("arguments") or "{}")
                            if isinstance(fn.get("arguments"), str)
                            else dict(fn.get("arguments") or {})
                        )
                        if readonly_turn and tname != 'inspect_intake':
                            break
                        if tname == "submit_intent":
                            mapped_name, mapped_args = _map_submit_intent_to_tool(raw_args, default_channel)
                            chosen_tool = (mapped_name, mapped_args)
                            intent_origin = "model"
                            break
                        if tname == "inspect_intake":
                            scope = raw_args.get("scope")
                            tname = {"diagnose":"diagnose_or_compare", "compare":"diagnose_or_compare", "capabilities":"list_capabilities_and_docs"}.get(scope,"inspect_session_and_data")
                            raw_args = {"mode":scope} if scope in {"compare","diagnose"} else {}
                        elif tname == "apply_template":
                            tname = {"fork":"propose_fork_patch", "review":"open_or_guide_review"}.get(raw_args.pop("operation", "start"),"start_pipeline")
                        elif tname == "run_measure":
                            tname = "run_append_analysis"
                        elif tname == "compose_analysis_plan":
                            from ..application.plan_composer import normalize_plan_spec
                            normalize_plan_spec(raw_args, text=text)
                        if tname not in _LEGACY_TOOL_NAMES and tname not in _SEAM_COMMANDS:
                            raise ValueError(f"Unknown model tool: {tname}")
                    except (ValueError, KeyError, json.JSONDecodeError) as schema_exc:
                        if not schema_retried:
                            schema_retried = True
                            outbound_messages.append({
                                "role": "user",
                                "content": f"Schema error ({schema_exc}). Retry once using declared tools or submit_intent.",
                            })
                            continue
                        raise

                    # Bounded multi-step ReAct loop: feed read-only tool outputs back to the LLM
                    # instead of terminating the turn with a raw machine status dump!
                    if tname in _READ_ONLY_TOOLS:
                        sig = f"{tname}:{json.dumps(raw_args, sort_keys=True, ensure_ascii=False)}"
                        if sig in seen_readonly:
                            break
                        seen_readonly.add(sig)
                        readonly_trace.append((tname, raw_args))
                        ro_raw = json.dumps(session_summary, ensure_ascii=False) if readonly_turn else _run_readonly_tool_text(
                            tname,
                            raw_args,
                            workspace=workspace,
                            session_id=session_id,
                            origin_store=origin_store,
                            origin_jid=origin_jid,
                            redacted_hint=redacted_hint,
                        )
                        ro_safe = sanitize_outbound_text(ro_raw, alias_map=alias_map, session_secrets=session_secrets) or "ok"
                        outbound_messages.append({
                            "role": "assistant",
                            "content": sanitize_outbound_text(str(resp.get("content") or ""), alias_map=alias_map, session_secrets=session_secrets),
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": fn["name"],
                                        "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}),
                                    },
                                }
                            ],
                        })
                        outbound_messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": fn["name"],
                            "content": ro_safe[:1500],
                        })
                        assert_redacted_payload({"messages": outbound_messages})
                        intent_origin = "model"
                        continue

                    if tname == "open_or_guide_review" and not re.search(r"复核|审签|打开|进入|review|gate", text, re.I):
                        rule_cand = _offline_select_tool(
                            text, session_summary=session_summary, origin_jid=origin_jid, origin_store=origin_store, default_ch=default_channel,
                        )
                        if rule_cand[0] == "propose_fork_patch":
                            chosen_tool = rule_cand
                            intent_origin = "model"
                            break

                    chosen_tool = (tname, raw_args)
                    intent_origin = "model"
                    break
                else:
                    content_txt = str(resp.get("content") or "").strip()
                    if content_txt:
                        clarify_reply = content_txt
                        intent_origin = "model"
                    break
        except (llm.LLMError, TimeoutError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
            planner_note = tr("模型不可用，已回退至本地规则。") + f" ({type(exc).__name__})"
            chosen_tool = None
            clarify_reply = None

    if readonly_turn:
        parts = [mounted['reply']] if mounted else []
        if mismatch:
            parts.append(mismatch)
        elif clarify_reply and not mounted:
            parts.append(clarify_reply)
        elif query and not mounted:
            parts.extend(_declaration_reply(declared, profile))
        if planner_note:
            parts.append(planner_note)
        reply = "\n".join(parts)
        metadata = {}
        if mounted:
            metadata["intake_profile"] = profile
            if mounted.get("intake_card_data"):
                metadata["intake_card_data"] = mounted["intake_card_data"]
            if mounted.get("triage_card_id"):
                metadata["triage_card_id"] = mounted["triage_card_id"]
        amsg = workspace.sessions.add_message(session_id, "agent", reply, **metadata)
        return {"ok": True, "command": "chat", "session_id": session_id,
                "mode": "intake_profile" if mounted else "clarify", "llm_called": llm_called,
                "provider": provider_name if llm_called else "rules", "model": model_name if llm_called else "",
                "intent_origin": intent_origin if llm_called else "local_gate", "user_message_id": umsg["message_id"],
                "reply_message_id": amsg["message_id"], "elapsed_ms": round((time.monotonic()-t0)*1000, 1),
                "reply": reply, **metadata}

    # If the model only ran read-only tool(s) and stopped without a text reply or action tool,
    # check whether the user explicitly asked for a missing-param question or concrete action
    # instead of parroting the raw inspection dump.
    if chosen_tool is None and clarify_reply is None and readonly_trace:
        if q := _missing_params_question(text, session_summary, session_summary.get("active_record") or {}):
            clarify_reply = q
        else:
            rule_candidate = _offline_select_tool(
                text, session_summary=session_summary, origin_jid=origin_jid, origin_store=origin_store, default_ch=default_channel,
            )
            if rule_candidate[0] != "inspect_session_and_data":
                chosen_tool = rule_candidate
            else:
                chosen_tool = readonly_trace[-1]

    if start_requested and not readonly_turn and not constraints.get('read_only') and not constraints.get('forbidden_actions'):
        if chosen_tool is None or chosen_tool[0] != 'compose_analysis_plan':
            from ..application.plan_composer import parse_general_intent_spec
            composed_cand = None if runs else parse_general_intent_spec(text, profile, declared)
            if composed_cand is not None:
                chosen_tool = ('compose_analysis_plan', composed_cand)
            else:
                supplied = chosen_tool[1] if chosen_tool and chosen_tool[0] == 'start_pipeline' else {}
                chosen_tool = ('start_pipeline', supplied)
        clarify_reply = None
    if clarify_reply is not None and chosen_tool is None:
        # Handle pure-text clarifying response from LLM while checking read-only constraints
        if constraints.get("forbidden_actions") or (constraints.get("read_only") and not constraints.get("proposal_only")):
            res = _resolve_restricted_view_shared(
                workspace, store, session_id, text, umsg_id=umsg["message_id"],
                origin_store=origin_store, origin_jid=origin_jid, alias_map=alias_map,
                constraints=constraints, default_ch=default_channel, planner_note=planner_note, golden_store=golden_store,
            )
            return {**res, "command": "chat", "llm_called": llm_called, "provider": provider_name, "model": model_name, "intent_origin": intent_origin, "elapsed_ms": round((time.monotonic() - t0) * 1000, 1)}
        items_local = workspace.inspect_session_input(session_id) if profile else []
        readable_reply = _dealias_inbound_reply(clarify_reply, items_local, profile)
        choices = _extract_clarify_choices(readable_reply, items_local, profile)
        extra_c = {"clarify_choices": choices} if choices else {}
        amsg = workspace.sessions.add_message(session_id, "agent", readable_reply, **extra_c)
        return {
            "ok": True,
            "command": "chat",
            "session_id": session_id,
            "mode": "clarify",
            "llm_called": llm_called,
            "provider": provider_name,
            "model": model_name,
            "intent_origin": intent_origin,
            "reply": readable_reply,
            **({"choices": choices} if choices else {}),
            "user_message_id": umsg["message_id"],
            "reply_message_id": amsg["message_id"],
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    # Check missing params question in offline/fallback mode if not resolved by LLM
    if chosen_tool is None:
        if constraints.get("forbidden_actions") or (constraints.get("read_only") and not constraints.get("proposal_only")):
            res = _resolve_restricted_view_shared(
                workspace, store, session_id, text, umsg_id=umsg["message_id"],
                origin_store=origin_store, origin_jid=origin_jid, alias_map=alias_map,
                constraints=constraints, default_ch=default_channel, planner_note=planner_note, golden_store=golden_store,
            )
            return {**res, "command": "chat", "llm_called": llm_called, "provider": provider_name, "model": model_name, "intent_origin": "local_gate", "elapsed_ms": round((time.monotonic() - t0) * 1000, 1)}
        from ..application.plan_composer import parse_general_intent_spec
        composed_fallback = None if runs else parse_general_intent_spec(text, profile, declared)
        if composed_fallback is not None:
            chosen_tool = ("compose_analysis_plan", composed_fallback)
        else:
            if q := _missing_params_question(text, session_summary, session_summary.get("active_record") or {}):
                amsg = workspace.sessions.add_message(session_id, "agent", q)
                return {
                    "ok": True,
                    "command": "chat",
                    "session_id": session_id,
                    "mode": "clarify",
                    "llm_called": llm_called,
                    "provider": provider_name,
                    "model": model_name,
                    "intent_origin": "rules",
                    "reply": q,
                    "user_message_id": umsg["message_id"],
                    "reply_message_id": amsg["message_id"],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                }
            chosen_tool = _offline_select_tool(
                text, session_summary=session_summary, origin_jid=origin_jid, origin_store=origin_store, default_ch=default_channel,
            )

    tname, targs = chosen_tool
    try:
        out = _execute_tool_call(
            tname,
            targs,
            ws=workspace,
            store=store,
            sid=session_id,
            text=text,
            umsg_id=umsg["message_id"],
            origin_store=origin_store,
            origin_jid=origin_jid,
            golden_store=golden_store,
            alias_map=alias_map,
            redacted_hint=redacted_hint,
            constraints=constraints,
            default_ch=default_channel,
            confirm=confirm,
            planner_note=planner_note,
        )
    except (IntentError, ValueError, OSError) as exc:
        err_txt = f"{planner_note}\n{exc}".strip() if planner_note else str(exc)
        amsg = workspace.sessions.add_message(session_id, "agent", err_txt)
        # Missing-information errors are legitimate questions, not failures: surface them as clarify.
        clarify_codes = {
            "insufficient_conditions",
            "unknown_condition",
            "missing_epochs",
            "invalid_target_ref",
            "no_op_patch",
        }
        code = getattr(exc, "reason_code", "") or getattr(exc, "code", "") or getattr(exc, "intent_code", "")
        is_clarify = str(code) in clarify_codes
        return {
            "ok": is_clarify,
            "command": "chat",
            "session_id": session_id,
            "mode": "clarify" if is_clarify else "compile_error",
            "llm_called": llm_called,
            "provider": provider_name,
            "model": model_name,
            "intent_origin": intent_origin,
            "error": err_txt,
            "reply": err_txt,
            "user_message_id": umsg["message_id"],
            "reply_message_id": amsg["message_id"],
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    return {
        "ok": out.get("ok", True),
        "command": "chat",
        "session_id": session_id,
        "llm_called": llm_called,
        "provider": provider_name,
        "model": model_name,
        "intent_origin": intent_origin,
        "tool": tname,
        "planner_note": planner_note,
        **out,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
    }
