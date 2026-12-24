# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Deterministic local wizard helpers for intake triage, study compilation, and human-readable summaries."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

from ..i18n import tr

_GENERIC_STEMS = {"record", "data", "eeg", "raw", "recording", "signal"}
_TASK_TOKEN_RE = re.compile(r"(?:^|[_\-/\\\s])(1[ -]?back|go[_\-/ ]?no[_\-/ ]?go|gonogo|mi|motor[_\- ]?imagery)(?:$|[_\-/\\\s])", re.I)
_SUBJ_PREFIX_RE = re.compile(r"^([A-Za-z]{1,6}[-_]?\d{1,4})(?:[_\- ](.+))?$")


def normalize_task_name(value: str) -> str:
    low = re.sub(r"[ _/\-]", "", str(value or "").strip().lower())
    if low in {"1back", "oneback"}:
        return "1back"
    if low in {"gonogo", "go_nogo"}:
        return "gonogo"
    if low in {"mi", "motorimagery", "运动想象"}:
        return "运动想象"
    return low


def infer_subject_and_task(path_str: str) -> tuple[str, str]:
    """Infer (subject_id, normalized_task) from a recording path without hardcoding cohort names."""
    p = Path(str(path_str or ""))
    stem = p.stem
    base_stem = re.sub(r"(?:[-_](?:raw|epo|eeg|clean|ica))$", "", stem, flags=re.I)
    parent = p.parent.name if p.parent and p.parent.name else ""
    grandparent = p.parent.parent.name if p.parent and p.parent.parent and p.parent.parent.name else ""

    token = parent if base_stem.lower() in _GENERIC_STEMS and parent else stem
    task = ""
    subj = token

    # Check token itself, e.g. S01_1back, S02_gonogo, sub-01_task-1back
    # BIDS entities and named subject/task directories also cover unseen paradigms.
    bids = re.search(r"(?:^|_)sub-([A-Za-z0-9]+)(?:_.*)?_task-([A-Za-z0-9]+)(?:_|$)", stem, re.I)
    if bids:
        return "sub-" + bids[1], normalize_task_name(bids[2])
    if base_stem.lower() in _GENERIC_STEMS and _SUBJ_PREFIX_RE.fullmatch(grandparent) and parent:
        return grandparent, normalize_task_name(parent)
    m_task = _TASK_TOKEN_RE.search(token)
    if m_task:
        task = normalize_task_name(m_task.group(1))
        stripped = _TASK_TOKEN_RE.sub(" ", token).strip(" _-")
        if stripped:
            subj = stripped
    else:
        # Check parent / grandparent folders for task label (e.g. 1back/S01/record.cdt or S01/1back/record.cdt)
        for folder in (parent, grandparent):
            mt = _TASK_TOKEN_RE.search(folder)
            if mt:
                task = normalize_task_name(mt.group(1))
                break

    # If folder structure is S01/1back/record.cdt where parent was task name
    if normalize_task_name(subj) == task and grandparent:
        subj = grandparent

    m_sub = _SUBJ_PREFIX_RE.match(subj)
    if m_sub:
        subj = m_sub.group(1)
    return subj or stem or "REC", task


def record_display_name(path_str: str, *, task: str | None = None, subject_id: str | None = None) -> str:
    """Human-readable label for a recording (e.g. 'A01', 'S01 · 1-back') instead of bare 'record.cdt'."""
    inf_subj, inf_task = infer_subject_and_task(path_str)
    subj = str(subject_id or "").strip() or inf_subj
    tsk = normalize_task_name(task or inf_task)
    pretty_task = {"1back": "1-back", "gonogo": "Go/NoGo", "运动想象": "运动想象"}.get(tsk, tsk)
    if pretty_task and pretty_task.lower() not in subj.lower():
        return f"{subj} · {pretty_task}"
    return subj


def collect_response_codes(declared: dict[str, Any] | None) -> set[str]:
    """Collect all event codes explicitly declared as response/ignored/excluded markers across any task."""
    out: set[str] = set()
    for mapping in ((declared or {}).get("event_map") or {}).values():
        if not isinstance(mapping, dict):
            continue
        for code, label in mapping.items():
            if str(label or "").strip().lower() in {
                "response", "button", "keypress", "按键", "响应", "按键响应码",
                "excluded", "ignored", "bookkeeping", "cue", "不用", "排除", "记账码", "执行提示",
            }:
                out.add(str(code))
    for c in (declared or {}).get("excluded_codes") or []:
        out.add(str(c))
    return out


def _experimental_codes(row: dict[str, Any], response_codes: set[str]) -> set[str]:
    hist = row.get("event_histogram") or {}
    bookkeeping = {str(c) for c in (row.get("bookkeeping_candidates") or [])}
    return {str(c) for c in hist.keys()} - bookkeeping - response_codes


def detect_triage_state(
    items: list[dict[str, Any]],
    profile: dict[str, Any],
    declared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically split mounted records into unreadable, code/schema-mismatched, and clean included sets."""
    declared = declared or {}
    records = profile.get("records") or []
    response_codes = collect_response_codes(declared)
    declared_sets: dict[str, set[str]] = {}
    for task, mapping in (declared.get("event_map") or {}).items():
        if not isinstance(mapping, dict) or not mapping:
            continue
        clean_codes = {str(k) for k, v in mapping.items() if str(v).lower() not in {"response", "button"}}
        if clean_codes:
            declared_sets[normalize_task_name(task)] = clean_codes

    readable_rows = [r for r in records if "event_histogram" in r]
    cohort_counts = Counter(frozenset(_experimental_codes(r, response_codes)) for r in readable_rows)
    common = cohort_counts.most_common(1)

    unreadable: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    included: list[dict[str, Any]] = []

    for item, row in zip(items, records):
        if item.get("object_type") in {"metrics", "table", "companion", "events_only"}:
            continue
        rec = row["record"]
        path_str = str(item.get("path") or "")
        subj, task = infer_subject_and_task(path_str)
        disp = record_display_name(path_str, task=task, subject_id=subj)
        entry = {
            "record": rec,
            "path": path_str,
            "subject_id": subj,
            "task": task,
            "display_name": disp,
            "status": item.get("status"),
            "reason": item.get("reason") or "",
            "n_channels": row.get("n_channels"),
            "scalp_count": row.get("scalp_count"),
            "sfreq": row.get("sfreq"),
            "dc_only_blocking": bool(row.get("dc_only_blocking")),
            "baseline_drift": bool(row.get("baseline_drift")),
            "dc_offset_mv": row.get("dc_offset_mv"),
        }
        if item.get("status") != "readable":
            p = Path(path_str)
            if p.suffix.lower() == ".cdt" and item.get("status") == "missing_companion" and not any(
                Path(c).suffix.lower() in {".dpa", ".dpo"} for c in (item.get("companions") or [])
            ):
                entry["triage_reason"] = tr("缺少 .dpa/.dpo 参数文件，无法读取")
            else:
                entry["triage_reason"] = str(item.get("reason") or item.get("status") or tr("无法读取"))
            unreadable.append(entry)
            continue

        if "event_histogram" in row:
            observed = _experimental_codes(row, response_codes)
            candidates: list[set[str]] = []
            if task and task in declared_sets:
                candidates = [declared_sets[task]]
            elif declared_sets:
                candidates = list(declared_sets.values())
            elif common and common[0][1] > len(readable_rows) / 2:
                candidates = [set(common[0][0])]
            known = set().union(*candidates) if candidates else set()
            extra = observed - known if known else set()
            if known and extra and (len(cohort_counts) > 1 or observed.isdisjoint(known)):
                entry["observed_codes"] = sorted(observed)
                entry["extra_codes"] = sorted(extra)
                entry["expected_codes"] = sorted(known)
                entry["triage_reason"] = tr(
                    "事件码 {actual} 与队列口径 {expected} 不一致",
                    actual="/".join(sorted(extra)),
                    expected="/".join(sorted(known)),
                )
                mismatched.append(entry)
                continue

        included.append(entry)

    # Group included by subject_id
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for ent in included:
        by_subject.setdefault(ent["subject_id"], []).append(ent)

    unique_tasks = sorted({e["task"] for e in included if e["task"]})
    return {
        "unreadable": unreadable,
        "mismatched": mismatched,
        "included": included,
        "by_subject": by_subject,
        "unique_subjects": sorted(by_subject.keys()),
        "unique_tasks": unique_tasks,
        "needs_triage": bool(unreadable or mismatched),
    }


def build_intake_card_data(
    items: list[dict[str, Any]],
    profile: dict[str, Any],
    declared: dict[str, Any] | None,
    decisions: list[str],
) -> dict[str, Any]:
    """Build structured, human-readable intake summary data for the GUI IntakeSummaryCard."""
    triage = detect_triage_state(items, profile, declared)
    missing_by_rec = (profile.get("drift") or {}).get("missing_channels_by_record") or {}
    response_codes = collect_response_codes(declared)
    rows_out: list[dict[str, Any]] = []
    for item, row in zip(items, profile.get("records") or []):
        rec = row["record"]
        path_str = str(item.get("path") or "")
        subj, task = infer_subject_and_task(path_str)
        disp = record_display_name(path_str, task=task, subject_id=subj)
        exp_codes = sorted(_experimental_codes(row, response_codes)) if "event_histogram" in row else []
        rows_out.append({
            "record": rec,
            "display_name": disp,
            "object_type": item.get("object_type") or "raw",
            "subject_id": subj,
            "task": task,
            "status": item.get("status") or row.get("status") or "unknown",
            "reason": item.get("reason") or "",
            "n_channels": row.get("n_channels"),
            "scalp_count": row.get("scalp_count"),
            "mastoid_channels": list(row.get("mastoid_channels") or []),
            "no_position_channels": list(row.get("no_position_channels") or []),
            "aux_channels": list(row.get("aux_channels") or []),
            "trigger_channels": list(row.get("trigger_channels") or []),
            "sfreq": row.get("sfreq"),
            "duration_s": round(float(row.get("duration_s") or 0.0), 1) if row.get("duration_s") is not None else None,
            "event_histogram": dict(row.get("event_histogram") or {}),
            "experimental_codes": exp_codes,
            "bookkeeping_candidates": list(row.get("bookkeeping_candidates") or []),
            "missing_channels": list(missing_by_rec.get(rec) or []),
            "claim_differences": dict(row.get("claim_differences") or {}),
            "dc_only_blocking": bool(row.get("dc_only_blocking")),
            "baseline_drift": bool(row.get("baseline_drift")),
            "dc_offset_mv": row.get("dc_offset_mv"),
            "qc_status": row.get("qc_status") or "",
        })
    raw_rows = [r for r in rows_out if r.get("object_type") not in {"metrics", "table", "companion", "events_only"}]
    non_raw_count = len(rows_out) - len(raw_rows)
    return {
        "total_records": len(raw_rows) if raw_rows else len(rows_out),
        "non_eeg_count": non_raw_count,
        "readable_count": sum(1 for r in (raw_rows or rows_out) if r["status"] == "readable"),
        "unreadable_count": len(triage["unreadable"]),
        "mismatched_count": len(triage["mismatched"]),
        "included_count": len(triage["included"]),
        "unique_subjects": triage["unique_subjects"],
        "unique_tasks": triage["unique_tasks"],
        "rows": rows_out,
        "decisions": list(decisions),
        "drift": dict(profile.get("drift") or {}),
        "needs_triage": triage["needs_triage"],
    }


def _task_event_map_from_declared(declared: dict[str, Any], task: str, fallback_codes: list[str] | None = None) -> dict[str, list[str]]:
    """Build {condition_label: [code, ...]} for a given task from declared_semantics, excluding response codes."""
    raw_map = (declared.get("event_map") or {}).get(task) or (declared.get("event_map") or {}).get("") or {}
    if not raw_map and len(declared.get("event_map") or {}) == 1:
        raw_map = next(iter((declared.get("event_map") or {}).values()))
    conds: dict[str, list[str]] = {}
    for code, label in raw_map.items():
        lbl = str(label or "").strip()
        if not lbl or lbl.lower() in {"response", "button", "keypress", "按键", "响应"}:
            continue
        conds.setdefault(lbl, []).append(str(code))
    return conds


def build_study_subjects_from_triage(
    triage: dict[str, Any],
    declared: dict[str, Any],
    *,
    exclude_handles: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Build (subjects, excluded_records, missing_tasks) ready for compile.study."""
    excluded_list: list[dict[str, str]] = []
    exclude_handles = set(exclude_handles or set())
    for ent in triage["mismatched"]:
        if ent["record"] in exclude_handles or not exclude_handles:
            excluded_list.append({"record": ent["record"], "reason": ent.get("triage_reason") or "quarantined"})
    for ent in triage["included"]:
        if ent["record"] in exclude_handles:
            excluded_list.append({"record": ent["record"], "reason": "excluded_by_user"})

    excluded_set = {e["record"] for e in excluded_list}
    subjects: list[dict[str, Any]] = []
    missing_tasks: list[str] = []

    all_readable_included = [e for e in triage["included"] if e["record"] not in excluded_set]
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for ent in all_readable_included:
        by_subj.setdefault(ent["subject_id"], []).append(ent)

    for sid, entries in sorted(by_subj.items()):
        tasks_payload = []
        for ent in entries:
            tsk = ent["task"] or (triage["unique_tasks"][0] if len(triage["unique_tasks"]) == 1 else "default")
            emap = _task_event_map_from_declared(declared, tsk)
            if not emap:
                if tsk not in missing_tasks:
                    missing_tasks.append(tsk)
                continue
            tasks_payload.append({
                "task": tsk,
                "record": ent["record"],
                "event_map": emap,
            })
        if tasks_payload:
            subjects.append({"id": sid, "tasks": tasks_payload})
    return subjects, excluded_list, missing_tasks


def build_erp_study_report_protocol(
    declared: dict[str, Any],
    subjects: list[dict[str, Any]],
    text: str = "",
) -> dict[str, Any] | None:
    """Construct a dual-task / multi-condition ERP study_report protocol when tasks have 2-condition pairs."""
    task_maps: dict[str, dict[str, list[str]]] = {}
    for sub in subjects:
        for t in sub.get("tasks") or []:
            task_maps.setdefault(t["task"], t["event_map"])
    if not task_maps:
        return None
    # Only auto-build ERP study_report when tasks look like cognitive ERP (1back/gonogo/match/nogo) or multi-task
    is_erp = any(t in {"1back", "gonogo"} for t in task_maps) or any(
        {"match", "nonmatch"} <= set(m.keys()) or {"go", "nogo"} <= set(m.keys())
        for m in task_maps.values()
    )
    if not is_erp:
        return None

    # Parse optional time window (ms) and channels from text
    win_m = re.search(r"(\d{2,4})\s*[~～–—-]\s*(\d{2,4})\s*ms", text, re.I)
    if win_m:
        w_lo, w_hi = float(win_m.group(1)) / 1000.0, float(win_m.group(2)) / 1000.0
    else:
        w_lo, w_hi = 0.25, 0.40
    roi_channels = [ch for ch in ("Fz", "Cz", "Pz", "FCz", "CPz") if re.search(rf"(?<![A-Za-z]){ch}(?![A-Za-z])", text)]
    if not roi_channels:
        roi_channels = ["Fz", "Cz", "Pz"]

    tasks_proto: dict[str, Any] = {}
    for tname, emap in task_maps.items():
        keys = list(emap.keys())
        if {"nonmatch", "match"} <= set(keys):
            pair = ["nonmatch", "match"]
            win_name = "p3_window"
        elif {"nogo", "go"} <= set(keys):
            pair = ["nogo", "go"]
            win_name = "n2_p3_window"
        elif len(keys) >= 2:
            pair = keys[:2]
            win_name = "target_window"
        else:
            continue
        tasks_proto[tname] = {
            "conditions": pair,
            "channels": roi_channels,
            "windows": {win_name: [w_lo, w_hi]},
            "n_permutations": 1000,
        }
    if not tasks_proto:
        return None
    return {"tasks": tasks_proto, "n_permutations": 1000}


_TRIAGE_SKIP_RE = re.compile(r"跳过|放一边|隔离|排除|剔除|忽略|不要|暂不|先放|只跑|其余|剩下|照跑", re.I)
_START_EXEC_RE = re.compile(r"照跑|开始|继续|执行|开跑|建(?:立|分析)?任务|创建.{0,10}任务|确认并开始|跑吧|run|proceed|start", re.I)


def parse_triage_reply(
    text: str,
    items: list[dict[str, Any]],
    profile: dict[str, Any],
    declared: dict[str, Any],
) -> dict[str, Any] | None:
    """Detect whether the user is answering an intake triage question (e.g. skip X01, quarantine X02, run the rest)."""
    triage = detect_triage_state(items, profile, declared)
    if not triage["needs_triage"]:
        return None
    if not _TRIAGE_SKIP_RE.search(text or ""):
        return None

    # Check if user specifically named certain subjects/handles to exclude, plus always exclude unreadable & mismatched
    exclude_handles: set[str] = {e["record"] for e in triage["mismatched"]}
    mentioned = set(re.findall(r"\b([A-Za-z]{1,4}\d{1,3}|REC-\d+)\b", text.upper()))
    for ent in triage["included"]:
        if ent["record"].upper() in mentioned or ent["subject_id"].upper() in mentioned:
            # Only exclude if text explicitly associates this token with skip/exclude/quarantine
            if re.search(rf"{re.escape(ent['subject_id'])}[^。；;\n]{{0,12}}(?:跳过|隔离|放一边|排除)", text, re.I):
                exclude_handles.add(ent["record"])

    subjects, excluded_records, missing_tasks = build_study_subjects_from_triage(
        triage, declared, exclude_handles=exclude_handles
    )
    if not subjects and not missing_tasks:
        return None

    should_start = bool(_START_EXEC_RE.search(text or ""))
    return {
        "triage": triage,
        "subjects": subjects,
        "excluded_records": excluded_records,
        "missing_tasks": missing_tasks,
        "should_start": should_start,
    }


def resting_window_summary(spec):
    settings = spec.get("resting") or {}
    return tr("连续滑窗 {seconds} s，重叠 {overlap}%", seconds=f"{settings.get('win_len_s', 2):g}",
              overlap=f"{100 * settings.get('overlap', 0.5):g}")


def format_human_plan_summary(
    store,
    runs: list[dict[str, Any]],
    *,
    excluded_records: list[dict[str, Any]] | None = None,
    inspections: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Format a concise, readable Chinese execution plan receipt (no raw JSON dumps) plus card payload."""
    excluded_records = list(excluded_records or [])
    by_rec = {f"REC-{i}": item for i, item in enumerate(inspections or [], 1)}

    run_rows: list[dict[str, Any]] = []
    unique_subjects: set[str] = set()
    unique_tasks: set[str] = set()
    sample_cfg: dict[str, Any] = {}

    for run in runs:
        jid = run["job_id"]
        cfg = store.load_config(jid) or {}
        if not sample_cfg:
            sample_cfg = cfg
        ident = cfg.get("identity") or {}
        sid = str(ident.get("subject_id") or "")
        tsk = str(cfg.get("task") or "")
        disp = record_display_name(run.get("input_root") or "", task=tsk, subject_id=sid)
        if sid:
            unique_subjects.add(sid)
        else:
            unique_subjects.add(disp.split(" · ")[0])
        if tsk:
            unique_tasks.add(tsk)
        run_rows.append({
            "job_id": jid,
            "display_name": disp,
            "subject_id": sid or disp,
            "task": tsk,
            "conditions": dict((cfg.get("intake") or {}).get("conditions") or {}),
        })

    filt = sample_cfg.get("filter") or {}
    notch = sample_cfg.get("notch") or []
    resample = sample_cfg.get("resample")
    ref = sample_cfg.get("reference") or "average"
    excl = sample_cfg.get("exclude_from_eeg") or sample_cfg.get("drop_channels") or []
    branches = sample_cfg.get("epoch_branches") or []
    epoch = sample_cfg.get("epoch") or {}
    qc_uv = sample_cfg.get("epoch_qc_uv")

    param_bits: list[str] = []
    if filt.get("l_freq") is not None or filt.get("h_freq") is not None:
        param_bits.append(tr("带通 {lo}–{hi} Hz", lo=f"{float(filt.get('l_freq') or 0):g}", hi=f"{float(filt.get('h_freq') or 0):g}"))
    if notch:
        param_bits.append(tr("陷波 {hz} Hz", hz="/".join(f"{float(v):g}" for v in notch)))
    if resample:
        param_bits.append(tr("重采样 {hz} Hz", hz=f"{float(resample):g}"))
    ref_label = tr("平均参考") if ref == "average" else (tr("乳突参考") if ref in {"mastoids", "linked_mastoids"} else str(ref))
    param_bits.append(ref_label)
    if excl:
        param_bits.append(tr("排除非头皮/辅助导 {n} 导", n=len(excl)))
    from .ica_spec import format_ica_spec_brief
    steps = {s.name for s in store.load_plan(runs[0]["job_id"]).steps} if runs else set()
    if "ica_review" in steps:
        param_bits.append(format_ica_spec_brief(sample_cfg))
    if sample_cfg.get("wideband_ica_anchor") and sample_cfg.get("wideband_filter") and filt.get("l_freq") is not None and filt.get("h_freq") is not None:
        wb = sample_cfg["wideband_filter"]
        param_bits.append(
            tr(
                "ICA 在 {wlo}–{whi} Hz 拟合，分析回到 {alo}–{ahi} Hz",
                wlo=f"{float(wb['l_freq']):g}",
                whi=f"{float(wb['h_freq']):g}",
                alo=f"{float(filt['l_freq']):g}",
                ahi=f"{float(filt['h_freq']):g}",
            )
        )
    down = set(sample_cfg.get("downstream_analyses") or [])
    if "erp" in down:
        agg_mode = str((sample_cfg.get("erp") or {}).get("aggregator") or sample_cfg.get("evoked_aggregator") or "kde")
        agg_label = {"kde": tr("KDE 稳健均值（默认开，可切回算术平均）"), "mean": tr("算术平均"), "trimmed_mean": tr("截尾均值")}.get(agg_mode, agg_mode)
        param_bits.append(tr("ERP 聚合：{mode}", mode=agg_label))
    if "mi_erd_ers" in down:
        mi_robust = bool((sample_cfg.get("mi") or {}).get("robust_trials", True))
        param_bits.append(tr("ERD/ERS 试次稳健：{status}", status=tr("默认开启 (3×MAD 打标 + mean/median 对照)") if mi_robust else tr("已关闭")))
    req_deliv = list(sample_cfg.get("requested_deliverables") or [])
    if req_deliv:
        deliv_names = {
            "mi_erd_ers_figures": tr("个人与群体 ERD/ERS 图"),
            "erp_figures": tr("ERP 条件图"),
            "clean_raw": tr("干净预处理 .fif"),
            "tensor": tr("队列张量 (X, y, subjects)"),
            "stats_table": tr("统计表"),
            "word_report": tr("Word 报告草稿"),
            "psd_figures": tr("功率谱图"),
            "tfr_figures": tr("时频功率与相位锁定图"),
            "connectivity_figures": tr("功能连接矩阵图"),
            "feature_table_csv": tr("特征长表 CSV"),
            "mne_script": tr("MNE 复现脚本"),
        }
        param_bits.append(tr("计划交付：{items}", items="、".join(deliv_names.get(k, k) for k in req_deliv)))

    if sample_cfg.get("resting") or sample_cfg.get("analysis_goal") == "resting":
        param_bits.append(resting_window_summary(sample_cfg))
    elif branches and "build_epochs" in steps:
        b_desc = "；".join(
            f"{b['branch_id']}: {b['tmin']:g}~{b['tmax']:g} s"
            for b in branches
        )
        param_bits.append(tr("双分支分段（{desc}）", desc=b_desc))
    elif "build_epochs" in steps and epoch.get("tmin") is not None and epoch.get("tmax") is not None:
        bl = epoch.get("baseline")
        bl_txt = f"，基线 {bl[0]:g}~{bl[1]:g} s" if isinstance(bl, (list, tuple)) and len(bl) == 2 else ""
        param_bits.append(tr("分段 {lo}~{hi} s{bl}", lo=f"{float(epoch['tmin']):g}", hi=f"{float(epoch['tmax']):g}", bl=bl_txt))
    if qc_uv and sample_cfg.get("epoch_qc_mode") == "adaptive":
        param_bits.append(tr("自适应峰峰值下限 {uv} µV", uv=f"{float(qc_uv):g}"))
    elif qc_uv:
        param_bits.append(tr("坏段标记阈值 ±{uv} µV（人工确认后剔除）", uv=f"{float(qc_uv):g}"))

    header = tr(
        "已为 {subs} 位受试者创建 {n} 条分析任务（{tasks}）。",
        subs=len(unique_subjects),
        n=len(runs),
        tasks=" / ".join(sorted(unique_tasks)) if unique_tasks else tr("单任务队列"),
    )
    lines = [header, tr("执行口径：{params}。", params=" · ".join(param_bits))]
    if excluded_records:
        ex_labels = []
        for ex in excluded_records:
            rec = ex.get("record") or ""
            item = by_rec.get(rec)
            label = record_display_name(item["path"]) if item else rec
            ex_labels.append(f"{label}（{ex.get('reason') or tr('已隔离')}）")
        lines.append(tr("已隔离/跳过 {n} 条记录：{items}。", n=len(ex_labels), items="、".join(ex_labels)))
    lines.append(tr("原始文件保持只读，系统将在首个需要人工审签的节点停下等待确认。"))

    card_data = {
        "n_runs": len(runs),
        "n_subjects": len(unique_subjects),
        "tasks": sorted(unique_tasks),
        "params": param_bits,
        "runs": run_rows,
        "excluded_records": excluded_records,
    }
    return "\n".join(lines), card_data
