# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Headless CLI sharing workspace, SQLite/WAL state, and session storage with the Desktop GUI."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import prepare_mne_config

prepare_mne_config()

from .agent import llm
from .agent.harness_loop import classify, harness_turn
from .agent.orchestrator import run_chat_turn
from .agent.intent import (
    Intent,
    IntentError,
    analyze_request_constraints,
    compile_intent,
    detect_target_conflict,
    model_parse_intent,
    parse_text_to_intent,
    project_redacted_context,
    project_user_request,
)
from .agent.model_proposal import projected_request
from .application.derive import INVALIDATE_FROM, fork_run_with_patch
from .application.workspace import WorkspaceService
from .control.dispatcher import bind_record_action, claim, claim_proposal, mark_proposal_state
from .core.addressing import freeze_card_envelope, make_view_spec, resolve_store_for_spec
from .core.objects import new_id, object_hash, sha256_file
from contextlib import nullcontext
from .core.store import JobStore, atomic_output
from .i18n import ENV_LANG, source_language_scope, tr

ROOT = Path(__file__).resolve().parents[1]


def default_workspace() -> Path:
    return Path(os.environ.get("EEG_HARNESS_HOME", ROOT / "runs")).resolve()


def _service(workspace: str | Path | None) -> tuple[JobStore, WorkspaceService]:
    root = Path(workspace).resolve() if workspace else default_workspace()
    store = JobStore(root)
    return store, WorkspaceService(store)


def _stamp(store: JobStore, jid: str) -> tuple[str, str]:
    return (
        object_hash(store.load_config(jid)),
        object_hash([store.load_job(jid), [r.to_dict() for r in store.load_reviews(jid)], store.load_plan(jid).plan_hash]),
    )


def _record_action_request(text: str, channel: str | None = None) -> tuple[str, dict] | None:
    cleaned = text.strip().rstrip("。.!！")
    if re.fullmatch(r"(?:追加|补算|计算)\s*Alpha\s+wPLI|(?:add|compute)\s+Alpha\s+wPLI", cleaned, re.I):
        return "alpha_wpli", {}
    match = re.fullmatch(
        r"(?:查看|看看|显示|show|view)\s*(这个通道|当前导联|this channel|[A-Za-z][A-Za-z0-9]{0,7})\s*(?:的)?\s*(?:试次热图|trial heatmap)",
        cleaned,
        re.I,
    )
    if match:
        name = match[1]
        if name.casefold() in {"这个通道", "当前导联", "this channel"}:
            name = channel or ""
        return "epoch_image", {"channel": name}
    return None


def _resolve_active_job(session: dict, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    runs = session.get("runs") or []
    return runs[-1]["job_id"] if runs else None


def _resolve_cited_refs(
    store: JobStore,
    session: dict,
    explicit_card: str | None,
    origin_jid: str | None,
) -> list[dict]:
    if not explicit_card:
        return list((session.get("draft") or {}).get("artifact_refs") or session.get("artifact_refs") or [])
    if ":" in explicit_card:
        job_id, artifact_id = explicit_card.split(":", 1)
    else:
        job_id, artifact_id = explicit_card, ""
    cfg = store.load_config(job_id) if store.exists(job_id) else {}
    return [
        {
            "job_id": job_id,
            "store_root": str(store.root.resolve()),
            "artifact_id": artifact_id,
            "subject_id": str((cfg.get("identity") or {}).get("subject_id") or ""),
        }
    ]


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
    envelope = freeze_card_envelope(
        origin_session_id=sid,
        origin_message_id=msg_id,
        origin_job_id=jid,
        origin_source_kind="workspace",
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
        "compare": turn["compare"],
        "reason": reason,
        "restart_from": (
            "build_epochs"
            if "epoch" in patch
            else "compute_erp" if "erp" in patch else "ica_review" if set(patch) == {"ica"} else "preprocess"
        ),
        "invalidated_gates": sorted(gates.intersection(plan.gates)),
        "trigger_message_id": msg_id,
        "origin_session_id": sid,
        "origin_source_kind": "workspace",
        "origin_store_root": str(base_store.root.resolve()),
        "origin_subject_id": subject_id,
        "origin_envelope": envelope,
        "view_spec": envelope["view_spec"],
        "status": "pending",
        "derived_job_id": None,
    }


def _resolve_restricted_view_cli(
    ws: WorkspaceService,
    store: JobStore,
    sid: str,
    text: str,
    *,
    origin_jid: str | None,
    alias_map: dict[str, dict],
    constraints: dict,
    default_ch: str,
    planner_note: str,
) -> dict:
    ws.sessions.add_message(sid, "user", text)
    if not origin_jid or not store.exists(origin_jid):
        msg = f"{planner_note}\n{tr('已保留本地限制；当前未选定可查看的已有记录，未执行任何计算或派生。')}".strip()
        reply = ws.sessions.add_message(sid, "agent", msg)
        return {"mode": "negated_gate", "reply": msg, "reply_message_id": reply["message_id"], "action_binding": None}

    ch = str(constraints.get("allowed_view_channel") or default_ch or "Pz")
    ch_map = (alias_map.get("active") or {}).get("channel_map") or {}
    if ch.startswith("channel_") and ch in ch_map:
        ch = ch_map[ch]

    if constraints.get("wants_existing_result"):
        man = store.load_manifest(origin_jid)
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
                        "store_root": str(store.root.resolve()),
                        "artifact_id": conn.artifact_id,
                        "view_spec": vspec,
                    },
                    action_binding=binding,
                )
                return {"mode": "negated_gate", "reply": note, "reply_message_id": reply["message_id"], "action_binding": binding}
            note = f"{planner_note}\n{tr('已跳过追加计算；当前记录尚无已有的 Alpha wPLI 结果，未启动新计算。')}".strip()
            reply = ws.sessions.add_message(sid, "agent", note)
            return {"mode": "negated_gate", "reply": note, "reply_message_id": reply["message_id"], "action_binding": None}

        ev_id = store.active_id(origin_jid, "evoked")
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
                    "store_root": str(store.root.resolve()),
                    "artifact_id": ev_id,
                    "view_spec": vspec,
                },
                action_binding=binding,
            )
            return {"mode": "negated_gate", "reply": note, "reply_message_id": reply["message_id"], "action_binding": binding}

        if store.active_id(origin_jid, "epochs"):
            compiled = compile_intent(
                Intent("epoch_image", target_ref="active", view_params={"channel": ch}, origin="rules"),
                workspace=ws,
                session_id=sid,
                job_id=origin_jid,
                target_store=store,
                alias_map=alias_map,
            )
            note = f"{planner_note}\n{tr('已按只读限制跳过重算与派生，仅查看 {ch} 的已有试次视图。', ch=ch)}".strip()
            reply = ws.sessions.add_message(sid, "agent", note, kind="record_action")
            ws.sessions.update_message(
                sid,
                reply["message_id"],
                action_binding=compiled["binding"],
                intent=compiled["intent"],
            )
            return {
                "mode": "negated_gate",
                "reply": note,
                "reply_message_id": reply["message_id"],
                "action_binding": compiled["binding"],
                "intent": compiled["intent"],
            }

        note = f"{planner_note}\n{tr('已按只读限制跳过计算或派生；当前记录尚无可用的 {ch} 已有结果。', ch=ch)}".strip()
        reply = ws.sessions.add_message(sid, "agent", note)
        return {"mode": "negated_gate", "reply": note, "reply_message_id": reply["message_id"], "action_binding": None}

    note = f"{planner_note}\n{tr('已保留本地否定限制，未执行被禁止的动作；如需其它操作请进一步明确。')}".strip()
    reply = ws.sessions.add_message(sid, "agent", note)
    return {"mode": "negated_gate", "reply": note, "reply_message_id": reply["message_id"], "action_binding": None}


def _provider_name(cfg_llm: Any) -> str:
    if cfg_llm is None:
        return "rules"
    base = str(getattr(cfg_llm, "base_url", "") or "").strip()
    if not base:
        return "rules"
    host = urlparse(base).netloc or base
    return host


def _hash_paths(paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_file():
            try:
                out[str(p)] = sha256_file(p)
            except OSError:
                out[str(p)] = ""
        else:
            out[str(p)] = ""
    return out


def _detect_duplicates(paths: list[str], existing_hashes: dict[str, str] | None = None) -> tuple[list[str], list[dict]]:
    """Return (unique_paths, duplicate_records) by SHA-256 while preserving input order."""
    seen: dict[str, str] = dict(existing_hashes or {})
    unique: list[str] = []
    duplicates: list[dict] = []
    for p, digest in _hash_paths(paths).items():
        if digest and digest in seen:
            duplicates.append({"path": p, "sha256": digest, "duplicate_of": seen[digest]})
            continue
        if digest:
            seen[digest] = p
        unique.append(p)
    return unique, duplicates


def _pending_gates(store: JobStore, jid: str) -> list[str]:
    return [r.gate for r in store.load_reviews(jid) if r.decision == "pending"]


def _cohort_drift_for_session(ws: WorkspaceService, sid: str, new_inspections: list[dict]) -> dict:
    from .core.file_inspector import detect_cohort_schema_drift

    sess = ws.sessions.get(sid)
    combined: list[dict] = []
    seen_paths: set[str] = set()
    for run in sess.get("runs") or []:
        insp = run.get("inspection")
        if isinstance(insp, dict) and insp.get("path"):
            combined.append(insp)
            seen_paths.add(str(insp["path"]))
    for item in new_inspections:
        p = str(item.get("path") or "")
        if p not in seen_paths:
            combined.append(item)
            if p:
                seen_paths.add(p)
    return detect_cohort_schema_drift(combined)


def _intake_receipt_text(summary: dict, drift: dict, duplicates: list[dict], runs: list[dict]) -> str:
    parts: list[str] = []
    if runs:
        parts.append(tr("已导入并初始化 {n} 条执行任务。", n=len(runs)))
    if duplicates:
        parts.append(tr("按 SHA-256 去重跳过 {n} 份重复副本。", n=len(duplicates)))
    companions = summary.get("isolated_companions") or []
    if companions:
        parts.append(tr("已隔离 {n} 份伴生/纯事件文件（不创建被试任务）。", n=len(companions)))
    if drift.get("detected") and drift.get("message"):
        parts.append(drift["message"])
    for alert in summary.get("quality_alerts") or []:
        for iss in alert.get("issues") or []:
            if iss.get("message"):
                parts.append(iss["message"])
    return "\n".join(dict.fromkeys(parts))


def cmd_session_new(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    paths = [str(Path(p).resolve()) for p in args.data]
    unique_paths, duplicates = _detect_duplicates(paths)
    sess = ws.new_session()
    sid = sess["session_id"]
    ws.sessions.update_draft(sid, input=unique_paths[0] if unique_paths else paths[0], worklist_paths=unique_paths or paths)
    inspections = ws.inspect_session_input(sid)
    summary = ws.session_summary(sid)
    drift = summary.get("cohort_schema_drift") or _cohort_drift_for_session(ws, sid, inspections)
    runs: list[dict] = []
    issues: list[str] = list(summary["data_understanding"]["issues"] and [str(i) for i in summary["data_understanding"]["issues"]] or [])
    goal_text = args.goal or "导入并体检"
    trigger_msg = ws.sessions.add_message(sid, "user", goal_text)
    if not args.no_run:
        created = ws.create_executions(sid, goal_text, send_model=False, trigger_message_id=trigger_msg["message_id"])
        issues = created.get("issues") or issues
        for run in created.get("runs") or []:
            job = ws.runner.run(run["job_id"])
            runs.append({
                "job_id": run["job_id"],
                "state": job.get("state"),
                "error": job.get("error"),
                "input_root": job.get("input_root"),
                "pending_gates": _pending_gates(store, run["job_id"]),
            })
    receipt = _intake_receipt_text(summary, drift, duplicates, runs)
    if receipt:
        ws.sessions.add_message(sid, "agent", receipt)
    return {
        "ok": True,
        "command": "session new",
        "workspace": str(store.root),
        "session_id": sid,
        "trigger_message_id": trigger_msg["message_id"],
        "input": paths,
        "unique_input": unique_paths,
        "duplicates": duplicates,
        "isolated_companions": summary.get("isolated_companions") or [],
        "cohort_schema_drift": drift,
        "quality_alerts": summary.get("quality_alerts") or [],
        "inspections": inspections,
        "summary": summary,
        "runs": runs,
        "issues": issues,
    }


def cmd_session_add(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sid = args.session
    sess = ws.sessions.get(sid)
    paths = [str(Path(p).resolve()) for p in args.data]

    existing_hashes: dict[str, str] = {}
    for run in sess.get("runs") or []:
        jid = run.get("job_id")
        if not jid or not store.exists(jid):
            continue
        plan = store.load_plan(jid)
        snap = (plan.parsed or {}).get("run_input_snapshot") or {}
        h = str(snap.get("sha256") or "")
        src = str(snap.get("path") or run.get("input_root") or jid)
        if not h and Path(src).is_file():
            try:
                h = sha256_file(src)
            except OSError:
                h = ""
        if h:
            existing_hashes.setdefault(h, f"{jid}:{src}")

    unique_paths, duplicates = _detect_duplicates(paths, existing_hashes)
    if not unique_paths:
        return {
            "ok": True,
            "command": "session add",
            "workspace": str(store.root),
            "session_id": sid,
            "input": paths,
            "added_paths": [],
            "duplicates": duplicates,
            "isolated_companions": [],
            "cohort_schema_drift": _cohort_drift_for_session(ws, sid, []),
            "inspections": [],
            "runs": [],
            "issues": [],
        }

    ws.sessions.update_draft(sid, input=unique_paths[0], worklist_paths=unique_paths)
    inspections = ws.inspect_session_input(sid)
    summary = ws.session_summary(sid)
    drift = _cohort_drift_for_session(ws, sid, inspections)
    summary["cohort_schema_drift"] = drift
    runs: list[dict] = []
    issues: list[str] = list(summary["data_understanding"]["issues"] and [str(i) for i in summary["data_understanding"]["issues"]] or [])
    goal_text = args.goal or "导入并体检"
    trigger_msg = ws.sessions.add_message(sid, "user", goal_text)
    if not args.no_run:
        created = ws.create_executions(sid, goal_text, send_model=False, trigger_message_id=trigger_msg["message_id"])
        issues = created.get("issues") or issues
        for run in created.get("runs") or []:
            job = ws.runner.run(run["job_id"])
            runs.append({
                "job_id": run["job_id"],
                "state": job.get("state"),
                "error": job.get("error"),
                "input_root": job.get("input_root"),
                "pending_gates": _pending_gates(store, run["job_id"]),
            })
    receipt = _intake_receipt_text(summary, drift, duplicates, runs)
    if receipt:
        ws.sessions.add_message(sid, "agent", receipt)
    return {
        "ok": True,
        "command": "session add",
        "workspace": str(store.root),
        "session_id": sid,
        "trigger_message_id": trigger_msg["message_id"],
        "input": paths,
        "added_paths": unique_paths,
        "duplicates": duplicates,
        "isolated_companions": summary.get("isolated_companions") or [],
        "cohort_schema_drift": drift,
        "quality_alerts": summary.get("quality_alerts") or [],
        "inspections": inspections,
        "runs": runs,
        "issues": issues,
    }


def cmd_session_status(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sid = args.session
    sess = ws.sessions.get(sid)
    run_rows: list[dict] = []
    by_hash: dict[str, list[str]] = {}
    for run in sess.get("runs") or []:
        jid = run.get("job_id")
        if not jid or not store.exists(jid):
            continue
        job = store.load_job(jid)
        plan = store.load_plan(jid)
        snap = (plan.parsed or {}).get("run_input_snapshot") or {}
        h = str(snap.get("sha256") or "")
        if h:
            by_hash.setdefault(h, []).append(jid)
        run_rows.append({
            "job_id": jid,
            "state": job.get("state"),
            "current_step": job.get("current_step"),
            "input_root": job.get("input_root"),
            "input_sha256": h,
            "pending_gates": _pending_gates(store, jid),
            "active_artifacts": dict(job.get("active_artifacts") or {}),
        })
    pending_proposals = [
        {
            "proposal_id": m["proposal"]["proposal_id"],
            "base_job_id": m["proposal"].get("base_job_id"),
            "status": m["proposal"].get("status"),
            "reason": m["proposal"].get("reason"),
        }
        for m in sess.get("messages") or []
        if isinstance(m.get("proposal"), dict) and m["proposal"].get("status") == "pending"
    ]
    return {
        "ok": True,
        "command": "session status",
        "workspace": str(store.root),
        "session_id": sid,
        "title": sess.get("title"),
        "run_count": len(run_rows),
        "runs": run_rows,
        "duplicate_groups": {h: jids for h, jids in by_hash.items() if len(jids) > 1},
        "pending_proposals": pending_proposals,
    }


def cmd_review_list(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sess = ws.sessions.get(args.session)
    jids = [args.job_id] if args.job_id else [r["job_id"] for r in sess.get("runs") or [] if r.get("job_id")]
    items: list[dict] = []
    for jid in jids:
        if not store.exists(jid):
            continue
        job = store.load_job(jid)
        revs = []
        for rev in store.load_reviews(jid):
            ev_summary: dict[str, Any] = {}
            if rev.gate == "review_intake":
                ev_path = store.job_dir(jid) / "work" / "input_evidence.json"
                if ev_path.is_file():
                    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
                    ev_summary = {
                        "counts": ev_data.get("counts") or {},
                        "sample_rate": ev_data.get("sample_rate"),
                        "duration_s": ev_data.get("duration_s"),
                        "channel_count": len(ev_data.get("channels") or []),
                    }
            elif rev.gate == "review_ica":
                ev_summary = {"components_count": len((rev.evidence or {}).get("components") or []), "suggested_remove": (rev.proposal or {}).get("remove")}
            revs.append({
                "review_id": rev.review_id,
                "gate": rev.gate,
                "decision": rev.decision,
                "decided_by": rev.decided_by,
                "proposal": rev.proposal,
                "evidence_summary": ev_summary,
            })
        items.append({"job_id": jid, "state": job.get("state"), "current_step": job.get("current_step"), "reviews": revs})
    return {"ok": True, "command": "review list", "session_id": args.session, "jobs": items,
            "report_cards": [c for c in sess.get("pending_cards", []) if c.get("scope") == "study"],
            "cohort_cards": [c for c in sess.get("pending_cards", []) if c.get("gate") == "cohort_stats_confirm"]}


def cmd_review_submit(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sess = ws.sessions.get(args.session)
    if getattr(args, "card_id", None):
        from .application.commands import CommandRegistry
        card = next((item for item in sess.get("pending_cards", []) if item["card_id"] == args.card_id), None)
        if (not card or (card.get("scope") != "study" and card.get("gate") not in {"study_mapping", "study_triage", "cohort_stats_confirm"})
                or (args.job_id and args.job_id != card.get("job_id"))
                or (getattr(args, "gate", None) and args.gate != card.get("gate"))):
            raise ValueError("invalid_report_card")
        decision = {"card_id": args.card_id, "decision": args.decision, "actor": "cli-user"}
        if getattr(args, "note", ""):
            decision["note"] = args.note
        receipt = CommandRegistry(ws, args.session).dispatch("review.submit", decision, args.card_id + ":" + args.decision)
        return {"ok": True, "session_id": args.session, **receipt}
    jid = _resolve_active_job(sess, args.job_id)
    if not jid or not store.exists(jid):
        raise ValueError(f"No valid job_id found for session {args.session}")

    gate = args.gate
    if not gate:
        pending = _pending_gates(store, jid)
        if not pending:
            raise ValueError(tr("当前执行没有待处理的人工复核闸门"))
        gate = pending[0]

    from .application.sessions import submit_gate
    dec = args.decision
    applied_summary: dict[str, Any] = {}
    note = args.note or "CLI review submission"

    if gate == "review_intake":
        from .pipeline.intake import suggested

        ev_path = store.job_dir(jid) / "work" / "input_evidence.json"
        if not ev_path.is_file():
            raise ValueError(tr("缺少输入证据文件，无法提交输入复核"))
        evidence = json.loads(ev_path.read_text(encoding="utf-8"))
        cfg = store.load_config(jid) or {}
        decision = suggested(evidence, cfg)
        if args.conditions:
            decision["conditions"] = json.loads(args.conditions)
        elif (evidence.get("continuous_windows") or evidence.get("continuous_only")
              or (cfg.get("analysis_goal") == "preprocess_only"
                  and not any(step.name == "build_epochs" for step in store.load_plan(jid).steps))):
            decision.update(source="continuous", conditions={})
        elif not decision.get("conditions") and cfg.get("require_event_semantics"):
            raise ValueError("missing_event_semantics")
        elif not decision.get("conditions"):
            src = decision.get("source") or "annotations"
            counts = (evidence.get("counts") or {}).get(src) or {}
            top_codes = [code for code, _ in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:2]]
            if top_codes:
                decision["conditions"] = {f"code_{code}": [str(code)] for code in top_codes}
                if not args.note:
                    note = "条件语义未核实，按原始代码归类"
        applied_summary = decision
    elif gate == "review_epochs":
        applied_summary = {}
    else:
        review = store.load_review(jid, gate)
        if not review:
            raise ValueError(f"Review gate not found: {gate}")
        applied: dict[str, Any] = {}
        dec = args.decision
        if gate == "review_ica" and args.remove is not None:
            applied = {"remove": [int(x) for x in args.remove]}
            dec = "modify"
        elif gate == "report_final" and dec == "accept":
            applied = {"status": "signed_off"}
        applied_summary = applied

    review = store.load_review(jid, gate)
    if not review:
        raise ValueError("stale_card")
    if review.decision != "pending":
        if review.decision != dec and gate not in {"review_intake", "review_epochs"}:
            raise ValueError("stale_card")
        if not args.note:
            note = review.note
    submission = submit_gate(ws, args.session, jid, gate, dec, applied_summary, actor="cli-user",
                             note=note, advance=args.run, card_id=review.review_id, mark_replay=True)
    applied_summary = submission["applied"] or applied_summary
    job = store.load_job(jid)
    from .agent.orchestrator import _state_label
    receipt = tr(
        "已提交人工审签：{gate}（{jid} · 决定：{decision}），当前任务状态：{state}。",
        gate=gate,
        jid=jid,
        decision=submission["decision"],
        state=_state_label(job.get("state") or "created"),
    )
    if not submission.get("replayed"):
        ws.sessions.add_message(args.session, "agent", receipt)
    return {
        "ok": True,
        "command": "review submit",
        "card_id": submission["card_id"],
        "replayed": bool(submission.get("replayed")),
        "session_id": args.session,
        "job_id": jid,
        "gate": gate,
        "decision": submission["decision"],
        "note": note,
        "applied": applied_summary,
        "job_state": job.get("state"),
        "pending_gates": _pending_gates(store, jid),
    }


def cmd_chat(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sess = ws.sessions.get(args.session)
    active_jid = _resolve_active_job(sess, args.active_record)
    if getattr(args, "use_model", False):
        from .runtime.coordinator import SessionCoordinator
        SessionCoordinator(ws, args.session).change("runtime.enabled", lambda state, _: state.update(planner_version=3))
    result = run_chat_turn(
        ws,
        args.session,
        args.message,
        active_job_id=active_jid,
        active_card=args.active_card,
        viewing_artifact_id=getattr(args, 'viewing_artifact_id', None),
        use_model=args.use_model,
        confirm=bool(getattr(args, "confirm", False)),
        default_channel=args.channel,
    )
    if result.get("mode") == "pipeline_started" and result.get("runs") and getattr(args, "run", True):
        updated_runs = []
        for run in result["runs"]:
            job = ws.runner.run(run["job_id"])
            updated_runs.append({
                **run,
                "state": job.get("state"),
                "error": job.get("error"),
                "pending_gates": _pending_gates(store, run["job_id"]),
            })
        result["runs"] = updated_runs
    if result.get('mode') in {'cohort_updated', 'delivery_resumed'} and getattr(args, 'run', True):
        from .application.plan_composer import materialize_session_deliverables
        delivery = materialize_session_deliverables(ws, args.session)
        if delivery:
            result['delivery'] = delivery
    return result


def cmd_proposal(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sid = args.session
    pid = args.id
    accept = args.decision == "approve"
    lock_path = ws.sessions.root / sid / f"{pid}.lock"
    with claim(lock_path) as acquired:
        if not acquired:
            raise ValueError(tr("此提案正在处理"))
        session = ws.sessions.get(sid)
        msg = next((m for m in session["messages"] if (m.get("proposal") or {}).get("proposal_id") == pid), None)
        if msg is None:
            raise ValueError(f"Proposal not found: {pid}")
        mid = msg["message_id"]
        p = dict(msg["proposal"])
        if p["status"] != "pending":
            return {"ok": True, "command": f"proposal {args.decision}", "proposal_id": pid, "status": p["status"], "derived_job_id": p.get("derived_job_id")}
        if not accept:
            p.update(status="cancelled")
            ws.sessions.update_message(sid, mid, proposal=p)
            return {"ok": True, "command": "proposal reject", "proposal_id": pid, "status": "cancelled", "derived_job_id": None}

        jid = p["base_job_id"]
        origin_store = resolve_store_for_spec(
            {"source_kind": p.get("origin_source_kind", "workspace"), "store_root": p.get("origin_store_root", ""), "job_id": jid},
            store,
            None,
        )
        cur_cfg, cur_state = _stamp(origin_store, jid)
        if (cur_cfg, cur_state) != (p["base_config_hash"], p["base_state"]):
            raise ValueError(tr("基准状态已变更或尚未选中，请重新核对"))

        from .application.record_patch import validate as validate_record_patch

        validate_record_patch(origin_store, jid, origin_store.load_config(jid) or {}, p["patch"])

        claim_res = claim_proposal(
            ws,
            {
                "proposal_id": p["proposal_id"],
                "session_id": sid,
                "message_id": mid,
                "source_kind": p.get("origin_source_kind", "workspace"),
                "source_store_root": str(origin_store.root.resolve()),
                "base_job_id": jid,
                "target_store_root": str(store.root.resolve()),
                "parent_hash": object_hash([cur_cfg, cur_state]),
                "payload": {"patch": p["patch"], "view_spec": p.get("view_spec")},
            },
        )
        if claim_res["already_claimed"] and store.exists(claim_res["derived_job_id"]):
            p.update(status="accepted", derived_job_id=claim_res["derived_job_id"])
            ws.sessions.update_message(sid, mid, proposal=p)
            return {"ok": True, "command": "proposal approve", "proposal_id": pid, "status": "accepted", "derived_job_id": p["derived_job_id"], "already_claimed": True}

        result = fork_run_with_patch(
            ws,
            sid,
            jid,
            p["patch"],
            reason=p["reason"],
            reuse=args.reuse,
            compare_after=p["compare"],
            trigger_message_id=mid,
            derived_job_id=claim_res["derived_job_id"],
        )
        derived_id = result["job_id"]
        mark_proposal_state(store, p["proposal_id"], "running")
        p.update(status="accepted", derived_job_id=derived_id)
        ws.sessions.update_message(sid, mid, proposal=p)

    job_state = store.load_job(derived_id).get("state")
    if args.run:
        job_state = ws.runner.run(derived_id).get("state")
    return {
        "ok": True,
        "command": "proposal approve",
        "session_id": sid,
        "proposal_id": pid,
        "status": "accepted",
        "derived_job_id": derived_id,
        "job_state": job_state,
    }


def _file_entry(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def cmd_export(args: argparse.Namespace) -> dict:
    store, ws = _service(args.workspace)
    sess = ws.sessions.get(args.session)
    jid = _resolve_active_job(sess, args.job_id)
    if not jid or not store.exists(jid):
        raise ValueError(f"No valid job_id found for session {args.session}")
    from .core.identity import pending_source_jobs
    selection = getattr(args, "job_ids", None) or []
    if not set(selection) <= {run["job_id"] for run in sess["runs"]}:
        raise ValueError("invalid_target_ref")
    if pending_source_jobs(store, selection or [jid]):
        raise ValueError("source_identity_pending")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = store.job_dir(jid) / "work"
    manifest = store.load_manifest(jid).to_dict()
    files: list[dict] = []

    options = getattr(args, "plot_options", None)
    if isinstance(options, str):
        if args.type not in {"plot", "study_report", "mi_report"}:
            raise ValueError("plot_options_require_figure_export")
        options = json.loads(options)
        if options is None:
            raise ValueError("invalid_plot_options")
    from .application.plan_composer import normalize_plot_options
    options = normalize_plot_options({} if options is None else options)
    if getattr(args, "tensor_options", None) is not None and (args.type != "tensor" or getattr(args, "branch", None)):
        raise ValueError("tensor_options_require_cohort_tensor")
    if args.type in {"study_report", "erp_figures", "stats_table", "word_report"}:
        from .export.tables import deliver_study_report
        from .runtime.cohort_gates import active_window_policy
        targets = args.job_ids or [jid]
        if not set(targets) <= {run["job_id"] for run in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        w_policy, w_basis = active_window_policy(store, targets)
        result = deliver_study_report(store, targets, out_dir, kind=args.type, plot_options=options,
                                      window_policy=w_policy, window_policy_basis=w_basis)
        report = result["manifest"]
        if args.type in {"study_report", "word_report"}:
            card_id = "REPORT-" + report["sha256"]
            card = ws.sessions.set_card(args.session, {
                "card_id": card_id, "gate": "report_final", "scope": "study", "job_id": jid,
                "status": "pending", "upstream_stamp": {"bundle": report["sha256"]},
                "proposal": {}, "evidence": {"directory": result["directory"], "study": report["study"]},
            })
            if card.get("receipt", {}).get("decision") == "reject":
                raise ValueError("report_review_rejected")
            if card.get("receipt", {}).get("signed_directory"):
                result["directory"] = card["receipt"]["signed_directory"]
        files = [_file_entry(path) for path in sorted(Path(result["directory"]).iterdir())]
    elif args.type == "mi_report":
        from .export.mi_report import export_mi_report
        targets = args.job_ids or [jid]
        if not set(targets) <= {run["job_id"] for run in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        selected = [options["channel"]] if "channel" in options else options.get("channels")
        settings = {"channels": tuple(selected)} if selected else {}
        windows = {tuple(store.load_config(job).get("mi_plot_window") or (0, 4)) for job in targets}
        if len(windows) > 1 and not {"tmin_ms", "tmax_ms"} <= options.keys():
            raise ValueError("inconsistent_mi_plot_windows")
        start, end = next(iter(windows))
        settings["plot_window"] = (options.get("tmin_ms", start * 1000) / 1000,
                                   options.get("tmax_ms", end * 1000) / 1000)
        result = export_mi_report(store, targets, out_dir, **settings)
        files = [_file_entry(path) for path in sorted(Path(result["directory"]).iterdir())]
    elif args.type == "clean_raw":
        import shutil
        from tempfile import TemporaryDirectory
        from .export.dl import publish
        targets = args.job_ids or [jid]
        if not set(targets) <= {r["job_id"] for r in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        entries = []
        with TemporaryDirectory(dir=out_dir) as tmp:
            folder = Path(tmp) / "clean"
            folder.mkdir()
            for target in targets:
                plan = store.load_plan(target)
                completed = set(store.load_job(target)["completed_steps"])
                needs_ica = any(step.name in {"ica_review", "apply_ica"} or step.gate == "review_ica"
                                for step in plan.steps)
                if needs_ica:
                    review = store.load_review(target, "review_ica")
                    if not review or review.decision not in {"accept", "modify"}:
                        raise ValueError("ica_review_required")
                required_step = "apply_ica" if needs_ica else "preprocess"
                required_ids = {step.id for step in plan.steps if step.name == required_step}
                if not required_ids or not required_ids <= completed:
                    raise ValueError("clean_raw_not_ready")
                active = store.active_id(target, "raw")
                art = store.load_manifest(target).get(active)
                path = store.active_path(target, "raw")
                if not path or not art or art.sha256 != sha256_file(path):
                    raise ValueError("unverified_clean_raw")
                if not needs_ica and (art.step != "preprocess" or art.meta.get("wideband_ica_anchor")):
                    raise ValueError("clean_raw_not_ready")
                import mne
                with mne.io.read_raw_fif(path, preload=False, verbose=False) as raw:
                    if len(raw.filenames) != 1:
                        raise ValueError("split_fif_requires_bundle")
                dest = folder / f"{target}-raw.fif"
                shutil.copyfile(path, dest)
                identity = (store.load_config(target) or {}).get("identity") or {}
                entries.append({"job_id":target, "subject_id":identity.get("subject_id"), "name":dest.name, "sha256":sha256_file(dest)})
            exported = publish(out_dir, folder, {"records":entries})
        files = [_file_entry(path) for path in sorted(Path(exported["directory"]).iterdir())]
    elif args.type == "tensor" and getattr(args, "branch", None):
        import shutil
        import numpy as np
        from tempfile import TemporaryDirectory
        from .export.dl import export_branch, publish
        targets = args.job_ids or [jid]
        if not set(targets) <= {r["job_id"] for r in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        bundle = export_branch(store, targets, args.branch)
        source = Path(bundle["directory"])
        metadata = dict(bundle["manifest"])
        subjects = np.load(source / "subject_ids.npy")
        labels, counts = np.unique(np.load(source / "y.npy"), return_counts=True)
        metadata.update(branch_id=args.branch, channels=metadata["spec"]["channels"], event_id=metadata["spec"]["labels"],
                        label_counts={str(int(k)):int(v) for k,v in zip(labels,counts)})
        for fold in metadata["folds"]:
            for part in ("train", "test"):
                fold[part+"_subjects"] = sorted(set(subjects[fold[part]].tolist()))
        with TemporaryDirectory(dir=out_dir) as tmp:
            folder = Path(tmp) / "tensor"
            folder.mkdir()
            for original, name in (("X.npy","X.npy"),("y.npy","y.npy"),("subject_ids.npy","subjects.npy")):
                shutil.copyfile(source / original, folder / name)
            (folder/"tensor_meta.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf8")
            exported = publish(out_dir, folder, {"branch_id":args.branch, "study":metadata["study"]})
        files = [_file_entry(path) for path in sorted(Path(exported["directory"]).iterdir())]
    elif args.type == "mne":
        from .report.script_export import export_preprocessing

        targets = getattr(args, "job_ids", None) or [jid]
        if len(set(targets)) != len(targets) or not set(targets) <= {r["job_id"] for r in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        if len(targets) == 1:
            dest = out_dir / f"{targets[0]}-mne.zip"
            export_preprocessing(store, targets[0], dest)
            files.append(_file_entry(dest))
        else:
            from tempfile import TemporaryDirectory
            from .export.dl import publish

            with TemporaryDirectory(dir=out_dir) as tmp:
                folder = Path(tmp) / "scripts"
                folder.mkdir()
                for target in targets:
                    export_preprocessing(store, target, folder / f"{target}-mne.zip")
                bundle = publish(out_dir, folder, {"job_ids": targets})
            files = [_file_entry(Path(bundle["directory"]) / f"{target}-mne.zip") for target in targets]
    elif args.type == "stats":
        import pandas as pd

        tables = []
        for item in manifest.get("artifacts", []):
            if item.get("kind") != "table" or (item.get("meta") or {}).get("superseded"):
                continue
            p = work / item["path"]
            if p.suffix.lower() == ".csv" and p.is_file():
                tables.append(pd.read_csv(p))
        if not tables:
            raise ValueError(tr("当前执行没有可导出的指标表。"))
        long_df = pd.concat(tables, ignore_index=True)
        dest_csv = out_dir / f"{jid}-stats.csv"
        long_df.to_csv(dest_csv, index=False, encoding="utf-8-sig")
        files.append(_file_entry(dest_csv))
    elif args.type == "plot":
        import mne
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        for plot_job in getattr(args, "job_ids", None) or [jid]:
            plot_manifest = store.load_manifest(plot_job).to_dict()
            plot_work = store.job_dir(plot_job) / "work"
            artifacts = [a for a in plot_manifest.get("artifacts", []) if a.get("kind") == "evoked" and not (a.get("meta") or {}).get("superseded")]
            if not artifacts:
                raise ValueError(tr("没有可导出的波形产物。"))
            selected = [options["channel"]] if "channel" in options else options.get("channels")
            count = len(selected) if selected else 1
            fig = Figure(figsize=(6.4, 4.8 * count), layout="constrained")
            FigureCanvasAgg(fig)
            panels = fig.subplots(count, 1, squeeze=False, sharex=True)[:, 0]
            for art in artifacts:
                for evoked in mne.read_evokeds(plot_work / art["path"], verbose="ERROR"):
                    evoked.pick("eeg", exclude="bads")
                    if not selected:
                        selected = [next((n for n in ("Pz", "PZ", "Cz", "CZ") if n in evoked.ch_names), evoked.ch_names[0])]
                    for ax, ch in zip(panels, selected):
                        ax.plot(evoked.times * 1000, evoked.get_data(picks=[ch])[0] * 1e6, label=f"{evoked.comment} · {ch}")
            for ax in panels:
                ax.set(xlabel="Time (ms)", ylabel="Amplitude (uV)")
                ax.set_xlim(left=options.get("tmin_ms"), right=options.get("tmax_ms"))
                ax.legend()
            for ext in ("svg", "png"):
                dest = out_dir / f"{plot_job}-erp.{ext}"
                metadata = {"Description": json.dumps({"channel": selected[0] if count == 1 else None,
                                                        "channels": selected, "tmin_ms": ax.get_xlim()[0],
                                                        "tmax_ms": ax.get_xlim()[1]})}
                fig.savefig(dest, dpi=300 if ext == "png" else None, metadata=metadata)
                files.append(_file_entry(dest))
    elif args.type == "word":
        from .core.store import atomic_output
        from .report.batch import signed_record_report
        from .report.bundle import ReportBundle
        from .report.render_docx import render_docx

        signed = signed_record_report(store, jid)
        dest = out_dir / f"{jid}-report.docx"
        if signed:
            with atomic_output(dest) as stream:
                stream.write(signed.read_bytes())
        else:
            bundle_path = work / "report_bundle.json"
            if bundle_path.is_file():
                bundle = ReportBundle.load(bundle_path)
            else:
                cfg = store.load_config(jid) or {}
                bundle = ReportBundle(
                    report_id=new_id("RPT"),
                    job_id=jid,
                    profile=dict(cfg.get("report_profile") or {}),
                    identity=dict(cfg.get("identity") or {}),
                    test={"state": store.load_job(jid).get("state")},
                )
            bundle.freeze()
            render_docx(bundle, dest)
        files.append(_file_entry(dest))
    elif args.type == "tensor":
        import numpy as np
        from sklearn.model_selection import GroupKFold
        from .export.dl import tensor_epochs, tensor_selection

        target_jids = list(args.job_ids) if getattr(args, "job_ids", None) else [jid]
        if len(set(target_jids)) != len(target_jids) or not set(target_jids) <= {r["job_id"] for r in sess["runs"]}:
            raise ValueError("invalid_target_ref")
        loaded: list[tuple[str, str, Any]] = []
        for tj in target_jids:
            cfg_t = store.load_config(tj) or {}
            subj = str((cfg_t.get("identity") or {}).get("subject_id") or "").strip()
            if not subj and len(target_jids) > 1:
                raise ValueError("tensor_subject_identity_required")
            ep = tensor_epochs(store, tj, preload=True)
            ep.pick("eeg", exclude="bads")
            loaded.append((tj, subj or tj, ep))

        common_channels = list(loaded[0][2].ch_names)
        for _, _, ep in loaded[1:]:
            ep_set = set(ep.ch_names)
            common_channels = [ch for ch in common_channels if ch in ep_set]
        if not common_channels:
            raise ValueError(tr("队列记录之间没有公共 EEG 导联，无法堆叠张量。"))

        ref_sfreq = float(loaded[0][2].info["sfreq"])
        ref_times = loaded[0][2].times
        missing_by_job: dict[str, list[str]] = {}
        all_channels = sorted({ch for _, _, ep in loaded for ch in ep.ch_names})
        x_list, subj_list = [], []
        tensor_options = getattr(args, "tensor_options", None)
        if isinstance(tensor_options, str):
            tensor_options = json.loads(tensor_options)
        if tensor_options is None:
            tensor_options = {}
        selected, event_id_union, y = tensor_selection(store, {job: ep for job, _, ep in loaded}, tensor_options)

        for tj, subj, ep in loaded:
            missing = [ch for ch in all_channels if ch not in ep.ch_names]
            if missing:
                missing_by_job[tj] = missing
            if abs(float(ep.info["sfreq"]) - ref_sfreq) > 1e-6:
                raise ValueError(tr("采样率不一致（{a} vs {b} Hz），请先统一重采样后再导出张量。", a=ref_sfreq, b=ep.info["sfreq"]))
            if len(ep.times) != len(ref_times) or not np.allclose(ep.times, ref_times, atol=1e-6):
                raise ValueError(tr("时间网格不一致，请先对齐分段窗口后再导出张量。"))
            ep_aligned = ep[selected[tj]].pick(common_channels)
            data = ep_aligned.get_data(copy=True).astype(np.float32)
            x_list.append(data)
            subj_list.extend([subj] * len(data))

        X = np.concatenate(x_list, axis=0)
        subjects_arr = np.asarray(subj_list, dtype=str)
        unique_subjects = sorted(set(subj_list))
        folds_info: list[dict] = []
        if len(unique_subjects) >= 2:
            n_splits = min(5, len(unique_subjects))
            gkf = GroupKFold(n_splits=n_splits)
            for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=subjects_arr)):
                folds_info.append({
                    "fold": fold_idx,
                    "train_trials": int(len(tr_idx)),
                    "test_trials": int(len(te_idx)),
                    "train_subjects": sorted(set(subjects_arr[tr_idx].tolist())),
                    "test_subjects": sorted(set(subjects_arr[te_idx].tolist())),
                })

        prefix = f"cohort-{len(target_jids)}" if len(target_jids) > 1 else jid
        x_path = out_dir / f"{prefix}-X.npy"
        y_path = out_dir / f"{prefix}-y.npy"
        s_path = out_dir / f"{prefix}-subjects.npy"
        meta_path = out_dir / f"{prefix}-tensor_meta.json"
        np.save(x_path, X)
        np.save(y_path, y)
        np.save(s_path, subjects_arr)
        meta_payload = {
            "job_ids": target_jids,
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "sfreq": ref_sfreq,
            "channels": common_channels,
            "missing_channels_by_job": missing_by_job,
            "event_id": event_id_union,
            "trials_by_job": {job: len(indices) for job, indices in selected.items()},
            "epoch_indices_by_job": selected,
            "tensor_options": tensor_options,
            "label_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "subjects": unique_subjects,
            "n_folds": len(folds_info),
            "folds": folds_info,
        }
        meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        files.extend([_file_entry(x_path), _file_entry(y_path), _file_entry(s_path), _file_entry(meta_path)])

    return {"ok": True, "command": "export", "session_id": args.session, "job_id": jid, "type": args.type, "files": files,
            **({"card_id": card_id, "status": card["status"]} if args.type in {"study_report", "word_report"} else {}),
            **({"summary": result.get("summary") or {}} if args.type == "mi_report" else {})}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eeg_harness.cli", description="EEG-Harness headless CLI")
    sub = parser.add_subparsers(dest="group", required=True)

    p_sess = sub.add_parser("session")
    sess_sub = p_sess.add_subparsers(dest="session_cmd", required=True)
    p_new = sess_sub.add_parser("new")
    p_new.add_argument("--workspace", default=None)
    p_new.add_argument("--data", nargs="+", required=True)
    p_new.add_argument("--goal", default="")
    p_new.add_argument("--no-run", action="store_true")
    p_new.add_argument("--json", action="store_true")

    p_add = sess_sub.add_parser("add")
    p_add.add_argument("--workspace", default=None)
    p_add.add_argument("--session", required=True)
    p_add.add_argument("--data", nargs="+", required=True)
    p_add.add_argument("--goal", default="")
    p_add.add_argument("--no-run", action="store_true")
    p_add.add_argument("--json", action="store_true")

    p_stat = sess_sub.add_parser("status")
    p_stat.add_argument("--workspace", default=None)
    p_stat.add_argument("--session", required=True)
    p_stat.add_argument("--json", action="store_true")

    p_rev = sub.add_parser("review")
    rev_sub = p_rev.add_subparsers(dest="review_cmd", required=True)
    p_rlist = rev_sub.add_parser("list")
    p_rlist.add_argument("--workspace", default=None)
    p_rlist.add_argument("--session", required=True)
    p_rlist.add_argument("--job-id", default=None)
    p_rlist.add_argument("--json", action="store_true")

    p_rsub = rev_sub.add_parser("submit")
    p_rsub.add_argument("--workspace", default=None)
    p_rsub.add_argument("--session", required=True)
    p_rsub.add_argument("--job-id", default=None)
    p_rsub.add_argument("--gate", default=None)
    p_rsub.add_argument("--card-id", default=None)
    p_rsub.add_argument("--decision", choices=["accept", "modify", "reject"], default="accept")
    p_rsub.add_argument("--conditions", default=None, help="JSON object mapping condition names to event code lists")
    p_rsub.add_argument("--remove", nargs="*", type=int, default=None, help="ICA component indices to remove")
    p_rsub.add_argument("--note", default="")
    p_rsub.add_argument("--run", action=argparse.BooleanOptionalAction, default=True)
    p_rsub.add_argument("--json", action="store_true")

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("--workspace", default=None)
    p_chat.add_argument("--session", required=True)
    p_chat.add_argument("--message", required=True)
    p_chat.add_argument("--active-record", default=None)
    p_chat.add_argument("--active-card", default=None)
    p_chat.add_argument("--viewing-artifact-id", default=None)
    p_chat.add_argument("--channel")
    p_chat.add_argument("--use-model", action=argparse.BooleanOptionalAction, default=None)
    p_chat.add_argument("--confirm", action="store_true", help="Explicitly confirm authorized review submissions")
    p_chat.add_argument("--run", action=argparse.BooleanOptionalAction, default=True)
    p_chat.add_argument("--json", action="store_true")

    p_prop = sub.add_parser("proposal")
    p_prop.add_argument("decision", choices=["approve", "reject"])
    p_prop.add_argument("--workspace", default=None)
    p_prop.add_argument("--session", required=True)
    p_prop.add_argument("--id", required=True)
    p_prop.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    p_prop.add_argument("--run", action="store_true")
    p_prop.add_argument("--json", action="store_true")

    p_cmd = sub.add_parser("dispatch")
    p_cmd.add_argument("command_id")
    p_cmd.add_argument("--workspace")
    p_cmd.add_argument("--session", required=True)
    p_cmd.add_argument("--job-id")
    p_cmd.add_argument("--args", default="{}")
    p_cmd.add_argument("--key", required=True)
    p_cmd.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--workspace", default=None)
    p_exp.add_argument("--session", required=True)
    p_exp.add_argument("--branch")
    p_exp.add_argument("--plot-options", help="JSON with channel or channels and optional tmin_ms, tmax_ms")
    p_exp.add_argument("--tensor-options", help="JSON with conditions or condition-to-integer labels for cohort tensors")
    p_exp.add_argument("--type", choices=["plot", "stats", "word", "tensor", "mne", "clean_raw", "study_report", "mi_report"], required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--job-id", default=None)
    p_exp.add_argument("--job-ids", nargs="+", default=None)
    p_exp.add_argument("--json", action="store_true")

    return parser


def _should_use_chinese_cli(args: argparse.Namespace) -> bool:
    if os.environ.get(ENV_LANG):
        return False
    for attr in ("goal", "message", "note"):
        val = getattr(args, attr, "")
        if val and re.search(r"[\u4e00-\u9fff]", str(val)):
            return True
    sid = getattr(args, "session", None)
    if sid:
        try:
            _, ws = _service(getattr(args, "workspace", None))
            sess = ws.sessions.get(sid)
            blob = " ".join([
                str(sess.get("title") or ""),
                *(str(m.get("text") or "") for m in (sess.get("messages") or [])[-4:]),
            ])
            if re.search(r"[\u4e00-\u9fff]", blob):
                return True
        except Exception:
            pass
    return False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    lang_ctx = source_language_scope() if _should_use_chinese_cli(args) else nullcontext()
    try:
        with lang_ctx:
            if args.group == "session" and args.session_cmd == "new":
                result = cmd_session_new(args)
            elif args.group == "session" and args.session_cmd == "add":
                result = cmd_session_add(args)
            elif args.group == "session" and args.session_cmd == "status":
                result = cmd_session_status(args)
            elif args.group == "review" and args.review_cmd == "list":
                result = cmd_review_list(args)
            elif args.group == "review" and args.review_cmd == "submit":
                result = cmd_review_submit(args)
            elif args.group == "chat":
                result = cmd_chat(args)
            elif args.group == "proposal":
                result = cmd_proposal(args)
            elif args.group == "dispatch":
                from .agent.orchestrator import dispatch_study_command
                _, ws = _service(args.workspace)
                result = dispatch_study_command(ws,args.session,args.command_id,json.loads(args.args),args.key,args.job_id)
            elif args.group == "export":
                result = cmd_export(args)
            else:
                parser.error("Unknown command")
                return 2
    except Exception as exc:
        err = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(err, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
