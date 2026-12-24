# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for cohort member slots, adopted versions, and deliverable lineage."""
from __future__ import annotations

import importlib
from typing import Any

from ..core.objects import now_iso, object_hash


def make_slot_key(subject_id: str, task: str = "") -> str:
    sid = str(subject_id or "").strip() or "unknown"
    tsk = str(task or "").strip()
    return f"{sid}::{tsk}" if tsk else sid


def _job_slot_meta(store, job_id: str) -> tuple[str, str, str, dict[str, list[str]]]:
    cfg = store.load_config(job_id) or {}
    job = store.load_job(job_id) or {}
    ident = cfg.get("identity") or {}
    sid = str(ident.get("subject_id") or "").strip()
    tsk = str(cfg.get("task") or "").strip()
    if not sid or not tsk:
        guess_sid, guess_task = importlib.import_module("eeg_harness.application.wizard").infer_subject_and_task(job.get("input_root") or job_id)
        sid = sid or guess_sid or job_id
        tsk = tsk or guess_task
    ev_map = dict((cfg.get("intake") or {}).get("conditions") or {})
    return make_slot_key(sid, tsk), sid, tsk, ev_map


def ensure_cohort_state(workspace, session_id: str) -> dict[str, Any]:
    """Ensure session['draft']['cohort_state'] exists and reflects all session runs without duplicating adopted slots."""
    store = workspace.store
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        draft = sess.setdefault("draft", {})
        state = draft.get("cohort_state")
        changed = False
        if not isinstance(state, dict) or not isinstance(state.get("slots"), dict):
            state = {
                "version": 1,
                "active_cohort_id": "cohort-1",
                "slots": {},
                "slot_order": [],
                "deliverables": {},
                "cohorts": {},
                "updated_at": now_iso(),
            }
            draft["cohort_state"] = state
            changed = True

        slots: dict[str, dict[str, Any]] = state["slots"]
        slot_order: list[str] = list(state.get("slot_order") or [])

        # Backfill/sync existing runs into slots:
        # - First run seen for a (subject, task) becomes adopted_job_id automatically.
        # - Any subsequent forked/derived run for the same (subject, task) goes into candidates ONLY,
        #   preserving the user's explicit adopted choice until they click "Adopt"!
        # - If a run previously landed in a fallback JOB-* slot before identity.subject_id was saved,
        #   migrate and prune the stale fallback slot so one job never appears in two slots!
        for run in (sess.get("runs") or []):
            jid = run.get("job_id")
            if not jid or not store.exists(jid):
                continue
            slot_key, sid, tsk, ev_map = _job_slot_meta(store, jid)
            if slot_key != jid and jid in slots:
                stale_slot = slots[jid]
                stale_cands = [x for x in (stale_slot.get("candidates") or []) if x != jid]
                if not stale_cands:
                    slots.pop(jid, None)
                    if jid in slot_order:
                        slot_order.remove(jid)
                else:
                    stale_slot["candidates"] = stale_cands
                    if stale_slot.get("adopted_job_id") == jid:
                        stale_slot["adopted_job_id"] = stale_cands[0]
                changed = True
            if slot_key not in slots:
                slots[slot_key] = {
                    "slot_key": slot_key,
                    "subject_id": sid,
                    "task": tsk,
                    "adopted_job_id": jid,
                    "candidates": [jid],
                    "event_map": ev_map,
                    "input_root": (store.load_job(jid) or {}).get("input_root") or "",
                }
                if slot_key not in slot_order:
                    slot_order.append(slot_key)
                changed = True
            else:
                slot = slots[slot_key]
                cands = list(slot.get("candidates") or [])
                if jid not in cands:
                    cands.append(jid)
                    slot["candidates"] = cands
                    changed = True
                if not slot.get("adopted_job_id") or not store.exists(slot["adopted_job_id"]):
                    slot["adopted_job_id"] = jid
                    changed = True
                if not slot.get("event_map") and ev_map:
                    slot["event_map"] = ev_map
                    changed = True

        # Deduplicate: if a job_id appears in both a named slot and any leftover JOB-* fallback slot, prune fallback
        named_jobs: set[str] = set()
        for k, slot in slots.items():
            if not str(k).startswith("JOB-"):
                named_jobs.update(slot.get("candidates") or [])
                if slot.get("adopted_job_id"):
                    named_jobs.add(slot["adopted_job_id"])
        for k in list(slots.keys()):
            if str(k).startswith("JOB-"):
                slot = slots[k]
                remain = [j for j in (slot.get("candidates") or []) if j not in named_jobs]
                if not remain:
                    slots.pop(k, None)
                    if k in slot_order:
                        slot_order.remove(k)
                    changed = True
                elif remain != slot.get("candidates"):
                    slot["candidates"] = remain
                    if slot.get("adopted_job_id") not in remain:
                        slot["adopted_job_id"] = remain[0]
                    changed = True

        # Clean out any dead slot references
        for key in list(slots.keys()):
            slot = slots[key]
            valid_cands = [j for j in (slot.get("candidates") or []) if store.exists(j)]
            if not valid_cands:
                slots.pop(key, None)
                if key in slot_order:
                    slot_order.remove(key)
                changed = True
            else:
                if valid_cands != slot.get("candidates"):
                    slot["candidates"] = valid_cands
                    changed = True
                if slot.get("adopted_job_id") not in valid_cands:
                    slot["adopted_job_id"] = valid_cands[0]
                    changed = True

        state["slot_order"] = [k for k in slot_order if k in slots]
        if changed:
            state["updated_at"] = now_iso()
            workspace.sessions._save(sess)
        return state


def get_adopted_slots(workspace, session_id: str) -> list[dict[str, Any]]:
    state = ensure_cohort_state(workspace, session_id)
    slots = state.get("slots") or {}
    order = state.get("slot_order") or list(slots.keys())
    return [dict(slots[k]) for k in order if k in slots]


def unique_subject_count(workspace, session_id):
    from ..core.identity import pending_source_jobs
    slots = get_adopted_slots(workspace, session_id)
    held = pending_source_jobs(workspace.store, [s["adopted_job_id"] for s in slots])
    return len({s["subject_id"] for s in slots if s.get("subject_id") and s["adopted_job_id"] not in held})


def get_adopted_job_ids(workspace, session_id: str) -> list[str]:
    """Return strictly ONE adopted job_id per (subject, task) slot."""
    out: list[str] = []
    for slot in get_adopted_slots(workspace, session_id):
        jid = slot.get("adopted_job_id")
        if jid and workspace.store.exists(jid):
            out.append(jid)
    return out


def register_candidate_job(
    workspace,
    session_id: str,
    slot_key: str,
    job_id: str,
    *,
    adopt: bool = False,
) -> dict[str, Any]:
    """Register a derived job under a slot's candidates (never silently replacing adopted unless adopt=True)."""
    ensure_cohort_state(workspace, session_id)
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        state = sess["draft"]["cohort_state"]
        slots = state["slots"]
        if slot_key not in slots:
            _, sid, tsk, ev_map = _job_slot_meta(workspace.store, job_id)
            slots[slot_key] = {
                "slot_key": slot_key,
                "subject_id": sid,
                "task": tsk,
                "adopted_job_id": job_id,
                "candidates": [job_id],
                "event_map": ev_map,
                "input_root": (workspace.store.load_job(job_id) or {}).get("input_root") or "",
            }
            if slot_key not in state["slot_order"]:
                state["slot_order"].append(slot_key)
        else:
            slot = slots[slot_key]
            cands = list(slot.get("candidates") or [])
            if job_id not in cands:
                cands.append(job_id)
                slot["candidates"] = cands
            if adopt:
                slot["adopted_job_id"] = job_id
        state["updated_at"] = now_iso()
        workspace.sessions._save(sess)
        return dict(slots[slot_key])


def adopt_slot_candidate(workspace, session_id: str, slot_key: str, job_id: str) -> dict[str, Any]:
    """Atomically switch a slot's adopted version to job_id and mark cohort deliverables stale."""
    ensure_cohort_state(workspace, session_id)
    if not workspace.store.exists(job_id):
        raise ValueError(f"job_not_found:{job_id}")
    actual_slot, *_ = _job_slot_meta(workspace.store, job_id)
    if actual_slot != slot_key:
        raise ValueError("slot_identity_mismatch")
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        state = sess["draft"]["cohort_state"]
        slots = state["slots"]
        if slot_key not in slots:
            raise ValueError(f"slot_not_found:{slot_key}")
        slot = slots[slot_key]
        if job_id not in (slot.get("candidates") or []):
            slot.setdefault("candidates", []).append(job_id)
        slot["adopted_job_id"] = job_id
        for item in sess["draft"].get("runtime_state", {}).get("materialized_items", {}).values():
            if slot_key in item.get("depends_on_slots", []) and item["status"] == "fresh":
                item["status"] = "stale"
                entry = sess['draft']['runtime_state'].get('deliverables',{}).get(item['kind'],{})
                if entry.get('status') == 'fresh':
                    entry['status'] = 'stale'
        pending_followup = sess["draft"].get("runtime_state", {}).get("pending_delivery_followup")
        if isinstance(pending_followup, dict):
            allowed_rework = set(pending_followup.get("rework_jobs") or pending_followup.get("target_jobs") or [])
            if allowed_rework and job_id not in allowed_rework:
                sess["draft"]["runtime_state"].pop("pending_delivery_followup", None)
        # Mark previously materialized deliverables stale immediately
        for drec in (state.get("deliverables") or {}).values():
            if isinstance(drec, dict):
                drec["status"] = "stale"
        sess["draft"].pop("last_deliverables_stamp", None)
        state["updated_at"] = now_iso()
        workspace.sessions._save(sess)
        return dict(slot)


def register_cohort_snapshot(
    workspace,
    session_id: str,
    cohort_id: str,
    label: str,
    slot_job_map: dict[str, str],
    *,
    activate: bool = True,
) -> dict[str, Any]:
    """Record a named comparable cohort version (e.g. Cohort v1 vs Cohort v2 1-30Hz 25-IC)."""
    ensure_cohort_state(workspace, session_id)
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        state = sess["draft"]["cohort_state"]
        cohorts = state.setdefault("cohorts", {})
        if "cohort-1" not in cohorts and state.get("slots"):
            cohorts["cohort-1"] = {
                "cohort_id": "cohort-1",
                "label": "初始方案 (v1)",
                "slot_jobs": {k: v["adopted_job_id"] for k, v in state["slots"].items()},
                "created_at": state.get("updated_at") or now_iso(),
            }
        cohorts[cohort_id] = {
            "cohort_id": cohort_id,
            "label": label,
            "slot_jobs": dict(slot_job_map),
            "created_at": now_iso(),
        }
        for sk, jid in slot_job_map.items():
            if sk in state["slots"]:
                cands = list(state["slots"][sk].get("candidates") or [])
                if jid not in cands:
                    cands.append(jid)
                    state["slots"][sk]["candidates"] = cands
                if activate:
                    state["slots"][sk]["adopted_job_id"] = jid
        if activate:
            state["active_cohort_id"] = cohort_id
            for drec in (state.get("deliverables") or {}).values():
                if isinstance(drec, dict):
                    drec["status"] = "stale"
            sess["draft"].pop("last_deliverables_stamp", None)
        state["updated_at"] = now_iso()
        workspace.sessions._save(sess)
        return dict(cohorts[cohort_id])


def compute_job_lineage_fingerprint(store, job_id: str) -> dict[str, Any]:
    """Compute an exact, tamper-evident fingerprint of a job's active ICA, clean raw, epochs & branches."""
    job = store.load_job(job_id) or {}
    cfg = store.load_config(job_id) or {}
    active = job.get("active_artifacts") or {}
    rev_ica = store.load_review(job_id, "review_ica")
    rev_ep = store.load_review(job_id, "review_epochs")

    branch_ids = {
        slot: active[slot].get("id")
        for slot in sorted(active.keys())
        if slot == "epochs" or slot.startswith("epochs:")
    }
    payload = {
        "job_id": job_id,
        "state": job.get("state"),
        "config_hash": object_hash({
            "filter": cfg.get("filter"),
            "notch": cfg.get("notch"),
            "reference": cfg.get("reference"),
            "ica": cfg.get("ica"),
            "epoch": cfg.get("epoch"),
            "epoch_qc_mode": cfg.get("epoch_qc_mode"),
            "epoch_qc_uv": cfg.get("epoch_qc_uv"),
            "study_report": cfg.get("study_report"),
            "feature_operators": cfg.get("feature_operators"),
            "epoch_branches": cfg.get("epoch_branches"),
            "intake_conditions": (cfg.get("intake") or {}).get("conditions"),
        }),
        "raw_id": (active.get("raw") or {}).get("id"),
        "ica_fit_id": (active.get("ica_fit") or {}).get("id"),
        "ica_review_id": rev_ica.review_id if rev_ica else None,
        "ica_decision": rev_ica.decision if rev_ica else None,
        "ica_removed": sorted(
            int(x) for x in ((rev_ica.applied or {}).get("remove", []) if rev_ica else [])
        ),
        "epochs_ids": branch_ids,
        "epochs_review_id": rev_ep.review_id if rev_ep else None,
        "epochs_decision": rev_ep.decision if rev_ep else None,
    }
    payload["short_hash"] = object_hash(payload)[:10]
    return payload


DELIVERY_SCHEMA_VERSIONS = {"mi_erd_ers_figures": 2, "psd_figures": 2, "tensor": 2,
                            "mne_script": 2, "erp_figures": 2, "stats_table": 2, "word_report": 2}


def delivery_options(draft, kind):
    if kind == "tensor":
        return draft.get("tensor_options", {})
    return draft.get("plot_options", {}) if kind.endswith("_figures") else {}


def delivery_item_digest(kind, members, options):
    if kind != 'feature_table_csv' and any('erp_table' in member for member in members):
        members = [{key: value for key, value in member.items() if key != 'erp_table'} for member in members]
    inputs = [kind, members, options] if options else [kind, members]
    digest = object_hash(inputs)
    if kind in DELIVERY_SCHEMA_VERSIONS:
        return object_hash([digest, DELIVERY_SCHEMA_VERSIONS[kind]])
    return digest


def compute_cohort_fingerprint(workspace, session_id: str, requested_deliverables: list[str] | None = None) -> dict[str, Any]:
    """Compute the exact cohort input fingerprint across strictly adopted slots."""
    slots = get_adopted_slots(workspace, session_id)
    members: list[dict[str, Any]] = []
    for slot in slots:
        jid = slot["adopted_job_id"]
        fp = compute_job_lineage_fingerprint(workspace.store, jid)
        members.append({
            "slot_key": slot["slot_key"],
            "subject_id": slot["subject_id"],
            "task": slot["task"],
            **fp,
        })
    req = sorted(dict.fromkeys(str(x) for x in (requested_deliverables or [])))
    if 'feature_table_csv' in req:
        from ..measures.erp import metric_windows
        for member in members:
            jid = member['job_id']
            cfg = workspace.store.load_config(jid) or {}
            if cfg.get('feature_operators'):
                continue
            evoked = workspace.store.load_manifest(jid).by_kind('evoked')
            member['erp_table'] = {
                'windows_s': metric_windows(cfg),
                'evoked': {a.artifact_id: a.sha256 for a in evoked if not a.meta.get('superseded')
                           and member['epochs_ids'].get('epochs') in a.parents and a.step == 'erp'},
            }
    inputs = {"members": members, "requested": req}
    versions = {key: DELIVERY_SCHEMA_VERSIONS[key] for key in req if key in DELIVERY_SCHEMA_VERSIONS}
    if versions:
        inputs["delivery_schema_versions"] = versions
    draft = workspace.sessions.get(session_id)["draft"]
    if "tensor" in req and draft.get("tensor_options"):
        inputs["tensor_options"] = draft["tensor_options"]
    if any(k.endswith("_figures") for k in req):
        options = draft.get("plot_options")
        if options:
            inputs["plot_options"] = options
    digest = object_hash(inputs)
    return {
        "digest": digest,
        "short_hash": digest[:12],
        "n_adopted": len(members),
        "adopted_job_ids": [m["job_id"] for m in members],
        "members": members,
        "requested": req,
    }


def record_deliverables_fresh(
    workspace,
    session_id: str,
    fingerprint: dict[str, Any],
    sections: list[dict[str, Any]],
    out_root: str,
    *,
    all_succeeded: bool,
) -> None:
    """Persist deliverable lineage; ONLY mark stamp fresh when every requested deliverable succeeded."""
    ensure_cohort_state(workspace, session_id)
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        draft = sess.setdefault("draft", {})
        state = draft["cohort_state"]
        dmap = state.setdefault("deliverables", {})
        for sec in sections:
            etype = str(sec.get("export_type") or "")
            if not etype:
                continue
            dmap[etype] = {
                "export_type": etype,
                "label": sec.get("label") or etype,
                "directory": sec.get("directory") or out_root,
                "n_files": int(sec.get("n_files") or 0),
                "files": list(sec.get("files") or []),
                "summary": dict(sec.get("summary") or {}),
                "input_fingerprint": fingerprint["digest"],
                "short_hash": fingerprint["short_hash"],
                "adopted_job_ids": list(fingerprint["adopted_job_ids"]),
                "status": "fresh",
                "updated_at": now_iso(),
            }
        draft["last_deliverables_dir"] = str(out_root)
        if all_succeeded:
            draft["last_deliverables_stamp"] = fingerprint["digest"]
        else:
            draft.pop("last_deliverables_stamp", None)
        state["updated_at"] = now_iso()
        workspace.sessions._save(sess)


def find_slot_for_job(workspace, session_id: str, job_id: str) -> dict[str, Any] | None:
    """Return slot info owning job_id (either adopted or candidate) plus `is_adopted`."""
    if not session_id or not job_id:
        return None
    for slot in get_adopted_slots(workspace, session_id):
        cands = list(slot.get("candidates") or [])
        if slot.get("adopted_job_id") == job_id or job_id in cands:
            return {**slot, "is_adopted": slot.get("adopted_job_id") == job_id}
    return None


def on_job_updated(
    workspace,
    session_id: str,
    job_id: str | None = None,
    *,
    auto_materialize: bool = True,
) -> dict[str, Any]:
    """Backend coordinator hook called whenever a job advances, reopens, finishes, or changes adoption."""
    state = ensure_cohort_state(workspace, session_id)
    adopted = get_adopted_job_ids(workspace, session_id)
    all_completed = bool(adopted) and all(
        (workspace.store.load_job(jid) or {}).get("state") == "completed"
        for jid in adopted
    )
    materialized = None
    if auto_materialize and all_completed:
        sess = workspace.sessions.get(session_id)
        draft = sess.get("draft") or {}
        dmap = state.get("deliverables") or {}
        has_stale = (not draft.get("last_deliverables_stamp")) or any(
            isinstance(d, dict) and d.get("status") == "stale"
            for d in dmap.values()
        )
        if job_id is None or job_id in adopted or has_stale:
            materialized = importlib.import_module("eeg_harness.application.plan_composer").materialize_session_deliverables(
                workspace,
                session_id,
            )
    return {
        "adopted_job_ids": adopted,
        "all_completed": all_completed,
        "materialized": materialized,
    }


def adopt_and_sync(
    workspace,
    session_id: str,
    slot_key: str,
    job_id: str,
    *,
    auto_materialize: bool = True,
) -> dict[str, Any]:
    """Adopt a candidate job for a cohort slot and synchronize downstream cohort deliverables."""
    slot = adopt_slot_candidate(workspace, session_id, slot_key, job_id)
    sync_res = on_job_updated(
        workspace,
        session_id,
        job_id,
        auto_materialize=auto_materialize,
    )
    return {"slot": slot, **sync_res}


def switch_active_cohort(
    workspace,
    session_id: str,
    cohort_id: str,
    *,
    auto_materialize: bool = True,
) -> dict[str, Any]:
    """Switch the active comparable cohort version and refresh deliverables."""
    ensure_cohort_state(workspace, session_id)
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        draft = sess["draft"]
        state = draft["cohort_state"]
        cohorts = state.get("cohorts") or {}
        if cohort_id not in cohorts:
            raise ValueError(f"cohort_not_found:{cohort_id}")
        slot_jobs = cohorts[cohort_id].get("slot_jobs") or {}
        for sk, jid in slot_jobs.items():
            if sk in state["slots"] and workspace.store.exists(jid):
                cands = list(state["slots"][sk].get("candidates") or [])
                if jid not in cands:
                    cands.append(jid)
                    state["slots"][sk]["candidates"] = cands
                state["slots"][sk]["adopted_job_id"] = jid
        state["active_cohort_id"] = cohort_id
        for drec in (state.get("deliverables") or {}).values():
            if isinstance(drec, dict):
                drec["status"] = "stale"
        draft.pop("last_deliverables_stamp", None)
        state["updated_at"] = now_iso()
        workspace.sessions._save(sess)
    sync_res = on_job_updated(workspace, session_id, None, auto_materialize=auto_materialize)
    return {"cohort_id": cohort_id, **sync_res}
