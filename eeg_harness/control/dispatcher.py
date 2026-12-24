# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""One-job command journal. Domain facts remain in JobStore / StudyStore."""

from __future__ import annotations

from contextlib import contextmanager, closing
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
from ..core.store import atomic_output
from ..core.objects import ReviewDecision, Event, now_iso, object_hash
from ..i18n import tr
from ..measures.erp import difference_wave
from ..measures.base import FeatureSpec, FeatureResult, TensorArtifact
from .context import project, job_path
from .policy import ERP, decide

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="eeg-control")


def _open_wal_sqlite(db_path: Path, schema_fn):
    """Open SQLite with busy_timeout before first WAL transition and bounded init lock retry."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=15.0, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA synchronous=NORMAL")
        deadline = time.monotonic() + 12.0
        attempt = 0
        while True:
            try:
                mode_row = db.execute("PRAGMA journal_mode").fetchone()
                cur_mode = str(mode_row[0]).lower() if mode_row else ""
                if cur_mode != "wal":
                    with claim(db_path.parent / f".{db_path.stem}.init.lock") as acquired:
                        if not acquired:
                            raise sqlite3.OperationalError("database is locked during WAL init")
                        mode_row = db.execute("PRAGMA journal_mode").fetchone()
                        if (str(mode_row[0]).lower() if mode_row else "") != "wal":
                            db.execute("PRAGMA journal_mode=WAL")
                schema_fn(db)
                break
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and time.monotonic() < deadline:
                    attempt += 1
                    time.sleep(min(0.05, 0.004 * attempt) + random.uniform(0.0, 0.015))
                    continue
                raise
        return db
    except Exception:
        db.close()
        raise


@contextmanager
def journal(store, jid):
    def _ensure(db):
        with db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY, idem TEXT UNIQUE,
              fingerprint TEXT, actor TEXT, request TEXT, state TEXT, response TEXT, resolution TEXT)"""
            )

    d = job_path(store, jid) / "control"
    with closing(_open_wal_sqlite(d / "commands.sqlite", _ensure)) as db:
        with db:
            yield db


@contextmanager
def claim(path):
    # OS releases this lock even on process death. Deterministic, content-addressed
    # outputs allow a new client to finish a previously interrupted request.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        try:
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_UN)
            except OSError:
                pass


def refs_valid(r, jid):
    keys = {
        "job_id",
        "epochs_id",
        "epochs_hash",
        "mapping_hash",
        "mapping_review",
        "overlay_hash",
        "epoch_review",
    }
    return (
        isinstance(r, dict)
        and set(r) == keys
        and r["job_id"] == jid
        and all(
            v is None or isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", v)
            for v in r.values()
        )
        and all(
            isinstance(r[k], str) and re.fullmatch("[0-9a-f]{64}", r[k])
            for k in ("mapping_hash", "overlay_hash")
        )
    )


def _submit(
    store, jid, action, params, expected_refs, idempotency_key, *, actor, pinned=False
):
    if (
        action != ERP
        or not isinstance(params, dict)
        or set(params) - {"conditions", "channel", "window_ms"}
    ):
        raise ValueError("action or arguments not exposed")
    if not refs_valid(expected_refs, jid) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,96}", idempotency_key
    ):
        raise ValueError("invalid version or retry key")
    win = params.get("window_ms")
    if isinstance(win, list) and all(type(v) in (float, int) for v in win):
        params = {**params, "window_ms": list(map(float, win))}
    req = {"action": action, "params": params, "refs": expected_refs, "pinned": pinned}
    fingerprint = object_hash(req)
    key = idempotency_key  # Already scoped by JobStore/job, including cross-client retries.
    with journal(store, jid) as db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT * FROM commands WHERE idem=?", (key,)).fetchone()
        if prior:
            if prior["fingerprint"] != fingerprint:
                raise ValueError("retry key reused for different request")
            return {
                "task_id": prior["id"],
                "state": prior["state"],
                **json.loads(prior["response"]),
            }
        c = project(store, jid, expected_refs["epochs_id"] if pinned else None)[0]
        verdict = decide(c, action, params, expected_refs)
        state = verdict.pop("state")
        if state == "ready":
            state = "queued"
        tid = "TASK-" + uuid4().hex
        db.execute(
            "INSERT INTO commands VALUES(?,?,?,?,?,?,?,NULL)",
            (tid, key, fingerprint, actor, json.dumps(req), state, json.dumps(verdict)),
        )
    if state == "queued":
        _schedule(store, jid, tid)
    return {"task_id": tid, "state": state, **verdict}


def submit_action(store, jid, action, params, expected_refs, idempotency_key):
    """Trusted local program/desktop adapter; no actor field in the request."""
    return _submit(
        store, jid, action, params, expected_refs, idempotency_key, actor="local"
    )


def external_submit(store, jid, action, params, expected_refs, idempotency_key):
    return _submit(
        store, jid, action, params, expected_refs, idempotency_key, actor="mcp_client"
    )


def _erp_payload(jid, action, params, refs, c, ep, labels, channels, resolution_id):
    """Build the frozen condition-difference result for one ERP-family action."""
    pair = [labels[k] for k in params["conditions"]]
    ch = channels[params["channel"]]
    times, delta, counts, val = difference_wave(ep, pair, ch, params["window_ms"])
    row = {
        "subject_id": "local",
        "record_id": jid,
        "condition": " - ".join(pair),
        "roi": ch,
        "method": action,
        "window_name": "requested",
        "band": None,
        "unit": "µV",
        "value": float(val),
        "flags": [],
    }
    spec_params = {"params": params, "refs": refs}
    if resolution_id is not None:
        spec_params["resolution_id"] = resolution_id
    result = FeatureResult(
        FeatureSpec(action, spec_params),
        [row],
        TensorArtifact(
            delta, [{"name": "time_ms", "values": times.tolist()}], "µV"
        ),
        {
            refs["epochs_id"]: refs["epochs_hash"],
            "intake": refs["mapping_hash"],
            "binding": c["binding"],
        },
    )
    return {
        "result": result,
        "times": times,
        "delta": delta,
        "val": val,
        "counts": counts,
        "pair": pair,
        "channel": ch,
    }


# Domain actions the journal may dispatch. Adding a compute step means adding a
# payload builder here, not editing the journal state machine below.
EXECUTORS = {ERP: _erp_payload}


def _execute(store, jid, tid):
    folder = job_path(store, jid) / "control"
    with claim(folder / (tid + ".lock")) as acquired:
        if not acquired:
            return
        with journal(store, jid) as db:
            r = db.execute("SELECT * FROM commands WHERE id=?", (tid,)).fetchone()
            if not r or r["state"] not in ("queued", "running"):
                return
            db.execute("UPDATE commands SET state='running' WHERE id=?", (tid,))
        req = json.loads(r["request"])
        refs = req["refs"]
        action = req.get("action", "")
        try:
            compute = EXECUTORS[action]
            aid = refs["epochs_id"] if req["pinned"] else None
            c, ep, labels, channels = project(store, jid, aid, preload=True)
            outcome = decide(c, action, req["params"], refs)
            state = outcome.pop("state")
            if state == "ready":
                params = req["params"]
                built = compute(
                    jid,
                    action,
                    params,
                    refs,
                    c,
                    ep,
                    labels,
                    channels,
                    req.get("resolution_id"),
                )
                result = built["result"]
                # Re-check after loading/computation. Results only refer to frozen input bytes.
                after = project(store, jid, aid)[0]
                if after["refs"] != refs:
                    state = "stale_input"
                    outcome = {"expected_refs": refs, "current_refs": after["refs"]}
                elif (last := decide(after, action, params))["state"] != "ready":
                    state = last.pop("state")
                    outcome = last
                else:
                    times, delta = built["times"], built["delta"]
                    pair, ch = built["pair"], built["channel"]
                    digest = result.save(folder / "results")
                    from matplotlib.figure import Figure
                    from matplotlib.backends.backend_agg import FigureCanvasAgg

                    fig = Figure(figsize=(6, 3), layout="constrained")
                    FigureCanvasAgg(fig)
                    ax = fig.subplots()
                    ax.plot(times, delta)
                    ax.axvspan(*params["window_ms"], alpha=0.15)
                    ax.set(
                        xlabel="ms",
                        ylabel="µV",
                        title=f"{ch}: {pair[0]} − {pair[1]}",
                    )
                    dest = folder / (digest + ".png")
                    with atomic_output(dest) as stream:
                        fig.savefig(stream, format="png")
                    state = "completed"
                    outcome = {
                        "result_id": digest,
                        "mean_difference_uv": built["val"],
                        "n_trials": built["counts"],
                    }
        except Exception as exc:
            state = "failed"
            outcome = {"error": type(exc).__name__}
        with journal(store, jid) as db:
            db.execute(
                "UPDATE commands SET state=?, response=? WHERE id=?",
                (state, json.dumps(outcome), tid),
            )


def task_status(store, jid, task_id, summary=False):
    with journal(store, jid) as db:
        r = db.execute("SELECT * FROM commands WHERE id=?", (task_id,)).fetchone()
    if not r:
        raise ValueError("unknown task in this scope")
    state = r["state"]
    if state in ("queued", "running"):
        _schedule(store, jid, task_id)
    detail = json.loads(r["response"])
    if state == "awaiting_review":
        req = json.loads(r["request"])
        fresh = project(store, jid)[0]
        live = decide(fresh, ERP, req["params"])
        if live["state"] != "awaiting_review" or live.get("review_id") != detail.get(
            "review_id"
        ):
            state = "review_updated"
            detail = {
                "current_refs": fresh["refs"],
                "next": live["state"],
                "resubmit": True,
            }
        else:
            detail.update(live)
    if state == "completed" and summary:
        out = FeatureResult.load(
            job_path(store, jid) / "control" / "results", detail["result_id"]
        )
        detail["mean_difference_uv"] = out.rows[0]["value"]
    elif state == "completed":
        detail = {"result_id": detail["result_id"]}
    return {"task_id": task_id, "state": state, **detail, "resolution": r["resolution"]}


# Bound polling to one outstanding future per command per process.
from threading import Lock

_pending = set()
_guard = Lock()


def _schedule(store, jid, tid):
    key = (store.root, jid, tid)
    with _guard:
        if key in _pending:
            return
        _pending.add(key)

    def work():
        try:
            _execute(store, jid, tid)
        finally:
            with _guard:
                _pending.discard(key)

    _pool.submit(work)


def latest_card(store, jid):
    if not (job_path(store, jid) / "control/commands.sqlite").exists():
        return None
    with journal(store, jid) as db:
        r = db.execute(
            "SELECT id,request FROM commands WHERE state='stale_input' AND resolution IS NULL ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if not r:
        return None
    return {"request": json.loads(r["request"]), **task_status(store, jid, r["id"])}


def confirm_version(store, jid, refs):
    """Local user gesture only; grants descriptive analysis of this exact binding."""
    c = project(store, jid, refs["epochs_id"])[0]
    if c["refs"] != refs or not refs["epochs_id"] or not c["has_mapping"]:
        raise ValueError("inputs changed or unmapped")
    for g in ("review_intake", "review_epochs", "review_ica", "review_eog"):
        r = c["reviews"].get(g, {})
        if r.get("decision") in ("reject", "pending"):
            raise ValueError(tr("请先处理原工作台复核：{gate}", gate=g))
    gate = "control_" + c["binding"]
    old = store.load_review(jid, gate)
    if old and old.decision == "accept":
        return
    r = ReviewDecision(
        "REVIEW-" + c["binding"][:24], jid, gate, evidence={"refs": refs}
    )
    r.decide("accept", "user", applied={"binding": c["binding"]})
    store.save_review(r)
    store.append_event(
        Event(
            now_iso(),
            jid,
            "user",
            "control.version_confirmed",
            r.review_id,
            {"binding": c["binding"]},
        )
    )


def resolve_card(store, jid, tid, choice, seen_refs):
    """Invoked only by the two local buttons. Never exposed over MCP."""
    with journal(store, jid) as db:
        r = db.execute("SELECT * FROM commands WHERE id=?", (tid,)).fetchone()
    if not r or r["state"] != "stale_input" or choice not in ("pin", "refresh"):
        raise ValueError("invalid conflict")
    if r["resolution"]:
        return task_status(store, jid, r["resolution"])
    req = json.loads(r["request"])
    old = req["refs"]
    current = project(store, jid)[0]
    if current["refs"] != seen_refs:
        raise ValueError(tr("版本又有变化，请重新查看卡片"))
    c = project(store, jid, old["epochs_id"] if choice == "pin" else None)[0]
    changed_map = (
        old["mapping_hash"] != c["refs"]["mapping_hash"]
        or old["mapping_review"] != c["refs"]["mapping_review"]
    )
    if changed_map and choice == "pin":
        raise ValueError(tr("映射已更新，请重新选择条件，不可复用旧方向"))
    if choice == "pin" and (
        c["refs"]["epochs_hash"] != old["epochs_hash"] or not old["epochs_id"]
    ):
        raise ValueError(tr("历史版本已损坏或不可用"))
    with journal(store, jid) as db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute(
            "SELECT resolution FROM commands WHERE id=?", (tid,)
        ).fetchone()[0]
        if saved:
            return {"task_id": saved, "state": "already_resolved"}
        if not changed_map:
            confirm_version(store, jid, c["refs"])
        fresh = project(store, jid, c["refs"]["epochs_id"])[0]
        # Record user intent before dispatch; no new approval is inferred from the stale call.
        store.append_event(
            Event(
                now_iso(),
                jid,
                "user",
                "control.resolve",
                tid,
                {"choice": choice, "old": old, "selected": fresh["refs"]},
            )
        )
        # Commit the new command and resolution together.
        new = "TASK-" + uuid4().hex
        newreq = dict(
            req,
            params={} if changed_map else req["params"],
            refs=fresh["refs"],
            pinned=choice == "pin",
            resolution_id=tid + ":" + choice,
        )
        verdict = decide(fresh, ERP, newreq["params"])
        state = verdict.pop("state")
        if state == "ready":
            state = "queued"
        db.execute(
            "INSERT INTO commands VALUES(?,?,?,?,?,?,?,NULL)",
            (
                new,
                "resolve:" + tid,
                object_hash(newreq),
                "desktop",
                json.dumps(newreq),
                state,
                json.dumps(verdict),
            ),
        )
        db.execute("UPDATE commands SET resolution=? WHERE id=?", (new, tid))
    if state == "queued":
        _schedule(store, jid, new)
    return {"task_id": new, "state": state}



def bind_record_action(store, job_id, action, params):
    from ..tools.registry import RECORD_ACTIONS

    spec = RECORD_ACTIONS[action]
    issues = spec.validate(params)
    if issues or set(params) != set(spec.params):
        raise ValueError(" · ".join(issues) or tr("操作参数与所选视图不符"))
    if not job_id or not store.active_id(job_id, "epochs"):
        raise ValueError(tr("当前对象没有单试次分段。仍可查看已有平均波。"))
    snapshot, _, _, channels = project(store, job_id)
    if action == "alpha_wpli" and not snapshot["refs"]["epoch_review"]:
        ep_rev = store.load_review(job_id, "review_epochs")
        if not (ep_rev and ep_rev.decided_by == "erp_core_demo_policy"):
            raise ValueError(tr("追加计算前请先确认分段版本"))
    if "channel" in params:
        name = next((name for name in channels.values() if name.casefold() == params["channel"].casefold()), None)
        if name is None:
            raise ValueError(tr("当前分段没有可用导联 {channel}", channel=params["channel"]))
        params = {"channel": name}
    return {"job_id": job_id, "action": action, "params": params, "refs": snapshot["refs"]}


def checked_record_action(store, binding):
    current = bind_record_action(store, binding["job_id"], binding["action"], binding["params"])
    core_keys = ("job_id", "action", "params", "refs")
    if any(current.get(k) != binding.get(k) for k in core_keys):
        raise ValueError(tr("数据版本已变化，请重新发起操作"))
    return store.active_path(binding["job_id"], "epochs")


def compute_cache_key(
    action_id: str,
    parent_hashes: dict[str, Any] | list[Any],
    compute_params: dict[str, Any] | None = None,
    *,
    pipeline_version: str = "1",
) -> str:
    """Compute deterministic cache key strictly from compute inputs (never view_spec)."""
    return object_hash(
        {
            "action_id": str(action_id),
            "parent_hashes": parent_hashes,
            "compute_params": compute_params or {},
            "pipeline_version": str(pipeline_version),
        }
    )


def is_pid_alive(pid: int | None) -> bool:
    """Check cross-platform whether an OS process holding a lease is still alive."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _canonical_json(value) -> str:
    """Serialize business identity payloads canonically (sorted keys, preserved list order)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_proposal_identity(claim_spec: dict, workspace_root: Path | str) -> tuple[str, str]:
    """Build canonical payload JSON + identity hash excluding transient timestamps/PIDs/retries."""
    source_kind = "golden" if claim_spec.get("source_kind") == "golden" else "workspace"
    source_root = str(Path(claim_spec.get("source_store_root") or workspace_root).resolve())
    target_root = str(Path(claim_spec.get("target_store_root") or workspace_root).resolve())
    payload = claim_spec.get("payload") if isinstance(claim_spec.get("payload"), dict) else (claim_spec.get("payload") or {})
    canonical_payload = _canonical_json(payload)
    identity_doc = {
        "source_kind": source_kind,
        "source_store_root": source_root,
        "target_store_root": target_root,
        "base_job_id": str(claim_spec.get("base_job_id") or "").strip(),
        "parent_hash": str(claim_spec.get("parent_hash") or "").strip(),
        "session_id": str(claim_spec.get("session_id") or "").strip(),
        "message_id": str(claim_spec.get("message_id") or "").strip(),
        "payload": json.loads(canonical_payload),
    }
    return canonical_payload, object_hash(identity_doc)


def _ensure_proposal_claims_schema(db) -> None:
    with db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS proposal_claims(
                proposal_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_store_root TEXT NOT NULL,
                base_job_id TEXT NOT NULL,
                target_store_root TEXT NOT NULL,
                parent_hash TEXT NOT NULL,
                derived_job_id TEXT NOT NULL,
                state TEXT NOT NULL,
                owner_pid INTEGER NOT NULL,
                heartbeat_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                target_spec_json TEXT DEFAULT '',
                delivery_key TEXT NOT NULL,
                delivered INTEGER DEFAULT 0,
                error TEXT DEFAULT '',
                identity_hash TEXT DEFAULT ''
            )"""
        )
        cols = {str(r[1]) for r in db.execute("PRAGMA table_info(proposal_claims)").fetchall()}
        if "identity_hash" not in cols:
            db.execute("ALTER TABLE proposal_claims ADD COLUMN identity_hash TEXT DEFAULT ''")


@contextmanager
def store_journal(store):
    """Store-wide WAL SQLite journal for transactional proposal claims & card delivery."""
    d = store.root / "_control"
    with closing(_open_wal_sqlite(d / "dispatch.sqlite", _ensure_proposal_claims_schema)) as db:
        with db:
            yield db


def claim_proposal(workspace, claim_spec: dict) -> dict:
    """Atomically claim a proposal_id before creating directories or running jobs."""
    from ..agent.intent import IntentError

    proposal_id = str(claim_spec.get("proposal_id") or "").strip()
    session_id = str(claim_spec.get("session_id") or "").strip()
    message_id = str(claim_spec.get("message_id") or "").strip()
    base_job_id = str(claim_spec.get("base_job_id") or "").strip()
    parent_hash = str(claim_spec.get("parent_hash") or "").strip()
    if not (proposal_id and session_id and base_job_id and parent_hash):
        raise ValueError(tr("提案认领参数不完整"))
    source_kind = "golden" if claim_spec.get("source_kind") == "golden" else "workspace"
    source_root = str(Path(claim_spec.get("source_store_root") or workspace.store.root).resolve())
    target_root = str(Path(claim_spec.get("target_store_root") or workspace.store.root).resolve())
    derived_job_id = str(
        claim_spec.get("derived_job_id")
        or ("JOB-" + object_hash([session_id, message_id or proposal_id, base_job_id])[:24])
    )
    delivery_key = str(claim_spec.get("delivery_key") or f"DLV-{proposal_id}")
    payload_json, identity_hash = canonical_proposal_identity(claim_spec, workspace.store.root)

    with store_journal(workspace.store) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT * FROM proposal_claims WHERE proposal_id=?", (proposal_id,)).fetchone()
        if existing is not None:
            existing_hash = str(existing["identity_hash"] or "").strip()
            if not existing_hash:
                _, existing_hash = canonical_proposal_identity(
                    {
                        "source_kind": existing["source_kind"],
                        "source_store_root": existing["source_store_root"],
                        "target_store_root": existing["target_store_root"],
                        "base_job_id": existing["base_job_id"],
                        "parent_hash": existing["parent_hash"],
                        "session_id": existing["session_id"],
                        "message_id": existing["message_id"],
                        "payload": json.loads(existing["payload_json"]) if existing["payload_json"] else {},
                    },
                    workspace.store.root,
                )
            if existing_hash != identity_hash:
                raise IntentError(
                    "proposal_payload_conflict",
                    tr("提案认领冲突：同一提案编号绑定了不同的执行参数或目标对象。"),
                )
            return {
                "already_claimed": True,
                "proposal_id": existing["proposal_id"],
                "session_id": existing["session_id"],
                "message_id": existing["message_id"],
                "derived_job_id": existing["derived_job_id"],
                "state": existing["state"],
                "delivered": bool(existing["delivered"]),
                "delivery_key": existing["delivery_key"],
                "owner_pid": int(existing["owner_pid"]),
                "target_spec": json.loads(existing["target_spec_json"]) if existing["target_spec_json"] else None,
            }
        db.execute(
            """INSERT INTO proposal_claims(
                proposal_id, session_id, message_id, source_kind, source_store_root,
                base_job_id, target_store_root, parent_hash, derived_job_id, state,
                owner_pid, heartbeat_at, payload_json, target_spec_json, delivery_key, delivered, error, identity_hash
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'',?,0,'',?)""",
            (
                proposal_id,
                session_id,
                message_id,
                source_kind,
                source_root,
                base_job_id,
                target_root,
                parent_hash,
                derived_job_id,
                "claimed",
                os.getpid(),
                now_iso(),
                payload_json,
                delivery_key,
                identity_hash,
            ),
        )
    return {
        "already_claimed": False,
        "proposal_id": proposal_id,
        "session_id": session_id,
        "message_id": message_id,
        "derived_job_id": derived_job_id,
        "state": "claimed",
        "delivered": False,
        "delivery_key": delivery_key,
        "owner_pid": os.getpid(),
        "target_spec": None,
    }


def mark_proposal_state(
    store,
    proposal_id: str,
    state: str,
    *,
    target_spec: dict | None = None,
    error: str = "",
    delivered: bool | None = None,
) -> None:
    """Atomically advance claim lease, heartbeat, target_spec, or terminal status."""
    with store_journal(store) as db:
        db.execute("BEGIN IMMEDIATE")
        fields = ["state=?", "owner_pid=?", "heartbeat_at=?", "error=?"]
        values: list = [state, os.getpid(), now_iso(), str(error or "")]
        if target_spec is not None:
            fields.append("target_spec_json=?")
            values.append(json.dumps(target_spec, ensure_ascii=False))
        if delivered is not None:
            fields.append("delivered=?")
            values.append(1 if delivered else 0)
        values.append(proposal_id)
        db.execute(f"UPDATE proposal_claims SET {', '.join(fields)} WHERE proposal_id=?", values)


def deliver_proposal_card(
    workspace,
    proposal_id: str,
    text: str,
    target_spec: dict,
    *,
    golden_store=None,
) -> dict:
    """Verify frozen artifact bytes first, then idempotently deliver card into origin session."""
    from ..core.addressing import verify_target_spec

    verified = verify_target_spec(target_spec, workspace.store, golden_store)
    target_spec = {
        **target_spec,
        "source_kind": verified["source_kind"],
        "store_root": str(verified["store"].root.resolve()),
        "job_id": verified["job_id"],
        "artifact_id": (verified["artifact"] or {}).get("artifact_id") or target_spec.get("artifact_id", ""),
        "sha256": verified["sha256"],
    }
    with store_journal(workspace.store) as db:
        row = db.execute("SELECT * FROM proposal_claims WHERE proposal_id=?", (proposal_id,)).fetchone()
        if row is None:
            raise ValueError(tr("未找到提案认领记录：{pid}", pid=proposal_id))
        session_id = row["session_id"]
        delivery_key = row["delivery_key"]
        derived_job_id = row["derived_job_id"]
        origin_msg_id = row["message_id"]

    card = workspace.sessions.upsert_delivery_card(
        session_id,
        {
            "delivery_key": delivery_key,
            "proposal_id": proposal_id,
            "role": "agent",
            "kind": "action_delivery",
            "text": text,
            "derived_job_id": derived_job_id,
            "target_spec": target_spec,
        },
    )
    with workspace.sessions._session_lock(session_id):
        sess = workspace.sessions.get(session_id)
        if origin_msg_id:
            msg = next((m for m in sess["messages"] if m["message_id"] == origin_msg_id), None)
            if msg and isinstance(msg.get("proposal"), dict):
                msg["proposal"].update(
                    status="accepted",
                    derived_job_id=derived_job_id,
                    delivery_key=delivery_key,
                    target_spec=target_spec,
                )
                workspace.sessions._save(sess)
    mark_proposal_state(workspace.store, proposal_id, "completed", target_spec=target_spec, delivered=True)
    return card


def reconcile_on_startup(
    workspace,
    *,
    golden_store=None,
    stale_pid_checker=None,
) -> list[dict]:
    """Reconcile interrupted proposal claims across crashes without colliding with live workers."""
    pid_alive = stale_pid_checker or is_pid_alive
    outcomes: list[dict] = []
    with store_journal(workspace.store) as db:
        rows = db.execute("SELECT * FROM proposal_claims WHERE delivered=0 AND state NOT IN ('cancelled')").fetchall()
    for row in rows:
        pid_val = int(row["owner_pid"])
        prop_id = row["proposal_id"]
        sid = row["session_id"]
        mid = row["message_id"]
        jid = row["derived_job_id"]
        state = row["state"]
        # Point 4: Artifact written and ready, card not yet delivered -> idempotent deliver now
        if row["target_spec_json"]:
            try:
                tspec = json.loads(row["target_spec_json"])
                payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
                deliver_proposal_card(
                    workspace,
                    prop_id,
                    payload.get("delivery_text") or tr("后台计算已完成并附结果视图。"),
                    tspec,
                    golden_store=golden_store,
                )
                outcomes.append({"proposal_id": prop_id, "action": "completed_pending_delivery", "job_id": jid})
                continue
            except Exception as exc:
                mark_proposal_state(workspace.store, prop_id, "recoverable", error=type(exc).__name__)
                outcomes.append({"proposal_id": prop_id, "action": "marked_recoverable", "job_id": jid})
                continue
        # Live worker still owns this proposal -> do NOT disturb
        if pid_alive(pid_val) and state in {"claimed", "running"}:
            outcomes.append({"proposal_id": prop_id, "action": "kept_live_worker", "job_id": jid})
            continue
        # Dead worker lease -> mark recoverable so user can cleanly retry without orphans
        if workspace.store.exists(jid):
            try:
                job = workspace.store.load_job(jid)
                if job.get("state") in {"created", "running"}:
                    job["state"] = "failed"
                    job["error"] = tr("进程意外中断，可恢复重算")
                    workspace.store.save_job(job)
            except Exception:
                pass
        else:
            # Crash point 2: claimed before dir creation -> reset proposal to pending so UI isn't wedged
            if mid:
                try:
                    with workspace.sessions._session_lock(sid):
                        sess = workspace.sessions.get(sid)
                        msg = next((m for m in sess["messages"] if m["message_id"] == mid), None)
                        if msg and isinstance(msg.get("proposal"), dict) and msg["proposal"].get("status") != "accepted":
                            msg["proposal"]["status"] = "pending"
                            msg["proposal"]["recovery_note"] = tr("上次确认前进程中断，可重新确认")
                            workspace.sessions._save(sess)
                except FileNotFoundError:
                    pass
        mark_proposal_state(workspace.store, prop_id, "recoverable", error="process_exited")
        outcomes.append({"proposal_id": prop_id, "action": "marked_stale_recoverable", "job_id": jid})
    return outcomes
