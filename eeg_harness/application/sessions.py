# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import sqlite3
from contextlib import closing
import threading
import time
from weakref import WeakValueDictionary
from ..core.store import atomic_write_json
from pathlib import Path
from typing import Any

from ..core.objects import new_id, now_iso, object_hash
from ..i18n import tr

_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_THREAD_LOCKS: WeakValueDictionary[str, threading.RLock] = WeakValueDictionary()
_SESSION_LOCK_LOCAL = threading.local()


_GENERIC_STEMS = frozenset({"record", "data", "eeg", "raw", "test", "sample", "subject"})


def automatic_title(session, *, lang=None):
    if session.get("title_locked"):
        return session["title"]
    first = next((m["text"] for m in session.get("messages", []) if m.get("role") == "user"), "")
    runs = session.get("runs") or []
    source = (runs[0].get("input_root") if runs else None) or session.get("draft", {}).get("input", "")
    if not first and not source:
        return session.get("title") or tr("新对话", lang=lang)
    p = Path(str(source).rstrip("/\\")) if source else None
    stem = p.stem if p else ""
    label = stem[:22]
    if p and stem and stem.casefold() in _GENERIC_STEMS:
        parent = p.parent.name
        ext = p.suffix.lstrip(".").upper()
        sid_tail = str(session.get("session_id") or "")[-4:]
        parts = []
        if parent and parent.casefold() not in {"tmp", "temp", "runs", "data", "raw", "eeg"}:
            parts.append(f"{parent[:12]}/{stem}")
        else:
            parts.append(stem)
        if ext:
            parts.append(ext)
        if len(runs) > 1:
            parts.append(tr("{n}条", n=len(runs), lang=lang))
        elif sid_tail:
            parts.append(f"#{sid_tail}")
        label = " · ".join(parts)[:28]
    elif len(runs) > 1 and label:
        label = f"{label[:18]} · {tr('{n}条', n=len(runs), lang=lang)}"
    if re.search(r"p300|p3(?:00)?\b", first + " " + stem, re.I):
        task = "P300 ERP"
    elif re.search(r"双任务|dual[ -]task", first, re.I):
        task = tr("双任务", lang=lang)
    elif re.search(r"运动想象|手部想象|motor imagery|\bMI\b|ERD|ERS\b", first, re.I):
        task = tr("运动想象", lang=lang)
    elif re.search(r"静息|resting", first, re.I):
        task = tr("静息态", lang=lang)
    elif re.search(r"统计|宽表|stats|statistics", first, re.I):
        task = tr("研究统计", lang=lang)
    elif re.search(r"ERP|诱发", first, re.I):
        task = "ERP"
    elif source or re.search(r"预处理|preprocess", first, re.I):
        task = tr("被试预处理", lang=lang)
    else:
        task = tr("脑电问答", lang=lang)
    return " · ".join(filter(None, (task, label)))


class SessionStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        return self.root / session_id / "session.json"

    def delete(self, session_id: str) -> bool:
        import shutil
        d = self.root / session_id
        if not d.exists():
            return False
        with self._session_lock(session_id):
            shutil.rmtree(d, ignore_errors=True)
        return not d.exists()

    @contextmanager
    def _session_lock(self, session_id: str, timeout_s: float = 5.0, *, filename="session.lock"):
        lock_path = self.root / session_id / filename
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        key = os.path.normcase(str(lock_path.resolve()))
        with _SESSION_LOCKS_GUARD:
            rlock = _SESSION_THREAD_LOCKS.get(key)
            if rlock is None:
                rlock = _SESSION_THREAD_LOCKS[key] = threading.RLock()
        with rlock:
            held: dict[str, int] | None = getattr(_SESSION_LOCK_LOCAL, "held", None)
            if held is None:
                held = _SESSION_LOCK_LOCAL.held = {}
            if held.get(key, 0) > 0:
                held[key] += 1
                try:
                    yield
                finally:
                    held[key] -= 1
                return
            deadline = time.monotonic() + timeout_s
            fh = lock_path.open("a+b")
            try:
                while True:
                    fh.seek(0)
                    try:
                        if os.name == "nt":
                            import msvcrt

                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(tr("会话写入锁超时：{session_id}", session_id=session_id))
                        time.sleep(0.015)
                held[key] = 1
                try:
                    yield
                finally:
                    held[key] = 0
                    fh.seek(0)
                    try:
                        if os.name == "nt":
                            import msvcrt

                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh, fcntl.LOCK_UN)
                    except OSError:
                        pass
            finally:
                fh.close()

    def _journal(self, sid):
        db = sqlite3.connect(self._path(sid).with_name("events.sqlite3"), timeout=5)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        return db

    def _save(self, session: dict, event_type=None, detail=None) -> dict:
        session["updated_at"] = now_iso()
        path = self._path(session["session_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        previous = old.get("journal_head")
        event = {"sequence": (previous or {}).get("sequence", 0) + 1,
                 "event_id": new_id("EV"), "time": session["updated_at"],
                 "type": event_type or ("session.updated" if old else "session.created"),
                 "detail": detail if detail is not None else {
                     "fields": sorted(k for k in session if k != "journal_head" and session[k] != old.get(k))}}
        # The snapshot acts as an outbox. Its last event repairs an interrupted journal insert.
        base = old if previous else {}
        patch = {}
        for key, value in session.items():
            if key == "journal_head" or (key in base and value == base[key]):
                continue
            prior = base.get(key)
            if isinstance(value,list) and isinstance(prior,list) and value[:len(prior)] == prior:
                patch[key] = {"append":value[len(prior):]}
            else:
                patch[key] = {"set":value}
        event["patch"] = patch
        event["deleted"] = sorted(set(base) - set(session) - {"journal_head"})
        session["journal_head"] = event
        with closing(self._journal(session["session_id"])) as db:
            if previous:
                with db:
                    db.execute("INSERT OR IGNORE INTO events VALUES (?,?)",
                               (previous["sequence"], json.dumps(previous, ensure_ascii=False)))
            atomic_write_json(path, session)
            with db:
                db.execute("INSERT INTO events VALUES (?,?)", (event["sequence"], json.dumps(event, ensure_ascii=False)))
        return session

    def events(self, sid):
        with self._session_lock(sid):
            head = self.get(sid).get("journal_head")
            if not head:
                return []
            with closing(self._journal(sid)) as db:
                rows = [json.loads(row[0]) for row in db.execute("SELECT body FROM events ORDER BY seq")]
            if not rows or rows[-1]["sequence"] < head["sequence"]:
                rows.append(head)
            return rows

    def replay(self, sid):
        projection = {}
        for event in self.events(sid):
            for key in event.get("deleted", []):
                projection.pop(key, None)
            for key, change in event.get("patch", {}).items():
                if "append" in change:
                    projection.setdefault(key, []).extend(change["append"])
                else:
                    projection[key] = change["set"]
        return projection

    @staticmethod
    def _update_report_delivery(session, card, receipt):
        from ..core.objects import sha256_file

        draft = session['draft']
        state = draft.get('runtime_state', {})
        item = state.get('materialized_items', {}).get('word_report')
        source = Path(card['evidence']['directory']) / 'report.docx'
        if not item or not any(Path(f['path']) == source for f in item['outputs']):
            return
        ledger = state['deliverables']['word_report']
        cohort = draft.get('cohort_state', {}).get('deliverables', {}).get('word_report')
        if receipt['decision'] == 'reject':
            item['status'] = ledger['status'] = 'rejected'
            if cohort:
                cohort['status'] = 'rejected'
            draft.pop('last_deliverables_stamp', None)
            return
        directory = Path(receipt['signed_directory'])
        files = [{'path': str(path), 'sha256': sha256_file(path), 'bytes': path.stat().st_size}
                 for path in sorted(directory.iterdir()) if path.is_file()]
        item['outputs'] = ledger['outputs'] = files
        if cohort:
            cohort.update(directory=str(directory), files=files, n_files=len(files))

    @staticmethod
    def _expire_mapping_cards(session, keep_id=None):
        for previous in session.get("pending_cards", []):
            if (previous.get("gate") == "study_mapping" and previous["status"] == "pending"
                    and previous["card_id"] != keep_id):
                previous.update(status="expired", reason="study_mapping_superseded")

    def set_card(self, sid, card):
        with self._session_lock(sid):
            session = self.get(sid)
            cards = session.setdefault("pending_cards", [])
            current = next((item for item in cards if item["card_id"] == card["card_id"]), None)
            if card.get("gate") == "study_mapping":
                if current is not None and current["status"] != "pending":
                    return current
                if card["status"] == "acted":
                    latest = next((c for c in reversed(cards) if c.get("gate") == "study_mapping"), None)
                    if latest is not current:
                        raise ValueError("stale_card")
                    if session["draft"].get("study_spec") != card["upstream_stamp"]["study"]:
                        raise ValueError("upstream_changed")
                if current is None or card["status"] == "acted":
                    self._expire_mapping_cards(session, card["card_id"])
            if current is None:
                cards.append(dict(card))
            elif current == card or current["status"] != "pending":
                return current
            else:
                current.update(card)
            receipt = card.get("receipt", {})
            if card["status"] == "acted" and receipt.get("review_level") == "human_verified":
                from ..runtime.handles import HandleRegistry
                handles = HandleRegistry(session["draft"].setdefault("handle_map", {}))
                action = {"gate": card.get("gate"), "decision": receipt.get("decision")}
                if card.get("job_id"):
                    action["job"] = handles.bind("JOB", card["job_id"])
                applied = receipt.get("applied") or {}
                if card.get("gate") == "review_ica":
                    action["remove"] = [i for i in applied.get("remove", []) if type(i) is int]
                elif card.get("gate") == "review_epochs":
                    action["rejected_count"] = len(applied.get("rejected_indices") or applied.get("rejected_uids", []))
                if card.get("gate") == "report_final" and card.get("scope") == "study":
                    self._update_report_delivery(session, card, receipt)
                if card.get("gate") == "study_mapping" and action["decision"] == "accept":
                    proposal = card["proposal"]
                    session["draft"].update(study_spec=proposal["study"], excluded_records=proposal.get("excluded_records", []))
                    state = session["draft"].setdefault("runtime_state", {})
                    state.update(agent_study=proposal.get("agent_study", {}), proposed_plan=None)
                session.setdefault("agent_ledger", []).append({"role": "system", "content": "[Human Action] " + json.dumps(action)})
            self._save(session, "card." + card["status"], card)
            return card

    def update_focus(self, sid, action, value):
        with self._session_lock(sid):
            session = self.get(sid)
            if action == "propose":
                session["handoff"] = dict(value)
            elif action == "select":
                session["focus"] = dict(value)
            elif action in {"accept", "dismiss"}:
                if (session.get("handoff") or {}).get("handoff_id") != value["handoff_id"]:
                    raise ValueError("stale_handoff")
                target = session.pop("handoff")
                if action == "accept":
                    session["focus"] = target["focus"]
            else:
                raise ValueError("unknown_focus_action")
            self._save(session, "focus." + {"propose":"proposed", "select":"selected", "accept":"accepted", "dismiss":"dismissed"}[action], value)
            return {key: session.get(key) for key in ("focus", "handoff")}

    def create(self, title: str = "新对话") -> dict:
        now = now_iso()
        session = {
            "schema_version": 1,
            "session_id": new_id("SES"),
            "agent_ledger": [],
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
            "pending_cards": [],
            "runs": [],
            "draft": {
                "input": "",
                "config": "",
                "mode": "semi_auto",
                "goal": "",
                "outputs": [],
            },
            "selections": {"data": [], "analysis": [], "report": []},
            "artifact_refs": [],
        }
        return self._save(session)

    def get(self, session_id: str) -> dict:
        path = self._path(session_id)
        if not path.exists():
            raise FileNotFoundError(tr("对话不存在：{session_id}", session_id=session_id))
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        sessions = []
        for path in self.root.glob("SES-*/session.json"):
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            sessions.append(session)
        return sorted(sessions, key=lambda item: item.get("updated_at", ""), reverse=True)

    def organize(self, session_id, *, title=None, pinned=None, archived=None):
        with self._session_lock(session_id):
            session = self.get(session_id)
            if title is not None:
                if not title.strip():
                    raise ValueError(tr("会话标题不能为空"))
                session.update(title=title.strip(), title_locked=True)
            for key, value in (("pinned", pinned), ("archived", archived)):
                if value is not None:
                    if type(value) is not bool:
                        raise ValueError(tr("无效的会话标记"))
                    session[key] = value
            return self._save(session)

    def update_draft(self, session_id: str, **patch) -> dict:
        with self._session_lock(session_id):
            session = self.get(session_id)
            allowed = {
                "input", "config", "mode", "goal", "outputs", "worklist_paths",
                "protocol_id", "protocol_matches", "mount_id", "intake_profile",
                "intake_aliases", "study_spec", "pending_request", "excluded_records",
                "requested_deliverables", "analysis_goal", "downstream_analyses", "plot_options", "tensor_options",
                "last_deliverables_stamp", "last_deliverables_dir",
            }
            if "config" in patch:
                patch.setdefault("protocol_id","")
                patch.setdefault("protocol_matches",{})
            if "input" in patch:
                patch.setdefault("plot_options", {})
                patch.setdefault("tensor_options", {})
                patch.setdefault("intake_profile", {})
                patch.setdefault("intake_aliases", {})
                patch.setdefault("pending_request", "")
                patch.setdefault("study_spec", None)
                patch.setdefault("excluded_records", [])
                patch.setdefault("last_deliverables_stamp", "")
                patch.setdefault("worklist_paths", [])
                patch.setdefault("protocol_matches", {})
                patch.setdefault("mount_id", new_id("MOUNT"))
                state = session["draft"].get("runtime_state", {})
                for field in ("agent_study", "proposed_plan", "followup_proposal", "confirmed_records",
                              "parameter_sources", "delivery_turn_id", "rework_jobs", "measurements",
                              "request_constraints", "pending_delivery_followup"):
                    state.pop(field, None)
            unknown = set(patch) - allowed
            if unknown:
                raise ValueError(tr("未知草稿字段：{fields}", fields=", ".join(sorted(unknown))))
            if patch.get("mode") not in (None, "auto", "semi_auto", "manual"):
                raise ValueError(tr("操作方式必须为 auto、semi_auto 或 manual"))
            if "study_spec" in patch:
                self._expire_mapping_cards(session)
            session["draft"].update(patch)
            return self._save(session)

    def add_message(self, session_id: str, role: str, text: str,
                    refs: list[dict] | None = None, kind: str = "text", **extra) -> dict:
        if role not in {"user", "agent", "system"}:
            raise ValueError(tr("未知消息角色：{role}", role=role))
        with self._session_lock(session_id):
            session = self.get(session_id)
            message = {
                "message_id": extra.pop("message_id", None) or new_id("MSG"),
                "role": role,
                "kind": kind,
                "text": text,
                "refs": refs or [],
                "created_at": now_iso(),
                **extra,
            }
            session["messages"].append(message)
            if role == "user" and text.strip() and not session.get("title_locked") and session["title"] == "新对话":
                session["title"] = automatic_title(session, lang="zh-CN")
            self._save(session)
            return message

    def update_message(self, sid, mid, **values):
        with self._session_lock(sid):
            session = self.get(sid)
            message = next(m for m in session["messages"] if m["message_id"] == mid)
            message.update(values)
            self._save(session)
            return message

    def upsert_delivery_card(self, session_id: str, card: dict) -> dict:
        """Idempotently deliver or update an immutable result card inside origin session."""
        delivery_key = str(card.get("delivery_key") or card.get("proposal_id") or "")
        if not delivery_key:
            raise ValueError(tr("投递卡片缺少唯一投递键"))
        with self._session_lock(session_id):
            session = self.get(session_id)
            existing = next(
                (m for m in session["messages"] if m.get("delivery_key") == delivery_key),
                None,
            )
            if existing is not None:
                existing.update(card)
                self._save(session)
                return existing
            msg = {
                "message_id": card.get("message_id") or new_id("MSG"),
                "role": card.get("role") or "agent",
                "kind": card.get("kind") or "text",
                "text": card.get("text") or "",
                "refs": card.get("refs") or [],
                "created_at": card.get("created_at") or now_iso(),
                **card,
                "delivery_key": delivery_key,
            }
            session["messages"].append(msg)
            self._save(session)
            return msg

    def link_run(self, session_id: str, run: dict, trigger_message_id=None) -> dict:
        with self._session_lock(session_id):
            session = self.get(session_id)
            if any(item["job_id"] == run["job_id"] for item in session["runs"]):
                raise ValueError(tr("执行已关联：{job_id}", job_id=run["job_id"]))
            if trigger_message_id:
                if not any(m["message_id"] == trigger_message_id for m in session["messages"]):
                    raise ValueError(tr("触发消息不属于当前会话"))
                run["trigger_message_id"] = trigger_message_id
            session["runs"].append(run)
            if len(session["runs"]) == 1 and not session.get("title_locked"):
                session["title"] = automatic_title(session, lang="zh-CN")
            self._save(session)
            return run

    def add_artifact_ref(self, session_id: str, ref: dict) -> dict:
        required = {"job_id", "artifact_id", "path", "kind"}
        missing = required - set(ref)
        if missing:
            raise ValueError(tr("产物引用缺少：{fields}", fields=", ".join(sorted(missing))))
        with self._session_lock(session_id):
            session = self.get(session_id)
            stable = dict(ref)
            stable["ref_id"] = new_id("REF")
            stable["added_at"] = now_iso()
            session["artifact_refs"].append(stable)
            self._save(session)
            return stable

    def select(self, session_id: str, domain: str, object_ids: list[str]) -> dict:
        if domain not in {"data", "analysis", "report"}:
            raise ValueError(tr("选择域必须为 data、analysis 或 report"))
        with self._session_lock(session_id):
            session = self.get(session_id)
            session["selections"][domain] = list(dict.fromkeys(object_ids))
            self._save(session)
            return session["selections"]

    def import_legacy_runs(self, jobs: list[dict]) -> None:
        linked = {run["job_id"] for session in self.list() for run in session.get("runs", [])}
        for job in jobs:
            # A removed conversation must stay removed when its run is retained.
            dismissed = self.root / "_dismissed_runs" / job["job_id"]
            if job["job_id"] in linked or dismissed.is_file():
                continue
            session = self.create()
            session["draft"]["input"] = job.get("input_root") or ""
            session["messages"].append({
                "message_id": new_id("MSG"), "role": "user", "kind": "text",
                "text": job.get("raw_request") or "历史执行", "refs": [],
                "created_at": job.get("created_at") or now_iso(),
            })
            session["runs"].append({
                "job_id": job["job_id"], "request": job.get("raw_request") or "",
                "input_root": job.get("input_root") or "", "config_path": "",
                "created_at": job.get("created_at") or now_iso(), "legacy": True,
            })
            session["title"] = automatic_title(session, lang="zh-CN")
            self._save(session)


class CommandRegistry:
    def __init__(self, workspace, session_id, handlers=None):
        self.workspace = workspace
        self.sid = session_id
        self.handlers = dict(handlers or {})
        self.handlers.update({"review.submit": self._review, "propose.focus": self._focus,
                              "accept.focus": lambda a: workspace.sessions.update_focus(session_id, "accept", a),
                              "dismiss.focus": lambda a: workspace.sessions.update_focus(session_id, "dismiss", a)})

    def dispatch(self, command_id, args, idempotency_key, *, mark_replay=False):
        if command_id not in self.handlers or not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("invalid_command")
        sessions = self.workspace.sessions
        sessions.get(self.sid)
        digest = object_hash([command_id, args])
        path = sessions._path(self.sid).with_name("commands.sqlite3")
        with sessions._session_lock(self.sid, 60, filename="commands.lock"), closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS receipts(key TEXT PRIMARY KEY,digest TEXT,body TEXT)")
            saved = db.execute("SELECT digest,body FROM receipts WHERE key=?", (idempotency_key,)).fetchone()
            if saved:
                saved_body = json.loads(saved[1]) if saved[1] is not None else None
                if isinstance(saved_body, dict) and "command_error" in saved_body:
                    # A prior failed validation must not poison future retries on the same
                    # idempotency key (e.g. user fixes invalid review inputs and re-submits).
                    with db:
                        db.execute("UPDATE receipts SET digest=?, body=NULL WHERE key=?", (digest, idempotency_key))
                else:
                    if saved[0] != digest:
                        # A CLI retry may follow a desktop decision. Only replay a completed
                        # receipt with the same payload, never submit under another actor.
                        if (not saved_body or command_id != "review.submit" or args.get("actor") != "cli-user"
                                or "advance" not in args or not saved_body.get("job_id")):
                            raise ValueError("idempotency_conflict")
                        desktop_args = dict(args, actor="user", advance=False)
                        if saved[0] != object_hash([command_id, desktop_args]):
                            raise ValueError("stale_card")
                    if saved[1] is not None:
                        return dict(saved_body, replayed=True) if mark_replay else saved_body
                    if command_id != "review.submit":
                        # A previous process may already have created scientific artifacts.
                        # TODO: recover other interrupted commands from their artifact receipts.
                        raise ValueError("command_interrupted_check_artifacts")
            else:
                with db:
                    db.execute("INSERT INTO receipts VALUES (?,?,NULL)", (idempotency_key, digest))
            try:
                result = self.handlers[command_id](json.loads(json.dumps(args)))
            except (ValueError, KeyError, OSError):
                with db:
                    db.execute("DELETE FROM receipts WHERE key=?", (idempotency_key,))
                raise
            with db:
                db.execute("UPDATE receipts SET body=? WHERE key=?", (json.dumps(result, ensure_ascii=False), idempotency_key))
            return result

    def _focus(self, args):
        focus = {key: args.get(key) for key in ("job_id", "artifact_id", "view_spec", "phase", "selection", "origin")}
        return self.workspace.sessions.update_focus(self.sid, "propose", {"handoff_id": new_id("HAND"), "focus": focus})

    def _review(self, args):
        ws = self.workspace
        session = ws.sessions.get(self.sid)
        card = next((c for c in session.get("pending_cards", []) if c["card_id"] == args["card_id"]), None)
        if not card or card["status"] == "expired":
            raise ValueError("stale_card")
        jid, gate = card["job_id"], card["gate"]
        actor = args.get("actor", "user")
        if actor not in {"user", "cli-user"}:
            raise ValueError("human_review_required")
        if gate == "cohort_stats_confirm":
            from ..runtime.cohort_gates import confirm_stats_gate
            return confirm_stats_gate(ws, self.sid, card, args["decision"], actor, note=args.get("note", ""))
        if gate == "report_final" and card.get("scope") == "study":
            if card["status"] == "acted":
                return card["receipt"]
            decision = args["decision"]
            if decision not in {"accept", "reject"}:
                raise ValueError("invalid_report_decision")
            receipt = {"card_id": card["card_id"], "gate": gate, "decision": decision, "review_level": "human_verified"}
            if args.get("note"):
                receipt["note"] = args["note"]
            if decision == "accept":
                from ..export.tables import sign_study_report
                try:
                    signed = sign_study_report(ws.store, card, actor)
                except (ValueError, FileNotFoundError) as exc:
                    ws.sessions.set_card(self.sid, {**card, "status": "expired", "reason": str(exc)})
                    raise
                receipt.update(signed_directory=signed["directory"], sha256=signed["manifest"]["sha256"])
            ws.sessions.set_card(self.sid, {**card, "status": "acted", "receipt": receipt})
            return receipt
        if gate == "study_triage":
            if args["decision"] not in {"accept", "reject"}:
                raise ValueError("invalid_triage_decision")
            if card["status"] == "acted":
                return card["receipt"]
            if args["decision"] == "accept":
                prop = card.get("proposal") or {}
                if prop.get("study_spec"):
                    ws.sessions.update_draft(self.sid, study_spec=prop["study_spec"], excluded_records=prop.get("excluded_records") or [])
                elif "excluded_records" in prop:
                    ws.sessions.update_draft(self.sid, excluded_records=prop.get("excluded_records") or [])
            receipt = {"card_id": card["card_id"], "gate": gate, "decision": args["decision"], "review_level": "human_verified"}
            ws.sessions.set_card(self.sid, {**card, "status": "acted", "receipt": receipt})
            return receipt
        if gate == "study_mapping":
            if args["decision"] not in {"accept", "reject"}:
                raise ValueError("invalid_mapping_decision")
            if card["status"] == "acted":
                return card["receipt"]
            if session["draft"].get("study_spec") != card["upstream_stamp"]["study"]:
                ws.sessions.set_card(self.sid, {**card,"status":"expired","reason":"upstream_changed"})
                raise ValueError("upstream_changed")
            receipt = {"card_id":card["card_id"],"decision":args["decision"],"review_level":"human_verified"}
            saved = ws.sessions.set_card(self.sid, {**card, "status":"acted", "receipt":receipt})
            if saved["status"] != "acted":
                raise ValueError("stale_card")
            return saved["receipt"]
        if jid not in {run["job_id"] for run in session["runs"]}:
            raise ValueError("invalid_target_ref")
        if card["status"] == "acted":
            receipt = dict(card["receipt"])
            if args.get("advance", True) and receipt["decision"] != "reject":
                receipt["job_state"] = ws.runner.run_to_next_gate(jid)["state"]
            return receipt
        review = ws.store.load_review(jid, gate)
        if not review or review.review_id != card["card_id"] or not matches_stamp(ws.store, card):
            ws.sessions.set_card(self.sid, {**card, "status": "expired", "reason": "upstream_changed"})
            raise ValueError("upstream_changed")
        decision = args["decision"]
        actor = args.get("actor", "user")
        if actor not in {"user", "cli-user"}:
            raise ValueError("human_review_required")
        if review.decision == "pending":
            applied = dict(args.get("applied") or {})
            if gate == "review_intake" and decision != "reject":
                ws.runner.confirm_intake(jid, applied, actor=actor, note=args.get("note", ""))
            elif gate == "review_epochs" and decision != "reject":
                ws.runner.confirm_epochs(jid, actor=actor, note=args.get("note", ""), selections=applied)
            else:
                if gate == "review_ica" and "remove" in applied:
                    allowed = {c["component"] for c in review.evidence.get("components", [])}
                    if any(type(i) is not int or i not in allowed for i in applied["remove"]):
                        raise ValueError("invalid_component")
                if decision == "reject":
                    applied["pause_after_reject"] = True
                review.evidence["review_level"] = "human_verified"
                review.decide(decision, actor, args.get("note", ""), applied)
                if gate == "report_final" and decision == "accept" and review.evidence.get("report_files"):
                    from ..report.batch import sign_record_report
                    review.evidence["signed_report"] = sign_record_report(ws.store, review)
                ws.store.save_review(review)
        review = ws.store.load_review(jid, gate)
        receipt = {"card_id": card["card_id"], "decision": review.decision, "applied": review.applied,
                   "review_level": "human_verified", "job_id": jid, "gate": gate}
        ws.sessions.set_card(self.sid, {**card, "status": "acted", "receipt": receipt})
        if args.get("advance", True):
            receipt["job_state"] = ws.runner.run_to_next_gate(jid)["state"]
        return receipt


def matches_stamp(store, card):
    if card["gate"] != "review_ica":
        return True
    aid = store.active_id(card["job_id"], "ica_fit")
    artifact = store.load_manifest(card["job_id"]).get(aid) if aid else None
    current = {aid: artifact.sha256} if artifact else {}
    if current and card.get("upstream_stamp") == current:
        from ..core.objects import sha256_file
        return sha256_file(store.active_path(card["job_id"], "ica_fit")) == artifact.sha256
    return not current and not card.get("upstream_stamp")


def publish_review(store, plan, review):
    sid = plan.parsed.get("session_id")
    if not sid:
        return
    sessions = SessionStore(store.root / "_sessions")
    if not sessions._path(sid).is_file():
        return
    for previous in sessions.get(sid).get("pending_cards", []):
        if previous["card_id"] == review.review_id:
            if previous["status"] == "pending" and not matches_stamp(store, previous):
                sessions.set_card(sid, {**previous, "status": "expired", "reason": "upstream_changed"})
                raise ValueError("upstream_changed")
            return
        if (previous.get("job_id"), previous.get("gate"), previous["status"]) == (review.job_id, review.gate, "pending") and previous["card_id"] != review.review_id:
            sessions.set_card(sid, {**previous, "status": "expired", "reason": "review_reopened"})
    aid = store.active_id(review.job_id, "ica_fit") if review.gate == "review_ica" else None
    artifact = store.load_manifest(review.job_id).get(aid) if aid else None
    sessions.set_card(sid, {"card_id": review.review_id, "job_id": review.job_id, "gate": review.gate,
                            "status": "pending", "upstream_stamp": {aid: artifact.sha256} if artifact else {},
                            **({"ica_fit_sha256": artifact.sha256} if artifact else {}),
                            "proposal": review.proposal, "evidence": review.evidence})


def submit_gate(workspace, sid, jid, gate, decision, applied=None, *, note="", actor="user", advance=True, card_id=None, mark_replay=False):
    review = workspace.store.load_review(jid, gate)
    if review is None or (card_id is not None and review.review_id != card_id):
        raise ValueError("stale_card")
    plan = workspace.store.load_plan(jid)
    if not plan.parsed.get("session_id"):
        plan.parsed["session_id"] = sid
    publish_review(workspace.store, plan, review)
    args = {"card_id":review.review_id, "decision":decision, "applied":applied or {}, "note":note, "actor":actor, "advance":advance}
    return CommandRegistry(workspace, sid).dispatch("review.submit", args, f"{review.review_id}:{decision}", mark_replay=mark_replay)
