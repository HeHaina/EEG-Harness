"""Persistent controls shared by the dialogue, runner and delivery workers."""
from ..core.objects import new_id, now_iso


class SessionCoordinator:
    def __init__(self, workspace, session_id):
        self.sessions = workspace.sessions
        self.store = workspace.store
        self.sid = session_id

    def snapshot(self):
        return self.sessions.get(self.sid)["draft"].get("runtime_state", {})

    def change(self, event, operation):
        with self.sessions._session_lock(self.sid):
            session = self.sessions.get(self.sid)
            state = session["draft"].setdefault("runtime_state", {"version": 1})
            result = operation(state, session)
            state["state_seq"] = state.get("state_seq", 0) + 1
            self.sessions._save(session, event)
            return result

    def request_stop(self):
        self.change("runtime.stop_requested", lambda state, _: state.update(stop_requested=True, phase="stopping"))

    def is_cancelled(self):
        return bool(self.snapshot().get("stop_requested"))

    def checkpoint(self, boundary):
        from .deliverables import apply_inbox
        apply_inbox(self, boundary)
        return self.is_cancelled() or bool(self.pending_turn())

    def pending_turn(self):
        return next((item for item in self.snapshot().get('interjections', [])
                     if item['status'] == 'awaiting_turn'), None)

    def resumable_jobs(self, store):
        jobs = self.snapshot().get("active_job_ids", [])
        return [jid for jid in jobs if store.exists(jid) and
                store.load_job(jid)["state"] not in {"completed", "failed", "cancelled"}]

    def resume(self):
        self.change("runtime.resumed", lambda state, _: state.update(stop_requested=False, phase="running"))

    def job_started(self, jid):
        def start(state, _):
            jobs = state.setdefault('active_job_ids', [])
            if jid not in jobs:
                jobs.append(jid)
            queue = [j for j in state.get('pending_job_queue', []) if j != jid]
            # CLI or a previous desktop process may already have advanced this batch.
            while queue and not self._can_advance(queue[0]):
                queue.pop(0)
            state['pending_job_queue'] = queue
            state.update(current_job_id=jid, phase='running')
        self.change('runtime.job_started', start)

    def _can_advance(self, jid):
        from ..core.store import JobState
        if not self.store.exists(jid):
            return False
        state = self.store.load_job(jid)['state']
        if state == JobState.AWAITING_REVIEW:
            return not any(r.decision == 'pending' for r in self.store.load_reviews(jid))
        return state in {JobState.CREATED, JobState.PAUSED}

    def set_queue(self, jobs):
        self.change("runtime.queue_updated", lambda state, _: state.update(pending_job_queue=list(dict.fromkeys(jobs))))

    def enqueue(self, text, *, use_model=False, patch=None, focus=None):
        def receive(state, session):
            mid = new_id("MSG")
            state.setdefault("interjections", []).append({"id": mid, "text": text, "status": "received", "use_model": use_model, "created_at": now_iso(), "proposed_patch": patch, "focus": focus or {}})
            session["messages"].append({"message_id": mid, "role": "user", "text": text, "kind": "text",
                                        "refs": [], "created_at": now_iso(), "interjection": "received"})
            return mid
        return self.change("runtime.interjection_received", receive)

    def settle(self, mid, status, boundary):
        def finish(state, session):
            item = next(entry for entry in state["interjections"] if entry["id"] == mid)
            item.update(status=status, boundary=boundary)
            message = next(entry for entry in session["messages"] if entry["message_id"] == mid)
            message["interjection"] = status
        self.change("runtime.interjection_" + status, finish)
