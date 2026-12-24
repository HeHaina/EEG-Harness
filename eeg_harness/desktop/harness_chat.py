# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Dispatch existing-run chat actions and confirm proposed changes via unified orchestrator (async in GUI)."""
from __future__ import annotations

import os
import re
from PySide6.QtCore import Qt, QThread, Signal

from ..agent.orchestrator import run_chat_turn
from ..i18n import tr


def record_action_request(text, channel=None):
    text = text.strip().rstrip("。.!！")
    if re.fullmatch(r"(?:追加|补算|计算)\s*Alpha\s+wPLI|(?:add|compute)\s+Alpha\s+wPLI", text, re.I):
        return "alpha_wpli", {}
    match = re.fullmatch(
        r"(?:查看|看看|显示|show|view)\s*(这个通道|当前导联|this channel|[A-Za-z][A-Za-z0-9]{0,7})\s*(?:的)?\s*(?:试次热图|trial heatmap)",
        text,
        re.I,
    )
    if match:
        name = match[1]
        if name.casefold() in {"这个通道", "当前导联", "this channel"}:
            name = channel or ""
        return "epoch_image", {"channel": name}
    return None


class ChatTurnWorker(QThread):
    """Background thread running orchestrator turn so the GUI stays fluid with a live thinking bar."""

    stage_changed = Signal(str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, kwargs: dict, parent=None):
        super().__init__(parent)
        self._kwargs = dict(kwargs)

    def run(self) -> None:
        from ..agent.llm import CancelledError, turn_interrupted
        token = turn_interrupted.set(self.isInterruptionRequested)
        try:
            if 'queued_mid' in self._kwargs:
                from ..runtime.unified_loop import run_queued_turn
                res = run_queued_turn(self._kwargs['workspace'], self._kwargs['session_id'],
                                      self._kwargs['queued_mid'], on_status=self.stage_changed.emit)
            else:
                res = run_chat_turn(**self._kwargs, on_status=self.stage_changed.emit)
            # Delivery edits arriving during a follow-up get a boundary even if no DSP job starts.
            from ..runtime.coordinator import SessionCoordinator
            control = SessionCoordinator(self._kwargs["workspace"], self._kwargs["session_id"])
            control.checkpoint("after_chat_turn")
            self.completed.emit(res if isinstance(res, dict) else {})
        except CancelledError:
            self._kwargs["workspace"].sessions.add_message(self._kwargs["session_id"], "agent", tr("本次规划已停止。"))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            turn_interrupted.reset(token)


def _finalize_turn(self, session_id: str, result: dict) -> None:
    if hasattr(self, "_set_chat_thinking"):
        self._set_chat_thinking(False)
    if result.get("mode") == "pipeline_started" and result.get("runs"):
        from ..runtime.coordinator import SessionCoordinator
        jobs = [r["job_id"] for r in result["runs"]]
        SessionCoordinator(self.workspace, session_id).change("runtime.jobs_bound", lambda s, _: s.update(
            active_job_ids=jobs, pending_job_queue=jobs[1:], phase="running"))
        self.cur = jobs[0]
        self.refresh()
        self.select_view("chat")
        if self.advance_after_send.isChecked() and self.worker:
            self.batch_resume.enqueue(jobs[0])
        elif self.advance_after_send.isChecked():
            self.run_queue = [r["job_id"] for r in result["runs"][1:]] if self._current_mode() != "manual" else []
            self.run_to_gate()
        return
    self.refresh()
    if result.get("mode") in {"cohort_updated", "delivery_resumed"}:
        self.viewing_target = None
        self.select_view("chat")
        self.refresh_session_deliverables(session_id=session_id)


def drain_interjections(self, sid):
    from ..runtime.coordinator import SessionCoordinator
    if not sid or sid in getattr(self, '_chat_turns', {}):
        return False
    if any(getattr(getattr(self, name, None), 'session_id', None) == sid for name in ('worker', '_deliv_worker')):
        return False
    control = SessionCoordinator(self.workspace, sid)
    if control.is_cancelled():
        return False
    control.checkpoint('worker_finished')
    item = control.pending_turn()
    if item:
        return handle_run_turn(self, sid, item['text'], queued_mid=item['id'])
    return False


def _turn_focus(self, session_id):
    """Capture the panel's owner and selection together, including for queued turns."""
    if getattr(self, "_independent_preview", lambda: False)():
        return dict(active_job_id=None, default_channel=None, viewing_artifact_id=None)
    item = self.chat_artifacts.currentItem()
    artifact_id = item.data(Qt.UserRole) if item else None
    channel = None
    target = getattr(self, "viewing_target", None)
    if target and self.cur and target[1] == self.cur:
        channel = self.workbench_channel()
        focus = self.workspace.sessions.get(session_id).get("focus") or {}
        if focus.get("job_id") == self.cur and (focus.get("selection") or {}).get("source") == target[0]:
            artifact_id = focus.get("artifact_id")
    return dict(active_job_id=self.cur, default_channel=channel, viewing_artifact_id=artifact_id)


def handle_run_turn(self, session_id, text, *, from_workbench=False, queued_mid=None):
    """Delegate conversation turns to the unified AgentOrchestrator (non-blocking in interactive GUI)."""
    current_chat = getattr(self, "_chat_turns", {}).get(session_id)
    delivery = getattr(self, "_deliv_worker", None)
    dsp = getattr(self, "worker", None)
    if (current_chat is not None
            or (delivery and delivery.session_id == session_id)
            or (dsp and getattr(dsp, "session_id", None) == session_id)):
        from ..runtime.coordinator import SessionCoordinator
        focus = _turn_focus(self, session_id)
        SessionCoordinator(self.workspace, session_id).enqueue(text, use_model=self.chat_use_model.isChecked(), focus=focus)
        if not from_workbench:
            self.chat_input.clear()
        self.statusBar().showMessage(tr("已收到插话，将在步骤边界处理。"))
        self._refresh_chat()
        return True

    if not queued_mid and not from_workbench and (self.chat_input.property("worklistRoutePending") or "批量分流" in text or re.search(r"\bbatch\s+(?:triage|route)\b", text, re.I)):
        return False
    if not queued_mid and not from_workbench and ("绘制地形图" in text or re.search(r"\b(?:plot|draw)\s+(?:a\s+)?topomap\b", text, re.I)):
        from .viewers import EvokedViewer
        panel = self.feature_host.itemAt(0).widget() if self.feature_host.count() else None
        if isinstance(panel, EvokedViewer) and self.viewing_target and self.viewing_target[0] == str(panel.source):
            return False

    use_model = bool(self.chat_use_model.isChecked())
    if use_model and not queued_mid and os.environ.get("EEH_RUNTIME_V2") != "0":
        # A CLI mount may reach its first model turn here, before either UI selected a planner.
        session = self.workspace.sessions.get(session_id)
        draft = session["draft"]
        state = draft.get("runtime_state", {})
        if (draft.get("input") and not session.get("runs") and not state.get("planner_version")
                and not session.get("draft_runtime_version") and not state.get("proposed_plan")
                and not state.get("followup_proposal")):
            from ..runtime.coordinator import SessionCoordinator
            SessionCoordinator(self.workspace, session_id).change(
                "runtime.enabled", lambda state, _: state.update(planner_version=3))

    kwargs = dict(
        workspace=self.workspace,
        session_id=session_id,
        text=text,
        use_model=use_model,
        golden_store=getattr(self, "golden_store", None),
        **_turn_focus(self, session_id),
    )

    if queued_mid:
        kwargs['queued_mid'] = queued_mid
    else:
        self.chat_input.clear()
    if getattr(self, "_sync_chat_for_test", os.environ.get("QT_QPA_PLATFORM") == "offscreen"):
        if queued_mid:
            from ..runtime.unified_loop import run_queued_turn
            result = run_queued_turn(self.workspace, session_id, queued_mid)
        else:
            result = run_chat_turn(**kwargs)
        if session_id == self.cur_session:
            _finalize_turn(self, session_id, result)
        if queued_mid:
            drain_interjections(self, session_id)
        return True

    if session_id == self.cur_session and hasattr(self, "_set_chat_thinking"):
        self._set_chat_thinking(True, tr("正在分析请求与检查挂载数据…"))

    worker = ChatTurnWorker(kwargs, self)
    turns = self.__dict__.setdefault("_chat_turns", {})
    turns[session_id] = worker
    worker.stage = tr("正在分析请求与检查挂载数据…")
    def show_stage(stage):
        worker.stage = stage
        if self.cur_session == session_id and not getattr(worker, "stopping", False):
            self._set_chat_thinking(True, stage)
            if not self.workspace.sessions.get(session_id).get("runs"):
                self.chat_steps.setText(stage)
    worker.stage_changed.connect(show_stage)

    def _on_done(res: dict) -> None:
        if self.cur_session == session_id:
            if from_workbench and res.get("runs") and res.get('user_message_id'):
                from ..application.sessions import CommandRegistry
                CommandRegistry(self.workspace, session_id).dispatch("propose.focus", {
                    "job_id": res["runs"][0]["job_id"], "origin": "conversation"}, res["user_message_id"] + ":focus")
            _finalize_turn(self, session_id, res)
        elif res.get("mode") == "pipeline_started" and res.get("runs"):
            from ..runtime.coordinator import SessionCoordinator
            jobs = [r["job_id"] for r in res["runs"]]
            control = SessionCoordinator(self.workspace, session_id)
            control.set_queue(jobs[1:])
            self.batch_resume.enqueue(jobs[0])
        elif res.get("mode") in {"cohort_updated", "delivery_resumed"}:
            self.refresh_session_deliverables(session_id=session_id)

    def _on_err(err: str) -> None:
        if self.cur_session == session_id and hasattr(self, "_set_chat_thinking"):
            self._set_chat_thinking(False)
        self.workspace.sessions.add_message(session_id, "agent", tr("处理请求时出错：{error}", error=err))
        self.refresh()

    worker.completed.connect(_on_done)
    worker.failed.connect(_on_err)
    def _finished():
        if turns.get(session_id) is worker:
            del turns[session_id]
        if self.cur_session == session_id:
            self._refresh_chat()
        worker.deleteLater()
        drain_interjections(self, session_id)
    worker.finished.connect(_finished)
    worker.start()
    self._refresh_chat()
    return True
