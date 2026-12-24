"""Run numerical work away from Qt. Only named operations and JSON cross the boundary."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore

# Shared by automatic and manual exports as well as the runner in this desktop.
_HEAVY_SLOT = BoundedSemaphore(1)


def dispatch(operation, payload, *, on_event=None):
    if operation not in {"run", "materialize", "export", "measure", "diff"}:
        raise ValueError("unsupported_worker_operation")
    from ..i18n import ENV_LANG, get_lang

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    env[ENV_LANG] = get_lang()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")]))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
        env[key] = "2"
    # Explorer launches the desktop with pythonw and no usable console handles.
    # A file also keeps verbose native libraries from filling an unread stderr pipe.
    with _HEAVY_SLOT, tempfile.TemporaryFile() as diagnostic, subprocess.Popen(
        [sys.executable, "-X", "faulthandler", "-m", "eeg_harness.runtime.dsp_worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostic,
        text=True, encoding="utf-8", env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        result = None
        finished = False
        error = None
        last_step = None
        try:
            with proc.stdin:
                proc.stdin.write(json.dumps({"operation": operation, **payload}) + "\n")
        except OSError as exc:
            error = str(exc)
        for line in proc.stdout:
            packet = json.loads(line)
            if packet["type"] == "event":
                event = packet["data"]
                if event.get("target"):
                    last_step = event["target"]
                if on_event is not None:
                    on_event(event)
            elif packet["type"] == "error":
                error = packet["data"]
            elif packet["type"] == "result":
                finished, result = True, packet["data"]
        code = proc.wait()
        if code or error or not finished:
            size = diagnostic.seek(0, os.SEEK_END)
            diagnostic.seek(max(0, size - 1500))
            tail = diagnostic.read().decode("utf-8", errors="replace").strip()
            reason = error or tail or "missing worker receipt"
            raise RuntimeError(f"{operation} {payload.get('job_id') or payload.get('session_id', '')} "
                               f"(exit={code}, last={last_step or '-'}): {reason}")
        return result


def main():
    from argparse import Namespace
    from contextlib import redirect_stdout
    import traceback
    # Keep a private protocol descriptor even when native code writes to fd 1.
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(kind, data):
        print(json.dumps({"type": kind, "data": data}, ensure_ascii=True), file=wire, flush=True)

    with wire, redirect_stdout(sys.stderr):
        try:
            request = json.loads(sys.stdin.readline())
            operation = request.pop("operation")
            from ..cli import _service, cmd_export
            if operation == "export":
                result = cmd_export(Namespace(**request))
            else:
                store, workspace = _service(request["workspace"])
                if operation == "run":
                    from .coordinator import SessionCoordinator
                    sid = request.get("session_id")
                    token = SessionCoordinator(workspace, sid) if sid else None
                    result = workspace.runner.run(request["job_id"], max_steps=request["max_steps"],
                                                  cancel_token=token, on_event=lambda e: send("event", e))
                elif operation == "measure":
                    from .study_actions import execute
                    result = execute(workspace,request['session_id'],request['action'],request['binding'],request.get('jobs'))
                elif operation == "diff":
                    from ..application.derive import compare_runs
                    jobs = {r['job_id'] for r in workspace.sessions.get(request['session_id'])['runs']}
                    if not {request['left'],request['right']} <= jobs:
                        raise ValueError('unknown_run')
                    result = compare_runs(store,request['left'],request['right'])
                elif operation == "materialize":
                    from ..application.plan_composer import materialize_session_deliverables
                    result = materialize_session_deliverables(workspace, request["session_id"], force=request["force"])
                else:
                    raise ValueError("unsupported_worker_operation")
            send("result", result)
        except Exception:
            send("error", traceback.format_exc())


if __name__ == "__main__":
    main()
