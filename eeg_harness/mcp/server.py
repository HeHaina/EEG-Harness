# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local MCP adapter (newline JSON-RPC); permission and analysis live in control/."""

import argparse
import json
import os
import sys
from pathlib import Path
from ..core.store import JobStore
from ..control.context import inspect_context, job_path
from ..control.policy import available_actions
from ..control.dispatcher import external_submit, task_status
from ..control.skills import Skills

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
from ..control.contracts import TOOLS


class Fault(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def validate(v, s):
    if "oneOf" in s:
        for option in s["oneOf"]:
            try:
                validate(v, option)
                return
            except Fault:
                continue
        raise Fault(-32602, "Invalid object reference")
    t = s["type"]
    types = {
        "string": str,
        "null": type(None),
        "object": dict,
        "array": list,
        "number": (float, int),
    }
    if not any(
        isinstance(v, types[k]) for k in (t if isinstance(t, list) else [t])
    ) or isinstance(v, bool):
        raise Fault(-32602, "Invalid argument type")
    if "enum" in s and v not in s["enum"]:
        raise Fault(-32602, "Unsupported action")
    if t == "object":
        if set(v) - s["properties"].keys() or set(s["required"]) - v.keys():
            raise Fault(-32602, "Unknown or missing argument")
        for k, item in v.items():
            validate(item, s["properties"][k])
    if t == "array":
        for item in v:
            validate(item, s["items"])


class Server:
    def __init__(self, store, jid=None, sid=None, skills=None):
        self.store, self.jid, self.sid = store, jid, sid
        self.skills = skills or Skills()
        self.phase = "new"

    def context(self):
        return inspect_context(self.store, job_id=self.jid, study_id=self.sid)

    def call(self, name, args):
        if name not in TOOLS:
            raise Fault(-32602, "Unknown tool")
        validate(args, TOOLS[name][1])
        if name == "inspect_context":
            return self.context()
        if name == "available_actions":
            return available_actions(self.context(), **args)
        if name == "read_skill":
            return self.skills.read(args["id"])
        if not self.jid:
            raise ValueError("study is read only")
        if name == "submit_action":
            return external_submit(self.store, self.jid, **args)
        return task_status(
            self.store, self.jid, args["task_id"], summary=name == "get_result_summary"
        )

    def dispatch(self, method, p, notification):
        if method == "ping":
            return {}
        if method == "initialize":
            if (
                self.phase != "new"
                or notification
                or not isinstance(p.get("protocolVersion"), str)
                or not isinstance(p.get("capabilities"), dict)
                or not isinstance(p.get("clientInfo"), dict)
            ):
                raise Fault(-32602, "Invalid initialization")
            self.phase = "negotiated"
            v = p["protocolVersion"]
            return {
                "protocolVersion": v if v in VERSIONS else VERSIONS[0],
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "eeg-harness", "version": "1.0"},
            }
        if (
            method == "notifications/initialized"
            and notification
            and self.phase == "negotiated"
        ):
            self.phase = "ready"
            return
        if notification:
            return
        if self.phase != "ready":
            raise Fault(-32002, "Not initialized")
        if method == "tools/list":
            return {
                "tools": [
                    {"name": n, "description": d, "inputSchema": s}
                    for n, (d, s) in TOOLS.items()
                ]
            }
        if method == "tools/call":
            try:
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                self.call(p["name"], p.get("arguments", {})),
                                ensure_ascii=False,
                                allow_nan=False,
                            ),
                        }
                    ]
                }
            except Fault:
                raise
            except (KeyError, TypeError, ValueError, OSError) as e:
                # No tracebacks, paths, raw identifiers or free text from readers.
                return {
                    "isError": True,
                    "content": [
                        {"type": "text", "text": "Request refused: " + type(e).__name__}
                    ],
                }
        if method == "resources/list":
            return {
                "resources": [
                    {"uri": "eeg://skill/" + n, "name": n, "mimeType": "text/markdown"}
                    for n in self.skills.names()
                ]
            }
        if method == "resources/read":
            uri = p.get("uri")
            if (
                not isinstance(uri, str)
                or not uri.startswith("eeg://skill/")
                or uri[12:] not in self.skills.names()
            ):
                raise Fault(-32002, "Unknown resource")
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": self.skills.read(uri[12:])["text"],
                    }
                ]
            }
        raise Fault(-32601, "Method not found")


def serve(server, inp, out):
    limit = 256 * 1024
    while True:
        line = inp.readline(limit + 1)
        if not line:
            break
        rid = None
        notify = False
        try:
            if len(line) > limit:
                while line and not line.endswith(b"\n"):
                    line = inp.readline(limit + 1)
                raise Fault(-32600, "Request too large")
            try:
                m = json.loads(
                    line, parse_constant=lambda _: (_ for _ in ()).throw(ValueError())
                )
            except (ValueError, UnicodeError):
                raise Fault(-32700, "Parse error")
            if (
                not isinstance(m, dict)
                or m.get("jsonrpc") != "2.0"
                or not isinstance(m.get("method"), str)
            ):
                raise Fault(-32600, "Invalid request")
            notify = "id" not in m
            rid = m.get("id")
            if not notify and type(rid) not in (str, int):
                raise Fault(-32600, "Invalid request id")
            p = m.get("params", {})
            if not isinstance(p, dict):
                raise Fault(-32602, "Invalid params")
            result = server.dispatch(m["method"], p, notify)
            reply = {"result": result}
        except Fault as e:
            reply = {"error": {"code": e.code, "message": str(e)}}
        except Exception:
            reply = {"error": {"code": -32603, "message": "Internal error"}}
        if not notify:
            out.write(
                (
                    json.dumps(
                        {"jsonrpc": "2.0", "id": rid, **reply}, ensure_ascii=False
                    )
                    + "\n"
                ).encode()
            )
            out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    scope = ap.add_mutually_exclusive_group(required=True)
    scope.add_argument("--job")
    scope.add_argument("--study")
    ap.add_argument("--no-skills", action="store_true")
    ap.add_argument(
        "--published-skill", nargs=2, metavar=("REDACTED_MD", "APPROVED_SHA256")
    )
    a = ap.parse_args()
    # Preserve the protocol stream; third-party scientific libraries may print progress.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    app = Server(
        JobStore(a.root),
        a.job,
        a.study,
        Skills(enabled=not a.no_skills, published=a.published_skill),
    )
    app.context()
    serve(app, sys.stdin.buffer, out)


if __name__ == "__main__":
    main()
