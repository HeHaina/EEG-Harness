# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""HTTP API：七个界面共用一套对象与一套读写接口。

启动：
    python -m eeg_harness.api.app
    uvicorn eeg_harness.api.app:app --port 8765
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from ..i18n import localized_job_error, tr
from ..agent.planner import default_spec, parse_with_llm
from ..core.objects import DEFAULT_PROFILES, AnalysisSpec, Plan, ReviewDecision, new_id
from ..core.store import JobState, JobStore
from ..pipeline.runner import Runner, create_job

HOME = Path(os.environ.get("EEG_HARNESS_HOME", Path.cwd() / "runs")).resolve()
UI_DIR = Path(__file__).resolve().parent.parent / "ui"


class UTF8JSONResponse(JSONResponse):
    """显式声明 charset，避免部分客户端按 Latin-1 解码中文。"""

    media_type = "application/json; charset=utf-8"


app = FastAPI(title="EEG-Harness", version="0.1.0",
              default_response_class=UTF8JSONResponse)
store = JobStore(HOME)
runner = Runner(store, DEFAULT_PROFILES)


# ---------------------------------------------------------------- schemas

class ParseRequest(BaseModel):
    text: str
    default_input: str = ""


class CreateJobRequest(BaseModel):
    text: str | None = None
    default_input: str = ""
    plan: dict[str, Any] | None = None
    spec: dict[str, Any] | None = None


class DecisionRequest(BaseModel):
    decision: str
    decided_by: str = "user"
    note: str = ""
    applied: dict[str, Any] | None = None


class SpecUpdateRequest(BaseModel):
    patch: dict[str, Any]


# ---------------------------------------------------------------- ui

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    p = UI_DIR / "index.html"
    if not p.exists():
        return "<h1>" + tr("UI 未找到") + "</h1>"
    return p.read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "home": str(HOME), "jobs": len(store.list_jobs())}


# ---------------------------------------------------------------- i18n

@app.get("/api/i18n/{lang}")
def i18n_catalog(lang: str) -> dict:
    """把 zh-CN 与目标语言按 key 拼成 {中文原文: 译文}，供 Web 界面查表。

    前端因此不必在浏览器里算 SHA-1，也不必各自维护词表——桌面端与网页端
    读的是同一份 locales/*.json。
    """
    from ..i18n import DEFAULT_LANG, direction, localized_catalog, supported_languages

    code = (lang or "").strip() or DEFAULT_LANG
    if code.lower().split("-")[0] not in {c.lower().split("-")[0] for c in supported_languages()}:
        raise HTTPException(404, tr("不支持的界面语言：{language}", language=lang))
    return {"lang": code, "direction": direction(code),
            "map": localized_catalog(code)}


# ---------------------------------------------------------------- parse / create

@app.post("/api/parse")
def parse(req: ParseRequest) -> dict:
    parsed = parse_with_llm(req.text, req.default_input)
    plan = parsed.to_plan(req.text)
    return {"parsed": parsed.parsed, "warnings": parsed.warnings, "plan": plan.to_dict()}


@app.post("/api/jobs")
def create(req: CreateJobRequest) -> dict:
    if req.plan:
        plan = Plan.from_dict(req.plan)
    else:
        if not req.text:
            raise HTTPException(400, tr("需要 text 或 plan"))
        parsed = parse_with_llm(req.text, req.default_input)
        plan = parsed.to_plan(req.text)
        if parsed.warnings and not plan.input_root:
            plan.input_root = req.default_input
    # 统计专项请求不自动创建默认研究设计（U4）：规格由用户在统计页确认后再执行
    intent = (req.plan or {}).get("intent") if req.plan else None
    if intent is None and req.text:
        intent = parse_with_llm(req.text, req.default_input).intent
    spec = (AnalysisSpec.from_dict(req.spec) if req.spec
            else (None if intent == "run_stats_only" else default_spec()))
    job = create_job(store, plan, spec)
    store.append_event(_event(plan.job_id, "user", "plan.confirmed",
                              detail={"steps": len(plan.steps), "intent": plan.intent}))
    return {"job": job, "plan": plan.to_dict(), "spec": spec.to_dict()}


# ---------------------------------------------------------------- run

def _display_job(job):
    """Add a presentation-only error without changing the stored job."""
    return {**job, "error_display": localized_job_error(job)}


def _display_snapshot(snapshot):
    return {**snapshot, "job": _display_job(snapshot["job"])}


@app.post("/api/jobs/{job_id}/run")
def run(job_id: str) -> dict:
    if not store.exists(job_id):
        raise HTTPException(404, tr("job 不存在：{job}", job=job_id))
    job = runner.run(job_id)
    return {"job": _display_job(job), "snapshot": _display_snapshot(store.snapshot(job_id))}


@app.post("/api/jobs/{job_id}/review/{gate}")
def decide(job_id: str, gate: str, req: DecisionRequest) -> dict:
    review = store.load_review(job_id, gate)
    if review is None:
        raise HTTPException(404, tr("没有待复核项：{gate}", gate=gate))
    if review.decision != "pending":
        # 防重复点击/并发应用：同一决定只生效一次
        raise HTTPException(409, tr("闸门 {gate} 已复核（{decision}），不再重复应用", gate=gate, decision=review.decision))
    try:
        review.decide(req.decision, req.decided_by, req.note, req.applied)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    store.save_review(review)
    store.append_event(_event(job_id, req.decided_by, f"review.{req.decision}",
                              target=gate, detail={"note": req.note, "applied": req.applied}))
    job = store.load_job(job_id)
    if job["state"] == JobState.AWAITING_REVIEW:
        job["state"] = JobState.RUNNING
        store.save_job(job)
    job = runner.run(job_id)
    return {"job": _display_job(job), "snapshot": _display_snapshot(store.snapshot(job_id))}


# ---------------------------------------------------------------- read

@app.get("/api/jobs")
def jobs() -> dict:
    return {"jobs": [_display_job(job) for job in store.list_jobs()], "home": str(HOME)}


@app.get("/api/jobs/{job_id}")
def snapshot(job_id: str) -> dict:
    if not store.exists(job_id):
        raise HTTPException(404, tr("job 不存在：{job}", job=job_id))
    return _display_snapshot(store.snapshot(job_id))


@app.get("/api/jobs/{job_id}/artifacts/{artifact_id}")
def artifact(job_id: str, artifact_id: str):
    manifest = store.load_manifest(job_id)
    art = manifest.get(artifact_id)
    if art is None:
        raise HTTPException(404, tr("artifact 不存在：{artifact}", artifact=artifact_id))
    path = store.job_dir(job_id) / "work" / art.path
    if not path.exists():
        raise HTTPException(404, tr("文件缺失：{path}", path=art.path))
    return FileResponse(path)


@app.get("/api/jobs/{job_id}/events")
def events(job_id: str) -> dict:
    return {"events": store.events(job_id)}


# ---------------------------------------------------------------- spec

@app.get("/api/jobs/{job_id}/spec")
def get_spec(job_id: str) -> dict:
    spec = store.load_spec(job_id)
    if spec is None:
        raise HTTPException(404, tr("尚无 spec"))
    return {"spec": spec.to_dict(), "history": store.spec_history(job_id)}


@app.put("/api/jobs/{job_id}/spec")
def update_spec(job_id: str, req: SpecUpdateRequest) -> dict:
    spec = store.load_spec(job_id)
    if spec is None:
        raise HTTPException(404, tr("尚无 spec"))
    if spec.is_frozen:
        raise HTTPException(409, tr("spec 已冻结，不能再改；请新建版本"))
    for k, v in req.patch.items():
        if hasattr(spec, k):
            setattr(spec, k, v)
    spec.touch()
    errors = spec.validate()
    store.save_spec(job_id, spec)
    store.append_event(_event(job_id, "user", "spec.updated", detail={"patch": req.patch}))
    runner.reset_stats_gate(job_id, reason="spec 新版本保存：重开统计闸门")
    return {"spec": spec.to_dict(), "errors": errors}


@app.post("/api/jobs/{job_id}/spec/freeze")
def freeze_spec(job_id: str) -> dict:
    spec = store.load_spec(job_id)
    if spec is None:
        raise HTTPException(404, tr("尚无 spec"))
    spec.freeze("user")
    store.save_spec(job_id, spec)
    store.append_event(_event(job_id, "user", "spec.frozen", detail={"spec_hash": spec.spec_hash}))
    return {"spec": spec.to_dict()}


# ---------------------------------------------------------------- helpers

def _event(job_id: str, actor: str, action: str, target: str = "", detail: dict | None = None):
    from ..core.objects import Event, now_iso
    return Event(now_iso(), job_id, actor, action, target, detail or {})


def main() -> None:
    import uvicorn

    home = HOME
    home.mkdir(parents=True, exist_ok=True)
    print(f"EEG-Harness 工作目录：{home}")
    print("打开 http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
