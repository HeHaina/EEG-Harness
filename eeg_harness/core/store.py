# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Job 存储层：一个 job 一个目录，五个对象各自落盘。

目录约定（与架构讨论一致）：
    jobs/<job_id>/
        request.json           原始请求
        plan.json              plan
        analysis_spec.json     spec（可多版本 spec-v1.json ...）
        effective_config.json  冻结后的配置
        input_manifest.json    输入文件与哈希
        artifacts.json         artifact_manifest
        events.jsonl           event_log（append-only）
        job.json               状态机快照
        review/<gate>.json     review_decision
        work/                  中间产物（epochs/evoked/figures）
        report/                报告草稿
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from weakref import WeakValueDictionary
import shutil
from pathlib import Path
from typing import Any, Iterable

from ..i18n import tr
from .objects import (
    AnalysisSpec,
    ArtifactManifest,
    Event,
    Plan,
    ReviewDecision,
    now_iso,
)


_locks_guard = threading.Lock()
_path_locks = WeakValueDictionary()


@contextmanager
def atomic_output(path, *, mode="wb", encoding=None, newline=None, chmod=None):
    """Publish a complete file after closing its handle, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.path.normcase(str(path.resolve()))
    with _locks_guard:
        lock = _path_locks.get(key)
        if lock is None:
            lock = _path_locks[key] = threading.Lock()
    with lock:
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                             suffix=".tmp", delete=False, mode=mode,
                                             encoding=encoding, newline=newline) as stream:
                tmp = Path(stream.name)
                if chmod is not None:
                    os.chmod(tmp, chmod)
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(7):
                try:
                    os.replace(tmp, path)
                    break
                except OSError as exc:
                    transient = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)
                    if not transient or attempt == 6:
                        raise
                    time.sleep(0.015 * 2**attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def atomic_write_text(path, content, *, encoding="utf-8", chmod=None):
    with atomic_output(path, mode="w", encoding=encoding, chmod=chmod) as stream:
        stream.write(content)


def atomic_write_json(path, value, *, chmod=None):
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2), chmod=chmod)


class JobState:
    CREATED = "created"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


from threading import local


class JobStore:
    def __init__(self, root: str | Path):
        self.event_observer = local()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ paths
    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def exists(self, job_id: str) -> bool:
        return (self.job_dir(job_id) / "job.json").exists()

    # ------------------------------------------------------------ job.json
    def _job_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def load_job(self, job_id: str) -> dict:
        p = self._job_path(job_id)
        if not p.exists():
            raise FileNotFoundError(tr("job 不存在：{job}", job=job_id))
        return json.loads(p.read_text(encoding="utf-8"))

    def save_job(self, job: dict) -> dict:
        job["updated_at"] = now_iso()
        d = self.job_dir(job["job_id"])
        d.mkdir(parents=True, exist_ok=True)
        self._write_json(d / "job.json", job)
        return job

    def create_job(self, plan: Plan) -> dict:
        d = self.job_dir(plan.job_id)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        job = {
            "job_id": plan.job_id,
            "state": JobState.CREATED,
            "current_step": None,
            "completed_steps": [],
            "plan_hash": plan.plan_hash,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "error": None,
        }
        self.save_job(job)
        self.save_plan(plan)
        self.append_event(Event(now_iso(), plan.job_id, "system", "job.created",
                                detail={"plan_hash": plan.plan_hash}))
        return job

    # ------------------------------------------------------------ plan
    def save_plan(self, plan: Plan) -> None:
        self._write_json(self.job_dir(plan.job_id) / "plan.json", plan.to_dict())

    def load_plan(self, job_id: str) -> Plan:
        return Plan.from_dict(self._read_json(self.job_dir(job_id) / "plan.json"))

    # ------------------------------------------------------------ spec (版本化)
    def save_spec(self, job_id: str, spec: AnalysisSpec) -> None:
        d = self.job_dir(job_id)
        self._write_json(d / "analysis_spec.json", spec.to_dict())
        self._write_json(d / f"spec-v{spec.version}.json", spec.to_dict())

    def load_spec(self, job_id: str) -> AnalysisSpec | None:
        p = self.job_dir(job_id) / "analysis_spec.json"
        if not p.exists():
            return None
        return AnalysisSpec.from_dict(self._read_json(p))

    def spec_history(self, job_id: str) -> list[dict]:
        d = self.job_dir(job_id)
        out = []
        for p in sorted(d.glob("spec-v*.json")):
            out.append(self._read_json(p))
        return out

    # ------------------------------------------------------------ reviews
    def save_review(self, review: ReviewDecision) -> None:
        d = self.job_dir(review.job_id) / "review"
        d.mkdir(parents=True, exist_ok=True)
        self._write_json(d / f"{review.gate}.json", review.to_dict())

    def load_review(self, job_id: str, gate: str) -> ReviewDecision | None:
        p = self.job_dir(job_id) / "review" / f"{gate}.json"
        if not p.exists():
            return None
        return ReviewDecision.from_dict(self._read_json(p))

    def load_reviews(self, job_id: str) -> list[ReviewDecision]:
        d = self.job_dir(job_id) / "review"
        if not d.exists():
            return []
        return [ReviewDecision.from_dict(self._read_json(p)) for p in sorted(d.glob("*.json"))]

    # ------------------------------------------------------------ artifacts
    def save_manifest(self, manifest: ArtifactManifest) -> None:
        self._write_json(self.job_dir(manifest.job_id) / "artifacts.json", manifest.to_dict())

    def load_manifest(self, job_id: str) -> ArtifactManifest:
        p = self.job_dir(job_id) / "artifacts.json"
        if not p.exists():
            return ArtifactManifest(job_id=job_id)
        return ArtifactManifest.from_dict(self._read_json(p))

    def active_id(self, job_id: str, slot: str) -> str | None:
        return self.load_job(job_id).get("active_artifacts", {}).get(slot, {}).get("id")

    def active_path(self, job_id: str, slot: str) -> Path | None:
        active = self.load_job(job_id).get("active_artifacts", {}).get(slot)
        if not active:
            return None
        path = self.job_dir(job_id) / "work" / active["path"]
        if not path.is_file():
            raise FileNotFoundError(tr("当前 {slot} 版本缺失：{path}", slot=slot, path=path))
        return path

    def activate(self, job_id: str, slot: str, artifact) -> None:
        job = self.load_job(job_id)
        job.setdefault("active_artifacts", {})[slot] = {"id": artifact.artifact_id,
                                                       "path": artifact.path}
        self.save_job(job)

    # ------------------------------------------------------------ events
    def append_event(self, event: Event) -> None:
        d = self.job_dir(event.job_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

        callback = getattr(self.event_observer, "callback", None)
        if callback:
            callback(event.to_dict())

    def events(self, job_id: str) -> list[dict]:
        p = self.job_dir(job_id) / "events.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    # ------------------------------------------------------------ misc json
    def save_config(self, job_id: str, config: dict) -> None:
        self._write_json(self.job_dir(job_id) / "effective_config.json", config)

    def load_config(self, job_id: str) -> dict | None:
        p = self.job_dir(job_id) / "effective_config.json"
        return self._read_json(p) if p.exists() else None

    def save_input_manifest(self, job_id: str, manifest: dict) -> None:
        self._write_json(self.job_dir(job_id) / "input_manifest.json", manifest)

    def load_input_manifest(self, job_id: str) -> dict | None:
        p = self.job_dir(job_id) / "input_manifest.json"
        return self._read_json(p) if p.exists() else None

    # ------------------------------------------------------------ list
    def list_jobs(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            p = d / "job.json"
            if not p.exists():
                continue
            job = self._read_json(p)
            plan_p = d / "plan.json"
            if plan_p.exists():
                plan = self._read_json(plan_p)
                job["intent"] = plan.get("intent")
                job["input_root"] = plan.get("input_root")
                job["raw_request"] = plan.get("raw_request")
                job["step_count"] = len(plan.get("steps", []))
            out.append(job)
        return sorted(out, key=lambda j: j.get("created_at", ""), reverse=True)

    # ------------------------------------------------------------ aggregate view
    def snapshot(self, job_id: str) -> dict:
        """API/UI 一次拿全：任务状态 + 五个对象。"""
        job = self.load_job(job_id)
        return {
            "job": job,
            "plan": self.load_plan(job_id).to_dict(),
            "spec": (self.load_spec(job_id).to_dict() if self.load_spec(job_id) else None),
            "spec_history": self.spec_history(job_id),
            "config": self.load_config(job_id),
            "input_manifest": self.load_input_manifest(job_id),
            "manifest": self.load_manifest(job_id).to_dict(),
            "reviews": [r.to_dict() for r in self.load_reviews(job_id)],
            "events": self.events(job_id),
        }

    # ------------------------------------------------------------ io helpers
    @staticmethod
    def _write_json(path: Path, obj: Any) -> None:
        atomic_write_json(path, obj)

    @staticmethod
    def _read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))


def ensure_dirs(*paths: Iterable[Path]) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
