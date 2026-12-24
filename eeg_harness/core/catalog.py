# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Small rebuildable SQLite catalog for workspace acceleration."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from ..i18n import tr


class Catalog:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        with closing(conn), conn:
            yield conn

    def _init(self):
        with self._connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS records (
              record_id TEXT PRIMARY KEY, pseudo_id TEXT, path TEXT, sha256 TEXT,
              format TEXT, status TEXT, metadata_json TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS jobs (
              job_id TEXT PRIMARY KEY, record_id TEXT, pseudo_id TEXT, state TEXT,
              input_root TEXT, config_hash TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS studies (
              study_id TEXT PRIMARY KEY, status TEXT, payload_json TEXT,
              updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS reports (
              report_id TEXT PRIMARY KEY, job_id TEXT, pseudo_id TEXT, status TEXT,
              bundle_hash TEXT, path TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_records_pseudo ON records(pseudo_id);
            CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
            CREATE INDEX IF NOT EXISTS idx_reports_status ON reports(status);
            """)

    @staticmethod
    def _json(value) -> str:
        return json.dumps(value or {}, ensure_ascii=False, sort_keys=True)

    def upsert_record(self, record: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("""INSERT INTO records(record_id,pseudo_id,path,sha256,format,status,metadata_json)
                         VALUES(?,?,?,?,?,?,?) ON CONFLICT(record_id) DO UPDATE SET
                         pseudo_id=excluded.pseudo_id,path=excluded.path,sha256=excluded.sha256,
                         format=excluded.format,status=excluded.status,metadata_json=excluded.metadata_json,
                         updated_at=CURRENT_TIMESTAMP""",
                       (record.get("record_id"), record.get("pseudo_id"), record.get("path"),
                        record.get("sha256", ""), record.get("format", ""), record.get("status", ""), self._json(record)))

    def upsert_job(self, job: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("""INSERT INTO jobs(job_id,record_id,pseudo_id,state,input_root,config_hash)
                         VALUES(?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET
                         record_id=excluded.record_id,pseudo_id=excluded.pseudo_id,state=excluded.state,
                         input_root=excluded.input_root,config_hash=excluded.config_hash,updated_at=CURRENT_TIMESTAMP""",
                       (job.get("job_id"), job.get("record_id"), job.get("pseudo_id"), job.get("state"),
                        job.get("input_root", ""), job.get("config_hash", "")))

    def upsert_study(self, study: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("""INSERT INTO studies(study_id,status,payload_json) VALUES(?,?,?)
                         ON CONFLICT(study_id) DO UPDATE SET status=excluded.status,
                         payload_json=excluded.payload_json,updated_at=CURRENT_TIMESTAMP""",
                       (study.get("study_id"), study.get("status", ""), self._json(study)))

    def upsert_report(self, report: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("""INSERT INTO reports(report_id,job_id,pseudo_id,status,bundle_hash,path)
                         VALUES(?,?,?,?,?,?) ON CONFLICT(report_id) DO UPDATE SET
                         job_id=excluded.job_id,pseudo_id=excluded.pseudo_id,status=excluded.status,
                         bundle_hash=excluded.bundle_hash,path=excluded.path,updated_at=CURRENT_TIMESTAMP""",
                       (report.get("report_id"), report.get("job_id"), report.get("pseudo_id"),
                        report.get("status", ""), report.get("bundle_hash", ""), report.get("path", "")))

    def query(self, table: str, *, where: str = "", params: Iterable[Any] = ()) -> list[dict]:
        if table not in {"records", "jobs", "studies", "reports"}:
            raise ValueError(tr("未知 catalog 表"))
        sql = f"SELECT * FROM {table}" + (f" WHERE {where}" if where else "")
        with self._connect() as db:
            return [dict(row) for row in db.execute(sql, tuple(params)).fetchall()]

    def rebuild(self, runs_root: str | Path) -> dict[str, int]:
        root = Path(runs_root).expanduser().resolve()
        counts = {"records": 0, "jobs": 0, "reports": 0, "studies": 0}
        with self._connect() as db:
            for table in ("records", "jobs", "reports", "studies"):
                db.execute(f"DELETE FROM {table}")
        # 研究对象可能位于 runs 的同级 studies/，也可能被放进 workspace 根。
        study_roots = [root / "studies"]
        if root.name.casefold() == "runs":
            study_roots.append(root.parent / "studies")
        for study_root in study_roots:
            if not study_root.is_dir():
                continue
            for path in study_root.glob("*/study.json"):
                try:
                    study = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                self.upsert_study({**study, "study_id": study.get("study_id") or study.get("id") or path.parent.name,
                                   "status": study.get("status", "")})
                counts["studies"] += 1
        job_files = list(root.glob("JOB-*/job.json"))
        for job_path in job_files:
            job_root = job_path.parent
            try:
                job = json.loads(job_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            plan_path = job_root / "plan.json"
            if plan_path.exists():
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                job["input_root"] = plan.get("input_root", "")
            config_path = job_root / "effective_config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                job["config_hash"] = config.get("config_hash", "")
            self.upsert_job(job); counts["jobs"] += 1
            # input_manifest 是 records 的可重建真相源；没有实名回填字段时仍可登记。
            input_path = job_root / "input_manifest.json"
            if input_path.exists():
                try:
                    input_manifest = json.loads(input_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    input_manifest = {}
                for rec in input_manifest.get("records") or []:
                    record = dict(rec)
                    record.setdefault("record_id", rec.get("record_id") or rec.get("sha256") or rec.get("name"))
                    record.setdefault("path", rec.get("path", ""))
                    record.setdefault("format", Path(rec.get("path", "")).suffix.lower().lstrip("."))
                    record.setdefault("status", "discovered")
                    self.upsert_record(record); counts["records"] += 1
            bundle_path = job_root / "work" / "report_bundle.json"
            if bundle_path.exists():
                try:
                    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                self.upsert_report({"report_id": bundle.get("report_id"), "job_id": bundle.get("job_id"),
                                    "pseudo_id": (bundle.get("identity") or {}).get("pseudo_id"),
                                    "status": (bundle.get("signature") or {}).get("status"),
                                    "bundle_hash": bundle.get("bundle_hash"), "path": str(bundle_path)})
                counts["reports"] += 1
        return counts
