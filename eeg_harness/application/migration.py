# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Migrate by copying. Original runs remain the rollback point."""

from pathlib import Path
import json, shutil, tempfile
from ..core.store import JobStore
from ..i18n import tr
from .sessions import SessionStore


def migrate_runs_copy(source, destination):
    src = Path(source).resolve(strict=True)
    target = Path(destination).resolve()
    if not src.is_dir() or target.exists() or src in target.parents:
        raise ValueError(tr("目标必须是源目录以外的全新目录"))
    # Close the desktop and workers first; copying a live SQLite database is unsafe.
    if any(src.rglob("*-wal")):
        raise ValueError(tr("发现活动 SQLite WAL；请关闭 EEH 后再迁移"))

    def inventory():
        return {
            p.relative_to(src): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in src.rglob("*")
            if p.is_file()
        }

    before = inventory()
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "runs"
        shutil.copytree(src, stage)
        store = JobStore(stage)
        sessions = SessionStore(stage / "_sessions")
        for path in sessions.root.glob("*/session.json"):
            data = json.loads(path.read_bytes())
            if data.get("schema_version", 0) not in (0, 1):
                raise ValueError(tr("不支持更高版本的会话"))
            if data["session_id"] != path.parent.name:
                raise ValueError(tr("会话目录与 ID 不一致"))
            data.setdefault("messages", [])
            data.setdefault("runs", [])
            data.setdefault("draft", {})
            data.setdefault("artifact_refs", [])
            data.setdefault("selections", {"data": [], "analysis": [], "report": []})
            data["schema_version"] = 1
            store._write_json(path, data)
        sessions.import_legacy_runs(store.list_jobs())
        for session in sessions.list():
            for run in session["runs"]:
                j = run["job_id"]
                snap = store.snapshot(j)
                for slot in snap["job"].get("active_artifacts", {}):
                    store.active_path(j, slot)
        if inventory() != before:
            raise ValueError(tr("复制期间源目录发生变化，未发布副本"))
        stage.rename(target)
    return target


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("destination")
    args = p.parse_args()
    print(migrate_runs_copy(args.source, args.destination))
