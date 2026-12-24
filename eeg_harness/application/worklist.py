# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local Worklist: immutable record versions are authoritative; SQLite indexes metadata."""

from pathlib import Path
import json
import math
import re
from ..core.catalog import Catalog
from ..core.vault import Vault
from ..core.objects import new_id, object_hash, now_iso
from ..i18n import tr

FIELDS = (
    "record_id",
    "pseudo_id",
    "group",
    "paradigm",
    "modalities",
    "qc",
    "review",
    "job_id",
)


class Worklist:
    def __init__(self, root):
        self.root = Path(root) / "_worklist"
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog = Catalog(self.root / "index.sqlite")
        with self.catalog._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS worklist(record_id TEXT PRIMARY KEY,payload TEXT NOT NULL)"
            )

    def rows(self):
        with self.catalog._connect() as db:
            return [
                json.loads(r[0])
                for r in db.execute("SELECT payload FROM worklist ORDER BY record_id")
            ]

    def get(self, rid):
        with self.catalog._connect() as db:
            r = db.execute(
                "SELECT payload FROM worklist WHERE record_id=?", (rid,)
            ).fetchone()
        if not r:
            raise KeyError(rid)
        return json.loads(r[0])

    def put(self, row, expected=None):
        rid = row["record_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", rid):
            raise ValueError(tr("无效记录 ID"))
        with self.catalog._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT payload FROM worklist WHERE record_id=?", (rid,)
            ).fetchone()
            old = json.loads(old[0]) if old else {}
            if (
                old.get("pseudo_id")
                and "pseudo_id" in row
                and old["pseudo_id"] != row["pseudo_id"]
            ):
                raise ValueError(tr("同一记录已绑定其他假名，请核对身份"))
            if expected is not None and old.get("version") != expected:
                raise ValueError(tr("台账版本已变，请刷新"))
            row = {
                **old,
                **row,
                "version": int(old.get("version", 0)) + 1,
                "updated_at": now_iso(),
            }
            if row.get("path") and (not old or row["path"] != old.get("path")):
                from ..io.registry import edf_header_duration

                row.pop("header_duration_s", None)
                duration = edf_header_duration(Path(row["path"]))
                if duration is not None:
                    row["header_duration_s"] = duration
            content = json.dumps(row, ensure_ascii=False, allow_nan=False)
            d = self.root / "records" / rid
            d.mkdir(parents=True, exist_ok=True)
            target = d / f"{row['version']:09}.json"
            with target.open("x", encoding="utf8") as fp:
                fp.write(content)
            db.execute("INSERT OR REPLACE INTO worklist VALUES(?,?)", (rid, content))
        return row

    def rebuild(self):
        with self.catalog._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM worklist")
            for d in (self.root / "records").glob("*"):
                versions = sorted(d.glob("*.json"))
                if versions:
                    content = versions[-1].read_text(encoding="utf8")
                    row = json.loads(content)
                    db.execute(
                        "INSERT INTO worklist VALUES(?,?)", (row["record_id"], content)
                    )

    def register(self, path, subject="", **meta):
        p = Path(path).resolve()
        if not p.is_file() and not p.is_dir():
            raise ValueError(tr("记录不存在"))
        rid = "WL-" + object_hash(str(p))[:18]
        try:
            old = self.get(rid)
        except KeyError:
            old = {}
        pseudo = (
            Vault(self.root / "vault").pseudonym(subject)
            if subject
            else old.get("pseudo_id", "")
        )
        return self.put(
            {
                "group": "",
                "paradigm": "",
                "modalities": "EEG",
                "qc": "未核对",
                "review": "草稿",
                **old,
                **meta,
                "record_id": rid,
                "path": str(p),
                "pseudo_id": pseudo,
            }
        )

    def review_sources(self, paths, *, resolve=False):
        """Hold related sources together. Only an explicit worklist action releases a group."""
        from filelock import FileLock
        from ..core.identity import source_key
        from ..core.store import atomic_write_json

        sources = {source_key(path): Path(path).resolve() for path in paths}
        if len(sources) < 2:
            raise ValueError(tr("请勾选至少两份不同来源记录"))
        keys = sorted(sources)
        group = object_hash(keys)
        destination = self.root / "source_reviews.json"
        with FileLock(str(destination) + ".lock"):
            reviews = json.loads(destination.read_text(encoding="utf8")) if destination.exists() else {}
            old = reviews.get(group, {})
            if resolve:
                if old.get("status") != "pending":
                    raise ValueError(tr("请勾选同一个待核组的全部记录"))
                entry = {**old, "status": "resolved", "resolved_at": now_iso()}
            else:
                if old.get("status") == "pending":
                    return old
                if any(row["status"] == "pending" and sources.keys() & set(row["sources"]) for row in reviews.values()):
                    raise ValueError(tr("记录已属于其他待核组，请先核对原组"))
                if not all(p.exists() for p in sources.values()):
                    raise ValueError(tr("记录不存在"))
                registered = {source_key(r["path"]): r for r in self.rows() if r.get("path")}
                ids = [(registered.get(key) or self.register(sources[key]))["record_id"] for key in keys]
                entry = {"sources": keys, "records": ids, "status": "pending", "created_at": now_iso()}
            reviews[group] = entry
            atomic_write_json(destination, reviews)
            return entry

    def import_table(self, path):
        import pandas as pd

        path = Path(path)
        df = (
            pd.read_csv(path, dtype=str, keep_default_na=False)
            if path.suffix.lower() == ".csv"
            else pd.read_excel(path, dtype=str, keep_default_na=False)
        )
        if not ({"subject_id", "pseudo_id"} & set(df.columns)):
            raise ValueError(tr("需要 subject_id 或 pseudo_id 列"))
        allowed = {"path", "subject_id", "pseudo_id", "group", "paradigm", "modalities", "visit_id", "record_date", "measured_date"}
        if any(k not in allowed and not k.startswith("score:") for k in df.columns):
            raise ValueError(
                tr("仅接受标识、path、group、paradigm、modalities 与 score:量表名 列")
            )
        vault = Vault(self.root / "vault")
        staged = []
        identities = {r["record_id"]: r.get("pseudo_id") for r in self.rows()}
        visits={r["record_id"]:r.get("visit_id") for r in self.rows()}
        seen_scores=set()
        for raw in df.to_dict("records"):
            pseudo = (
                vault.pseudonym(raw["subject_id"])
                if raw.get("subject_id")
                else raw.get("pseudo_id", "")
            )
            if not re.fullmatch(r"SUB-[A-Fa-f0-9]{12}", pseudo):
                raise ValueError(tr("无效假名"))
            scores = {
                k[6:]: float(v) for k, v in raw.items() if k.startswith("score:") and v
            }
            if not all(math.isfinite(v) for v in scores.values()):
                raise ValueError(tr("量表值必须有限"))
            fields = {
                k: raw[k] for k in ("group", "paradigm", "modalities","visit_id","record_date") if raw.get(k)
            }
            if raw.get("path"):
                p = (path.parent / raw["path"]).resolve()
                if not p.exists():
                    raise ValueError(tr("找不到记录：{name}", name=p.name))
                rows = [dict(record_id="WL-" + object_hash(str(p))[:18], path=str(p))]
            else:
                rows = [r for r in self.rows() if r.get("pseudo_id") == pseudo]
                if scores:
                    if raw.get("visit_id"):
                        rows=[r for r in rows if r.get("visit_id")==raw["visit_id"]]
                    elif raw.get("measured_date"):
                        from datetime import date
                        measured=date.fromisoformat(raw["measured_date"])
                        rows=[r for r in rows if r.get("record_date") and abs((date.fromisoformat(r["record_date"])-measured).days)<=7]
                    if len(rows)!=1:
                        raise ValueError(tr("量表无法唯一匹配访视，请提供明确的访视或 EEG 记录 path"))
            if not rows:
                raise ValueError(tr("有被试未登记；首次导入需提供 path"))
            for r in rows:
                if raw.get("visit_id") and visits.get(r["record_id"]) not in (None,"",raw["visit_id"]):
                    raise ValueError(tr("访视与已有记录不一致"))
                if identities.get(r["record_id"]) not in (None, "", pseudo):
                    raise ValueError(tr("同一记录已绑定其他假名，请核对身份"))
                if raw.get("visit_id"):visits[r["record_id"]]=raw["visit_id"]
                keys={(r["record_id"],k) for k in scores}
                if seen_scores & keys:raise ValueError(tr("同一记录出现重复量表，请核查访视"))
                seen_scores.update(keys)
                identities[r["record_id"]] = pseudo
            staged.extend(
                (r["record_id"], r.get("path", ""), pseudo, fields, scores)
                for r in rows
            )
        for rid, p, pseudo, fields, scores in staged:
            try:
                old = self.get(rid)
            except KeyError:
                old = {}
            self.put(
                {
                    "qc": "未核对",
                    "review": "草稿",
                    "modalities": "EEG",
                    **old,
                    **fields,
                    "path": p,
                    "record_id": rid,
                    "pseudo_id": pseudo,
                    "scores": {**old.get("scores", {}), **scores},
                }
            )
        return len(staged)

    def sign(self, rid, version, actor, role, digest):
        row = self.get(rid)
        if not actor.strip() or not digest:
            raise ValueError(tr("需要责任人和冻结报告哈希"))
        from ..core.objects import sha256_file

        report = row.get("report_path")
        if not report or sha256_file(report) != digest:
            raise ValueError(tr("报告版本不匹配"))
        hist = row.get("signatures", [])
        if role == "初审" and row["review"] == "草稿":
            stage = "已初审"
        elif (
            role == "终审"
            and row["review"] == "已初审"
            and hist[-1]["actor"] != actor
            and hist[-1]["sha256"] == digest
        ):
            stage = "终审签发"
        else:
            raise ValueError(tr("阶段、报告版本或责任人不符合审签条件"))
        return self.put(
            {
                **row,
                "review": stage,
                "signatures": [
                    *hist,
                    dict(actor=actor, role=role, at=now_iso(), sha256=digest),
                ],
            },
            version,
        )

    @staticmethod
    def public(row):
        return {k: row.get(k, "") for k in (*FIELDS, "version")}
