# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Content addressed study snapshots and statistical objects."""
from __future__ import annotations

import json
import re
from pathlib import Path
from .store import atomic_write_text

from ..i18n import tr
from .identity import duplicate_reason, normalize_identity, record_evidence
from .objects import object_hash, sha256_file


SCHEMA = 1
OBJECT_DIRS = {
    "MS": "measures", "MT": "measures", "CS": "contrasts", "CT": "contrasts",
    "IS": "checks", "DC": "checks", "RV": "checks", "AN": "results", "RT": "results", "PW": "results", "FG": "results",
}


def trace_key(member):
    return {**{key: member.get(key) for key in ("subject_id", "record_id", "job_id")},
            "review_ref": member.get("review_ref") or member.get("epochs_artifact_id")}


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    atomic_write_text(path, data)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _token(value: str, prefix: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(re.escape(prefix) + r"-[a-f0-9]{24}", value):
        raise ValueError(tr("无效的 {prefix} 对象 ID", prefix=prefix))
    return value


def _envelope(prefix: str, payload: dict, parents: list[str]) -> dict:
    body = {"schema": SCHEMA, "type": prefix, "parents": parents, "payload": payload}
    digest = object_hash(body)
    return {**body, "id": f"{prefix}-{digest[:24]}", "sha256": digest}


def _verify(obj: dict, prefix: str, identifier: str) -> dict:
    expected = _envelope(prefix, obj["payload"], obj["parents"])
    if expected != obj or expected["id"] != identifier:
        raise ValueError(tr("对象已更改或损坏：{identifier}", identifier=identifier))
    return obj


class StudyStore:
    def __init__(self, jobs, root: Path | None = None):
        self.jobs = jobs
        self.root = Path(root) if root is not None else jobs.root / "studies"

    def _epochs_path(self, job_id, artifact_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise ValueError(tr("无效的任务 ID"))
        art = self.jobs.load_manifest(job_id).get(artifact_id)
        if not art or art.kind != "epochs":
            raise ValueError(tr("{job_id} 没有该 Epochs 产物：{artifact_id}", job_id=job_id, artifact_id=artifact_id))
        work = (self.jobs.job_dir(job_id) / "work").resolve()
        path = (work / art.path).resolve()
        if not path.is_relative_to(work) or not path.is_file():
            raise ValueError(tr("Epochs 文件不可用：{job_id}:{artifact_id}", job_id=job_id, artifact_id=artifact_id))
        return art, path

    def _active_epochs(self, job_id, branch_id=None):
        if branch_id is not None:
            return self.jobs.active_id(job_id, f"epochs:{branch_id}")
        identifier = self.jobs.active_id(job_id, "epochs")
        if identifier:
            return identifier
        candidates = [a for a in self.jobs.load_manifest(job_id).by_kind("epochs")
                      if not a.meta.get("superseded")]
        return candidates[0].artifact_id if len(candidates) == 1 else None

    def _epoch_files(self, path):
        from mne._fiff.open import _get_next_fname, fiff_open

        files = {}
        folder = path.parent
        while path is not None:
            path = Path(path).resolve()
            if path.parent != folder or path.name in files or not path.is_file():
                raise ValueError(tr("Epochs 分卷路径不可用"))
            files[path.name] = sha256_file(path)
            fid, tree, _ = fiff_open(path)
            with fid:
                path = _get_next_fname(fid, path, tree)
        return files

    def _pin(self, job_id, identity, task=None, branch_id=None):
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise ValueError(tr("无效的任务 ID"))
        if self.jobs.load_job(job_id)["state"] == "running":
            raise ValueError(tr("{job_id} 正在运行，请等待当前步骤结束", job_id=job_id))
        config = self.jobs.load_config(job_id) or {}
        identity = normalize_identity(identity if identity is not None else config.get("identity") or {})
        artifact_id = self._active_epochs(job_id, branch_id)
        if not artifact_id:
            raise ValueError(tr("{job_id} 缺少可唯一确认的当前 Epochs", job_id=job_id))
        artifact, path = self._epochs_path(job_id, artifact_id)
        selections = artifact.meta.get("save_receipt", {}).get("selections", {})
        interpolated = sorted(selections.get("bad_channels", [])) if selections.get(
            "bad_channel_policy") == "interpolate" else []
        epochs_files = self._epoch_files(path)
        digest = epochs_files[path.name]
        if artifact.sha256 and digest != artifact.sha256:
            raise ValueError(tr("Epochs 已被修改：{job_id}:{artifact_id}", job_id=job_id, artifact_id=artifact_id))
        records = (self.jobs.load_input_manifest(job_id) or {}).get("records") or []
        if records:
            record = records[0]  # 与现有单记录预处理入口一致
            cached = config.get("record_evidence")
            if cached and cached["sha256"] == record["sha256"]:
                acquisition = cached
            else:
                source = Path(record["path"])
                if sha256_file(source) != record["sha256"]:
                    raise ValueError(tr("{job_id} 原始登记文件已改变", job_id=job_id))
                acquisition = record_evidence(source, record["sha256"])
        else:
            # 导入 Epochs 文件时只能核对产物文件哈希。
            signature = object_hash(epochs_files) if len(epochs_files) > 1 else digest
            acquisition = {"record_id": "REC-" + signature[:20], "sha256": signature,
                           "source": "epochs_only", "sample_rate": 1, "channels": [],
                           "duration_ms": 0, "events": []}
        review = self.jobs.load_review(job_id, "review_epochs")
        review_ref = review.review_id if review and review.decision in {"accept", "modify"} else artifact_id
        if not review and artifact.step == "reuse_reviewed_epochs":
            review_ref = artifact.meta.get("epoch_review") or artifact_id
        return {**identity, **({"task": task} if task else {}), **({"branch_id": branch_id} if branch_id else {}), "job_id": job_id, "epochs_artifact_id": artifact_id, "review_ref": review_ref,
                "epochs_sha256": digest, "epochs_files": epochs_files, "record_id": acquisition["record_id"],
                "interpolated_channels": interpolated,
                "acquisition": acquisition}

    def compile_spec(self, subjects, *, record_bindings=None, excluded_records=None):
        """Freeze a declaration before jobs exist, within the StudyStore object tree."""
        seen = set()
        records = set()
        normalized = []
        for subject in subjects:
            sid = subject["id"]
            tasks = []
            if not isinstance(sid, str) or not sid.strip() or sid in seen:
                raise ValueError("ambiguous_subject")
            seen.add(sid)
            for entry in subject["tasks"]:
                task, record, mapping = entry["task"], entry["record"], entry.get("event_map")
                if not task or not record or record in records or not isinstance(mapping, dict) or not mapping:
                    raise ValueError("missing_task_or_event_semantics")
                if any(not name or not isinstance(codes, list) or not codes for name, codes in mapping.items()):
                    raise ValueError("invalid_event_map")
                counted = {str(c) for k in ("response_codes", "ignored_codes") for c in entry.get(k, [])}
                if len(counted) != len(entry.get("response_codes", [])) + len(entry.get("ignored_codes", [])):
                    raise ValueError("duplicate_code_role")
                if counted & {str(c) for codes in mapping.values() for c in codes}:
                    raise ValueError("counted_code_in_condition")
                records.add(record)
                tasks.append({"task": task, "record": record, "event_map": {k: list(map(str,v)) for k,v in mapping.items()},
                              **{k:list(map(str, entry[k])) for k in ("response_codes", "ignored_codes") if entry.get(k)}})
            if not tasks:
                raise ValueError("missing_tasks")
            normalized.append({"id": sid, "tasks": tasks})
        if not normalized:
            raise ValueError("missing_subjects")
        payload = {"subjects": normalized, "members": [], "duplicates": []}
        if excluded_records:
            clean_excl = []
            excl_seen = set()
            for item in excluded_records:
                rec = str(item.get("record") or "").strip() if isinstance(item, dict) else str(item).strip()
                reason = str(item.get("reason") or "user_excluded").strip() if isinstance(item, dict) else "user_excluded"
                if not rec or rec in records or rec in excl_seen:
                    raise ValueError("invalid_excluded_record")
                excl_seen.add(rec)
                clean_excl.append({"record": rec, "reason": reason})
            payload["excluded_records"] = clean_excl
        if record_bindings is not None:
            payload["record_bindings"] = dict(record_bindings)
        obj = _envelope("ST", payload, [])
        _write(self.root / obj["id"] / "study.json", obj)
        return obj

    def create(self, members: list[dict], *, design=None, excluded_members=None) -> dict:
        if not members or not all(isinstance(m, dict) and "job_id" in m
                                  and not set(m) - {"job_id", "identity", "task", "branch_id", "event_map"} for m in members):
            raise ValueError(tr("请提供至少一条任务及其已确认身份"))
        from .identity import pending_source_jobs
        if pending_source_jobs(self.jobs, [m["job_id"] for m in members]):
            raise ValueError(tr("记录来源待核，请先在数据管理中核实来源"))
        pinned = [self._pin(m["job_id"], m.get("identity"), m.get("task"), m.get("branch_id")) for m in members]
        pinned.sort(key=lambda m: (m["subject_id"], m["session_id"] or "", m["job_id"]))
        duplicates = []
        for index, a in enumerate(pinned):
            for b in pinned[index + 1:]:
                reason = duplicate_reason(a["acquisition"], b["acquisition"])
                if reason:
                    duplicates.append({"record_id": a["record_id"], "jobs": [a["job_id"], b["job_id"]],
                                       "reason": reason})
        parents = [f'{m["job_id"]}:{m["epochs_artifact_id"]}' for m in pinned]
        payload={"members":pinned,"duplicates":duplicates}
        if design is not None:
            if any(self.jobs.load_job(m["job_id"])["state"]!="completed" for m in pinned):
                raise ValueError(tr("只有已完成任务能加入冻结的批次名单"))
            if design not in ("longitudinal","cross_sectional"):
                raise ValueError(tr("未知研究设计"))
            if duplicates:
                raise ValueError(tr("所选成员存在重复采集，请先去重"))
            seen=set()
            for member in pinned:
                key=(member["subject_id"],member["session_id"] if design=="longitudinal" else None)
                if key in seen:raise ValueError(tr("同人同访视多个版本或横断面多访视，须明确选择"))
                if design=="longitudinal" and not key[1]:raise ValueError(tr("纵向设计需要访视标识"))
                seen.add(key)
                cfg=self.jobs.load_config(member["job_id"]) or {}
                member["reference_signature"]=[cfg.get(k) for k in ("reference","reference_stage","reference_channels")]
            rejected=sorted(excluded_members or [],key=lambda r:r["job_id"])
            ids=[m["job_id"] for m in pinned]+[r["job_id"] for r in rejected]
            if len(set(ids))!=len(ids) or any(not r.get("reason") for r in rejected):raise ValueError(tr("排除名单冲突或缺少理由"))
            payload.update(design=design,excluded_members=rejected)
        study = _envelope("ST",payload,parents)
        path = self.root / study["id"]
        _write(path / "study.json", study)
        _write(path / "manifest.json", {"id": study["id"], "sha256": study["sha256"],
                                        "parents": parents})
        return study

    def load(self, study_id: str) -> dict:
        return _verify(_read(self.root / _token(study_id, "ST") / "study.json"), "ST", study_id)

    def snapshots(self) -> list[dict]:
        return [self.load(path.parent.name) for path in sorted(self.root.glob("ST-*/study.json"))]

    def stale(self, study_id: str) -> list[str]:
        result = []
        for member in self.load(study_id)["payload"]["members"]:
            jid, aid = member["job_id"], member["epochs_artifact_id"]
            try:
                active = self._active_epochs(jid, member.get("branch_id"))
                _, path = self._epochs_path(jid, aid)
                if active != aid or not self._verify_epoch_files(path, member):
                    result.append(jid)
            except (OSError, ValueError):
                result.append(jid)
        return result

    def refresh(self, study_id: str, *, replacements=None) -> dict:
        payload = self.load(study_id)["payload"]
        replacements = replacements or {}
        return self.create([{"job_id": replacements.get(m["job_id"], m["job_id"]), **{k: m[k] for k in ("task", "branch_id") if k in m}, "identity": {
            k: m[k] for k in ("subject_id", "session_id", "group", "covariates")}}
            for m in payload["members"]],design=payload.get("design"),excluded_members=payload.get("excluded_members"))

    def read_epochs(self, member, *, preload=True):
        import mne
        _, path = self._epochs_path(member["job_id"], member["epochs_artifact_id"])
        if not self._verify_epoch_files(path, member):
            raise ValueError(tr("{job_id} 固定的 Epochs 已被修改", job_id=member["job_id"]))
        return mne.read_epochs(path, preload=preload, verbose="ERROR")

    def _verify_epoch_files(self, path, member):
        saved = member.get("epochs_files") or {path.name: member["epochs_sha256"]}
        return self._epoch_files(path) == saved

    def put(self, study_id: str, prefix: str, payload: dict, *parents: str) -> dict:
        study = self.load(study_id)
        if prefix in {"MT", "RT", "FG"}:
            sources = {m["job_id"]: trace_key(m) for m in study["payload"]["members"]}
            payload = {**payload, "trace_sources": list(sources.values())}
            if isinstance(payload.get("rows"), list):
                payload["rows"] = [{**sources.get(row.get("job_id"), {}), **row}
                                   if isinstance(row, dict) else row for row in payload["rows"]]
        obj = _envelope(prefix, payload, [study_id, *parents])
        _write(self.root / study_id / OBJECT_DIRS[prefix] / f'{obj["id"]}.json', obj)
        return obj

    def get(self, study_id: str, identifier: str, prefix: str) -> dict:
        path = self.root / _token(study_id, "ST") / OBJECT_DIRS[prefix]
        obj = _verify(_read(path / f"{_token(identifier, prefix)}.json"), prefix, identifier)
        if obj["parents"][0] != study_id:
            raise ValueError(tr("对象属于另一项研究"))
        return obj

    def list(self, study_id: str, prefix: str) -> list[dict]:
        self.load(study_id)
        path = self.root / study_id / OBJECT_DIRS[prefix]
        return [self.get(study_id, file.stem, prefix) for file in sorted(path.glob(f"{prefix}-*.json"))]
