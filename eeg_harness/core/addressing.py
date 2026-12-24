# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Schema-versioned frozen object addressing, view specs, and cross-store lineage."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..i18n import tr
from .objects import object_hash, sha256_file
from .store import JobStore

SCHEMA_VERSION = 1


def make_view_spec(
    *,
    view_type: str = "erp",
    channel: str = "",
    conditions: list[str] | tuple[str, ...] | None = None,
    contrast_direction: str | None = None,
    time_window_ms: list[float] | tuple[float, float] | None = None,
    unit: str = "µV",
    polarity: str = "positive_up",
    branch: str = "mean",
    display_range: list[float] | tuple[float, float] | None = None,
    method: str | None = None,
    band: str | None = None,
    display_mode: str | None = None,
    difference: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an immutable, presentation-only view specification."""
    cond_list = [str(c) for c in (conditions or []) if str(c)]
    if contrast_direction is None and len(cond_list) >= 2:
        contrast_direction = f"{cond_list[0]}-{cond_list[1]}"
    if difference is None:
        difference = len(cond_list) >= 2
    spec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "view_type": str(view_type or "erp"),
        "channel": str(channel or ""),
        "conditions": cond_list,
        "contrast_direction": contrast_direction or "",
        "time_window_ms": [float(v) for v in time_window_ms[:2]] if time_window_ms and len(time_window_ms) >= 2 else None,
        "unit": str(unit or "µV"),
        "polarity": str(polarity or "positive_up"),
        "branch": str(branch or "mean"),
        "display_range": [float(v) for v in display_range[:2]] if display_range and len(display_range) >= 2 else None,
        "method": str(method) if method else "",
        "band": str(band) if band else "",
        "display_mode": str(display_mode) if display_mode else "",
        "difference": bool(difference),
    }
    if extra:
        spec["extra"] = copy.deepcopy(extra)
    return spec


def make_object_ref(
    *,
    source_kind: str = "workspace",
    store_root: str | Path = "",
    job_id: str = "",
    artifact_id: str = "",
    sha256: str = "",
    path: str = "",
    kind: str = "",
    subject_id: str = "",
    branch: str = "",
) -> dict[str, Any]:
    """Build a schema-versioned immutable reference to a stored record or artifact."""
    norm_kind = "golden" if source_kind == "golden" else "workspace"
    root_text = str(Path(store_root).resolve()) if store_root else ""
    return {
        "schema_version": SCHEMA_VERSION,
        "source_kind": norm_kind,
        "store_id": norm_kind,
        "store_root": root_text,
        "job_id": str(job_id or ""),
        "artifact_id": str(artifact_id or ""),
        "sha256": str(sha256 or ""),
        "path": str(path or ""),
        "kind": str(kind or ""),
        "subject_id": str(subject_id or ""),
        "branch": str(branch or ""),
    }


def make_target_spec(
    *,
    source_kind: str = "workspace",
    store_root: str | Path = "",
    job_id: str = "",
    artifact_id: str = "",
    sha256: str = "",
    path: str = "",
    object_kind: str = "",
    subject_id: str = "",
    session_id: str = "",
    view_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an immutable navigation target specification for MainWindow.open_target_spec."""
    ref = make_object_ref(
        source_kind=source_kind,
        store_root=store_root,
        job_id=job_id,
        artifact_id=artifact_id,
        sha256=sha256,
        path=path,
        kind=object_kind,
        subject_id=subject_id,
        branch=(view_spec or {}).get("branch", ""),
    )
    return {
        **ref,
        "object_kind": str(object_kind or ""),
        "session_id": str(session_id or ""),
        "view_spec": copy.deepcopy(view_spec) if view_spec else None,
    }


def freeze_card_envelope(
    *,
    origin_session_id: str,
    origin_message_id: str = "",
    origin_job_id: str = "",
    origin_source_kind: str = "workspace",
    origin_store_root: str | Path = "",
    origin_subject_id: str = "",
    origin_branch: str = "",
    display_ref: dict[str, Any] | None = None,
    input_refs: list[dict[str, Any]] | None = None,
    target_spec: dict[str, Any] | None = None,
    view_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot complete origin and artifact binding metadata on send/propose boundary."""
    resolved_view = copy.deepcopy(view_spec) if view_spec else make_view_spec(branch=origin_branch or "mean")
    resolved_target = copy.deepcopy(target_spec) if target_spec else make_target_spec(
        source_kind=origin_source_kind,
        store_root=origin_store_root,
        job_id=origin_job_id,
        artifact_id=(display_ref or {}).get("artifact_id", ""),
        sha256=(display_ref or {}).get("sha256", ""),
        path=(display_ref or {}).get("path", ""),
        object_kind=(display_ref or {}).get("kind", ""),
        subject_id=origin_subject_id,
        session_id=origin_session_id,
        view_spec=resolved_view,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "origin_session_id": str(origin_session_id or ""),
        "origin_message_id": str(origin_message_id or ""),
        "origin_job_id": str(origin_job_id or ""),
        "origin_source_kind": "golden" if origin_source_kind == "golden" else "workspace",
        "origin_store_root": str(Path(origin_store_root).resolve()) if origin_store_root else "",
        "origin_subject_id": str(origin_subject_id or ""),
        "origin_branch": str(origin_branch or ""),
        "display_ref": copy.deepcopy(display_ref),
        "input_refs": [copy.deepcopy(item) for item in (input_refs or [])],
        "target_spec": resolved_target,
        "view_spec": resolved_view,
    }


def resolve_store_for_spec(
    spec: dict[str, Any] | None,
    workspace_store: JobStore,
    golden_store: JobStore | None = None,
) -> JobStore:
    """Resolve the JobStore owning a frozen target_spec or object_ref."""
    spec = spec or {}
    source_kind = spec.get("source_kind") or spec.get("store_id") or ""
    raw_root = spec.get("store_root") or ""
    if raw_root:
        candidate = Path(raw_root).resolve()
        if candidate == workspace_store.root.resolve():
            return workspace_store
        if golden_store is not None and candidate == golden_store.root.resolve():
            return golden_store
        if source_kind == "golden" and candidate.is_dir():
            return JobStore(candidate)
    if source_kind == "golden":
        if golden_store is None:
            raise ValueError(tr("黄金示范数据目录尚未挂载"))
        return golden_store
    job_id = spec.get("job_id") or spec.get("origin_job_id") or ""
    if job_id and workspace_store.exists(job_id):
        return workspace_store
    if job_id and golden_store is not None and golden_store.exists(job_id):
        return golden_store
    return workspace_store


def _verify_epoch_companion_files(path: Path) -> None:
    """Verify EEGLAB/FIF companion files when present; fail loudly on broken links."""
    if not path.is_file():
        raise FileNotFoundError(tr("产物文件缺失：{path}", path=path.name))
    if path.suffix.lower() == ".set":
        from scipy.io import loadmat

        mat = loadmat(path, simplify_cells=True)
        eeg = mat.get("EEG") if isinstance(mat, dict) else None
        data_ref = eeg.get("data") if isinstance(eeg, dict) else None
        if isinstance(data_ref, str) and data_ref.lower().endswith(".fdt"):
            if not (path.parent / Path(data_ref).name).is_file():
                raise FileNotFoundError(tr("缺少配套波形数据：{path}", path=Path(data_ref).name))


def verify_target_spec(
    target_spec: dict[str, Any],
    workspace_store: JobStore,
    golden_store: JobStore | None = None,
) -> dict[str, Any]:
    """Validate frozen addressing metadata and SHA-256 integrity before opening a viewer."""
    if not isinstance(target_spec, dict) or not target_spec:
        raise ValueError(tr("目标定位信息为空"))
    source_kind = target_spec.get("source_kind") or target_spec.get("store_id") or "workspace"
    store = resolve_store_for_spec(target_spec, workspace_store, golden_store)
    job_id = str(target_spec.get("job_id") or "").strip()
    if not job_id:
        raise ValueError(tr("缺少冻结执行编号，无法定位历史产物"))
    if not store.exists(job_id):
        raise FileNotFoundError(tr("执行目录不存在：{job}", job=job_id))

    manifest = store.load_manifest(job_id)
    artifact_id = str(target_spec.get("artifact_id") or "").strip()
    artifact = None
    if artifact_id:
        artifact = manifest.get(artifact_id)
        if artifact is None:
            raise ValueError(tr("冻结产物不存在：{aid}", aid=artifact_id))
    elif target_spec.get("path"):
        rel = Path(str(target_spec["path"]))
        if rel.is_absolute():
            candidate = rel.resolve()
            work_root = (store.job_dir(job_id) / "work").resolve()
            artifact = next(
                (a for a in manifest.artifacts if (work_root / a.path).resolve() == candidate),
                None,
            )
            resolved_path = candidate
        else:
            artifact = next((a for a in manifest.artifacts if a.path == str(rel).replace("\\", "/")), None)
            if artifact is None:
                artifact = next((a for a in manifest.artifacts if Path(a.path) == rel), None)
            resolved_path = (store.job_dir(job_id) / "work" / rel).resolve()
    else:
        raise ValueError(tr("缺少冻结产物编号或路径"))

    if artifact is not None:
        resolved_path = (store.job_dir(job_id) / "work" / artifact.path).resolve()
        work_root = (store.job_dir(job_id) / "work").resolve()
        if work_root not in resolved_path.parents and resolved_path != work_root:
            raise ValueError(tr("产物路径超出任务工作区：{path}", path=artifact.path))
    else:
        work_root = (store.job_dir(job_id) / "work").resolve()
        raw_path = Path(str(target_spec["path"]))
        resolved_path = raw_path.resolve() if raw_path.is_absolute() else (work_root / raw_path).resolve()

    if not resolved_path.is_file():
        raise FileNotFoundError(tr("产物文件不存在：{path}", path=resolved_path.name))
    _verify_epoch_companion_files(resolved_path)

    actual_hash = sha256_file(resolved_path)
    expected_hash = str(target_spec.get("sha256") or "")
    manifest_hash = str(artifact.sha256) if artifact is not None else ""
    if manifest_hash and actual_hash != manifest_hash:
        raise ValueError(tr("产物文件哈希校验失败：{path}", path=resolved_path.name))
    if expected_hash and actual_hash != expected_hash:
        raise ValueError(tr("冻结版本哈希与当前文件不一致：{path}", path=resolved_path.name))

    view_spec = copy.deepcopy(target_spec.get("view_spec")) if target_spec.get("view_spec") else None
    art_dict = artifact.to_dict() if artifact is not None else None
    object_kind = target_spec.get("object_kind") or (art_dict or {}).get("kind") or ""
    return {
        "store": store,
        "source_kind": "golden" if store is golden_store or source_kind == "golden" else "workspace",
        "job_id": job_id,
        "artifact": art_dict,
        "path": resolved_path,
        "sha256": actual_hash,
        "object_kind": object_kind,
        "view_spec": view_spec,
        "target_spec": copy.deepcopy(target_spec),
    }


def resolve_parent_lineage(
    store: JobStore,
    job_id: str,
    *,
    workspace_store: JobStore | None = None,
    golden_store: JobStore | None = None,
    max_depth: int = 12,
) -> list[dict[str, Any]]:
    """Walk cross-store parent links [current -> parent -> ... -> root] without cycles."""
    ws = workspace_store or store
    chain: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    cur_store: JobStore | None = store
    cur_jid = job_id

    for _ in range(max_depth):
        if cur_store is None or not cur_jid or not cur_store.exists(cur_jid):
            break
        key = (str(cur_store.root.resolve()), cur_jid)
        if key in seen:
            break
        seen.add(key)
        plan = cur_store.load_plan(cur_jid)
        cfg = cur_store.load_config(cur_jid) or {}
        parsed = plan.parsed or {}
        chain.append(
            {
                "store": cur_store,
                "source_kind": "golden" if golden_store is not None and cur_store.root.resolve() == golden_store.root.resolve() else "workspace",
                "job_id": cur_jid,
                "plan": plan,
                "config": cfg,
                "manifest": cur_store.load_manifest(cur_jid),
                "input_manifest": cur_store.load_input_manifest(cur_jid) or {},
            }
        )
        parent_ref = parsed.get("parent_ref")
        if isinstance(parent_ref, dict) and parent_ref.get("job_id"):
            cur_store = resolve_store_for_spec(parent_ref, ws, golden_store)
            cur_jid = str(parent_ref["job_id"])
            continue
        forked_local = parsed.get("forked_from")
        if isinstance(forked_local, str) and forked_local and cur_store.exists(forked_local):
            cur_jid = forked_local
            continue
        if isinstance(forked_local, str) and forked_local and ws.exists(forked_local):
            cur_store = ws
            cur_jid = forked_local
            continue
        forked_golden = parsed.get("forked_from_golden")
        if isinstance(forked_golden, str) and forked_golden and golden_store is not None and golden_store.exists(forked_golden):
            cur_store = golden_store
            cur_jid = forked_golden
            continue
        break
    return chain


def spec_fingerprint(target_spec: dict[str, Any] | None) -> str:
    """Stable short fingerprint for comparing two frozen target specs."""
    if not target_spec:
        return ""
    return object_hash(target_spec)[:16]
