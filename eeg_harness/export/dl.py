# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Export subject-disjoint evaluation folds. X never uses cross-trial normalization."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sklearn.model_selection import GroupKFold
from ..core.objects import object_hash, sha256_file
from ..measures.erp import select_condition, names
from ..measures.common import inputs
from ..measures.base import epoch_parents
from ..i18n import tr


def tensor_epochs(store, job_id, *, preload=False):
    import mne

    from ..core.identity import pending_source_jobs
    if pending_source_jobs(store, [job_id]):
        raise ValueError("source_identity_pending")
    artifact = store.load_manifest(job_id).get(store.active_id(job_id, "epochs"))
    if not artifact:
        raise ValueError(tr("执行 {jid} 没有可导出的分段（Epochs）产物。", jid=job_id))
    path = store.job_dir(job_id) / "work" / artifact.path
    if sha256_file(path) != artifact.sha256:
        raise ValueError("epochs_hash_mismatch")
    return mne.read_epochs(path, preload=preload, verbose="ERROR")


def tensor_selection(store, epochs_by_job, options):
    """Select rows in reviewed epoch order, preserving their original row indices."""
    from ..pipeline.overlap_epochs import memberships_at

    if not isinstance(options, dict) or set(options) - {"conditions", "labels"}:
        raise ValueError("invalid_tensor_options")
    labels = options.get("labels", {})
    if (not isinstance(labels, dict) or ("labels" in options and not labels)
            or any(type(code) is not int or not -(2**63) <= code < 2**63 for code in labels.values())):
        raise ValueError("invalid_tensor_labels")
    names = options.get("conditions", list(labels))
    if (not isinstance(names, list) or (options and not names)
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names) or (labels and set(names) != set(labels))):
        raise ValueError("invalid_tensor_conditions")
    selected = {}
    for job, ep in epochs_by_job.items():
        indices = [i for i in range(len(ep)) if not names or set(memberships_at(ep, i)).intersection(names)]
        if not indices:
            raise ValueError("tensor_empty_job_selection")
        selected[job] = indices
    subset = {job: ep[selected[job]] if names else ep for job, ep in epochs_by_job.items()}
    mapping, y = cohort_labels(store, subset, labels)
    if names and set(mapping) != set(names):
        raise ValueError("tensor_condition_unavailable")
    return selected, mapping, y


def cohort_labels(store, epochs_by_job, labels=None):
    """Resolve a single class per row across recordings with independent reader IDs."""
    from ..pipeline.overlap_epochs import MEMBERSHIP_COLUMN, memberships_at, metadata_column

    conditions = []
    codes = {}
    for job_id, epochs in epochs_by_job.items():
        config = store.load_config(job_id) or {}
        declared = (config.get("confirmed_intake") or {}).get("conditions") or {}
        legacy = metadata_column(epochs, MEMBERSHIP_COLUMN) is None
        for index in range(len(epochs)):
            names = memberships_at(epochs, index)
            if len(names) != 1 or not names[0]:
                raise ValueError("tensor_requires_single_condition_per_trial")
            name = names[0]
            if declared and name not in declared:
                raise ValueError("tensor_condition_not_confirmed")
            if name not in codes:
                codes[name] = set()
            values = declared.get(name, [epochs.event_id[name]] if legacy else [])
            if not isinstance(values, (list, tuple)):
                values = [values]
            codes[name].update(str(value).strip() for value in values or [None])
            conditions.append(name)

    # Reader IDs (eh0, eh1, ...) are local to one file. Retain a numeric
    # codebook only when it is unambiguous across the entire cohort.
    mapping = {}
    for name, values in codes.items():
        if len(values) == 1:
            try:
                code = int(next(iter(values)))
            except ValueError:
                continue
            if -(2**63) <= code < 2**63:
                mapping[name] = code
    if labels:
        if set(labels) != set(codes):
            raise ValueError("tensor_condition_unavailable")
        mapping = dict(labels)
    elif len(set(mapping.values())) != len(codes):
        mapping = {name: i for i, name in enumerate(sorted(codes), 1)}
    return mapping, np.asarray([mapping[name] for name in conditions], dtype=np.int64)


def publish(root, folder, metadata):
    files = {p.name: sha256_file(p) for p in folder.iterdir()}
    manifest = {**metadata, "files": files}
    digest = object_hash(manifest)
    manifest["sha256"] = digest
    (folder / "export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    dest = root / digest
    try:
        folder.rename(dest)
    except OSError:
        if not dest.is_dir():
            raise
        if json.loads((dest / "export_manifest.json").read_bytes()) != manifest or any(
            sha256_file(dest / n) != h for n, h in files.items()
        ):
            raise ValueError("Corrupt previous export")
    return {"directory": str(dest), "manifest": manifest}


@dataclass(frozen=True)
class DLExportSpec:
    channels: list
    sfreq: float
    labels: dict
    folds: int = 5
    normalization: str = "trial_channel_zscore"


def export_dl(studies, study_id, spec):
    cfg = DLExportSpec(**spec)
    if (
        not names(cfg.channels)
        or not names(list(cfg.labels))
        or not np.isfinite(cfg.sfreq)
        or cfg.sfreq <= 0
        or cfg.normalization not in ("trial_channel_zscore", "none")
        or not all(type(v) is int for v in cfg.labels.values())
        or type(cfg.folds) is not int
        or cfg.folds == 1 or cfg.folds < 0
    ):
        raise ValueError("Invalid DL export specification")
    study = studies.load(study_id)
    from ..core.identity import pending_source_jobs
    if pending_source_jobs(studies.jobs, [m["job_id"] for m in study["payload"]["members"]]):
        raise ValueError("source_identity_pending")
    if study["payload"]["duplicates"]:
        raise ValueError("Resolve duplicates before DL export")
    xx, yy, groups, parents = [], [], [], {}
    trial_sources = []
    grid = None
    for member in study["payload"]["members"]:
        ep = studies.read_epochs(member)
        inputs(ep, cfg.channels)
        ep.pick(cfg.channels)
        if ep.info["sfreq"] != cfg.sfreq:
            ep.resample(cfg.sfreq, verbose=False)
        if grid is not None and not np.array_equal(grid, ep.times):
            raise ValueError("Align epoch time grids before export")
        grid = ep.times.copy()
        seen = set()
        for cond, label in cfg.labels.items():
            sub = select_condition(ep, cond)
            if not len(sub):
                continue
            ids = set(sub.selection)
            if seen & ids:
                raise ValueError("Overlapping condition labels for a trial")
            seen |= ids
            x = sub.get_data(picks=cfg.channels) * 1e6
            if cfg.normalization == "trial_channel_zscore":
                sd = x.std(axis=-1, keepdims=True)
                if (sd == 0).any():
                    raise ValueError("Constant channel cannot be standardized")
                x = (x - x.mean(-1, keepdims=True)) / sd
            x = x.astype("<f4")
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite DL input")
            xx.append(x)
            trial_sources.extend(
                {
                    "job_id": member["job_id"],
                    "epochs_id": member["epochs_artifact_id"],
                    "selection": int(index),
                    "condition": cond,
                }
                for index in sub.selection
            )
            yy.extend([label] * len(x))
            groups.extend([member["subject_id"]] * len(x))
        if not seen:
            raise ValueError("A study member has no selected trials")
        parents.update(epoch_parents(member))
    if set(yy) != set(cfg.labels.values()):
        raise ValueError("A requested class has no trials")
    X, y, g = (
        np.concatenate(xx),
        np.asarray(yy, dtype=np.int64),
        np.asarray(groups, dtype=str),
    )
    folds = []
    subject_count = len(set(g))
    if cfg.folds == 0 and subject_count != 1:
        raise ValueError(tr("多被试导出必须选择按被试分折。"))
    if cfg.folds > subject_count:
        raise ValueError(tr("当前有 {count} 位被试，最多可分 {count} 折。", count=subject_count))
    if cfg.folds:
        for train, test in GroupKFold(n_splits=cfg.folds).split(X, y, g):
            if set(g[train]) & set(g[test]):
                raise ValueError("Subject leakage")
            folds.append({"train": train.tolist(), "test": test.tolist()})
    root = studies.root / study_id / "exports"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        for name, data in [("X", X), ("y", y), ("subject_ids", g)]:
            np.save(folder / name, data, allow_pickle=False)
        return publish(
            root,
            folder,
            {
                "study": study["sha256"],
                "parents": parents,
                "spec": asdict(cfg),
                "axes": ["trial", "channel", "time"],
                "times_s": grid.tolist(),
                "shape": list(X.shape),
                "unit": "z" if cfg.normalization != "none" else "µV",
                "folds": folds,
                "trial_sources": trial_sources,
            },
        )


def export_branch(store, job_ids, branch_id):
    """Pin branch members, align channels and encode class names consistently."""
    from ..core.study import StudyStore
    from ..measures.erp import available_conditions
    studies = StudyStore(store)
    if not isinstance(branch_id, str) or not branch_id:
        raise ValueError("missing_branch")
    members = []
    for jid in job_ids:
        cfg = store.load_config(jid) or {}
        review = store.load_review(jid, "review_epochs")
        if not review or review.decision not in {"accept", "modify"}:
            raise ValueError("epochs_review_required")
        signed = (review.applied.get("branches") or {}).get(branch_id, {})
        if signed.get("artifact_id") != store.active_id(jid, "epochs:" + branch_id) or not signed:
            raise ValueError("epochs_review_stale")
        members.append({"job_id": jid, "identity": cfg.get("identity"), "task": cfg.get("task"), "branch_id": branch_id})
    study = studies.create(members)
    names_seen = set()
    channels = None
    rate = None
    subjects = set()
    for member in study["payload"]["members"]:
        ep = studies.read_epochs(member, preload=False)
        available = [ch for ch,kind in zip(ep.ch_names, ep.get_channel_types()) if kind == "eeg" and ch not in ep.info["bads"]]
        channels = available if channels is None else [ch for ch in channels if ch in available]
        names_seen.update(available_conditions(ep))
        subjects.add(member["subject_id"])
        if rate is not None and rate != ep.info["sfreq"]:
            raise ValueError("sampling_rate_mismatch")
        rate = ep.info["sfreq"]
    return export_dl(studies, study["id"], {"channels": channels, "sfreq": rate,
                     "labels": {name:i for i,name in enumerate(sorted(names_seen))}, "normalization":"none",
                     "folds":min(5,len(subjects)) if len(subjects)>1 else 0})
