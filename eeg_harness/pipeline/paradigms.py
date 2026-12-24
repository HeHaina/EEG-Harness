# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Bind the reviewed Epochs version to the template's Layer 2 measurements."""

from ..i18n import tr

from pathlib import Path
from ..core.objects import sha256_file


def import_epochs(ctx):
    import mne

    p = Path(ctx.plan.input_root)
    ep = (
        mne.read_epochs_eeglab(p, verbose=False)
        if p.suffix.lower() == ".set"
        else mne.read_epochs(p, preload=True, verbose=False)
    )
    rel = "versions/import-epo.fif"
    ep.save(ctx.path(rel), overwrite=True, verbose=False)
    art = ctx.add_artifact(
        "epochs", rel, "import_review_epochs", meta={"source_sha256": sha256_file(p)}
    )
    ctx.store.activate(ctx.job_id, "epochs", art)
    return {"n_epochs": len(ep), "conditions": list(ep.event_id)}


def features(ctx):
    from ..measures import mi, spectral, connectivity
    import mne

    parent = ctx.store.active_id(ctx.job_id, "epochs")
    path = ctx.store.active_path(ctx.job_id, "epochs")
    if not path or not parent:
        raise ValueError(tr("缺少当前已复核的 Epochs"))
    epochs = mne.read_epochs(path, preload=True, verbose=False)
    identity = ctx.config.get("identity", {})
    rid = (ctx.config.get("record_evidence") or {}).get("record_id") or ctx.job_id
    member = dict(
        record_id=rid,
        subject_id=identity.get("subject_id"),
        group=identity.get("group"),
        session_id=identity.get("session_id"),
        job_id=ctx.job_id,
        epochs_artifact_id=parent,
        epochs_files={Path(path).name: sha256_file(path)},
    )
    result = []
    for name in ctx.plan.parsed["features"]:
        if name == "erp":
            continue  # compute_erp and compute_metrics implement this binding.
        opts = (ctx.config.get("measure_options") or {}).get(name, {})
        if name in {"spectral", "connectivity"}:
            opts = {"bands": {"mu": [8, 13], "beta": [13, 30]}, **opts}
        out = {"mi": mi, "spectral": spectral, "connectivity": connectivity}[
            name
        ].feature(epochs, member, **opts)
        digest = out.save(ctx.work / "features")
        artifact = ctx.add_artifact(
            "feature",
            f"features/{digest}/tensor.npz",
            "paradigm_features",
            [parent],
            {"measure": name, "feature_sha256": digest},
        )
        ctx.add_artifact(
            "table",
            f"features/{digest}/mt.json",
            "paradigm_features",
            [artifact.artifact_id],
        )
        result.append(artifact.artifact_id)
    return {"features": result}
