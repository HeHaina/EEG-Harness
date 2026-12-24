# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Inputs and output conventions shared by per-record Epochs plugins."""

import numpy as np
from .erp import available_conditions, select_condition, names
from .base import FeatureSpec, FeatureResult, TensorArtifact, epoch_parents


def inputs(epochs, channels=None):
    good = [
        n
        for n, k in zip(epochs.ch_names, epochs.get_channel_types())
        if k == "eeg" and n not in epochs.info["bads"]
    ]
    picks = good if channels is None else channels
    if not names(picks) or set(picks) - set(good):
        raise ValueError("Select distinct, available good EEG channels")
    conditions = [
        c for c in available_conditions(epochs) if len(select_condition(epochs, c))
    ]
    if not conditions:
        raise ValueError("No usable epochs")
    return picks, conditions


def trials(epochs, condition, picks):
    x = select_condition(epochs, condition).get_data(picks=picks) * 1e6
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG signal")
    return x


def interval(values, bounds):
    if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError("Invalid interval")
    mask = (values >= bounds[0]) & (values <= bounds[1])
    if not mask.any():
        raise ValueError(f"No samples in {bounds}")
    return mask


def row(member, condition, roi, method, unit, value, *, flags=(), **extra):
    quality = list(flags)
    if not np.isfinite(value):
        value = None
        quality.append("undefined")
    return {
        **{
            k: member[k]
            for k in (
                "record_id",
                "subject_id",
                "group",
                "session_id",
                "job_id",
                "epochs_artifact_id",
            )
        },
        "condition": condition,
        "roi": roi,
        "method": method,
        "unit": unit,
        "value": None if value is None else float(value),
        "flags": quality,
        "window_name": "full_epoch",
        "band": None,
        **extra,
    }


def axis(name, values):
    return {"name": name, "values": list(values)}


def sensor_xy(epochs):
    return {
        ch["ch_name"]: ch["loc"][:2].tolist()
        for ch in epochs.info["chs"]
        if np.isfinite(ch["loc"][:3]).all() and np.linalg.norm(ch["loc"][:3]) > 0
    }


def result(kind, params, rows, values, axes, unit, member):
    return FeatureResult(
        FeatureSpec(kind, params),
        rows,
        TensorArtifact(np.asarray(values), axes, unit),
        epoch_parents(member),
    )


def extract_feature(studies, study_id, spec, *, plugin):
    from . import tfr, spectral, connectivity, mi

    fn = {
        "tfr": tfr.feature,
        "spectral": spectral.feature,
        "connectivity": connectivity.feature,
        "mi": mi.feature,
    }[plugin]
    study = studies.load(study_id)["payload"]
    if study["duplicates"]:
        raise ValueError("Resolve duplicate recordings first")
    ms = studies.put(study_id, "MS", {"kind": plugin, **{"parameters": spec}})
    rows, refs = [], []
    for m in study["members"]:
        out = fn(studies.read_epochs(m), m, **spec)
        refs.append(out.save(studies.root / study_id / "features"))
        rows.extend(out.rows)
    return studies.put(
        study_id, "MT", {"rows": rows, "features": refs}, ms["id"], *refs
    )
