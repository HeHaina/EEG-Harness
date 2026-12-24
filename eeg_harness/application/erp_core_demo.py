# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Local, reopenable ERP CORE P3 demonstration using the normal execution store."""
from __future__ import annotations

import csv
from functools import lru_cache
from collections import Counter
from importlib.metadata import version
from importlib.resources import files as package_files
import json
import os
from pathlib import Path
import platform
import re
import shutil

import numpy as np

from .. import __version__
from ..core.objects import Plan, object_hash, sha256_file
from ..core.store import JobStore, atomic_write_json
from ..core.study import StudyStore
from ..export.dl import export_dl
from ..i18n import tr
from .guided import compile_raw
from .workspace import WorkspaceService

DEMO_FILE = "erp-core-p3-demo.json"
COORDS_FILE = "sensor-coords.json"
PKG_RESOURCE_DIR = "erp_core_p3"
ENV_DEMO_DIR = "EEG_HARNESS_DEMO_DIR"
ENV_DEMO_TIER = "EEG_HARNESS_DEMO_TIER"
DEMO_ACTOR = "erp_core_demo_policy"
DEMO_NOTE = "Reproducible demonstration policy; no human sign-off."
SUBJECTS = tuple(f"S{i:02}" for i in range(1, 6))
TARGET = tuple(str(i * 11) for i in range(1, 6))
NON_TARGET = tuple(str(10 * block + letter) for block in range(1, 6)
                   for letter in range(1, 6) if block != letter)
CONDITIONS = {"Target": TARGET, "NonTarget": NON_TARGET}
PAIR_RULES = [{"name": condition, "anchor": list(codes), "follow": ["201"],
               "window_s": [.2, 1.], "stop_at": [*TARGET, *NON_TARGET], "response_codes": ["201", "202"]}
              for condition, codes in CONDITIONS.items()]
SEED = 42
RECIPE = {
    "filter": {}, "resample": None, "reference": None, "interpolate_bads": False,
    "ica": {"method": "fastica", "n_components": 15, "max_remove_ratio": .5, "random_state": SEED},
    "epoch": {"tmin": -.2, "tmax": .8, "baseline": [-.2, 0.]},
    "erp": {"aggregator": "mean"}, "rng_seed": SEED,
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_demo(directory):
    root = Path(directory).resolve()
    demo = _read_json(root / DEMO_FILE)
    if (demo.get("schema") != 1 or tuple(m["subject_id"] for m in demo["members"]) != SUBJECTS
            or demo["cohort_id"] != object_hash([m["input"]["fingerprints"] for m in demo["members"]])):
        raise ValueError(tr("五人示范目录无效或成员指纹不一致"))
    return demo


def inspect_sources(directory):
    """Read all samples, check both EEGLAB files and record the publisher checks when available."""
    import mne
    from scipy.io import loadmat
    from ..intake.profiler import channel_type

    paths = sorted(Path(directory).rglob("*_P3_shifted_ds_reref_ucbip_hpfilt.set"))
    records = []
    for index, subject in enumerate(SUBJECTS, 1):
        candidates = [p for p in paths if p.name.split("_", 1)[0] == str(index)]
        if len(candidates) != 1:
            raise ValueError(tr("{subject} 的 ICA 前连续输入缺失或有重复文件", subject=subject))
        source = candidates[0].resolve()
        header = loadmat(source, simplify_cells=True)["EEG"]
        companion_name = header["data"]
        if (not isinstance(companion_name, str) or Path(companion_name).name != companion_name
                or not companion_name.lower().endswith(".fdt")):
            raise ValueError(tr("{subject} 缺少可核验的 EEGLAB 配套数据", subject=subject))
        companion = source.with_name(companion_name)
        checksums = {p.name: sha256_file(p) for p in (source, companion)}
        catalog = next((source.parent / name for name in ("osf.json", "index.json")
                        if (source.parent / name).is_file()), None)
        if catalog is not None:
            listed = {entry["attributes"]["name"]: entry["attributes"].get("extra", {}).get("hashes", {}).get("sha256")
                      for entry in _read_json(catalog)["data"]}
            if any(listed.get(name) != digest for name, digest in checksums.items()):
                raise ValueError(tr("{subject} 的输入哈希与发布清单不符", subject=subject))
        raw = mne.io.read_raw_eeglab(source, preload=True, verbose="ERROR")
        data = raw.get_data()
        if raw.info["sfreq"] != 256 or data.shape[0] != 33 or not np.isfinite(data).all():
            raise ValueError(tr("{subject} 的采样率、通道数或数据完整性与示范输入不符", subject=subject))
        coords = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
        valid = np.isfinite(coords).all(1) & (np.linalg.norm(coords, axis=1) > 0)
        event_counts = dict(Counter(map(str, raw.annotations.description)))
        records.append({"subject_id": subject, "path": str(source), "fingerprints": checksums,
                        "publisher_manifest_verified": catalog is not None,
                        "sfreq": float(raw.info["sfreq"]), "samples": int(raw.n_times), "unit": "V",
                        "header_channel_types": dict(zip(raw.ch_names, raw.get_channel_types())),
                        "channel_roles": {name: channel_type(name, kind) for name, kind in
                                          zip(raw.ch_names, raw.get_channel_types())},
                        "located_channels": [name for name, good in zip(raw.ch_names, valid) if good],
                        "event_counts": event_counts,
                        "upstream": ["event_delay_shift", "resample_256_hz", "unipolar_reference", "highpass"]})
    return records


def subject_equal(waves):
    """Use one row per subject, and compute the SEM across the subject rows."""
    values = np.asarray(waves, dtype=float)
    if values.ndim != 3 or values.shape[0] < 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite subject × condition × time waveforms")
    values = np.concatenate([values, (values[:, 0] - values[:, 1])[:, None]], axis=1)
    return values, values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))


def _at_gate(workspace, job, gate):
    result = workspace.runner.run(job)
    review = workspace.store.load_review(job, gate)
    if result["state"] != "awaiting_review" or not review or review.decision != "pending":
        raise RuntimeError(f"{job}: expected {gate}; {result.get('error') or result['state']}")
    return review


def _baseline_member(workspace, session_id, message_id, record):
    store, runner = workspace.store, workspace.runner
    subject, source = record["subject_id"], record["path"]
    job = "JOB-" + object_hash([session_id, subject, record["fingerprints"], RECIPE, PAIR_RULES])[:24]
    plan = compile_raw(Plan(job, "P3", "ERP CORE P3", input_root=source))
    store.create_job(plan)
    store.save_config(job, {**RECIPE, "identity": {"subject_id": subject},
                            "erp_core_source": {key: value for key, value in record.items() if key != "path"}})
    workspace.sessions.link_run(session_id, {"job_id": job, "input_root": source, "subject_id": subject}, message_id)
    intake = _at_gate(workspace, job, "review_intake")
    drop = list(intake.proposal.get("drop") or [])
    decision = {"source": "annotations", "conditions": {}, "rules": PAIR_RULES,
                "drop": drop, "rename": {}}
    runner.confirm_intake(job, decision, actor=DEMO_ACTOR, note=DEMO_NOTE)
    ica = _at_gate(workspace, job, "review_ica")
    ica.decide("modify", DEMO_ACTOR, DEMO_NOTE, applied={"remove": []})
    store.save_review(ica)
    _at_gate(workspace, job, "review_epochs")
    runner.confirm_epochs(job, actor=DEMO_ACTOR, note=DEMO_NOTE)
    result = runner.run(job)
    if result["state"] != "completed":
        raise RuntimeError(f"{subject}: {result.get('error') or result['state']}")
    evidence = next(a for a in store.load_manifest(job).by_kind("event_evidence") if a.step == "epoch_quality")
    trial_path = store.job_dir(job) / "work" / evidence.path
    qc = _read_json(trial_path)
    return {"subject_id": subject, "job_id": job, "input": record,
            "trial_evidence": str(trial_path.relative_to(store.root).as_posix()),
            "conditions": qc["conditions"], "physical_trials": len(qc["trials"]),
            "ica_suggestions": ica.proposal.get("remove", []),
            "review_actor": DEMO_ACTOR, "review_status": "demonstration_policy_no_human_signoff"}


def _evoked(workspace, job):
    import mne
    store = workspace.store
    artifacts = store.load_manifest(job).by_kind("evoked")
    return {a.meta["condition"]: mne.read_evokeds(store.job_dir(job) / "work" / a.path, condition=0, verbose="ERROR")
            for a in artifacts if a.meta.get("condition") in CONDITIONS and not a.meta.get("superseded")}


def _save_erp(workspace, jobs, path, *, waveforms=None):
    times, waves, channels = None, [], None
    for job in jobs:
        evoked = waveforms[job] if waveforms is not None else _evoked(workspace, job)
        if times is None:
            times, channels = evoked["Target"].times, evoked["Target"].ch_names
        waves.append([evoked[condition].get_data(picks=channels) * 1e6 for condition in CONDITIONS])
        if any(not np.array_equal(evoked[c].times, times) for c in CONDITIONS):
            raise ValueError("ERP time grids differ")
    waves = np.array(waves)
    pz = channels.index("Pz")
    individual, mean, sem = subject_equal(waves[:, :, pz])
    np.testing.assert_allclose(mean[2], mean[0] - mean[1], atol=1e-12, rtol=0)
    np.savez_compressed(path, times_s=times, subjects=SUBJECTS, channels=channels,
                        waves_uv=waves, pz_individual_uv=individual, pz_mean_uv=mean, pz_sem_uv=sem)
    measurement = (times >= .3) & (times <= .6)
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject_id", "job_id", "channel", "start_ms", "end_ms", "target_uv", "nontarget_uv", "difference_uv"])
        for subject, job, values in zip(SUBJECTS, jobs, individual):
            writer.writerow([subject, job, "Pz", 300, 600, *values[:, measurement].mean(axis=1)])
        writer.writerow(["mean", "", "Pz", 300, 600, *mean[:, measurement].mean(axis=1)])
        writer.writerow(["between_subject_sem", "", "Pz", 300, 600,
                         *(individual[:, :, measurement].mean(axis=-1).std(axis=0, ddof=1) / np.sqrt(len(jobs)))])
    return channels


def _fingerprints_unchanged(records, *, require_present=True):
    all_present = True
    for record in records:
        raw_path = str(record.get("path") or "")
        if record.get("external_source") or raw_path.startswith("external://"):
            all_present = False
            if require_present:
                raise ValueError(tr("{subject} 缺少本地原始源数据文件", subject=record["subject_id"]))
            continue
        candidate = Path(raw_path)
        for name, digest in record["fingerprints"].items():
            target = candidate.with_name(name)
            if not target.is_file():
                all_present = False
                if require_present:
                    raise ValueError(tr("{subject} 的源文件在运行期间发生变化", subject=record["subject_id"]))
                break
            if sha256_file(target) != digest:
                raise ValueError(tr("{subject} 的源文件在运行期间发生变化", subject=record["subject_id"]))
    return all_present


def build_demo(source, destination, *, original=None):
    root = Path(destination).resolve()
    if (root / DEMO_FILE).is_file():
        return read_demo(root)
    records = inspect_sources(source)
    workspace = WorkspaceService(JobStore(root))
    session = workspace.sessions.create()
    sid = session["session_id"]
    workspace.sessions.organize(sid, title="ERP CORE · P3", pinned=True)
    msg = workspace.sessions.add_message(sid, "user", "ERP CORE · P3")
    members = [_baseline_member(workspace, sid, msg["message_id"], record) for record in records]
    jobs = [m["job_id"] for m in members]
    studies = StudyStore(workspace.store)
    study = studies.create([{"job_id": job} for job in jobs])
    channels = _save_erp(workspace, jobs, root / "group-mean.npz")
    dl = export_dl(studies, study["id"], {"channels": channels, "sfreq": 256, "labels": {"Target": 1, "NonTarget": 0},
                                        "folds": 5, "normalization": "none"})
    _fingerprints_unchanged(records)
    demo = {"schema": 1, "cohort_id": object_hash([r["fingerprints"] for r in records]),
            "session_id": sid, "study_id": study["id"], "members": members,
            "recipe": RECIPE, "seed": SEED, "conditions": CONDITIONS, "pairing_rules": PAIR_RULES,
            "versions": {"eeg-harness": __version__, "python": platform.python_version(), **{pkg: version(pkg)
                         for pkg in ("mne", "numpy", "scipy", "scikit-learn", "PySide6")}},
            "erp": "group-mean.npz", "dl": str(Path(dl["directory"]).relative_to(root).as_posix()),
            "provenance": {"citation": "Kappenman et al. (2021), ERP CORE", "doi": "10.1016/j.neuroimage.2020.117465",
                           "license": "CC BY 4.0", "publisher_project": "osf.io/etdkz",
                           "input_stage": "continuous_before_ica", "event_descriptor": "BDF_P3.txt"}}
    if original is not None:
        demo["original_example"] = original_example(original)
    atomic_write_json(root / DEMO_FILE, demo)
    return demo


def original_example(source):
    import mne
    source = Path(source).resolve()
    with mne.io.read_raw_eeglab(source, preload=True, verbose="ERROR") as raw:
        if raw.info["sfreq"] != 1024 or len(raw.ch_names) != 33:
            raise ValueError("The original S01 example must be a 33-channel, 1024 Hz continuous recording")
        return {"path": str(source), "subject_id": "S01", "sfreq": 1024,
                "channels": len(raw.ch_names), "samples": int(raw.n_times),
                "sha256": sha256_file(source), "included_in_cohort": False}


def demo_path(directory, relative):
    root = Path(directory).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(tr("示范产物路径超出本地示范目录"))
    return path


def _finished_demo(directory):
    root = Path(directory).resolve()
    demo = read_demo(root)
    with np.load(demo_path(root, demo["erp"]), allow_pickle=False) as erp:
        if tuple(map(str, erp["subjects"])) != SUBJECTS:
            raise ValueError("Invalid subject order in group ERP")
        if erp["pz_individual_uv"].shape[0] != len(SUBJECTS):
            raise ValueError("Invalid subject axis in group ERP")
        individual, mean, sem = subject_equal(erp["pz_individual_uv"][:, :2])
        np.testing.assert_array_equal(erp["pz_individual_uv"], individual)
        np.testing.assert_array_equal(erp["pz_mean_uv"], mean)
        np.testing.assert_array_equal(erp["pz_sem_uv"], sem)
    return demo


def demo_tier(directory) -> str:
    root = Path(directory).resolve()
    try:
        demo = read_demo(root)
    except (OSError, ValueError, KeyError):
        return "invalid"
    has_jobs = all((root / m["job_id"] / "job.json").is_file() for m in demo["members"])
    dl_rel = demo.get("dl") or ""
    has_dl = bool(dl_rel) and (root / dl_rel / "X.npy").is_file()
    study_ok = (root / "studies" / str(demo.get("study_id") or "") / "study.json").is_file()
    if has_jobs and has_dl and study_ok:
        return "full_local"
    return "derived_only"


def verify_demo(directory):
    """Reopen inputs and exports without touching the original data or job state."""
    root = Path(directory).resolve()
    demo = _finished_demo(root)
    tier = demo_tier(root)
    sources_ok = _fingerprints_unchanged([m["input"] for m in demo["members"]], require_present=False)
    if tier != "full_local":
        with np.load(demo_path(root, demo["erp"]), allow_pickle=False) as erp:
            waves = erp["waves_uv"]
            return {
                "cohort_id": demo["cohort_id"],
                "subjects": list(SUBJECTS),
                "tier": tier,
                "source_files_present": sources_ok,
                "channels": int(len(erp["channels"])),
                "timepoints": int(len(erp["times_s"])),
                "waves_shape": list(waves.shape),
            }
    workspace = WorkspaceService(JobStore(root))
    study = StudyStore(workspace.store).load(demo["study_id"])
    members = study["payload"]["members"]
    if [(m["subject_id"], m["job_id"]) for m in members] != [(m["subject_id"], m["job_id"]) for m in demo["members"]]:
        raise ValueError("Cohort and study member IDs differ")
    dl = demo_path(root, demo["dl"])
    manifest = _read_json(dl / "export_manifest.json")
    for name, digest in manifest["files"].items():
        if sha256_file(demo_path(dl, name)) != digest:
            raise ValueError("Changed export data")
    data = np.load(dl / "X.npy", mmap_mode="r", allow_pickle=False)
    groups = np.load(dl / "subject_ids.npy", allow_pickle=False)
    labels = np.load(dl / "y.npy", allow_pickle=False)
    if (list(data.shape) != manifest["shape"] or len(groups) != len(data) or len(labels) != len(data)
            or set(groups) != set(SUBJECTS)):
        raise ValueError("Invalid export shape or membership")
    held_out = []
    for fold in manifest["folds"]:
        train = set(groups[fold["train"]])
        test = set(groups[fold["test"]])
        if train & test or train | test != set(SUBJECTS) or len(test) != 1:
            raise ValueError("Subject leakage or incomplete folds")
        held_out.extend(test)
    if sorted(held_out) != list(SUBJECTS):
        raise ValueError("Each subject must be held out once")
    return {"cohort_id": demo["cohort_id"], "subjects": list(SUBJECTS), "shape": list(data.shape),
            "label_counts": {int(k): v for k, v in Counter(labels).items()}, "held_out": list(map(str, held_out)),
            "tier": tier, "source_files_present": sources_ok}


def compare_reopened(original, rerun, *, tolerance_uv=1e-8):
    left, right = (_finished_demo(directory) for directory in (original, rerun))
    first, second = (verify_demo(directory) for directory in (original, rerun))
    if first != second:
        raise ValueError("Replay subject identities, labels or held-out folds differ")
    for a, b in zip(left["members"], right["members"]):
        if (a["input"]["event_counts"] != b["input"]["event_counts"] or a["conditions"] != b["conditions"]
                or a["physical_trials"] != b["physical_trials"] or a["ica_suggestions"] != b["ica_suggestions"]):
            raise ValueError("Replay trial counts or ICA proposal differ")
    with (np.load(demo_path(original, left["erp"]), allow_pickle=False) as a,
          np.load(demo_path(rerun, right["erp"]), allow_pickle=False) as b):
        for axis in ("times_s", "subjects", "channels"):
            np.testing.assert_array_equal(a[axis], b[axis])
        errors = {key: float(np.max(np.abs(a[key] - b[key])))
                  for key in ("waves_uv", "pz_mean_uv", "pz_sem_uv")}
        measure = (a["times_s"] >= .3) & (a["times_s"] <= .6)
        errors["pz_300_600_ms_uv"] = float(np.max(np.abs(a["pz_individual_uv"][..., measure].mean(-1)
                                                        - b["pz_individual_uv"][..., measure].mean(-1))))
    return {**first, "tolerance_uv": tolerance_uv, "max_errors_uv": errors,
            "passed": all(value <= tolerance_uv for value in errors.values())}


def build_features(directory):
    """Write verified feature data under the same cohort root, linked to its members."""
    import mne
    from ..measures import connectivity, spectral, tfr

    root = Path(directory).resolve()
    demo = _finished_demo(root)
    workspace = WorkspaceService(JobStore(root))
    studies = StudyStore(workspace.store)
    members = studies.load(demo["study_id"])["payload"]["members"]
    bands = {"Delta": [1, 4], "Theta": [4, 8], "Alpha": [8, 13], "Beta": [13, 30], "Gamma": [30, 45]}
    for entry, member in zip(demo["members"], members):
        if entry["job_id"] != member["job_id"]:
            raise ValueError("Feature source belongs to a different execution")
        ep = studies.read_epochs(member)
        paths = {}
        for key, result in (
            ("spectral", spectral.feature(ep, member, bands=bands, ratios={"TBR": ["Theta", "Beta"]})),
            ("tfr", tfr.feature(ep, member, freqs=[4, 6, 8, 10, 12, 16, 20, 25, 30, 35, 40],
                                n_cycles=2, bands={"Alpha": [8, 13]})),
            ("connectivity", connectivity.feature(ep.copy().crop(.0, .8), member, bands={"Alpha": [8, 13]})),
        ):
            digest = result.save(root / "features")
            paths[key] = f"features/{digest}/tensor.npz"
        active_raw = workspace.store.active_path(member["job_id"], "raw")
        raw = mne.io.read_raw_fif(active_raw, verbose="ERROR")
        spectrum = raw.compute_psd(fmin=1, fmax=45, picks="eeg", n_fft=512, verbose="ERROR")
        relative = f"features/{entry['subject_id']}-continuous-psd.npz"
        np.savez_compressed(root / relative, psd_v2_hz=spectrum.get_data(), freq_hz=spectrum.freqs,
                            channels=spectrum.ch_names, source_hash=sha256_file(active_raw))
        entry["features"] = {**paths, "continuous_psd": relative}
    demo["feature_settings"] = {"connectivity": {"algorithm": "wPLI", "band_hz": [8, 13], "time_s": [0, .8]},
                                "spectral": {"bands_hz": bands, "continuous_psd_range_hz": [1, 45]},
                                "tfr": {"source": "event_locked_epochs", "cycles": 2}}
    atomic_write_json(root / DEMO_FILE, demo)
    return demo


def derive_kde(directory):
    """Derive scientific comparison versions without promoting demo decisions to human approval."""
    from ..measures.erp import select_condition
    from ..pipeline.strategies import evoked_aggregator

    root = Path(directory).resolve()
    demo = _finished_demo(root)
    if "kde" in demo:
        return demo["kde"]
    workspace = WorkspaceService(JobStore(root))
    studies = StudyStore(workspace.store)
    study = studies.load(demo["study_id"])
    original = {m["subject_id"]: m["job_id"] for m in demo["members"]}
    previous_hash = sha256_file(root / demo["erp"])
    versions, branch, waveforms = {}, {}, {}
    aggregator = evoked_aggregator("kde")
    for member in study["payload"]["members"]:
        subject, parent = member["subject_id"], member["job_id"]
        descriptor = {"subject_id": subject, "parent_job_id": parent, "epochs_id": member["epochs_artifact_id"],
                      "epochs_hash": member["epochs_sha256"], "review_ref": member["review_ref"], "aggregation": "kde"}
        child = "ERP-" + object_hash(descriptor)[:24]
        epochs = studies.read_epochs(member)
        waveforms[child] = {condition: aggregator.aggregate(select_condition(epochs, condition)) for condition in CONDITIONS}
        versions[child] = descriptor
        branch[subject] = child
    relative = "group-kde.npz"
    _save_erp(workspace, branch.values(), root / relative, waveforms=waveforms)
    if sha256_file(root / demo["erp"]) != previous_hash:
        raise RuntimeError("Original group waveform changed")
    comparison = "kde-sensitivity.csv"
    with (np.load(root / demo["erp"], allow_pickle=False) as original_wave,
          np.load(root / relative, allow_pickle=False) as alternate_wave,
          (root / comparison).open("w", encoding="utf-8", newline="") as stream):
        times = original_wave["times_s"]
        selected = (times >= .3) & (times <= .6)
        a = original_wave["pz_individual_uv"][:, 2]
        b = alternate_wave["pz_individual_uv"][:, 2]
        writer = csv.writer(stream)
        writer.writerow(["subject_id", "parent_job_id", "child_version_id", "mean_300_600_uv", "kde_300_600_uv",
                         "kde_minus_mean_300_600_uv", "full_epoch_rmse_uv"])
        for subject, parent, child, parent_wave, child_wave in zip(SUBJECTS, original.values(), branch.values(), a, b):
            diff = child_wave - parent_wave
            writer.writerow([subject, parent, child, parent_wave[selected].mean(), child_wave[selected].mean(),
                             diff[selected].mean(), np.sqrt(np.mean(diff**2))])
    demo["kde"] = {"erp": relative, "comparison": comparison, "members": branch, "versions": versions, "parent_sha256": previous_hash}
    atomic_write_json(root / DEMO_FILE, demo)
    return demo["kde"]


def export_demo(directory, destination, subject=None, *, branch="mean", lang="en", channel="Pz"):
    """Deliver frozen group or member results without creating a signature."""
    from tempfile import mkdtemp
    from zipfile import ZipFile, ZIP_DEFLATED
    from matplotlib.figure import Figure
    from ..report.bundle import ReportBundle
    from ..report.profile import ReportProfile
    from ..report.render_docx import render_docx

    root = Path(directory).resolve()
    demo = _finished_demo(root)
    report = verify_demo(root)
    if subject is not None and subject not in SUBJECTS:
        raise ValueError("Unknown demonstration participant")
    if branch not in {"mean", "kde"}:
        raise ValueError("Unknown demonstration aggregation")
    relative = demo["kde"]["erp"] if branch == "kde" else demo["erp"]
    owner = subject or "cohort"
    out = Path(mkdtemp(prefix=f"ERP-CORE-P3-{owner}-{branch}-", dir=destination))
    with np.load(demo_path(root, relative), allow_pickle=False) as erp:
        times = erp["times_s"] * 1000
        picks = list(erp["channels"])
        if channel not in picks:
            raise ValueError("Channel is absent from this demonstration")
        waves = erp["waves_uv"][:, :, picks.index(channel)]
    individual, mean, sem = subject_equal(waves)
    if subject:
        index = SUBJECTS.index(subject)
        values, error = individual[index], None
        members = [demo["members"][index]]
    else:
        values, error = mean, sem
        members = demo["members"]
    labels = [tr("靶刺激", lang=lang), tr("非靶刺激", lang=lang), tr("靶减非靶", lang=lang)]
    subject_label = subject or tr("整批总览", lang=lang)
    caption = f"ERP CORE P3 · {subject_label} · {channel} · {branch}"
    if error is not None:
        caption += " · n=5 · " + tr("被试间 SEM", lang=lang)
    fig = Figure(figsize=(8.5, 3), layout="constrained")
    ax = fig.add_subplot()
    for index, (label, values_at_channel) in enumerate(zip(labels, values)):
        line, = ax.plot(times, values_at_channel, label=label)
        if error is not None:
            ax.fill_between(times, values_at_channel - error[index], values_at_channel + error[index], color=line.get_color(), alpha=.16)
    ax.axvline(0, color="0.5", linestyle="--", lw=.7)
    ax.axhline(0, color="0.5", lw=.5)
    ax.set(xlabel=tr("时间 (ms)", lang=lang), ylabel="µV", title=caption)
    ax.legend(loc="best")
    if lang == "zh-CN":
        from matplotlib.text import Text
        for text in fig.findobj(match=Text):
            text.set_family(["Microsoft YaHei", "DejaVu Sans"])
    image = out / "erp.png"
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(image.with_suffix("." + suffix), dpi=300)

    measurements = (times >= 300) & (times <= 600)
    with (out / "condition-measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject_id", "job_id", "branch", "channel", "target_uv", "nontarget_uv", "difference_uv"])
        for member in members:
            row = individual[SUBJECTS.index(member["subject_id"])][:, measurements].mean(axis=1)
            writer.writerow([member["subject_id"], member["job_id"], branch, channel, *row])
    tier = report.get("tier") or demo_tier(root)
    store = JobStore(root)
    ownership = []
    studies = StudyStore(store) if tier == "full_local" else None
    study_members = studies.load(demo["study_id"])["payload"]["members"] if studies else []
    for member in members:
        job_id = member["job_id"]
        pinned = next((row for row in study_members if row["job_id"] == job_id), None)
        if pinned:
            trace = {key: pinned[key] for key in ("job_id", "record_id", "subject_id", "epochs_artifact_id", "review_ref")}
        else:
            trace = {"job_id": job_id, "subject_id": member["subject_id"],
                     "review_status": member.get("review_status", "demonstration_policy_no_human_signoff")}
        if branch == "kde" and "kde" in demo:
            trace["erp_version"] = demo["kde"]["members"][member["subject_id"]]
        ownership.append(trace)
    figure_ref = sha256_file(image)
    note = tr("演示策略保留所有 ICA 成分。此件用于查验科研结果，人工审签栏留空。", lang=lang)
    profile = ReportProfile(layout={"compact": True}, report_lang=lang,
                            chapters=["identity", "figures", "conclusion", "signature"])
    binding = ownership[0]["job_id"] if subject else demo["study_id"]
    bundle = ReportBundle(
        report_id="P3-" + object_hash([ownership, branch, channel])[:16], job_id=binding,
        profile=profile.to_dict(), identity={"record_name": f"ERP CORE P3 {owner}", **({"subject_id": subject} if subject else {})},
        figures=[{"path": str(image), "caption": caption}], conclusion={"text": note},
        trace={"owners": ownership, "figure_sha256": figure_ref, "branch": branch, "resource_tier": tier},
    )
    render_docx(bundle, out / "review-draft.docx")
    if subject is None and tier == "full_local":
        dl = demo_path(root, demo["dl"])
        with ZipFile(out / "tensor.zip", "w", ZIP_DEFLATED) as archive:
            for name in ("X.npy", "y.npy", "subject_ids.npy", "export_manifest.json"):
                archive.write(dl / name, name)
    atomic_write_json(out / "delivery-receipt.json", {"owner": owner, "branch": branch, "channel": channel,
                      "subject_count": len(members), "cohort_id": demo["cohort_id"], "members": ownership,
                      "figure_sha256": figure_ref, "review": "draft", "tier": tier,
                      **({"tensor": report} if subject is None and tier == "full_local" else {})})
    return out


_PATH_RE = re.compile(r'([A-Za-z]:[\\/][^\n"]*?([^\\/"\n]+\.(?:set|fdt)))')


def _sanitize_value(value):
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, str):
        return _PATH_RE.sub(lambda m: f"external://erp-core-p3/{m.group(2)}", value)
    return value


def extract_sensor_coords(directory) -> dict[str, list[float]]:
    """Extract portable 2D EEG sensor coordinates from the first available subject."""
    root = Path(directory).resolve()
    coords_file = root / COORDS_FILE
    if coords_file.is_file():
        return json.loads(coords_file.read_text(encoding="utf-8"))
    demo = read_demo(root)
    try:
        from ..measures.common import sensor_xy
        studies = StudyStore(JobStore(root))
        study = studies.load(demo["study_id"])
        raw_coords = sensor_xy(studies.read_epochs(study["payload"]["members"][0], preload=False))
        return {str(k): [float(v[0]), float(v[1])] for k, v in raw_coords.items()}
    except Exception:
        return {}


def load_sensor_coords(directory, subject=None) -> dict[str, tuple[float, float]]:
    root = Path(directory).resolve()
    coords_file = root / COORDS_FILE
    if coords_file.is_file():
        try:
            payload = json.loads(coords_file.read_text(encoding="utf-8"))
            return {k: (float(v[0]), float(v[1])) for k, v in payload.items() if len(v) >= 2}
        except (OSError, ValueError, TypeError):
            pass
    if subject and demo_tier(root) == "full_local":
        try:
            from ..measures.common import sensor_xy
            demo = read_demo(root)
            studies = StudyStore(JobStore(root))
            study = studies.load(demo["study_id"])
            pinned = next(m for m in study["payload"]["members"] if m["subject_id"] == subject)
            return sensor_xy(studies.read_epochs(pinned, preload=False))
        except Exception:
            pass
    return extract_sensor_coords(root)


def demo_summary_metrics(directory, *, branch="mean", channel="Pz", demo: dict | None = None) -> dict:
    """Compute real cohort and per-subject KPI metrics directly from demo artifacts."""
    root = Path(directory).resolve()
    demo = demo if demo is not None else read_demo(root)
    is_kde = branch == "kde" and "kde" in demo
    rel = demo["kde"]["erp"] if is_kde else demo["erp"]
    with np.load(demo_path(root, rel), allow_pickle=False) as archive:
        times_ms = archive["times_s"] * 1000.0
        channels = list(map(str, archive["channels"]))
        waves = archive["waves_uv"]
    pick = channel if channel in channels else ("Pz" if "Pz" in channels else channels[0])
    individual, mean, sem = subject_equal(waves[:, :, channels.index(pick)])
    mask = (times_ms >= 300.0) & (times_ms <= 600.0)
    members_rows = []
    for idx, member in enumerate(demo["members"]):
        tgt = member.get("conditions", {}).get("Target", {})
        nontgt = member.get("conditions", {}).get("NonTarget", {})
        members_rows.append({
            "subject_id": member["subject_id"],
            "job_id": member["job_id"],
            "physical_trials": int(member.get("physical_trials", 0)),
            "target_kept": int(tgt.get("initial_kept", 0)),
            "nontarget_kept": int(nontgt.get("initial_kept", 0)),
            "diff_300_600_uv": float(individual[idx, 2, mask].mean()),
            "target_300_600_uv": float(individual[idx, 0, mask].mean()),
            "nontarget_300_600_uv": float(individual[idx, 1, mask].mean()),
            "ica_suggestions": len(member.get("ica_suggestions") or []),
            "review_status": member.get("review_status", "demonstration_policy_no_human_signoff"),
        })
    return {
        "tier": demo_tier(root),
        "branch": "kde" if is_kde else "mean",
        "channel": pick,
        "channels": channels,
        "n_channels": len(channels),
        "n_timepoints": int(len(times_ms)),
        "time_range_ms": (float(times_ms[0]), float(times_ms[-1])),
        "sfreq": float(demo["members"][0].get("input", {}).get("sfreq", 256.0)),
        "total_trials": sum(r["physical_trials"] for r in members_rows),
        "target_kept": sum(r["target_kept"] for r in members_rows),
        "nontarget_kept": sum(r["nontarget_kept"] for r in members_rows),
        "group_diff_uv": float(mean[2, mask].mean()),
        "group_target_uv": float(mean[0, mask].mean()),
        "group_nontarget_uv": float(mean[1, mask].mean()),
        "members": members_rows,
        "has_kde": "kde" in demo,
    }


def _app_data_root() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "EEG-Harness" / "resources"
        return Path.home() / "AppData" / "Local" / "EEG-Harness" / "resources"
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "eeg-harness" / "resources"


def default_local_demo_dir() -> Path:
    return _app_data_root() / "erp-core-p3"


def _registry_path() -> Path:
    return _app_data_root() / "demo_registry.json"


def linked_demo_source(record, candidate=None):
    """Resolve a relocated input locally, verifying the SET and its FDT together."""
    fingerprints = record.get("fingerprints", {})
    names = [n for n in fingerprints if n.lower().endswith('.set')]
    if len(names) != 1 or any(Path(n).name != n for n in fingerprints):
        return None
    key = fingerprints[names[0]]
    links = _app_data_root() / "source-links" / (object_hash(key) + ".json")
    if candidate is None:
        original = str(record.get('path', ''))
        if original and not original.startswith('external:') and Path(original).is_file():
            candidate = original
        elif links.is_file():
            candidate = _read_json(links).get('path')
        if not candidate:
            return None
        save = False
    else:
        save = True
    path = Path(candidate).resolve()
    if path.name.casefold() != names[0].casefold():
        return None
    for name, expected in fingerprints.items():
        part = path.with_name(name)
        if not part.is_file():
            return None
        stat = part.stat()
        if _source_digest(part, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != expected:
            return None
    if save:
        links.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(links, {"path": str(path)})
    return path


@lru_cache(maxsize=64)
def _source_digest(path, size, mtime_ns, ctime_ns):
    return sha256_file(path)


def register_local_demo(directory) -> Path:
    root = Path(directory).resolve()
    read_demo(root)
    reg = _registry_path()
    reg.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(reg, {"erp_core_p3": str(root)})
    return root


def registered_demo_dir() -> Path | None:
    reg = _registry_path()
    candidates = []
    try:
        registered = reg.is_file()
    except OSError:
        registered = False
    if registered:
        try:
            payload = json.loads(reg.read_text(encoding="utf-8"))
            if path := payload.get("erp_core_p3"):
                candidates.append(Path(path))
        except (OSError, json.JSONDecodeError):
            pass
    candidates.append(default_local_demo_dir())
    for candidate in candidates:
        if (candidate / DEMO_FILE).is_file():
            try:
                read_demo(candidate)
                return candidate.resolve()
            except (OSError, ValueError, KeyError):
                continue
    return None


def packaged_demo_dir() -> Path | None:
    try:
        candidate = Path(str(package_files("eeg_harness.resources") / PKG_RESOURCE_DIR))
        if (candidate / DEMO_FILE).is_file():
            read_demo(candidate)
            return candidate.resolve()
    except (OSError, ValueError, KeyError, ModuleNotFoundError):
        pass
    return None


def discover_golden_demo(preferred=None, *, local_store_root=None) -> tuple[Path, dict, str] | tuple[None, None, str]:
    """Locate the ready-to-view ERP CORE P3 demo without requiring QSettings or network."""
    env_dir = os.environ.get(ENV_DEMO_DIR, "").strip()
    if env_dir:
        candidate = Path(env_dir)
        if (candidate / DEMO_FILE).is_file():
            demo = read_demo(candidate)
            return candidate.resolve(), demo, demo_tier(candidate)
    if preferred:
        candidate = Path(preferred)
        if (candidate / DEMO_FILE).is_file():
            try:
                return candidate.resolve(), read_demo(candidate), demo_tier(candidate)
            except (OSError, ValueError, KeyError):
                pass
    force_tier = os.environ.get(ENV_DEMO_TIER, "").strip().lower()
    if force_tier != "packaged":
        if local_store_root:
            candidate = Path(local_store_root)
            if (candidate / DEMO_FILE).is_file():
                try:
                    return candidate.resolve(), read_demo(candidate), demo_tier(candidate)
                except (OSError, ValueError, KeyError):
                    pass
        if registered := registered_demo_dir():
            return registered, read_demo(registered), demo_tier(registered)
    if packaged := packaged_demo_dir():
        return packaged, read_demo(packaged), demo_tier(packaged)
    return None, None, "missing"


def sanitize_demo_tree(source, destination) -> Path:
    """Copy a local demo directory while stripping user/machine-specific paths."""
    src = Path(source).resolve()
    dst = Path(destination).resolve()
    read_demo(src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for file in dst.rglob("*"):
        if not file.is_file():
            continue
        if file.suffix == ".json":
            data = json.loads(file.read_text(encoding="utf-8-sig"))
            cleaned = _sanitize_value(data)
            changed = cleaned != data
            if file.name == DEMO_FILE:
                changed = True
                cleaned["resource_tier"] = "full_local"
                for m in cleaned.get("members", []):
                    inp = m.get("input", {})
                    inp["external_source"] = True
                    inp["redistributed"] = False
                if isinstance(cleaned.get("original_example"), dict):
                    cleaned["original_example"]["external_source"] = True
                    cleaned["original_example"]["redistributed"] = False
            if changed:
                atomic_write_json(file, cleaned)
        elif file.suffix == ".jsonl":
            lines = []
            for raw_line in file.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    lines.append(json.dumps(_sanitize_value(json.loads(raw_line)), ensure_ascii=False))
                except json.JSONDecodeError:
                    lines.append(_PATH_RE.sub(lambda m: f"external://erp-core-p3/{m.group(2)}", raw_line))
            file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    coords = extract_sensor_coords(src)
    if coords:
        atomic_write_json(dst / COORDS_FILE, coords)
    return dst


def build_packaged_demo(source, destination) -> Path:
    """Emit the lightweight derived-summary package resource without raw EEG recordings."""
    src = Path(source).resolve()
    dst = Path(destination).resolve()
    demo = read_demo(src)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for rel in (demo["erp"], Path(demo["erp"]).with_suffix(".csv").name):
        shutil.copy2(demo_path(src, rel), dst / Path(rel).name)
    if kde := demo.get("kde"):
        for rel in (kde["erp"], Path(kde["erp"]).with_suffix(".csv").name, kde["comparison"]):
            shutil.copy2(demo_path(src, rel), dst / Path(rel).name)
    coords = extract_sensor_coords(src)
    if coords:
        atomic_write_json(dst / COORDS_FILE, coords)
    cleaned = _sanitize_value(json.loads((src / DEMO_FILE).read_text(encoding="utf-8-sig")))
    cleaned["resource_tier"] = "derived_only"
    cleaned.pop("dl", None)
    for m in cleaned.get("members", []):
        m.pop("trial_evidence", None)
        m.pop("features", None)
        inp = m.get("input", {})
        inp["external_source"] = True
        inp["redistributed"] = False
    if isinstance(cleaned.get("original_example"), dict):
        cleaned["original_example"]["external_source"] = True
        cleaned["original_example"]["redistributed"] = False
    atomic_write_json(dst / DEMO_FILE, cleaned)
    (dst / "NOTICE.txt").write_text(
        "ERP CORE P3 Derived Demonstration Summary Bundle\n"
        "Source Dataset: Kappenman et al. (2021), ERP CORE, NeuroImage 225, 117465 (doi:10.1016/j.neuroimage.2020.117465)\n"
        "Dataset License: Creative Commons Attribution 4.0 International (CC BY 4.0)\n\n"
        "These precomputed derived ERP group/member waveform matrices, aggregate condition counts,\n"
        "KDE sensitivity metrics, and standard 2D EEG channel coordinates are packaged for immediate\n"
        "offline exploration. No continuous or single-trial raw human EEG recordings (.set/.fdt/.fif)\n"
        "are redistributed in this package. Re-running from source requires pointing the application to\n"
        "a local copy of the CC BY 4.0 pre-ICA EEGLAB ERP CORE P3 source recordings.\n",
        encoding="utf-8",
    )
    return dst


def install_local_demo(source, destination=None) -> Path:
    dest = Path(destination).resolve() if destination else default_local_demo_dir().resolve()
    demo = read_demo(source)
    sanitize_demo_tree(source, dest)
    for member in demo['members']:
        record = member['input']
        if not record.get('external_source'):
            linked_demo_source(record, record['path'])
    return register_local_demo(dest)


def clone_golden_member_to_personal_job(
    golden_store: JobStore,
    golden_job_id: str,
    workspace: WorkspaceService,
    session_id: str,
    *,
    subject_id: str = "",
    reason: str = "",
) -> dict:
    """Fork a read-only Golden demonstration member into an isolated editable user job."""
    from ..core.objects import new_id, now_iso

    src_dir = golden_store.job_dir(golden_job_id)
    if not src_dir.is_dir():
        raise ValueError(tr("示范成员执行目录不存在，请先挂载本地完整示范包"))
    new_job_id = new_id("JOB")
    dst_dir = workspace.store.job_dir(new_job_id)
    shutil.copytree(src_dir, dst_dir)

    plan = workspace.store.load_plan(new_job_id)
    plan.job_id = new_job_id
    plan.raw_request = reason or tr("个人分析副本 · ERP CORE P3 · {subj}", subj=subject_id or golden_job_id)
    plan.parsed = {
        **(plan.parsed or {}),
        "forked_from_golden": golden_job_id,
        "golden_subject": subject_id,
        "parent_ref": {
            "schema_version": 1,
            "source_kind": "golden",
            "store_id": "golden",
            "store_root": str(golden_store.root.resolve()),
            "job_id": golden_job_id,
            "subject_id": subject_id,
        },
    }
    plan.created_at = now_iso()
    atomic_write_json(dst_dir / "plan.json", plan.to_dict())

    job = workspace.store.load_job(new_job_id)
    job["job_id"] = new_job_id
    job.pop("delivery", None)
    # Never inherit any implicit completion/sign-off status on a user-editable personal copy
    if job.get("state") == "completed":
        job["state"] = "awaiting_review"
    workspace.store.save_job(job)
    man = workspace.store.load_manifest(new_job_id)
    man.job_id = new_job_id
    workspace.store.save_manifest(man)
    (dst_dir / "review" / "report_final.json").unlink(missing_ok=True)
    bundle_file = dst_dir / "work" / "report_bundle.json"
    if bundle_file.is_file():
        try:
            bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
            bundle.pop("signature", None)
            atomic_write_json(bundle_file, bundle)
        except (OSError, json.JSONDecodeError):
            pass
    run_meta = {
        "job_id": new_job_id,
        "request": plan.raw_request,
        "input_root": plan.input_root,
        "forked_from_golden": golden_job_id,
        "subject_id": subject_id,
        "created_at": now_iso(),
    }
    workspace.sessions.link_run(session_id, run_meta)
    return {"job_id": new_job_id, "session_id": session_id, "subject_id": subject_id}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    build_p = sub.add_parser("build")
    build_p.add_argument("source", type=Path)
    build_p.add_argument("destination", type=Path)
    build_p.add_argument("--original", type=Path)
    inst_p = sub.add_parser("install")
    inst_p.add_argument("source", type=Path)
    inst_p.add_argument("--destination", type=Path)
    pkg_p = sub.add_parser("package")
    pkg_p.add_argument("source", type=Path)
    pkg_p.add_argument("destination", type=Path)
    if len(__import__("sys").argv) >= 3 and __import__("sys").argv[1] not in {"build", "install", "package", "-h", "--help"}:
        parser_legacy = argparse.ArgumentParser(description=__doc__)
        parser_legacy.add_argument("source", type=Path)
        parser_legacy.add_argument("destination", type=Path)
        parser_legacy.add_argument("--original", type=Path)
        args = parser_legacy.parse_args()
        build_demo(args.source, args.destination, original=args.original)
        build_features(args.destination)
        derive_kde(args.destination)
        print(json.dumps(verify_demo(args.destination), ensure_ascii=False))
        return
    args = parser.parse_args()
    if args.cmd == "install":
        dest = install_local_demo(args.source, args.destination)
        print(json.dumps(verify_demo(dest), ensure_ascii=False))
    elif args.cmd == "package":
        dest = build_packaged_demo(args.source, args.destination)
        print(json.dumps(verify_demo(dest), ensure_ascii=False))
    elif args.cmd == "build":
        build_demo(args.source, args.destination, original=args.original)
        build_features(args.destination)
        derive_kde(args.destination)
        print(json.dumps(verify_demo(args.destination), ensure_ascii=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
