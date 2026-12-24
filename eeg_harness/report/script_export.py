# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Export a standalone MNE script for the approved downstream preprocessing."""
from pathlib import Path
from pprint import pformat
from zipfile import ZipFile, ZIP_DEFLATED

from ..core.objects import sha256_file
from ..i18n import tr
from .facts import build_execution_facts


_SCRIPT = r'''#!/usr/bin/env python
"""Rebuild reviewed EEG epochs with MNE-Python."""
import argparse
import hashlib
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# REVIEWED_PARAMETERS


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare_source(path):
    from tempfile import TemporaryDirectory

    steps = SOURCE_PLAN
    if not path or digest(path) != steps["sha256"]:
        raise SystemExit("Provide the original verified recording with --source")
    for name, sha256 in steps["companions"].items():
        if digest(path.with_suffix(name)) != sha256:
            raise SystemExit("Input sidecar checksum mismatch")
    reader = getattr(mne.io, steps["reader"])
    try:
        raw = reader(path, preload=True, verbose="ERROR")
    except TypeError as exc:
        if steps["reader"] != "read_raw_eeglab" or "buffer is too small for requested array" not in str(exc):
            raise
        with path.open("rb") as stream:
            codec = {b"IM": "utf-16-le", b"MI": "utf-16-be"}.get(stream.read(128)[126:128])
        if not codec:
            raise
        raw = reader(path, preload=True, verbose="ERROR", uint16_codec=codec)
    raw.drop_channels(steps["drop"])
    raw.rename_channels(steps["rename"])
    types = {name: kind for name, kind in zip(raw.ch_names, raw.get_channel_types())}
    raw.set_channel_types({name: kind for name, kind in steps["channel_types"].items() if types.get(name) != kind},
                          on_unit_change="ignore", verbose="ERROR")
    raw.info["bads"] = steps["bads"]
    if steps["montage"]:
        montage = mne.channels.make_dig_montage(coord_frame="head", **steps["montage"])
        raw.set_montage(montage, on_missing="ignore")
    if steps["annotations"]:
        raw.set_annotations(mne.Annotations(*zip(*steps["annotations"])))
    if steps["filter"].get("l_freq") or steps["filter"].get("h_freq"):
        raw.filter(steps["filter"].get("l_freq"), steps["filter"].get("h_freq"), verbose="ERROR")
    if steps["notch"]:
        raw.notch_filter(steps["notch"], verbose="ERROR")
    raw.pick(steps["channel_order"])
    if steps["interpolate"]:
        raw.interpolate_bads(reset_bads=False, verbose="ERROR")
    if steps["reference"]:
        raw.set_eeg_reference(steps["reference"], verbose="ERROR")
    if steps["resample"]:
        raw.resample(steps["resample"], verbose="ERROR")
    # Match the FIF rounding used between the reviewed preprocessing and ICA.
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "prepared-raw.fif"
        raw.save(checkpoint, verbose="ERROR")
        return mne.io.read_raw_fif(checkpoint, preload=True, verbose="ERROR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Original verified recording")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    if SOURCE_PLAN:
        raw = prepare_source(args.source)
    else:
        source = folder / "checkpoint-raw.fif"
        if digest(source) != CHECKPOINT_HASH:
            raise SystemExit("Checkpoint checksum mismatch")
        raw = mne.io.read_raw_fif(source, preload=True, verbose="ERROR")
    if ICA_EXCLUDE:
        fit_path = folder / "checkpoint-ica.fif"
        if digest(fit_path) != FIT_HASH:
            raise SystemExit("ICA checksum mismatch")
        fit = mne.preprocessing.read_ica(fit_path, verbose="ERROR")
        fit.apply(raw, exclude=ICA_EXCLUDE)
    if POST_REFERENCE:
        raw.set_eeg_reference(POST_REFERENCE, verbose="ERROR")
    if EPOCH_FILTER.get("l_freq") or EPOCH_FILTER.get("h_freq"):
        raw.filter(EPOCH_FILTER.get("l_freq"), EPOCH_FILTER.get("h_freq"), verbose="ERROR")
    if EPOCH_FILTER.get("notch"):
        raw.notch_filter(EPOCH_FILTER["notch"], verbose="ERROR")
    epochs = mne.Epochs(raw, np.asarray(RETAINED_EVENTS), EVENT_ID, tmin=TMIN, tmax=TMAX,
                        baseline=BASELINE, preload=True, picks=CHANNELS,
                        reject_by_annotation=False, verbose="ERROR")
    if len(epochs) != len(RETAINED_EVENTS):
        raise SystemExit("Retained epoch count changed")
    epochs.info["bads"] = BAD_CHANNELS
    if METADATA_JSON:
        from io import StringIO
        epochs.metadata = pd.read_json(StringIO(METADATA_JSON), orient="split", dtype=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(args.output, overwrite=False, fmt="double", verbose="ERROR")


if __name__ == "__main__":
    main()
'''


def _source_recipe(store, job_id, checkpoint, pre, config):
    from math import isfinite
    from ..io.companions import signal_companions

    records = (store.load_input_manifest(job_id) or {}).get("records", [])
    intake = config.get("confirmed_intake")
    if len(records) != 1 or not intake:
        return None, None
    reader = {".fif": "read_raw_fif", ".edf": "read_raw_edf", ".bdf": "read_raw_bdf",
              ".set": "read_raw_eeglab", ".vhdr": "read_raw_brainvision", ".cnt": "read_raw_cnt"}
    source = Path(records[0]["path"])
    if source.suffix.lower() not in reader or not source.is_file():
        return None, None
    companions = signal_companions(source)
    if any(path.parent != source.parent or path.stem != source.stem for path in companions):
        return None, None
    montage = checkpoint.get_montage()
    locations = None
    if montage:
        positions = montage.get_positions()
        locations = {key: None if positions[key] is None else positions[key].tolist() for key in ("nasion", "lpa", "rpa")}
        locations["ch_pos"] = {key: xyz.tolist() for key, xyz in positions["ch_pos"].items()
                               if all(isfinite(v) for v in xyz)}
    if pre.meta.get("reference_applied") == "REST":
        return None, None
    note = [(float(onset - checkpoint.first_time), float(duration), str(label))
            for onset, duration, label in zip(checkpoint.annotations.onset, checkpoint.annotations.duration,
                                             checkpoint.annotations.description)]
    recipe = dict(sha256=records[0]["sha256"], reader=reader[source.suffix.lower()],
                  companions={path.suffix: sha256_file(path) for path in companions},
                  drop=intake["drop"], rename=intake["rename"], channel_order=checkpoint.ch_names,
                  channel_types=dict(zip(checkpoint.ch_names, checkpoint.get_channel_types())),
                  bads=checkpoint.info["bads"], annotations=note, montage=locations,
                  filter=pre.meta.get("executed_filter") or {}, notch=config.get("notch"),
                  reference=pre.meta.get("reference_applied"), resample=pre.meta.get("resampled_to"),
                  interpolate=bool(config.get("record_interpolate")))
    return recipe, source


def export_preprocessing(store, job_id, output):
    """Write an inspectable, source-independent snapshot of the reviewed branch."""
    import mne
    import numpy as np

    from ..pipeline.reuse import reviewed_epoch_source

    # Statistics-only forks have no independent ICA checkpoint or trial decision.
    # Resolve the reviewed source only for byte-identical copies of its active epochs.
    selected = store.load_manifest(job_id).get(store.active_id(job_id, "epochs"))
    if selected and selected.step == "reuse_reviewed_epochs":
        source = reviewed_epoch_source(store, job_id)
        if not source or any(r.decision not in {"accept", "modify"} for r in store.load_reviews(job_id)
                             if r.gate in {"review_intake", "review_ica", "review_epochs"}):
            raise ValueError(tr("导出脚本前须确认入场、ICA 和试次复核"))
        job_id = source[0]

    reviews = {r.gate: r for r in store.load_reviews(job_id)}
    plan = store.load_plan(job_id)
    job = store.load_job(job_id)
    plan_gates = {s.gate for s in plan.steps if s.gate} | set(plan.requires_review or [])
    guided = bool((plan.parsed or {}).get("guided")) or bool({"review_intake", "review_epochs"} & plan_gates)
    if guided:
        required_gates = ("review_intake", "review_ica", "review_epochs")
    else:
        # Standard semi_auto 10-step runs pause at review_ica and stats_decisions rather than
        # review_intake / review_epochs. Once review_ica is approved and the job reaches completed
        # (or stats_decisions is approved) with no pending/rejected intake/epoch gate, allow export.
        required_gates = tuple(
            g for g in ("review_intake", "review_ica", "review_epochs")
            if g == "review_ica" or g in plan_gates or g in reviews
        )
        completed_or_signed = (
            job.get("state") == "completed"
            or (reviews.get("stats_decisions") and reviews["stats_decisions"].decision in {"accept", "modify"})
            or (reviews.get("review_epochs") and reviews["review_epochs"].decision in {"accept", "modify"})
        )
        if not completed_or_signed:
            required_gates = ("review_intake", "review_ica", "review_epochs")
    config = store.load_config(job_id) or {}
    manifest = store.load_manifest(job_id)
    raw = manifest.get(store.active_id(job_id, "raw"))
    inherited = raw.meta if raw and raw.step == "reuse_clean_raw" else {}
    auto_intake = ("review_intake" not in plan_gates and config.get("auto_confirm_intake_from_user")
                   and config.get("confirmed_intake"))
    for gate in required_gates:
        if gate in reviews:
            decision = reviews[gate].decision
        elif gate == "review_intake" and auto_intake:
            continue
        else:
            decision = (inherited.get(gate) or {}).get("decision")
        if decision not in {"accept", "modify"}:
            raise ValueError(tr("导出脚本前须确认入场、ICA 和试次复核"))
    pre = next((a for a in reversed(manifest.artifacts) if a.step == "preprocess" and a.kind == "raw"
                and not a.meta.get("superseded")), None)
    fit = manifest.get(store.active_id(job_id, "ica_fit"))
    ep = manifest.get(store.active_id(job_id, "epochs"))
    if inherited:
        if (raw.sha256 != inherited.get("source_sha256") or not plan.parsed.get("forked_from")
                or inherited.get("derived_from") != plan.parsed["forked_from"]):
            raise ValueError(tr("导出脚本所需产物的指纹不符"))
        pre = raw
    if not pre or not ep or (not inherited and not fit):
        raise ValueError(tr("此执行缺少可核验的 ICA 前检查点或已复核分段"))
    folder = store.job_dir(job_id) / "work"
    required = (pre, ep) if inherited else (pre, fit, ep)
    if any(sha256_file(folder / item.path) != item.sha256 for item in required):
        raise ValueError(tr("导出脚本所需产物的指纹不符"))
    with mne.io.read_raw_fif(folder / pre.path, preload=False, verbose="ERROR") as checkpoint:
        if len(checkpoint.filenames) != 1:
            raise ValueError(tr("脚本导出暂仅支持单文件检查点"))
        recipe, original = (None, None) if inherited else _source_recipe(store, job_id, checkpoint, pre, config)
    epochs = mne.read_epochs(folder / ep.path, preload=True, verbose="ERROR")
    facts = build_execution_facts(store, job_id)
    removed = [] if inherited else facts["ica"]["removed_indices"]
    if not isinstance(removed, list) or len(np.unique(epochs.events[:, 0])) != len(epochs):
        raise ValueError(tr("此执行的分段无法用独立脚本还原"))
    epoch_config = config.get("epoch") or {}
    constants = dict(CHECKPOINT_HASH=pre.sha256, FIT_HASH=fit.sha256 if fit else None,
                     ICA_EXCLUDE=removed, POST_REFERENCE=facts["preprocess"]["reference"] if not inherited and config.get("reference_stage") == "post_ica" else None,
                     EPOCH_FILTER=epoch_config.get("filter") or config.get("epoch_filter") or {},
                     RETAINED_EVENTS=epochs.events.tolist(), EVENT_ID=epochs.event_id,
                     TMIN=epochs.tmin, TMAX=epochs.tmax, BASELINE=epochs.baseline,
                     CHANNELS=epochs.ch_names, BAD_CHANNELS=epochs.info["bads"],
                     METADATA_JSON=epochs.metadata.to_json(orient="split", force_ascii=False) if epochs.metadata is not None else "",
                     EVENT_MAPPING=(config.get("confirmed_intake") or {}).get("conditions", {}),
                     PAIRING_RULES=(config.get("confirmed_intake") or {}).get("rules", []),
                     REJECTED_EPOCHS=[i for i, reason in enumerate(epochs.drop_log) if reason and reason != ("IGNORED",)])
    # Verify numerical parity with the approved artifact before publishing a pack.
    from tempfile import TemporaryDirectory
    import subprocess
    import sys
    def write_script(stage, plan):
        data = {**constants, "SOURCE_PLAN": plan}
        declarations = "\n".join(f"{key} = {pformat(value, sort_dicts=True)}" for key, value in data.items())
        script = _SCRIPT.replace("# REVIEWED_PARAMETERS", declarations, 1)
        (stage / "eegh.py").write_text(script, encoding="utf-8")
        return script

    def verify(stage, source=None):
        rebuilt = stage / "rebuilt-epo.fif"
        rebuilt.unlink(missing_ok=True)
        args = [sys.executable, str(stage / "eegh.py"), str(rebuilt)]
        if source:
            args += ["--source", str(source)]
        try:
            subprocess.run(args, check=True, capture_output=True, timeout=180)
            replay = mne.read_epochs(rebuilt, preload=True, verbose="ERROR")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
            return False
        return (replay.ch_names == epochs.ch_names and np.array_equal(replay.events, epochs.events)
                and np.allclose(replay.get_data(), epochs.get_data(), atol=1e-11, rtol=1e-5))

    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        from shutil import copyfile
        if removed:
            copyfile(folder / fit.path, stage / "checkpoint-ica.fif")
        script = write_script(stage, recipe)
        from_original = bool(recipe and verify(stage, original))
        if not from_original:
            copyfile(folder / pre.path, stage / "checkpoint-raw.fif")
            script = write_script(stage, None)
            if not verify(stage):
                raise ValueError(tr("独立脚本重跑与复核分段不一致，未导出"))
        entry = ("Load the reviewed original recording, verify SHA-256 and repeat approved preprocessing."
                 if from_original else "Load the reviewed pre-ICA checkpoint and verify SHA-256.")
        run = "python eegh.py reviewed-epo.fif" + (" --source original_recording" if from_original else "")
        ica_step = "Apply the reviewed ICA exclusions and reference stage."
        if inherited:
            entry = "Load the reviewed clean EEG checkpoint and verify SHA-256."
            ica_step = "Use its existing ICA and reference decisions. Both are already applied."
        steps = ["# EEG preprocessing", "", f"1. {entry}",
                 f"2. {ica_step}",
                 "3. Apply the configured continuous epoch filters.",
                 "4. Rebuild retained events, baseline and epoch metadata.", "",
                 f"Run `{run}` after extracting locally."]
        if not from_original:
            steps += ["", "The continuous EEG checkpoint is included. Keep this archive local unless authorised to share it."]
        from ..core.store import atomic_output
        with atomic_output(output) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as archive:
            archive.writestr("eegh.py", script)
            archive.writestr("steps.md", "\n".join(steps) + "\n")
            if not from_original:
                archive.write(stage / "checkpoint-raw.fif", "checkpoint-raw.fif")
            if removed:
                archive.write(stage / "checkpoint-ica.fif", "checkpoint-ica.fif")
    return Path(output)
