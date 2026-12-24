# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Pinned public-record regression. Run: python -m benchmarks.verify_public --cache DIR --output FILE"""

import argparse, csv, json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import numpy as np
import mne
from eeg_harness.core.objects import Artifact, Plan, ReviewDecision, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.control.context import inspect_context
from eeg_harness.control.policy import ERP, decide
from eeg_harness.control.dispatcher import submit_action, task_status, confirm_version
from eeg_harness.measures.base import FeatureResult
from .reference_stage4 import difference

FILES = {
    "S001R04.edf": (
        "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf",
        "3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d",
    ),
    "S001R06.edf": (
        "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R06.edf",
        "5369364f2c4e81ca141679d6dd2ba6ece61c7eb53d7fae31241b308876e1b6b3",
    ),
    "sub-001_task-P300_run-1_eeg.set": (
        "https://s3.amazonaws.com/openneuro.org/ds003061/sub-001/eeg/sub-001_task-P300_run-1_eeg.set",
        "e07138cd7f7509fe40655691f61df29324f89d40141dae701407fc6cbca8646c",
    ),
    "events.tsv": (
        "https://raw.githubusercontent.com/OpenNeuroDatasets/ds003061/1.1.0/sub-001/eeg/sub-001_task-P300_run-1_events.tsv",
        "1851175f4a5f11c604708510ec2843ed57e9d70cdf2147fda5451878fc9b3131",
    ),
}
DATASETS = {
    "eegmmidb": {
        "license": "ODC-By 1.0",
        "references": ["Schalk et al. (2004)", "Goldberger et al. (2000)"],
        "version": "1.0.0",
    },
    "ds003061": {
        "license": "CC0 1.0",
        "references": ["Delorme (2020/2023)"],
        "version": "1.1.0",
    },
}


def source_hashes(root):
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in root.rglob("*") if p.is_file()}


def check_bids_events(raw, events_path):
    with events_path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != len(raw.annotations):
        raise ValueError("BIDS event count differs from source annotations")
    for row, onset, label in zip(rows, raw.annotations.onset, raw.annotations.description):
        sample = int(round(float(onset) * raw.info["sfreq"]))
        if row["value"] != label or int(row["sample"]) != sample:
            raise ValueError("BIDS event label or sample differs from source annotations")
    return len(rows)


RUN_MAP = {
    "S001R04.edf": {"T1": "left", "T2": "right"},
    "S001R06.edf": {"T1": "both_fists", "T2": "both_feet"},
}


def install(store, jid, ep, aid="ART-v3", parents=None):
    d = store.job_dir(jid) / "work"
    d.mkdir(exist_ok=True)
    p = d / (aid + "-epo.fif")
    ep.save(p, fmt="double", verbose=False)
    a = Artifact(aid, "epochs", p.name, sha256_file(p), parents=parents or [])
    m = store.load_manifest(jid)
    m.add(a)
    store.save_manifest(m)
    store.activate(jid, "epochs", a)


def mapped(store, jid, mapping):
    dec = dict(source="annotations", conditions=mapping, rename={}, drop=[])
    # Simulated human decision solely inside an isolated benchmark JobStore.
    store.save_config(jid, {"confirmed_intake": dec})
    r = ReviewDecision("REV-benchmark", jid, "review_intake")
    r.decide("modify", "user", applied=dec)
    store.save_review(r)


def wait(store, jid, tid):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        r = task_status(store, jid, tid, True)
        if r["state"] not in ("queued", "running"):
            return r
        sleep(0.04)
    raise RuntimeError("task timeout")


def run(cache, download=False):
    import urllib.request

    cache.mkdir(exist_ok=True, parents=True)
    for name, (url, h) in FILES.items():
        path = cache / name
        if not path.exists() and download:
            urllib.request.urlretrieve(url, path)
        if sha256_file(path) != h:
            raise ValueError("Public file hash mismatch: " + name)
    before = source_hashes(cache)
    matched_events = None
    numeric = []
    gates = []
    for record in [*RUN_MAP, "sub-001_task-P300_run-1_eeg.set"]:
        if record in RUN_MAP:
            raw = mne.io.read_raw_edf(cache / record, preload=True, verbose=False)
            lookup = RUN_MAP[record]
            keys = list(lookup)
            indices = raw.time_as_index(raw.annotations.onset, use_rounding=True)
            pairs = [
                (s, lookup[k])
                for s, k in zip(indices, raw.annotations.description)
                if k in lookup
            ]
            ch = next(n for n in raw.ch_names if n.rstrip(".").upper() == "C3")
            ordered = list(lookup.values())
        else:
            raw = mne.io.read_raw_eeglab(cache / record, verbose=False)
            matched_events = check_bids_events(raw, cache / "events.tsv")
            lookup = {
                "oddball": "target",
                "oddball_with_reponse": "target",
                "standard": "standard",
            }
            with (cache / "events.tsv").open(encoding="utf8") as f:
                pairs = [
                    (int(r["sample"]), lookup[r["value"]])
                    for r in csv.DictReader(f, delimiter="\t")
                    if r["value"] in lookup
                ]
            ch = "Pz"
            ordered = ["target", "standard"]
        raw.pick([ch])
        s, labs = map(list, zip(*pairs))
        win = [300, 500]
        v, ref = difference(raw, ch, s, labs, ordered, -0.2, 0.6, win)
        es = np.c_[s, np.zeros(len(s), int), [ordered.index(n) + 1 for n in labs]]
        ep = mne.Epochs(
            raw,
            es,
            {n: i + 1 for i, n in enumerate(ordered)},
            tmin=-0.2,
            tmax=0.6,
            baseline=(None, 0),
            preload=True,
            verbose=False,
        )
        with TemporaryDirectory() as d:
            store = JobStore(d)
            jid = "JOB-public"
            store.create_job(Plan(jid, "benchmark", "test", []))
            install(store, jid, ep, parents=[FILES[record][1]])
            ctx = inspect_context(store, job_id=jid)
            blocked = decide(ctx, ERP, {})
            gates.append(
                {
                    "record": record,
                    "gate": "unconfirmed_mapping",
                    "passed": "confirmed_event_mapping" in blocked.get("missing", []),
                }
            )
            mapped(
                store,
                jid,
                {n: [k for k, vv in lookup.items() if vv == n] for n in ordered},
            )
            confirm_version(store, jid, inspect_context(store, job_id=jid)["refs"])
            ctx = inspect_context(store, job_id=jid)
            tokens = {n: k for k, n in ctx["conditions"].items()}
            p = dict(
                conditions=[tokens[n] for n in ordered],
                channel=next(iter(ctx["channels"])),
                window_ms=win,
            )
            task = submit_action(store, jid, ERP, p, ctx["refs"], "benchmark")
            r = wait(store, jid, task["task_id"])
            if r["state"] != "completed":
                raise ValueError(str(r))
            actual = FeatureResult.load(
                store.job_dir(jid) / "control/results", r["result_id"]
            ).tensor.values
            err = float(np.max(abs(actual - v)))
            ok = bool(
                np.allclose(actual, v, rtol=2e-6, atol=1e-5)
                and abs(ref - r["mean_difference_uv"]) < 1e-8
            )
            numeric.append(
                dict(
                    record=record,
                    ordered=ordered,
                    channel=ch,
                    trial_counts=r["n_trials"],
                    sample_count=len(v),
                    reference_uv=ref,
                    actual_uv=r["mean_difference_uv"],
                    max_wave_error_uv=err,
                    passed=ok,
                )
            )
            gates.append(
                {
                    "record": record,
                    "gate": "confirmed_run_mapping",
                    "passed": r["state"] == "completed",
                }
            )
    if source_hashes(cache) != before:
        raise ValueError("Source cache files changed during verification")
    return {
        "datasets": DATASETS,
        "bids_events_matched": matched_events,
        "source_hashes_unchanged": True,
        "versions": {"eegmmidb": "1.0.0", "ds003061": "1.1.0"},
        "inputs": FILES,
        "gate_pass_rate": sum(r["passed"] for r in gates) / len(gates),
        "gates": gates,
        "numeric_tolerance": {
            "wave_rtol": 2e-6,
            "wave_atol_uv": 1e-5,
            "scalar_atol_uv": 1e-8,
        },
        "numeric": numeric,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    report = run(args.cache, args.download)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    raise SystemExit(
        0
        if report["gate_pass_rate"] == 1 and all(r["passed"] for r in report["numeric"])
        else 1
    )
