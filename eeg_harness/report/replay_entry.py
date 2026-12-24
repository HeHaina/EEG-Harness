# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Standalone entry point shipped alongside the frozen copy of eeg_harness."""

from eeg_harness.i18n import tr


def result_fingerprints(work):
    """Compare scientific arrays and numeric table cells without FIF timestamps or job IDs."""
    import csv, hashlib, json
    import mne
    import numpy as np

    result = {}
    manifest=work.parent/"artifacts.json"
    versioned=[work/a["path"] for a in json.loads(manifest.read_bytes())["artifacts"]
               if a["kind"]=="evoked" and not a.get("meta",{}).get("superseded")
               and a["path"].replace(chr(92),"/").startswith("versions/")] if manifest.is_file() else []
    for path in sorted([*work.glob("evoked*.fif"),*versioned]):
        evokeds = mne.read_evokeds(path, verbose=False)
        digest = hashlib.sha256()
        for ev in evokeds:
            digest.update(
                json.dumps([ev.ch_names, ev.comment, ev.nave], default=int).encode()
            )
            digest.update(np.asarray(ev.times, dtype="<f8").tobytes())
            digest.update(np.asarray(ev.data, dtype="<f8").tobytes())
        key=path.name if path.parent==work else "evoked:"+evokeds[0].comment
        if key in result:raise ValueError(tr("存在多个同条件 Evoked，不能唯一核验结果"))
        result[key] = digest.hexdigest()
    table = work / "metrics.csv"
    if table.exists():
        with table.open(encoding="utf-8-sig", newline="") as stream:
            data = sorted(
                (r["condition"], r["channel"], r["window"], float(r["value"]).hex())
                for r in csv.DictReader(stream)
            )
        result[table.name] = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    for manifest in sorted((work / "features").glob("*/manifest.json")):
        folder = manifest.parent
        spec = json.loads(manifest.read_bytes())["spec"]
        key = json.dumps(spec, sort_keys=True)
        with np.load(folder / "tensor.npz", allow_pickle=False) as tensor:
            result[key + ":tensor"] = hashlib.sha256(
                tensor["values"].tobytes() + (folder / "axes.json").read_bytes()
            ).hexdigest()
        rows = json.loads((folder / "mt.json").read_bytes())
        for row in rows:
            row.pop("epochs_artifact_id", None)
        result[key + ":table"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest()
    return result


def companion_hashes(source):
    from eeg_harness.core.objects import sha256_file
    from eeg_harness.io.bids import find_bids_companions
    from eeg_harness.io.companions import signal_companions

    adjacent = [[f"signal:{p.suffix.casefold()}", sha256_file(p)] for p in signal_companions(source)]
    bids = [[f"bids:{role}", sha256_file(p)] for role, p in find_bids_companions(source).items()]
    return sorted(adjacent + bids)


def main():
    import argparse, json
    from pathlib import Path

    from eeg_harness.core.objects import Plan, AnalysisSpec, sha256_file
    from eeg_harness.core.store import JobStore
    from eeg_harness.pipeline.runner import create_job, Runner

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    snap = json.loads(
        Path(__file__).with_name("snapshot.json").read_text(encoding="utf8")
    )
    if sha256_file(args.input) != snap["input_manifest"]["records"][0]["sha256"]:
        parser.error("输入 SHA256 不匹配")
    if companion_hashes(args.input) != snap["companions"]:
        parser.error("配套文件缺失或 SHA256 不匹配")
    args.output.mkdir(parents=True, exist_ok=False)
    store = JobStore(args.output)
    runner = Runner(store)
    p = Plan.from_dict(snap["plan"])
    # Replay from the supplied acquisition; caches live in the original workstation.
    p.parsed.update(reuse_clean_raw=False,reuse_preprocess=False,compare_after=False)
    p.input_root = str(args.input.resolve())
    jid = p.job_id
    create_job(store, p, AnalysisSpec.from_dict(snap["spec"]) if snap["spec"] else None)
    store.save_config(jid, snap["config"])
    reviews = {**snap.get("inherited_reviews",{}), **{r["gate"]: r for r in snap["reviews"]}}
    original = set(snap["job"]["completed_steps"])
    for step in p.steps:
        if step.id not in original:
            break
        job = runner.run(jid, max_steps=1)
        if job.get("error"):
            raise RuntimeError(job["error"])
        if step.gate:
            frozen = reviews.get(step.gate)
            new = store.load_review(jid, step.gate)
            if not new or not frozen or frozen["decision"] in ("pending", "reject"):
                break
            if step.gate == "review_intake":
                runner.confirm_intake(jid, frozen["applied"])
            elif step.gate == "review_epochs":
                runner.confirm_epochs(jid)
            else:
                if step.gate == "report_final":
                    break
                new.decide(
                    frozen["decision"],
                    "replay",
                    frozen.get("note", ""),
                    frozen.get("applied"),
                )
                store.save_review(new)
    actual = result_fingerprints(store.job_dir(jid) / "work")
    expected = snap["expected_results"]
    diff = sorted(
        k for k in set(actual) | set(expected) if expected.get(k) != actual.get(k)
    )
    report = dict(
        completed_steps=store.load_job(jid)["completed_steps"],
        expected=expected,
        actual=actual,
        mismatches=diff,
    )
    (args.output / "verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    if diff:
        raise SystemExit(tr("结果指纹不一致：{detail}", detail=", ".join(diff)))
    if set(report["completed_steps"]) != original:
        raise SystemExit(tr("重放停在不同的执行步骤"))
    print(store.job_dir(jid))


if __name__ == "__main__":
    main()
