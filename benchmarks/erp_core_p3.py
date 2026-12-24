# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Public ERP CORE P3 replay and paired robust-aggregation benchmarks.

Inputs: Kappenman et al. (2021), ERP CORE (OSF, CC BY 4.0). Every source
file is checked against the publisher's OSF SHA-256 before and after analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import mne
from scipy.io import loadmat

from eeg_harness.pipeline.strategies import artifact_detector, evoked_aggregator

FOLDERS = {1: "5f18a58885d25a000eef9c23", 2: "5f18a5b785d25a001eef7965",
           3: "5f18a5e786a05500320dd956", 4: "5f18a61685d25a001def5ec9",
           5: "5f18a61e86a05500350dd142"}
CHANNELS = ("F3", "F4", "C3", "C4", "P3", "P4", "Pz", "Oz")
METHODS = ("mean", "trimmed_mean", "kde")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def listing(subject, directory, download):
    index = directory / ("osf.json" if subject == 1 else "index.json")
    if index.is_file():
        return json.loads(index.read_text(encoding="utf8"))["data"]
    if not download:
        raise FileNotFoundError("OSF manifest not found; use --download")
    url = f"https://api.osf.io/v2/nodes/etdkz/files/osfstorage/{FOLDERS[subject]}/?page%5Bsize%5D=100"
    entries = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        entries.extend(page["data"])
        url = page.get("links", {}).get("next")
    directory.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps({"data": entries}, indent=2), encoding="utf8")
    return entries


def inputs(subject, root, epoch_root, download, need_continuous):
    directory = root if subject == 1 and (root / "osf.json").exists() else root / f"s{subject}"
    records = {entry["attributes"]["name"]: entry for entry in listing(subject, directory, download)}
    stem = f"{subject}_P3_shifted_ds_reref_ucbip_hpfilt"
    epoch = stem + "_ica_corr_cbip_elist_bins_epoch_interp_ar"
    needed = {"epochs": (epoch + ".set", directory / "ar.set"),
              "data": (epoch + ".fdt", epoch_root / (epoch + ".fdt")),
              "erp": (f"{subject}_P3_erp_ar.erp", directory / "conditions.erp")}
    if need_continuous:
        needed.update({"raw_set": (stem + ".set", directory / (stem + ".set")),
                       "raw_data": (stem + ".fdt", directory / (stem + ".fdt"))})
    found, expected = {}, {}
    for label, (official, local) in needed.items():
        entry = records.get(official)
        if not entry:
            raise ValueError("Expected source is missing from the OSF manifest: " + official)
        checksum = entry["attributes"].get("extra", {}).get("hashes", {}).get("sha256")
        if not checksum or len(checksum) != 64:
            raise ValueError("OSF manifest does not provide SHA-256: " + official)
        if not local.exists() and download:
            local.parent.mkdir(parents=True, exist_ok=True)
            part = local.with_name(local.name + ".part")
            with urllib.request.urlopen(entry["links"]["download"], timeout=120) as src, part.open("wb") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(chunk)
            if sha256(part) != checksum:
                part.unlink()
                raise ValueError("Downloaded SHA-256 mismatch: " + official)
            part.replace(local)
        if not local.is_file() or sha256(local) != checksum:
            raise ValueError("Missing source or SHA-256 mismatch: " + official)
        found[label], expected[official] = local, checksum
    return found, expected


def load_data(files):
    eeg = loadmat(files["epochs"], simplify_cells=True)["EEG"]
    erp = loadmat(files["erp"], simplify_cells=True)["ERP"]
    data = np.fromfile(files["data"], "<f4").reshape(eeg["trials"], eeg["pnts"], eeg["nbchan"]).transpose(0, 2, 1)
    labels = [c["labels"] for c in eeg["chanlocs"]]
    bins = np.zeros(len(data), int)
    for event in eeg["EVENTLIST"]["eventinfo"]:
        if event["bini"] in (1, 2):
            bins[event["bepoch"] - 1] = event["bini"]
    accepted = ~np.asarray(eeg["reject"]["rejmanual"], bool)
    if [int(np.sum((bins == b) & accepted)) for b in (1, 2)] != list(erp["ntrials"]["accepted"]):
        raise ValueError("Accepted trial counts differ from the published ERP")
    time = np.asarray(erp["times"])
    pz = labels.index("Pz")
    ref = erp["bindata"][pz, :, 0] - erp["bindata"][pz, :, 1]
    replay = data[(bins == 1) & accepted, pz].astype(float).mean(0) - data[(bins == 2) & accepted, pz].astype(float).mean(0)
    error = float(np.max(abs(ref - replay)))
    if error >= 1e-4:
        raise ValueError("Published waveform replay exceeds 1e-4 uV")
    return eeg, data, labels, bins, accepted, time, ref, error


def aggregate(data, info, time):
    epochs = mne.EpochsArray(data * 1e-6, info, tmin=time[0] / 1000, verbose=False)
    return {method: evoked_aggregator(method).aggregate(epochs).get_data(picks=["Pz"])[0] * 1e6 for method in METHODS}


def trial_metrics(files, with_autoreject):
    eeg, data, labels, bins, accepted, time, ref, error = load_data(files)
    low = data[:, [labels.index(ch) for ch in CHANNELS], :].astype(float)
    info = mne.create_info(CHANNELS, eeg["srate"], "eeg")
    waves = [aggregate(low[bins == b], info, time) for b in (1, 2)]
    window = (time >= 300) & (time <= 600)
    values = {method: float((waves[0][method] - waves[1][method])[window].mean()) for method in METHODS}
    result = {"author_replay_max_error_uv": error, "author_mean_uv": float(ref[window].mean()),
              "eight_channel_mean_uv": values, "accepted_trials": int(accepted.sum())}
    if with_autoreject:
        info = mne.create_info(labels[:28], eeg["srate"], "eeg")
        epochs = mne.EpochsArray(data[:, :28].astype(float) * 1e-6, info, tmin=time[0] / 1000, verbose=False)
        montage = mne.io.read_raw_eeglab(files["raw_set"], verbose=False).pick(labels[:28]).get_montage()
        epochs.set_montage(montage)
        detector = artifact_detector("autoreject")
        proposal = detector.detect(epochs=epochs)
        rejected = np.isin(np.arange(len(epochs)), proposal.bad_trials)
        transformed = detector.model.transform(epochs)
        if not np.array_equal(transformed.selection, np.flatnonzero(~rejected)):
            raise ValueError("AutoReject selection differs from its proposal")
        selected_bins = bins[transformed.selection]
        signal = transformed.get_data(picks=["Pz"])[:, 0] * 1e6
        wave = signal[selected_bins == 1].mean(0) - signal[selected_bins == 2].mean(0)
        unmodified = epochs.get_data(picks=["Pz"])[:, 0] * 1e6
        dropped_wave = unmodified[(bins == 1) & ~rejected].mean(0) - unmodified[(bins == 2) & ~rejected].mean(0)
        truth = ~accepted
        result["autoreject"] = {"offline_what_if_only": True, "tp": int(np.sum(rejected & truth)),
            "fp": int(np.sum(rejected & ~truth)), "fn": int(np.sum(~rejected & truth)),
            "tn": int(np.sum(~rejected & ~truth)), "local_interpolation_trials": len(proposal.reasons["interpolate"]),
            "simulated_mean_uv": float(wave[window].mean()),
            "whole_trial_drop_mean_uv": float(dropped_wave[window].mean())}
    return result


def stress_metrics(files, repeats, seed):
    eeg, data, labels, bins, accepted, time, ref, error = load_data(files)
    low = data[:, [labels.index(ch) for ch in CHANNELS], :].astype(float)
    rare = low[(bins == 1) & accepted]
    common = low[(bins == 2) & accepted]
    info = mne.create_info(CHANNELS, eeg["srate"], "eeg")
    base, other = aggregate(rare, info, time), aggregate(common, info, time)
    clean = {method: base[method] - other[method] for method in METHODS}
    results = []
    for rep in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        order, centers = rng.permutation(len(rare)), rng.uniform(325, 475, len(rare))
        for dose in (0.05, 0.10, 0.20):
            chosen = order[:max(1, round(dose * len(rare)))]
            for scenario in ("blink", "step"):
                if scenario == "blink":
                    pattern = np.array([1, 1, .55, .55, .23, .23, .25, .12])
                    wave = 100 * np.exp(-.5 * ((time - centers[chosen, None]) / 58) ** 2)
                else:
                    pattern = np.array([0, 0, 0, 0, 0, 0, 1, 0])
                    wave = 100 * ((time >= centers[chosen, None]) & (time < centers[chosen, None] + 150))
                altered = rare.copy()
                altered[chosen] += wave[:, None, :] * pattern[None, :, None]
                observed = aggregate(altered, info, time)
                for method in METHODS:
                    difference = observed[method] - other[method]
                    results.append({"scenario": scenario, "dose": dose, "repeat": rep,
                        "method": method, "target_rmse_uv": float(np.sqrt(np.mean((difference - ref) ** 2))),
                        "self_rmse_uv": float(np.sqrt(np.mean((difference - clean[method]) ** 2))),
                        "valid_trial_retention": 1.0})
    return {"author_replay_max_error_uv": error, "seed": seed, "results": results}


def run(command, root, epoch_root, subjects, download=False, autoreject=False, repeats=1, seed=20261121):
    output = []
    for subject in subjects:
        files, hashes = inputs(subject, root, epoch_root, download, command == "trials" and autoreject)
        original_hashes = {name: sha256(path) for name, path in files.items()}
        result = trial_metrics(files, autoreject) if command == "trials" else stress_metrics(files, repeats, seed + subject)
        for name, path in files.items():
            if sha256(path) != original_hashes[name]:
                raise ValueError("Source changed during benchmark")
        output.append({"subject": subject, "source_sha256": hashes, "source_unchanged": True, **result})
    return {"dataset": "ERP CORE P3", "reference": "Kappenman et al. (2021)", "license": "CC BY 4.0", "command": command, "subjects": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("trials", "kde-stress"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--epoch-root", type=Path, help="Separate cache for publisher epoch data")
    parser.add_argument("--subjects", type=int, nargs="+", choices=tuple(FOLDERS), default=list(FOLDERS))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--with-autoreject", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    result = run(args.command, args.data_root, args.epoch_root or args.data_root, args.subjects, args.download, args.with_autoreject, args.repeats, args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
