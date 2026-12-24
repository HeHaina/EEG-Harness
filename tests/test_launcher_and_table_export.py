# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""P1 regression: portable Start-EEG-Harness.bat launcher and per-subject table exporter filtering."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from eeg_harness.application.delivery_basket import BasketOwner
from eeg_harness.application.erp_core_demo import SUBJECTS
from eeg_harness.core.objects import object_hash, sha256_file
from eeg_harness.core.store import atomic_write_json


def _build_fixture_golden_dir(root: Path) -> tuple[Path, str]:
    """Create minimal 3-subject Golden fixture directory with kde-sensitivity.csv."""
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    times = np.linspace(-0.2, 0.8, 51)
    channels = np.array(["Fz", "Cz", "Pz"])
    waves = np.zeros((5, 2, 3, len(times)), dtype=float)
    # Distinct P3 amplitudes so summary-metrics differ by subject
    for i in range(5):
        waves[i, 0, 2, :] = (i + 1) * 1.5
    np.savez(root / "group-mean.npz", times_s=times, channels=channels, waves_uv=waves)

    members = []
    for idx, subj in enumerate(SUBJECTS, 1):
        members.append(
            {
                "subject_id": subj,
                "job_id": f"JOB-G-{subj}",
                "physical_trials": 100 + idx,
                "conditions": {
                    "Target": {"initial_kept": 20 + idx},
                    "NonTarget": {"initial_kept": 80 + idx},
                },
                "input": {"fingerprints": {"a": f"fp_{subj}"}, "sfreq": 256.0},
            }
        )
    demo = {
        "schema": 1,
        "cohort_id": object_hash([m["input"]["fingerprints"] for m in members]),
        "erp": "group-mean.npz",
        "members": members,
    }
    atomic_write_json(root / "erp-core-p3-demo.json", demo)

    kde_csv = root / "kde-sensitivity.csv"
    with kde_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subject_id", "branch", "pz_300_600_uv", "peak_ms"])
        w.writerow(["S01", "kde", "3.10", "350"])
        w.writerow(["S03", "kde", "6.40", "375"])
        w.writerow(["S05", "kde", "9.20", "390"])
    return kde_csv, sha256_file(kde_csv)


def test_exporter_single_subject_filters_kde_sensitivity_and_preserves_source(tmp_path: Path):
    from eeg_harness.application.delivery_basket import export_golden_tables

    golden_root = tmp_path / "golden_pack"
    kde_csv, src_sha = _build_fixture_golden_dir(golden_root)
    cohort_id = object_hash([{"a": f"fp_{s}"} for s in SUBJECTS])

    # 1. Single-subject export S03 -> BOTH CSVs contain ONLY S03
    out_s03 = tmp_path / "export_s03"
    export_golden_tables(golden_root, BasketOwner("golden_member", f"{cohort_id}:S03", "mean"), out_s03)
    with (out_s03 / "summary-metrics.csv").open(encoding="utf-8") as fh:
        rows_sum = list(csv.DictReader(fh))
    with (out_s03 / "kde-sensitivity.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers_kde = reader.fieldnames
        rows_kde = list(reader)
    assert {r["subject_id"] for r in rows_sum} == {"S03"}
    assert {r["subject_id"] for r in rows_kde} == {"S03"}
    assert headers_kde == ["subject_id", "branch", "pz_300_600_uv", "peak_ms"]
    assert rows_kde[0]["pz_300_600_uv"] == "6.40"

    # 2. Cohort export -> preserves full 3-row sensitivity CSV order and values
    out_all = tmp_path / "export_all"
    export_golden_tables(golden_root, BasketOwner("golden_cohort", cohort_id, "mean"), out_all)
    with (out_all / "kde-sensitivity.csv").open(encoding="utf-8") as fh:
        rows_all = list(csv.DictReader(fh))
    assert [r["subject_id"] for r in rows_all] == ["S01", "S03", "S05"]

    # 3. Missing subject in sensitivity table must NOT fall back to copying full table
    out_s99 = tmp_path / "export_s99"
    export_golden_tables(golden_root, BasketOwner("golden_member", f"{cohort_id}:S99", "mean"), out_s99)
    with (out_s99 / "kde-sensitivity.csv").open(encoding="utf-8") as fh:
        rows_s99 = list(csv.DictReader(fh))
    assert rows_s99 == []

    # Source file SHA-256 must remain untouched
    assert sha256_file(kde_csv) == src_sha


def test_p1_launcher_bat_detaches_from_d_anaconda_and_handles_spaces_cjk(tmp_path: Path):
    bat_src = Path(__file__).resolve().parents[1] / "Start-EEG-Harness.bat"
    bat_text = bat_src.read_text(encoding="utf-8", errors="replace")
    assert not re.search(r"[A-Za-z]:[\\/]+anaconda3", bat_text, re.I)

    # Copy minimal repo layout into path containing spaces AND Chinese characters
    spaced_repo = tmp_path / "脑电 工程 测试"
    spaced_repo.mkdir(parents=True)
    shutil.copyfile(bat_src, spaced_repo / "Start-EEG-Harness.bat")
    cache_dir = tmp_path / "local_appdata"

    # Case 1: Valid interpreter probe resolves via EEG_HARNESS_PYTHON / venv and verifies dry-run without launching GUI
    env_ok = {
        **os.environ,
        "EEG_HARNESS_PYTHON": sys.executable,
        "EEG_HARNESS_LAUNCHER_DRY_RUN": "1",
        "EEG_HARNESS_NO_PAUSE": "1",
        "LOCALAPPDATA": str(cache_dir),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    res_ok = subprocess.run(
        ["cmd.exe", "/c", str(spaced_repo / "Start-EEG-Harness.bat")],
        cwd=str(tmp_path),  # arbitrary working dir
        env=env_ok,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res_ok.returncode == 0, res_ok.stderr + res_ok.stdout
    assert "eeg_harness.desktop" in (res_ok.stdout + res_ok.stderr)

    # Explorer launch with no activated environment or Python on PATH.
    saved_python = cache_dir / "EEG-Harness" / "python-path.txt"
    saved_python.write_text(sys.executable + "\n", encoding="utf-8")
    env_explorer = env_ok.copy()
    for name in ("EEG_HARNESS_PYTHON", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env_explorer.pop(name, None)
    env_explorer["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    res_explorer = subprocess.run(
        ["cmd.exe", "/d", "/c", str(spaced_repo / "Start-EEG-Harness.bat")],
        cwd=tmp_path, env=env_explorer, capture_output=True, text=True, timeout=20,
    )
    assert res_explorer.returncode == 0, res_explorer.stderr + res_explorer.stdout
    assert "DRY_RUN ok" in res_explorer.stdout

    # Case 2: Broken python lacking PySide6 / dependencies -> clean error guidance & non-zero exit
    fake_bad_py = spaced_repo / "bad_python.bat"
    fake_bad_py.write_text("@echo off\r\nexit /b 1\r\n", encoding="utf-8")
    env_bad = {
        **os.environ,
        "EEG_HARNESS_PYTHON": str(fake_bad_py),
        "EEG_HARNESS_NO_PAUSE": "1",
        "PATH": str(tmp_path),  # hide dev PATH python so only bad candidate exists
        "LOCALAPPDATA": str(cache_dir),
    }
    res_bad = subprocess.run(
        ["cmd.exe", "/c", str(spaced_repo / "Start-EEG-Harness.bat")],
        cwd=str(tmp_path),
        env=env_bad,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res_bad.returncode != 0
    assert "desktop" in (res_bad.stdout + res_bad.stderr).lower() or "python" in (res_bad.stdout + res_bad.stderr).lower()
