# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Day 1 regression: frozen addressing, cross-store lineage, view_spec, and archived restart."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

from eeg_harness.application.delivery_basket import BasketOwner, load_basket
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.addressing import (
    make_target_spec,
    make_view_spec,
    resolve_parent_lineage,
    verify_target_spec,
)
from eeg_harness.core.objects import Artifact, Plan, PlanStep, now_iso, object_hash, sha256_file
from eeg_harness.core.store import JobStore, atomic_write_json
from eeg_harness.pipeline.runner import create_job


def _make_evoked_job(
    store: JobStore,
    job_id: str,
    *,
    peak_uv: float,
    parent_ref: dict | None = None,
    forked_from: str = "",
) -> tuple[str, Path, np.ndarray]:
    """Create a minimal job with a two-condition Evoked FIF and exact known Pz diff wave."""
    sfreq = 100.0
    times = np.arange(-0.2, 0.801, 1.0 / sfreq)
    ch_names = ["Fz", "Cz", "Pz"]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    t_wave = np.exp(-((times - 0.35) ** 2) / (2 * 0.04 ** 2)) * (peak_uv * 1e-6)
    nt_wave = np.zeros_like(times)
    t_data = np.vstack([nt_wave, nt_wave * 0.5, t_wave])
    nt_data = np.zeros_like(t_data)
    ev_target = mne.EvokedArray(t_data, info.copy(), tmin=float(times[0]), comment="Target", nave=20)
    ev_nontarget = mne.EvokedArray(nt_data, info.copy(), tmin=float(times[0]), comment="NonTarget", nave=40)

    parsed = {"conditions": {"Target": ["11"], "NonTarget": ["12"]}}
    if forked_from:
        parsed["forked_from"] = forked_from
    if parent_ref:
        parsed["parent_ref"] = parent_ref
    plan = Plan(
        job_id=job_id,
        raw_request=f"ERP job {job_id}",
        intent="erp",
        steps=[PlanStep(id="s1", name="compute_erp")],
        parsed=parsed,
    )
    create_job(store, plan)
    work = store.job_dir(job_id) / "work"
    work.mkdir(parents=True, exist_ok=True)
    ev_path = work / "erp-evoked.fif"
    mne.write_evokeds(ev_path, [ev_target, ev_nontarget], verbose="ERROR", overwrite=True)

    aid = f"ART-{job_id}-ERP"
    man = store.load_manifest(job_id)
    man.add(
        Artifact(
            artifact_id=aid,
            kind="evoked",
            path="erp-evoked.fif",
            sha256=sha256_file(ev_path),
            step="compute_erp",
            meta={"branch": "kde" if "V2" in job_id else "mean", "conditions": ["Target", "NonTarget"]},
        )
    )
    store.save_manifest(man)
    store.save_config(job_id, {"erp": {"aggregator": "kde" if "V2" in job_id else "mean"}})
    diff_uv = (t_wave - nt_wave) * 1e6
    return aid, ev_path, diff_uv


def test_cross_store_lineage_and_corruption_guard(tmp_path: Path):
    golden_store = JobStore(tmp_path / "golden")
    ws_store = JobStore(tmp_path / "workspace")

    g_aid, _, _ = _make_evoked_job(golden_store, "JOB-G1", peak_uv=4.0)
    v2_ref = {
        "schema_version": 1,
        "source_kind": "golden",
        "store_id": "golden",
        "store_root": str(golden_store.root),
        "job_id": "JOB-G1",
        "artifact_id": g_aid,
    }
    v2_aid, v2_path, _ = _make_evoked_job(ws_store, "JOB-V2", peak_uv=6.5, parent_ref=v2_ref)
    v3_ref = {
        "schema_version": 1,
        "source_kind": "workspace",
        "store_id": "workspace",
        "store_root": str(ws_store.root),
        "job_id": "JOB-V2",
        "artifact_id": v2_aid,
    }
    _make_evoked_job(ws_store, "JOB-V3", peak_uv=-2.5, parent_ref=v3_ref, forked_from="JOB-V2")

    chain = resolve_parent_lineage(ws_store, "JOB-V3", workspace_store=ws_store, golden_store=golden_store)
    assert [(node["source_kind"], node["job_id"]) for node in chain] == [
        ("workspace", "JOB-V3"),
        ("workspace", "JOB-V2"),
        ("golden", "JOB-G1"),
    ]

    v2_sha = sha256_file(v2_path)
    bad_spec = make_target_spec(
        source_kind="workspace",
        store_root=ws_store.root,
        job_id="JOB-V2",
        artifact_id=v2_aid,
        sha256="0" * 64,
        path="erp-evoked.fif",
    )
    with pytest.raises(ValueError, match="哈希|不一致"):
        verify_target_spec(bad_spec, ws_store, golden_store)

    v2_path.unlink()
    missing_spec = make_target_spec(
        source_kind="workspace",
        store_root=ws_store.root,
        job_id="JOB-V2",
        artifact_id=v2_aid,
        sha256=v2_sha,
        path="erp-evoked.fif",
    )
    with pytest.raises(FileNotFoundError):
        verify_target_spec(missing_spec, ws_store, golden_store)


def test_cross_process_restart_archived_v2_hydration_and_basket(tmp_path: Path):
    home = tmp_path / "eeh_home"
    home.mkdir(parents=True)
    helper_script = tmp_path / "subprocess_driver.py"
    helper_script.write_text(
        '''
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
home = Path(sys.argv[1])
phase = sys.argv[2]

import eeg_harness.desktop.app as app_mod
from eeg_harness.core.store import JobStore
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.application.delivery_basket import BasketOwner, load_basket
from eeg_harness.core.addressing import make_target_spec, make_view_spec
from tests.test_historical_addressing import _make_evoked_job

app_mod.HOME = home

if phase == "setup":
    store = JobStore(home)
    ws = WorkspaceService(store)
    sess = ws.sessions.create("P3 KDE History")
    sid = sess["session_id"]

    v2_aid, v2_path, v2_diff = _make_evoked_job(store, "JOB-HIST-V2", peak_uv=7.25)
    v3_ref = {
        "schema_version": 1,
        "source_kind": "workspace",
        "store_id": "workspace",
        "store_root": str(store.root),
        "job_id": "JOB-HIST-V2",
        "artifact_id": v2_aid,
    }
    v3_aid, v3_path, v3_diff = _make_evoked_job(
        store, "JOB-HIST-V3", peak_uv=-3.5, parent_ref=v3_ref, forked_from="JOB-HIST-V2"
    )
    ws.sessions.link_run(sid, {"job_id": "JOB-HIST-V2", "request": "v2 KDE", "input_root": ""})
    ws.sessions.link_run(sid, {"job_id": "JOB-HIST-V3", "request": "v3 latest", "input_root": ""})
    msg = ws.sessions.add_message(sid, "agent", "KDE v2 result delivered", kind="text")
    view_spec = make_view_spec(
        view_type="erp",
        channel="Pz",
        conditions=["Target", "NonTarget"],
        contrast_direction="Target-NonTarget",
        time_window_ms=[300.0, 600.0],
        unit="µV",
        branch="kde",
        difference=True,
    )
    target_spec = make_target_spec(
        source_kind="workspace",
        store_root=store.root,
        job_id="JOB-HIST-V2",
        artifact_id=v2_aid,
        path="erp-evoked.fif",
        object_kind="evoked",
        session_id=sid,
        view_spec=view_spec,
    )
    ws.sessions.update_message(sid, msg["message_id"], target_spec=target_spec)
    ws.sessions.organize(sid, archived=True)
    np.save(home / "expected_v2_diff.npy", v2_diff)
    np.save(home / "expected_v3_diff.npy", v3_diff)
    (home / "target_spec.json").write_text(json.dumps({"sid": sid, "spec": target_spec}), encoding="utf-8")
elif phase == "verify":
    from PySide6.QtWidgets import QApplication
    qapp = QApplication.instance() or QApplication([])
    meta = json.loads((home / "target_spec.json").read_text(encoding="utf-8"))
    sid = meta["sid"]
    spec = meta["spec"]
    v2_diff = np.load(home / "expected_v2_diff.npy")
    v3_diff = np.load(home / "expected_v3_diff.npy")

    win = app_mod.MainWindow()
    # Open V3/active session first to verify failure guard preserves active view
    ok_bad = win.open_target_spec({"job_id": "JOB-MISSING"}, silent_errors=True)
    assert ok_bad is False

    ok = win.open_target_spec(spec, embed=True, preserve_session_state=True, silent_errors=False)
    assert ok is True
    assert win.cur == "JOB-HIST-V2"
    assert win.workspace.sessions.get(sid).get("archived") is True

    panel = win.feature_host.itemAt(0).widget()
    plotted = getattr(panel, "_plotted_diff", None)
    assert plotted is not None
    assert plotted["channel"] == "Pz"
    assert plotted["contrast_direction"] == "Target-NonTarget"
    assert plotted["unit"] == "µV"
    assert np.allclose(plotted["values_uv"], v2_diff, atol=1e-5)
    assert not np.allclose(plotted["values_uv"], v3_diff, atol=1e-3)

    # Binding delivery basket while inspecting v2 must strictly bind to v2, never v3
    win._add_workbench_asset()
    b_v2 = load_basket(BasketOwner("job", "JOB-HIST-V2", ""), home=home, store=win.store)
    b_v3 = load_basket(BasketOwner("job", "JOB-HIST-V3", ""), home=home, store=win.store)
    assert len(b_v2) == 1
    assert b_v2[0]["artifact_id"] == spec["artifact_id"]
    assert b_v2[0]["view_params"]["channel"] == "Pz"
    assert len(b_v3) == 0

    win.close()
    qapp.quit()
''',
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    res1 = subprocess.run([sys.executable, str(helper_script), str(home), "setup"], env=env, capture_output=True, text=True, timeout=120)
    assert res1.returncode == 0, res1.stderr + res1.stdout
    res2 = subprocess.run([sys.executable, str(helper_script), str(home), "verify"], env=env, capture_output=True, text=True, timeout=120)
    assert res2.returncode == 0, res2.stderr + res2.stdout
