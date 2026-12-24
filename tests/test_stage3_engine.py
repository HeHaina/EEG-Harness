# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Synthetic stage 2 → stage 3 acceptance and independent numeric references."""

import json
import os
from pathlib import Path
import numpy as np
import mne
import pytest
from scipy.stats import ttest_1samp
from mne.stats import permutation_cluster_1samp_test
from statsmodels.regression.mixed_linear_model import MixedLM
from eeg_harness.core.objects import Plan, PlanStep, sha256_file
from eeg_harness.core.store import JobStore
from eeg_harness.core.study import StudyStore
from eeg_harness.measures import tfr, spectral, connectivity
from eeg_harness.measures.base import FeatureResult
from eeg_harness.measures.erp import measure_spec
from eeg_harness.pipeline.resting import build_sliding_epochs
from eeg_harness.pipeline.runner import Runner, create_job
from eeg_harness.tools.registry import run_study_tool
from eeg_harness.stats.inference import review
from test_study_stats import install_epochs


def test_phase_power_and_delayed_baseline(monkeypatch):
    # Two perfectly opposed 10-Hz trials with a shared amplitude envelope.
    fs = 100.0
    time = np.arange(250) / fs
    sig = (2 + np.sin(2 * np.pi * time)) * np.sin(2 * np.pi * 10 * time)
    x = np.stack([sig, -sig])[:, None, :]
    calls = []
    orig = tfr.tfr_array_morlet

    def transform(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)

    monkeypatch.setattr(tfr, "tfr_array_morlet", transform)
    ep = mne.EpochsArray(x * 1e-6, mne.create_info(["Cz"], fs, "eeg"), verbose=False)
    member = dict(
        subject_id="s",
        record_id="r",
        session_id=None,
        group=None,
        job_id="j",
        epochs_artifact_id="e",
        epochs_files={"e.fif": "f" * 64},
    )
    feat = tfr.feature(ep, member, freqs=[8, 10, 12], n_cycles=[2, 3, 4])
    total, ev, i1, i2, plf = feat.tensor.values[0]
    assert total.max() > 1 and ev.max() == 0 and plf.max() == 0
    np.testing.assert_allclose(i1, total)
    np.testing.assert_allclose(i2, total)
    z = orig(
        np.repeat(x[:1], 2, axis=0),
        fs,
        [10],
        n_cycles=3,
        output="complex",
        zero_mean=True,
        verbose=False,
    )
    tot, ev, i1, i2, phase = tfr.decompose(z)
    np.testing.assert_allclose(tot, ev)
    np.testing.assert_allclose(phase, 1)
    for mode, expected in [
        ("subtract", [-1, 1, 3]),
        ("percent", [-50, 50, 150]),
        ("db", 10 * np.log10([0.5, 1.5, 2.5])),
        ("zscore", [-1, 1, 3]),
    ]:
        np.testing.assert_allclose(
            tfr.baseline(np.array([1.0, 3.0, 5.0]), [0, 1, 2], mode, [0, 1]), expected
        )
    assert len(calls) == 1


def test_network_and_entropy_references():
    rng = np.random.default_rng(5)
    a = np.exp(1j * rng.uniform(-np.pi, np.pi, (30, 3)))
    z = np.stack([a, -a, 1j * a], axis=1)
    coh, plv, wpli = connectivity.matrices(z)
    np.testing.assert_allclose(coh, 1)
    np.testing.assert_allclose(plv, 1)
    assert wpli[0, 1] == 0 and wpli[0, 2] == pytest.approx(1)
    deg, cc, le, ge = connectivity.graph(
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), 0.5
    )
    assert (
        list(deg) == [1, 2, 1]
        and ge == pytest.approx(5 / 6)
        and sum(cc) == sum(le) == 0
    )
    assert spectral.permutation_entropy(np.arange(20)) == 0
    x = np.array([1.0, 2, 1, 2, 3, 1, 2, 1, 2, 1, 3])

    def count(k):
        return sum(
            np.max(abs(x[i : i + k] - x[j : j + k])) <= 0.2 * x.std()
            for i in range(len(x) - 2)
            for j in range(i + 1, len(x) - 2)
        )

    assert spectral.sample_entropy(x) == pytest.approx(-np.log(count(3) / count(2)))


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage3")
    jobs = JobStore(root)
    studies = StudyStore(jobs)
    members = []
    for i in range(7):
        rng = np.random.default_rng(i)
        info = mne.create_info(["F3", "F4", "Cz", "Pz"], 64, "eeg")
        info.set_montage("standard_1020")
        # Stage 2 resting windows cut from a continuous, clean broadband raw.
        n = 64 * 12
        times = np.arange(n) / 64
        sig = (3 + i * 0.6) * np.sin(2 * np.pi * 8 * times)
        raw = mne.io.RawArray(
            (rng.normal(size=(4, n)) + sig) * 1e-6, info, verbose=False
        )
        from eeg_harness.pipeline.steps import Context, step_preprocess

        jid = f"JOB-s3-{i}"
        plan = Plan(jid, "report", "report", steps=[PlanStep("r", "generate_report")])
        create_job(jobs, plan)
        path = root / f"source-{i}-raw.fif"
        raw.save(path, verbose=False)
        record = {"path": str(path), "name": path.name, "sha256": sha256_file(path)}
        jobs.save_input_manifest(jid, {"records": [record]})
        ctx = Context(
            jobs,
            jid,
            plan,
            None,
            {
                "wideband_ica_anchor": True,
                "wideband_filter": {"l_freq": 1.0, "h_freq": 28.0},
            },
            None,
            jobs.load_manifest(jid),
            jobs.job_dir(jid) / "work",
        )
        anchor = step_preprocess(ctx)["artifact"]
        jobs.save_manifest(ctx.manifest)
        ep = build_sliding_epochs(ctx.state["raw"], 2, 0)
        # Synthetic A/B task cells sharing the resting-window representation.
        ep.events[::2, 2] = 2
        ep.event_id = {"A": 1, "B": 2}
        ep._data[::2] *= 1.1 + rng.uniform(0, 0.3)
        if i == 0:
            ep = ep["A"]
        install_epochs(jobs, jid, ep, "ART-clean")
        manifest = jobs.load_manifest(jid)
        manifest.get("ART-clean").parents = [anchor]
        jobs.save_manifest(manifest)
        members.append(
            {
                "job_id": jid,
                "identity": {"subject_id": f"S{i}", "covariates": {"age": str(20 + i)}},
            }
        )
    sid = studies.create(members)["id"]

    def run(name, **kw):
        return run_study_tool(studies, name, sid, **kw)

    return studies, sid, run


def approved(studies, sid, run, mt, model, spec):
    dc = run("check_feature_design", table_id=mt["id"], model=model, spec=spec)
    reject = review(studies, sid, dc["id"], "reject")
    with pytest.raises(ValueError, match="approval"):
        run("fit_feature_model", check_id=dc["id"], review_id=reject["id"])
    rv = review(studies, sid, dc["id"], "accept")
    return run("fit_feature_model", check_id=dc["id"], review_id=rv["id"])


def test_stage3_pipeline(study):
    studies, sid, run = study
    mt = run("extract_tfr", spec={"freqs": [6, 8, 12], "n_cycles": 2})
    from unittest.mock import patch

    with patch.object(
        tfr,
        "tfr_array_morlet",
        side_effect=AssertionError("Unexpected wavelet recalculation"),
    ):
        based = run(
            "summarize_tfr",
            table_id=mt["id"],
            spec={"mode": "percent", "bounds": [0, 250]},
        )
    assert (
        based["id"] != mt["id"]
        and based["payload"]["features"] == mt["payload"]["features"]
    )
    gfp = run("extract_dual_gfp")
    sp = run(
        "extract_spectral",
        spec={
            "bands": {"alpha": [7, 10], "theta": [4, 6]},
            "ratios": {"a/t": ["alpha", "theta"]},
            "asymmetry": {"frontal": ["F3", "F4"]},
        },
    )
    cn = run("extract_connectivity", spec={"bands": {"alpha": [7, 10]}})
    for table in (mt, gfp, sp, cn):
        assert len(table["payload"]["features"]) == 7 and table["payload"]["rows"]
    # Check real-space rank guard on duplicated electrodes.
    member = studies.load(sid)["payload"]["members"][2]
    ep = studies.read_epochs(member)
    ep._data[:, 1] = ep._data[:, 0]
    net = connectivity.feature(ep, member, bands={"alpha": [7, 10]})
    assert net.spec.parameters["warnings"] == ["rank_deficient"] and all(
        "rank_deficient" in r["flags"] for r in net.rows
    )
    multi = spectral.feature(
        ep, member, bands={"alpha": [7, 10]}, estimator="multitaper"
    )
    assert multi.tensor.values.shape[-1] == 65

    cs = dict(
        mode="time_frequency",
        weights={"A": 1},
        channel="F3",
        method="total",
        seed=10,
        threshold=2.5,
        permutations=32,
    )
    rt = approved(studies, sid, run, mt, "cluster_permutation", cs)

    def load(table):
        return [
            FeatureResult.load(studies.root / sid / "features", h)
            for h in table["payload"]["features"]
        ]

    x = np.stack([r.tensor.values[0, 0, 0] for r in load(mt)]).astype(float)
    t, cl, p, _ = permutation_cluster_1samp_test(
        x, threshold=2.5, n_permutations=32, seed=10, out_type="mask", verbose=False
    )
    np.testing.assert_allclose(rt["payload"]["statistic"], t)
    np.testing.assert_allclose([c["p_cluster"] for c in rt["payload"]["clusters"]], p)

    spec = {
        "conditions": ["A", "B"],
        "filters": {"method": "absolute_power", "roi": "F3", "band": "alpha"},
        "covariates": ["age"],
    }
    mixed = approved(studies, sid, run, sp, "lmm", spec)["payload"]
    rows = [
        r
        for r in sp["payload"]["rows"]
        if all(r[k] == v for k, v in spec["filters"].items())
    ]
    y = [r["value"] for r in rows]
    ids = [r["subject_id"] for r in rows]
    design = [[1, r["condition"] == "B", 20 + int(r["subject_id"][1:])] for r in rows]
    ref = MixedLM(np.array(y), np.array(design), groups=ids).fit(
        reml=True, method="powell", disp=False
    )
    np.testing.assert_allclose(
        [r["estimate"] for r in mixed["rows"]], ref.fe_params, rtol=3e-4, atol=1e-4
    )
    assert mixed["missing_cells"] == [["S0", "B"]] and mixed["observations"] == 13

    dl = run(
        "export_dl",
        spec={
            "channels": ["Pz", "Cz"],
            "sfreq": 32,
            "labels": {"A": 1, "B": 0},
            "folds": 3,
        },
    )
    folder = Path(dl["directory"])
    ids = np.load(folder / "subject_ids.npy")
    x = np.load(folder / "X.npy")
    assert x.shape[1:] == (2, 64) and x.dtype == np.float32
    for f in dl["manifest"]["folds"]:
        assert set(ids[f["train"]]).isdisjoint(ids[f["test"]])
    np.testing.assert_allclose(x.mean(-1), 0, atol=1e-6)
    import pandas as pd

    tables = run("export_tables", table_id=sp["id"])
    out = Path(tables["directory"])
    assert len(pd.read_excel(out / "SPSS.xlsx")) == 7
    assert len(pd.read_csv(out / "MT.csv")) == len(sp["payload"]["rows"])
    for n, h in tables["manifest"]["files"].items():
        assert sha256_file(out / n) == h
    # Submit the exported table to the real headless report engine.
    work = studies.jobs.job_dir("JOB-s3-0") / "work"
    mixed_id = next(
        o["id"] for o in studies.list(sid, "RT") if o["payload"]["model"] == "lmm"
    )
    materials = [
        run("feature_report_material", source_id=k)
        for k in (sp["id"], rt["id"], mixed_id, dl["manifest"]["sha256"])
    ]
    (work / "report_selection.json").write_text(
        json.dumps(
            [
                {**m, "artifact_id": "external:" + m["path"], "meta": m, "order": i}
                for i, m in enumerate(materials)
            ]
        ),
        encoding="utf8",
    )
    assert Runner(studies.jobs).run("JOB-s3-0")["state"] == "completed"
    bundle = json.loads((work / "report_bundle.json").read_bytes())
    assert bundle["metrics"] and all(
        m["source_sha256"] in bundle["trace"]["artifact_ids"] for m in materials
    )


def test_erp_cluster_dimensions(study):
    studies, sid, run = study
    spec = measure_spec(
        dict(
            conditions=["A"],
            rois={"scalp": ["F3", "F4", "Cz", "Pz"]},
            min_trials=1,
            windows=[{"name": "window", "ms": [0, 100]}],
        )
    )
    ms = studies.put(sid, "MS", spec)
    mt = run("extract_measures", measure_id=ms["id"])
    for mode in ("time", "spacetime"):
        cs = dict(
            mode=mode,
            roi="scalp",
            time_ms=[0, 250],
            weights={"A": 1},
            seed=7,
            threshold=1.8,
            permutations=16,
        )
        rt = approved(studies, sid, run, mt, "cluster_permutation", cs)["payload"]
        assert np.shape(rt["statistic"]) == ((17, 4) if mode == "spacetime" else (17,))


def test_mouse_views(study, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.viewers import create_viewer

    app = QApplication.instance() or QApplication([])
    studies, sid, run = study
    delivered = []
    for plugin in ("tfr", "erp"):
        if plugin == "erp":
            ms = studies.put(
                sid,
                "MS",
                measure_spec(
                    dict(
                        conditions=["A", "B"],
                        rois={"all": ["F3", "F4"]},
                        windows=[{"name": "early", "ms": [0, 250]}],
                        min_trials=1,
                    )
                ),
            )
            mt = run("extract_measures", measure_id=ms["id"])
        else:
            mt = run("extract_tfr", spec={"freqs": [6, 8, 12], "n_cycles": 2})
        digest = mt["payload"]["features"][1]
        path = studies.root / sid / "features" / digest / "tensor.npz"
        view = create_viewer(path, report_callback=delivered.append)
        view.channel.setCurrentText("F4")
        if plugin == "tfr":
            view.controls["end"].setValue(250)
            view.controls["method"].setCurrentText("itpc")
            view.controls["baseline"].setCurrentText("subtract")
        else:
            view.controls["contrast"].setCurrentText("A−B")
            view.controls["flip"].click()
        view.share.click()
        assert delivered[-1]["source_sha256"] == digest
        assert sha256_file(delivered[-1]["path"]) == delivered[-1]["sha256"]
        lines = (
            (view.directory() / (view.view_id + ".jsonl"))
            .read_text(encoding="utf8")
            .splitlines()
        )
        assert json.loads(lines[-1])["state"] == delivered[-1]["view"]
        view.close()
    spec = dict(
        mode="time",
        roi="all",
        weights={"A": 1},
        threshold=1.5,
        seed=22,
        permutations=16,
    )
    rt = approved(studies, sid, run, mt, "cluster_permutation", spec)
    view = create_viewer(
        studies.root / sid / "results" / (rt["id"] + ".json"),
        report_callback=delivered.append,
    )
    view.share.click()
    assert delivered[-1]["source_sha256"] == rt["sha256"]
    view.close()
