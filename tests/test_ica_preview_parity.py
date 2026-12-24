# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from eeg_harness.pipeline.review_preview import prepare_ica, trial_payload


@pytest.mark.parametrize("post", [False, True])
def test_frozen_ica_projection(tmp_path, post):
    import mne
    from mne.preprocessing import ICA, read_ica
    from time import perf_counter_ns

    names = ["Fp1", "C3", "C4", "Pz", "Cz", "Fz"]
    raw = mne.io.RawArray(
        np.random.default_rng(83).laplace(size=(6, 1500)) * 1e-6,
        mne.create_info(names, 200, "eeg"),
        verbose=False,
    )
    raw.info["bads"] = ["Fz"]
    if not post:
        raw.set_eeg_reference("average", verbose=False)
    raw.save(tmp_path / "fixture_raw.fif", fmt="double", verbose=False)
    raw = mne.io.read_raw_fif(tmp_path / "fixture_raw.fif", preload=True, verbose=False)
    fit = ICA(n_components=3, random_state=4, max_iter=50).fit(raw, verbose=False)
    fit.save(tmp_path / "fixture-ica.fif", verbose=False)
    fit = read_ica(tmp_path / "fixture-ica.fif", verbose=False)
    picks = ["Fp1", "Pz", "Fz"]
    from eeg_harness.pipeline.steps import Context, step_apply_ica
    from eeg_harness.core.store import JobStore
    from eeg_harness.core.objects import Plan
    import shutil

    store = JobStore(tmp_path / "runs")
    jid = "JOB-test"
    plan = Plan(jid, "synthetic", "test")
    store.create_job(plan)
    work = store.job_dir(jid) / "work"
    work.mkdir()
    ctx = Context(
        store,
        jid,
        plan,
        None,
        {"reference": "average", "reference_stage": "post_ica" if post else "pre_ica"},
        None,
        store.load_manifest(jid),
        work,
    )
    shutil.copyfile(tmp_path / "fixture_raw.fif", ctx.path("input_raw.fif"))
    shutil.copyfile(tmp_path / "fixture-ica.fif", ctx.path("fixture-ica.fif"))
    source = ctx.add_artifact("raw", "input_raw.fif", "fixture")
    store.activate(
        jid,
        "ica_fit",
        ctx.add_artifact(
            "ica_fit", "fixture-ica.fif", "ica", parents=[source.artifact_id]
        ),
    )
    cache = prepare_ica(raw, fit, picks, post_average=post)
    for ids in ([], [0], [0, 2]):
        store.activate(jid, "raw", source)
        ctx.state = {"removed_components": ids}
        step_apply_ica(ctx)
        expected = ctx.state.get("raw", raw)
        t = perf_counter_ns()
        got = cache.after(ids)
        elapsed = (perf_counter_ns() - t) / 1e6
        err = np.max(np.abs(got - expected.get_data(picks=picks)))
        print(f"post={post} removed={ids} max_uV={err*1e6:.4g} toggle_ms={elapsed:.4f}")
        assert err < 1e-14
        with mne.io.read_raw_fif(store.active_path(jid, "raw"), verbose=False) as saved:
            disk_err = np.max(abs(got - saved.get_data(picks=picks)))
        print(f"saved_fif_max_uV={disk_err*1e6:.4g}")
        assert disk_err < 1e-12


def test_trial_legal_actions():
    proposal = {"bad_trials": [0], "interpolate": {"1": ["Pz", "C3"]}}
    assert trial_payload(proposal, {1: ("repair", ["Pz"])}, 2) == {
        "bad_trials": [],
        "interpolate": {"1": ["Pz"]},
    }
    with pytest.raises(ValueError):
        trial_payload(proposal, {1: ("drop", [])}, 2)
    with pytest.raises(ValueError):
        trial_payload(proposal, {0: ("drop", [])}, 1)


def test_rule_detector_protects_sharp_neural_signal_and_static_preview():
    import mne
    from types import SimpleNamespace
    from eeg_harness.pipeline.strategies import RuleBasedDetector
    from eeg_harness.pipeline.steps import _source_preview
    rng = np.random.default_rng(23)
    t = np.arange(2000) / 100
    sharp = np.sin(2*np.pi*10*t)
    sharp[50::200] += 6
    eye = np.sin(2*np.pi*t)
    raw = mne.io.RawArray(np.array([rng.normal(size=len(t)), eye, eye]),
                          mne.create_info(["F7", "F8", "VEOG"], 100, ["eeg", "eeg", "eog"]), verbose=False)
    fit = SimpleNamespace(get_sources=lambda raw: SimpleNamespace(get_data=lambda: np.array([sharp, eye])))
    proposal = RuleBasedDetector().detect(raw, ica=fit)
    metrics = proposal.reasons["metrics"]
    assert metrics[0]["kurtosis"] > 8 and proposal.bad_ics == [1]
    fig = _source_preview(raw, fit, metrics, proposal.bad_ics)
    assert len(fig.axes) == 4 and all(len(ax.lines) == 1 for ax in fig.axes)


def test_ica_methods_at_two_channel_counts_and_threshold_comparison(monkeypatch):
    import mne
    import sys
    from types import SimpleNamespace
    from eeg_harness.pipeline.steps import _fit_ica
    from eeg_harness.pipeline.strategies import MneIcaLabelDetector
    from eeg_harness.application.derive import validate_patch
    for count in (8, 16):
        raw = mne.io.RawArray(np.random.default_rng(7).laplace(size=(count, 300)),
                              mne.create_info([f"Ch{i}" for i in range(count)], 100, "eeg"), verbose=False)
        for method in ("fastica", "infomax"):
            fit = _fit_ica(raw, {"method": method, "n_components": 4}, 7)
            assert fit.method == method and fit.n_components_ == 4
    monkeypatch.setitem(sys.modules, "mne_icalabel", SimpleNamespace(label_components=lambda *a, **kw:
                        {"labels": ["eye blink", "brain"], "y_pred_proba": [.8, .98]}))
    for threshold, expected in ((.75, [0]), (.9, [])):
        values = {"eye blink": threshold}
        validate_patch({"ica": {"method": "infomax", "artifact_detector": "mne_icalabel", "iclabel_thresholds": values}})
        assert MneIcaLabelDetector().detect(raw, ica=fit, thresholds=values).bad_ics == expected
