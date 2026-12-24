# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import mne
from eeg_harness.pipeline.strategies import evoked_aggregator, artifact_detector


def epochs(data,names):
    return mne.EpochsArray(data,mne.create_info(names,100,"eeg"),tmin=-0.1,verbose=False)


def test_kde_robust_tail_flat_noise_and_scale():
    t=np.linspace(-1,1,37);x=np.tile(t,(9,2,1));x[-1,:,20:]+=100
    def run(x):
        return evoked_aggregator("kde").aggregate(epochs(x,["Fz","Cz"])).data
    np.testing.assert_allclose(run(x*1e-6)/1e-6,run(x),atol=1e-8)
    assert abs(run(x)[0,-1]-1)<0.01
    np.testing.assert_allclose(run(np.full_like(x,3.)),3.)


def test_autoreject_refuses_low_density_even_without_extra():
    with pytest.raises(ValueError,match="19"):
        artifact_detector("autoreject").detect(epochs=epochs(np.ones((6,2,20)),["C3","C4"]))


def test_review_bound_to_epochs_and_transform_matches_library(tmp_path):
    pytest.importorskip("autoreject")
    from autoreject import read_auto_reject
    from eeg_harness.core.objects import Plan,PlanStep
    from eeg_harness.core.store import JobStore
    from eeg_harness.pipeline.runner import Runner,create_job
    plan=Plan("JOB-ar","test","continue_epochs",profile_id="erp_default",
              input_root=str(tmp_path/"source-epo.fif"),parsed={"object_type":"epochs"},
              steps=[PlanStep("a","detect_epoch_artifacts",gate="review_autoreject"),PlanStep("b","apply_epoch_repairs")])
    names=mne.channels.make_standard_montage("standard_1020").ch_names[:20]
    x=np.random.default_rng(1).normal(0,1e-6,(30,20,41));x[1,0,16:22]+=1e-3;x[2,:,16:22]+=1e-3
    ep=epochs(x,names).set_montage("standard_1020")
    ep.save(plan.input_root,fmt="double",verbose=False)
    store=JobStore(tmp_path/"runs");create_job(store,plan); runner=Runner(store)
    job=runner.run(plan.job_id);assert job["state"]=="awaiting_review",job
    source=store.active_id(plan.job_id,"epochs"); rv=store.load_review(plan.job_id,"review_autoreject")
    assert rv.proposal["epochs_id"]==source and rv.proposal["interpolate"]
    manifest=store.load_manifest(plan.job_id);fit=manifest.by_kind("autoreject_fit")[0]
    model=read_auto_reject(str(store.job_dir(plan.job_id)/"work"/fit.path))
    expected=model.transform(ep)
    # A human decision about another version cannot be carried forward.
    from eeg_harness.pipeline.steps import Context
    from eeg_harness.pipeline.trial_review import apply_review
    ctx=Context(store,plan.job_id,plan,None,{},None,manifest,store.job_dir(plan.job_id)/"work")
    with pytest.raises(ValueError,match="人工"):apply_review(ctx)
    rv.decide("accept","user");store.save_review(rv)
    store.activate(plan.job_id,"epochs",fit)
    with pytest.raises(ValueError,match="stale_input"):apply_review(ctx)
    store.activate(plan.job_id,"epochs",manifest.get(source))
    job=runner.run(plan.job_id);assert job["state"]=="completed",job
    actual=mne.read_epochs(store.active_path(plan.job_id,"epochs"),preload=True,verbose=False)
    np.testing.assert_array_equal(actual.selection,expected.selection)
    np.testing.assert_allclose(actual.get_data(),expected.get_data(),atol=1e-12)
    assert store.active_id(plan.job_id,"epochs")!=source
