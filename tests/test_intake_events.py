# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json

import mne
import numpy as np

from eeg_harness.pipeline.intake import inspect
from eeg_harness.pipeline.steps import Context, step_epochs
from eeg_harness.core.objects import Plan
from eeg_harness.core.store import JobStore


def recording(markers):
    raw=mne.io.RawArray(np.zeros((1,24000)),mne.create_info(["Cz"],1000,"eeg"),
                        first_samp=400,verbose=False)
    raw.set_annotations(mne.Annotations([s for s,c in markers],[.01 if c.startswith("BAD") else 0 for s,c in markers],
                                        [c for s,c in markers]))
    return raw


def segment(tmp, markers, mapping, rules=()):
    raw=recording(markers)
    evidence=inspect(raw);jobs=JobStore(tmp);plan=Plan("JOB-test","test","test")
    jobs.create_job(plan);work=jobs.job_dir(plan.job_id)/"work";work.mkdir(exist_ok=True)
    (work/"input_evidence.json").write_text(json.dumps(evidence),encoding="utf8")
    decision=dict(source="annotations",conditions=mapping,drop=[],rename={},rules=list(rules))
    ctx=Context(jobs,plan.job_id,plan,None,dict(confirmed_intake=decision,epoch=dict(tmin=-.2,tmax=.8)),None,
                jobs.load_manifest(plan.job_id),work)
    ctx.state["raw"]=raw
    qc=step_epochs(ctx)
    art=ctx.manifest.by_kind("epochs")[0];assert art.meta==qc
    return qc,mne.read_epochs(work/art.path,verbose=False)


def test_short_intervals_and_gaps():
    evidence=inspect(recording([(1,"11"),(1.01,"11"),(1.06,"101"),(20,"error")]))
    isi=evidence["isi"]["annotations"]
    assert isi["min_isi_ms"]==10 and isi["median_isi_ms"]==50 and isi["bounce_pairs"]==1
    assert isi["large_gaps_s"]==[dict(from_sample=1460,to_sample=20400,seconds=18.94)]
    assert evidence["counts"]["annotations"]["error"]==1


def test_overlapping_epochs_keep_anchor_conditions(tmp_path):
    qc,ep=segment(tmp_path,[(.9,"0"),(1,"11"),(1.45,"101"),(1.6,"21")],{"Face":["11"],"Building":["21"]})
    assert qc["anchor_isi"]["overlap_pairs"]==1 and qc["n_epochs"]==2
    assert ep.metadata.eh_condition_ids.map(json.loads).tolist()==[["Face"],["Building"]]
    assert ep.events[:,0].tolist()==[1400,2000]


def test_response_pairs_only_once_and_inside_trial(tmp_path):
    rule=dict(name="Correct",anchor=["11"],follow=["101"],response_codes=["101","102"],
              window_s=[.2,1.2],stop_at=["1","2"],mode="first")
    markers=[(1,"11"),(1.4,"101"),(3,"11"),(4.5,"101"),(6,"11"),(6.4,"102"),(6.5,"101"),
             (8,"11"),(8.5,"1"),(8.7,"101"),(10,"11"),(10.1,"101"),(10.4,"101"),
             (12,"11"),(12.35,"other"),(12.9,"101")]
    qc,ep=segment(tmp_path,markers,{"Face":["11"]},[rule])
    details=[json.loads(v)["Correct"] for v in ep.metadata.response_pairs]
    assert [v["status"] for v in details]==["matched","timeout","wrong","trial_boundary","early","matched"]
    assert details[-1]["rt_ms"]==900 and details[2]["response_code"]=="102"
    assert ep.metadata["rt_ms"].iloc[-1]==900 and ep.metadata["response_code"].iloc[2]=="102"
    assert qc["condition_counts"]=={"Face":6,"Correct":2} and qc["excluded_before_epoching"]==0
    qc,_=segment(tmp_path/"rules-only",markers,{},[rule])
    assert qc["candidate_anchors"]==6 and qc["excluded_before_epoching"]==4 and qc["n_epochs"]==2


def test_drop_ledger_preserves_boundary_and_bad_reasons(tmp_path):
    qc,ep=segment(tmp_path,[(.05,"11"),(1,"11"),(2,"11"),(2.2,"BAD_manual")],{"Face":["11"]})
    assert qc["drop_reasons"]=={"NO_DATA":1,"BAD_manual":1}
    assert qc["n_anchor_events"]==len(ep)+sum(qc["drop_reasons"].values())==3


def test_previous_namespaced_epochs_keep_memberships_and_trial_ids():
    import mne
    import numpy as np
    import pandas as pd
    from eeg_harness.measures.erp import select_condition, trial_ids
    from eeg_harness.pipeline.overlap_epochs import list_conditions

    metadata = pd.DataFrame({
        "previous_condition_ids": ['["A", "B"]', '["B"]'],
        "previous_event_uid": ["anchor-a", "anchor-b"],
    })
    epochs = mne.EpochsArray(
        np.zeros((2, 1, 10)), mne.create_info(["Cz"], 100, "eeg"),
        event_id={"source": 1}, metadata=metadata, verbose=False,
    )
    assert list_conditions(epochs) == ["A", "B"]
    assert trial_ids(select_condition(epochs, "A"), "record") == ["anchor-a"]
    assert trial_ids(select_condition(epochs, "B"), "record") == ["anchor-a", "anchor-b"]


def test_false_positions_fall_back_without_renaming_channels():
    from eeg_harness.intake.profiler import profile_source
    from eeg_harness.pipeline.intake import apply
    from eeg_harness.desktop.viewers import topomap_inputs

    names = ["FP1-REF", "Fp2-A1", "OZ-LE", "Unknown", "HEOG_left", "VEOG_lower"]
    for fill, status in [(np.nan, "all_nan"), (0., "all_zero"), (.03, "coincident")]:
        raw = mne.io.RawArray(np.ones((6, 200)), mne.create_info(names, 100, "eeg"), verbose=False)
        for ch in raw.info["chs"]:
            ch["loc"][:3] = fill
        raw.set_annotations(mne.Annotations([.5], [0], ["1"]))
        assert profile_source(raw)["coord_status"] == status
        evidence = inspect(raw)
        assert evidence["coord_status"] == status
        info, values = topomap_inputs(raw.info, np.arange(6))
        assert info.ch_names == names[:3] and values.tolist() == [0, 1, 2]
        apply(raw, evidence, dict(source="annotations", conditions={"A": [1]}, rename={}, drop=[]))
        assert evidence["applied_coordinates"]["unmatched_channels"] == ["Unknown"]
        assert evidence["applied_coordinates"]["coord_source"] == "standard_1020"
        assert raw.ch_names == names
        assert raw.get_channel_types()[-2:] == ["eog", "eog"]


def test_auxiliary_channels_excluded_from_reference_and_metrics(tmp_path):
    import pandas as pd
    from eeg_harness.pipeline.intake import suggested, apply
    from eeg_harness.pipeline.steps import step_metrics

    names = ["O1", "O2", "F7", "F8", "HEOG_left", "VEOG_lower", "ECG", "EMG", "STI 014",
             "Photic", "StimERP", "pack_check", "Dead", "NaNs"]
    data = np.random.default_rng(9).normal(scale=1e-5, size=(len(names), 200))
    data[8] = 0
    data[8, 50:52] = 1
    data[-2] = 0
    data[-1] = np.nan
    raw = mne.io.RawArray(data.copy(), mne.create_info(names, 100, "eeg"), verbose=False)
    evidence = inspect(raw)
    assert evidence["counts"]["stim:STI 014"] == {"1": 1}
    decision = suggested(evidence, {})
    assert set(decision["drop"]) == set(names[8:])
    decision["conditions"] = {"A": [1]}
    apply(raw, evidence, decision)
    assert raw.get_channel_types() == ["eeg"] * 4 + ["eog", "eog", "ecg", "emg"]
    raw.info["bads"] = ["F8"]
    raw.set_eeg_reference("average", verbose=False)
    np.testing.assert_allclose(raw.get_data()[:3], data[:3] - data[:3].mean(axis=0), atol=1e-15)
    np.testing.assert_array_equal(raw.get_data()[4:], data[4:8])
    epochs = mne.EpochsArray(raw.get_data()[None], raw.info, event_id={"A": 1}, verbose=False)
    jobs = JobStore(tmp_path)
    plan = Plan("JOB-test", "test", "test")
    jobs.create_job(plan)
    ctx = Context(jobs, plan.job_id, plan, None, {}, None, jobs.load_manifest(plan.job_id), tmp_path)
    ctx.state["epochs"] = epochs
    step_metrics(ctx)
    assert set(pd.read_csv(tmp_path / "metrics.csv")["channel"]) == set(names[:3])


def test_quiet_opening_is_not_a_dead_channel():
    from eeg_harness.pipeline.intake import suggested
    data = np.zeros((1, 1200))
    data[0, -1] = 1e-6
    raw = mne.io.RawArray(data, mne.create_info(["Cz"], 100, "eeg"), verbose=False)
    assert suggested(inspect(raw), {})["drop"] == []


def test_pair_rules_only_produce_named_difference_wave(tmp_path):
    import pandas as pd
    import pytest
    from eeg_harness.pipeline.intake import validate
    from eeg_harness.pipeline.steps import step_describe_contrast
    rules = [dict(name=name, anchor=[anchor], follow=["9"], window_s=[.1, .6])
             for name, anchor in [("A", "1"), ("B", "2")]]
    markers = [(1, "1"), (1.3, "9"), (3, "2"), (3.3, "9")]
    decision = dict(source="annotations", conditions={}, rules=rules, rename={}, drop=[],
                    contrast=dict(name="A minus B", conditions=["A", "B"]))
    evidence = inspect(recording(markers))
    validate(decision, evidence)
    with pytest.raises(ValueError):
        validate({**decision, "contrast": dict(name="invalid", conditions=["A", "A"])}, evidence)
    _, epochs = segment(tmp_path, markers, {}, rules)
    epochs._data[0] += 2e-6
    jobs = JobStore(tmp_path)
    plan = jobs.load_plan("JOB-test")
    work = jobs.job_dir(plan.job_id) / "work"
    ctx = Context(jobs, plan.job_id, plan, None, {"confirmed_intake": decision}, None,
                  jobs.load_manifest(plan.job_id), work)
    ctx.state["epochs"] = epochs
    ctx.state["epochs_artifact"] = jobs.active_id(plan.job_id, "epochs")
    result = step_describe_contrast(ctx)
    assert result["name"] == "A minus B" and result["n_trials"] == [1, 1]
    table = ctx.manifest.by_kind("table")[-1]
    np.testing.assert_allclose(pd.read_csv(work / table.path).difference_uv, 2.)


def test_continuous_preprocessing_respects_plan_scope():
    import pytest
    from eeg_harness.pipeline.intake import apply

    raw = recording([(1, "11"), (2, "BAD_motion")])
    evidence = inspect(raw)
    decision = dict(source="continuous", conditions={}, drop=[], rename={})
    with pytest.raises(ValueError):
        apply(raw, evidence, decision)
    apply(raw, evidence, decision, allow_continuous=True)
    assert list(raw.annotations.description) == ["BAD_motion"]
