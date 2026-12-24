# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from eeg_harness.core.objects import (
    AnalysisSpec,
    Artifact,
    ArtifactManifest,
    Event,
    Plan,
    PlanStep,
    ReviewDecision,
    new_id,
    now_iso,
    object_hash,
)
from eeg_harness.core.store import JobState, JobStore


def make_plan() -> Plan:
    return Plan(
        job_id=new_id("JOB"),
        raw_request="跑一遍 P300",
        intent="run_erp_pipeline",
        steps=[PlanStep("step1", "discover_records"), PlanStep("step2", "ica_review", gate="review_ica")],
        requires_review=["review_ica"],
    )


def test_plan_roundtrip_and_hash():
    p = make_plan()
    d = p.to_dict()
    q = Plan.from_dict(d)
    assert q.job_id == p.job_id
    assert q.steps[0].name == "discover_records"
    assert q.plan_hash == p.plan_hash
    assert q.gates == ["review_ica"]


def test_plan_hash_changes_with_content():
    p1, p2 = make_plan(), make_plan()
    p2.steps[0].name = "preprocess"
    assert p1.plan_hash != p2.plan_hash


def test_spec_validate_and_freeze():
    s = AnalysisSpec(spec_id="SPEC-1", between=["group"], within=["window"], model="mixed_anova")
    assert s.validate() == []
    bad = AnalysisSpec(spec_id="SPEC-2", between=[], within=["window"], model="mixed_anova")
    assert bad.validate()
    h0 = s.spec_hash
    s.touch()
    assert s.version == 2 and s.spec_hash != h0
    s.freeze("tester")
    assert s.is_frozen and s.frozen_by == "tester"


def test_review_decision_lifecycle():
    r = ReviewDecision(review_id="REV-1", job_id="JOB-1", gate="review_ica",
                       proposal={"remove": [1, 2]})
    assert r.decision == "pending"
    r.decide("accept", "u", note="ok", applied={"remove": [1]})
    assert r.decision == "accept" and r.applied["remove"] == [1]
    with pytest.raises(ValueError):
        r.decide("maybe", "u")


def test_store_job_lifecycle(tmp_path):
    store = JobStore(tmp_path)
    plan = make_plan()
    job = store.create_job(plan)
    assert store.exists(plan.job_id)
    assert job["state"] == JobState.CREATED

    store.save_spec(plan.job_id, AnalysisSpec(spec_id="S1", between=["group"], within=["window"]))
    assert store.load_spec(plan.job_id).spec_id == "S1"

    store.save_review(ReviewDecision(review_id="R1", job_id=plan.job_id, gate="review_ica"))
    assert store.load_review(plan.job_id, "review_ica").review_id == "R1"

    man = ArtifactManifest(job_id=plan.job_id)
    man.add(Artifact(artifact_id="A1", kind="figure", path="erp.png", sha256="x"))
    store.save_manifest(man)
    assert store.load_manifest(plan.job_id).get("A1").kind == "figure"

    store.append_event(Event(now_iso(), plan.job_id, "system", "hello"))
    assert store.events(plan.job_id)[-1]["action"] == "hello"

    snap = store.snapshot(plan.job_id)
    for key in ("job", "plan", "spec", "manifest", "reviews", "events"):
        assert key in snap


def test_store_list_jobs(tmp_path):
    store = JobStore(tmp_path)
    ids = [store.create_job(make_plan())["job_id"] for _ in range(3)]
    listed = [j["job_id"] for j in store.list_jobs()]
    assert set(listed) == set(ids)


def test_atomic_save_retries_and_preserves_previous_file(tmp_path, monkeypatch):
    from eeg_harness.core import store
    from eeg_harness.core.vault import Vault

    vault = Vault(tmp_path)
    replace = store.os.replace
    attempts = []

    def busy_twice(src, dst):
        attempts.append(src)
        if len(attempts) < 3:
            raise PermissionError(5, "busy")
        replace(src, dst)

    monkeypatch.setattr(store.os, "replace", busy_twice)
    vault._save({"subject": {"test": "synthetic"}})
    assert len(attempts) == 3 and vault._load()["subject"]["test"] == "synthetic"
    assert not list(tmp_path.glob("*.tmp"))

    def always_busy(src, dst):
        raise PermissionError(5, "busy")

    monkeypatch.setattr(store.os, "replace", always_busy)
    monkeypatch.setattr(store.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        vault._save({})
    assert vault._load()["subject"]["test"] == "synthetic"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_job_writes_do_not_interleave(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from eeg_harness.core.store import JobStore

    path = tmp_path / "job.json"

    def write(index):
        JobStore._write_json(path, {"writer": index, "values": [index] * 500})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(48)))
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["values"] == [result["writer"]] * 500
    assert list(tmp_path.iterdir()) == [path]
