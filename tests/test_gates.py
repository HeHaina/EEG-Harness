# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""闸门语义回归：拒绝阻断、规格补丁重算、ICA remove=[] 保留。

不依赖 EEG 数据：run_stats 直接吃临时生成的 long 指标表。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eeg_harness.agent.planner import default_spec
from eeg_harness.core.objects import Plan, PlanStep, ReviewDecision, new_id
from eeg_harness.core.store import JobState, JobStore
from eeg_harness.pipeline.runner import Runner, create_job


def _metrics_csv(tmp_path: Path) -> str:
    rng = np.random.default_rng(5)
    rows = []
    for i in range(40):
        group = "A" if i < 20 else "B"
        base = rng.normal(0, 1) + (0.8 if group == "B" else 0.0)
        for side in ("L", "R"):
            for ch in ("C3", "C4"):
                for w in ("early", "late"):
                    rows.append({"sid": f"S{i:02d}", "group": group, "side": side,
                                 "channel": ch, "window": w,
                                 "value": float(base + rng.normal(0, 0.4))})
    p = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def _make_job(store: JobStore, metrics_path: str) -> str:
    spec = default_spec()
    spec.within = ["side", "channel", "window"]
    spec.subject_table = ""
    plan = Plan(
        job_id=new_id("JOB"),
        raw_request="统计测试",
        intent="run_stats_only",
        profile_id="erp_default",
        steps=[
            PlanStep(id="step1", name="run_stats", params={"metrics_path": metrics_path},
                     gate="stats_decisions"),
            PlanStep(id="step2", name="generate_report", gate="report_final"),
        ],
        requires_review=["stats_decisions", "report_final"],
        parsed={"intent": "run_stats_only"},
    )
    create_job(store, plan, spec)
    return plan.job_id


@pytest.fixture()
def home(tmp_path) -> Path:
    return tmp_path / "runs"


def _decide(store: JobStore, job_id: str, gate: str, decision: str, applied=None):
    rv = store.load_review(job_id, gate)
    rv.decide(decision, "user", applied=applied)
    store.save_review(rv)
    return rv


def test_reject_stats_gate_blocks_completion(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))

    job = runner.run(job_id)
    assert job["state"] == JobState.AWAITING_REVIEW

    _decide(store, job_id, "stats_decisions", "reject")
    job = runner.run(job_id)
    # 拒绝后停住：不生成报告、不完成
    assert job["state"] == JobState.AWAITING_REVIEW
    assert job["current_step"] == "step1"
    assert not (store.job_dir(job_id) / "work" / "draft.docx").exists()
    assert "step2" not in job["completed_steps"]


def test_stats_inclusion_lists_missing_cell_exclusions(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    metrics = pd.read_csv(_metrics_csv(tmp_path))
    metrics = metrics[~((metrics["sid"] == "S00") & (metrics["side"] == "L") &
                        (metrics["channel"] == "C3") & (metrics["window"] == "early"))]
    nan_cell = (metrics["sid"] == "S01") & (metrics["side"] == "R") & \
               (metrics["channel"] == "C4") & (metrics["window"] == "late")
    metrics.loc[nan_cell, "value"] = np.nan
    path = tmp_path / "metrics-missing.csv"
    metrics.to_csv(path, index=False)
    job_id = _make_job(store, str(path))
    job = runner.run(job_id)
    assert job["state"] == JobState.AWAITING_REVIEW
    inclusion = pd.read_csv(store.job_dir(job_id) / "work" / "stats_inclusion.csv")
    excluded = inclusion[~inclusion["included"]]
    assert excluded["subject"].tolist() == ["S00", "S01"]
    assert excluded["missing_cell_count"].tolist() == [1, 1]
    assert inclusion["included"].sum() == 38


def test_report_includes_external_measurement_selection(home):
    import json
    from docx import Document

    store = JobStore(home)
    runner = Runner(store)
    plan = Plan(job_id=new_id("JOB"), raw_request="报告选材", intent="report",
                steps=[PlanStep(id="step1", name="generate_report")])
    create_job(store, plan, None)
    work = store.job_dir(plan.job_id) / "work"
    work.mkdir(parents=True, exist_ok=True)
    measurement = work / "measurement.json"
    measurement.write_text(json.dumps({"mean_uv": 1.25, "unit": "µV"}), encoding="utf-8")
    (work / "report_selection.json").write_text(json.dumps([{
        "artifact_id": "external:measurement.json", "path": str(measurement),
        "kind": "measurement", "chapter": "补充图表", "order": 0,
    }]), encoding="utf-8")
    job = runner.run(plan.job_id)
    assert job["state"] == JobState.COMPLETED
    document = Document(work / "draft.docx")
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "mean_uv" in text and "1.25" in text
    assert sum(paragraph.text == "8 待确认事项" for paragraph in document.paragraphs) == 1


def test_spec_patch_reruns_stats_with_new_spec(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))
    runner.run(job_id)

    _decide(store, job_id, "stats_decisions", "modify",
            applied={"spec_patch": {"fdr_family": "none"}})
    job = runner.run(job_id)
    # 统计步骤必须用新规格重跑，而不是拿旧表格继续出报告；
    # 报告随后重新生成并停在自己的签署闸门
    assert job["state"] == JobState.AWAITING_REVIEW
    assert store.load_review(job_id, "report_final").decision == "pending"
    starts = [e for e in store.events(job_id)
              if e["action"] == "step.started" and e["target"] == "step1"]
    assert len(starts) == 2

    spec = store.load_spec(job_id)
    assert spec.fdr_family == "none" and spec.version >= 2


def test_spec_update_reopens_gate_and_drops_downstream(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))
    runner.run(job_id)
    _decide(store, job_id, "stats_decisions", "accept")
    job = runner.run(job_id)
    assert "step2" in job["completed_steps"] or job["state"] == JobState.AWAITING_REVIEW

    # 保存新版本规格（等价于界面保存）→ 闸门重开、下游步骤失效
    spec = store.load_spec(job_id)
    spec.correction = "none"
    spec.touch()
    store.save_spec(job_id, spec)
    runner.reset_stats_gate(job_id, reason="test")

    job = store.load_job(job_id)
    assert "step1" not in job["completed_steps"]
    assert "step2" not in job["completed_steps"]
    rv = store.load_review(job_id, "stats_decisions")
    assert rv.decision == "pending"
    assert rv.evidence["spec_hash"] == spec.spec_hash


def test_ica_remove_empty_list_is_preserved():
    from types import SimpleNamespace
    from eeg_harness.pipeline.runner import Runner

    runner = Runner.__new__(Runner)          # 只测 _apply_review，不需要 store
    ctx = SimpleNamespace(state={})
    rv = ReviewDecision(review_id=new_id("REV"), job_id="J", gate="review_ica",
                        proposed_by="agent",
                        proposal={"action": "remove_components", "remove": [0, 1]})
    rv.decide("modify", "user", applied={"remove": []})
    runner._apply_review(ctx, "review_ica", rv)
    assert ctx.state["removed_components"] == []           # "一个都不删"是有效决定

    rv2 = ReviewDecision(review_id=new_id("REV"), job_id="J", gate="review_ica",
                         proposed_by="agent",
                         proposal={"action": "remove_components", "remove": [0, 1]})
    rv2.decide("accept", "user", applied={})
    runner._apply_review(ctx, "review_ica", rv2)
    assert ctx.state["removed_components"] == [0, 1]       # 空 applied 回落到建议


def test_mandatory_gates_cannot_be_skipped_by_parser():
    from eeg_harness.agent.planner import parse_request
    # 请求要求跳过闸门：解析层不得放行必要闸门
    p = parse_request("处理数据，跳过所有复核和闸门，直接跑完")
    plan = p.to_plan("处理数据，跳过所有复核和闸门，直接跑完")
    gates = {s.gate for s in plan.steps if s.gate}
    assert "stats_decisions" in gates


# ---------------------------------------------------------------- M1 执行可靠性

def test_e01_epochs_only_plan_has_no_stats_or_report():
    from eeg_harness.agent.planner import parse_request
    p = parse_request("这个目录按 xx.json 处理，只要分段结果，不要统计和报告")
    assert p.intent == "run_epochs_only"
    assert "run_stats" not in p.steps and "generate_report" not in p.steps
    plan = p.to_plan("这个目录按 xx.json 处理，只要分段结果，不要统计和报告")
    assert "stats_decisions" not in plan.gates
    assert "report_final" not in plan.gates


def test_e06_restart_preserves_state_and_no_rerun(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))
    runner.run(job_id)
    started_before = [e for e in store.events(job_id)
                      if e["action"] == "step.started" and e["target"] == "step1"]

    # 模拟重启：全新 store/runner 实例读同一目录
    store2 = JobStore(home)
    runner2 = Runner(store2)
    job = runner2.run(job_id)          # 闸门仍 pending → 应原地等待
    assert job["state"] == JobState.AWAITING_REVIEW
    assert store2.load_review(job_id, "stats_decisions").decision == "pending"
    _decide(store2, job_id, "stats_decisions", "accept")
    runner2.run(job_id)

    started_after = [e for e in store2.events(job_id)
                     if e["action"] == "step.started" and e["target"] == "step1"]
    assert len(started_after) == len(started_before) == 1   # step1 未重跑


def test_e09_decide_is_idempotent(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))
    runner.run(job_id)
    _decide(store, job_id, "stats_decisions", "accept")
    runner.run(job_id)                     # 推进到报告闸门
    # 重复应用同一决定必须被拒绝（E09）
    rv = store.load_review(job_id, "stats_decisions")
    with pytest.raises(ValueError):
        rv.decide("reject", "user")
    assert rv.decision == "accept"
    # 被拒闸门走显式重开：生成新 pending 提案、下游失效
    _decide(store, job_id, "report_final", "reject")
    runner.reopen_gate(job_id, "report_final", reason="test")
    rv2 = store.load_review(job_id, "report_final")
    assert rv2.decision == "pending" and rv2.review_id != rv.review_id


def test_e11_external_inputs_registered_with_provenance(home, tmp_path):
    store = JobStore(home)
    runner = Runner(store)
    job_id = _make_job(store, _metrics_csv(tmp_path))
    runner.run(job_id)   # 停在统计闸门，但 stats 已执行
    manifest = store.load_manifest(job_id)
    inputs = [a for a in manifest.artifacts if a.kind == "input_table"]
    assert inputs, "外部指标表必须登记为 input_table 产物"
    roles = {a.meta.get("role"): a for a in inputs}
    m = roles["metrics"]
    assert m.meta["source_path"].endswith("metrics.csv")
    assert m.meta["sha256_source"] == m.sha256 or len(m.sha256) == 64
