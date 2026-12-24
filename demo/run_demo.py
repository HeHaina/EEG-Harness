# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""端到端演示：自然语言 → 计划 → 执行 → 闸门 → 复核 → 统计 → 报告。

    python demo/run_demo.py

会在 runs/ 下生成一个完整 job，并可选择输出摘要。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eeg_harness.agent.planner import default_spec, parse_request  # noqa: E402
from eeg_harness.core.store import JobState, JobStore  # noqa: E402
from eeg_harness.pipeline.runner import Runner, create_job  # noqa: E402


def main() -> int:
    demo_dir = Path(os.environ.get("EEG_HARNESS_DEMO_DIR", ROOT / "demo")).resolve()
    store = JobStore(Path(os.environ.get("EEG_HARNESS_HOME", ROOT / "runs")).resolve())
    runner = Runner(store)
    text = (f'把 "{demo_dir / "data"}" 里的 EEG 按 P300 流程处理，'
            f"ICA 不确定的成分暂停让我确认，最后生成图表和报告草稿")
    parsed = parse_request(text)
    plan = parsed.to_plan(text)
    subj_path = demo_dir / "subject_measures.csv"
    # 统计步骤：合成被试 long-format 指标表 + 被试级宽表（关联与校正模型）
    for st in plan.steps:
        if st.name == "run_stats":
            st.params["metrics_path"] = str(demo_dir / "synthetic_metrics.csv")
            st.params["subject_table_path"] = str(subj_path)
    spec = default_spec()
    spec.subject_table = str(subj_path)
    spec.correlations = [
        {"x": "maintenance", "y": "prego_auc"},
        {"x": "maintenance", "y": "pmbr"},
    ]
    spec.additive = [{"dv": "maintenance", "covariates": ["sex"]}]
    create_job(store, plan, spec)
    print(f"[1] 计划已创建：{plan.job_id}")
    print(f"    intent={plan.intent}  profile={plan.profile_id}  steps={len(plan.steps)}  "
          f"gates={plan.requires_review}")

    job = runner.run(plan.job_id)
    print(f"[2] 执行到：{job['state']}  (当前步骤 {job['current_step']})")

    # 复核 ICA
    review = store.load_review(plan.job_id, "review_ica")
    if review:
        print(f"[3] ICA 提案：剔除 {review.proposal.get('remove')}")
        for c in review.evidence.get("components", [])[:4]:
            print(f"    成分 {c['component']:>2}  峰度={c['kurtosis']:>6.2f}  EOG={c['eog_corr']:.2f}  {c['label']}")
        review.decide("accept", "demo-user", note="演示：接受 agent 建议")
        store.save_review(review)
        job = runner.run(plan.job_id)
        print(f"[4] ICA 复核后执行到：{job['state']}  (当前步骤 {job['current_step']})")

    # 复核统计决策
    review = store.load_review(plan.job_id, "stats_decisions")
    if review:
        print(f"[5] 统计闸门提案：{review.proposal.get('action')}")
        review.decide("accept", "demo-user", note="演示：接受统计规格")
        store.save_review(review)
        job = runner.run(plan.job_id)
        print(f"[6] 统计复核后执行到：{job['state']}")

    # 复核报告签署
    review = store.load_review(plan.job_id, "report_final")
    if review:
        print(f"[6b] 报告闸门：{review.proposal.get('action')} → 签署")
        review.decide("accept", "demo-user", note="演示：报告草稿确认", applied={"status": "signed_off"})
        store.save_review(review)
        job = runner.run(plan.job_id)
        print(f"[6c] 签署后执行到：{job['state']}")

    snap = store.snapshot(plan.job_id)
    print(f"[7] 状态={snap['job']['state']}  artifacts={len(snap['manifest']['artifacts'])}")
    for a in snap["manifest"]["artifacts"]:
        print(f"    - {a['kind']:<8} {a['path']}")
    tr = snap["manifest"]["trace"]
    print(f"[8] trace: plan_hash={tr['plan_hash'][:12]} config_hash={tr['config_hash'][:12]} "
          f"spec_hash={tr['spec_hash'][:12]} decisions={tr['decisions']}")
    print(f"\n完成。打开界面：python -m eeg_harness.api.app  然后访问 http://127.0.0.1:8765")
    print(f"工作目录：{store.root}")
    return 0 if snap["job"]["state"] == JobState.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
