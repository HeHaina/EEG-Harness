# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""M4 数值对照：用 scipy 恒等式做独立参照（不依赖被测函数自身推导）。

恒等式（1 自由度效应，混合设计 S(G) 误差）：
  组别 × 被试内交互 F(1) == scipy ttest_ind(score_A, score_B, equal_var=True).t²
  被试内主效应 F(1)（均衡组）== scipy ttest_1samp(all_scores, 0).t²
  2×2 纯被试内交互 F(1) == scipy ttest_1samp(interaction_score, 0).t²
其中 score 为每被试的对比得分（helmert 对比矩阵作用在 cell 均值上）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eeg_harness.stats import mixed_anova, rm_anova
from eeg_harness.stats.whitelist import check_design


def _mixed_2within(n_per_group=20, effect=0.5, interaction=0.6, seed=13):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(2 * n_per_group):
        g = "A" if i < n_per_group else "B"
        base = rng.normal(0, 1) + (0.4 if g == "B" else 0)
        for w in ("early", "late"):
            v = base + (effect if w == "late" else 0) + rng.normal(0, 0.5)
            if g == "B" and w == "late":
                v += interaction
            rows.append({"sid": f"S{i:02d}", "group": g, "window": w, "value": float(v)})
    return pd.DataFrame(rows)


def _subject_scores(df, dv, subject, factors):
    """每被试 cell 均值宽表 → numpy 矩阵（行=被试，列按 factors 展平）。"""
    cells = df.groupby([subject] + list(factors), sort=False)[dv].mean().unstack(list(factors))
    return cells


def test_whitelist_accepts_verified_and_rejects_unsupported():
    from eeg_harness.agent.planner import default_spec

    spec = default_spec()                       # 1 组间 × 3 被试内
    assert check_design(spec) == []
    spec2 = default_spec()
    spec2.between = ["group", "site"]
    gaps = check_design(spec2)
    assert gaps and "多组间" in gaps[0] and "退化" in gaps[0]
    spec3 = default_spec()
    spec3.model = "ttest"
    assert check_design(spec3) and "未实现" in check_design(spec3)[0]


def test_mixed_interaction_matches_independent_welch_no_pooled_t():
    df = _mixed_2within()
    out = mixed_anova(df, "value", "sid", ["group"], ["window"], correction="none")
    cells = _subject_scores(df, "value", "sid", ["window"])
    score = (cells["early"] - cells["late"]) / np.sqrt(2)      # helmert(2) 对比得分
    # 组别对齐
    grp = df.drop_duplicates("sid").set_index("sid")["group"]
    score_A = score[[grp[s] == "A" for s in score.index]].to_numpy()
    score_B = score[[grp[s] == "B" for s in score.index]].to_numpy()
    t_ind = stats.ttest_ind(score_A, score_B, equal_var=True).statistic
    row = out[(out["kind"] == "interaction")]
    assert len(row) == 1
    assert float(row["F"].iloc[0]) == pytest.approx(float(t_ind) ** 2, rel=1e-8)


def test_mixed_within_main_matches_independent_onesample_t():
    df = _mixed_2within(effect=0.8, interaction=0.0)
    out = mixed_anova(df, "value", "sid", ["group"], ["window"], correction="none")
    cells = _subject_scores(df, "value", "sid", ["window"])
    score = ((cells["early"] - cells["late"]) / np.sqrt(2)).to_numpy()
    sids = cells.index.to_numpy()
    grp = df.drop_duplicates("sid").set_index("sid")["group"]
    g = np.array([grp[s] for s in sids])
    # S(G)：组内合并方差（误差项），不含组间差异
    ss_err = sum(((score[g == k] - score[g == k].mean()) ** 2).sum() for k in np.unique(g))
    s_p2 = ss_err / (len(score) - len(np.unique(g)))
    c = np.mean([score[g == k].mean() for k in np.unique(g)])   # 组均值等权平均
    gk = len(np.unique(g))
    F_ref = (c ** 2 * gk ** 2 / np.sum([1.0 / (g == k).sum() for k in np.unique(g)])) / s_p2
    row = out[(out["kind"] == "within") & (out["effect"] == "window")]
    assert float(row["F"].iloc[0]) == pytest.approx(float(F_ref), rel=1e-8)
    # 均衡组时等价于"以合并方差为分母的单样本 t"的平方
    t1 = c / np.sqrt(s_p2 / len(score))
    assert float(row["F"].iloc[0]) == pytest.approx(float(t1) ** 2, rel=1e-8)


def test_rm_2x2_interaction_matches_independent_onesample_t():
    rng = np.random.default_rng(21)
    rows = []
    for i in range(25):
        base = rng.normal(0, 1)
        for a in ("A1", "A2"):
            for b in ("B1", "B2"):
                v = base + 0.3 * (a == "A2") + 0.2 * (b == "B2") \
                    + 0.7 * ((a == "A2") and (b == "B2")) + rng.normal(0, 0.4)
                rows.append({"sid": f"S{i:02d}", "fa": a, "fb": b, "value": float(v)})
    df = pd.DataFrame(rows)
    out = rm_anova(df, "value", "sid", ["fa", "fb"], correction="none")
    cells = _subject_scores(df, "value", "sid", ["fa", "fb"])
    score = (cells[("A1", "B1")] - cells[("A1", "B2")]
             - cells[("A2", "B1")] + cells[("A2", "B2")]) / 2.0
    t1 = stats.ttest_1samp(score.to_numpy(), 0.0).statistic
    row = out[out["effect"] == "fa × fb"]
    assert float(row["F"].iloc[0]) == pytest.approx(float(t1) ** 2, rel=1e-8)


def test_run_spec_raises_capability_gap_not_ttests(tmp_path):
    from eeg_harness.agent.planner import default_spec
    from eeg_harness.stats import run_spec

    df = _mixed_2within()
    spec = default_spec()
    spec.between = ["group", "site"]
    df2 = df.copy()
    df2["site"] = "S1"
    with pytest.raises(ValueError) as ei:
        run_spec(df2, spec)
    assert "能力缺口" in str(ei.value) and "退化" in str(ei.value)
