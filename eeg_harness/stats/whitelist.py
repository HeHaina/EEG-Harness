# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""统计白名单：只有通过独立参照验证的模型/设计组合才可执行（01_开发规格.md §9）。

不支持的组合明确报出能力缺口（needs_input/incompatible），不自动退化成两两 t 检验。
白名单项随 M4 数值对照扩充；每项须能指出对应参照测试。
"""
from __future__ import annotations

MAX_WITHIN = 3  # 对照测试覆盖到 3 个被试内因素（test_m4_stats / test_stats）
# tests/test_study_stats.py 对照 scipy 和 statsmodels。
STUDY_TESTS = frozenset({"one_sample_t", "welch_t"})


def check_design(spec) -> list[str]:
    """返回能力缺口列表；空列表 = 设计在白名单内。"""
    gaps: list[str] = []
    model = getattr(spec, "model", None)
    within = list(getattr(spec, "within", []) or [])
    between = list(getattr(spec, "between", []) or [])

    if model == "mixed_anova":
        if len(between) != 1:
            gaps.append(
                f"mixed_anova 仅支持恰好 1 个组间因子（收到 {len(between)} 个）；"
                "多组间因子（如 2×2 组间）设计未实现，不自动退化为两两比较")
        if len(within) > MAX_WITHIN:
            gaps.append(f"被试内因素 {len(within)} 个超过已验证上限 {MAX_WITHIN}")
        if not between:
            gaps.append("mixed_anova 需要至少 1 个组间因子；纯被试内请改用 rm_anova")
    elif model == "rm_anova":
        if len(within) > MAX_WITHIN:
            gaps.append(f"被试内因素 {len(within)} 个超过已验证上限 {MAX_WITHIN}")
    else:
        gaps.append(f"模型 {model} 未实现或未通过数值对照")
    return gaps
FEATURE_TESTS = frozenset({"cluster_permutation", "lmm"})
