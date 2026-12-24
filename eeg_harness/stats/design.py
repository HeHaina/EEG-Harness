# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""统计设计层：cell 构造、对比矩阵、Greenhouse–Geisser epsilon。

这里不依赖 SPSS，也不假装能复现所有软件；实现的数学口径写清楚，
并用 tests/test_stats.py 与 statsmodels AnovaRM 交叉验证。
"""
from __future__ import annotations

from itertools import combinations, product
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ..i18n import tr

SUBJECT = "__subject__"


def _levels(df: pd.DataFrame, col: str) -> list:
    vals = df[col].dropna().unique().tolist()
    try:
        return sorted(vals)
    except TypeError:
        return list(vals)


def build_cells(df: pd.DataFrame, within: Sequence[str]) -> tuple[list[tuple], pd.DataFrame]:
    """把 long-format 数据聚合成 subject × cell 均值矩阵。

    返回 (cells, M)：cells 是 within 因子的有序组合；M 行=被试，列=cell，值=均值。
    缺失 cell 的人群会被剔除（混合设计要求完整设计）。
    """
    if not within:
        raise ValueError(tr("build_cells 需要至少一个 within 因子"))
    levels = [_levels(df, f) for f in within]
    cells = list(product(*levels))
    dv = df.attrs.get("dv", "value")
    grouped = df.groupby([SUBJECT] + list(within), sort=False)[dv].mean()

    subjects = sorted(df[SUBJECT].unique().tolist())
    data: dict[tuple, list[float]] = {c: [] for c in cells}
    for s in subjects:
        for cell in cells:
            key = (s,) + cell if len(within) > 1 else (s, cell[0])
            data[cell].append(float(grouped.get(key, np.nan)))
    M = pd.DataFrame(data, index=subjects)
    complete = M.dropna(axis=0, how="any")
    return cells, complete


def helmert(k: int) -> np.ndarray:
    """(k-1, k) 的标准正交对比矩阵（每个主效应 1 个自由度一行）。"""
    m = np.zeros((k - 1, k))
    for i in range(k - 1):
        m[i, : i + 1] = 1.0 / (i + 1)
        m[i, i + 1] = -1.0
    # 行归一化，保证行数为正交单位行
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / norms


def averaging(k: int) -> np.ndarray:
    """(1, k) 的求均值行，用于把未涉及的因子边际化。"""
    return np.ones((1, k)) / np.sqrt(k)


def effect_contrasts(within: Sequence[str], levels: dict[str, list], effect: Sequence[str]) -> np.ndarray:
    """构造某个 within 效应的对比矩阵 C（r × p，行正交归一）。

    effect 由 within 的子集构成；不在 effect 中的因子用 averaging 边际化。
    这是多因子被试内效应（主效应/交互）的标准构造。
    """
    mats = []
    for f in within:
        k = len(levels[f])
        mats.append(helmert(k) if f in effect else averaging(k))
    C = mats[0]
    for m in mats[1:]:
        C = np.kron(C, m)
    # 数值上保证行单位化
    norms = np.linalg.norm(C, axis=1, keepdims=True)
    return C / norms


def all_within_effects(within: Sequence[str]) -> list[tuple[str, ...]]:
    """枚举 within 设计的所有效应：主效应 + 2 阶及以上交互，按阶数排序。

    效应是因子的无序子集（side × channel 与 channel × side 是同一个效应），
    必须用组合而不是排列，否则同一效应会以不同因子顺序重复出现。
    """
    effects: list[tuple[str, ...]] = []
    for r in range(1, len(within) + 1):
        for combo in combinations(within, r):
            effects.append(combo)
    order = {f: i for i, f in enumerate(within)}
    effects.sort(key=lambda e: (len(e), [order[f] for f in e]))
    return effects


def gg_epsilon(C: np.ndarray, S: np.ndarray) -> float:
    """Greenhouse–Geisser epsilon。

    ε = (tr(CSC'))² / (r · tr((CSC')²))，截断到 [1/r, 1]。
    """
    M = C @ S @ C.T
    tr = np.trace(M)
    r = M.shape[0]
    denom = r * np.trace(M @ M)
    if denom <= 0:
        return 1.0
    eps = (tr * tr) / denom
    return float(np.clip(eps, 1.0 / r, 1.0))


def eta_p2(F: float, df1: float, df2: float) -> float:
    """偏 eta 方：ηp² = F·df1 / (F·df1 + df2)。"""
    denom = F * df1 + df2
    return float(F * df1 / denom) if denom > 0 else float("nan")


def pooled_covariance(M: pd.DataFrame, groups: np.ndarray | None = None) -> np.ndarray:
    """被试内 cell 均值的协方差矩阵，用于 GG。

    混合设计必须传 ``groups``：先按组消除组间均值差异（每个 cell 上减去该组
    的组均值），否则组间方差会混进误差协方差，ε 被系统性低估。
    单组（纯被试内）等价于普通去均值。
    """
    X = M.to_numpy(dtype=float).copy()
    if groups is not None and len(pd.unique(groups)) > 1:
        for k in pd.unique(groups):
            mask = groups == k
            X[mask] -= X[mask].mean(axis=0, keepdims=True)
        dof = max(len(X) - len(pd.unique(groups)), 1)
    else:
        X -= X.mean(axis=0, keepdims=True)
        dof = max(len(X) - 1, 1)
    return (X.T @ X) / dof


def within_design_from_spec(spec) -> tuple[list[str], dict[str, list]]:
    return list(spec.within), {f: [] for f in spec.within}
