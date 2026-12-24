# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""统计过程层：论文级结果。

覆盖 manu8.5 实际使用的那套口径：
  1. 混合设计 RM-ANOVA（1 组间 × 多被试内），Greenhouse–Geisser 校正 + 偏 η²
  2. 家族内 simple effects：Welch t + Cohen's d + BH-FDR（q）
  3. 个体水平关联：组内中心化 Pearson + Spearman 同向性 + LOO 稳健性 + bootstrap CI
  4. 校正模型：group + 协变量，HC3 稳健标准误

所有函数输入 long-format DataFrame，输出 pandas.DataFrame，不打印、不画图。
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..i18n import tr
from .design import (
    all_within_effects,
    build_cells,
    effect_contrasts,
    eta_p2,
    gg_epsilon,
    pooled_covariance,
)

SUBJECT = "__subject__"


# ---------------------------------------------------------------- 内部工具

def _prepare(df: pd.DataFrame, dv: str, subject: str) -> pd.DataFrame:
    d = df.copy()
    if subject not in d.columns:
        raise KeyError(tr("缺少被试列：{subject}", subject=subject))
    d[SUBJECT] = d[subject]
    d.attrs["dv"] = dv
    return d


def _bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n)
    out[order] = q
    return out


def _group_arrays(y: np.ndarray, g: np.ndarray):
    groups = [y[g == k] for k in pd.unique(g)]
    return groups


def _type3_between(y: np.ndarray, g: np.ndarray) -> tuple[float, float, int]:
    """组间 SS（Type III，对不平衡组正确）与残差 SS。"""
    res = 0.0
    for arr in _group_arrays(y, g):
        res += ((arr - arr.mean()) ** 2).sum()
    # 组间 SS = Σ n_g (mean_g - weighted grand)^2
    grand = y.mean()
    ss = 0.0
    for k in pd.unique(g):
        arr = y[g == k]
        ss += len(arr) * (arr.mean() - grand) ** 2
    return ss, res, len(y) - len(pd.unique(g))


def _type3_intercept(y: np.ndarray, g: np.ndarray) -> float:
    """截距的 Type III SS：检验"组均值的等权平均为 0"（含组效应，不平衡也成立）。"""
    keys = pd.unique(g)
    means = np.array([y[g == k].mean() for k in keys])
    ns = np.array([(g == k).sum() for k in keys], dtype=float)
    gk = len(keys)
    c = means.mean()
    return float(c * c * gk * gk / (1.0 / ns).sum())


def _contrast_scores(M: pd.DataFrame, C: np.ndarray) -> np.ndarray:
    return M.to_numpy(dtype=float) @ C.T


# ---------------------------------------------------------------- 1. 被试内 ANOVA

def rm_anova(df: pd.DataFrame, dv: str, subject: str, within: Sequence[str],
             correction: str = "gg") -> pd.DataFrame:
    """纯被试内多因子 RM-ANOVA（单组），含 GG 与偏 η²。

    与 statsmodels AnovaRM 的 F 值交叉验证（见 tests/test_stats.py）。
    """
    d = _prepare(df, dv, subject)
    cells, M = build_cells(d, within)
    levels = {f: sorted(d[f].dropna().unique().tolist()) for f in within}
    S = pooled_covariance(M)
    N = len(M)
    rows = []
    for effect in all_within_effects(within):
        C = effect_contrasts(within, levels, effect)
        r = C.shape[0]
        v = _contrast_scores(M, C)
        mean_v = v.mean(axis=0)
        ss_eff = N * float((mean_v ** 2).sum())
        ss_err = float(((v - mean_v) ** 2).sum())
        df1, df2 = r, (N - 1) * r
        F = (ss_eff / df1) / (ss_err / df2) if ss_err > 0 else float("nan")
        eps = gg_epsilon(C, S) if correction == "gg" else 1.0
        p_raw = stats.f.sf(F, df1, df2)
        p_adj = stats.f.sf(F, df1 * eps, df2 * eps) if correction == "gg" else p_raw
        rows.append({
            "effect": " × ".join(effect),
            "kind": "within",
            "F": F,
            "df1": df1,
            "df2": df2,
            "eps": eps,
            "df1_gg": df1 * eps,
            "df2_gg": df2 * eps,
            "p": p_raw,
            "p_gg": p_adj,
            "eta_p2": eta_p2(F, df1, df2),
            "p_use": p_adj,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. 混合设计 ANOVA

def mixed_anova(df: pd.DataFrame, dv: str, subject: str, between: Sequence[str],
                within: Sequence[str], correction: str = "gg") -> pd.DataFrame:
    """1 个组间因子 × 多个被试内因子的混合设计 ANOVA。

    组间主效应：被试（跨 cell）均值的一元 ANOVA。
    被试内主效应：各对比维度上截距的 Type III SS 汇总（等价于 SPSS 的组内效应）。
    组间 × 组内交互：各对比维度上组效应的 Type III SS 汇总。
    误差项统一为 S(G)，GG 校正套在组内维度上。
    """
    if len(between) != 1:
        raise ValueError(tr("mixed_anova 目前支持恰好 1 个组间因子"))
    grp = between[0]
    d = _prepare(df, dv, subject)
    cells, M = build_cells(d, within)
    levels = {f: sorted(d[f].dropna().unique().tolist()) for f in within}

    # 每个被试的组别（保证顺序一致）
    subj_group = d.groupby(SUBJECT)[grp].first().reindex(M.index)
    g = subj_group.to_numpy()
    keys = pd.unique(g)
    ng = len(keys)
    N = len(M)
    # ε 的协方差按组中心化：消除组间均值差异，只留组内误差结构
    S = pooled_covariance(M, g)

    rows = []
    # ---- 组间主效应
    subj_mean = M.mean(axis=1).to_numpy()
    ss_g, ss_err_b, df_err_b = _type3_between(subj_mean, g)
    df1, df2 = ng - 1, df_err_b
    F = (ss_g / df1) / (ss_err_b / df2) if ss_err_b > 0 else float("nan")
    p = stats.f.sf(F, df1, df2)
    rows.append({
        "effect": grp, "kind": "between", "F": F, "df1": df1, "df2": df2,
        "eps": 1.0, "df1_gg": df1, "df2_gg": df2, "p": p, "p_gg": p,
        "eta_p2": eta_p2(F, df1, df2), "p_use": p,
    })

    # ---- 组内效应与交互
    for effect in all_within_effects(within):
        C = effect_contrasts(within, levels, effect)
        r = C.shape[0]
        v = _contrast_scores(M, C)
        ss_w = ss_int = ss_err = 0.0
        for j in range(r):
            yj = v[:, j]
            ss_w += _type3_intercept(yj, g)
            ss_gx, res_j, _ = _type3_between(yj, g)
            ss_int += ss_gx
            ss_err += res_j
        df_err = (N - ng) * r
        eps = gg_epsilon(C, S) if correction == "gg" else 1.0

        df1_w = r
        F_w = (ss_w / df1_w) / (ss_err / df_err) if ss_err > 0 else float("nan")
        p_w = stats.f.sf(F_w, df1_w, df_err)
        p_w_gg = stats.f.sf(F_w, df1_w * eps, df_err * eps) if correction == "gg" else p_w
        rows.append({
            "effect": " × ".join(effect), "kind": "within",
            "F": F_w, "df1": df1_w, "df2": df_err, "eps": eps,
            "df1_gg": df1_w * eps, "df2_gg": df_err * eps,
            "p": p_w, "p_gg": p_w_gg, "eta_p2": eta_p2(F_w, df1_w, df_err),
            "p_use": p_w_gg,
        })

        df1_gx = (ng - 1) * r
        F_gx = (ss_int / df1_gx) / (ss_err / df_err) if ss_err > 0 else float("nan")
        p_gx = stats.f.sf(F_gx, df1_gx, df_err)
        p_gx_gg = stats.f.sf(F_gx, df1_gx * eps, df_err * eps) if correction == "gg" else p_gx
        rows.append({
            "effect": f"{grp} × " + " × ".join(effect), "kind": "interaction",
            "F": F_gx, "df1": df1_gx, "df2": df_err, "eps": eps,
            "df1_gg": df1_gx * eps, "df2_gg": df_err * eps,
            "p": p_gx, "p_gg": p_gx_gg, "eta_p2": eta_p2(F_gx, df1_gx, df_err),
            "p_use": p_gx_gg,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. simple effects

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sa, sb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def simple_effects(df: pd.DataFrame, dv: str, subject: str, between: str,
                   within: Sequence[str], collapse: Sequence[str] | None = None,
                   family: str = "", correct: bool = True) -> pd.DataFrame:
    """组间 simple effects：每个 within cell（或边际）上的 Welch t + d + BH-FDR。"""
    d = _prepare(df, dv, subject)
    grp_levels = sorted(d[between].dropna().unique().tolist())
    if len(grp_levels) != 2:
        raise ValueError(tr("simple_effects 需要恰好 2 个组别"))
    g_cols = list(within)
    for f in list(collapse or []):
        g_cols.remove(f)

    agg = d.groupby([SUBJECT, between] + g_cols, sort=False)[dv].mean()
    rows = []
    if g_cols:
        combos = list(agg.index.droplevel([SUBJECT, between]).unique())
    else:
        combos = [()]

    for combo in combos:
        combo = combo if isinstance(combo, tuple) else (combo,)
        if combo:
            sel = agg.xs(combo, level=g_cols, drop_level=True)
        else:
            sel = agg
        arrs = []
        for lv in grp_levels:
            if between in sel.index.names:
                arr = sel.xs(lv, level=between)
            else:
                arr = sel[sel.index.get_level_values(between) == lv]
            arrs.append(np.asarray(arr, dtype=float))
        a, b = arrs
        t, p = stats.ttest_ind(a, b, equal_var=False)
        label = " / ".join(str(x) for x in combo) if combo else "overall"
        rows.append({
            "cell": label,
            "n_a": len(a), "n_b": len(b),
            "mean_a": a.mean(), "mean_b": b.mean(),
            "t": t, "df": _welch_df(a, b), "p": p,
            "d": cohens_d(a, b),
        })
    out = pd.DataFrame(rows)
    if correct and len(out) > 1:
        out["q"] = _bh_fdr(out["p"].to_numpy())
        out.attrs["corrected"] = True
    else:
        out["q"] = out["p"]
        out.attrs["corrected"] = False
    out["family"] = family or "simple_effects"
    return out


def _welch_df(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    denom = (va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)
    return float((va + vb) ** 2 / denom) if denom > 0 else float("nan")


# ---------------------------------------------------------------- 4. 个体水平关联

def _centred(d: pd.DataFrame, x: str, y: str, group: str | None) -> pd.DataFrame:
    """组内中心化；group 为空时做全局中心化。"""
    d = d.copy()
    if group and group in d.columns:
        d["__xc"] = d[x] - d.groupby(group)[x].transform("mean")
        d["__yc"] = d[y] - d.groupby(group)[y].transform("mean")
    else:
        d["__xc"] = d[x] - d[x].mean()
        d["__yc"] = d[y] - d[y].mean()
    return d


def _stratified_index(d: pd.DataFrame, group: str | None, rng: np.random.Generator) -> np.ndarray:
    """按组分层重采样的行索引（每组各自有放回抽样，保持组内 n）。"""
    if group and group in d.columns:
        parts = []
        for _, idx in d.groupby(group, sort=False).indices.items():
            idx = np.asarray(idx)
            parts.append(idx[rng.integers(0, len(idx), len(idx))])
        return np.concatenate(parts)
    return rng.integers(0, len(d), len(d))


def corr_family(df: pd.DataFrame, x: str, y: str, group: str | None,
                n_boot: int = 5000, seed: int = 0, loo_frac: float = 0.95) -> dict:
    """组内中心化相关：Pearson + Spearman + LOO 稳健性 + bootstrap CI。

    bootstrap 口径（与 manu8.5 一致）：按组分层重采样，且每次重采样后
    在重采样数据上重新做组内中心化，再算 r。
    判定规则：q < .05 且 Spearman 同向显著 且 ≥loo_frac 的 LOO 系数与中位同号
    """
    d = df.dropna(subset=[x, y] + ([group] if group else [])).copy()
    d = _centred(d, x, y, group)

    r, p = stats.pearsonr(d["__xc"], d["__yc"])
    rho, p_rho = stats.spearmanr(d["__xc"], d["__yc"])

    n = len(d)
    loo = []
    for i in range(n):
        sub = _centred(d.drop(d.index[i]), x, y, group)
        ri, _ = stats.pearsonr(sub["__xc"], sub["__yc"])
        loo.append(ri)
    loo = np.asarray(loo)
    med = float(np.median(loo))
    same = float((np.sign(loo) == np.sign(med)).mean()) if med != 0 else 1.0

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sub = _centred(d.iloc[_stratified_index(d, group, rng)], x, y, group)
        try:
            rb, _ = stats.pearsonr(sub["__xc"], sub["__yc"])
        except ValueError:
            continue
        boots.append(rb)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))

    return {
        "n": n,
        "r": float(r),
        "p": float(p),
        "r_ci_low": float(lo),
        "r_ci_high": float(hi),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "loo_median": med,
        "loo_same_sign_frac": same,
        "criteria": {
            "q_below_alpha": None,       # 由调用方在家族内补
            "spearman_concordant": bool(np.sign(rho) == np.sign(r) and p_rho < 0.05),
            "loo_robust": bool(same >= loo_frac),
        },
        "x": x, "y": y,
    }


def corr_family_multi(associations: Iterable[dict], alpha: float = 0.05) -> pd.DataFrame:
    """对多条关联做家族内 BH 校正，并给出是否满足预设判定。"""
    rows = []
    pvals = [a["p"] for a in associations]
    qs = _bh_fdr(pvals)
    for a, q in zip(associations, qs):
        c = dict(a["criteria"])
        c["q_below_alpha"] = bool(q < alpha)
        keep = c["q_below_alpha"] and c["spearman_concordant"] and c["loo_robust"]
        rows.append({
            "x": a["x"], "y": a["y"], "n": a["n"],
            "r": a["r"], "ci_low": a["r_ci_low"], "ci_high": a["r_ci_high"],
            "rho": a["spearman_rho"], "p": a["p"], "q": q,
            "loo_median": a["loo_median"], "loo_same_sign": a["loo_same_sign_frac"],
            "kept": keep,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. 校正模型

def additive_model(df: pd.DataFrame, dv: str, group: str,
                   covariates: Sequence[str] | None = None) -> pd.DataFrame:
    """dv ~ group + covariates，HC3 稳健标准误；返回系数、CI 与 p。

    非数值协变量自动哑变量化（首水平作参考），并在 term 名里写明，
    避免报告里出现"sex 的 beta"却不知道编码成什么。
    """
    cols = [dv, group] + list(covariates or [])
    d = df[cols].dropna().copy()
    levels = sorted(d[group].dropna().unique().tolist())
    if len(levels) != 2:
        raise ValueError(tr("additive_model 需要恰好 2 个组别"))
    ref, other = levels[0], levels[1]
    d["__g"] = (d[group] == other).astype(float)

    terms: list[str] = ["__g"]
    values: list[np.ndarray] = [d["__g"].to_numpy(dtype=float)]
    term_names: list[str] = [f"{other} - {ref}"]
    for c in covariates or []:
        if pd.api.types.is_numeric_dtype(d[c]):
            terms.append(c)
            values.append(d[c].to_numpy(dtype=float))
            term_names.append(c)
        else:
            lv = sorted(d[c].astype(str).unique())
            for level in lv[1:]:
                terms.append(f"{c}={level}")
                values.append((d[c].astype(str) == level).astype(float).to_numpy())
                term_names.append(f"{c}={level}")

    X = np.column_stack([np.ones(len(d))] + values)
    y = d[dv].to_numpy(dtype=float)

    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    # HC3
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    omega = np.diag((resid / (1 - h)) ** 2)
    cov = XtX_inv @ (X.T @ omega @ X) @ XtX_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * stats.t.sf(np.abs(tvals), df=n - k)
    crit = stats.t.ppf(0.975, n - k)

    names = ["(Intercept)"] + term_names
    out = pd.DataFrame({
        "term": names,
        "beta": beta,
        "se": se,
        "ci_low": beta - crit * se,
        "ci_high": beta + crit * se,
        "t": tvals,
        "p": pvals,
    })
    out["q"] = _bh_fdr(out["p"].to_numpy())
    return out


# ---------------------------------------------------------------- 6. 被试级宽表

def to_subject_table(df: pd.DataFrame, spec) -> pd.DataFrame:
    """把 long-format 指标表透视成被试级宽表。

    列名规则：``"{within_1}={level_1}|{within_2}={level_2}|..."``，
    例如 ``side=L|channel=C4|window=late``。这样 spec.correlations 里写的列名
    在报告、界面与 CSV 中保持一致，可被人直接核对。
    """
    if spec.subject not in df.columns:
        raise KeyError(tr("缺少被试列：{subject}", subject=spec.subject))
    numeric = pd.api.types.is_numeric_dtype(df[spec.dv]) if spec.dv in df.columns else False
    if not numeric:
        # 已经是宽表：只要含被试列即可
        return df.copy()

    index_cols = [spec.subject] + [c for c in spec.between if c in df.columns]
    wide = df.pivot_table(index=index_cols, columns=list(spec.within),
                          values=spec.dv, aggfunc="mean")
    if isinstance(wide.columns, pd.MultiIndex):
        wide.columns = ["|".join(f"{f}={v}" for f, v in zip(spec.within, col))
                        for col in wide.columns]
    else:
        wide.columns = [f"{spec.within[0]}={v}" for v in wide.columns]
    return wide.reset_index()


def run_spec(df: pd.DataFrame, spec, subject_table: pd.DataFrame | None = None) -> dict:
    """按 AnalysisSpec 跑完整统计，返回 table 与中间结果。

    覆盖四类分析：
      1. 组间/被试内 ANOVA（GG + 偏 η²）
      2. simple effects（Welch t + d + BH）
      3. 个体水平关联（centred r + LOO + bootstrap + BH）
      4. 校正模型（group + 协变量，HC3）

    ``subject_table`` 未提供时，用 long 表透视生成；相关系数与校正模型都在这张宽表上算。
    """
    errors = spec.validate()
    if errors:
        raise ValueError(tr("spec 校验失败：{detail}", detail="; ".join(errors)))
    from .whitelist import check_design
    gaps = check_design(spec)
    if gaps:
        raise ValueError(tr("统计能力缺口（设计不在已验证白名单内，不自动退化）：{detail}", detail="; ".join(gaps)))
    d = _prepare(df, spec.dv, spec.subject)
    result: dict = {"dv": spec.dv, "n_rows": len(d)}

    if spec.model == "mixed_anova":
        result["anova"] = mixed_anova(d, spec.dv, spec.subject, spec.between,
                                      spec.within, spec.correction)
    elif spec.model == "rm_anova":
        result["anova"] = rm_anova(d, spec.dv, spec.subject, spec.within, spec.correction)
    else:
        raise ValueError(tr("模型 {model} 需要专门的入口", model=spec.model))

    if spec.simple_effects and spec.model == "mixed_anova":
        result["simple"] = simple_effects(d, spec.dv, spec.subject, spec.between[0], spec.within,
                                          correct=(spec.fdr_family != "none"))

    # ---- 3. 个体水平关联
    needs_wide = bool(spec.correlations or spec.additive)
    if needs_wide:
        table = subject_table if subject_table is not None else to_subject_table(df, spec)
        result["subject_table"] = table
        if spec.correlations:
            group = spec.between[0] if spec.between else None
            assocs = []
            for c in spec.correlations:
                missing = [k for k in (c["x"], c["y"]) if k not in table.columns]
                if missing:
                    raise KeyError(tr("subject_table 缺少列：{missing}", missing=missing))
                assocs.append(corr_family(table, c["x"], c["y"], group,
                                          n_boot=spec.ci_n))
            result["correlations"] = corr_family_multi(assocs, alpha=spec.alpha)

    # ---- 4. 校正模型
    if spec.additive:
        table = result.get("subject_table")
        if table is None:
            table = subject_table if subject_table is not None else to_subject_table(df, spec)
            result["subject_table"] = table
        group = spec.between[0] if spec.between else None
        models = []
        for a in spec.additive:
            rows = additive_model(table, a["dv"], group, a.get("covariates") or [])
            rows["dv"] = a["dv"]
            models.append(rows)
        result["additive"] = pd.concat(models, ignore_index=True)
    return result
