# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Numerical routines for double-group wide tables."""
from __future__ import annotations

from itertools import combinations
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..i18n import tr
from .procedures import mixed_anova


def bh(p_values):
    values = np.asarray(p_values, dtype=float)
    if not len(values):
        return np.array([], dtype=float)
    order = np.argsort(values, kind="stable")
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(values), dtype=float)
    out[order] = np.clip(ranked, 0, 1)
    return out


def _read(path: Path, *, columns=None, allow_single_group=False, frame=None) -> pd.DataFrame:
    if frame is None:
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"subject_id": str})
    if allow_single_group and "group_code" not in frame:
        frame["group_code"] = 0
    required = {"subject_id", "group_code"}
    if not required.issubset(frame.columns):
        raise ValueError(tr("{name} 缺少 subject_id 或 group_code", name=path.name))
    if frame["subject_id"].isna().any() or frame["subject_id"].str.strip().eq("").any() or frame["subject_id"].duplicated().any():
        raise ValueError(tr("{name} 有缺失或重复 subject_id", name=path.name))
    codes = set(frame["group_code"].dropna().unique())
    if codes != {0, 1} and not (allow_single_group and codes in ({0}, {1})):
        raise ValueError(tr("{name} 的 group_code 必须正好为 0 和 1", name=path.name))
    counts = frame["group_code"].value_counts().to_dict()
    if frame["group_code"].isna().any() or min(counts.values()) < 2:
        raise ValueError(tr("{name} 存在未分组被试，或某组少于两人", name=path.name))
    value_columns = columns if columns is not None else [c for c in frame.columns if c not in required]
    if set(value_columns) - set(frame.columns):
        raise ValueError(tr("{name} 的测量列与列字典不符", name=path.name))
    if not value_columns or frame[value_columns].isna().any().any():
        raise ValueError(tr("{name} 的数值列为空或包含缺失", name=path.name))
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in value_columns):
        raise ValueError(tr("{name} 存在非数值测量列", name=path.name))
    if not np.isfinite(frame[value_columns].to_numpy(dtype=float)).all():
        raise ValueError(tr("{name} 存在非有限测量值", name=path.name))
    return frame


def _config(path: Path, layout, header=None):
    factors = tuple(layout)
    cfg = {"factors": factors}
    if header is None:
        header = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns
    columns = [c for c in header
               if c not in ("subject_id", "group_code")]
    parsed = []
    for col in columns:
        pieces = col.rsplit("_", len(factors) - 1)
        if len(pieces) != len(factors) or any(not piece for piece in pieces):
            raise ValueError(tr("{name} 的列 {col} 不符合所选布局", name=path.name, col=col))
        parsed.append(dict(zip(factors, pieces)))
    levels = {f: list(dict.fromkeys(row[f] for row in parsed)) for f in factors}
    keys = [tuple(row.values()) for row in parsed]
    if "side" not in factors:
        if not columns or len(set(keys)) != len(keys) or set(keys) != set(product(*levels.values())):
            raise ValueError(tr("因素组合缺失或重复，请核对列名"))
        return cfg, columns, parsed
    if (set(levels["side"]) != {"L", "R"} or any(len(v) < 2 for v in levels.values())
            or len(set(keys)) != len(keys) or set(keys) != set(product(*levels.values()))):
        raise ValueError(tr("{name} 需要完整且不重复的因素组合，侧别须为 L、R", name=path.name))
    return cfg, columns, parsed


def _between(frame: pd.DataFrame, columns: list[str], alpha=.05, contrast=(1, 0)) -> pd.DataFrame:
    base, target = (frame.loc[frame.group_code == code] for code in reversed(contrast))
    rows = []
    for col in columns:
        y, o = base[col].to_numpy(float), target[col].to_numpy(float)
        sp2 = ((len(y) - 1) * y.var(ddof=1) + (len(o) - 1) * o.var(ddof=1)) / (len(y) + len(o) - 2)
        delta = float(o.mean() - y.mean())
        pooled_se = np.sqrt(sp2 * (1 / len(y) + 1 / len(o)))
        if pooled_se == 0:
            raise ValueError(tr("{col} 两组均无组内变异，无法计算组间 t", col=col))
        student_t = delta / pooled_se
        welch_t, welch_p = stats.ttest_ind(o, y, equal_var=False)
        welch_df = _welch_df(y, o)
        student_ci = stats.t.isf(alpha / 2, len(y) + len(o) - 2) * pooled_se
        welch_ci = stats.t.isf(alpha / 2, welch_df) * np.sqrt(y.var(ddof=1)/len(y) + o.var(ddof=1)/len(o))
        rows.append({
            "cell": col, "n_base": len(y), "n_target": len(o), "mean_base": y.mean(), "mean_target": o.mean(),
            "sd_base": y.std(ddof=1), "sd_target": o.std(ddof=1), "delta": delta,
            "student_t": student_t, "student_df": len(y) + len(o) - 2,
            "student_p": 2 * stats.t.sf(abs(student_t), len(y) + len(o) - 2),
            "welch_t": float(welch_t), "welch_df": float(welch_df), "welch_p": float(welch_p),
            "cohens_d": delta / np.sqrt(sp2), "student_ci_low": delta - student_ci,
            "student_ci_high": delta + student_ci, "welch_ci_low": delta - welch_ci,
            "welch_ci_high": delta + welch_ci,
        })
    out = pd.DataFrame(rows)
    out["student_q"] = bh(out["student_p"])
    out["welch_q"] = bh(out["welch_p"])
    return out


def _welch_df(y, o):
    vy, vo = y.var(ddof=1), o.var(ddof=1)
    a, b = vy / len(y), vo / len(o)
    return (a + b) ** 2 / (a * a / (len(y) - 1) + b * b / (len(o) - 1))


def _within(frame, cfg, columns, parsed, alpha=.05):
    by_key = {tuple(item[f] for f in cfg["factors"]): col for item, col in zip(parsed, columns)}
    groups = []

    def add(group_code, prefix, kind, at, A, B, a, b):
        diff = a - b
        delta, sd = float(diff.mean()), float(diff.std(ddof=1))
        if sd == 0:
            raise ValueError(tr("{a} − {b}（组 {group_code}）的被试差值无变异，无法计算配对 t", a=A, b=B, group_code=group_code))
        t, p = stats.ttest_rel(a, b)
        ci = stats.t.isf(alpha / 2, len(a) - 1) * sd / np.sqrt(len(a))
        groups.append({"group": group_code, "prefix": prefix[0] if prefix else None,
                       "kind": kind, "at": at, "A": A, "B": B, "n": len(a), "delta": delta,
                       "t": float(t), "df": len(a)-1, "p": float(p), "dz": delta/sd,
                       "ci_low": delta-ci, "ci_high": delta+ci})
    for group_code in (0, 1):
        subset = frame.loc[frame.group_code == group_code]
        levels = {f: list(dict.fromkeys(item[f] for item in parsed)) for f in cfg["factors"]}
        prefixes = [()] if cfg["factors"] == ("side", "channel") else [
            (prefix,) for prefix in levels[cfg["factors"][0]]
        ]
        for prefix in prefixes:
            prefix_values = dict(zip(cfg["factors"][:len(prefix)], prefix))
            for channel in levels["channel"]:
                left = tuple(prefix_values.get(f) for f in cfg["factors"][:len(prefix)]) + ("L", channel)
                right = tuple(prefix_values.get(f) for f in cfg["factors"][:len(prefix)]) + ("R", channel)
                if cfg["factors"] == ("side", "channel"):
                    left, right = ("L", channel), ("R", channel)
                a, b = subset[by_key[left]].to_numpy(float), subset[by_key[right]].to_numpy(float)
                add(group_code, prefix, "side", channel, by_key[left], by_key[right], a, b)
            for side in ("L", "R"):
                for left_ch, right_ch in combinations(levels["channel"], 2):
                    left = tuple(prefix_values.get(f) for f in cfg["factors"][:len(prefix)]) + (side, left_ch)
                    right = tuple(prefix_values.get(f) for f in cfg["factors"][:len(prefix)]) + (side, right_ch)
                    if cfg["factors"] == ("side", "channel"):
                        left, right = (side, left_ch), (side, right_ch)
                    a, b = subset[by_key[left]].to_numpy(float), subset[by_key[right]].to_numpy(float)
                    add(group_code, prefix, "channel", side, by_key[left], by_key[right], a, b)
    out = pd.DataFrame(groups)
    out["q_all_within_table"] = bh(out["p"])
    return out


def _long(frame, cfg, columns, parsed):
    rows = []
    for _, record in frame.iterrows():
        for col, levels in zip(columns, parsed):
            rows.append({"subject_id": record.subject_id, "group_code": str(record.group_code),
                         "value": float(record[col]), **levels})
    return pd.DataFrame(rows)


def _anova(frame, cfg, columns, parsed, *, gg=True, all_effects=False):
    long = _long(frame, cfg, columns, parsed)
    result = mixed_anova(long, "value", "subject_id", ["group_code"], list(cfg["factors"]))
    rows = []
    for _, row in result.iterrows():
        effect = row["effect"].replace("group_code", "group").replace(" × ", " * ")
        if all_effects or row["kind"] in ("between", "interaction"):
            rows.append({"effect": effect, "F": float(row["F"]),
                         "df1": float(row["df1_gg" if gg else "df1"]),
                         "df2": float(row["df2_gg" if gg else "df2"]),
                         "p": float(row["p_gg" if gg else "p"]), "epsilon": float(row["eps"]),
                         "eta_p2": float(row["eta_p2"])})
    return pd.DataFrame(rows)


