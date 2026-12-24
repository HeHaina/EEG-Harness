# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Wide-table column semantics, independent of display names."""

import re
from string import Formatter
import pandas as pd

from ..i18n import tr


def wide_bundle(df, template=""):
    factors = [
        k
        for k in (
            "condition",
            "roi",
            "channel",
            "method",
            "metric",
            "window_name",
            "band",
            "side",
            "connectivity",
            "unit",
            "baseline_mode",
        )
        if k in df
    ]
    ids = [k for k in ("subject_id", "session_id", "job_id", "record_id") if k in df]
    if not factors or "subject_id" not in ids or df.empty:
        raise ValueError(tr("指标表缺少被试或测量维度"))
    keys = [
        tuple("" if pd.isna(v) else str(v) for v in row)
        for row in df[factors].itertuples(index=False, name=None)
    ]
    fields = list(Formatter().parse(template))
    if any(
        k is not None and (k not in factors or fmt or conv)
        for _, k, fmt, conv in fields
    ):
        raise ValueError(tr("列名模板仅支持这些字段：{fields}", fields=", ".join(factors)))
    lookup, columns, used = {}, [], {k.casefold() for k in [*ids, "group_code"]}
    for i, key in enumerate(sorted(set(keys)), 1):
        desc = dict(zip(factors, key))
        label = " · ".join(v for v in key if v)
        name = (
            template.format(**desc)
            if template
            else "_".join(v for k, v in desc.items() if v and k != "unit")
        )
        if not template:
            name = re.sub(r"[^\w]+", "_", name).strip("_")
            if name and not name[0].isalpha():
                name = "V_" + name
        if (
            not name
            or not name[0].isalpha()
            or not re.fullmatch(r"\w+", name)
            or len(name.encode("utf8")) > 64
            or name.casefold() in used
            or name.upper()
            in {
                "ALL",
                "AND",
                "BY",
                "EQ",
                "GE",
                "GT",
                "LE",
                "LT",
                "NE",
                "NOT",
                "OR",
                "TO",
                "WITH",
            }
        ):
            raise ValueError(tr("列名重复、过长或不适合 SPSS：{name}。请调整列名模板。", name=name))
        used.add(name.casefold())
        lookup[key] = name
        columns.append({"variable": name, "id": f"V{i:05d}", "label": label, **desc})
    rows = df[ids].copy()
    labels = {}
    if "group" in df and df["group"].notna().all():
        labels = {str(i): v for i, v in enumerate(sorted(set(df["group"].astype(str))))}
        rows["group_code"] = (
            df["group"].astype(str).map({v: int(k) for k, v in labels.items()})
        )
        if rows.groupby(ids, dropna=False)["group_code"].nunique().max() > 1:
            raise ValueError(tr("同一记录存在冲突组别"))
    elif "group" in df and df["group"].notna().any():
        raise ValueError(tr("组别部分缺失"))
    rowkeys = list(rows)
    rows["variable"] = [lookup[k] for k in keys]
    rows["value"] = df["value"]
    if rows.duplicated(rowkeys + ["variable"]).any():
        raise ValueError(tr("同一记录和测量列有重复值；请先确认分析粒度"))
    wide = rows.pivot(index=rowkeys, columns="variable", values="value").reset_index()
    unique = lambda keys: not wide.duplicated(keys).any()
    grain = (
        "subject"
        if unique(["subject_id"])
        else (
            "subject × session"
            if "session_id" in wide and unique(["subject_id", "session_id"])
            else "record"
        )
    )
    return wide, dict(
        schema_version=1,
        row_grain=grain,
        row_keys=rowkeys,
        factors=factors,
        group_labels=labels,
        columns=columns,
    )
