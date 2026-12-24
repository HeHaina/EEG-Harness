# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Shared, frozen configuration for local wide-table statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..i18n import tr
from . import wide_audit as audit

GATE = "review_wide_stats"
TESTS = {"between": "组间 t", "paired": "组内配对 t", "anova": "混合重复测量 ANOVA"}
OUTPUTS = {"tables": "结果表", "figures": "检验图", "report": "显著性报告"}
LAYOUTS = {
    "side": ("side", "channel"), "window": ("window", "side", "channel"),
    "band": ("band", "side", "channel"),
    "condition_channel": ("condition", "channel"), "window_channel": ("window", "channel"),
    "band_channel": ("band", "channel"), "channel": ("channel",), "scalar": ("measure",),
}
def options(raw):
    defaults = dict(tests=list(TESTS), outputs=["tables"], estimator="student",
                    correction="bh", gg=True, alpha=.05, group_labels={"0":"组 0","1":"组 1"}, contrast=[1,0])
    if not isinstance(raw, dict) or set(raw) - set(defaults):
        raise ValueError(tr("宽表统计配置包含未知参数"))
    out = {**defaults, **raw}
    for key, allowed in (("tests", TESTS), ("outputs", OUTPUTS)):
        values = out[key]
        if (not isinstance(values, list) or not values
                or any(not isinstance(x, str) or x not in allowed for x in values)
                or len(values) != len(set(values))):
            raise ValueError(tr("请选择有效的 {key}", key=key))
    if out["estimator"] not in ("student", "welch") or out["correction"] not in ("bh", "none"):
        raise ValueError(tr("请选择 Student/Welch 和 BH/不校正"))
    if type(out["gg"]) is not bool or type(out["alpha"]) not in (int, float) or not 0 < out["alpha"] < 1:
        raise ValueError(tr("显著性阈值须介于 0 和 1 之间，GG 须为布尔值"))
    labels = out["group_labels"]
    if (not isinstance(labels, dict) or set(labels) != {"0","1"}
            or not all(isinstance(v,str) and v.strip() for v in labels.values())
            or len({v.strip().casefold() for v in labels.values()}) != 2):
        raise ValueError(tr("请为组码 0 和 1 分别填写不同的组名"))
    if out["contrast"] not in ([1,0],[0,1]) or any(type(i) is not int for i in out["contrast"]):
        raise ValueError(tr("请选择组间差值方向"))
    return out


def contrast_name(spec):
    opts = options(spec)
    return " − ".join(opts["group_labels"][str(code)] for code in opts["contrast"])


def inspect(path, item, benchmark):
    if item.get("layout") == "dictionary":
        schema = item["dictionary"]
        cc = schema["columns"]
        cols = [c["variable"] for c in cc]
        if not cols or len(cols)!=len(set(cols)):
            raise ValueError(tr("列字典含空或重复列"))
        frame = audit._read(path,columns=cols)
        if set(frame.columns) != set(cols) | set(schema["row_keys"]):
            raise ValueError(tr("列字典与宽表表头不一致"))
        factors = [k for k in schema["factors"] if len({c[k] for c in cc})>1]
        cfg = {"factors":tuple(factors)}
        return frame,cfg,cols,[{k:c[k] for k in factors} for c in cc]
    factors = LAYOUTS[item["layout"]]
    generic = "side" not in factors
    data = None
    if generic:
        data = pd.read_csv(path, encoding="utf-8-sig", dtype={"subject_id": str})
        if "value" in data and "subject_id" in data:
            dimensions = list(factors)
            if item["layout"] == "scalar" and "measure" not in data and "condition" in data:
                dimensions = ["condition"]
            if set(dimensions) <= set(data):
                keys = [k for k in ("subject_id", "group_code") if k in data]
                if data[keys + dimensions].isna().any().any() or data.duplicated(keys + dimensions).any():
                    raise ValueError(tr("配对与 ANOVA 需要完整无重复的被试内因素格子"))
                data = data.pivot(index=keys, columns=dimensions, values="value")
                data.columns = ["_".join(map(str, col)) if isinstance(col, tuple) else str(col) for col in data.columns]
                data = data.reset_index()
    cfg, cols, cells = audit._config(path, factors, data.columns if data is not None else None)
    frame = audit._read(path, allow_single_group=generic, frame=data)
    if generic:
        cfg["factors"] = tuple(k for k in cfg["factors"] if len({c[k] for c in cells}) > 1)
        cells = [{k: c[k] for k in cfg["factors"]} for c in cells]
    return frame, cfg, cols, cells


def cell_contrasts(cells):
    from itertools import combinations
    for i,j in combinations(range(len(cells)),2):
        diff=[k for k in cells[i] if cells[i][k]!=cells[j][k]]
        if len(diff)==1:
            yield i,j,diff[0]


def validate_design(spec, levels, cells):
    if not {"paired","anova"}.intersection(spec["tests"]): return
    if not levels or any(k in levels for k in ("unit","method","metric","baseline_mode")):
        raise ValueError(tr("配对或 ANOVA 需同一指标、单位及基线定义，且至少有一个变化因素"))
    keys=[tuple(c.values()) for c in cells]
    if len(set(keys)) != len(keys) or len(keys) != np.prod([len(v) for v in levels.values()]):
        raise ValueError(tr("配对与 ANOVA 需要完整无重复的被试内因素格子"))


def dictionary_pairs(frame, cols, cells, alpha):
    from scipy import stats
    rows=[]
    for code, group in frame.groupby("group_code"):
        for i,j,factor in cell_contrasts(cells):
            a,b=cols[i],cols[j]
            diff=group[a]-group[b]
            n,sd,d=len(diff),diff.std(ddof=1),diff.mean()
            if sd==0: raise ValueError(tr("{a} − {b} 的配对差值无变异", a=a, b=b))
            t,p=stats.ttest_rel(group[a],group[b])
            w=stats.t.isf(alpha/2,n-1)*sd/np.sqrt(n)
            rows.append(dict(group=code,kind=factor,A=a,B=b,n=n,mean_A=group[a].mean(),mean_B=group[b].mean(),
                             sd_A=group[a].std(ddof=1),sd_B=group[b].std(ddof=1),delta=d,t=t,df=n-1,p=p,
                             dz=d/sd,ci_low=d-w,ci_high=d+w))
    out=pd.DataFrame(rows)
    out["q_all_within_table"]=audit.bh(out["p"])
    return out


def summarize(path, item, spec, benchmark):
    frame, cfg, cols, cells = inspect(path, item, benchmark)
    if frame.group_code.nunique() < 2 and set(spec["tests"]) != {"paired"}:
        raise ValueError(tr("单组数据请选择组内配对检验"))
    levels = {f: list(dict.fromkeys(row[f] for row in cells)) for f in cfg["factors"]}
    if item["layout"] == "dictionary" or "side" not in cfg["factors"]:
        validate_design(spec,levels,cells)
        paired_per_group=sum(1 for _ in cell_contrasts(cells)) if "paired" in spec["tests"] else 0
    else:
        paired_per_group = ((len(levels["channel"]) + len(levels["channel"]) *
                             (len(levels["channel"])-1)) *
                            (len(levels[cfg["factors"][0]]) if len(cfg["factors"]) == 3 else 1))
    counts = frame.group_code.value_counts()
    return dict(file=item["name"], factors=levels, group_counts={str(k):int(v) for k,v in counts.items()},
                cells=len(cols), bh_between=len(cols) if "between" in spec["tests"] else 0,
                bh_paired=len(counts)*paired_per_group if "paired" in spec["tests"] else 0)


def execute(path, item, spec, refs):
    frame, cfg, cols, cells = inspect(path, item, bool(refs))
    if item["layout"] == "dictionary" or "side" not in cfg["factors"]:
        validate_design(spec,{k:{c[k] for c in cells} for k in cfg["factors"]},cells)
    results = {}
    if "between" in spec["tests"]:
        results["between"] = audit._between(frame, cols, spec["alpha"], spec.get("contrast",[1,0]))
        for role, code in zip(("target","base"),spec.get("contrast",[1,0])):
            results["between"][f"group_{role}"] = options(spec)["group_labels"][str(code)]
    if "paired" in spec["tests"]:
        results["paired"] = (dictionary_pairs(frame,cols,cells,spec["alpha"]) if item["layout"]=="dictionary" or "side" not in cfg["factors"] else audit._within(frame, cfg, cols, cells, spec["alpha"]))
        names = options(spec)["group_labels"]
        results["paired"]["group_label"] = results["paired"]["group"].map(lambda code: names[str(code)])
    if "anova" in spec["tests"]:
        results["anova"] = audit._anova(frame, cfg, cols, cells, gg=spec["gg"], all_effects=True)
    for kind, result in results.items():
        if not np.isfinite(result.select_dtypes(include="number").to_numpy()).all():
            raise ValueError(tr("{name} 的 {test_name} 含未定义统计量", name=item["name"], test_name=TESTS[kind]))
    comparison = None
    if spec["correction"] == "none":
        for kind, result in results.items():
            results[kind] = result.drop(columns=[c for c in result if c.endswith("_q") or c == "q_all_within_table"])
    return results, comparison


def criteria(kind, spec):
    bh = spec["correction"] == "bh"
    if kind == "between":
        return f"{spec['estimator']}_{'q' if bh else 'p'}"
    return "q_all_within_table" if kind == "paired" and bh else "p"


def decision_label(kind, spec):
    if kind == "anova":
        return ("GG p" if spec["gg"] else "p") + " (no multiplicity adjustment)"
    return "BH q" if spec["correction"] == "bh" else "raw p"


def labels(kind, frame):
    if kind == "between":
        return frame.cell.tolist()
    if kind == "anova":
        return frame.effect.tolist()
    return [f"{r.group_label}: {r.A} - {r.B}" for r in frame.itertuples()]


def plot(path, kind, frame, spec):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = labels(kind, frame)
    fig = Figure(figsize=(9.4, max(3.4, len(names)*.27 + 1.5)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    y = np.arange(len(names))
    colors = np.where(frame[criteria(kind, spec)] < spec["alpha"], "#a43f32", "#3a657c")
    if kind == "anova":
        ax.barh(y, frame.F, color=colors)
        ax.set_xlabel("F")
        heading = "Mixed repeated measures ANOVA"
    else:
        prefix = f"{spec['estimator']}_" if kind == "between" else ""
        delta = frame.delta.to_numpy()
        for i, d in enumerate(delta):
            ax.errorbar(d, i, xerr=[[max(0, d-frame[f"{prefix}ci_low"].iloc[i])],
                                  [max(0, frame[f"{prefix}ci_high"].iloc[i]-d)]],
                        fmt="o", color=colors[i], capsize=2, markersize=4)
        ax.axvline(0, color="#676d70", lw=.8)
        ax.set_xlabel(f"Mean difference with {(1-spec['alpha']):.0%} unadjusted CI")
        heading = f"{spec['estimator'].title()} t: {contrast_name(spec)}" if kind == "between" else "Paired t: A - B"
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"{heading}\nRed: {decision_label(kind, spec)} < {spec['alpha']:g}", fontsize=11)
    ax.grid(axis="x", alpha=.22)
    from matplotlib import font_manager
    from matplotlib.text import Text
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["DejaVu Sans", *[n for n in ("Microsoft YaHei","Noto Sans CJK SC") if n in installed]]
    for artist in fig.findobj(Text):
        artist.set_fontfamily(fonts)
    fig.savefig(path, dpi=155)


def format_report(path, spec, entries, audit_status):
    from docx import Document

    doc = Document()
    doc.add_heading("宽表统计 · 显著性报告", 0)
    doc.add_paragraph(f"双侧 t 检验；α = {spec['alpha']:g}。组间方向 {contrast_name(spec)}，配对方向 A − B。"
                      "BH（若启用）按每表全部组间格子校正，组内配对另成一家族。")
    if audit_status != "not_requested":
        doc.add_paragraph("参考结果核对：" + ("通过" if audit_status == "passed" else "发现差异"))
    for item, summary, results in entries:
        doc.add_heading(item["name"], 1)
        doc.add_paragraph("；".join(f"{options(spec)['group_labels'][c]} ({c}) n={n}"
                                    for c,n in summary["group_counts"].items()) + f"；{summary['cells']} 个格子。")
        for kind, frame in results.items():
            col = criteria(kind, spec)
            hits = frame[col] < spec["alpha"]
            primary = f"（主口径 {spec['estimator'].title()}）" if kind == "between" else ""
            doc.add_heading(TESTS[kind] + primary, 2)
            doc.add_paragraph(f"按 {decision_label(kind, spec)} 判定，{int(hits.sum())}/{len(frame)} 项达到阈值。")
            grid = doc.add_table(rows=1, cols=6)
            grid.style = "Table Grid"
            for cell, label in zip(grid.rows[0].cells, ("对比或效应", "估计值 / F", "t / 自由度", "原始 p / GG p", "BH q", "判定")):
                cell.text = label
            for name, row in zip(labels(kind, frame), frame.to_dict("records")):
                if kind == "anova":
                    shown = [f"{row['F']:.5g}", f"{row['df1']:.4g}, {row['df2']:.4g}", f"{row['p']:.5g}", "—"]
                else:
                    prefix = f"{spec['estimator']}_" if kind == "between" else ""
                    q = row.get(col) if col.endswith("_q") or col == "q_all_within_table" else None
                    shown = [f"{row['delta']:.5g}", f"{row[prefix+'t']:.4g} / {row[prefix+'df']:.4g}",
                             f"{row[prefix+'p']:.5g}", "—" if q is None else f"{q:.5g}"]
                for cell, value in zip(grid.add_row().cells, [name, *shown,
                                            "达到阈值" if row[col] < spec["alpha"] else "未达到"]):
                    cell.text = value
    doc.save(path)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
