# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local inference after review of the exact DesignCheck and input version."""
from __future__ import annotations

from ..i18n import tr

import math
from importlib.metadata import version

import numpy as np
from scipy import stats

from ..core.objects import ReviewDecision, new_id


def review(studies, study_id, check_id, decision, note=""):
    """This entry point is used by the local human review UI, never by the model."""
    check = studies.get(study_id, check_id, "DC")
    if check["payload"]["verdict"] != "ok":
        raise ValueError(tr("当前设计不可进入推断复核"))
    if studies.stale(study_id):
        raise ValueError(tr("研究的 Epochs 已更新，请刷新后重新复核"))
    consent = ReviewDecision(new_id("REV"), study_id, "stats_decisions", proposed_by="system",
                             proposal={"action": "approve_study_inference"},
                             evidence={"design_check_id": check_id, "design_sha256": check["sha256"]})
    consent.decide(decision, "user", note)
    return studies.put(study_id, "RV", consent.to_dict(), check_id)


def holm(values):
    indexed = sorted(enumerate(values), key=lambda row: (row[1], row[0]))
    adjusted = [0.0] * len(values)
    largest = 0.0
    for rank, (index, p) in enumerate(indexed):
        largest = max(largest, min(1.0, (len(values) - rank) * p))
        adjusted[index] = largest
    return adjusted


def fit(studies, study_id, check_id, review_id):
    check = studies.get(study_id, check_id, "DC")
    consent = studies.get(study_id, review_id, "RV")
    if (check["payload"]["verdict"] != "ok" or consent["parents"] != [study_id, check_id]
            or consent["payload"]["gate"] != "stats_decisions"
            or consent["payload"]["decision"] != "accept"
            or consent["payload"]["decided_by"] != "user"):
        raise ValueError(tr("需要实验者确认本版本的 DesignCheck"))
    contrast_id, inference_id = check["parents"][1:]
    spec = studies.get(study_id, inference_id, "IS")["payload"]
    contrasts = studies.get(study_id, contrast_id, "CT")["payload"]["rows"]
    family = check["payload"]["family"]
    members = studies.load(study_id)["payload"]["members"]
    groups = {m["subject_id"]: (m.get("group") or "all") for m in members}
    rows = []
    for cell in family["members"]:
        row = {**cell, "estimate": None, "statistic": None, "p": None, "p_adjusted": None,
               "ci_low": None, "ci_high": None, "df": None, "dz": None}
        source = sorted((r for r in contrasts if r["eligible"] and r["roi"] == cell["roi"]
                         and r["window_name"] == cell["window_name"]), key=lambda r: r["subject_id"])
        if source:
            row.update(estimate=float(np.mean([r["value"] for r in source])), unit=source[0]["unit"])
        if cell["testable"]:
            values = np.array([r["value"] for r in source])
            if spec["test"] == "welch_t":
                by_group = {group: np.array([r["value"] for r in source if groups[r["subject_id"]] == group])
                            for group in sorted(set(groups.values()))}
                ya, oa = by_group[sorted(by_group)[0]], by_group[sorted(by_group)[1]]
                result = stats.ttest_ind(oa, ya, equal_var=False, alternative=spec["alternative"])
                delta = float(oa.mean() - ya.mean())
                se = float(np.sqrt(oa.var(ddof=1) / len(oa) + ya.var(ddof=1) / len(ya)))
                df = float(result.df)
                critical = stats.t.ppf(1 - spec["alpha"] / 2, df)
                sd = float(np.sqrt(((len(oa) - 1) * oa.var(ddof=1)
                                    + (len(ya) - 1) * ya.var(ddof=1)) / (len(oa) + len(ya) - 2)))
                row.update(estimate=delta, mean_group_a=float(ya.mean()), mean_group_b=float(oa.mean()),
                           statistic=float(result.statistic), df=df, p=float(result.pvalue),
                           d=float(delta / sd), dz=None,
                           ci_low=delta - critical * se, ci_high=delta + critical * se)
            else:
                result = stats.ttest_1samp(values, 0, alternative=spec["alternative"])
                interval = result.confidence_interval(1 - spec["alpha"])
                sd = values.std(ddof=1)
                row.update(statistic=float(result.statistic), df=int(result.df), p=float(result.pvalue),
                           dz=float(values.mean() / sd),
                           ci_low=float(interval.low) if math.isfinite(interval.low) else None,
                           ci_high=float(interval.high) if math.isfinite(interval.high) else None)
            if not math.isfinite(row["statistic"]) or not math.isfinite(row["p"]):
                raise ValueError(tr("对比数值无法进行 t 检验：{roi} / {window}", roi=cell["roi"], window=cell["window_name"]))
        rows.append(row)
    all_p = [row["p"] if row["p"] is not None else 1.0 for row in rows]
    adjusted = holm(all_p) if spec["correction"] == "holm" else all_p
    for row, p in zip(rows, adjusted):
        row["p_adjusted"] = p if row["p"] is not None else None
    # Approval concerns the design. The date and ID of the approval stay on the audit object.
    result = studies.put(study_id, "RT", {
        "rows": rows, "spec": spec, "family_id": family["family_id"],
        "family_planned": family["planned"], "family_testable": family["testable"],
        "assumptions": ["不同被试独立", "被试对比值近似正态，尤其是小样本",
                        "置信区间是单项区间，p 值按指定家族校正"],
        "hashes": {key: studies.get(study_id, identifier, prefix)["sha256"]
                   for key, identifier, prefix in (("contrast", contrast_id, "CT"),
                                                   ("inference", inference_id, "IS"),
                                                   ("design", check_id, "DC"))},
        "software": {p: version(p) for p in ("numpy", "scipy")}}, check_id)
    studies.put(study_id, "RV", {"action": "inference_executed",
                                "approval_id": review_id, "result_id": result["id"]}, review_id, result["id"])
    return result
