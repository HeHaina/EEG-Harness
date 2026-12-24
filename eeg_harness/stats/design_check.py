# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Derive the admissible subject-level design from the pinned study and contrast."""
from __future__ import annotations

from collections import Counter
from itertools import product

from ..core.objects import object_hash
from ..i18n import tr
from ..measures.erp import fields, number
from .whitelist import STUDY_TESTS


def inference_spec(value):
    fields(value, ("test",), ("unit", "alternative", "alpha", "correction", "effect_size", "ci",
                              "group_mode"))
    spec = {"unit": "subject", "alternative": "two-sided", "alpha": 0.05, "correction": "holm",
            "effect_size": "dz", "ci": "t", "group_mode": None, **value}
    if (spec["unit"] not in ("subject", "trial") or spec["alternative"] not in ("two-sided", "greater", "less")
            or not number(spec["alpha"]) or not 0 < spec["alpha"] < 1
            or spec["effect_size"] not in ("dz", "d") or spec["ci"] != "t"
            or spec["correction"] not in ("holm", "none")
            or spec["group_mode"] not in (None, "pooled", "between")):
        raise ValueError(tr("推断规格无效：请确认分析单位、方向、alpha、置信区间和校正方式"))
    if not isinstance(spec["test"], str) or not spec["test"].strip():
        raise ValueError(tr("请填写检验名称"))
    return spec


def check(studies, study_id, contrast_id, inference_id=None):
    study = studies.load(study_id)["payload"]
    contrast = studies.get(study_id, contrast_id, "CT")
    definition = studies.get(study_id, contrast["parents"][2], "CS")
    measure = studies.get(study_id, definition["parents"][1], "MS")["payload"]
    spec = studies.get(study_id, inference_id, "IS")["payload"] if inference_id else None
    if inference_id and studies.get(study_id, inference_id, "IS")["parents"][1] != contrast_id:
        raise ValueError(tr("推断规格未绑定当前对比版本"))
    rows = contrast["payload"]["rows"]
    subjects = Counter(m["subject_id"] for m in study["members"])
    signals = contrast["payload"]["signals"]
    grids = {(r["sfreq"], tuple(r["times_ms"])) for r in signals}
    by_subject = {m["subject_id"]: (m["group"] or "all") for m in study["members"]}
    group_levels = sorted(set(by_subject.values()))
    excluded = []
    family_members = []
    reasons = []
    for roi, window in product(measure["rois"], (w["name"] for w in measure["windows"])):
        cell = [r for r in rows if r["roi"] == roi and r["window_name"] == window]
        for r in cell:
            if not r["eligible"]:
                too_few = [f"{c} 只有 {n} 个试次 < {measure['min_trials']}"
                           for c, n in r["n_trials"].items() if n < measure["min_trials"]]
                excluded.append({"subject_id": r["subject_id"], "job_id": r["job_id"], "roi": roi,
                                 "window_name": window, "reasons": too_few + r["flags"] or ["测量不可用"]})
        eligible = [r for r in cell if r["eligible"]]
        ids = sorted({r["subject_id"] for r in eligible})
        roi_sets = {tuple(r["channels_used"]) for r in eligible}
        cell_reason = None
        if spec and spec.get("group_mode") == "between":
            counts = Counter(by_subject[s] for s in ids)
            cell_reason = None if len(counts) == 2 and min(counts.values()) >= 2 else "两组都需要至少 2 名有效被试"
            if cell_reason is None:
                values_by_group = {
                    group: [r["value"] for r in eligible if by_subject[r["subject_id"]] == group]
                    for group in group_levels
                }
                if any(len(set(values)) < 2 for values in values_by_group.values()):
                    cell_reason = "至少一个组内对比值方差为 0"
        elif len(ids) < 2:
            cell_reason = "少于 2 名有效被试"
        elif len(roi_sets) > 1:
            cell_reason = "被试间 ROI 的实际组成不同"
        elif len({r["value"] for r in eligible}) < 2:
            cell_reason = "被试对比值的方差为 0"
        family_members.append({"roi": roi, "window_name": window, "subject_ids": ids, "n": len(ids),
                               "by_group": dict(Counter(by_subject[s] for s in ids)),
                               "testable": cell_reason is None, "reason": cell_reason})
    eligible_any = any(m["testable"] for m in family_members)
    verdict = "ok"
    if study["duplicates"]:
        verdict, reasons = "incompatible", ["研究包含疑似重复记录"]
    elif study.get("design") and (excluded or any(m["n"]!=len(subjects) for m in family_members)):
        verdict,reasons="needs_input",["所选测量无法覆盖冻结名单；请调整测量或重新冻结纳入名单"]
    elif len(grids) != 1:
        verdict, reasons = "incompatible", ["Epochs 采样率或时间网格不同，请先统一"]
    elif any(n > 1 for n in subjects.values()):
        verdict, reasons = "needs_input", ["同一被试有多个记录或 session，请明确合并规则或选定一条记录"]
    elif spec and spec["unit"] == "trial":
        verdict, reasons = "needs_input", ["试次级推断需提供随机化或配对依据及独立性假设，当前版本未开放"]
    elif spec and len(group_levels) > 1 and spec.get("group_mode") is None:
        verdict, reasons = "needs_input", [
            f"研究包含 {len(group_levels)} 个组（{', '.join(group_levels)}），请明确合并后单样本检验或两组间比较",
        ]
    elif spec and spec.get("group_mode") == "between" and spec["test"] != "welch_t":
        verdict, reasons = "needs_input", ["组间比较当前采用 Welch t，请将 test 设为 welch_t"]
    elif spec and spec.get("group_mode") == "pooled" and spec["test"] != "one_sample_t":
        verdict, reasons = "needs_input", ["合并后的被试级效应当前采用 one_sample_t"]
    elif spec and len(group_levels) == 1 and spec["test"] == "welch_t":
        verdict, reasons = "incompatible", ["只有一个组，不能执行组间 Welch t"]
    elif spec and spec["test"] not in STUDY_TESTS:
        verdict, reasons = "incompatible", [f"当前 Study 路径未验证 {spec['test']}"]
    elif spec and definition["payload"].get("kind") == "weighted_mean":
        verdict, reasons = "incompatible", ["weighted_mean 只交付描述性幅值，禁止直接检验是否偏离 0；请改用差异对比"]
    elif len(subjects) < 2:
        verdict, reasons = "descriptive_only", ["只有 1 名被试，交付被试级描述性 ERP 和对比"]
    elif not eligible_any:
        verdict, reasons = "descriptive_only", ["校正家族没有可检验的成员，请查看各 ROI 和时间窗的原因"]
    elif not spec:
        verdict, reasons = "descriptive_only", ["未请求推断"]
    family = {"scope": "one_contrast_across_roi_and_windows", "planned": len(family_members),
              "testable": sum(m["testable"] for m in family_members) if verdict == "ok" else 0,
              "correction": spec["correction"] if spec else None, "members": family_members,
              "unavailable_policy": "保留预设家族大小，未检验成员按 p=1 参与 Holm 排序"}
    family["family_id"] = "FAM-" + object_hash({"contrast": contrast_id, **family})[:24]
    payload = {"unit": spec["unit"] if spec else "subject", "n": len(subjects),
               "by_group": dict(Counter(by_subject.values())), "pairing": "within, joined on subject_id",
               "excluded": excluded, "duplicates": study["duplicates"], "family": family,
               "eligible": [spec["test"]] if verdict == "ok" and spec else [],
               "group_mode": spec.get("group_mode") if spec else None,
               "verdict": verdict, "reasons": reasons}
    return studies.put(study_id, "DC", payload, contrast_id, *([inference_id] if inference_id else []))


def _prepare_feature(studies, study_id, table_id, model, spec):
    from . import cluster_perm, lmm
    from .whitelist import FEATURE_TESTS
    if model not in FEATURE_TESTS or studies.stale(study_id):
        raise ValueError("Unsupported model or stale study")
    if studies.load(study_id)["payload"]["duplicates"]:
        raise ValueError("Resolve duplicate records before inference")
    mt = studies.get(study_id,table_id,"MT")["payload"]
    mod = cluster_perm if model=="cluster_permutation" else lmm
    return mod.prepare(studies,study_id,mt,**spec)


def check_feature(studies, study_id, table_id, model, spec):
    data = _prepare_feature(studies,study_id,table_id,model,spec)
    summary = ({"subjects":data[3],"axes":data[2],"shape":list(data[0].shape)}
               if model=="cluster_permutation" else
               {"n_subjects":len(set(data[2])),"observations":len(data[0]),
                "fixed_terms":list(data[1].columns),"missing_cells":data[3]})
    if model=="lmm":
        selected = (r for r in studies.get(study_id,table_id,"MT")["payload"]["rows"]
                    if r["condition"] in spec["conditions"] and
                    all(r.get(k)==v for k,v in spec["filters"].items()))
        summary["quality_flags"] = dict(Counter(f for r in selected for f in r.get("flags",[])))
    return studies.put(study_id,"DC",{"verdict":"ok","model":model,"spec":spec,
                                     "design":summary},table_id)


def fit_feature(studies, study_id, check_id, review_id):
    from . import cluster_perm, lmm
    dc = studies.get(study_id,check_id,"DC")
    rv = studies.get(study_id,review_id,"RV")
    approval = rv["payload"]
    if (rv["parents"] != [study_id,check_id] or approval["gate"]!="stats_decisions"
            or approval["decision"]!="accept" or approval["decided_by"]!="user"
            or approval["evidence"]["design_sha256"]!=dc["sha256"] or dc["payload"]["verdict"]!="ok"):
        raise ValueError("Human approval of this exact design is required")
    model,spec = dc["payload"]["model"],dc["payload"]["spec"]
    table_id = dc["parents"][1]
    data = _prepare_feature(studies,study_id,table_id,model,spec)
    output = cluster_perm.fit(data,spec) if model=="cluster_permutation" else lmm.fit(data)
    return studies.put(study_id,"RT",{**output,"table_id":table_id,"spec":spec},check_id,review_id)
