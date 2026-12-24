# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Locally callable stats plugins. Only the draft planner talks to a model."""
from __future__ import annotations

from collections import Counter

from ..i18n import tr
from ..measures import erp
from ..stats import contrast, design_check, inference, presentation
from ..stats.procedures import mixed_anova, rm_anova
from ..core.objects import ReviewDecision, new_id, object_hash


def adopted_revisions(store, session, members):
    """Match explicitly adopted versions within the same session, task and recording."""
    from ..pipeline.reuse import epoch_review_id
    slots = session["draft"].get("cohort_state", {}).get("slots", {})
    adopted = {job: slot["adopted_job_id"] for slot in slots.values() for job in slot["candidates"]}
    replacements = {}
    for member in members:
        old = member["job_id"]
        job = adopted.get(old)
        if not job or job == old or member.get("branch_id") or store.load_job(job)["state"] != "completed":
            continue
        cfg = store.load_config(job)
        identity = cfg.get("identity") or {}
        if (not member.get("task") or member["task"] != cfg.get("task")
                or member["subject_id"] != identity.get("subject_id")
                or member.get("session_id") != (identity.get("session_id") or None)):
            continue
        records = (store.load_input_manifest(job) or {}).get("records", [])
        if (len(records) == 1 and records[0].get("sha256") == member["acquisition"]["sha256"]
                and epoch_review_id(store, job)):
            replacements[old] = job
    return replacements


def overview(studies, study_id):
    study = studies.load(study_id)["payload"]
    subjects = {m["subject_id"] for m in study["members"]}
    # Do not probe recording data when study membership is already invalid.
    duplicate_count = len(study["duplicates"])
    records = []
    if not duplicate_count:
        for member in study["members"]:
            epochs = studies.read_epochs(member, preload=False)
            counts = {c: len(erp.select_condition(epochs, c)) for c in erp.available_conditions(epochs)}
            eeg = sorted(ch for ch, kind in zip(epochs.ch_names, epochs.get_channel_types())
                         if kind == "eeg" and ch not in epochs.info["bads"])
            records.append({"condition_counts": counts, "eeg_channels": eeg,
                            "time_span_ms": [float(epochs.times[0] * 1000), float(epochs.times[-1] * 1000)]})
    channels = sorted(set.intersection(*(set(r["eeg_channels"]) for r in records))) if records else []
    task_subjects = {}
    for member in study["members"]:
        if member.get("task"):
            task_subjects.setdefault(member["task"], set()).add(member["subject_id"])
    return {"subject_count": len(subjects), "record_count": len(study["members"]),
            "subjects_by_task": {task: len(ids) for task, ids in task_subjects.items()},
            "records": records, "eeg_channels_shared": channels, "duplicate_candidates": duplicate_count,
            "repeated_subject_count": sum(n > 1 for n in Counter(
                m["subject_id"] for m in study["members"]).values()),
            "measures": list_measures(studies, study_id),
            "contrasts": [{"id": r["id"], "measure_id": r["parents"][1], "spec": r["payload"]}
                          for r in studies.list(study_id, "CS")]}


def list_measures(studies, study_id):
    return [{"id": r["id"], "spec": r["payload"]} for r in studies.list(study_id, "MS")]


def describe_object(studies, study_id, object_id):
    prefix = object_id.split("-", 1)[0]
    if prefix not in ("MS", "CS", "DC", "IS", "MT", "CT", "AN", "RT", "PW"):
        raise ValueError(tr("未知统计对象类型"))
    obj = studies.get(study_id, object_id, prefix)
    payload = obj["payload"]
    if prefix not in ("MS", "CS", "IS"):
        payload = {"status": payload.get("verdict", payload.get("status", "available")),
                   "row_count": len(payload.get("rows", []))}
    return {**obj, "payload": payload}


def validate_request(studies, study_id, request):
    erp.fields(request, (), ("measure", "measure_id", "contrast", "contrast_spec_id", "inference",
                             "anova", "questions"))
    questions = request.get("questions", [])
    if not isinstance(questions, list) or not all(isinstance(q, str) and q.strip() for q in questions):
        raise ValueError(tr("questions 必须是待确认事项的文本列表"))
    if ("measure" in request and "measure_id" in request
            or "contrast" in request and "contrast_spec_id" in request):
        raise ValueError(tr("同一层选择新规格或已有 ID"))
    study = overview(studies, study_id)
    if study["duplicate_candidates"]:
        raise ValueError(tr("发现疑似重复记录，请在成员表选定保留的记录"))
    measure_id = request.get("measure_id")
    contrast_id = request.get("contrast_spec_id")
    if contrast_id:
        saved = studies.get(study_id, contrast_id, "CS")
        if "measure" in request or (measure_id and saved["parents"][1] != measure_id):
            raise ValueError(tr("已有对比与指定测量版本不一致"))
        measure_id = saved["parents"][1]
    if measure_id:
        measure = studies.get(study_id, measure_id, "MS")["payload"]
    elif "measure" in request:
        measure = erp.measure_spec(request["measure"])
    else:
        raise ValueError(tr("请填写测量规格或引用 measure_id"))
    conditions = {c for entry in study["records"] for c in entry["condition_counts"]}
    if set(measure["conditions"]) - conditions:
        raise ValueError(tr("条件不存在于研究的 Epochs：{conditions}", conditions=", ".join(sorted(set(measure["conditions"]) - conditions))))
    channels = {ch for entry in study["records"] for ch in entry["eeg_channels"]}
    requested = {ch for roi in measure["rois"].values() for ch in roi}
    if requested - channels:
        raise ValueError(tr("没有任何成员包含这些可用 EEG 导联：{channels}", channels=", ".join(sorted(requested - channels))))
    if contrast_id:
        definition = saved["payload"]
    elif "contrast" in request:
        definition = contrast.contrast_spec(request["contrast"], measure)
    else:
        definition = None
    spec = design_check.inference_spec(request["inference"]) if request.get("inference") is not None else None
    anova = validate_anova(request["anova"]) if request.get("anova") is not None else None
    if spec and not definition and anova is None:
        raise ValueError(tr("推断需要明确对比"))
    return {"measure": measure, "contrast": definition, "inference": spec, "anova": anova,
            "questions": questions}


def validate_anova(value):
    erp.fields(value, ("test", "within"), ("between", "correction"))
    spec = {"between": [], "correction": "gg", **value}
    if (spec["test"] not in ("rm_anova", "mixed_anova")
            or not isinstance(spec["within"], list) or not spec["within"]
            or any(f not in ("condition", "roi", "window") for f in spec["within"])
            or len(set(spec["within"])) != len(spec["within"])
            or spec["correction"] not in ("gg", "none")):
        raise ValueError(tr("ANOVA 规格需要 test=rm_anova/mixed_anova、非空 within 维度和 gg/none 校正"))
    if spec["test"] == "rm_anova" and spec["between"]:
        raise ValueError(tr("rm_anova 不接受组间因素，请改用 mixed_anova"))
    if spec["test"] == "mixed_anova" and spec["between"] != ["group"]:
        raise ValueError(tr("mixed_anova 当前需要 between=[group]"))
    return spec


def approve_anova(studies, study_id, metric_table_id, design, decision):
    spec = validate_anova(design)
    table = studies.get(study_id, metric_table_id, "MT")
    review = ReviewDecision(
        new_id("REV"), study_id, "stats_decisions", proposed_by="system",
        proposal={"action": "approve_study_anova", "design": spec},
        evidence={"metric_table_id": metric_table_id, "metric_sha256": table["sha256"],
                  "design_hash": object_hash(spec)},
    )
    review.decide(decision, "user")
    return studies.put(study_id, "RV", review.to_dict(), metric_table_id)


def run_anova(studies, study_id, metric_table_id, design, review_id):
    spec = validate_anova(design)
    table = studies.get(study_id, metric_table_id, "MT")
    consent = studies.get(study_id, review_id, "RV")
    if (consent["parents"] != [study_id, metric_table_id]
            or consent["payload"]["gate"] != "stats_decisions"
            or consent["payload"]["decision"] != "accept"
            or consent["payload"]["decided_by"] != "user"
            or consent["payload"]["evidence"].get("metric_sha256") != table["sha256"]
            or consent["payload"]["evidence"].get("design_hash") != object_hash(spec)):
        raise ValueError(tr("ANOVA 需要实验者确认当前测量表和设计版本"))
    rows = [r for r in table["payload"]["rows"] if r["value"] is not None
            and "below_min_trials" not in r["flags"]
            and not {"condition_missing", "no_trials"} & set(r["flags"])]
    if not rows:
        raise ValueError(tr("没有满足最少试次要求的测量行"))
    import pandas as pd
    frame = pd.DataFrame(rows)
    if frame["subject_id"].nunique() < 2:
        raise ValueError(tr("ANOVA 至少需要 2 名被试"))
    factors = list(spec["within"])
    if "group" in spec["between"]:
        frame["group"] = frame["group"].fillna("all")
        result = mixed_anova(frame, "value", "subject_id", ["group"], factors, spec["correction"])
    else:
        result = rm_anova(frame, "value", "subject_id", factors, spec["correction"])
    payload = {
        "status": "inference_ready", "design": spec, "rows": result.to_dict("records"),
        "metric_table_id": metric_table_id,
        "assumptions": ["每个被试的 within cell 使用测量表中的均值",
                        "缺 cell 被试由设计后端排除并保留可追溯记录",
                        "GG 校正仅在 correction=gg 时应用"],
    }
    return studies.put(study_id, "AN", payload, metric_table_id, review_id)


def submit_request(studies, study_id, request):
    """Validate drafts without saving definitions or starting computations."""
    try:
        specs = validate_request(studies, study_id, request)
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "needs_input", "errors": [str(exc)]}
    return {"status": "needs_input" if specs["questions"] else "valid", "errors": []}


def save_measure(studies, study_id, spec):
    return studies.put(study_id, "MS", erp.measure_spec(spec))


def save_contrast(studies, study_id, measure_id, spec):
    measure = studies.get(study_id, measure_id, "MS")
    return studies.put(study_id, "CS", contrast.contrast_spec(spec, measure["payload"]), measure_id)


def save_inference(studies, study_id, contrast_id, spec):
    studies.get(study_id, contrast_id, "CT")
    return studies.put(study_id, "IS", design_check.inference_spec(spec), contrast_id)


def execute_request(studies, study_id, request):
    """An optional local composition of the same separately callable tools."""
    from ..tools.registry import run_study_tool

    if studies.stale(study_id):
        raise ValueError(tr("研究的 Epochs 已更新，请刷新快照后重新提取，或按旧 ID 重放"))
    specs = validate_request(studies, study_id, request)
    if specs["questions"]:
        return {"status": "needs_input", "questions": specs["questions"]}
    measure = save_measure(studies, study_id, specs["measure"])
    metrics = run_study_tool(studies, "extract_measures", study_id, measure_id=measure["id"])
    result = {"status": "measurements_delivered", "measure_id": measure["id"], "metric_table_id": metrics["id"]}
    if specs["anova"] is not None:
        return {**result, "status": "awaiting_anova_review", "anova_pending": specs["anova"],
                "reasons": ["ANOVA 设计已校验，等待实验者确认后执行"]}
    if specs["contrast"] is None:
        return result
    definition = save_contrast(studies, study_id, measure["id"], specs["contrast"])
    table = run_study_tool(studies, "compute_contrast", study_id, table_id=metrics["id"],
                           contrast_spec_id=definition["id"])
    spec = save_inference(studies, study_id, table["id"], specs["inference"]) if specs["inference"] else None
    check = run_study_tool(studies, "check_design", study_id, contrast_id=table["id"],
                           **({"inference_id": spec["id"]} if spec else {}))
    status = check["payload"]["verdict"]
    result.update(status="awaiting_stats_decisions" if status == "ok" else status,
                  contrast_id=table["id"], contrast_spec_id=definition["id"],
                  design_check_id=check["id"], reasons=check["payload"]["reasons"])
    if spec:
        result["inference_id"] = spec["id"]
    try:
        result["figure"] = run_study_tool(studies, "plot_study_contrast", study_id, contrast_id=table["id"])
    except ValueError as exc:
        result["figure_pending"] = str(exc)
    return result


def replay(studies, study_id, measure_id, contrast_spec_id=None, inference_id=None, review_id=None):
    metrics = erp.extract(studies, study_id, measure_id)
    result = {"metric_table_id": metrics["id"]}
    if contrast_spec_id:
        table = contrast.compute(studies, study_id, metrics["id"], contrast_spec_id)
        result["contrast_id"] = table["id"]
        check = design_check.check(studies, study_id, table["id"], inference_id)
        result["design_check_id"] = check["id"]
        if review_id:
            result["result_id"] = inference.fit(studies, study_id, check["id"], review_id)["id"]
    return result
