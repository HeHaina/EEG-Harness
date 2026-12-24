# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Portable study rules; no per-record decisions or file paths in the envelope."""

from pathlib import Path
import json
import re
from ..core.objects import object_hash
from ..core.study import _write
from ..i18n import tr
from ..intake.rules import IntakeRule


def project(cfg, outputs, channels=(), *, sfreq=None):
    values = {
        k: cfg[k]
        for k in (
            "notch",
            "resample",
            "reference",
            "reference_stage",
            "reference_channels",
        )
        if k in cfg
    }
    for key, fields in (
        ("filter", ("l_freq", "h_freq")),
        ("epoch", ("tmin", "tmax", "baseline")),
    ):
        values[key] = {k: v for k, v in (cfg.get(key) or {}).items() if k in fields}
    decision = cfg.get("confirmed_intake") or cfg.get("intake") or {}
    if (
        decision.get("rules")
        or cfg.get("wideband_ica_anchor")
        or cfg.get("filter_engine") not in (None, "mne")
        or (cfg.get("filter") or {}).get("engine") not in (None, "mne")
    ):
        raise ValueError(tr("此方案含独立处理链或复合事件规则，不能用简化规则代替"))
    aux = {ch["name"] for ch in channels if ch["type"] not in ("eeg", "seeg", "ecog")}
    ica = cfg.get("ica") or {}
    portable_ica = {key: ica[key] for key in ("n_components", "method", "artifact_detector", "iclabel_thresholds")
                    if ica.get(key) is not None}
    if portable_ica:
        values["ica"] = portable_ica
    erp = cfg.get("erp") or {}
    portable_erp = {key: erp[key] for key in ("aggregator", "bandwidth_quantile", "trim_fraction") if key in erp}
    if cfg.get("evoked_aggregator") and "aggregator" not in portable_erp:
        portable_erp["aggregator"] = cfg["evoked_aggregator"]
    if portable_erp:
        values["erp"] = portable_erp
    values["intake"] = {
        k: decision[k] for k in ("source", "conditions", "rename") if k in decision
    }
    values["intake"]["drop"] = [ch for ch in decision.get("drop", []) if ch in aux]
    result={"values":values,"outputs":list(outputs)}
    if sfreq is not None:
        result["acquisition"]={"sfreq":float(sfreq),"required_eeg":[c["name"] for c in channels if c["type"]=="eeg" and c["name"] not in decision.get("drop",[])]}
    return result


def project_execution(store, job_id):
    from ..control.context import intake

    if not job_id or store.load_job(job_id)["state"] != "completed":
        raise ValueError(tr("请先选择已完成并确认的执行版本"))
    plan = store.load_plan(job_id)
    config = store.load_config(job_id) or {}
    confirmed, _ = intake(store, job_id)
    if not confirmed:
        raise ValueError(tr("该执行没有可核验的已确认入场规则"))
    gates = {review.gate: review for review in store.load_reviews(job_id)}
    if any(not (gate in gates and gates[gate].decided_by == "user"
                and gates[gate].decision in {"accept", "modify"}) for gate in plan.requires_review):
        raise ValueError(tr("请先选择已完成并确认的执行版本"))
    path = store.job_dir(job_id) / "work" / "input_evidence.json"
    evidence = json.loads(path.read_bytes())
    outputs = ["report" if step.name == "generate_report" else step.name for step in plan.steps
               if step.name in {"compute_erp", "compute_metrics", "generate_report"}]
    return project({**config, "confirmed_intake": confirmed}, outputs, evidence["channels"],
                   sfreq=evidence.get("sample_rate"))


def save(root, payload):
    h = object_hash(payload)
    ident = "PRT-" + h[:24]
    path = Path(root) / "_protocols" / (ident + ".json")
    _write(path, dict(id=ident, sha256=h, payload=payload))
    return ident


def load(root, ident):
    if not re.fullmatch("PRT-[a-f0-9]{24}", ident):
        raise ValueError(tr("无效方案编号"))
    obj = json.loads((Path(root) / "_protocols" / (ident + ".json")).read_bytes())
    h = object_hash(obj["payload"])
    if obj["sha256"] != h or obj["id"] != ident or ident != "PRT-" + h[:24]:
        raise ValueError(tr("方案指纹不匹配"))
    return obj["payload"]


def preview_protocol_match(protocol, profiles):
    v = protocol["values"]
    rule = v["intake"]
    rows = []
    for p in profiles:
        channels = p.get("channels", [])
        source = rule.get("source", "annotations")
        conditions = rule.get("conditions") or {}
        check = IntakeRule(
            "", rule.get("rename", {}), rule.get("drop", []), source, conditions
        )
        errors = check.validate(p)
        if p.get("error"):
            errors.append(p["error"])
        sf = p.get("sfreq", 0)
        acquisition=protocol.get("acquisition",{})
        if acquisition and (set(acquisition["required_eeg"])-{c["name"] for c in channels if c["kind"]=="eeg"}):
            errors.append("缺少方案要求的 EEG 导联")
        if acquisition and not v.get("resample") and sf!=acquisition["sfreq"]:
            errors.append("采样率与课题方案不一致且未指定重采样")
        if any(
            f and f >= sf / 2
            for f in [
                (v.get("filter") or {}).get("h_freq"),
                *(
                    v.get("notch")
                    if isinstance(v.get("notch"), list)
                    else [v.get("notch")]
                ),
            ]
        ):
            errors.append("采样率不足")
        available = {
            rule.get("rename", {}).get(c["name"], c["name"])
            for c in channels
            if c["kind"] == "eeg"
            and c["name"] not in set(p.get("bads", []) + rule.get("drop", []))
        }
        missing_reference = sorted(set(v.get("reference_channels") or []) - available)
        if missing_reference:
            errors.append("参考电极缺失或已标坏")
        counts = p.get("event_sources", {}).get(source, {})
        dictionary = p.get("event_dictionary", {})
        expected = {}
        for name, codes in conditions.items():
            for code in codes:
                expected.setdefault(str(code), []).append(name)
        events = []
        for code, names in sorted(expected.items()):
            actual = dictionary.get(code)
            normalized = {str(name).strip().casefold() for name in names}
            semantic = "unverified" if not actual else "agree" if str(actual).strip().casefold() in normalized else "conflict"
            events.append(dict(code=code, conditions=names, count=counts.get(code, 0),
                               actual=actual, semantic=semantic))
        missing = sorted(
            {c for marks in conditions.values() for c in marks} - set(counts)
        )
        rows.append(
            dict(
                path=p["path"],
                binding=p.get("binding"),
                status="conflict" if errors or any(event["semantic"] == "conflict" for event in events)
                else "map" if missing else "match",
                errors=errors,
                missing=missing,
                counts=counts,
                events=events,
                missing_reference=missing_reference,
            )
        )
    return rows


def binding(path):
    from ..core.objects import sha256_file
    from ..io.companions import signal_companions
    from ..io.bids import find_bids_companions

    p = Path(path)
    if not p.is_file():
        raise ValueError(tr("目录型单记录尚不支持课题方案指纹"))
    return object_hash(
        {
            str(q): sha256_file(q)
            for q in {p, *signal_companions(p), *find_bids_companions(p).values()}
        }
    )


def scan(protocol, paths):
    from ..pipeline.intake import inspect
    from ..io.registry import read_raw

    profiles = []
    for path in paths:
        try:
            with read_raw(path, preload=False) as raw:
                ev = inspect(raw, path)
                profiles.append(
                    dict(
                        path=path,
                        binding=binding(path),
                        sfreq=ev["sample_rate"],
                        bads=list(raw.info["bads"]) + ev["bids_bad_channels"],
                        channels=[
                            dict(name=c["name"], kind=c["type"]) for c in ev["channels"]
                        ],
                        event_sources=ev["counts"],
                    )
                )
        except Exception as exc:
            profiles.append(dict(path=path, error=str(exc)))
    return preview_protocol_match(protocol, profiles)
