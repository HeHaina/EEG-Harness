# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Confirmed local routing: draft -> immutable manifest -> sequential resumable worker."""

import csv
import json
import re
import shutil
import sqlite3
from pathlib import Path
from ..core.objects import Plan, PlanStep, object_hash, new_id, now_iso
from ..core.store import JobStore, atomic_output
from ..config.resolver import load_json, load_paradigms
from ..intake.profiler import profile_file
from ..intake.cluster import cluster_profiles
from ..intake.rules import IntakeRule
from ..io.registry import detect_format
from ..core.objects import sha256_file
from ..i18n import tr
from ..pipeline.runner import Runner, create_job
from .worklist import Worklist

TEMPLATES = load_paradigms()


def profile_record(name):
    try:
        raw_profile = profile_file(name)
        if any(i["kind"] == "read_error" for i in raw_profile["issues"]):
            raise ValueError(tr("无法读取连续信号"))
        return {**raw_profile, "object": "raw"}
    except Exception:
        if Path(name).suffix.lower() not in {".set", ".fif"}:
            raise
    import mne, numpy as np
    from ..intake.profiler import normalize_channel_name

    ep = (
        mne.read_epochs(name, preload=False, verbose=False)
        if Path(name).suffix.lower() == ".fif"
        else mne.read_epochs_eeglab(name, verbose=False)
    )
    chans = [
        dict(name=n, normalized=normalize_channel_name(n), kind=k)
        for n, k in zip(ep.ch_names, ep.get_channel_types())
    ]
    return dict(
        object="epochs",
        path=name,
        format=detect_format(name),
        sfreq=float(ep.info["sfreq"]),
        n_channels=len(chans),
        n_samples=len(ep.events) * len(ep.times),
        issues=[],
        channels=chans,
        channel_signature=sorted(
            c["normalized"].casefold() for c in chans if c["kind"] == "eeg"
        ),
        event_sources={
            "epochs": {
                k: int(np.sum(ep.events[:, 2] == code))
                for k, code in ep.event_id.items()
            }
        },
        event_signature={"epochs": sorted(ep.event_id)},
        suggested_rule={"rename": {}, "drop": [], "event_source": "epochs"},
    )


def stamp(name):
    from ..io.companions import signal_companions

    p = Path(name)
    if p.is_dir():
        paths = [c for c in sorted(p.rglob("*")) if c.is_file()]
    else:
        paths = [p, *signal_companions(p)]
    return {str(c.resolve()): sha256_file(c) for c in paths if c.is_file()}


def draft(paths):
    profiles = []
    issues = []
    for name in dict.fromkeys(str(Path(p).resolve()) for p in paths):
        try:
            p = profile_record(name)
            p["format"] = detect_format(name)
            p["files"] = stamp(name)
            # Equal event tokens need not have equal meaning across acquisition tasks.
            task = re.search(r"(?:^|_)task-([^_]+)", Path(name).stem, re.I)
            run = re.fullmatch(r"S\d{3}R(\d{2})", Path(name).stem, re.I)
            p["protocol"] = (
                "task:" + task[1] if task else "run:" + run[1] if run else ""
            )
            p["schema_fingerprint"] = object_hash(
                [
                    p["object"],
                    p["format"],
                    p["channel_signature"],
                    p["event_signature"],
                    p["sfreq"],
                    p["protocol"],
                ]
            )
            if any(i["kind"] in ("nonfinite", "read_error") for i in p["issues"]):
                raise ValueError(tr("信号异常或读取失败"))
            profiles.append(p)
        except Exception as e:
            issues.append({"path": name, "reason": str(e)})
    return cluster_profiles(profiles), issues


def summary(c):
    p = c.profiles[0]
    return dict(
        cluster=c.cluster_id,
        count=len(c.members),
        format=p["format"],
        sfreq=p["sfreq"],
        channels=p["n_channels"],
        event_count=sum(map(len, p["event_signature"].values())),
        motor_pair={"c3", "c4"} <= set(p["channel_signature"]),
    )


def suggest(clusters):
    from ..agent.llm import chat

    payload = [summary(c) for c in clusters]
    reply = chat(
        [
            {
                "role": "system",
                "content": "Propose a JSON mapping cluster ID -> p300_v1, mi_v1, resting_v1 or skip. Abstain (skip) when ambiguous.",
            },
            {"role": "user", "content": json.dumps(payload)},
        ],
        force_json=True,
    )
    choices = json.loads(reply["content"])
    if set(choices) != {c.cluster_id for c in clusters} or any(
        t not in {*TEMPLATES, "skip"} for t in choices.values()
    ):
        raise ValueError(tr("模型返回的路由不符合模板白名单"))
    return choices


def freeze(
    root, clusters, choices, issues, session_id, overrides=None, event_maps=None
):
    rows = []
    skipped = list(issues)
    for c in clusters:
        key = choices[c.cluster_id]
        if key == "skip":
            skipped.extend({"path": p, "reason": "人工排除"} for p in c.members)
            continue
        t = TEMPLATES[key]
        rule = IntakeRule(
            c.cluster_id, mode=t["prerequisites"]["mode"], **c.candidate_rule
        )
        band = (overrides or {}).get(c.cluster_id) or t["processing"]["filter"]
        if not 0 < float(band["l_freq"]) < float(band["h_freq"]):
            raise ValueError(tr("滤波上下限必须为递增正数"))
        for p in c.profiles:
            errors = rule.validate(p)
            if p["object"] not in t["prerequisites"]["objects"]:
                errors.append("模板不接受此数据对象")
            required = {v.casefold() for v in t["prerequisites"]["required_channels"]}
            if not required <= set(p["channel_signature"]):
                errors.append("模板缺少必需通道")
            if len(p["channel_signature"]) < t["prerequisites"]["min_eeg"]:
                errors.append("EEG 导联数量不足")
            if p["object"] == "raw" and band["h_freq"] >= p["sfreq"] / 2:
                errors.append("滤波上限超过奈奎斯特范围")
            mapping = (event_maps or {}).get(
                c.cluster_id, t["epoching"].get("event_map", {})
            )
            if p["object"] == "raw" and key != "resting_v1":
                known = set(p["event_signature"].get(rule.event_source, []))
                if not mapping or any(
                    not {s.strip() for s in str(code).split(">")} <= known
                    for codes in mapping.values()
                    for code in codes
                ):
                    errors.append("条件映射包含不存在的事件")
            if errors:
                skipped.append({"path": p["path"], "reason": "；".join(errors)})
                continue
            rows.append(
                dict(
                    path=p["path"],
                    cluster=c.cluster_id,
                    template=key,
                    job=new_id("JOB"),
                    rule=rule.to_dict(),
                    filter=band,
                    event_map=mapping,
                    object=p["object"],
                    files=p["files"],
                    estimated_bytes=64 * 1024**2
                    + 8 * 10 * p["n_channels"] * p["n_samples"],
                    qc=[i["kind"] for i in p["issues"]],
                )
            )
    if not rows:
        raise ValueError(tr("没有可运行记录；请检查范式、事件和采样率"))
    body = dict(
        id=new_id("BATCH"),
        session_id=session_id,
        created=now_iso(),
        rows=rows,
        excluded=skipped,
        templates={k: TEMPLATES[k] for k in {r["template"] for r in rows}},
    )
    target = Path(root) / "_batches" / body["id"]
    target.mkdir(parents=True)
    (target / "route.json").write_text(
        json.dumps(
            dict(body=body, sha256=object_hash(body)), ensure_ascii=False, indent=2
        ),
        encoding="utf8",
    )
    return target


def available_memory():
    try:
        import psutil

        return psutil.virtual_memory().available
    except ImportError:
        raise RuntimeError(tr("内存估算需要 psutil"))


def run(root, folder):
    from .sessions import SessionStore
    from ..agent.planner import default_spec

    root = Path(root)
    folder = Path(folder)
    wrapper = load_json(folder / "route.json")
    body = wrapper["body"]
    if object_hash(body) != wrapper["sha256"]:
        raise ValueError(tr("已冻结路由校验失败"))
    jobs = JobStore(root)
    runner = Runner(jobs)
    sessions = SessionStore(root / "_sessions")
    wl = Worklist(root)
    from contextlib import closing

    with closing(
        sqlite3.connect(root / "_batches" / "worker.lock.sqlite", timeout=0)
    ) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        (folder / "paused").unlink(missing_ok=True)
        results = []
        for r in body["rows"]:
            jid = r["job"]
            t = body["templates"][r["template"]]
            rest = r["template"] == "resting_v1"
            if (folder / "pause").exists():
                (folder / "paused").touch()
                break
            status = ""
            detail = ""
            try:
                if r["estimated_bytes"] > available_memory() * 0.65:
                    raise ValueError(tr("内存余量不足，未启动"))
                if r["estimated_bytes"] > shutil.disk_usage(root).free:
                    raise ValueError(tr("暂存磁盘空间不足"))
                if stamp(r["path"]) != r["files"]:
                    raise ValueError(tr("输入或配套文件已变更，须重新体检"))
                if not jobs.exists(jid):
                    steps = [
                        ("discover_records", None),
                        ("inspect_input", "review_intake"),
                        ("preprocess", None),
                        ("ica_review", "review_ica"),
                        ("apply_ica", None),
                        (
                            "build_resting_epochs" if rest else "build_epochs",
                            "review_epochs",
                        ),
                    ]
                    if r.get("object") == "epochs":
                        steps = [
                            ("discover_records", None),
                            ("import_review_epochs", "review_epochs"),
                        ]
                    if r["template"] == "p300_v1":
                        steps.extend([("compute_erp", None), ("compute_metrics", None)])
                    else:
                        steps.append(("paradigm_features", None))
                    config = {k: v for k, v in t["processing"].items() if k != "gates"}
                    config["filter"] = r.get("filter", config["filter"])
                    if not rest:
                        rule = r["rule"]
                        config["intake"] = dict(
                            source=rule["event_source"],
                            rename=rule["rename"],
                            drop=rule["drop"],
                            conditions=r.get("event_map", t["epoching"]["event_map"]),
                        )
                    if rest:
                        config["resting"] = t["epoching"]
                        config["intake"] = dict(
                            source="continuous",
                            conditions={},
                            rename=r["rule"]["rename"],
                            drop=r["rule"]["drop"],
                        )
                    else:
                        config["epoch"] = {
                            k: t["epoching"][k] for k in ("tmin", "tmax", "baseline")
                        }
                    plan = Plan(
                        jid,
                        r["template"],
                        "batch_route",
                        source="manual",
                        input_root=r["path"],
                        profile_id="erp_default",
                        steps=[
                            PlanStep(f"step{i+1}", n, gate=g)
                            for i, (n, g) in enumerate(steps)
                        ],
                        requires_review=[g for n, g in steps if g],
                        parsed={
                            "route_hash": wrapper["sha256"],
                            "paradigm_preset": config,
                            "intake_rule": r["rule"],
                            "template": r["template"],
                            "features": t["features"],
                        },
                    )
                    create_job(jobs, plan, default_spec())
                sid = body["session_id"]
                if not any(s["job_id"] == jid for s in sessions.get(sid)["runs"]):
                    sessions.link_run(
                        sid,
                        {
                            "job_id": jid,
                            "request": r["template"],
                            "input_root": r["path"],
                            "created_at": now_iso(),
                        },
                    )
                from .batch_cache import ACTIVE

                token = ACTIVE.set(True)
                try:
                    job = runner.run(jid)
                finally:
                    ACTIVE.reset(token)
                status = job["state"]
                detail = job.get("error") or ""
                wl.register(
                    r["path"],
                    paradigm=r["template"],
                    job_id=jid,
                    qc="；".join(r["qc"]) or "未见初筛异常",
                )
            except Exception as exc:
                status = "未执行"
                detail = str(exc)
            qc_meta={}
            if jobs.exists(jid):
                active=jobs.active_id(jid,"epochs")
                qc_meta=next((a.meta for a in jobs.load_manifest(jid).artifacts if a.artifact_id==active),{})
            results.append(
                dict(
                    job_id=jid,
                    template=r["template"],
                    state=status,
                    qc=";".join(r["qc"]),
                    n_anchor_events=qc_meta.get("n_anchor_events",""),
                    n_epochs=qc_meta.get("n_epochs",""),
                    drop_reasons=json.dumps(qc_meta.get("drop_reasons",{}),ensure_ascii=False),
                    condition_counts=json.dumps(qc_meta.get("condition_counts",{}),ensure_ascii=False),
                    excluded_before_epoching=qc_meta.get("excluded_before_epoching",""),
                    reason=detail,
                    path=r["path"],
                )
            )
            with atomic_output(folder / "qc.csv",
                mode="w", encoding="utf-8-sig", newline=""
            ) as fp:
                w = csv.DictWriter(fp, fieldnames=list(results[0]))
                w.writeheader()
                w.writerows(results)
                for bad in body["excluded"]:
                    w.writerow(
                        dict(path=bad["path"], state="隔离", reason=bad["reason"])
                    )
    return results


if __name__ == "__main__":
    import sys

    run(sys.argv[1], sys.argv[2])
