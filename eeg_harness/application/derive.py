# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from ..core.objects import Event, Plan, new_id, now_iso, object_hash
from ..i18n import tr
from ..pipeline.runner import create_job

# 定义“改了哪个配置域 → 必须从哪一步开始重算，哪些下游审批禁止继承”
INVALIDATE_FROM = {
    "intake": (
        "inspect_input",
        {
            "review_intake",
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "filter": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "notch": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "record_interpolate": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "resample": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "reference": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "reference_stage": (
        "preprocess",
        {
            "review_ica",
            "review_eog",
            "review_epochs",
            "stats_decisions",
            "report_final",
        },
    ),
    "ica": (
        "ica_review",
        {"review_ica", "review_epochs", "stats_decisions", "report_final"},
    ),
    "epoch": ("build_epochs", {"review_autoreject","review_epochs", "stats_decisions", "report_final"}),
    "resting": ("build_resting_epochs", {"review_epochs", "stats_decisions", "report_final"}),
    "erp": ("compute_erp", {"stats_decisions", "report_final"}),
    "mi": ("compute_metrics", {"stats_decisions", "report_final"}),
    "tfr": ("compute_metrics", {"stats_decisions", "report_final"}),
    "psd": ("compute_metrics", {"stats_decisions", "report_final"}),
    "connectivity": ("compute_metrics", {"stats_decisions", "report_final"}),
    "feature_operators": ("compute_metrics", {"stats_decisions", "report_final"}),
    "metric_windows": ("compute_metrics", {"stats_decisions", "report_final"}),
    "contrast": ("describe_contrast", {"stats_decisions", "report_final"}),
    "stats": ("run_stats", {"stats_decisions", "report_final"}),
}

L0_KEYS = frozenset({"plot_options", "deliverables", "requested_deliverables"})
L1_KEYS = frozenset({"erp", "mi", "tfr", "psd", "connectivity", "feature_operators", "metric_windows", "contrast", "stats"})
L2_KEYS = frozenset({"epoch", "epoch_qc_uv", "epoch_qc_mode", "resting"})
L3_KEYS = frozenset({"ica"})


def classify_rework_tier(top_keys: set[str]) -> str:
    """Classify changed top-level config keys into minimal-cost rework tiers L0..L4."""
    keys = set(top_keys or ())
    if not keys or keys <= L0_KEYS:
        return "L0"
    if keys <= (L0_KEYS | L1_KEYS):
        return "L1"
    if keys <= (L0_KEYS | L1_KEYS | L2_KEYS):
        return "L2"
    if keys <= (L0_KEYS | L1_KEYS | L2_KEYS | L3_KEYS):
        return "L3"
    return "L4"


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_record_patch(base, patch):
    updated = deep_merge(base, patch)
    if "metric_windows" in patch:
        # A renamed window replaces the old interval in both downstream consumers.
        updated["metric_windows"] = copy.deepcopy(patch["metric_windows"])
        if updated.get("study_report"):
            updated["study_report"]["windows"] = copy.deepcopy(patch["metric_windows"])
    return updated


def diff_dicts(
    old: dict[str, Any], new: dict[str, Any], prefix: str = ""
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for k in sorted(set(old) | set(new)):
        if k in {"config_hash", "plan_hash", "provenance"}:
            continue
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(old.get(k), dict) and isinstance(new.get(k), dict):
            changes.extend(diff_dicts(old[k], new[k], path))
        elif old.get(k) != new.get(k):
            changes.append({"key": path, "before": old.get(k), "after": new.get(k)})
    return changes


def validate_patch(patch):
    if (
        not isinstance(patch, dict)
        or not patch
        or set(patch) - {"ica", "reference_stage"}
    ):
        raise ValueError(tr("仅支持修改 ICA 成分数与平均参考时机"))
    if "ica" in patch:
        cfg = patch["ica"]
        allowed_ica_keys = {
            "n_components",
            "method",
            "artifact_detector",
            "iclabel_thresholds",
            "random_state",
            "fit_params",
            "allow_fastica_with_iclabel",
        }
        if not isinstance(cfg, dict) or not cfg or set(cfg) - allowed_ica_keys:
            raise ValueError(tr("须明确 ICA 成分数"))
        if cfg.get("method", "fastica") not in ("fastica", "infomax") or cfg.get("artifact_detector", "rule_based") not in ("rule_based", "mne_icalabel"):
            raise ValueError(tr("请选择有效的 ICA 方法和成分检测器"))
        if "fit_params" in cfg and cfg["fit_params"] is not None and not isinstance(cfg["fit_params"], dict):
            raise ValueError(tr("无效 ICA 拟合参数"))
        if "allow_fastica_with_iclabel" in cfg and type(cfg["allow_fastica_with_iclabel"]) is not bool:
            raise ValueError(tr("无效 ICA 确认标志"))
        if "iclabel_thresholds" in cfg:
            thresholds = cfg["iclabel_thresholds"]
            if (not isinstance(thresholds, dict) or not thresholds or
                    set(thresholds) - {"eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"} or
                    any(type(v) not in (float, int) or not 0 <= v <= 1 for v in thresholds.values())):
                raise ValueError(tr("无效 ICLabel 类别或概率阈值"))
        if "random_state" in cfg:
            rs = cfg["random_state"]
            if type(rs) is not int or rs < 0:
                raise ValueError(tr("无效随机种子"))
        n = cfg.get("n_components", 2)
        if not (type(n) is int and n >= 2 or type(n) is float and 0 < n < 1):
            raise ValueError(tr("无效 ICA 成分数"))
    if "reference_stage" in patch and patch["reference_stage"] not in (
        "pre_ica",
        "post_ica",
    ):
        raise ValueError(tr("无效参考时机"))


def fork_run_with_patch(
    workspace,
    session_id: str,
    base_job_id: str,
    config_patch: dict[str, Any],
    *,
    reason: str = "",
    reuse=True,
    compare_after=True,
    trigger_message_id: str = "",
    derived_job_id: str = "",
) -> dict[str, Any]:
    """基于 base_job_id 的冻结配置做确定性 Patch，新建独立派生 Job，绝不篡改原 Job。"""
    store = workspace.store
    sess = workspace.sessions.get(session_id)
    if base_job_id not in {r["job_id"] for r in sess["runs"]}:
        raise ValueError(tr("基准执行不属于当前对话"))
    if trigger_message_id and not any(
        m["message_id"] == trigger_message_id for m in sess["messages"]
    ):
        raise ValueError(tr("消息不属于当前对话"))
    if set(config_patch) <= {'ica','reference_stage'}:
        validate_patch(config_patch)
    base_plan = store.load_plan(base_job_id)
    base_cfg = store.load_config(base_job_id) or {}
    from .record_patch import normalize_patch, validate
    config_patch = normalize_patch(config_patch)
    validate(store, base_job_id, base_cfg, config_patch)
    if not base_cfg:
        raise ValueError(tr("基准执行没有冻结配置"))
    if "ica" in config_patch and not any(
        s.name == "ica_review" for s in base_plan.steps
    ):
        raise ValueError(tr("当前执行没有 ICA 分解步骤"))
    if "ica" in config_patch and (
        base_plan.parsed.get("ica_engine") not in (None, "mne")
        or (base_cfg.get("ica") or {}).get("engine") not in (None, "mne")
        or base_cfg.get("ica_engine") not in (None, "mne")
    ):
        raise ValueError(tr("此独立分解不支持修改通用 ICA 参数"))
    base_spec = store.load_spec(base_job_id)

    if config_patch.get("reference_stage") and (
        config_patch.get("reference", base_cfg.get("reference")) not in {"average", "linked_mastoids"}
        or not any(s.name == "apply_ica" for s in base_plan.steps)
    ):
        raise ValueError(
            tr("修改参考时机需要平均或双侧乳突参考，并包含 ICA 应用步骤")
        )
    new_cfg = apply_record_patch(base_cfg, config_patch)
    if "filter" in config_patch and base_cfg.get("wideband_ica_anchor"):
        flt = new_cfg["filter"]
        new_cfg["wideband_ica_anchor"] = flt["l_freq"] < 1.0
        if new_cfg["wideband_ica_anchor"]:
            new_cfg["wideband_filter"] = dict(l_freq=1.0, h_freq=max(40.0, flt["h_freq"]))
        else:
            new_cfg.pop("wideband_filter", None)
    changes = diff_dicts(base_cfg, new_cfg)
    if not changes:
        raise ValueError(tr("补丁未产生任何实际参数变化，已取消派生"))

    top_keys = {c["key"].split(".")[0] for c in changes}
    if "metric_windows" in config_patch:
        # study_report.windows mirrors this edit, with the same review boundary.
        top_keys.discard("study_report")
        top_keys.add("metric_windows")
    rework_tier = classify_rework_tier(top_keys)
    must_reconfirm = set()
    for key in top_keys:
        _, gates = INVALIDATE_FROM.get(
            "epoch" if key in {"epoch_qc_uv", "epoch_qc_mode"} else key,
            (
                "preprocess",
                {"review_ica", "review_epochs", "stats_decisions", "report_final"},
            ),
        )
        must_reconfirm |= gates

    if top_keys - (L0_KEYS | L1_KEYS) and any(s.name=="detect_epoch_artifacts" for s in base_plan.steps):
        must_reconfirm.add("review_autoreject")
    must_reconfirm.intersection_update(base_plan.gates)
    if base_spec and base_spec.is_frozen:
        base_spec.frozen_by = base_spec.frozen_at = None
        base_spec.touch()
    new_plan = copy.deepcopy(base_plan)
    new_plan.job_id = (
        str(derived_job_id)
        if derived_job_id
        else ("JOB-" + object_hash([session_id, trigger_message_id, base_job_id])[:24] if trigger_message_id else new_id("JOB"))
    )
    new_plan.raw_request = reason or f"派生自 {base_job_id}：" + "；".join(
        f"{c['key']}={c['after']}" for c in changes
    )
    new_plan.parsed = {
        **(base_plan.parsed or {}),
        "session_id": session_id,
        "forked_from": base_job_id,
        "parent_ref": {
            "schema_version": 1,
            "source_kind": "workspace",
            "store_id": "workspace",
            "store_root": str(store.root.resolve()),
            "job_id": base_job_id,
        },
        "config_diff": changes,
        "rework_tier": rework_tier,
        "reuse_clean_raw": bool(reuse and rework_tier in {"L1", "L2"}),
        "reuse_reviewed_epochs": bool(reuse and rework_tier == "L1"),
        "reuse_preprocess": bool(reuse and rework_tier == "L3"),
        "compare_after": bool(compare_after),
        "must_reconfirm_gates": sorted(must_reconfirm),
    }
    new_plan.created_at = now_iso()
    new_plan.parsed["config_overrides"] = apply_record_patch(
        new_plan.parsed.get("config_overrides", {}), config_patch
    )
    new_plan.plan_hash = ""
    new_plan.plan_hash = object_hash(new_plan.to_dict())

    # 重新冻结配置哈希；不复制下游已批准的统计/报告闸门
    for change in changes:
        new_cfg.setdefault("provenance", {})[change["key"]] = "fork_patch"
    new_cfg["plan_hash"] = new_plan.plan_hash
    new_cfg.pop("config_hash", None)
    new_cfg["config_hash"] = object_hash(new_cfg)
    if store.job_dir(new_plan.job_id).exists():
        raise ValueError(tr("执行编号冲突"))
    create_job(store, new_plan, base_spec)
    store.save_config(new_plan.job_id, new_cfg)
    store.append_event(
        Event(
            now_iso(),
            new_plan.job_id,
            "user",
            "job.forked",
            base_job_id,
            {"changes": changes, "must_reconfirm": sorted(must_reconfirm)},
        )
    )
    run_meta = {
        "job_id": new_plan.job_id,
        "request": new_plan.raw_request,
        "input_root": new_plan.input_root,
        "forked_from": base_job_id,
        "trigger_message_id": trigger_message_id,
        "created_at": now_iso(),
    }
    workspace.sessions.link_run(session_id, run_meta, trigger_message_id)
    from .cohort_state import ensure_cohort_state, make_slot_key, register_candidate_job

    ensure_cohort_state(workspace, session_id)
    from .cohort_state import find_slot_for_job
    slot_key = find_slot_for_job(workspace, session_id, base_job_id)["slot_key"]
    register_candidate_job(workspace, session_id, slot_key, new_plan.job_id, adopt=False)
    return {
        "job_id": new_plan.job_id,
        "base_job_id": base_job_id,
        "slot_key": slot_key,
        "changes": changes,
        "must_reconfirm": sorted(must_reconfirm),
    }


def fork_cohort_with_patch(
    workspace,
    session_id: str,
    config_patch: dict[str, Any],
    *,
    label: str = "",
    reason: str = "",
    reuse: bool = True,
    compare_after: bool = True,
    activate: bool = True,
    trigger_message_id: str = "",
) -> dict[str, Any]:
    """Fork every adopted member slot in a cohort together, preserving the prior cohort snapshot."""
    from .cohort_state import (
        ensure_cohort_state,
        get_adopted_slots,
        register_cohort_snapshot,
    )

    adopted_slots = get_adopted_slots(workspace, session_id)
    if not adopted_slots:
        raise ValueError(tr("当前会话没有可派生的队列成员"))

    state = ensure_cohort_state(workspace, session_id)
    cohorts = state.get("cohorts") or {}
    next_idx = len(cohorts) + 1
    if "cohort-1" not in cohorts:
        next_idx = max(2, next_idx)
    cohort_id = f"cohort-{next_idx}"
    while cohort_id in cohorts:
        next_idx += 1
        cohort_id = f"cohort-{next_idx}"

    forked_runs: list[dict[str, Any]] = []
    slot_job_map: dict[str, str] = {}
    for slot in adopted_slots:
        base_jid = slot["adopted_job_id"]
        res = fork_run_with_patch(
            workspace,
            session_id,
            base_jid,
            config_patch,
            reason=reason or f"{cohort_id}",
            reuse=reuse,
            compare_after=compare_after,
            trigger_message_id="",
        )
        forked_runs.append(res)
        slot_job_map[slot["slot_key"]] = res["job_id"]

    if not label:
        diff_bits = [f"{c['key']}={c['after']}" for c in (forked_runs[0].get("changes") or [])]
        label = f"{cohort_id} ({', '.join(diff_bits[:3])})" if diff_bits else cohort_id

    snap = register_cohort_snapshot(
        workspace,
        session_id,
        cohort_id,
        label,
        slot_job_map,
        activate=activate,
    )
    return {
        "cohort_id": snap["cohort_id"],
        "label": snap["label"],
        "runs": forked_runs,
        "slot_job_map": slot_job_map,
    }


def compare_runs(store, job_a: str, job_b: str) -> dict[str, Any]:
    """并排对比两次执行的配置差异、试次数与共同 Evoked 波形 RMSE / 相关。"""
    import mne

    snap_a, snap_b = store.snapshot(job_a), store.snapshot(job_b)
    cfg_diff = diff_dicts(snap_a.get("config") or {}, snap_b.get("config") or {})

    def hashes(snap):
        return [
            (r["name"], r.get("sha256"))
            for r in (snap["input_manifest"] or {}).get("records", [])
        ]

    if (
        not hashes(snap_a)
        or any(not h for _, h in hashes(snap_a))
        or hashes(snap_a) != hashes(snap_b)
    ):
        return {"config_diff": cfg_diff, "status": "different_or_unverified_inputs"}
    epoch_comparison = _epochs(store, job_a, job_b)

    def _evokeds(job_id: str, snap: dict) -> dict[str, Path]:
        work = store.job_dir(job_id) / "work"
        out = {}
        for a in snap["manifest"].get("artifacts") or []:
            if a["kind"] == "evoked" and not (a.get("meta") or {}).get("superseded"):
                p = work / a["path"]
                if p.is_file():
                    out[a["meta"].get("condition") or Path(a["path"]).name] = p
        return out

    ev_a, ev_b = _evokeds(job_a, snap_a), _evokeds(job_b, snap_b)
    wave_compare = []
    for name in sorted(set(ev_a) & set(ev_b)):
        a = mne.read_evokeds(ev_a[name], condition=0, verbose="ERROR")
        b = mne.read_evokeds(ev_b[name], condition=0, verbose="ERROR")
        shared = [
            ch
            for ch in a.ch_names
            if ch in b.ch_names
            and a.get_channel_types(picks=[ch])
            == b.get_channel_types(picks=[ch])
            == ["eeg"]
        ]
        if (
            not shared
            or a.times.shape != b.times.shape
            or not np.allclose(a.times, b.times, rtol=0, atol=1e-10)
            or a.comment != b.comment
            or any(
                a.get_channel_types(picks=[k]) != ["eeg"]
                or b.get_channel_types(picks=[k]) != ["eeg"]
                for k in shared
            )
        ):
            wave_compare.append({"name": name, "status": "incompatible_grid"})
            continue
        xa = a.copy().pick(shared).data * 1e6
        xb = b.copy().pick(shared).data * 1e6
        rmse = float(np.sqrt(np.mean((xa - xb) ** 2)))
        r = (
            float(np.corrcoef(xa.ravel(), xb.ravel())[0, 1])
            if xa.size > 1 and xa.std() > 0 and xb.std() > 0
            else None
        )
        wave_compare.append(
            {
                "name": name,
                "evoked_sha256":[next(ar["sha256"] for ar in snap["manifest"]["artifacts"] if ar["kind"]=="evoked" and not ar.get("meta",{}).get("superseded") and (ar.get("meta",{}).get("condition") or Path(ar["path"]).name)==name) for snap in (snap_a,snap_b)],
                "channels": len(shared),
                "rmse_uv": round(rmse, 4),
                "corr": round(r, 4) if r is not None and np.isfinite(r) else None,
            }
        )

    return {
        "job_a": job_a,
        "job_b": job_b,
        "state": {job_a: snap_a["job"]["state"], job_b: snap_b["job"]["state"]},
        "config_diff": cfg_diff,
        "evoked_compare": wave_compare,
        "epochs": epoch_comparison,
        "metrics": _metrics(store, snap_a, snap_b),
    }


def _epochs(store, left, right):
    import mne

    paths = [store.active_path(j, "epochs") for j in (left, right)]
    if not all(paths):
        return {"status": "no_active_epochs"}
    a, b = [mne.read_epochs(p, preload=False, verbose=False) for p in paths]
    out = {"before": len(a), "after": len(b)}

    def keys(ep):
        codes = {v: k for k, v in ep.event_id.items()}
        from ..pipeline.overlap_epochs import MEMBERSHIP_COLUMN, metadata_column
        values = metadata_column(ep, MEMBERSHIP_COLUMN)
        labels = values.tolist() if values is not None else [codes[c] for _, _, c in ep.events]
        return [
            (int(sample), label) for (sample, _, _), label in zip(ep.events, labels)
        ]

    if a.info["sfreq"] != b.info["sfreq"] or not np.array_equal(a.times, b.times):
        return dict(out, status="different_time_grid")
    ka, kb = keys(a), keys(b)
    if len(set(ka)) != len(ka) or len(set(kb)) != len(kb):
        return dict(out, status="ambiguous_anchors")
    shared = sorted(set(ka) & set(kb))
    ia = {k: i for i, k in enumerate(ka)}
    ib = {k: i for i, k in enumerate(kb)}
    channels = [
        c
        for c in a.ch_names
        if c in b.ch_names
        and a.get_channel_types(picks=[c]) == b.get_channel_types(picks=[c]) == ["eeg"]
    ]
    out.update(
        matched=len(shared),
        before_only=len(ka) - len(shared),
        after_only=len(kb) - len(shared),
        channels=len(channels),
    )
    total = n = 0
    rs = []
    for k in shared:
        if not channels:
            break
        x, y = (
            ep[i].get_data(picks=channels)[0] * 1e6
            for ep, i in [(a, ia[k]), (b, ib[k])]
        )
        total += np.square(x - y).sum()
        n += x.size
        x -= x.mean(-1, keepdims=True)
        y -= y.mean(-1, keepdims=True)
        den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
        rs.extend((np.sum(x * y, axis=-1)[den > 0] / den[den > 0]).tolist())
    return dict(
        out,
        status="matched" if n else "no_common_data",
        rmse_uv=float(np.sqrt(total / n)) if n else None,
        median_r=float(np.median(rs)) if rs else None,
    )


def _metrics(store, a, b):
    import pandas as pd

    def table(snap):
        arts = [
            x
            for x in snap["manifest"]["artifacts"]
            if x["kind"] in ("metrics", "table")
            and x["step"] == "metrics"
            and x["path"].endswith("metrics.csv")
            and not x["meta"].get("superseded")
        ]
        if arts and arts[-1]["path"].endswith(".csv"):
            return pd.read_csv(
                store.job_dir(snap["job"]["job_id"]) / "work" / arts[-1]["path"],
                dtype=str,
                keep_default_na=False,
            )

    x, y = table(a), table(b)
    if x is None or y is None:
        return {"status": "no_metric_tables"}
    keys = ["condition", "channel", "window"]
    if any(not set(keys + ["value"]) <= set(frame) for frame in (x, y)):
        return {"status": "incompatible_metric_schema"}
    if any(frame.duplicated(keys).any() for frame in (x, y)):
        return {"status": "ambiguous_metric_rows"}
    matched = x[keys + ["value"]].merge(
        y[keys + ["value"]],
        on=keys,
        validate="one_to_one",
        how="inner",
        suffixes=("_a", "_b"),
    )
    delta = pd.to_numeric(matched.value_b) - pd.to_numeric(matched.value_a)
    return {
        "status": "matched" if len(matched) else "no_common_metrics",
        "before": len(x),
        "after": len(y),
        "matched": len(matched),
        "unit": "µV",
        "differences": [
            {**{k: row[k] for k in keys}, "delta": float(v)}
            for (_, row), v in zip(matched.iterrows(), delta)
            if np.isfinite(v)
        ],
    }
