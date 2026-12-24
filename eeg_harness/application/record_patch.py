# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Fully specified, single-record edits. All time values in the config are seconds."""

import re
import math

from ..i18n import tr


def parse(text):
    t = re.sub(r"^[请把将 ]+|[。！ ]+$", "", text.strip())
    t = re.sub(
        r"[，, ]*(?:其他不变|其余不变|跟上一版比一下|与上一版对比|跟刚才那版比一下)[，, ]*",
        "",
        t,
    )
    number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
    span = number + r"\s*(?:~|～|至|到|–|—|-)\s*" + number
    english = re.sub(r"[,; ]*(?:and\s+)?keep (?:all )?others? unchanged\s*[.!]*$", "", t, flags=re.I).strip().rstrip(".!")
    english_span = number + r"\s*(?:to|~|–|—|-)\s*" + number
    if m := re.fullmatch(r"(?:set|change)\s+(?:the\s+)?(?:ERP\s+)?baseline\s+(?:to\s+)?" + english_span + r"\s*(ms|s)", english, re.I):
        scale = 0.001 if m[3].lower() == "ms" else 1
        return {"epoch": {"baseline": [float(m[i]) * scale for i in (1, 2)]}}
    if (re.fullmatch(r"(?:改用|使用)?\s*(?:试次)?聚合(?:改成|改为|换成|用|设为)\s*KDE", t, re.I)
            or re.fullmatch(r"(?:set|change|switch)\s+(?:the\s+)?(?:trial\s+)?aggregation\s+to\s+KDE(?:\s+and compare with (?:the )?parent)?", english, re.I)):
        return {"erp": {"aggregator": "kde"}}
    if re.fullmatch(r"(?:disable|remove|turn off)\s+(?:the\s+)?(?:ERP\s+)?baseline", english, re.I):
        return {"epoch": {"baseline": None}}
    if m := re.fullmatch(r"(?:set|change)\s+(?:the\s+)?bandpass\s+(?:to\s+)?" + english_span + r"\s*Hz", english, re.I):
        return {"filter": {"l_freq": float(m[1]), "h_freq": float(m[2])}}
    if m := re.fullmatch(r"(?:re[- ]?reference|reference)\s+to\s+(M1/M2|TP9/TP10)", english, re.I):
        return {"reference": "linked_mastoids", "reference_channels": m[1].upper().split("/")}
    if m := re.fullmatch(r"mark\s+([A-Za-z][A-Za-z0-9]*)\s+as\s+(?:a\s+)?bad\s+channel\s+and\s+interpolate", english, re.I):
        return {"record_interpolate": [m[1]]}
    prefix = r"(?:改成|改为|改到|设为|换成|换为)\s*"
    if m := re.fullmatch(
        r"(?:ERP\s*)?(?:分段)?基线" + prefix + span + r"\s*(ms|毫秒|s|秒)", t, re.I
    ):
        scale = 0.001 if m[3].lower() in ("ms", "毫秒") else 1
        return {"epoch": {"baseline": [float(m[i]) * scale for i in (1, 2)]}}
    if re.fullmatch(r"(?:ERP\s*)?基线" + prefix + r"(?:无|None|关闭)", t, re.I):
        return {"epoch": {"baseline": None}}
    if m := re.fullmatch(r"(?:带通|带通滤波)" + prefix + span + r"\s*Hz", t, re.I):
        return {"filter": {"l_freq": float(m[1]), "h_freq": float(m[2])}}
    if m := re.fullmatch(
        r"(?:重参考|参考)" + prefix + r"(M1/M2|TP9/TP10)(?:\s*双侧乳突)?", t, re.I
    ):
        return {
            "reference": "linked_mastoids",
            "reference_channels": m[1].upper().split("/"),
        }
    if m := re.fullmatch(
        r"([A-Za-z][A-Za-z0-9]*)\s*标(?:成|为)坏道(?:并)?插值(?:重跑)?", t
    ):
        return {"record_interpolate": [m[1]]}


def normalize_patch(patch):
    if "epoch_qc_uv" in patch and "epoch_qc_mode" not in patch:
        return {**patch, "epoch_qc_mode": "fixed"}
    return patch


def validate(store, jid, cfg, patch):
    keys = set(patch)
    if not keys:
        raise ValueError(tr("不支持该记录补丁"))
    if (
        len(keys) > 1
        and not (keys <= {"reference", "reference_channels", "reference_stage"})
        and not (keys <= {"ica", "reference_stage"})
        and keys <= {
            "filter", "notch", "resample", "ica", "reference", "reference_channels", "reference_stage",
            "epoch", "erp", "mi", "resting", "feature_operators", "metric_windows",
            "epoch_qc_uv", "epoch_qc_mode",
        }
    ):
        # Validate composite parameter-fork patches key-by-key so multi-parameter follow-ups work cleanly.
        rem = dict(patch)
        if "reference" in rem:
            ref_sub = {k: rem.pop(k) for k in ("reference", "reference_channels", "reference_stage") if k in rem}
            validate(store, jid, cfg, ref_sub)
        for k, v in rem.items():
            validate(store, jid, cfg, {k: v})
        return
    if keys <= {"notch", "resample", "epoch_qc_uv", "epoch_qc_mode", "mi", "resting", "feature_operators", "metric_windows"}:
        if "metric_windows" in patch:
            windows = patch["metric_windows"]
            epoch = cfg.get("epoch") or {}
            if not isinstance(windows, dict) or not windows:
                raise ValueError("invalid_metric_windows")
            for name, bounds in windows.items():
                if (not isinstance(name, str) or not name.strip() or not isinstance(bounds, (list, tuple))
                        or len(bounds) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in bounds)
                        or not bounds[0] < bounds[1]):
                    raise ValueError("invalid_metric_windows")
                if bounds[0] < epoch.get("tmin", -math.inf) or bounds[1] > epoch.get("tmax", math.inf):
                    raise ValueError("metric_window_outside_epochs_seconds")
        if "resample" in patch and (type(patch["resample"]) not in (int, float) or float(patch["resample"]) <= 0):
            raise ValueError(tr("重采样率必须为正数"))
        if "epoch_qc_mode" in patch and patch["epoch_qc_mode"] not in ("fixed", "adaptive"):
            raise ValueError("invalid_epoch_qc_mode")
        if "epoch_qc_uv" in patch and (type(patch["epoch_qc_uv"]) not in (int, float) or not 0 < float(patch["epoch_qc_uv"]) < float("inf")):
            raise ValueError(tr("坏段阈值必须为正数"))
        if "resting" in patch:
            rest = patch["resting"]
            if not isinstance(rest, dict) or not rest:
                raise ValueError(tr("静息态滑窗参数无效"))
            win_s = rest.get("window_s", (cfg.get("resting") or {}).get("window_s", 2.0))
            ov = rest.get("overlap", (cfg.get("resting") or {}).get("overlap", 0.5))
            if type(win_s) not in (int, float) or float(win_s) <= 0:
                raise ValueError(tr("静息态滑窗长度必须为正数"))
            if type(ov) not in (int, float) or not (0 <= float(ov) < float(win_s)):
                raise ValueError(tr("静息态滑窗重叠必须小于窗长且非负"))
        if "mi" in patch and not isinstance(patch["mi"], dict):
            raise ValueError(tr("运动想象参数无效"))
        return
    if keys <= {"ica", "reference_stage"}:
        return
    if keys <= {"reference", "reference_stage"} and patch.get("reference") == "average":
        # Whole-brain average reference is a supported config value in the pipeline.
        return
    if (
        keys == {"epoch"}
        and isinstance(patch["epoch"], dict)
        and set(patch["epoch"]) <= {"tmin", "tmax", "baseline"}
        and patch["epoch"]
    ):
        ep = cfg.get("epoch") or {}
        if not any(s.name == "build_epochs" for s in store.load_plan(jid).steps):
            raise ValueError(tr("当前任务没有 ERP 分段步骤"))
        tmin = patch["epoch"].get("tmin", ep.get("tmin"))
        tmax = patch["epoch"].get("tmax", ep.get("tmax"))
        if type(tmin) not in (int, float) or type(tmax) not in (int, float) or not (math.isfinite(tmin) and math.isfinite(tmax) and tmin < tmax):
            raise ValueError(tr("分段窗口起止时间无效"))
        if "baseline" in patch["epoch"]:
            v = patch["epoch"]["baseline"]
            if v is not None and not (
                isinstance(v, list)
                and len(v) == 2
                and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                and tmin <= v[0] < v[1] <= tmax
            ):
                raise ValueError(tr("基线必须位于已确认的 ERP 分段窗内，且起点小于终点"))
        return
    if (
        keys == {"erp"}
        and isinstance(patch["erp"], dict)
        and set(patch["erp"]) == {"aggregator"}
        and patch["erp"]["aggregator"] in {"kde", "trimmed_mean", "mean"}
    ):
        from ..control.context import project

        plan = store.load_plan(jid)
        job = store.load_job(jid)
        has_erp_step = any(step.name == "compute_erp" for step in plan.steps)
        refs = project(store, jid)[0]["refs"]
        reviews = {r.gate: r for r in store.load_reviews(jid)}
        rev_ep = reviews.get("review_epochs")
        demo_epochs_ok = bool(
            refs.get("epochs_id")
            and rev_ep
            and rev_ep.decided_by == "erp_core_demo_policy"
        )
        plan_gates = {s.gate for s in plan.steps if s.gate} | set(plan.requires_review or [])
        has_blocked_gate = any(
            reviews[g].decision in {"pending", "reject"}
            for g in ("review_intake", "review_ica", "review_epochs")
            if g in reviews
        )
        semi_auto_completed_ok = bool(
            refs.get("epochs_id")
            and "review_epochs" not in plan_gates
            and rev_ep is None
            and not has_blocked_gate
            and (
                job.get("state") == "completed"
                or (
                    reviews.get("review_ica")
                    and reviews["review_ica"].decision in {"accept", "modify"}
                    and store.active_id(jid, "evoked")
                )
            )
        )
        if not has_erp_step or (not refs.get("epoch_review") and not demo_epochs_ok and not semi_auto_completed_ok):
            raise ValueError(tr("KDE 派生需要已确认分段和 ERP 计算步骤"))
        return
    recs = (store.load_input_manifest(jid) or {}).get("records", [])
    if len(recs) != 1:
        raise ValueError(tr("缺少唯一已登记记录，无法校验采样率和导联"))
    from ..io.registry import read_raw

    with read_raw(recs[0]["path"], preload=False) as raw:
        if keys == {"filter"}:
            f = patch["filter"]
            if (
                cfg.get("filter_engine") not in (None, "mne")
                or (cfg.get("filter") or {}).get("engine") not in (None, "mne")
            ):
                raise ValueError(tr("此任务有独立滤波链，不能修改通用带通"))
            if isinstance(f, dict) and set(f) <= {"l_freq", "h_freq"} and f:
                cur_f = cfg.get("filter") or {}
                l_val = f.get("l_freq", cur_f.get("l_freq", 0.0))
                h_val = f.get("h_freq", cur_f.get("h_freq"))
                if (
                    type(l_val) in (float, int)
                    and type(h_val) in (float, int)
                    and 0 <= l_val < h_val < raw.info["sfreq"] / 2
                ):
                    sfreq = float(raw.info["sfreq"])
                    src_lp = recs[0].get("pre_filtered_h_freq")
                    if src_lp is None and raw.info.get("lowpass") is not None:
                        cand_lp = float(raw.info["lowpass"])
                        if 0.0 < cand_lp < (sfreq / 2.0 - 0.5):
                            src_lp = cand_lp
                    if src_lp is not None and float(h_val) > float(src_lp) + 1e-3:
                        raise ValueError(
                            tr(
                                "当前链路已存在 {prev} Hz 低通且无更宽带原始连续记录，无法恢复到 {target} Hz。",
                                prev=f"{float(src_lp):g}",
                                target=f"{float(h_val):g}",
                            )
                        )
                    return
            raise ValueError(tr("带通须满足 0 ≤ 下限 < 上限 < 实际采样率的一半"))
        intake = cfg.get("confirmed_intake") or {}
        from ..io.bids import find_bids_companions,read_bids_bad_channels
        bids=find_bids_companions(recs[0]["path"])
        if bids.get("channels"):
            raw.info["bads"]=sorted(set(raw.info["bads"]) | (set(read_bids_bad_channels(bids["channels"])) & set(raw.ch_names)))
        raw.drop_channels(intake.get("drop", []))
        raw.rename_channels(intake.get("rename", {}))
        if (
            keys in ({"reference", "reference_channels"}, {"reference", "reference_channels", "reference_stage"})
            and patch["reference"] == "linked_mastoids"
        ):
            refs = patch["reference_channels"]
            if patch.get("reference_stage", cfg.get("reference_stage", "pre_ica")) not in {"pre_ica", "post_ica"}:
                raise ValueError(tr("无效参考时机"))
            if refs in (["M1", "M2"], ["TP9", "TP10"]) and set(refs) <= set(
                raw.copy().pick("eeg").ch_names
            ) - set(raw.info["bads"]) - set(cfg.get("record_interpolate", [])):
                return
            raise ValueError(
                tr(
                    "双侧参考必须同时存在且均为好导联。当前导联：{channels}",
                    channels="、".join(raw.ch_names),
                )
            )
        if keys == {"record_interpolate"}:
            names = patch["record_interpolate"]
            import numpy as np

            if (
                isinstance(names, list)
                and len(names) == 1
                and names[0] in raw.copy().pick("eeg").ch_names
            ):
                xyz = raw.info["chs"][raw.ch_names.index(names[0])]["loc"][:3]
                if np.isfinite(xyz).all() and np.linalg.norm(xyz) > 0:
                    return
            raise ValueError(tr("该电极不存在或缺少实测插值坐标"))
    raise ValueError(tr("不支持该记录补丁"))
