# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""执行上下文与步骤实现。

每个步骤：
  - 只读 `ctx`，不直接改全局状态；
  - 产出写到 work/ 下，并登记 artifact（含 sha256 与 parents）；
  - 先 append event，再做事实；
  - 可以声明 gate，执行完必须等人工复核才能继续。
"""
from __future__ import annotations

import csv
import json
import traceback
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..core.objects import (
    Artifact,
    ArtifactManifest,
    AnalysisSpec,
    Event,
    Plan,
    Profile,
    ReviewDecision,
    new_id,
    now_iso,
    object_hash,
    sha256_file,
)
from ..core.store import JobState, JobStore
from ..i18n import tr

SUPPORTED_SUFFIXES = {
    ".fif", ".edf", ".set", ".vhdr", ".cnt", ".raw", ".bdf", ".eeg",
    ".cdt", ".dat", ".gdf", ".mat", ".mff",
}


@dataclass
class Context:
    store: JobStore
    job_id: str
    plan: Plan
    spec: AnalysisSpec | None
    config: dict
    profile: Profile
    manifest: ArtifactManifest
    work: Path
    warnings: list[str] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    rng_seed: int = 20251019

    # ---------------- 路径与登记
    def path(self, rel: str) -> Path:
        p = self.work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def add_artifact(self, kind: str, rel: str, step: str,
                     parents: list[str] | None = None, meta: dict | None = None) -> Artifact:
        p = self.work / rel
        a = Artifact(
            artifact_id=new_id("ART"),
            kind=kind,
            path=str(Path(rel).as_posix()),
            sha256=sha256_file(p) if p.exists() else "",
            step=step,
            parents=parents or [],
            meta=meta or {},
        )
        self.manifest.add(a)
        return a

    def event(self, action: str, target: str = "", detail: dict | None = None) -> None:
        self.store.append_event(Event(now_iso(), self.job_id, "pipeline", action, target, detail or {}))

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


# ---------------------------------------------------------------- 步骤实现

def _require_mne():
    try:
        import mne  # noqa: F401
        return mne
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(tr("需要安装 mne 才能执行 EEG 处理步骤：pip install mne")) from exc


def _count_events(mne, raw) -> int:
    """事件计数：stim 通道优先，缺失时退回 annotations（临床 BDF/EDF 常见）。"""
    try:
        return int(len(mne.find_events(raw, verbose="ERROR")))
    except Exception:
        pass
    try:
        ev, emap = mne.events_from_annotations(raw, verbose="ERROR")
        skip = ("Start Record", "End Record", "Annotation", "Pause", "BAD", "fils +")
        keep = [k for k in emap if not any(s in str(k) for s in skip)]
        if keep:
            ids = {emap[k] for k in keep}
            return int(sum(1 for e in ev if e[2] in ids))
        return int(len(ev))
    except Exception:
        return 0


def step_discover(ctx: Context) -> dict:
    """扫描输入目录或登记单个输入文件与哈希。"""
    root = Path(ctx.plan.input_root)
    if not root.exists():
        raise FileNotFoundError(tr("输入路径不存在：{root}", root=root))
    candidates = [root] if root.is_file() else sorted(root.rglob("*"))
    records = []
    for p in candidates:
        is_slp = p.is_dir() and p.suffix.casefold() == ".slp"
        is_mff = p.is_dir() and p.suffix.casefold() == ".mff"
        nk = p.is_file() and p.suffix.casefold() == ".eeg" and any(
            q.name.casefold() == p.with_suffix(".21E").name.casefold() for q in p.parent.iterdir())
        if is_slp or is_mff:
            from ..core.objects import object_hash
            try:
                from ..io.registry import inspect_source
                metadata = inspect_source(p)
            except Exception as exc:
                metadata = {"read_error": f"{type(exc).__name__}: {exc}"}
            records.append({"path": str(p), "name": p.name, "size": 0,
                            "sha256": object_hash(metadata),
                            "format": "compumedics_slp" if is_slp else "mff",
                            "metadata": metadata})
        elif p.is_file() and (p.suffix.lower() in SUPPORTED_SUFFIXES or nk):
            records.append({
                "path": str(p),
                "name": p.name,
                "size": p.stat().st_size,
                "sha256": sha256_file(p),
                "format": "nihon_kohden_eeg" if nk else p.suffix.lower().lstrip("."),
            })
    if not records:
        raise FileNotFoundError(tr("没有找到可识别的 EEG 文件：{root}（支持 {suffixes}）", root=root, suffixes=sorted(SUPPORTED_SUFFIXES)))
    ctx.store.save_input_manifest(ctx.job_id, {
        "root": str(root),
        "records": records,
        "count": len(records),
        "scanned_at": now_iso(),
    })
    ctx.state["records"] = records
    return {"count": len(records), "root": str(root)}


def _records(ctx: Context) -> list[dict]:
    records = ctx.state.get("records")
    if records is None:
        records = (ctx.store.load_input_manifest(ctx.job_id) or {}).get("records") or []
        ctx.state["records"] = records
    if not records:
        raise FileNotFoundError(tr("没有已登记记录：请先执行 discover_records"))
    return records


def step_inspect(ctx: Context) -> dict:
    """读取第一个记录，报告通道/采样率/时长/事件。"""
    mne = _require_mne()
    rec = _records(ctx)[0]
    from ..io.registry import read_raw
    from ..intake.profiler import assess_signal_quality

    raw = read_raw(rec["path"], preload=False)
    qc = assess_signal_quality(raw, config=ctx.config)
    ctx.event("signal.quality", rec["name"], qc)
    for issue in qc.get("issues") or []:
        ctx.warn(issue["message"])
    info = {
        "file": rec["name"],
        "n_channels": len(raw.ch_names),
        "sfreq": float(raw.info["sfreq"]),
        "duration_s": float(raw.n_times / raw.info["sfreq"]),
        "channels": raw.ch_names[:8] + (["..."] if len(raw.ch_names) > 8 else []),
        "n_events": _count_events(mne, raw),
        "signal_quality": qc,
    }
    ctx.state["first_record"] = rec
    ctx.state["raw_info"] = info
    ctx.state["signal_quality"] = qc
    return info


def step_intake(ctx: Context) -> dict:
    from .intake import inspect, suggested
    from ..intake.profiler import assess_signal_quality
    from ..io.registry import read_raw
    raw = read_raw(_records(ctx)[0]["path"], preload=False)
    from ..io.bids import record_metadata
    source = _records(ctx)[0]["path"]
    evidence = inspect(raw, source)
    evidence["bids"] = record_metadata(source)
    qc = assess_signal_quality(raw, config=ctx.config)
    evidence["signal_quality"] = qc
    if ctx.plan.intent=="batch_route":
        from .intake import sequence_evidence
        sequence_evidence(evidence,ctx.config.get("intake",{}))
    if any(s.name == "build_resting_epochs" for s in ctx.plan.steps):
        evidence["continuous_windows"] = True
    elif ctx.config.get("analysis_goal") == "preprocess_only" and not any(s.name == "build_epochs" for s in ctx.plan.steps):
        evidence["continuous_only"] = True
    ctx.path("input_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False), encoding="utf-8")
    a = ctx.add_artifact("event_evidence", "input_evidence.json", "inspect_input")
    ctx.state["intake"] = suggested(evidence, ctx.config)
    if evidence.get("continuous_only") or evidence.get("continuous_windows"):
        ctx.state["intake"].update(source="continuous", conditions={})
    if ctx.config.get("require_event_semantics"):
        channels = {row["name"] for row in evidence["channels"]}
        excluded = set(ctx.config.get("drop_channels", []))
        if ctx.config.get("reference") == "average":
            excluded.update(ch for ch in channels if ch.upper() in {"M1","M2","CB1","CB2"})
        ctx.state["intake"]["drop"] = sorted(set(ctx.state["intake"]["drop"]) | (excluded & channels))
    from ..application.guided import normalize_intake
    for key, value in normalize_intake(ctx.plan.parsed.get("intake_proposal", {})).items():
        if not (ctx.config.get("intake") or {}).get(key):
            ctx.state["intake"][key] = value
    if ctx.plan.parsed.get("forked_from") and ctx.config.get("confirmed_intake"):
        ctx.state["intake"] = ctx.config["confirmed_intake"]
    elif ctx.config.get("auto_confirm_intake_from_user") and (evidence.get("continuous_windows") or ctx.state["intake"].get("conditions") or (ctx.config.get("intake") or {}).get("conditions")):
        if evidence.get("continuous_windows"):
            ctx.state["intake"].update(source="continuous", conditions={})
        confirmed_payload = dict(ctx.state["intake"])
        if not confirmed_payload.get("conditions") and (ctx.config.get("intake") or {}).get("conditions"):
            confirmed_payload["conditions"] = dict(ctx.config["intake"]["conditions"])
        from .intake import validate
        validate(confirmed_payload, evidence)
        ctx.config["confirmed_intake"] = confirmed_payload
        ctx.store.save_config(ctx.job_id, ctx.config)
        ctx.event("intake.confirmed_from_user_declaration", "inspect_input", {
            "conditions": confirmed_payload.get("conditions"),
            "drop": confirmed_payload.get("drop"),
            "source": confirmed_payload.get("source"),
        })
    return {"evidence": a.artifact_id, "sources": evidence["counts"], "signal_quality": qc}


MASTOID_REFERENCES = {"mastoids", "linked_mastoids", "耳垂", "乳突"}


def reference_pair(raw, config):
    pair = config.get("reference_channels")
    good = set(raw.ch_names) - set(raw.info["bads"])
    if pair:
        if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= good:
            raise ValueError(tr("指定的双侧参考缺失或含坏道"))
        return list(pair)
    return next((p for p in (["M1", "M2"], ["TP9", "TP10"], ["A1", "A2"]) if set(p) <= good), [])


def _apply_preprocess_chain(raw_obj, cfg: dict, ctx: Context, flt: dict | None, *, verify_highpass=False):
    """Apply bandpass filter, notch, EEG/EOG pick, finite check, bad-channel interp, pre-ICA ref, resample."""
    mne = _require_mne()
    flt = dict(flt or {})
    sfreq = float(raw_obj.info["sfreq"])
    l_freq = flt.get("l_freq")
    h_freq = flt.get("h_freq")
    if h_freq is not None and float(h_freq) >= sfreq / 2.0:
        capped_h = max(float(l_freq or 0.0) + 1.0, sfreq / 2.0 - 0.5)
        ctx.warn(
            tr(
                "滤波上限 {orig} Hz 超过或接近奈奎斯特频率（{nyq} Hz），已自动安全限幅至 {capped} Hz。",
                orig=f"{float(h_freq):g}",
                nyq=f"{sfreq / 2.0:g}",
                capped=f"{capped_h:g}",
            )
        )
        h_freq = capped_h
        flt["h_freq"] = h_freq
    if l_freq or h_freq:
        raw_obj.filter(l_freq, h_freq, verbose="ERROR")
    if verify_highpass:
        from ..intake.profiler import assess_signal_quality
        # Check before referencing can cancel a common high-amplitude signal.
        filtered = assess_signal_quality(raw_obj)
        ctx.event("calibration.highpass_checked", "preprocess", filtered)
        if not filtered["ok"]:
            raise ValueError(next(i["message"] for i in filtered["issues"] if i["code"] in filtered["blocking_codes"]))
        ctx.state["signal_quality"] = filtered
    if cfg.get("notch"):
        raw_obj.notch_filter(cfg["notch"], verbose="ERROR")
    # 只保留 EEG/EOG 通道：ICA、参考与分段都在明确的生理通道上做。
    try:
        raw_obj.pick(mne.pick_types(raw_obj.info, eeg=True, eog=True, exclude=[]))
    except Exception as exc:
        ctx.warn(f"未找到 EEG 通道，保留原始通道：{exc}")
    # NaN/Inf 进入计算链路前必须显式停住，不能静默填零。
    values = raw_obj.get_data(picks="eeg")
    if not np.isfinite(values).all():
        raise ValueError(tr("连续数据含 NaN/Inf；请先标记 BAD_nan 区间或修复源文件"))
    # 顺序：坏道隔离 -> 有坐标时球面插值 -> 最终重参考。
    interpolated_channels: list[str] = []
    bad_eeg = [
        name
        for name in raw_obj.info.get("bads", [])
        if name in raw_obj.ch_names and raw_obj.get_channel_types(picks=[name])[0] == "eeg"
    ]
    if requested := cfg.get("record_interpolate"):
        if not set(requested) <= set(raw_obj.ch_names):
            raise ValueError(tr("指定插值电极不存在"))
        raw_obj.info["bads"] = sorted(set(raw_obj.info["bads"]) | set(requested))
        raw_obj.interpolate_bads(reset_bads=False, verbose="ERROR")
        interpolated_channels = sorted(set(str(c) for c in requested))
    elif bad_eeg:
        if raw_obj.get_montage() is not None and cfg.get("interpolate_bads", True):
            try:
                raw_obj.interpolate_bads(reset_bads=False, verbose="ERROR")
                interpolated_channels = sorted(bad_eeg)
            except Exception as exc:
                ctx.warn(f"坏道插值失败，保持隔离：{exc}")
        elif cfg.get("drop_bad_channels", False):
            raw_obj.drop_channels(bad_eeg)
    reference = cfg.get("reference")
    stage = cfg.get("reference_stage", "pre_ica")
    if stage not in {"pre_ica", "post_ica"} or (
        stage == "post_ica" and reference not in {"average", *MASTOID_REFERENCES}
    ):
        raise ValueError(tr("ICA 后重参考支持全脑平均或双侧乳突"))
    if stage == "post_ica" and not any(s.name == "apply_ica" for s in ctx.plan.steps):
        raise ValueError(tr("选择 post_ica 平均参考时，方案必须包含 apply_ica"))
    applied_ref = None
    if reference == "average" and stage == "pre_ica":
        applied_ref = "average"
        raw_obj.set_eeg_reference("average", verbose="ERROR")
    elif reference in MASTOID_REFERENCES and stage == "pre_ica":
        refs = reference_pair(raw_obj, cfg)
        if refs:
            applied_ref = refs
            raw_obj.set_eeg_reference(ref_channels=refs, verbose="ERROR")
        else:
            ctx.warn("未找到双耳/乳突参考通道，保持原参考")
    elif reference == "REST":
        # REST requires a forward model and therefore remains an explicit
        # opt-in.  Never silently substitute average reference.
        if cfg.get("rest_forward"):
            applied_ref = "REST"
            raw_obj.set_eeg_reference(ref_channels="REST", forward=cfg["rest_forward"], verbose="ERROR")
        else:
            raise ValueError(tr("REST 参考需要 rest_forward；未提供时不会退化为平均参考"))
    if cfg.get("resample"):
        raw_obj.resample(float(cfg["resample"]), verbose="ERROR")
    return raw_obj, applied_ref, interpolated_channels, flt


def step_preprocess(ctx: Context) -> dict:
    """滤波、重参考、降采样，保存为 .fif。"""
    mne = _require_mne()
    rec = _records(ctx)[0]
    cfg = ctx.config
    from ..io.registry import read_raw
    from .reuse import fingerprint, reuse_raw
    binding = fingerprint(rec, cfg)
    reused = reuse_raw(ctx, binding)
    if reused is not None:
        return reused
    preload=True
    from ..application.batch_cache import ACTIVE,allocate
    if ACTIVE.get() and rec.get("format") not in {"compumedics_slp","nihon_kohden_eeg"}:
        preload=allocate(ctx.store.root)
    raw = read_raw(rec["path"], preload=preload)

    # 事件必须在丢 stim 通道之前提取，之后以 annotations 形式保留
    from .intake import apply, retype_channels, ensure_eeg_montage
    if cfg.get("confirmed_intake"):
        evidence = json.loads((ctx.work / "input_evidence.json").read_text(encoding="utf-8"))
        needs_epochs = any(step.name == "build_epochs" for step in ctx.plan.steps)
        # Previously mounted continuous jobs predate the continuous_only evidence flag.
        if not needs_epochs and cfg.get("analysis_goal") == "preprocess_only":
            evidence["continuous_only"] = True
        apply(raw, evidence, cfg["confirmed_intake"], allow_continuous=not needs_epochs)
        coords = evidence["applied_coordinates"]
        events = []
    else:
        retype_channels(raw)
        coords = ensure_eeg_montage(raw.info)
        try:
            events = mne.find_events(raw, verbose="ERROR")
        except Exception:
            events = np.zeros((0, 3), dtype=int)
    if cfg.get("electrode_layout"):
        from ..intake.profiler import apply_selected_montage
        coords = apply_selected_montage(raw.info, cfg["electrode_layout"])
    if len(events):
        ann = mne.annotations_from_events(
            events, raw.info["sfreq"],
            event_desc=lambda v: str(int(v)), first_samp=raw.first_samp,
        )
        if len(raw.annotations):
            raw.annotations.append(ann.onset + raw.first_time, ann.duration, ann.description)
        else:
            raw.set_annotations(ann)

    drop = set(cfg.get("drop_channels") or []) & set(raw.ch_names)
    if drop:
        raw.drop_channels(sorted(drop))
    excluded = set(cfg.get("exclude_from_eeg") or [])
    if cfg.get("reference") == "average":
        excluded.update({"M1", "M2", "CB1", "CB2"})
    updates = {ch: "misc" for ch, kind in zip(raw.ch_names, raw.get_channel_types())
               if (ch in excluded or ch.upper() in excluded) and kind == "eeg"}
    if updates:
        raw.set_channel_types(updates, verbose=False)
    cal = cfg.get("calibration") or {}
    scale = cal.get("scale_factor") if cal.get("scale_factor") is not None else cfg.get("unit_scale_factor")
    if scale is not None and float(scale) != 1.0:
        eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
        if len(eeg_idx):
            raw.load_data()
            raw._data[eeg_idx] *= float(scale)
    dc_removed = False
    if cal.get("remove_dc") or cfg.get("remove_dc"):
        eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
        if len(eeg_idx):
            raw.load_data()
            raw._data[eeg_idx] -= np.median(raw._data[eeg_idx], axis=1, keepdims=True)
            dc_removed = True

    from ..intake.profiler import assess_signal_quality
    flt_planned = cfg.get("wideband_filter") if cfg.get("wideband_ica_anchor") else (cfg.get("filter") or {})
    qc_cfg = {**cfg, "dc_offset_verified": True} if dc_removed else cfg
    qc = assess_signal_quality(raw, config=qc_cfg)
    # If AC amplitude is healthy physiological uV and the only alert is a DC offset
    # while the user's pipeline explicitly applies a high-pass filter (>= 0.1 Hz),
    # remove median DC on the workspace copy before filtering (original file stays read-only).
    if (
        not qc["ok"]
        and qc.get("blocking_codes") == ["unit_calibration_required"]
        and qc.get("suggested_actions") == ["verify_dc_removal"]
        and float((flt_planned or {}).get("l_freq") or 0.0) >= 0.1
    ):
        eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
        if len(eeg_idx):
            raw.load_data()
            raw._data[eeg_idx] -= np.median(raw._data[eeg_idx], axis=1, keepdims=True)
            dc_removed = True
            ctx.event("calibration.dc_removed_before_highpass", rec["name"], {"median_dc_abs_v": qc.get("median_dc_abs_v")})
            ctx.warn(tr("检测到纯直流偏置（交流幅值正常），已在工作区副本高通滤波前自动去除每通道中位直流，原文件未修改。"))
            qc = assess_signal_quality(raw, config={**cfg, "dc_offset_verified": True})
    ctx.state["signal_quality"] = qc
    ctx.event("signal.quality", rec["name"], qc)
    for w in qc.get("warnings") or []:
        ctx.warn(w["message"])
    verify_highpass = (
        qc["blocking_codes"] == ["unit_calibration_required"]
        and qc["suggested_actions"] == ["verify_highpass"]
        and float((flt_planned or {}).get("l_freq") or 0) >= 0.1
        and float((cfg.get("filter") or {}).get("l_freq") or 0) >= 0.1
    )
    if not qc["ok"] and not verify_highpass:
        first_err = next((i["message"] for i in qc["issues"] if i["code"] in qc["blocking_codes"]), qc["blocking_codes"][0])
        raise ValueError(first_err)
    if qc.get("flat_channels"):
        raw.info["bads"] = sorted(set(raw.info.get("bads") or []) | set(qc["flat_channels"]))

    flt = cfg.get("wideband_filter") if cfg.get("wideband_ica_anchor") else (cfg.get("filter") or {})
    flt = flt or {}
    if flt.get("engine") not in (None, "mne") or cfg.get("filter_engine") not in (None, "mne"):
        raise ValueError(tr("当前版本不支持所选滤波引擎"))

    analysis_flt = dict(cfg.get("filter") or {}) if cfg.get("filter") else None
    need_analysis_branch = bool(
        cfg.get("wideband_ica_anchor")
        and analysis_flt
        and (analysis_flt.get("l_freq") != flt.get("l_freq") or analysis_flt.get("h_freq") != flt.get("h_freq"))
    )
    analysis_raw_in = raw.copy() if need_analysis_branch else None

    raw, applied_ref, interpolated_channels, executed_flt = _apply_preprocess_chain(raw, cfg, ctx, flt, verify_highpass=verify_highpass)

    analysis_art_id = None
    executed_analysis_flt = None
    if analysis_raw_in is not None:
        analysis_raw, _, _, executed_analysis_flt = _apply_preprocess_chain(analysis_raw_in, cfg, ctx, analysis_flt, verify_highpass=verify_highpass)
        analysis_rel = f"versions/{new_id('RAW')}-analysis-raw.fif"
        analysis_raw.save(ctx.path(analysis_rel), overwrite=True, verbose="ERROR")
        analysis_art = ctx.add_artifact(
            "raw_analysis_pre_ica",
            analysis_rel,
            "preprocess",
            meta={
                **coords,
                "binding": binding,
                "n_channels": len(analysis_raw.ch_names),
                "n_eeg_channels": sum(kind == "eeg" for kind in analysis_raw.get_channel_types()),
                "sfreq": float(analysis_raw.info["sfreq"]),
                "analysis_filter": executed_analysis_flt,
                "reference_applied": applied_ref,
                "interpolated_channels": interpolated_channels,
                "dc_removed": bool(dc_removed),
            },
        )
        analysis_art_id = analysis_art.artifact_id
        ctx.state["analysis_pre_ica_artifact"] = analysis_art_id
        ctx.manifest.trace.decisions.append(
            f"ICA 频带锚定: 在 {executed_flt.get('l_freq')}–{executed_flt.get('h_freq')} Hz 拟合 ICA，"
            f"分析分支保留在 {executed_analysis_flt.get('l_freq')}–{executed_analysis_flt.get('h_freq')} Hz"
        )

    rel = f"versions/{new_id('RAW')}-raw.fif" if cfg.get("confirmed_intake") else "clean_raw.fif"
    out = ctx.path(rel)
    raw.save(out, overwrite=True, verbose="ERROR")
    art = ctx.add_artifact("raw", rel, "preprocess",
                          meta={**coords, "binding": binding, "n_channels": len(raw.ch_names),
                                "n_eeg_channels": sum(kind == "eeg" for kind in raw.get_channel_types()), "sfreq": float(raw.info["sfreq"]),
                                "wideband_ica_anchor": bool(cfg.get("wideband_ica_anchor")),
                                "anchor_filter": executed_flt if cfg.get("wideband_ica_anchor") else None,
                                "analysis_filter": executed_analysis_flt,
                                "analysis_pre_ica_artifact": analysis_art_id,
                                "interpolated_channels": interpolated_channels,
                                "n_interpolated": len(interpolated_channels),
                                "nonfinite_policy": "error", "executed_filter": executed_flt,
                                "reference_applied": applied_ref, "resampled_to": float(raw.info["sfreq"]) if cfg.get("resample") else None,
                                "unit_scale_factor": float(scale) if scale is not None else None,
                                "dc_removed": bool(dc_removed)})
    ctx.state["raw"] = raw
    ctx.state["raw_artifact"] = art.artifact_id
    ctx.state["interpolated_channels"] = list(interpolated_channels)
    if cfg.get("wideband_ica_anchor"):
        ctx.state["ica_anchor_artifact"] = art.artifact_id
    ctx.store.activate(ctx.job_id, "raw", art)
    return {"artifact": art.artifact_id, "n_channels": len(raw.ch_names)}


def step_refilter(ctx: Context) -> dict:
    """Filter the continuous active Raw for a downstream analysis branch."""
    mne = _require_mne()
    raw = ctx.state.get("raw")
    if raw is None:
        active = ctx.store.active_path(ctx.job_id, "raw")
        raw = mne.io.read_raw_fif(active or ctx.work / "clean_raw.fif", preload=True, verbose="ERROR")
    cfg = ctx.config.get("downstream_filter") or ctx.config.get("refilter") or ctx.config.get("filter") or {}
    copy_raw = raw.copy()
    if cfg.get("l_freq") or cfg.get("h_freq"):
        copy_raw.filter(cfg.get("l_freq"), cfg.get("h_freq"), verbose="ERROR")
    if cfg.get("notch"):
        copy_raw.notch_filter(cfg["notch"], verbose="ERROR")
    rel = f"versions/{new_id('RAW')}-refiltered.fif"
    copy_raw.save(ctx.path(rel), overwrite=True, verbose="ERROR")
    parent = ctx.store.active_id(ctx.job_id, "raw")
    anchor = ctx.state.get("ica_anchor_artifact") or parent
    art = ctx.add_artifact("raw", rel, "refilter", parents=[parent] if parent else [],
                           meta={"filter": cfg, "anchor": anchor,
                                 "derived_from_ica_anchor": bool(anchor)})
    ctx.store.activate(ctx.job_id, "raw", art)
    ctx.state.update(raw=copy_raw, raw_artifact=art.artifact_id)
    return {"artifact": art.artifact_id, "filter": cfg}


def step_resting_epochs(ctx: Context) -> dict:
    """Create standard Epochs from a continuous resting-state recording."""
    mne = _require_mne()
    from .resting import build_sliding_epochs
    raw = ctx.state.get("raw")
    if raw is None:
        active = ctx.store.active_path(ctx.job_id, "raw")
        raw = mne.io.read_raw_fif(active or ctx.work / "clean_raw.fif", preload=True, verbose="ERROR")
    cfg = ctx.config.get("resting") or ctx.config.get("rest") or {}
    epochs = build_sliding_epochs(
        raw, win_len_s=float(cfg.get("win_len_s", 2.0)),
        overlap=float(cfg.get("overlap", 0.5)),
        reject_by_annotation=bool(cfg.get("reject_by_annotation", True)),
        edge_trim_s=float(cfg.get("edge_trim_s", 0.0)), mode="resting")
    rel = f"versions/{new_id('EP')}-rest-epo.fif"
    epochs.save(ctx.path(rel), overwrite=True, verbose="ERROR")
    parent = ctx.store.active_id(ctx.job_id, "raw")
    art = ctx.add_artifact("epochs", rel, "resting_epochs", parents=[parent] if parent else [],
                           meta={"mode": "resting", "n_epochs": len(epochs),
                                 "win_len_s": cfg.get("win_len_s", 2.0),
                                 "overlap": cfg.get("overlap", 0.5),
                                 "edge_trim_s": cfg.get("edge_trim_s", 0.0)})
    ctx.store.activate(ctx.job_id, "epochs", art)
    ctx.state.update(epochs=epochs, epochs_artifact=art.artifact_id)
    return {"artifact": art.artifact_id, "mode": "resting", "n_epochs": len(epochs)}


def _fit_ica(
    raw,
    cfg,
    seed,
    *,
    raw_meta: dict | None = None,
    top_cfg: dict | None = None,
    warn=None,
    info_out: dict | None = None,
):
    from mne.preprocessing import ICA
    import mne

    cfg = cfg or {}
    req_n = cfg.get("n_components", 15)
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    available = len(eeg_picks)
    if available < 2:
        raise ValueError(tr("ICA 至少需要两个有效脑电导联"))

    picked_names = {raw.ch_names[i] for i in eeg_picks}
    interp_names = (
        set((raw_meta or {}).get("interpolated_channels") or [])
        | set((top_cfg or {}).get("record_interpolate") or [])
        | set(cfg.get("interpolated_channels") or [])
    )
    n_interp_in_picks = len(picked_names & interp_names)
    if cfg.get("n_interpolated") is not None:
        n_interp_in_picks = max(n_interp_in_picks, int(cfg["n_interpolated"]))
    if (raw_meta or {}).get("n_interpolated_in_picks") is not None:
        n_interp_in_picks = max(n_interp_in_picks, int(raw_meta["n_interpolated_in_picks"]))

    avg_ref = bool(
        (raw_meta or {}).get("reference_applied") == "average"
        or (
            (top_cfg or {}).get("reference") == "average"
            and (top_cfg or {}).get("reference_stage", "pre_ica") == "pre_ica"
        )
        or any("average" in str(p.get("desc", "")).lower() for p in (raw.info.get("projs") or []))
    )
    max_rank = min(available, max(2, available - n_interp_in_picks - (1 if avg_ref else 0) - 1))

    detector = str(cfg.get("artifact_detector") or "rule_based").strip().lower()
    raw_method = cfg.get("method")
    method = str(raw_method or "fastica").strip().lower()
    fit_params = dict(cfg.get("fit_params") or {}) or None
    if detector in {"mne_icalabel", "icalabel", "iclabel"}:
        if method == "fastica" and cfg.get("allow_fastica_with_iclabel"):
            if warn:
                warn(tr("已按用户确认在 ICLabel 模式下继续使用 FastICA；注意 ICLabel 原生基于 Extended Infomax 训练。"))
        else:
            if method == "fastica" and warn:
                warn(tr("使用 mne_icalabel 时已自动切换为 Infomax (extended=True) 以对齐 ICLabel 训练分布。"))
            method = "infomax"
            merged_fp = dict(fit_params or {})
            merged_fp["extended"] = True
            fit_params = merged_fp
    elif method == "infomax" and fit_params is None and cfg.get("fit_params") is not None:
        fit_params = dict(cfg.get("fit_params") or {})

    capped = False
    if type(req_n) is int and req_n > 0:
        eff_n = min(req_n, max_rank)
        capped = eff_n < req_n
        ica = ICA(
            n_components=eff_n,
            method=method,
            fit_params=fit_params,
            random_state=cfg.get("random_state", seed),
            max_iter="auto",
            verbose="ERROR",
        ).fit(raw, verbose="ERROR")
    elif type(req_n) is float and 0 < req_n < 1:
        ica = ICA(
            n_components=req_n,
            method=method,
            fit_params=fit_params,
            random_state=cfg.get("random_state", seed),
            max_iter="auto",
            verbose="ERROR",
        ).fit(raw, verbose="ERROR")
        if int(ica.n_components_) > max_rank:
            capped = True
            ica = ICA(
                n_components=max_rank,
                method=method,
                fit_params=fit_params,
                random_state=cfg.get("random_state", seed),
                max_iter="auto",
                verbose="ERROR",
            ).fit(raw, verbose="ERROR")
    else:
        raise ValueError(tr("n_components 须为正整数或 (0, 1) 内的解释方差比例"))

    if capped and warn:
        warn(
            tr(
                "ICA 成分数已按有效秩安全上限 {cap} 截断（可用={avail}，插值={interp}，平均参考={avg}）。",
                cap=max_rank,
                avail=available,
                interp=n_interp_in_picks,
                avg=avg_ref,
            )
        )
    if info_out is not None:
        info_out["method"] = method
        info_out["fit_params"] = dict(fit_params or {}) if fit_params else None
        info_out["rank_check"] = {
            "available_eeg_channels": available,
            "n_interpolated": n_interp_in_picks,
            "n_interpolated_total": len(interp_names),
            "average_reference": avg_ref,
            "effective_rank_cap": max_rank,
            "requested_n_components": req_n,
            "fitted_n_components": int(ica.n_components_),
            "capped": bool(capped),
        }
    return ica


def _source_preview(raw, ica, metrics, proposed):
    from matplotlib.figure import Figure
    from scipy.signal import welch
    sources = ica.get_sources(raw).get_data()
    sfreq = raw.info["sfreq"]
    count = len(sources)
    fig = Figure(figsize=(8, min(32.0, max(2.2, 1.45 * count))), layout="constrained")
    axes = fig.subplots(count, 2, squeeze=False, width_ratios=[3, 1])
    for i, (wave, spectrum) in enumerate(axes):
        trace = sources[i, :max(2, int(sfreq * 5))]
        wave.plot(np.arange(len(trace))/sfreq, (trace-trace.mean())/(trace.std() or 1), lw=.7)
        metric = metrics[i]
        mark = tr("建议复核") if i in proposed else tr("保留")
        wave.set_title(f"IC{i:02d}   r={metric['eog_corr']:.2f}   κ={metric['kurtosis']:.1f}   {mark}", fontsize=9)
        freq, power = welch(sources[i], fs=sfreq, nperseg=min(len(sources[i]), max(2, round(2*sfreq))))
        spectrum.plot(freq, power, lw=.8)
        spectrum.set_xlim(0, min(45, sfreq/2))
    axes[-1, 0].set_xlabel("s")
    axes[-1, 1].set_xlabel("Hz")
    return fig


def step_ica(ctx: Context) -> dict:
    """拟合 ICA，计算成分指标，给出建议排除列表（不执行）。"""
    mne = _require_mne()
    raw = ctx.state.get("raw")
    if raw is None:
        active = ctx.store.active_path(ctx.job_id, "raw")
        raw = mne.io.read_raw_fif(active or ctx.work / "clean_raw.fif",
                                  preload=True, verbose="ERROR")
        ctx.state["raw"] = raw
    from ..intake.profiler import assess_signal_quality
    qc = assess_signal_quality(raw, config=ctx.config)
    if not qc["ok"]:
        first_err = next((i["message"] for i in qc["issues"] if i["code"] in qc["blocking_codes"]), qc["blocking_codes"][0])
        raise ValueError(first_err)
    cfg = ctx.config.get("ica") or {}
    if cfg.get("engine") not in (None, "mne") or ctx.config.get("ica_engine") not in (None, "mne"):
        raise ValueError(tr("当前版本不支持所选 ICA 引擎"))
    active_raw_id = ctx.store.active_id(ctx.job_id, "raw")
    manifest = getattr(ctx, "manifest", None)
    active_raw_art = manifest.get(active_raw_id) if (manifest is not None and isinstance(active_raw_id, str)) else None
    raw_meta = dict(active_raw_art.meta or {}) if active_raw_art is not None else {}
    if "interpolated_channels" not in raw_meta and ctx.state.get("interpolated_channels"):
        raw_meta["interpolated_channels"] = list(ctx.state["interpolated_channels"])
    ica_info: dict = {}
    ica = _fit_ica(raw, cfg, ctx.rng_seed, raw_meta=raw_meta, top_cfg=ctx.config, warn=ctx.warn, info_out=ica_info)
    n_comp = int(ica.n_components_)
    rank_check = dict(ica_info.get("rank_check") or {})

    rel = f"fits/{new_id('FIT')}-ica.fif"
    ica.save(ctx.path(rel), verbose="ERROR")
    active = ctx.store.active_id(ctx.job_id, "raw")
    fit = ctx.add_artifact(
        "ica_fit",
        rel,
        "ica",
        parents=[active] if active else [],
        meta={
            "method": ica.method,
            "fit_params": ica_info.get("fit_params"),
            "rank_check": rank_check,
        },
    )
    ctx.store.activate(ctx.job_id, "ica_fit", fit)
    if rank_check:
        ctx.event("ica.rank_check", str(ctx.job_id), rank_check)
        if manifest is not None:
            manifest.trace.decisions.append(
                f"ICA 秩校验: 可用={rank_check.get('available_eeg_channels')}, "
                f"插值={rank_check.get('n_interpolated')}, 平均参考={rank_check.get('average_reference')}, "
                f"上限={rank_check.get('effective_rank_cap')}, "
                f"要求={rank_check.get('requested_n_components')} -> 实际={rank_check.get('fitted_n_components')}"
                + (" (已截断)" if rank_check.get("capped") else "")
            )
    from .strategies import RuleBasedDetector
    threshold = float(cfg.get("eog_threshold", .60))
    rules = RuleBasedDetector(threshold, cfg.get("kurtosis_threshold", 8.0))
    metrics = rules.detect(raw, ica=ica).reasons["metrics"]
    detector_name = str(cfg.get("artifact_detector", "rule_based"))
    detector_proposal = None
    if detector_name.casefold() not in {"rule_based", "rule", "heuristic"}:
        from .strategies import artifact_detector
        detector = artifact_detector(detector_name)
        detector_proposal = detector.detect(raw, ica=ica, thresholds=cfg.get("iclabel_thresholds"))
        proposed_from_detector = list(detector_proposal.bad_ics)
        metrics_by_index = {m["component"]: m for m in metrics}
        for idx in proposed_from_detector:
            if idx in metrics_by_index:
                metrics_by_index[idx]["flagged"] = True
                metrics_by_index[idx]["label"] = detector_name
                metrics_by_index[idx]["reason"] = f"{detector_name} 建议"
            else:
                metrics.append({"component": idx, "flagged": True, "label": detector_name,
                                "reason": f"{detector_name} 建议"})
    ctx.state["ica"] = ica
    ctx.state["ica_metrics"] = metrics
    ctx.state["ica_threshold"] = threshold
    ctx.state["ica_detector"] = detector_name
    ctx.state["ica_n_components"] = n_comp

    # 默认不允许一次剔除超过一半成分：宁可少删、留给人补
    ratio = min(.5, max(0., float(cfg.get("max_remove_ratio", .5))))
    flagged_sorted = sorted([m for m in metrics if m.get("flagged")],
                            key=lambda m: (m.get("eog_corr", 0.0), abs(m.get("kurtosis", 0.0))),
                            reverse=True)
    limit = int(n_comp * ratio)
    chosen = flagged_sorted[:limit]
    if len(flagged_sorted) > len(chosen):
        ctx.warn(f"按规则命中 {len(flagged_sorted)} 个成分，已按严重程度保留前 {len(chosen)} 个"
                 f"（上限 {ratio:.0%}）；其余请在复核页人工判断")
    propose = (sorted(detector_proposal.bad_ics, key=lambda i: detector_proposal.confidence.get(str(i), 0), reverse=True) if detector_proposal is not None
               else [m["component"] for m in chosen])
    # 外部检测器也受同一“最多一半”保护，且所有建议都需复核。
    propose = propose[:limit]
    if detector_proposal is not None:
        reasons = detector_proposal.reasons or {}
        labels = reasons.get("labels", [])
        all_class_probs = reasons.get("all_class_probs", [])
        for metric in metrics:
            idx = metric["component"]
            metric["flagged"] = idx in propose
            if idx < len(labels):
                metric.update(label=labels[idx], reason=f"ICLabel: {labels[idx]}",
                              probability=reasons["probabilities"][idx])
            if idx < len(all_class_probs):
                metric["iclabel_probs"] = dict(all_class_probs[idx])
    ctx.state["ica_propose"] = list(propose)
    proposal_path = ctx.path("ica_proposal.json")
    proposal_payload = {"remove": propose, "metrics": metrics,
                        "detector": detector_name,
                        "method": ica.method,
                        "fit_params": ica_info.get("fit_params"),
                        "rank_check": rank_check,
                        "requested_n_components": cfg.get("n_components", 15),
                        "actual_n_components": n_comp,
                        "iclabel_thresholds": dict(cfg.get("iclabel_thresholds") or {}),
                        "proposal": detector_proposal.to_dict() if detector_proposal else None,
                        "requires_review": True}
    proposal_path.write_text(json.dumps(proposal_payload, ensure_ascii=False),
                             encoding="utf-8")
    ctx.add_artifact("review", "ica_proposal.json", "ica",
                     meta={"proposed_removal": propose, "detector": detector_name,
                           "requires_review": True})
    preview = ctx.path("ica_preview.png")
    import matplotlib.pyplot as plt
    figs_to_close = []
    try:
        try:
            rendered = ica.plot_components(picks=list(range(n_comp)), show=False)
            figs_to_close = rendered if isinstance(rendered, list) else [rendered]
            mode = "topography"
        except (ValueError, RuntimeError):
            fig = _source_preview(raw, ica, metrics, propose)
            figs_to_close = [fig]
            mode = "sources"
        if len(figs_to_close) == 1:
            figs_to_close[0].savefig(preview, dpi=110, bbox_inches="tight")
        else:
            import io
            from PIL import Image
            pages = []
            for f in figs_to_close:
                buf = io.BytesIO()
                f.savefig(buf, format="png", dpi=110, bbox_inches="tight")
                buf.seek(0)
                pages.append(Image.open(buf).convert("RGBA"))
            width = max(im.width for im in pages)
            height = sum(im.height for im in pages)
            combined = Image.new("RGBA", (width, height), (255, 255, 255, 255))
            y_off = 0
            for im in pages:
                combined.paste(im, (0, y_off))
                y_off += im.height
            combined.save(preview, format="PNG")
        if mode == "topography":
            # MNE labels each topomap axis with the fitted component name, even across pages.
            from PIL import Image
            import re
            for figure in figs_to_close:
                figure.canvas.draw()
                page = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()))
                for ax in figure.axes:
                    match = re.fullmatch(r"ICA(\d+)", ax.get_label())
                    if not match:
                        continue
                    left, bottom, right, top = map(round, ax.bbox.extents)
                    tile = page.crop((left, page.height - top, right, page.height - bottom))
                    tile.thumbnail((112, 112))
                    tile.save(ctx.path(f"previews/{fit.artifact_id}/ic-{int(match[1])}.png"))
        ctx.add_artifact("figure", "ica_preview.png", "ica", meta={"mode": mode, "n_components": n_comp})
    finally:
        for f in figs_to_close:
            plt.close(f)
    return {"method": ica.method, "n_components": n_comp, "proposed_removal": propose, "metrics": metrics,
            "detector": detector_name,
            "fit_artifact": fit.artifact_id if fit else None}


def step_detect_artifacts(ctx: Context) -> dict:
    """单独运行一个检测器，产出待人工复核的建议 JSON。"""
    cfg = ctx.config.get("artifact_detection") or {}
    name = cfg.get("detector") or ctx.config.get("artifact_detector") or "rule_based"
    if name == "autoreject":
        return trial_review.propose(ctx)
    mne = _require_mne()
    raw = ctx.state.get("raw")
    if raw is None:
        active = ctx.store.active_path(ctx.job_id, "raw")
        raw = mne.io.read_raw_fif(active or ctx.work / "clean_raw.fif", preload=True, verbose="ERROR")
    from .strategies import artifact_detector
    ica = ctx.state.get("ica")
    fit_path = ctx.store.active_path(ctx.job_id, "ica_fit")
    if ica is None and fit_path:
        ica = mne.preprocessing.read_ica(fit_path, verbose="ERROR")
    proposal = artifact_detector(name).detect(raw, ica=ica, epochs=ctx.state.get("epochs"), **cfg)
    payload = proposal.to_dict()
    rel = "artifact_proposal.json"
    ctx.path(rel).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    art = ctx.add_artifact("review", rel, "artifact_detection",
                           parents=[x for x in (ctx.store.active_id(ctx.job_id, "raw"),
                                                ctx.store.active_id(ctx.job_id, "ica_fit")) if x],
                           meta={"detector": name, "requires_review": True})
    ctx.state["artifact_proposal"] = payload
    return {"artifact": art.artifact_id, "detector": name,
            "bad_channels": payload["bad_channels"], "bad_ics": payload["bad_ics"],
            "bad_trials": payload["bad_trials"], "requires_review": True}


def step_preview_wavelet_eog(ctx: Context) -> dict:
    import mne
    from matplotlib.figure import Figure
    from .strategies import eog_cleaner

    parent = ctx.store.active_id(ctx.job_id, "raw")
    source = ctx.store.active_path(ctx.job_id, "raw")
    if not source:
        raise ValueError(tr("小波去眼电需要当前预处理后的连续脑电"))
    from ..core.store import atomic_output
    raw = mne.io.read_raw_fif(source, preload=True, verbose="ERROR")
    candidate = eog_cleaner("wavelet_rls").apply(raw)
    channels = mne.pick_types(raw.info, eeg=True, exclude="bads")
    rel = f"versions/{new_id('RAW')}-raw.fif"
    candidate.save(ctx.path(rel), verbose="ERROR")
    pending = ctx.add_artifact("raw_candidate", rel, "preview_wavelet_eog", parents=[parent])
    figure = Figure(figsize=(8, 8), layout="constrained")
    shown = min(raw.n_times, round(8 * raw.info["sfreq"]))
    times = raw.times[:shown]
    before = raw.get_data(picks=channels, stop=shown) * 1e6
    after = candidate.get_data(picks=channels, stop=shown) * 1e6
    for row, axis in enumerate(figure.subplots(len(channels), 1, sharex=True)):
        axis.plot(times, before[row], lw=.55, label=tr("处理前"))
        axis.plot(times, after[row], lw=.55, label=tr("候选结果"))
        axis.set_ylabel(raw.ch_names[channels[row]])
    figure.axes[0].legend(loc="upper right")
    figure.axes[-1].set_xlabel(tr("时间 (s)"))
    image = "eog_review.png"
    from ..ui_style import apply_style
    apply_style()
    with atomic_output(ctx.path(image)) as stream:
        figure.savefig(stream, format="png", dpi=120)
    ctx.add_artifact("figure", image, "preview_wavelet_eog", parents=[parent, pending.artifact_id])
    ctx.state["eog_review"] = {"source_artifact": parent, "candidate_artifact": pending.artifact_id,
                               "treated_channels": [raw.ch_names[index] for index in channels], "compare_figure": image}
    return ctx.state["eog_review"]


def step_apply_wavelet_eog(ctx: Context) -> dict:
    review = ctx.store.load_review(ctx.job_id, "review_eog")
    if not review or review.decision not in ("accept", "modify", "reject"):
        raise ValueError(tr("请先复核去眼电候选结果"))
    if review.decision == "reject" or review.applied.get("adopt") is False:
        return {"adopted": False}
    proposal = review.proposal
    parent = ctx.store.active_id(ctx.job_id, "raw")
    if parent != proposal.get("source_artifact"):
        raise ValueError(tr("输入版本已变"))
    candidate = ctx.manifest.get(proposal.get("candidate_artifact"))
    if not candidate or candidate.parents != [parent] or sha256_file(ctx.work / candidate.path) != candidate.sha256:
        raise ValueError(tr("产物指纹不符"))
    chosen = ctx.add_artifact("raw", candidate.path, "apply_wavelet_eog", parents=[parent, candidate.artifact_id],
                              meta={"review_ref": review.review_id, "algorithm": "wavelet_rls"})
    ctx.store.activate(ctx.job_id, "raw", chosen)
    ctx.state.pop("raw", None)
    return {"adopted": True, "artifact": chosen.artifact_id}


def reconstruct_ica_clean_raw(fit, raw, removed: list[int], cfg: dict | None = None):
    """Reconstruct clean continuous Raw from pre-ICA raw + frozen ICA fit."""
    cfg = cfg or {}
    clean = raw.copy()
    if not clean.preload:
        clean.load_data()
    n_comp = int(getattr(fit, "n_components_", len(removed) or 0))
    chosen = sorted({int(k) for k in removed if 0 <= int(k) < n_comp})
    if chosen:
        ica = fit.copy()
        ica.exclude = chosen
        ica.apply(clean)
    reference = None
    if cfg.get("reference_stage") == "post_ica":
        reference = "average" if cfg.get("reference") == "average" else reference_pair(clean, cfg)
        if not reference:
            raise ValueError(tr("指定的双侧参考缺失或含坏道"))
        clean.set_eeg_reference(reference, verbose="ERROR")
    return clean, chosen, reference


def step_apply_ica(ctx: Context) -> dict:
    """按人工复核结果剔除成分。

    独立的步骤，而不是塞进 epochs：这样"剔除了哪几个成分"本身是一个可追溯的产物，
    重跑任务时也不依赖上一步留在内存里的 ICA 对象。
    """
    mne = _require_mne()
    decision = ctx.state.get("removed_components")
    if decision is None:
        proposal_path = ctx.work / "ica_proposal.json"
        proposal = json.loads(proposal_path.read_text(encoding="utf-8")) if proposal_path.exists() else {}
        decision = proposal.get("remove") or []
    removed = [int(x) for x in decision]
    post_ref = ctx.config.get("reference_stage") == "post_ica"
    active_raw_id = ctx.store.active_id(ctx.job_id, "raw")
    manifest = getattr(ctx, "manifest", None)
    active_raw_art = manifest.get(active_raw_id) if (manifest is not None and isinstance(active_raw_id, str)) else None
    active_meta = dict(active_raw_art.meta or {}) if active_raw_art is not None else {}
    analysis_pre_id = active_meta.get("analysis_pre_ica_artifact") or ctx.state.get("analysis_pre_ica_artifact")
    analysis_pre_art = manifest.get(analysis_pre_id) if (manifest is not None and isinstance(analysis_pre_id, str)) else None

    if not removed and not post_ref and analysis_pre_art is None and not (ctx.config.get("confirmed_intake") and ctx.store.active_id(ctx.job_id, "ica_fit")):
        ctx.state["clean_path"] = "clean_raw.fif"
        return {"removed": [], "note": "无剔除"}

    target_path = (ctx.work / analysis_pre_art.path) if analysis_pre_art is not None else (ctx.store.active_path(ctx.job_id, "raw") or ctx.work / "clean_raw.fif")
    raw = mne.io.read_raw_fif(target_path, preload=True, verbose="ERROR")
    cfg = ctx.config.get("ica") or {}
    fit_path = ctx.store.active_path(ctx.job_id, "ica_fit")
    reference = None
    if removed:
        if fit_path:
            ica = mne.preprocessing.read_ica(fit_path, verbose="ERROR")
        else:
            if cfg.get("engine") not in (None, "mne") or ctx.config.get("ica_engine") not in (None, "mne"):
                raise ValueError(tr("当前版本不支持所选 ICA 引擎"))
            ica = _fit_ica(raw, cfg, ctx.rng_seed)
        raw, removed, reference = reconstruct_ica_clean_raw(ica, raw, removed, ctx.config)
    elif post_ref:
        reference = "average" if ctx.config.get("reference") == "average" else reference_pair(raw, ctx.config)
        if not reference:
            raise ValueError(tr("指定的双侧参考缺失或含坏道"))
        raw.set_eeg_reference(reference, verbose="ERROR")
    rel = f"versions/{new_id('RAW')}-raw.fif" if (fit_path or analysis_pre_art is not None) else "clean_ica_raw.fif"
    out = ctx.path(rel)
    raw.save(out, overwrite=True, verbose="ERROR")
    parents = [a for a in (analysis_pre_art.artifact_id if analysis_pre_art is not None else ctx.store.active_id(ctx.job_id, "raw"),
                            ctx.store.active_id(ctx.job_id, "ica_fit")) if a]
    from ..core.objects import object_hash
    decision_ref = ctx.store.load_review(ctx.job_id, "review_ica") if fit_path else None
    art = ctx.add_artifact("raw", rel, "apply_ica", parents=parents,
                           meta={"removed_components": removed, "ica_config_hash": object_hash(cfg),
                                 "review_sha256": object_hash(decision_ref.to_dict()) if decision_ref else None,
                                 "reference_applied": reference, "reference_stage": ctx.config.get("reference_stage", "pre_ica"),
                                 "wideband_ica_anchor": bool(analysis_pre_art is not None or active_meta.get("wideband_ica_anchor")),
                                 "ica_fit_filter": active_meta.get("anchor_filter"),
                                 "analysis_filter": active_meta.get("analysis_filter"),
                                 "applied_to_analysis_raw": bool(analysis_pre_art is not None)})
    if fit_path or post_ref or analysis_pre_art is not None:
        ctx.store.activate(ctx.job_id, "raw", art)
    if analysis_pre_art is not None and manifest is not None:
        af = active_meta.get("analysis_filter") or {}
        wf = active_meta.get("anchor_filter") or {}
        manifest.trace.decisions.append(
            f"apply_ica 将 {wf.get('l_freq')}–{wf.get('h_freq')} Hz 解混权重投影回 {af.get('l_freq')}–{af.get('h_freq')} Hz 连续信号"
        )
    ctx.state["raw"] = raw
    ctx.state["clean_path"] = "clean_ica_raw.fif"
    return {"removed": removed, "applied_to_analysis_raw": bool(analysis_pre_art is not None)}



_META_ANN = ("Start Record", "End Record", "Annotation", "Pause", "BAD", "fils +",
             "New Segment", "boundary")


def resolve_event_map(ann_map: dict, wanted: dict, warn=None,
                      from_annotations: bool = True) -> dict:
    """把配置里的 event_id 映射到 MNE 的 event id。

    真实临床数据（BDF/EDF）的触发往往是 annotation 描述 ``'1'``/``'2'``，
    而不是名字 ``Target``/``NonTarget``；也有 stim 通道脉冲（id 直接等于码值）。
    因此依次尝试：按名字 → 按描述等于码值 → 按 id 等于码值。

    全部匹配不上时，退化为"所有非元数据 annotation"，并给出警告，
    避免把 ``Start Record`` / ``End Record`` 当成条件。
    """
    ev: dict = {}
    if wanted:
        for name, code in wanted.items():
            if name in ann_map:
                ev[name] = ann_map[name]
            elif str(code) in ann_map:
                ev[name] = ann_map[str(code)]
            elif not from_annotations and code in set(ann_map.values()):
                # 只有 stim 通道派生的映射，id 才直接等于码值；
                # annotation 的 id 是 MNE 重新编号的，不能按 id 匹配
                ev[name] = code
        if not ev and warn:
            warn(f"event_id {list(wanted)} 与数据里的 annotation 都不匹配，"
                 f"改用全部非元数据触发（{len(ann_map)} 个描述）")
    if not ev:
        ev = {k: v for k, v in ann_map.items()
              if not any(m in str(k) for m in _META_ANN)}
    return ev


def step_epochs(ctx: Context) -> dict:
    """按配置构建分段，保存 epochs 与条件清单。"""
    branches = ctx.config.get("epoch_branches")
    if branches:
        from dataclasses import replace
        import re
        primary = None
        outputs = {}
        versions = {}
        parent = ctx.store.active_id(ctx.job_id, "raw")
        if not parent or not ctx.config.get("confirmed_intake"):
            raise ValueError("reviewed_clean_raw_required")
        for branch in branches:
            bid = branch["branch_id"]
            if not isinstance(bid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", bid) or bid in outputs:
                raise ValueError("invalid_branch_id")
            config = {**ctx.config, "epoch_branches": [], "branch_id": bid,
                      "epoch": {k: branch[k] for k in ("tmin", "tmax", "baseline")},
                      "confirmed_intake": dict(ctx.config["confirmed_intake"])}
            mapping = branch["event_map"]
            accepted = config["confirmed_intake"]["conditions"]
            if not mapping or any(k not in accepted or set(map(str,v)) != set(map(str,accepted[k])) for k,v in mapping.items()):
                raise ValueError("branch_event_map_not_confirmed")
            config["confirmed_intake"].update(conditions=mapping, rules=[])
            child = replace(ctx, config=config, state={})
            outputs[bid] = step_epochs(child)
            artifact = ctx.manifest.get(child.state["epochs_artifact"])
            versions[f"epochs:{bid}"] = {"id": artifact.artifact_id, "path": artifact.path}
            if primary is None:
                primary = child
        ctx.state.update(primary.state)
        job = ctx.store.load_job(ctx.job_id)
        if ctx.store.active_id(ctx.job_id,"raw") != parent:
            raise ValueError("upstream_changed")
        versions["epochs"] = next(iter(versions.values())).copy()
        ctx.store.save_manifest(ctx.manifest)
        job.setdefault("active_artifacts",{}).update(versions)
        ctx.store.save_job(job)
        return {"branches": outputs, "parent": parent}
    mne = _require_mne()
    raw = ctx.state.get("raw")
    if raw is None:
        # 数据来源优先级：人工复核后的去眼电结果 > 通用 clean_path > clean_raw
        active = ctx.store.active_path(ctx.job_id, "raw")
        clean = active or ctx.work / (ctx.state.get("eog_clean_path")
                            or ctx.state.get("clean_path") or "clean_raw.fif")
        if not clean.exists():
            clean = ctx.work / "clean_raw.fif"
        raw = mne.io.read_raw_fif(clean, preload=True, verbose="ERROR")
        ctx.state["raw"] = raw    # stim 通道已在 preprocess 阶段转成 annotations
    if ctx.config.get("confirmed_intake"):
        from .intake import annotate
        evidence = json.loads((ctx.work / "input_evidence.json").read_text(encoding="utf-8"))
        memberships,pair_details,pair_audit=annotate(raw, evidence, ctx.config["confirmed_intake"])
        if not memberships:
            ctx.event("epochs.no_matching_anchors","",pair_audit)
            raise ValueError(tr("没有锚点符合已确认条件；配对去向：{outcomes}", outcomes=pair_audit["rule_outcomes"]))
    ep_cfg = ctx.config.get("epoch") or {}
    # Downstream filtering is deliberately applied to continuous Raw before
    # events are cut into windows, preventing edge ringing in short epochs.
    branch_filter = ep_cfg.get("filter") or ctx.config.get("epoch_filter")
    if branch_filter and (branch_filter.get("l_freq") or branch_filter.get("h_freq")):
        raw = raw.copy()
        raw.filter(branch_filter.get("l_freq"), branch_filter.get("h_freq"), verbose="ERROR")
    if branch_filter and branch_filter.get("notch"):
        raw = raw.copy()
        raw.notch_filter(branch_filter["notch"], verbose="ERROR")
    try:
        events, ann_map = mne.events_from_annotations(raw, verbose="ERROR")
    except Exception:
        events, ann_map = mne.find_events(raw, verbose="ERROR"), {}
    wanted = ctx.config.get("event_id") or {}
    ev_map = {} if ctx.config.get("confirmed_intake") else resolve_event_map(
        ann_map, wanted, ctx.warn, from_annotations=bool(ann_map))
    if not ev_map:
        uniq = sorted({int(e[2]) for e in events})
        ev_map = {f"cond{int(v)}": int(v) for v in uniq}
    ctx.state["event_map"] = dict(ev_map)
    tmin, tmax = float(ep_cfg.get("tmin", -0.2)), float(ep_cfg.get("tmax", 0.8))
    baseline = tuple(ep_cfg["baseline"]) if ep_cfg.get("baseline") else None
    # The verified membership algorithm ships with EEH; no external fallback.
    tokens = ctx.config.get("condition_tokens")
    from . import overlap_epochs
    if ctx.config.get("confirmed_intake"):
        annotation_map = {desc: code for desc, code in ann_map.items() if desc.startswith("EH:")}
        from .intake import build_confirmed_epochs
        # Re-cutting the same reviewed recording must preserve the trial IDs
        # used by the original review, even when the QC threshold changes.
        record_id = ctx.plan.job_id
        active_raw = ctx.manifest.get(ctx.store.active_id(ctx.job_id, "raw"))
        if active_raw and active_raw.step == "reuse_clean_raw":
            record_id = active_raw.meta["base_job_id"]
        epochs = build_confirmed_epochs(raw, events, annotation_map, record_id,
                                        tmin, tmax, baseline)
        from .intake import isi_summary
        pair_audit["anchor_isi"]=isi_summary([(None,s) for s in set(memberships)|set(pair_details)],
                                             evidence["sample_rate"],tmax-tmin)
        if pair_details:
            samples=sorted(memberships)
            if len(epochs.drop_log)!=len(samples):raise ValueError(tr("锚点与分段记录无法逐项核对"))
            epochs.metadata["anchor_sample_original"]=[samples[i] for i in epochs.selection]
            epochs.metadata["response_pairs"]=[json.dumps(pair_details.get(samples[i],{}),ensure_ascii=False)
                                               for i in epochs.selection]
            if len(ctx.config["confirmed_intake"]["rules"])==1:
                rule=ctx.config["confirmed_intake"]["rules"][0]["name"]
                responses=[pair_details.get(samples[i],{}).get(rule,{}) for i in epochs.selection]
                epochs.metadata["response_code"]=[v.get("response_code") or "" for v in responses]
                epochs.metadata["rt_ms"]=[v.get("rt_ms") if v.get("rt_ms") is not None else float("nan") for v in responses]
    elif tokens:
        event_dict = dict(tokens)
        annotation_map = dict(ann_map)
    else:
        # 事件 token 匹配同时看「描述」和「码值」。当描述的 '1'/'2' 与码值的
        # '2'/'3' 撞车时（常见于临床 BDF），任何按码值/描述单写都会让同一段
        # 同时命中两个条件。这里把条件名直接作为描述/ token 传入，避免重叠。
        annotation_map = {condition: int(code) for condition, code in ev_map.items()}
        event_dict = {condition: condition for condition in ev_map}
    if not ctx.config.get("confirmed_intake"):
        epochs = overlap_epochs.build_epochs(
            raw, events, annotation_map, event_dict, ctx.plan.job_id, tmin, tmax,
            baseline=baseline)
    ctx.event("epochs.built_overlap", "", {"n": len(epochs),
                                               "conditions": overlap_epochs.list_conditions(epochs)})
    from collections import Counter
    # One rejected epoch can name several channels. Count its combined cause once.
    reasons=Counter(" + ".join(sorted(set(entry))) for entry in epochs.drop_log if entry and entry!=("IGNORED",))
    n_anchor=len(epochs.drop_log)-sum(entry==("IGNORED",) for entry in epochs.drop_log)
    if n_anchor!=len(epochs)+sum(reasons.values()):raise ValueError(tr("分段计数未闭合"))
    counts=Counter()
    if epochs.metadata is not None and "eh_condition_ids" in epochs.metadata:
        for names in epochs.metadata["eh_condition_ids"]:counts.update(json.loads(names))
    else:
        for name,code in epochs.event_id.items():counts[name]=int((epochs.events[:,2]==code).sum())
    confirmed=ctx.config.get("confirmed_intake") or {}
    for name in [*confirmed.get("conditions",{}),*(r["name"] for r in confirmed.get("rules",[]))]:
        counts.setdefault(name,0)
    qc=dict(n_anchor_events=n_anchor,n_epochs=len(epochs),drop_reasons=dict(reasons),
            condition_counts=dict(counts),conditions=list(epochs.event_id))
    if confirmed:qc.update(pair_audit)
    threshold = ctx.config.get("epoch_qc_uv")
    qc_mode = str(ctx.config.get("epoch_qc_mode") or "fixed").lower()
    if threshold is not None:
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("invalid_epoch_threshold")
        eeg_arr = epochs.get_data(picks="eeg")
        if qc_mode == "adaptive" and len(epochs) >= 5:
            ptp_uv = np.ptp(eeg_arr, axis=-1).max(axis=1) * 1e6
            med = float(np.median(ptp_uv))
            mad = float(np.median(np.abs(ptp_uv - med)))
            eff_uv = float(np.clip(med + 4.5 * 1.4826 * mad, max(150.0, float(threshold)), 350.0))
            flagged = np.flatnonzero(ptp_uv > eff_uv)
            qc["threshold_uv"] = round(eff_uv, 1)
            qc["qc_mode"] = "adaptive"
        else:
            flagged = np.flatnonzero(np.max(np.abs(eeg_arr), axis=(1, 2)) > threshold * 1e-6)
            qc["threshold_uv"] = float(threshold)
            qc["qc_mode"] = "fixed"
        qc["suggested_rejected_uids"] = epochs.metadata.iloc[flagged]["eh_event_uid"].tolist()
        qc["suggested_rejected_indices"] = [int(i) for i in flagged.tolist()]
    ctx.event("epochs.qc","",qc)
    if len(epochs) == 0:
        raise ValueError(tr(
            "没有可用分段（events={n_events}，event_id={event_id}）。"
            "请检查：文件是否包含触发、事件码是否与配置一致、epoch 时间窗是否超出记录范围",
            n_events=len(events), event_id=list(ev_map)))
    rel = f"versions/{new_id('EP')}-epo.fif" if ctx.config.get("confirmed_intake") else "epochs-epo.fif"
    out = ctx.path(rel)
    epochs.save(out, overwrite=True, verbose="ERROR")
    raw_id = ctx.store.active_id(ctx.job_id, "raw")
    art = ctx.add_artifact("epochs", rel, "epochs", parents=[raw_id] if raw_id else [],
                          meta=qc)
    ctx.state["epochs"] = epochs
    ctx.state["epochs_artifact"] = art.artifact_id
    branch_id = ctx.config.get("branch_id")
    if branch_id:
        art.meta["branch_id"] = branch_id
    else:
        ctx.store.activate(ctx.job_id, "epochs", art)
    if confirmed:
        from .intake import condition_trial_evidence
        trial_evidence = condition_trial_evidence(evidence, confirmed, memberships, pair_details, epochs)
        evidence_rel = f"versions/{art.artifact_id}-trial-evidence.json"
        ctx.path(evidence_rel).write_text(json.dumps(trial_evidence, ensure_ascii=False), encoding="utf-8")
        ctx.add_artifact("event_evidence", evidence_rel, "epoch_quality", parents=[art.artifact_id])
    ctx.state["dropped_epochs"] = sum(reasons.values())
    return qc


def _condition_names(epochs) -> list[str]:
    from . import overlap_epochs
    return list(overlap_epochs.list_conditions(epochs))


def _condition_epochs(epochs, condition: str):
    from . import overlap_epochs
    return overlap_epochs.select_condition_epochs(epochs, condition)


def step_erp(ctx: Context) -> dict:
    """按条件平均，输出 ERP 图与 evoked 文件。"""
    mne = _require_mne()
    epochs, parent = _load_job_epochs(ctx)
    agg_cfg = ctx.config.get("erp") or {}
    aggregator_name = agg_cfg.get("aggregator") or ctx.config.get("evoked_aggregator") or "kde"
    from .strategies import evoked_aggregator
    aggregator = evoked_aggregator(aggregator_name, **agg_cfg)
    evokeds = {}
    standard_errors = {}
    files = []
    for cond in _condition_names(epochs):
        sub = _condition_epochs(epochs, cond)
        if len(sub) == 0:
            ctx.warn(f"条件 {cond} 没有可用 epoch")
            continue
        ev = aggregator.aggregate(sub)
        ev.comment = cond
        evokeds[cond] = ev
        if len(sub) > 1 and aggregator.name == "mean":
            standard_errors[cond] = sub.get_data(picks=ev.ch_names).std(axis=0, ddof=1) / np.sqrt(len(sub))
        rel = f"versions/{new_id('ERP')}-ave.fif" if ctx.plan.parsed.get("guided") else f"evoked-{cond}.fif"
        mne.write_evokeds(ctx.path(rel), [ev], overwrite=True, verbose="ERROR")
        ctx.add_artifact("evoked", rel, "erp", parents=[parent] if parent else [],
                         meta={"condition": cond, "n_epochs": len(sub),
                               "aggregator": aggregator.name,
                               "aggregator_params": getattr(ev, "_strategy", {})})
        files.append(rel)
    ctx.state["evokeds"] = evokeds

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..ui_style import apply_style
    apply_style()

    if evokeds:
        # 选一个代表性通道；跨全脑平均会把偶极成分抵消掉
        pick = next((c for c in ("Pz", "Cz", "CPz", "Oz") if c in evokeds[list(evokeds)[0]].ch_names), 0)
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        colors = ["#1C2644", "#C8A870", "#2F8F72", "#8A96A8"]
        for i, (cond, ev) in enumerate(evokeds.items()):
            idx = ev.ch_names.index(pick) if isinstance(pick, str) else pick
            ax.plot(ev.times * 1000.0, ev.data[idx] * 1e6, color=colors[i % len(colors)],
                    lw=1.6, label=cond)
            if cond in standard_errors:
                index = ev.ch_names.index(pick) if isinstance(pick, str) else pick
                error = standard_errors[cond][index] * 1e6
                wave = ev.data[index] * 1e6
                ax.fill_between(ev.times * 1000, wave-error, wave+error,
                                color=colors[i % len(colors)], alpha=.18)
        ax.axvline(0, color="#9AA0A8", lw=0.8, ls="--")
        ax.axhline(0, color="#CAC4B4", lw=0.8)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.set_title(f"ERP · {pick if isinstance(pick, str) else evokeds[list(evokeds)[0]].ch_names[pick]}",
                     fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        rel = f"versions/{new_id('FIG')}-erp.png" if ctx.plan.parsed.get("guided") else "erp.png"
        fig.savefig(ctx.path(rel), dpi=150)
        plt.close(fig)
        ctx.add_artifact("figure", rel, "erp", parents=[parent] if parent else [], meta={"channel": str(pick)})
    if (ctx.config.get("confirmed_intake") or {}).get("contrast") and not any(
            step.name in {"plot_diff_wave", "describe_contrast"} for step in ctx.plan.steps):
        result = step_describe_contrast(ctx)
        if result.get("pending_kind"):
            return result
    return {"conditions": list(evokeds), "aggregator": aggregator.name}


def step_metrics(ctx: Context) -> dict:
    """把 epochs（按配置的 ERP 聚合方式，如 mean / kde / trimmed_mean）换算成 long-format 指标表。"""
    if ctx.config.get("study_report"):
        prepare_study_statistics(ctx)
    epochs, parent = _load_job_epochs(ctx)
    from .intake import retype_channels
    from .strategies import evoked_aggregator

    epochs = epochs.copy()
    retype_channels(epochs)
    epochs.pick("eeg", exclude="bads")
    agg_cfg = ctx.config.get("erp") or {}
    aggregator_name = agg_cfg.get("aggregator") or ctx.config.get("evoked_aggregator") or "kde"
    aggregator = evoked_aggregator(aggregator_name, **agg_cfg)
    from ..measures.erp import channel_window_means, metric_windows
    windows = metric_windows(ctx.config)
    cached_evokeds = ctx.state.get("evokeds") or {}
    rows = []
    identity = ctx.config.get("identity") or {}
    sid = identity.get("subject_id")
    group = identity.get("group") or (ctx.plan.parsed or {}).get("group", "all")
    for cond in _condition_names(epochs):
        ev = cached_evokeds.get(cond)
        if ev is not None:
            ev = ev.copy()
            retype_channels(ev)
            ev.pick("eeg", exclude="bads")
            ch_names = list(ev.ch_names)
            times = ev.times
            ev_data = ev.data * 1e6
        else:
            sub = _condition_epochs(epochs, cond)
            if len(sub) == 0:
                continue
            if aggregator.name != "mean":
                ev = aggregator.aggregate(sub)
                ch_names = list(ev.ch_names)
                times = ev.times
                ev_data = ev.data * 1e6
            else:
                ch_names = list(epochs.ch_names)
                times = epochs.times
                ev_data = sub.get_data().mean(axis=0) * 1e6
        n_trials = len(_condition_epochs(epochs, cond))
        for ch, wname, value in channel_window_means(ev_data, ch_names, times, windows):
            rows.append({
                "sid": sid, "group": group, "condition": cond, "channel": ch,
                "subject_id": sid, "session_id": identity.get("session_id"),
                "task": ctx.config.get("task"), "n_trials": n_trials, "mean_uv": value,
                "job_id": ctx.job_id, "aggregator": aggregator.name,
                "window": wname, "value": value,
            })
    df = pd.DataFrame(rows)
    rel = f"versions/{new_id('MET')}-metrics.csv" if ctx.plan.parsed.get("guided") else "metrics.csv"
    df.to_csv(ctx.path(rel), index=False, encoding="utf-8")
    art = ctx.add_artifact("table", rel, "metrics", parents=[parent] if parent else [],
                           meta={"rows": len(df), "columns": list(df.columns)})
    ctx.state["metrics_artifact"] = art.artifact_id
    component_names = (ctx.plan.parsed or {}).get("erp_components")
    if component_names is None:
        component_names = (ctx.config.get("report") or {}).get("components") or []
    if component_names:
        from ..measures.erp import extract_component_metrics
        component_rows = extract_component_metrics(
            epochs, component_names,
            identity={"subject_id": sid, "group": group,
                      "session_id": identity.get("session_id")})
        component_rel = f"versions/{new_id('ERP')}-components.csv" if ctx.plan.parsed.get("guided") else "erp_component_metrics.csv"
        component_df = pd.DataFrame(component_rows)
        component_df.to_csv(ctx.path(component_rel), index=False, encoding="utf-8")
        component_art = ctx.add_artifact("table", component_rel, "metrics", parents=[art.artifact_id],
                                         meta={"rows": len(component_df), "source": "erp_components.json"})
        ctx.state["erp_component_metrics_artifact"] = component_art.artifact_id
    return {"rows": len(df), "columns": list(df.columns), "erp_components": component_names}


def _component_metrics_artifact(ctx: Context, epochs, component_names, parent_id=None):
    """Refresh component rows after a report-only profile change."""
    from ..config.resolver import load_erp_components
    from ..measures.erp import extract_component_metrics

    if not component_names:
        return None
    knowledge = load_erp_components()
    requested = set(knowledge) if component_names == ["*"] else set(component_names) & set(knowledge)
    if not requested:
        return None
    identity = ctx.config.get("identity") or {}
    group = identity.get("group") or (ctx.plan.parsed or {}).get("group", "all")
    rows = extract_component_metrics(
        epochs, component_names,
        identity={"subject_id": identity.get("subject_id"),
                  "group": group, "session_id": identity.get("session_id")},
        knowledge=knowledge)
    # Retire prior component tables so the report assembler cannot mix old
    # rows with the newly requested component set.
    for artifact in ctx.manifest.artifacts:
        if (artifact.kind == "table" and artifact.step in {"metrics", "report_metrics"}
                and (artifact.meta or {}).get("source") == "erp_components.json"
                and not (artifact.meta or {}).get("superseded")):
            artifact.meta["superseded"] = True
    rel = f"versions/{new_id('ERP')}-components.csv"
    path = ctx.path(rel)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    artifact = ctx.add_artifact(
        "table", rel, "report_metrics", parents=[parent_id] if parent_id else [],
        meta={"rows": len(rows), "source": "erp_components.json",
              "components": sorted(requested), "refresh": "report_profile"})
    ctx.state["erp_component_metrics_artifact"] = artifact.artifact_id
    return artifact


def _stats_input_check(ctx: Context, metrics: pd.DataFrame, spec: AnalysisSpec) -> pd.DataFrame:
    required = [spec.dv, spec.subject] + list(spec.between) + list(spec.within)
    missing = [column for column in required if column not in metrics.columns]
    if missing:
        raise KeyError(tr("指标表缺少设计列：{missing}", missing=missing))
    if metrics[spec.subject].isna().any():
        raise ValueError(tr("被试标识存在缺失，相关行不能静默归入或剔除"))
    values = pd.to_numeric(metrics[spec.dv], errors="coerce")
    invalid = values.isna() & metrics[spec.dv].notna()
    if invalid.any():
        raise ValueError(tr("因变量 {dv} 有 {count} 个非数值单元格", dv=spec.dv, count=int(invalid.sum())))
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(tr("因变量 {dv} 含无穷值", dv=spec.dv))
    for group in spec.between:
        conflicts = metrics.groupby(spec.subject)[group].nunique(dropna=False)
        conflicted = conflicts[conflicts > 1]
        if len(conflicted):
            raise ValueError(tr("同一被试在 {group} 上有冲突组别：{subjects}", group=group, subjects=list(conflicted.index)))

    if not spec.within:
        raise ValueError(tr("当前已验证统计设计要求至少一个被试内因素"))
    grouped = metrics.groupby([spec.subject] + list(spec.within), dropna=False)[spec.dv].agg(["mean", "count"])
    expected = list(product(*[sorted(metrics[factor].dropna().unique().tolist(), key=str)
                              for factor in spec.within]))
    rows = []
    for subject, subject_frame in metrics.groupby(spec.subject):
        subject_cells = grouped.loc[subject]
        present = set(subject_cells.index[subject_cells["mean"].notna()])
        normalized = {cell if isinstance(cell, tuple) else (cell,) for cell in present}
        missing_cells = [cell for cell in expected if cell not in normalized]
        cell_counts = grouped.loc[subject]["count"] if spec.within else pd.Series(dtype=float)
        rows.append({
            "subject": subject,
            "group": " / ".join(str(subject_frame[group].iloc[0]) for group in spec.between),
            "included": not missing_cells,
            "missing_cell_count": len(missing_cells),
            "missing_cells": json.dumps(missing_cells, ensure_ascii=False),
            "repeated_cells": int((cell_counts > 1).sum()),
            "source_rows": len(subject_frame),
            "reason": "纳入完整设计" if not missing_cells else "缺 cell；明确排除出本次完整案例模型",
        })
    inclusion = pd.DataFrame(rows)
    inclusion.to_csv(ctx.path("stats_inclusion.csv"), index=False, encoding="utf-8")
    ctx.add_artifact("table", "stats_inclusion.csv", "stats",
                     meta={"included_subjects": int(inclusion["included"].sum()),
                           "excluded_subjects": int((~inclusion["included"]).sum())})
    diagnostics = {
        "source_rows": len(metrics),
        "duplicated_rows": int(metrics.duplicated().sum()),
        "missing_by_column": {column: int(metrics[column].isna().sum()) for column in required},
        "repeated_observations_are_averaged_by_subject_and_cell": True,
        "included_subjects": inclusion.loc[inclusion["included"], "subject"].astype(str).tolist(),
        "excluded_subjects": inclusion.loc[~inclusion["included"], "subject"].astype(str).tolist(),
        "correction_family": spec.fdr_family,
    }
    (ctx.work / "stats_data_check.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx.add_artifact("table", "stats_data_check.json", "stats", meta=diagnostics)
    excluded = len(diagnostics["excluded_subjects"])
    if excluded:
        ctx.warn(f"完整案例模型明确排除 {excluded} 名缺 cell 被试；名单见 stats_inclusion.csv，未静默剔除")
    return inclusion


def step_stats(ctx: Context) -> dict:
    """按 analysis_spec 跑统计，输出表格与效应量图。

    指标来源优先级：
      1. plan 中 run_stats 步骤的 params.metrics_path（多被试 long-format 表）；
      2. 本 job 的 work/metrics.csv（单记录时只有 1 个组别，仅供形状演示）。
    """
    spec = ctx.spec or ctx.store.load_spec(ctx.job_id)
    if spec is None:
        raise RuntimeError(tr("没有 analysis_spec，无法执行统计步骤"))
    metrics = ctx.state.get("metrics")

    step = next((s for s in ctx.plan.steps if s.name == "run_stats"), None)
    external = (step.params or {}).get("metrics_path") if step else None
    if metrics is None and external:
        p = Path(external)
        if p.exists():
            metrics = pd.read_csv(p)
            ctx.state["metrics_source"] = str(p)
            ctx.event("stats.metrics_loaded", str(p), {"rows": len(metrics)})
            # 外部输入版本化：字节复制入 job 并登记来源与哈希（E11），
            # 之后源文件变化不影响已登记的这一定本
            rel = f"inputs/{p.name}"
            dst = ctx.path(rel)
            dst.write_bytes(p.read_bytes())
            ctx.add_artifact("input_table", rel, "stats",
                             meta={"source_path": str(p), "role": "metrics",
                                   "sha256_source": _sha256(p)})
        else:
            ctx.warn(f"指定的 metrics_path 不存在：{external}")

    if metrics is None:
        p = ctx.work / "metrics.csv"
        if not p.exists():
            raise FileNotFoundError(tr("缺少指标表：请先运行 metrics 步骤，或在 run_stats.params.metrics_path 指定"))
        metrics = pd.read_csv(p)
        ctx.state["metrics"] = metrics

    # 组别校验：mixed_anova 至少需要 2 组。单记录时不做统计，但不让整条任务失败。
    if spec.model == "mixed_anova" and spec.between:
        col = spec.between[0]
        if col in metrics.columns and metrics[col].nunique() < 2:
            msg = (f"指标表只有 1 个组别（{col}），mixed_anova 未执行；"
                   f"请在 run_stats.params.metrics_path 提供多被试指标表，或改用 rm_anova")
            ctx.warn(msg)
            payload = {
                "skipped": True,
                "reason": msg,
                "rows": int(len(metrics)),
                "groups": metrics[col].unique().tolist() if col in metrics.columns else [],
                "metrics_source": ctx.state.get("metrics_source", "work/metrics.csv"),
            }
            (ctx.work / "stats_skipped.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            ctx.add_artifact("table", "stats_skipped.json", "stats", meta={"skipped": True})
            return payload

    _stats_input_check(ctx, metrics, spec)
    from ..stats import run_spec

    # 被试级宽表：优先用 plan 参数，其次用 spec 里登记的路径
    subj_table = None
    paths = []
    if step and (step.params or {}).get("subject_table_path"):
        paths.append((step.params or {})["subject_table_path"])
    if getattr(spec, "subject_table", ""):
        paths.append(spec.subject_table)
    for cand in paths:
        p = Path(cand)
        if p.exists():
            subj_table = pd.read_csv(p)
            ctx.state["subject_table_source"] = str(p)
            ctx.event("stats.subject_table_loaded", str(p), {"rows": len(subj_table)})
            rel = f"inputs/{p.stem}_subject_table{p.suffix}"
            dst = ctx.path(rel)
            dst.write_bytes(p.read_bytes())
            ctx.add_artifact("input_table", rel, "stats",
                             meta={"source_path": str(p), "role": "subject_table",
                                   "sha256_source": _sha256(p)})
            break

    try:
        res = run_spec(metrics, spec, subject_table=subj_table)
    except Exception as exc:
        ctx.warn(f"统计步骤失败：{type(exc).__name__}: {exc}")
        raise

    anova = res["anova"]
    anova.to_csv(ctx.path("stats_anova.csv"), index=False, encoding="utf-8")
    ctx.add_artifact("table", "stats_anova.csv", "stats",
                     meta={"rows": len(anova), "model": spec.model})
    if "simple" in res:
        res["simple"].to_csv(ctx.path("stats_simple_effects.csv"), index=False, encoding="utf-8")
        ctx.add_artifact("table", "stats_simple_effects.csv", "stats",
                         meta={"rows": len(res["simple"]), "family": "simple_effects"})
    if "correlations" in res:
        res["correlations"].to_csv(ctx.path("stats_correlations.csv"), index=False, encoding="utf-8")
        ctx.add_artifact("table", "stats_correlations.csv", "stats",
                         meta={"rows": len(res["correlations"]),
                               "family": "centred_pearson_loo_bootstrap"})
    if "additive" in res:
        res["additive"].to_csv(ctx.path("stats_additive.csv"), index=False, encoding="utf-8")
        ctx.add_artifact("table", "stats_additive.csv", "stats",
                         meta={"rows": len(res["additive"]), "method": "HC3"})
    if "subject_table" in res:
        st = res["subject_table"]
        st.to_csv(ctx.path("subject_table.csv"), index=False, encoding="utf-8")
        ctx.add_artifact("table", "subject_table.csv", "stats",
                         meta={"rows": len(st), "columns": len(st.columns)})

    # 效应量森林图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..ui_style import apply_style
    apply_style()

    if "simple" in res and len(res["simple"]):
        d = res["simple"].sort_values("cell")
        fig, ax = plt.subplots(figsize=(6.4, max(2.6, 0.34 * len(d))))
        y = np.arange(len(d))
        ax.barh(y, d["d"], color=["#2F8F72" if q < 0.05 else "#CAC4B4" for q in d["q"]], height=0.55)
        ax.set_yticks(y)
        ax.set_yticklabels(d["cell"], fontsize=9)
        ax.axvline(0, color="#1A2030", lw=0.8)
        ax.set_xlabel("Cohen's d (group A − B)")
        corrected = bool(getattr(res["simple"], "attrs", {}).get("corrected", True))
        ax.set_title(f"Simple effects · {len(d)} cells" + (" · BH-FDR" if corrected else " · 未校正"),
                     fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(ctx.path("forest.png"), dpi=150)
        plt.close(fig)
        ctx.add_artifact("figure", "forest.png", "stats")
    return {"anova_rows": len(anova), "simple_rows": int(len(res.get("simple", [])))}


def _fmt_p(v) -> str:
    """p 值显示：小于 .001 写成 "< .001"，不做三位小数的假舍入。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:  # NaN
        return ""
    return "< .001" if f < 0.001 else f"{f:.3f}"


_P_COLS = {"p", "p_gg", "q", "p_rho", "spearman_p"}


def _docx_table(doc, df: pd.DataFrame, cols: list[str]) -> None:
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(cols):
        t.rows[0].cells[i].text = c
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, c in enumerate(cols):
            v = row[c]
            if c in _P_COLS:
                cells[i].text = _fmt_p(v)
            elif isinstance(v, float):
                cells[i].text = f"{v:.3f}"
            else:
                cells[i].text = str(v)


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def step_report(ctx: Context) -> dict:
    """Assemble a ReportBundle and render it through the headless report engine."""
    from ..report.study_bundle import SingleRecordBundle
    from ..report.profile import ReportProfile
    from ..report.render_html import render_html
    from ..report.batch import render_bundle
    from ..config.resolver import load_json, load_erp_components, resolve_config

    def merge(base, patch):
        out = dict(base or {})
        for key, value in (patch or {}).items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = merge(out[key], value)
            else:
                out[key] = value
        return out

    parsed = ctx.plan.parsed or {}
    report_default = load_json(Path(__file__).parents[1] / "config" / "presets" / "report_default.json")
    paradigm = parsed.get("report_paradigm_preset") or {}
    institution_override = parsed.get("report_institution") or {}
    if institution_override and "institution" not in institution_override and any(
            key in institution_override for key in ("name", "logo_path", "title")):
        institution_override = {"institution": institution_override}
    batch_override = parsed.get("batch_report_profile") or {}
    institution_batch = merge(institution_override, batch_override)
    # A config file can carry a report section through config_overrides.  It is
    # the run-level layer and therefore outranks institution/batch settings.
    run_override = merge((parsed.get("config_overrides") or {}).get("report") or {},
                         parsed.get("report_override") or {})
    resolved_report = resolve_config(
        report_default, paradigm, institution_batch, run_override,
        profile_id=(run_override.get("profile_id") or report_default.get("profile_id", "default")),
    )
    configured = {key: value for key, value in resolved_report.items()
                  if key not in {"config_hash"}}
    if ctx.plan.parsed.get("guided"):
        configured["layout"] = {**(configured.get("layout") or {}), "compact": True}
    profile = ReportProfile.from_dict(configured)
    component_selection_explicit = "components" in run_override

    # ERP components may be selected after preprocessing in the report
    # workbench. Reuse the active Epochs and refresh only this cheap derived
    # table; ICA, filtering, and epoch construction remain frozen.
    if profile.components:
        known_components = load_erp_components()
        requested_components = (set(known_components) if profile.components == ["*"]
                                else set(profile.components) & set(known_components))
        existing_components = set()
        for artifact in ctx.manifest.artifacts:
            if (artifact.kind == "table" and artifact.step in {"metrics", "report_metrics"}
                    and (artifact.meta or {}).get("source") == "erp_components.json"
                    and not (artifact.meta or {}).get("superseded")):
                path = ctx.work / artifact.path
                if path.exists():
                    try:
                        existing_components.update(
                            pd.read_csv(path, usecols=["component"])["component"].dropna().astype(str))
                    except Exception:
                        pass
        if not requested_components.issubset(existing_components):
            try:
                epochs, epochs_artifact = _load_job_epochs(ctx)
                _component_metrics_artifact(ctx, epochs, profile.components, epochs_artifact)
            except Exception as exc:
                ctx.warn(f"报告成分指标补算失败：{type(exc).__name__}: {exc}")

    input_manifest = ctx.store.load_input_manifest(ctx.job_id) or {}
    records = input_manifest.get("records") or []
    identity_cfg = (ctx.config.get("identity") or {}) | (parsed.get("identity") or {})
    first = records[0] if records else {}
    identity = {
        "patient_id": identity_cfg.get("patient_id", identity_cfg.get("subject_id", first.get("name", ctx.job_id))),
        "patient_name": identity_cfg.get("patient_name", identity_cfg.get("name", "")),
        "gender": identity_cfg.get("gender", ""),
        "age": identity_cfg.get("age", ""),
        "record_name": identity_cfg.get("record_name") or first.get("name", Path(ctx.plan.input_root).name),
        **{key: identity_cfg[key] for key in ("subject_id", "group", "session_id") if identity_cfg.get(key)},
    }
    test = {
        "record_name": identity["record_name"],
        "input": first.get("path", ctx.plan.input_root),
        "source": (ctx.config.get("confirmed_intake") or {}).get("source", "local"),
        "filter": (ctx.config.get("filter") or {}),
        "reference": ctx.config.get("reference", ""),
        "epochs_version": ctx.store.active_id(ctx.job_id, "epochs") or "",
    }

    if profile.layout.get("compact"):
        test["review_notes"] = [note for review in ctx.store.load_reviews(ctx.job_id)
                                for note in [review.note]
                                if isinstance(note, str) and note.strip()]

    by_id = {a.artifact_id: a for a in ctx.manifest.artifacts}
    selection_path = ctx.work / "report_selection.json"
    selection = []
    if selection_path.exists():
        try:
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        except Exception as exc:
            ctx.warn(f"报告选材文件读取失败：{exc}")
    selection = sorted(selection, key=lambda item: (item.get("order", 10**9), item.get("added_at", "")))

    def selected_path(item):
        artifact = by_id.get(item.get("artifact_id"))
        rel = artifact.path if artifact else item.get("path", "")
        path = Path(rel)
        return (ctx.work / path if not path.is_absolute() else path), artifact

    def report_table(path, artifact):
        # A row cap on a channel-wise ERP table can remove entire conditions.
        measured = artifact is not None and artifact.step in {"metrics", "report_metrics"}
        frame = pd.read_csv(path, nrows=None if measured else 100)
        if measured and {"condition", "channel", "window", "mean_uv"} <= set(frame.columns):
            from ..measures.erp import metric_windows
            test["metric_windows"] = metric_windows(ctx.config)
        return frame.astype(object).where(frame.notna(), None)

    figures, metrics, statistics = [], [], []
    parents = []
    for item in selection:
        path, artifact = selected_path(item)
        if artifact and artifact.meta.get("superseded"):
            ctx.warn(f"报告选材已过期，跳过旧版本：{artifact.path}")
            continue
        if artifact:
            parents.append(artifact.artifact_id)
        if not path.exists():
            ctx.warn(f"报告选材缺失：{path}")
            continue
        meta = item.get("meta") or {}
        if meta.get("source_sha256") and meta.get("sha256"):
            if sha256_file(path) != meta["sha256"]:
                raise ValueError(tr("选材在保存后已改变：{name}", name=path.name))
            parents.extend([meta["source_sha256"],meta["sha256"]])
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            figures.append({"path": str(path), "caption": item.get("caption") or item.get("chapter") or path.name,
                            "artifact_id": artifact.artifact_id if artifact else item.get("artifact_id", "")})
        elif path.suffix.lower() == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    metrics.append({str(k): v for k, v in payload.items() if not isinstance(v, (dict, list))} | {"source": path.name})
            except Exception as exc:
                ctx.warn(f"报告 JSON 选材读取失败：{path}: {exc}")
        elif path.suffix.lower() == ".csv":
            try:
                metrics.extend(report_table(path, artifact).to_dict(orient="records"))
            except Exception as exc:
                ctx.warn(f"报告表格选材读取失败：{path}: {exc}")

    # Automatically generated measurements and statistics are part of every
    # report.  User selection controls supplemental figures/tables only; it
    # must never hide the component metrics produced upstream.
    selected_ids = {item.get("artifact_id") for item in selection}
    for artifact in ctx.manifest.artifacts:
        if artifact.meta.get("superseded"):
            continue
        path = ctx.work / artifact.path
        if artifact.kind == "table" and artifact.step in {"metrics", "report_metrics", "stats", "describe_contrast"} \
                and path.exists() and path.suffix.lower() == ".csv":
            # A selected table is rendered in its requested supplemental slot;
            # avoid duplicating it in the automatic metrics section.
            if artifact.artifact_id in selected_ids:
                continue
            try:
                frame = report_table(path, artifact)
                if (artifact.meta or {}).get("source") == "erp_components.json":
                    if component_selection_explicit and not profile.components:
                        continue
                    if profile.components and "component" in frame.columns:
                        allowed = (set(load_erp_components()) if profile.components == ["*"]
                                   else set(profile.components))
                        frame = frame[frame["component"].astype(str).isin(allowed)]
                metrics.extend(frame.to_dict(orient="records"))
                parents.append(artifact.artifact_id)
            except Exception:
                pass
        if artifact.kind == "evoked" and artifact.artifact_id not in selected_ids:
            metrics.append({"condition": artifact.meta.get("condition", ""), "n_trials": artifact.meta.get("n_epochs", ""),
                            "source": artifact.path})
            parents.append(artifact.artifact_id)

    # When no explicit selection exists, retain the historical behavior of
    # including the standard ERP figures.  Once a selection exists, figures
    # are intentionally user-controlled while tables remain automatic above.
    if not selection:
        for artifact in ctx.manifest.artifacts:
            if artifact.meta.get("superseded"):
                continue
            path = ctx.work / artifact.path
            if artifact.kind == "figure" and artifact.step in {"erp", "describe_contrast", "plot_diff_wave", "stats"} and path.exists():
                figures.append({"path": str(path), "caption": path.name, "artifact_id": artifact.artifact_id})
                parents.append(artifact.artifact_id)

    for name in ("stats_anova.csv", "stats_simple_effects.csv", "stats_wide_audit.csv"):
        path = ctx.work / name
        if path.exists():
            try:
                statistics.extend(pd.read_csv(path).head(200).to_dict(orient="records"))
            except Exception:
                ctx.warn(f"统计结果读取失败：{path}")

    signature = {"status": "DRAFT", "doctor": parsed.get("doctor_name", ""), "date": parsed.get("report_date", "")}
    signature_image = parsed.get("report_signature_image")
    if signature_image:
        image = (ctx.work / signature_image).resolve()
        if image.is_relative_to((ctx.work / "report_assets").resolve()) and image.suffix == ".png" and image.is_file():
            signature["image_path"] = str(image)
    conclusion = {"text": parsed.get("report_conclusion", "本报告为草稿，需人工复核内容、选材与导出范围。")}
    if parsed.get("report_auto_observations"):
        conclusion["observed_counts"] = next((a.meta["condition_counts"] for a in reversed(ctx.manifest.artifacts)
                                               if a.kind == "epochs" and a.meta.get("condition_counts")), {})
    bundle = SingleRecordBundle(
        report_id=new_id("REPORT"), job_id=ctx.job_id, profile=profile.to_dict(), identity=identity, test=test,
        figures=figures, metrics=metrics, statistics=statistics,
        conclusion=conclusion, signature=signature,
        trace={"plan_hash": ctx.plan.plan_hash, "config_hash": ctx.config.get("config_hash", object_hash(ctx.config)),
               "artifact_ids": sorted(set(parents)), "input_records": len(records)},
    )
    bundle.freeze()
    bundle_path = ctx.path("report_bundle.json")
    bundle.save(bundle_path)
    bundle_art = ctx.add_artifact("report_bundle", "report_bundle.json", "report", parents=sorted(set(parents)),
                                  meta={"bundle_hash": bundle.bundle_hash, "status": "draft"})
    html_path = ctx.path("report_preview.html")
    render_html(bundle, html_path)
    html_art = ctx.add_artifact("report_preview", "report_preview.html", "report", parents=[bundle_art.artifact_id],
                                meta={"bundle_hash": bundle.bundle_hash})
    out = ctx.path("draft.docx")
    render_bundle(bundle, profile, out)
    report_art = ctx.add_artifact("report", "draft.docx", "report", parents=[bundle_art.artifact_id, html_art.artifact_id],
                                  meta={"status": "draft", "bundle_hash": bundle.bundle_hash,
                                        "config_hash": profile.config_hash})
    return {"artifact": report_art.artifact_id, "bundle_artifact": bundle_art.artifact_id,
            "preview_artifact": html_art.artifact_id, "bundle_hash": bundle.bundle_hash,
            "selected": len(selection), "figures": len(figures), "metrics": len(metrics)}


def _load_job_epochs(ctx: Context):
    """拿当前执行的 epochs：内存、已有产物或直接打开的外部 Epochs。"""
    import mne
    active = ctx.store.active_path(ctx.job_id, "epochs")
    if active:
        aid = ctx.store.active_id(ctx.job_id, "epochs")
        if ctx.state.get("epochs_artifact") != aid:
            ctx.state.update(epochs=mne.read_epochs(active, preload=True, verbose="ERROR"),
                             epochs_artifact=aid)
        return ctx.state["epochs"], aid
    epochs = ctx.state.get("epochs")
    if epochs is not None:
        return epochs, ctx.state.get("epochs_artifact")
    p = ctx.work / "epochs-epo.fif"
    if not p.exists() and (ctx.plan.parsed or {}).get("object_type") == "epochs":
        p = Path(ctx.plan.input_root)
    if not p.exists():
        raise FileNotFoundError(tr("缺少 Epochs：请先执行 build_epochs 或直接打开 Epochs FIF"))
    epochs = mne.read_epochs(p, preload=True, verbose="ERROR")
    ctx.state["epochs"] = epochs
    art = next((a for a in ctx.manifest.artifacts if a.path == "epochs-epo.fif"), None)
    return epochs, (art.artifact_id if art else None)


def step_plot_diff_wave(ctx: Context) -> dict:
    """旧单记录计划的差异波入口，推断交给 Study 的被试级插件。"""
    import matplotlib.pyplot as plt

    epochs, parent = _load_job_epochs(ctx)
    step = next((s for s in ctx.plan.steps if s.name == "plot_diff_wave"), None)
    params = (step.params or {}) if step else {}
    available = _condition_names(epochs)
    chosen = (ctx.config.get("confirmed_intake") or {}).get("contrast", {})
    conds = chosen.get("conditions") or params.get("conditions") or (available if len(available) == 2 else [])
    channel = params.get("channel") or next(
        (c for c in ("Cz", "Pz", "CPz") if c in epochs.ch_names), epochs.ch_names[0])
    if (len(conds) != 2 or len(set(conds)) != 2 or not set(conds).issubset(available)
            or channel not in epochs.ch_names):
        return {"pending_kind": "contrast", "pending_design": "请确认差异波的两个条件和 EEG 通道"}
    erp1 = _condition_epochs(epochs, conds[0]).get_data(picks=[channel])[:, 0, :] * 1e6
    erp2 = _condition_epochs(epochs, conds[1]).get_data(picks=[channel])[:, 0, :] * 1e6
    if not len(erp1) or not len(erp2):
        return {"pending_kind": "contrast", "pending_design": "至少一个条件在复核后没有试次"}
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(epochs.times * 1000, erp1.mean(axis=0) - erp2.mean(axis=0))
    ax.axhline(0, linewidth=.7, color="gray")
    ax.set(xlabel="Time (ms)", ylabel="Difference (µV)", title=chosen.get("name") or f"{channel} · Descriptive")
    fig.tight_layout()
    fig.savefig(ctx.path("difference_wave.png"), dpi=150)
    plt.close(fig)
    art = ctx.add_artifact("figure", "difference_wave.png", "plot_diff_wave",
                           parents=[parent] if parent else None,
                           meta={"channel": channel, "conditions": list(conds),
                                 "n_trials": [len(erp1), len(erp2)], "status": "descriptive_only"})
    return {"artifact": art.artifact_id, "significant_intervals": [], "status": "descriptive_only"}


def step_describe_contrast(ctx):
    import matplotlib.pyplot as plt
    from ..measures.erp import difference_wave
    epochs, parent = _load_job_epochs(ctx)
    args = (ctx.config.get("contrast") or
            next((s.params for s in ctx.plan.steps if s.name == "describe_contrast"), {}))
    chosen = (ctx.config.get("confirmed_intake") or {}).get("contrast")
    if chosen:
        eeg = epochs.copy().pick("eeg", exclude="bads").ch_names
        channel = next((c for c in ("Pz", "Cz", "CPz") if c in eeg), eeg[0])
        args = {"channel": channel, "window_ms": [float(epochs.times[0]*1000), float(epochs.times[-1]*1000)],
                **chosen, **args}
    conds = args.get("conditions", [])
    channel = args.get("channel")
    window = args.get("window_ms")
    if (not isinstance(conds, list) or len(conds) != 2 or not all(isinstance(c, str) for c in conds)
            or conds[0] == conds[1] or not set(conds).issubset(_condition_names(epochs))
            or channel not in epochs.ch_names or not isinstance(window, list)
            or len(window) != 2 or not all(type(x) in (int, float) and np.isfinite(x) for x in window)
            or not epochs.times[0] * 1000 - 1e-6 <= window[0] < window[1] <= epochs.times[-1] * 1000 + 1e-6):
        return {"pending_design": "请确认差异波的两个条件、通道和分段范围内的时间窗（ms）",
                "pending_kind": "contrast"}
    try:
        times,delta,counts,value = difference_wave(epochs,conds,channel,window)
    except ValueError as exc:
        return {"pending_design": str(exc), "pending_kind": "contrast"}
    result = {**({"name": args["name"]} if args.get("name") else {}), "conditions": conds, "channel": channel, "window_ms": window,
              "n_trials": counts, "mean_difference_uv": value}
    tag = new_id("DIFF")
    rel = f"versions/{tag}.csv"
    pd.DataFrame({"time_ms": times, "difference_uv": delta}).to_csv(ctx.path(rel), index=False)
    parents = [parent] if parent else []
    ctx.add_artifact("table", rel, "describe_contrast", parents=parents, meta=result)
    rel = f"versions/{tag}.png"
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(times, delta)
    ax.axvspan(*window, alpha=.15)
    ax.axhline(0, linewidth=.7, color="gray")
    ax.set(xlabel="Time (ms)", ylabel="Difference (µV)", title=args.get("name", channel))
    fig.tight_layout()
    fig.savefig(ctx.path(rel), dpi=150)
    plt.close(fig)
    ctx.add_artifact("figure", rel, "describe_contrast", parents=parents, meta=result)
    return result


def step_inference_pending(ctx):
    return {"pending_design": "推断需要明确分析单位、比较方式、试次配对或随机化依据及校正方案。"}


def step_inspect_wide_stats(ctx: Context) -> dict:
    from shutil import copyfile
    from ..stats.wide_workflow import summarize, write_json

    request = next(s for s in ctx.plan.steps if s.name == "inspect_wide_stats").params["request"]
    evidence = []
    for role, items in (("inputs", request["inputs"]), ("references", list(request["references"].values()))):
        for i, item in enumerate(items):
            source = Path(item["path"])
            rel = f"wide/sources/{role}/{i}/{source.name}"
            path = ctx.path(rel)
            copyfile(source, path)
            if sha256_file(path) != item["sha256"]:
                raise ValueError(tr("{name} 创建计划后已变化，请重新配置", name=source.name))
            ctx.add_artifact("input_table", rel, "inspect_wide_stats", meta={"role": role, "index": i})
            if role == "inputs":
                evidence.append(summarize(path, item, request["options"], bool(request["references"])))
    proposal = {"request_hash": object_hash(request), "options": request["options"],
                "tables": evidence, "reference_audit": bool(request["references"])}
    rel = "wide/design.json"
    write_json(ctx.path(rel), proposal)
    ctx.add_artifact("wide_design", rel, "inspect_wide_stats",
                     parents=[a.artifact_id for a in ctx.manifest.artifacts if a.step == "inspect_wide_stats"])
    ctx.state["wide_design"] = proposal
    return proposal


def step_wide_table_audit(ctx: Context) -> dict:
    from ..stats.wide_workflow import GATE, execute, format_report, plot, write_json

    request = next(s for s in ctx.plan.steps if s.name == "inspect_wide_stats").params["request"]
    review = ctx.store.load_review(ctx.job_id, GATE)
    if (not review or review.decision != "accept"
            or review.proposal["request_hash"] != object_hash(request)):
        raise ValueError(tr("请先核准当前宽表统计配置"))
    spec = request["options"]
    stored = {(a.meta["role"], a.meta["index"]): a for a in ctx.manifest.artifacts
              if a.step == "inspect_wide_stats" and a.kind == "input_table"}

    def load(role, index, item):
        artifact = stored[role, index]
        path = ctx.work / artifact.path
        if sha256_file(path) != artifact.sha256 or artifact.sha256 != item["sha256"]:
            raise ValueError(tr("{name} 的冻结副本校验失败", name=item["name"]))
        return path, artifact.artifact_id

    refs, ref_ids = {}, []
    for i, (key, item) in enumerate(request["references"].items()):
        path, aid = load("references", i, item)
        refs[key] = pd.read_csv(path, encoding="utf-8-sig")
        ref_ids.append(aid)
    entries, audits, parents = [], [], list(ref_ids)
    for i, item in enumerate(request["inputs"]):
        path, aid = load("inputs", i, item)
        parents.append(aid)
        results, comparison = execute(path, item, spec, refs)
        entries.append((item, review.proposal["tables"][i], results))
        audits.append({"file": item["name"], "table": item["table"], "comparison": comparison,
                       "result_rows": {k: len(frame) for k, frame in results.items()}})
        stem = item["table"] or f"table_{i+1:02d}"
        for kind, frame in results.items():
            if "tables" in spec["outputs"]:
                rel = f"wide/{stem}_{kind}.csv"
                frame.to_csv(ctx.path(rel), encoding="utf-8-sig", index=False)
                ctx.add_artifact("table", rel, "wide_table_audit", [aid], {"analysis": kind, "source": item["name"]})
            if "figures" in spec["outputs"]:
                rel = f"wide/{stem}_{kind}.png"
                plot(ctx.path(rel), kind, frame, spec)
                ctx.add_artifact("figure", rel, "wide_table_audit", [aid], {"analysis": kind, "source": item["name"]})
    status = ("passed" if all(a["comparison"]["ok"] for a in audits) else "failed") if refs else "not_requested"
    payload = {"reference_status": status, "request_hash": object_hash(request),
               "options": spec, "tables": audits}
    rel = "wide/summary.json"
    write_json(ctx.path(rel), payload)
    ctx.add_artifact("audit_summary", rel, "wide_table_audit", parents, {"reference_status": status})
    if "report" in spec["outputs"]:
        rel = "wide/significance.docx"
        format_report(ctx.path(rel), spec, entries, status)
        ctx.add_artifact("report", rel, "wide_table_audit", parents)
    if status == "failed":
        raise ValueError(tr("统计已执行，参考核对有差异；详见宽表核对摘要"))
    return payload


from . import trial_review, paradigms

def prepare_study_statistics(ctx):
    spec = ctx.config["study_report"]
    epochs, aid = _load_job_epochs(ctx)
    if len(set(spec["conditions"])) != 2 or set(spec["conditions"]) - set(_condition_names(epochs)):
        raise ValueError("invalid_study_contrast")
    if set(spec.get("channels", ["Cz", "Pz"])) - set(epochs.ch_names):
        raise ValueError("missing_channels")
    for bounds in spec["windows"].values():
        if len(bounds) != 2 or not epochs.times[0] <= bounds[0] < bounds[1] <= epochs.times[-1]:
            raise ValueError("invalid_study_window")
    return {"epochs_id":aid,"protocol":spec}


STEP_REGISTRY: dict[str, Callable[[Context], dict]] = {
    "import_review_epochs": paradigms.import_epochs,
    "paradigm_features": paradigms.features,
    "detect_epoch_artifacts": trial_review.propose,
    "apply_epoch_repairs": trial_review.apply_review,
    "inspect_wide_stats": step_inspect_wide_stats,
    "wide_table_audit": step_wide_table_audit,
    "inspect_input": step_intake,
    "describe_contrast": step_describe_contrast,
    "inference_pending": step_inference_pending,
    "discover_records": step_discover,
    "inspect_events": step_inspect,
    "preprocess": step_preprocess,
    "refilter_raw": step_refilter,
    "build_resting_epochs": step_resting_epochs,
    "detect_artifacts": step_detect_artifacts,
    "ica_review": step_ica,
    "preview_wavelet_eog": step_preview_wavelet_eog,
    "apply_wavelet_eog": step_apply_wavelet_eog,
    "apply_ica": step_apply_ica,
    "build_epochs": step_epochs,
    "compute_erp": step_erp,
    "compute_metrics": step_metrics,
    "run_stats": step_stats,
    "generate_report": step_report,
    "plot_diff_wave": step_plot_diff_wave,
}
