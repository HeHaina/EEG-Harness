# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Deep, read-only intake evidence for heterogeneous records."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..i18n import N_, tr
from ..io.registry import detect_format, open_source


MIN_RECORDING_SECONDS = 5.0

_ALIASES = {
    "fpz": "Fpz", "fp1": "Fp1", "fp2": "Fp2", "fz": "Fz", "f3": "F3", "f4": "F4",
    "f7": "F7", "f8": "F8", "fc1": "FC1", "fc2": "FC2", "cz": "Cz", "c3": "C3",
    "c4": "C4", "p3": "P3", "p4": "P4", "pz": "Pz", "p7": "P7", "p8": "P8",
    "t3": "T7", "t4": "T8", "t5": "P7", "t6": "P8", "o1": "O1", "o2": "O2",
    "oz": "Oz", "a1": "M1", "a2": "M2", "m1": "M1", "m2": "M2",
}
_DEVICE_CHANNEL = re.compile(r"photic|stimerp|packcheck|oi|ref|gnd|batt(?:ery)?|sync", re.I)
DROP_DEVICE = N_("设备或参考通道，建议剔除")
DROP_FLAT = N_("信号平直或无有效采样，建议剔除")
COORD_WARNING = N_("脑电电极位置缺失或无效，请复核定位")
DEFAULT_EVENT_BLACKLIST = {"epoc", "boundary", "65535", "65280", "sess", "cell",
                           "start record", "end record", "fils +", "new segment"}


def normalize_channel_name(name: str) -> str:
    value = re.sub(r"^\s*EEG[ _:-]*", "", str(name), flags=re.I).strip().rstrip(".")
    value = re.sub(r"[ _:-]+(?:REF|LE|RE|A1|A2)$", "", value, flags=re.I)
    return _ALIASES.get(value.casefold(), value)


def channel_type(name, header="eeg"):
    label = re.sub(r"^\s*eeg[ _:-]*", "", name.strip(), flags=re.I).casefold()
    compact = re.sub(r"[\s_:-]+", "", label)
    if _DEVICE_CHANNEL.fullmatch(compact):
        return "misc"
    eog_label = re.sub(r"^\((?:un)?corr(?:ected)?\)", "", compact)
    if eog_label in {"heo", "veo"} or eog_label.startswith(("heog", "veog", "eog")) or re.fullmatch(
            r"(?:lo|so)(?:[12lr]|left|right|upper|lower)?|e[12]", compact):
        return "eog"
    for kind, prefixes in (("ecg", ("ecg", "ekg")), ("emg", ("emg", "chin", "leg")),
                           ("stim", ("sti", "trigger", "status")), ("resp", ("resp",))):
        if compact.startswith(prefixes):
            return kind
    return header


def coordinate_evidence(info):
    names = [name for name, kind in zip(info.ch_names, info.get_channel_types())
             if channel_type(name, kind) == "eeg"]
    indices = {name: i for i, name in enumerate(info.ch_names)}
    xyz = np.array([info["chs"][indices[name]]["loc"][:3] for name in names])
    located = []
    if not names:
        status = "missing"
    elif np.isnan(xyz).all():
        status = "all_nan"
    elif np.allclose(xyz, 0, atol=1e-9):
        status = "all_zero"
    else:
        valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 1e-9)
        if not valid.any():
            status = "missing"
        elif valid.sum() > 1 and np.ptp(xyz[valid], axis=0).max() < 1e-9:
            status = "coincident"
        else:
            located = [name for name, ok in zip(names, valid) if ok]
            status = "valid" if valid.all() else "partial"
    return {"coord_status": status, "located_channels": located,
            "unmatched_channels": [name for name in names if name not in located]}


def apply_selected_montage(info, config):
    import mne

    if "montage" in config:
        montage = mne.channels.make_standard_montage(config["montage"])
    else:
        montage = mne.channels.make_dig_montage(ch_pos=config["positions"], coord_frame="head")
    lookup = {normalize_channel_name(n).casefold(): n for n in montage.ch_names}
    aliases = {n: lookup[key] for n in info.ch_names
               if (key := normalize_channel_name(n).casefold()) in lookup}
    if not aliases:
        raise ValueError(tr("所选定位模板没有匹配的导联"))
    info.set_montage(montage, match_case=False, match_alias=aliases, on_missing="ignore")
    return {**coordinate_evidence(info), "coord_source": config.get("montage", "custom")}


_FRONTAL_LANDMARKS = frozenset({"fp1", "fp2", "fpz", "fz", "af3", "af4", "f3", "f4"})
_OCCIPITAL_LANDMARKS = frozenset({"o1", "o2", "oz", "poz", "pz", "p3", "p4"})
_LEFT_LANDMARKS = frozenset({"c3", "f3", "p3", "t7", "t3", "fp1", "o1", "fc3", "cp3"})
_RIGHT_LANDMARKS = frozenset({"c4", "f4", "p4", "t8", "t4", "fp2", "o2", "fc4", "cp4"})


def normalize_montage_orientation(info) -> str | None:
    """Detect and rigidly correct 180-deg Z-rotated LPS sensor coordinates (e.g. Neuroscan Curry .dpa) to MNE RAS.

    In MNE head coordinates (RAS): +X = Right (C4 > C3), +Y = Anterior/Nose (Fp1/Fz > O1/Oz), +Z = Superior.
    Returns the applied transform name (e.g. 'lps_to_ras_180z') or None if already RAS / undetermined.
    """
    front_y: list[float] = []
    occ_y: list[float] = []
    left_x: list[float] = []
    right_x: list[float] = []
    for ch in info["chs"]:
        loc = ch["loc"][:3]
        if not np.isfinite(loc).all() or float(np.linalg.norm(loc)) < 1e-6:
            continue
        key = normalize_channel_name(ch["ch_name"]).replace(" ", "").casefold()
        if key in _FRONTAL_LANDMARKS:
            front_y.append(float(loc[1]))
        if key in _OCCIPITAL_LANDMARKS:
            occ_y.append(float(loc[1]))
        if key in _LEFT_LANDMARKS:
            left_x.append(float(loc[0]))
        if key in _RIGHT_LANDMARKS:
            right_x.append(float(loc[0]))
    if not (front_y and occ_y and left_x and right_x):
        return None
    ap_flipped = float(np.mean(front_y)) < float(np.mean(occ_y)) - 0.02
    lr_flipped = float(np.mean(right_x)) < float(np.mean(left_x)) - 0.02
    if ap_flipped and lr_flipped:
        # Exact rigid 180-degree rotation around Z-axis (LPS -> RAS), preserving handedness.
        for ch in info["chs"]:
            loc = ch["loc"]
            if np.isfinite(loc[:3]).all() and float(np.linalg.norm(loc[:3])) >= 1e-6:
                loc[0] = -loc[0]
                loc[1] = -loc[1]
        with info._unlock():
            for d in (info.get("dig") or []):
                r = d.get("r")
                if r is not None and len(r) >= 2 and np.isfinite(r[:3]).all():
                    r[0] = -r[0]
                    r[1] = -r[1]
        return "lps_to_ras_180z"
    return None


def ensure_eeg_montage(info):
    """Preserve measured coordinates (normalizing LPS->RAS if needed) and use standard positions only as a fallback."""
    import mne
    transform = normalize_montage_orientation(info)
    result = coordinate_evidence(info)
    if transform:
        result["coord_transform"] = transform
    if result["located_channels"]:
        return result
    names = result["unmatched_channels"]
    montage = mne.channels.make_standard_montage("standard_1020")
    lookup = {name.casefold(): name for name in montage.ch_names}
    aliases = {}
    for name in names:
        key = normalize_channel_name(name).replace(" ", "").casefold()
        if key in lookup:
            aliases[name] = lookup[key]
    if aliases and len(aliases) * 2 >= len(names):
        info.set_montage(montage, match_case=False, match_alias=aliases, on_missing="ignore")
        result = coordinate_evidence(info)
        result["coord_source"] = "standard_1020"
    return result


def _flat_recording(raw, index, initial, stop):
    """A quiet opening segment alone is insufficient to recommend removal."""
    reference = initial[0] if initial.size else None
    for start in range(stop, raw.n_times, 65536):
        values = raw.get_data(picks=[index], start=start, stop=min(start + 65536, raw.n_times))[0]
        finite = values[np.isfinite(values)]
        if finite.size:
            if reference is None:
                reference = finite[0]
            if np.any(finite != reference):
                return False
    return True


def _health(raw, sample_seconds: float = 10.0) -> list[dict[str, Any]]:
    sfreq = float(raw.info["sfreq"])
    stop = min(raw.n_times, max(1, int(round(sample_seconds * sfreq))))
    data = raw.get_data(start=0, stop=stop)
    rows = []
    for i, (name, header) in enumerate(zip(raw.ch_names, raw.get_channel_types())):
        values = np.asarray(data[i], dtype=float)
        finite = np.isfinite(values)
        finite_values = values[finite]
        variance = float(np.var(finite_values)) if finite_values.size else float("nan")
        kind = channel_type(name, header)
        flat = ((not finite_values.size or np.ptp(finite_values) == 0)
                and _flat_recording(raw, i, finite_values, stop))
        device = _DEVICE_CHANNEL.fullmatch(re.sub(r"[ _:-]+", "", normalize_channel_name(name)))
        reason = DROP_DEVICE if device else DROP_FLAT if flat else None
        rows.append({"name": name, "normalized": normalize_channel_name(name),
                     "kind": kind, "n_samples": int(values.size),
                     "finite_fraction": float(finite.mean()) if values.size else 0.0,
                     "nan_or_inf": bool((~finite).any()), "variance": variance,
                     "flat": bool(flat), "drop_reason": reason,
                     "recommended_action": "drop" if reason else "keep"})
    return rows


def _raw_events(raw) -> dict[str, dict[str, int]]:
    events = {"annotations": Counter()}
    for description in raw.annotations.description:
        text = str(description).strip()
        if text.casefold() not in DEFAULT_EVENT_BLACKLIST:
            events["annotations"][text] += 1
    try:
        import mne
        for name in raw.ch_names:
            if channel_type(name, raw.get_channel_types(picks=[name])[0]) != "stim":
                continue
            values = mne.find_events(raw, stim_channel=name, shortest_event=1, verbose="ERROR")
            events[f"stim:{name}"] = Counter(str(int(code)) for code in values[:, 2])
    except Exception:
        pass
    return {name: dict(counts) for name, counts in events.items() if counts}


def _sample_channel_window(raw, max_samples: int = 30000) -> tuple[np.ndarray, float]:
    """Sample representative samples across the recording without loading full huge arrays into RAM."""
    n_times = int(raw.n_times)
    sfreq = float(raw.info["sfreq"])
    if n_times <= 0 or sfreq <= 0:
        return np.zeros((len(raw.ch_names), 0), dtype=float), 0.0
    if n_times <= max_samples:
        return np.asarray(raw.get_data(start=0, stop=n_times), dtype=float), n_times / sfreq
    chunk = max(1, max_samples // 3)
    starts = sorted({0, max(0, (n_times - chunk) // 2), max(0, n_times - chunk)})
    parts = [np.asarray(raw.get_data(start=s, stop=min(n_times, s + chunk)), dtype=float) for s in starts]
    return np.concatenate(parts, axis=1), n_times / sfreq


def assess_signal_quality(
    raw,
    *,
    config: dict[str, Any] | None = None,
    sample_seconds: float = 30.0,
) -> dict[str, Any]:
    """Three-tier physical signal QC and unit calibration gate before filtering/ICA.

    Never mutates the input file. Checks:
    - recording_too_short (< 5.0 s effective duration or insufficient samples)
    - flatline_recording (>= 50% flat EEG channels or < 2 live EEG channels); partial flat flagged non-fatally
    - extreme_amplitude_saturation (>= 50% EEG saturated or DC-removed median AC-RMS > 0.5 V)
    - unit_calibration_required (1 mV - 500 mV scale offset or >= 10 mV DC offset before highpass/DC removal)
    """
    cfg = config or {}
    sfreq = float(raw.info["sfreq"]) if raw.info.get("sfreq") else 0.0
    n_times = int(getattr(raw, "n_times", 0))
    duration_s = (n_times / sfreq) if sfreq > 0 else 0.0
    bad_ann_s = 0.0
    try:
        for desc, dur in zip(raw.annotations.description, raw.annotations.duration):
            if str(desc).upper().startswith("BAD"):
                bad_ann_s += max(0.0, float(dur or 0.0))
    except Exception:
        pass
    effective_duration_s = max(0.0, duration_s - min(duration_s, bad_ann_s))

    ch_names = list(raw.ch_names)
    ch_types = list(raw.get_channel_types())
    bads = set(raw.info.get("bads") or [])
    eeg_indices = [
        i for i, (name, header) in enumerate(zip(ch_names, ch_types))
        if header == "eeg" or channel_type(name, header) == "eeg"
    ]

    max_samples = max(256, int(round(max(sample_seconds, 10.0) * max(sfreq, 1.0))))
    max_samples = min(max_samples, 60000)
    data, _ = _sample_channel_window(raw, max_samples=max_samples)

    flat_channels: list[str] = []
    live_stats: list[dict[str, Any]] = []
    saturated_channels: list[str] = []
    nonfinite_channels: list[str] = []

    cal = cfg.get("calibration") or {}
    cal_scale = float(cal.get("scale_factor") or 1.0)
    cal_remove_dc = bool(cal.get("remove_dc"))

    for idx in eeg_indices:
        name = ch_names[idx]
        values = np.asarray(data[idx], dtype=float) if data.shape[1] else np.zeros(0, dtype=float)
        if cal_scale != 1.0:
            values = values * cal_scale
        finite_mask = np.isfinite(values)
        if not finite_mask.all():
            nonfinite_channels.append(name)
        finite = values[finite_mask]
        if finite.size == 0:
            flat_channels.append(name)
            continue
        if cal_remove_dc:
            finite = finite - float(np.median(finite))
        ptp = float(np.ptp(finite))
        std = float(np.std(finite))
        is_flat = (ptp == 0.0 or std < 1e-12) and _flat_recording(raw, idx, finite, min(n_times, max_samples))
        if is_flat:
            flat_channels.append(name)
            continue
        if name in bads:
            continue
        dc_offset = float(np.median(finite))
        raw_med_abs = float(np.median(np.abs(finite)))
        ac = finite - float(np.mean(finite))
        ac_rms = float(np.sqrt(np.mean(ac * ac)))
        ac_med_abs = float(np.median(np.abs(ac)))
        ac_p99 = float(np.percentile(np.abs(ac), 99))
        max_abs = float(np.max(np.abs(finite)))
        is_sat = ac_rms > 0.5 or ac_p99 > 1.0 or (max_abs > 5.0 and ac_rms > 0.25)
        if is_sat:
            saturated_channels.append(name)
        live_stats.append({
            "name": name,
            "dc_offset": dc_offset,
            "raw_med_abs": raw_med_abs,
            "ac_rms": ac_rms,
            "ac_med_abs": ac_med_abs,
            "saturated": is_sat,
        })

    n_eeg = len(eeg_indices)
    live_names = [row["name"] for row in live_stats]
    median_ac_rms = float(np.median([r["ac_rms"] for r in live_stats])) if live_stats else 0.0
    median_ac_abs = float(np.median([r["ac_med_abs"] for r in live_stats])) if live_stats else 0.0
    median_dc_abs = float(np.median([abs(r["dc_offset"]) for r in live_stats])) if live_stats else 0.0
    sat_ratio = (len(saturated_channels) / len(live_stats)) if live_stats else 0.0
    flat_ratio = (len(flat_channels) / n_eeg) if n_eeg else 1.0

    blocking_codes: list[str] = []
    warnings: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    min_samples = max(32, round(sfreq * MIN_RECORDING_SECONDS)) if sfreq > 0 else 32
    if effective_duration_s < MIN_RECORDING_SECONDS - 1e-6 or n_times < min_samples:
        msg = tr(
            "recording_too_short：有效时长 {dur} s 小于 5.0 s（或采样点数不足），禁止进入滤波或 ICA。",
            dur=f"{effective_duration_s:.2f}",
        )
        blocking_codes.append("recording_too_short")
        issues.append({"code": "recording_too_short", "severity": "error", "message": msg})

    if n_eeg == 0 or flat_ratio >= 0.5 or len(live_names) < 2:
        msg = tr(
            "flatline_recording：全平/死信号 EEG 导联占比 {flat}/{total}，有效存活导联 {live} 个，禁止继续处理。",
            flat=len(flat_channels), total=n_eeg, live=len(live_names),
        )
        blocking_codes.append("flatline_recording")
        issues.append({"code": "flatline_recording", "severity": "error", "message": msg})
    elif flat_channels:
        msg = tr(
            "局部坏导（{count} 个平线导联）：{channels}；建议在入场或预处理中剔除/插值，不误杀整条记录。",
            count=len(flat_channels),
            channels=", ".join(flat_channels[:10]) + (" ..." if len(flat_channels) > 10 else ""),
        )
        warnings.append({"code": "partial_flat_channels", "channels": flat_channels, "message": msg})
        issues.append({"code": "partial_flat_channels", "severity": "warning", "channels": flat_channels, "message": msg})

    if nonfinite_channels:
        msg = tr(
            "信号含 NaN/Inf 坏值（{count} 导）：{channels}",
            count=len(nonfinite_channels),
            channels=", ".join(nonfinite_channels[:8]),
        )
        warnings.append({"code": "nonfinite_signal", "channels": nonfinite_channels, "message": msg})
        issues.append({"code": "nonfinite_signal", "severity": "warning", "channels": nonfinite_channels, "message": msg})

    suggested_scale_factor: float | None = None
    suggested_actions: list[str] = []

    window_rms = []
    if live_stats and (sat_ratio >= 0.5 or median_ac_rms > 0.5):
        msg = tr(
            "extreme_amplitude_saturation：信号幅值严重爆表（超量程 {sat}/{live} 导，去直流中位 AC-RMS={rms} V），禁止污染 ICA。",
            sat=len(saturated_channels), live=len(live_stats), rms=f"{median_ac_rms:.3g}",
        )
        blocking_codes.append("extreme_amplitude_saturation")
        issues.append({"code": "extreme_amplitude_saturation", "severity": "error", "message": msg})
    elif live_stats:
        cal = cfg.get("calibration") or {}
        dc_verified = bool(cal.get("dc_verified") or cfg.get("dc_offset_verified") or float(raw.info.get("highpass") or 0.0) >= 0.1)
        scale_exception = 1e-3 <= median_ac_rms <= 0.5 or 1e-3 <= median_ac_abs <= 0.5
        dc_exception = median_dc_abs >= 0.01 and not dc_verified
        if scale_exception or dc_exception:
            blocking_codes.append("unit_calibration_required")
            # The three noncontiguous samples may have different DC levels.
            # Keep the gate closed until the actual filtered signal passes QC.
            if scale_exception and n_times > max_samples and not nonfinite_channels:
                live = [idx for idx in eeg_indices if ch_names[idx] in live_names]
                for window in np.split(data[live], 3, axis=1):
                    window_rms.append(float(np.median(np.std(window, axis=1))) * abs(cal_scale))
            if window_rms and max(window_rms) < 1e-3:
                suggested_actions.append("verify_highpass")
                msg = tr("跨采样窗基线漂移，窗内交流幅值低于校准阈值。保留原单位，须在工作区高通后复核幅值。")
            elif scale_exception:
                suggested_scale_factor = 0.001
                suggested_actions.append("apply_unit_scale_0.001")
                msg = tr(
                    "unit_calibration_required：检测到异常物理量级（去直流中位 AC-RMS={rms_mv} mV / 中位幅值={med_mv} mV，疑似毫伏级增益或单位未换算 ×1000），请核对采集单位/缩放比例后校准，禁止静默按 µV 进入 ICA。",
                    rms_mv=f"{median_ac_rms * 1e3:.2f}", med_mv=f"{median_ac_abs * 1e3:.2f}",
                )
            else:
                suggested_actions.append("verify_dc_removal")
                msg = tr(
                    "unit_calibration_required：检测到超大直流偏置（中位 DC={dc_mv} mV），未去直流前幅值异常；请启用工作区副本去直流或高通滤波验证，恢复生理范围后再继续 ICA。",
                    dc_mv=f"{median_dc_abs * 1e3:.2f}",
                )
            issues.append({"code": "unit_calibration_required", "severity": "calibration", "message": msg})

    status = "ok"
    if any(c in {"recording_too_short", "flatline_recording", "extreme_amplitude_saturation"} for c in blocking_codes):
        status = "blocked"
    elif "unit_calibration_required" in blocking_codes:
        status = "calibration_required"
    elif warnings:
        status = "warning"

    return {
        "ok": not blocking_codes,
        "status": status,
        "blocking_codes": blocking_codes,
        "warnings": warnings,
        "issues": issues,
        "duration_s": round(duration_s, 4),
        "effective_duration_s": round(effective_duration_s, 4),
        "sfreq": sfreq,
        "n_times": n_times,
        "n_eeg": n_eeg,
        "flat_channels": flat_channels,
        "recommended_bad_channels": list(dict.fromkeys([*flat_channels, *nonfinite_channels])),
        "live_eeg_count": len(live_names),
        "saturated_channels": saturated_channels,
        "median_ac_rms_v": median_ac_rms,
        "window_ac_rms_v": window_rms,
        "median_ac_uv": median_ac_rms * 1e6,
        "median_dc_abs_v": median_dc_abs,
        "suggested_scale_factor": suggested_scale_factor,
        "suggested_actions": suggested_actions,
    }


def profile_source(source, path: str | Path | None = None, sample_seconds: float = 10.0) -> dict[str, Any]:
    path = str(path or getattr(source, "path", ""))
    evidence: dict[str, Any] = {"path": path, "format": getattr(source, "format", "unknown"),
                                "issues": [], "event_sources": {}, "channels": []}
    try:
        if hasattr(source, "metadata"):
            evidence.update({k: v for k, v in source.metadata().items() if k not in {"path", "format"}})
        raw = source.raw() if hasattr(source, "raw") else source
        evidence.update({"sfreq": float(raw.info["sfreq"]), "n_channels": len(raw.ch_names),
                         "n_samples": int(raw.n_times),
                         "duration_s": float(raw.n_times / raw.info["sfreq"])})
        evidence.update(coordinate_evidence(raw.info))
        if evidence["coord_status"] != "valid":
            evidence["issues"].append({"kind": "coordinates", "message": COORD_WARNING})
        evidence["channels"] = _health(raw, sample_seconds)
        evidence["event_sources"] = _raw_events(raw)
        qc = assess_signal_quality(raw, sample_seconds=max(sample_seconds, 10.0))
        evidence["signal_quality"] = qc
        for qc_issue in qc.get("issues") or []:
            if qc_issue.get("code") in {"recording_too_short", "flatline_recording", "extreme_amplitude_saturation", "unit_calibration_required"}:
                evidence["issues"].append({"kind": qc_issue["code"], "severity": qc_issue.get("severity"), "message": qc_issue["message"]})
    except Exception as exc:
        evidence["issues"].append({"kind": "read_error", "message": f"{type(exc).__name__}: {exc}"})
    if any(row.get("nan_or_inf") and not row["flat"] for row in evidence["channels"]):
        evidence["issues"].append({"kind": "nonfinite", "message": "信号含 NaN/Inf；需标记坏段或人工复核"})
    if any(row.get("flat") for row in evidence["channels"]):
        evidence["issues"].append({"kind": "flat_channel", "message": "存在零方差或平直通道"})
    eeg = [row for row in evidence["channels"] if row.get("kind") == "eeg"]
    normalized = [row["normalized"].casefold() for row in eeg]
    evidence["channel_signature"] = sorted(normalized)
    evidence["event_signature"] = {key: sorted(value) for key, value in evidence["event_sources"].items()}
    fingerprint_body = {"channels": evidence["channel_signature"], "sfreq": round(float(evidence.get("sfreq", 0)), 6),
                        "events": evidence["event_signature"], "format": evidence["format"]}
    evidence["schema_fingerprint"] = "SCH-" + hashlib.sha256(repr(fingerprint_body).encode()).hexdigest()[:16]
    evidence["suggested_rule"] = {
        "rename": {row["name"]: row["normalized"] for row in evidence["channels"]
                   if row["name"] != row["normalized"] and row["kind"] == "eeg"},
        "drop": [row["name"] for row in evidence["channels"] if row["recommended_action"] == "drop"],
        "event_source": max(evidence["event_sources"], key=lambda key: sum(evidence["event_sources"][key].values()), default="annotations"),
    }
    return evidence


def profile_file(path: str | Path, *, sample_seconds: float = 10.0) -> dict[str, Any]:
    source = open_source(path, preload=False)
    try:
        return profile_source(source, path, sample_seconds)
    finally:
        if hasattr(source,"close"):source.close()


def _adjacent_events(events, sfreq):
    """Summarize successive distinct samples, without inferring trial roles or ordering ties."""
    from itertools import groupby

    intervals = {}
    previous = None
    ambiguous = 0
    for sample, group in groupby(events, key=lambda item: item[0]):
        labels = {code for _, code in group}
        if len(labels) != 1:
            ambiguous += 1
            previous = None
            continue
        code = labels.pop()
        if previous is not None:
            last_sample, last_code = previous
            delta = sample - last_sample
            pair = intervals.setdefault((last_code, code), [0, delta, delta])
            pair[0] += 1
            pair[1] = min(pair[1], delta)
            pair[2] = max(pair[2], delta)
        previous = sample, code
    ordered = sorted(intervals.items(), key=lambda item: -item[1][0])
    pairs = [{"from": first, "to": second, "count": count,
              "min_ms": round(lo * 1000 / sfreq, 6), "max_ms": round(hi * 1000 / sfreq, 6)}
             for (first, second), (count, lo, hi) in ordered[:32]]
    return {"pairs": pairs, "omitted_pairs": len(ordered) - len(pairs), "ambiguous_samples": ambiguous}


def intake_profile_v2(inspections, claims=None, *, handle_registry=None):
    """Project readable raw inputs into cohort evidence safe to send to a model."""
    import mne
    from collections import Counter
    from ..io.registry import read_raw
    from ..pipeline.intake import streams
    from ..agent.intent import assert_redacted_payload

    standard = {ch.casefold(): ch for ch in mne.channels.make_standard_montage("standard_1020").ch_names}
    from ..agent.intent import _STANDARD_CHANNEL_SET
    standard.update(_STANDARD_CHANNEL_SET)
    # Standard non-scalp / physiological / reference channel labels are never PII;
    # keeping them unredacted prevents models from confusing CB1/CB2 with M1/M2.
    for std_aux in (
        "M1", "M2", "A1", "A2", "CB1", "CB2",
        "HEO", "VEO", "HEOG", "VEOG", "EOG",
        "EKG", "ECG", "EMG", "Trigger", "Status", "RESP",
    ):
        standard.setdefault(std_aux.casefold(), std_aux)
    aliases = {"channel": {}, "event": {}}
    def display(kind, label):
        if kind == "channel" and label.casefold() in standard:
            return standard[label.casefold()]
        if kind == "channel" and re.fullmatch(r"STI[ _]?\d{1,3}", label, re.I):
            return label.upper()
        if kind == "event" and re.fullmatch(r"[0-9]+", label):
            return label
        table = aliases[kind]
        return table.setdefault(label, ("CH_CUSTOM_" if kind == "channel" else "EV_TEXT_") + str(len(table) + 1))

    records = []
    for index, item in enumerate(inspections, 1):
        row = {"record": f"REC-{index}", "status": item["status"], "object_type": item.get("object_type")}
        if handle_registry is not None:
            row.update(handle_registry.topology(item["path"]))
        if item["status"] == "missing_companion":
            suffixes = {Path(name).suffix.lower() for name in item.get("companions", [])}
            row["companion_extensions"] = sorted(suffixes & {".dpa", ".dpo", ".ceo", ".cef", ".vmrk", ".eeg"})
            if Path(item["path"]).suffix.lower() == ".cdt" and ".dpa" not in suffixes:
                row["missing_extensions"] = [".dpa"] if ".dpo" in suffixes else [".dpa", ".dpo"]
        records.append(row)
        if item["status"] != "readable" or item.get("object_type") != "raw":
            continue
        with read_raw(item["path"], preload=False) as raw:
            roles = []
            by_role: dict[str, list[str]] = {
                "scalp": [], "mastoid": [], "no_coordinates": [], "auxiliary": [], "suspected_trigger": [],
            }
            for ch, kind, info in zip(raw.ch_names, raw.get_channel_types(), raw.info["chs"]):
                role = channel_role(ch, kind, info["loc"][:3])
                shown = display("channel", ch)
                roles.append({"channel": shown, "role": role})
                by_role.setdefault(role, []).append(shown)
            sources = streams(raw, item["path"])
            src = next((key for key in ("bids:events.tsv", "annotations", *sources) if sources.get(key)), "annotations")
            counts = Counter(display("event", str(code)) for code, _ in sources[src])
            bookkeeping = {key for key, n in counts.items() if key.isdigit() and int(key) >= 800000 and n == 1}
            experimental = sorted((int(sample), display("event", str(code))) for code, sample in sources[src]
                                  if display("event", str(code)) not in bookkeeping
                                  and str(code).casefold() not in DEFAULT_EVENT_BLACKLIST)
            samples = [sample for sample, _ in experimental]
            row["adjacent_events"] = _adjacent_events(experimental, raw.info["sfreq"])
            intervals = np.diff(samples) * (1000.0 / raw.info["sfreq"])
            coordinates = coordinate_evidence(raw.info)
            row.update(total_experimental_events=len(samples), eventless_continuous=not samples,
                       isi_summary_ms=dict(zip(("min", "median", "p95"), map(float, np.percentile(intervals, (0, 50, 95))))) if intervals.size else {},
                       coord_status=coordinates["coord_status"],
                       pre_filtered_lowpass_hz=raw.info.get("lowpass"))
            qc = (item.get("metadata") or {}).get("signal_quality") or {}
            if not qc:
                try:
                    qc = assess_signal_quality(raw, sample_seconds=10.0)
                except Exception:
                    qc = {}
            dc_only = (
                qc.get("blocking_codes") == ["unit_calibration_required"]
                and qc.get("suggested_actions") == ["verify_dc_removal"]
            )
            row.update(
                channels=roles,
                n_channels=len(roles),
                scalp_count=len(by_role["scalp"]),
                n_eeg_channels=raw.get_channel_types().count("eeg"),
                n_located=len(coordinates["located_channels"]),
                mastoid_channels=by_role["mastoid"],
                no_position_channels=by_role["no_coordinates"],
                aux_channels=by_role["auxiliary"],
                trigger_channels=by_role["suspected_trigger"],
                sfreq=float(raw.info["sfreq"]),
                duration_s=raw.n_times / raw.info["sfreq"],
                event_histogram=dict(counts),
                bookkeeping_candidates=[key for key, n in counts.items() if key.isdigit() and int(key) >= 800000 and n == 1],
                qc_status=qc.get("status", "unknown"),
                qc_blocking_codes=list(qc.get("blocking_codes") or []),
                dc_only_blocking=bool(dc_only),
                baseline_drift=qc.get("suggested_actions") == ["verify_highpass"],
                dc_offset_mv=round(float(qc.get("median_dc_abs_v") or 0.0) * 1000.0, 2) if qc.get("median_dc_abs_v") else 0.0,
            )
            row["claim_differences"] = {key: {"declared": value, "measured": row[key]} for key, value in (claims or {}).items()
                                        if key in {"n_channels", "sfreq"} and type(value) in (int, float) and value != row[key]}
    readable = [row for row in records if "channels" in row]
    drift = {key: sorted({r[key] for r in readable}) for key in ("n_channels", "sfreq", "duration_s") if len({r[key] for r in readable}) > 1}
    if len(readable) >= 2:
        union_chs = sorted({c["channel"] for r in readable for c in r["channels"]})
        missing_map = {}
        for r in readable:
            have = {c["channel"] for c in r["channels"]}
            miss = [ch for ch in union_chs if ch not in have]
            if miss:
                missing_map[r["record"]] = miss
        if missing_map:
            drift["missing_channels_by_record"] = missing_map
    groups = {tuple(sorted(row["event_histogram"])) for row in readable}
    if len(groups) > 1:
        drift["event_sets"] = sorted(map(list, groups))
    profile = {"version": 2, "records": records, "drift": drift}
    assert_redacted_payload(profile)
    return profile, aliases


def channel_role(name, header, xyz):
    label = normalize_channel_name(name).upper()
    if label in {"M1", "M2"}:
        return "mastoid"
    if channel_type(name, header) == "stim":
        return "suspected_trigger"
    if channel_type(name, header) != "eeg":
        return "auxiliary"
    if label in {"CB1", "CB2"} or not np.isfinite(xyz).all() or not np.any(xyz):
        return "no_coordinates"
    return "scalp"
