# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""ERP measurements. Data stay in the local process; amplitudes use µV."""
from __future__ import annotations

import math
from importlib.metadata import version

import numpy as np

from ..i18n import tr
from .window_rules import window_slice


def metric_windows(config):
    return config.get("metric_windows") or {"early": (0.0, 0.3), "late": (0.3, 0.6)}


def channel_window_means(data_uv, channels, times, windows):
    """Use the same inclusive sample masks for pipeline and saved ERP measurements."""
    masks = {name: (times >= lo) & (times <= hi) for name, (lo, hi) in windows.items()}
    for index, channel in enumerate(channels):
        for name, mask in masks.items():
            if mask.any():
                yield channel, name, float(data_uv[index, mask].mean())


def names(values) -> bool:
    return (isinstance(values, list) and bool(values)
            and all(isinstance(v, str) and v.strip() and v == v.strip() for v in values)
            and len(set(values)) == len(values))


def fields(value, required, optional=()):
    if not isinstance(value, dict) or set(required) - set(value) or set(value) - set(required) - set(optional):
        raise ValueError(tr("需要字段 {required}，可选 {optional}", required=", ".join(required), optional=", ".join(optional)))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def measure_spec(value):
    fields(value, ("conditions", "rois", "windows"),
           ("kind", "method", "window_rule", "min_trials", "bad_channel_policy", "polarity", "peak"))
    spec = {"kind": "erp", "method": "mean", "window_rule": "nearest_closed",
            "min_trials": 15, "bad_channel_policy": "use_interpolated", **value}
    if spec["kind"] != "erp":
        raise ValueError(tr("当前测量插件支持 ERP"))
    rois, windows = spec["rois"], spec["windows"]
    if (not names(spec["conditions"]) or not isinstance(rois, dict)
            or not names(list(rois)) or not all(names(channels) for channels in rois.values())):
        raise ValueError(tr("条件、ROI 名称及导联列表必须非空且不重复"))
    if not isinstance(windows, list) or not windows:
        raise ValueError(tr("请提供命名时间窗（ms）"))
    for window in windows:
        fields(window, ("name", "ms"))
        bounds = window["ms"]
        if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(number, bounds))
                or bounds[0] >= bounds[1]):
            raise ValueError(tr("时间窗必须是递增的两个有限数值（ms）"))
    if not names([w["name"] for w in windows]):
        raise ValueError(tr("时间窗名称必须非空且不重复"))
    if type(spec["min_trials"]) is not int or spec["min_trials"] < 1:
        raise ValueError(tr("min_trials 必须为正整数"))
    if spec["bad_channel_policy"] not in ("use_interpolated", "drop_from_roi", "stop"):
        raise ValueError(tr("未知坏道处理方式"))
    if spec["window_rule"] not in ("nearest_closed", "legacy_tf_outward", "inside_closed"):
        raise ValueError(tr("未知时间窗规则"))
    if spec["method"] not in ("mean", "area", "peak", "peak_latency"):
        raise ValueError(tr("未知 ERP 测量方法"))
    if spec["method"] in ("peak", "peak_latency"):
        if spec.get("polarity") not in ("neg", "pos"):
            raise ValueError(tr("峰值需要确认极性 neg 或 pos"))
        options = spec.get("peak", {})
        fields(options, (), ("roi_order", "local_k", "flag_edge"))
        peak = {"roi_order": "average_then_peak", "local_k": 0, "flag_edge": True, **options}
        if (peak["roi_order"] not in ("average_then_peak", "per_channel_then_average")
                or type(peak["local_k"]) is not int or peak["local_k"] < 0
                or type(peak["flag_edge"]) is not bool):
            raise ValueError(tr("峰值选项无效"))
        spec["peak"] = peak
    elif "polarity" in spec or "peak" in spec:
        raise ValueError(tr("极性及峰值选项只适用于峰值测量"))
    return {**spec, "windows": sorted(windows, key=lambda w: w["name"]),
            "rois": {roi: sorted(channels) for roi, channels in sorted(rois.items())},
            "conditions": sorted(spec["conditions"])}


def measure_wave(times, wave, bounds, spec):
    use = window_slice(times, bounds, spec["window_rule"])
    time, signal = times[use], np.asarray(wave)[:, use]
    method = spec["method"]
    result = {"t_start_ms": float(time[0]), "t_end_ms": float(time[-1]),
              "value": None, "latency_ms": None, "unit": "µV", "flags": []}
    if method == "mean":
        result["value"] = float(signal.mean())
    elif method == "area":
        from scipy.integrate import trapezoid
        result["value"] = float(trapezoid(signal.mean(axis=0), time))
        result["unit"] = "µV·ms"
    else:
        options = spec["peak"]
        if options["roi_order"] == "average_then_peak":
            signal = signal.mean(axis=0, keepdims=True)
        k = options["local_k"]
        indices = []
        for row in signal:
            score = row if spec["polarity"] == "pos" else -row
            eligible = [i for i in range(k, len(time) - k)
                        if k == 0 or (np.all(score[i] > score[i-k:i])
                                      and np.all(score[i] > score[i+1:i+k+1]))]
            if not eligible:
                result["flags"].append("no_local_peak")
                return result
            indices.append(max(eligible, key=lambda i: score[i]))
        if options["flag_edge"] and any(i in (0, len(time) - 1) for i in indices):
            result["flags"].append("edge_peak")
        result["latency_ms"] = float(time[indices].mean())
        if method == "peak":
            result["value"] = float(signal[np.arange(len(signal)), indices].mean())
        else:
            result.update(value=result["latency_ms"], unit="ms")
    return result


def available_conditions(epochs):
    from ..pipeline.overlap_epochs import list_conditions
    return sorted(list_conditions(epochs))


def select_condition(epochs, condition):
    if condition not in available_conditions(epochs):
        return epochs[[]]
    from ..pipeline.overlap_epochs import MEMBERSHIP_COLUMN, metadata_column, select_condition_epochs
    if metadata_column(epochs, MEMBERSHIP_COLUMN) is not None:
        return select_condition_epochs(epochs, condition)
    return epochs[np.flatnonzero(epochs.events[:, 2] == epochs.event_id[condition])]


def difference_wave(epochs, ordered, channel, window_ms):
    """Unscaled, descriptive A minus B; never interpolate or infer a missing cell."""
    groups = [select_condition(epochs, c).get_data(picks=[channel])[:,0,:]*1e6 for c in ordered]
    if not all(len(g) and np.isfinite(g).all() for g in groups):
        raise ValueError(tr("条件无可用试次或含非有限值"))
    times = epochs.times*1000
    wave = groups[0].mean(0)-groups[1].mean(0)
    metric = measure_wave(times,wave[None],window_ms,{"method":"mean","window_rule":"inside_closed"})
    return times,wave,[len(g) for g in groups],metric["value"]


def extract_component_metrics(epochs, component_names, *, identity=None, knowledge=None):
    """Extract the local ERP component table from a frozen Epochs object.

    The calculation matches the pipeline's existing channel averaging,
    nearest-closed windows, and legacy-compatible peak rule.  Keeping it here
    lets a report-only profile change refresh derived rows without repeating
    preprocessing, ICA, or epoch construction.
    """
    if not component_names:
        return []
    if knowledge is None:
        from ..config.resolver import load_erp_components
        knowledge = load_erp_components()
    selected = knowledge if component_names == ["*"] else {
        name: knowledge[name] for name in component_names if name in knowledge
    }
    identity = identity or {}
    sid = identity.get("subject_id")
    group = identity.get("group") or "all"
    rows = []
    for condition in available_conditions(epochs):
        sub = select_condition(epochs, condition)
        if len(sub) == 0:
            continue
        evoked = sub.average()
        for component, item in selected.items():
            channels = [ch for ch in item["channels"] if ch in evoked.ch_names]
            if not channels:
                rows.append({"sid": sid, "group": group, "condition": condition,
                             "component": component, "channels": "", "flags": "missing_channel"})
                continue
            signal = evoked.get_data(picks=channels).mean(axis=0) * 1e6
            base = {"sid": sid, "group": group, "condition": condition,
                    "component": component, "channels": ",".join(channels),
                    "tmin_ms": item["tmin"] * 1000, "tmax_ms": item["tmax"] * 1000}
            mean_result = measure_wave(
                evoked.times * 1000, signal[None, :],
                [item["tmin"] * 1000, item["tmax"] * 1000],
                {"method": "mean", "window_rule": "nearest_closed"})
            peak_result = measure_wave(
                evoked.times * 1000, signal[None, :],
                [item["tmin"] * 1000, item["tmax"] * 1000],
                {"method": "peak", "polarity": item["polarity"],
                 "window_rule": "nearest_closed",
                 "peak": {"roi_order": "average_then_peak", "local_k": 0,
                          "flag_edge": True}})
            rows.append({**base, "mean_uv": mean_result["value"],
                        "peak_uv": peak_result["value"],
                        "peak_latency_ms": peak_result["latency_ms"],
                        "flags": ";".join(peak_result["flags"])})
    return rows


def trial_ids(epochs, record_id):
    from ..pipeline.overlap_epochs import EVENT_UID_COLUMN, metadata_column
    uids = metadata_column(epochs, EVENT_UID_COLUMN)
    if uids is not None:
        return [str(uid) for uid in uids]
    return [f"{record_id}:{sample}:{index}" for sample, index in zip(epochs.events[:, 0], epochs.selection)]


def extract_member(epochs, member, spec):
    times = epochs.times * 1000
    for window in spec["windows"]:
        window_slice(times, window["ms"], spec["window_rule"])
    eeg = {ch for ch, kind in zip(epochs.ch_names, epochs.get_channel_types()) if kind == "eeg"}
    good = eeg - set(epochs.info["bads"])
    data = {}
    for condition in spec["conditions"]:
        selected = select_condition(epochs, condition)
        data[condition] = (len(selected), trial_ids(selected, member["record_id"]), selected)
    rows, waves = [], []
    provenance = {k: member[k] for k in ("subject_id", "session_id", "group", "record_id",
                                       "job_id", "epochs_artifact_id")}
    for roi, channels in spec["rois"].items():
        used = [ch for ch in channels if ch in good]
        flags = ["roi_channel_missing"] if set(channels) - eeg else []
        if set(channels) & set(epochs.info["bads"]):
            flags.append("roi_channel_marked_bad")
        if flags and spec["bad_channel_policy"] == "stop":
            raise ValueError(tr("{job_id} 的 ROI {roi} 含缺失或仍标为坏道的导联", job_id=member["job_id"], roi=roi))
        usable = bool(used) and (used == channels or spec["bad_channel_policy"] == "drop_from_roi")
        for condition, (count, ids, selected) in data.items():
            status = list(flags)
            if count == 0:
                status.append("condition_missing" if condition not in available_conditions(epochs) else "no_trials")
            if count < spec["min_trials"]:
                status.append("below_min_trials")
            if not usable:
                status.append("roi_unusable")
            average = None
            baseline_mean = None
            if usable and count:
                selected_data = selected.get_data(picks=used) * 1e6
                candidate = selected_data.mean(axis=0)
                if np.all(np.isfinite(candidate)):
                    average = candidate
                else:
                    status.append("nonfinite_signal")
                if epochs.baseline:
                    base = (epochs.times >= epochs.baseline[0] - 1e-9) & (
                        epochs.times <= epochs.baseline[1] + 1e-9)
                    if base.any():
                        baseline_mean = float(selected_data[:, :, base].mean())
            common = {"condition": condition, "roi": roi, "channels_used": used, "n_trials": count,
                      "trial_ids": ids, "baseline_s": list(epochs.baseline) if epochs.baseline else None,
                      "baseline_mean_uv": baseline_mean,
                      "interpolated_channels": sorted(set(used) & set(member.get("interpolated_channels", [])))}
            waves.append({**common, "flags": status,
                          "wave": average.tolist() if average is not None else None})
            for window in spec["windows"]:
                if average is None:
                    use = window_slice(times, window["ms"], spec["window_rule"])
                    result = {"t_start_ms": float(times[use.start]), "t_end_ms": float(times[use.stop - 1]),
                              "value": None, "latency_ms": None, "unit": {
                                  "peak_latency": "ms", "area": "µV·ms"}.get(spec["method"], "µV"),
                              "flags": []}
                else:
                    result = measure_wave(times, average, window["ms"], spec)
                rows.append({**provenance, **common, "window_name": window["name"],
                             "band": None, "power_type": None, "baseline_mode": None,
                             "method": spec["method"], "polarity": spec.get("polarity"),
                             **result, "flags": status + result["flags"]})
    return {**provenance, "sfreq": float(epochs.info["sfreq"]), "times_ms": times.tolist(), "waves": waves}, rows


def extract(studies, study_id, measure_id):
    from .base import FeatureResult, FeatureSpec, TensorArtifact, epoch_parents

    study = studies.load(study_id)["payload"]
    if study["duplicates"]:
        raise ValueError(tr("研究有疑似重复记录，请先选定每条记录使用的任务"))
    spec = studies.get(study_id, measure_id, "MS")["payload"]
    rows, signals, refs = [], [], []
    for member in study["members"]:
        from .common import sensor_xy
        epochs = studies.read_epochs(member)
        signal, measurements = extract_member(epochs, member, spec)
        series, traces = [], []
        for wave in signal["waves"]:
            if wave["wave"] is not None:
                for channel, trace in zip(wave["channels_used"], wave["wave"]):
                    series.append([wave["condition"], wave["roi"], channel])
                    traces.append(trace)
        times = signal["times_ms"]
        tensor = TensorArtifact(np.asarray(traces).reshape(-1, len(times)), [
            {"name": "condition_roi_channel", "values": series, "sensor_xy":sensor_xy(epochs)},
            {"name": "time_ms", "values": times}], "µV")
        result = FeatureResult(FeatureSpec("erp", spec), measurements, tensor, epoch_parents(member))
        refs.append(result.save(studies.root / study_id / "features"))
        rows.extend(measurements)
        signals.append(signal)
    return studies.put(study_id, "MT", {"rows": rows, "signals": signals, "features": refs,
                                       "software": {p: version(p) for p in ("mne", "numpy", "scipy")}},
                       measure_id, *refs)


def dual_gfp(trials):
    """Global field power in input units. Input axes: trial, selected channel, time."""
    data = np.asarray(trials, dtype=np.float64)
    if data.ndim != 3 or min(data.shape) == 0 or not np.isfinite(data).all():
        raise ValueError("GFP requires finite trial × channel × time data")

    def spatial_rms(x):
        centered = x - x.mean(axis=-2, keepdims=True)
        return np.sqrt(np.mean(centered * centered, axis=-2))

    return spatial_rms(data.mean(axis=0)), spatial_rms(data).mean(axis=0)


def gfp_feature(epochs, member, channels=None):
    """One clean recording, EEG only. MT values are full-epoch means in µV."""
    from .base import FeatureResult, FeatureSpec, TensorArtifact, epoch_parents

    good = [ch for ch, kind in zip(epochs.ch_names, epochs.get_channel_types())
            if kind == "eeg" and ch not in epochs.info["bads"]]
    picks = good if channels is None else channels
    if not names(picks) or set(picks) - set(good) or len(picks) < 2:
        raise ValueError("GFP requires at least two distinct available good EEG channels")
    methods = ["evoked_gfp", "induced_gfp"]
    conditions, curves, rows = [], [], []
    identity = {k: member[k] for k in ("subject_id", "record_id", "session_id", "group",
                                       "job_id", "epochs_artifact_id")}
    for condition in available_conditions(epochs):
        selected = select_condition(epochs, condition)
        if len(selected):
            curves.append(dual_gfp(selected.get_data(picks=picks) * 1e6))
            conditions.append(condition)
        for i, method in enumerate(methods):
            rows.append({**identity, "condition": condition, "roi": "selected_eeg",
                         "method": method, "channels_used": list(picks), "band": None,
                         "window_name": "full_epoch", "t_start_ms": float(epochs.times[0]*1000),
                         "t_end_ms": float(epochs.times[-1]*1000), "unit": "µV",
                         "flags": [] if len(selected) else ["no_trials"],
                         "n_trials": len(selected),
                         "value": float(curves[-1][i].mean()) if len(selected) else None})
    axes = [{"name": "condition", "values": conditions}, {"name": "method", "values": methods},
            {"name": "time_ms", "values": (epochs.times * 1000).tolist()}]
    tensor = TensorArtifact(np.asarray(curves).reshape(-1, 2, len(epochs.times)), axes, "µV")
    return FeatureResult(FeatureSpec("dual_gfp", {"channels": list(picks)}), rows, tensor,
                         epoch_parents(member))


def extract_gfp(studies, study_id, channels=None):
    study = studies.load(study_id)["payload"]
    if study["duplicates"]:
        raise ValueError(tr("研究有疑似重复记录"))
    ms = studies.put(study_id, "MS", {"kind": "dual_gfp", "channels": channels})
    refs, rows = [], []
    for member in study["members"]:
        result = gfp_feature(studies.read_epochs(member), member, channels)
        refs.append(result.save(studies.root / study_id / "features"))
        rows.extend(result.rows)
    return studies.put(study_id, "MT", {"rows": rows, "features": refs}, ms["id"], *refs)
