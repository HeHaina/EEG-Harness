# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read-only, bounded previews. The fit stays in its original sensor space."""

from ..i18n import tr

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class ICAPreview:
    names: list
    times: np.ndarray
    before: np.ndarray
    reconstructed: np.ndarray
    contributions: np.ndarray

    def after(self, removed):
        ids = sorted(set(removed))
        if any(type(i) is not int or not 0 <= i < len(self.contributions) for i in ids):
            raise ValueError(tr("未知 ICA 成分"))
        if not ids:
            return self.before.copy()
        return self.reconstructed - self.contributions[ids].sum(axis=0)


def prepare_ica(raw, fit, monitors, *, post_average=False, post_mastoids=()):
    if not fit or not monitors or not set(monitors) <= set(raw.ch_names):
        raise ValueError(tr("仅静态证据：未找到匹配的拟合或监测通道"))
    if [n for n in raw.ch_names if n in fit.ch_names] != fit.ch_names or set(
        fit.ch_names
    ) & set(raw.info["bads"]):
        raise ValueError(tr("仅静态证据：拟合通道与当前记录不匹配"))
    fit = fit.copy()
    fit.exclude = []

    reference = "average" if post_average else list(post_mastoids)

    def pick(data):
        if reference:
            data.set_eeg_reference(reference, verbose=False)
        if hasattr(data, "nave"):
            return data.data[[data.ch_names.index(name) for name in monitors]]
        return data.get_data(picks=monitors)

    before = pick(raw.copy())
    # ICA mixing maps are in whitened sensor coordinates. Undo the same
    # whitening as ICA.apply before projecting the all-good-EEG CAR.
    baseline = pick(fit.apply(raw.copy(), exclude=[], verbose=False))
    activations = fit.get_sources(raw)
    sources = activations.data if hasattr(raw, "nave") else activations.get_data()
    mix = fit.get_components()
    mix = (
        mix * fit.pre_whitener_
        if fit.noise_cov is None
        else np.linalg.pinv(fit.pre_whitener_, rcond=1e-14) @ mix
    )
    weights = np.zeros((len(raw.ch_names), fit.n_components_))
    weights[[raw.ch_names.index(n) for n in fit.ch_names]] = mix
    if reference:
        good = [
            i
            for i, (name, kind) in enumerate(zip(raw.ch_names, raw.get_channel_types()))
            if kind == "eeg" and name not in raw.info["bads"]
        ]
        refs = good if post_average else [raw.ch_names.index(name) for name in post_mastoids]
        weights[good] -= weights[refs].mean(axis=0, keepdims=True)
    weights = _sensor_mix_weights(raw.ch_names, raw.get_channel_types(), raw.info["bads"], fit,
                                  post_average=post_average, post_mastoids=post_mastoids)
    selected = weights[[raw.ch_names.index(n) for n in monitors]]
    delta = selected.T[:, :, None] * sources[:, None, :]
    return ICAPreview(list(monitors), raw.times.copy(), before, baseline, delta)


def _sensor_mix_weights(ch_names, ch_types, bads, fit, *, post_average=False, post_mastoids=()):
    """Compute sensor-space IC mixing weights including optional post-ICA reference shift."""
    mix = fit.get_components()
    mix = (
        mix * fit.pre_whitener_
        if fit.noise_cov is None
        else np.linalg.pinv(fit.pre_whitener_, rcond=1e-14) @ mix
    )
    weights = np.zeros((len(ch_names), fit.n_components_))
    weights[[ch_names.index(n) for n in fit.ch_names]] = mix
    reference = "average" if post_average else list(post_mastoids)
    if reference:
        good = [
            i for i, (name, kind) in enumerate(zip(ch_names, ch_types))
            if kind == "eeg" and name not in bads
        ]
        refs = good if post_average else [ch_names.index(name) for name in post_mastoids]
        weights[good] -= weights[refs].mean(axis=0, keepdims=True)
    return weights


def compute_eog_scores(raw, fit) -> dict:
    """Compute real component scores from EOG channels via fit.find_bads_eog (fallback to FP1/FP2)."""
    import mne

    eog_picks = mne.pick_types(raw.info, eeg=False, eog=True, exclude="bads")
    eog_names = [raw.ch_names[i] for i in eog_picks]
    source_kind = "eog"
    if not eog_names:
        eog_names = [n for n in raw.ch_names if n.upper() in {"FP1", "FP2"} and n not in raw.info["bads"]]
        source_kind = "frontal_eeg"
    n_comp = int(getattr(fit, "n_components_", 0))
    if not eog_names or n_comp == 0:
        return {"channels": [], "source": "none", "indices": [], "scores": np.zeros(n_comp), "per_channel": {}, "threshold": 0.6}
    # Check per-channel correlations cleanly via MNE find_bads_eog
    per_channel = {}
    matched_indices = set()
    try:
        inds, scores_raw = fit.find_bads_eog(raw, ch_name=eog_names, verbose="ERROR")
        if len(eog_names) == 1:
            arr = np.asarray(scores_raw, dtype=float).ravel()
            if arr.shape == (n_comp,):
                per_channel[eog_names[0]] = arr
        elif isinstance(scores_raw, (list, tuple)):
            for ch, sc in zip(eog_names, scores_raw):
                arr = np.asarray(sc, dtype=float).ravel()
                if arr.shape == (n_comp,):
                    per_channel[ch] = arr
        matched_indices.update(int(i) for i in inds if 0 <= int(i) < n_comp)
    except (ValueError, RuntimeError, IndexError):
        for ch in eog_names:
            try:
                inds, scores = fit.find_bads_eog(raw, ch_name=ch, verbose="ERROR")
                arr = np.asarray(scores, dtype=float).ravel()
                if arr.shape == (n_comp,):
                    per_channel[ch] = arr
                matched_indices.update(int(i) for i in inds if 0 <= int(i) < n_comp)
            except (ValueError, RuntimeError, IndexError):
                continue
    if per_channel:
        stack = np.vstack(list(per_channel.values()))
        best_pos = np.argmax(np.abs(stack), axis=0)
        combined = stack[best_pos, np.arange(n_comp)]
        best_ch = [list(per_channel.keys())[int(p)] for p in best_pos]
    else:
        combined = np.zeros(n_comp)
        best_ch = [""] * n_comp
    return {
        "channels": list(per_channel.keys()),
        "source": source_kind,
        "indices": sorted(matched_indices),
        "scores": combined,
        "best_channel": best_ch,
        "per_channel": per_channel,
        "threshold": 0.6,
    }


class WindowedIcaSession:
    """Fast windowed + channel-paged ICA preview engine with exact linear parity to fit.apply()."""

    def __init__(self, raw, fit, *, post_average=False, post_mastoids=(), max_cached_windows=12):
        import mne

        if not fit:
            raise ValueError(tr("仅静态证据：缺少 ICA 拟合"))
        if [n for n in raw.ch_names if n in fit.ch_names] != fit.ch_names or set(fit.ch_names) & set(raw.info["bads"]):
            raise ValueError(tr("仅静态证据：拟合通道与当前记录不匹配"))
        self.raw = raw
        fns = getattr(raw, "filenames", None)
        self.raw_path = Path(fns[0]) if fns and fns[0] and Path(str(fns[0])).is_file() else None
        self.fit = fit.copy()
        self.fit.exclude = []
        self.post_average = bool(post_average)
        self.post_mastoids = tuple(post_mastoids or ())
        self.reference = "average" if self.post_average else list(self.post_mastoids)
        self.sfreq = float(raw.info["sfreq"])
        self.n_times = int(raw.n_times)
        self.duration_s = float(raw.times[-1] - raw.times[0]) if raw.n_times > 1 else 0.0
        eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
        self.eeg_names = [raw.ch_names[i] for i in eeg_picks]
        self.eog_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=False, eog=True, exclude="bads")]
        self.weights = _sensor_mix_weights(
            raw.ch_names, raw.get_channel_types(), raw.info["bads"], self.fit,
            post_average=self.post_average, post_mastoids=self.post_mastoids,
        )
        self._ch_index = {n: i for i, n in enumerate(raw.ch_names)}
        self._window_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._max_cached = max(2, int(max_cached_windows))

    def _load_window_tensors(self, start_s: float, window_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        start_idx = max(0, min(self.n_times - 1, int(round(start_s * self.sfreq))))
        n_samp = max(2, int(round(window_s * self.sfreq)))
        stop_idx = min(self.n_times, start_idx + n_samp)
        if stop_idx - start_idx < 2 and self.n_times >= 2:
            start_idx = max(0, self.n_times - 2)
            stop_idx = self.n_times
        key = (start_idx, stop_idx)
        cached = self._window_cache.get(key)
        if cached is not None:
            return cached
        tmin = start_idx / self.sfreq
        tmax = (stop_idx - 1) / self.sfreq
        try:
            section = self.raw.copy().crop(tmin, tmax).load_data()
        except Exception:
            if self.raw_path is not None:
                import mne
                self.raw = mne.io.read_raw_fif(self.raw_path, preload=False, verbose="ERROR")
                section = self.raw.copy().crop(tmin, tmax).load_data()
            else:
                raise
        before_sec = section.copy()
        if self.reference:
            before_sec.set_eeg_reference(self.reference, verbose=False)
        before_all = before_sec.get_data()
        applied_sec = self.fit.apply(section.copy(), exclude=[], verbose=False)
        if self.reference:
            applied_sec.set_eeg_reference(self.reference, verbose=False)
        baseline_all = applied_sec.get_data()
        sources = self.fit.get_sources(section).get_data()
        times = section.times + tmin
        payload = (times, before_all, baseline_all, sources)
        if len(self._window_cache) >= self._max_cached:
            self._window_cache.pop(next(iter(self._window_cache)))
        self._window_cache[key] = payload
        return payload

    def preview_window(self, start_s: float, window_s: float, monitors: list[str] | tuple[str, ...]) -> ICAPreview:
        picks = [n for n in monitors if n in self._ch_index]
        if not picks:
            picks = list(self.eeg_names[:6])
        times, before_all, baseline_all, sources = self._load_window_tensors(start_s, window_s)
        idx = [self._ch_index[n] for n in picks]
        selected_w = self.weights[idx]
        delta = selected_w.T[:, :, None] * sources[:, None, :]
        return ICAPreview(list(picks), times.copy(), before_all[idx].copy(), baseline_all[idx].copy(), delta)

    def source_window(self, start_s: float, window_s: float, *, max_hz: float = 45.0) -> dict:
        from scipy.signal import welch
        times, _b, _base, sources = self._load_window_tensors(start_s, window_s)
        nperseg = min(sources.shape[1], max(4, int(round(2 * self.sfreq))))
        freq, power = welch(sources, fs=self.sfreq, nperseg=nperseg, axis=-1)
        return dict(
            times=times,
            sources=sources,
            freqs=freq,
            psd_db=10 * np.log10(np.maximum(power, np.finfo(float).tiny)),
            max_hz=min(max_hz, self.sfreq / 2.0),
        )


def make_locked_ica_loader(raw_path, fit, monitors, config, evidence_path, *, post_average=False, post_mastoids=()):
    import json
    from ..core.objects import sha256_file

    if not config.get("confirmed_intake") or not evidence_path.is_file():
        return None
    raw_path, evidence_path = raw_path.resolve(), evidence_path.resolve()
    raw_hash = sha256_file(raw_path)
    evidence_hash = config.get("input_evidence_sha256")

    def load():
        import mne

        if sha256_file(raw_path) != raw_hash or (evidence_hash and sha256_file(evidence_path) != evidence_hash):
            raise ValueError(tr("刺激锁时核查的输入版本已变化"))
        with mne.io.read_raw_fif(raw_path, preload=False, verbose="ERROR") as raw:
            return locked_ica_evidence(raw, fit, monitors, json.loads(evidence_path.read_bytes()), config,
                                       post_average=post_average, post_mastoids=post_mastoids)

    return load


def locked_ica_evidence(raw, fit, monitors, evidence, config, *, post_average=False, post_mastoids=()):
    """Build an optional outcome check on the confirmed stimulus windows, without changing a review."""
    import mne
    from .intake import annotate, build_confirmed_epochs
    from .overlap_epochs import list_conditions, select_condition_epochs

    decision = config["confirmed_intake"]
    ep_cfg = config.get("epoch") or {}
    tmin, tmax = ep_cfg.get("tmin", -.2), ep_cfg.get("tmax", .8)
    baseline = ep_cfg.get("baseline")
    annotated = raw.copy()
    matched, _, _ = annotate(annotated, evidence, decision)
    if not matched:
        return {}, baseline
    events, mapping = mne.events_from_annotations(annotated, verbose="ERROR")
    epochs = build_confirmed_epochs(annotated, events, {k: v for k, v in mapping.items() if k.startswith("EH:")},
                                    "ica-preview", tmin, tmax, None)
    if baseline:
        valid = (epochs.times >= baseline[0]) & (epochs.times <= baseline[1])
        if not valid.any():
            raise ValueError(tr("复核时间窗内没有可用基线采样点"))
    previews = {}
    for condition in list_conditions(epochs):
        trials = select_condition_epochs(epochs, condition)
        evoked = trials.average(picks=raw.ch_names)
        cache = prepare_ica(evoked, fit, monitors, post_average=post_average, post_mastoids=post_mastoids)
        previews[condition] = (cache, len(trials))
    return previews, baseline


def source_evidence(raw, fit, start=0, seconds=12):
    from scipy.signal import welch
    sf = float(raw.info["sfreq"])
    stop = min(raw.n_times, start + round(seconds * sf))
    src = fit.get_sources(raw, start=start, stop=stop).get_data()
    freq, power = welch(src, fs=sf, nperseg=min(src.shape[1], max(2,round(2*sf))), axis=-1)
    return dict(times=(start+np.arange(src.shape[1]))/sf, sources=src, freqs=freq,
                psd_db=10*np.log10(np.maximum(power,np.finfo(float).tiny)))


def trial_choices(proposal):
    drops = set(proposal["bad_trials"])
    repairs = {int(i): list(chs) for i, chs in proposal["interpolate"].items()}
    return [(i, i in drops, repairs.get(i, [])) for i in sorted(drops | repairs.keys())]


def trial_payload(proposal, choices, n_epochs):
    legal = {i: (drop, chs) for i, drop, chs in trial_choices(proposal)}
    drop, repairs = [], {}
    for i, (action, chs) in choices.items():
        if i not in legal or action not in {"drop", "repair", "keep"}:
            raise ValueError(tr("未知试次或动作"))
        if action == "drop":
            if not legal[i][0]:
                raise ValueError(tr("本版建议不允许整段剔除"))
            drop.append(i)
        if action == "repair":
            if not chs or not set(chs) <= set(legal[i][1]):
                raise ValueError(tr("请选择本版建议中的通道"))
            repairs[str(i)] = list(chs)
    if len(drop) >= n_epochs:
        raise ValueError(tr("不能剔除全部试次"))
    return {"bad_trials": sorted(drop), "interpolate": repairs}


def mi_window_observation(x, before, after, sf, baseline, task, names):
    """A per-trial exploratory band-power observation, never an inferred baseline."""
    from scipy.signal import butter, sosfiltfilt, hilbert

    b = (x >= baseline[0]) & (x <= baseline[1])
    t = (x >= task[0]) & (x <= task[1])
    if min(b.sum(), t.sum()) < 4 or sf <= 60 or baseline[1] >= task[0]:
        return "基线或采样条件不满足，仅显示波形"
    notes = []
    for lo, hi, band in [(8, 13, "Mu"), (13, 30, "Beta")]:
        sos = butter(4, [lo, hi], fs=sf, btype="bandpass", output="sos")
        try:
            values = [
                abs(hilbert(sosfiltfilt(sos, signal, axis=-1), axis=-1)) ** 2
                for signal in (before, after)
            ]
        except ValueError:
            return "片段过短，仅显示波形"
        for i, name in enumerate(names):
            if any(power[i, b].mean() <= 0 for power in values):
                continue
            v = [
                100 * (power[i, t].mean() / power[i, b].mean() - 1) for power in values
            ]
            notes.append(f"{name} {band} 相对基线 {v[0]:+.0f}% → {v[1]:+.0f}%")
    return "；".join(notes)


def continuous_qc(before_uv, after_uv, names):
    """Describe changes on fixed masks from unlabelled continuous data."""
    i = next((i for i, n in enumerate(names) if n.casefold() in {"fp1", "fp2", "eog"}), None)
    if i is None:
        return "无额极或眼电监测导联，仅作时域对照"
    amplitude = np.abs(before_uv[i] - np.median(before_uv[i]))
    high = amplitude > np.quantile(amplitude, .95)
    quiet = amplitude <= np.median(amplitude)
    if not high.any() or not quiet.any():
        return "监测片段无可区分的大幅波动"
    a, b = [np.sqrt(np.mean((sig[i, high] - np.median(sig[i]))**2))
            for sig in (before_uv, after_uv)]
    change = np.sqrt(np.mean((after_uv[:, quiet] - before_uv[:, quiet])**2))
    return (f"{names[i]} 大幅波动段 RMS {a:.2f} → {b:.2f} µV（未判定为眨眼）；"
            f"额极平稳段各监测导联改变量 RMS {change:.2f} µV")
