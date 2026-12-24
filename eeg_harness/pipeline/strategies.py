# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""可插拔的伪迹检测、去眼电和 ERP 聚合策略。

策略只产生可追溯的建议或新的内存对象，不直接改写任务状态。真正的删除、
采用和版本推进仍由人工复核/执行器完成。
"""
from __future__ import annotations

from ..i18n import tr

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ArtifactProposal:
    bad_channels: list[str]
    bad_ics: list[int]
    bad_trials: list[int]
    confidence: dict[str, float]
    detector_name: str
    reasons: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bad_channels": list(self.bad_channels),
            "bad_ics": [int(x) for x in self.bad_ics],
            "bad_trials": [int(x) for x in self.bad_trials],
            "confidence": dict(self.confidence),
            "detector_name": self.detector_name,
            "reasons": self.reasons,
            "requires_review": True,
        }


class ArtifactDetector:
    name = "base"

    def detect(self, raw, *, ica=None, epochs=None, **kwargs) -> ArtifactProposal:
        raise NotImplementedError


class RuleBasedDetector(ArtifactDetector):
    name = "rule_based"

    def __init__(self, eog_threshold: float = 0.60, kurtosis_threshold: float = 8.0):
        self.eog_threshold = float(eog_threshold)
        self.kurtosis_threshold = float(kurtosis_threshold)

    def detect(self, raw, *, ica=None, **kwargs) -> ArtifactProposal:
        if ica is None:
            return ArtifactProposal([], [], [], {}, self.name, {"reason": "ICA 未提供"})
        from scipy.signal import welch
        from scipy.stats import kurtosis
        from ..intake.profiler import normalize_channel_name

        sources = ica.get_sources(raw).get_data()
        sfreq = raw.info["sfreq"]
        ocular = []
        frontal = {}
        for name, kind in zip(raw.ch_names, raw.get_channel_types()):
            if name in raw.info["bads"]:
                continue
            key = normalize_channel_name(name).upper()
            if kind == "eog":
                ocular.append(raw.get_data(picks=[name])[0])
            elif kind == "eeg" and key in {"FP1", "FP2", "F7", "F8", "AF7", "AF8"}:
                frontal[key] = raw.get_data(picks=[name])[0]
        references = list(frontal.values())
        for left, right in (("FP1", "FP2"), ("F7", "F8"), ("AF7", "AF8")):
            if left in frontal and right in frontal:
                references.append(frontal[left] - frontal[right])

        def correlation(signal, refs):
            return max((abs(float(np.corrcoef(signal, ref)[0, 1])) for ref in refs
                        if ref.std() > 0 and signal.std() > 0), default=0.)

        metrics, bad, confidence = [], [], {}
        for k, signal in enumerate(sources):
            kval = float(kurtosis(signal, bias=False)) if signal.std() else 0.
            freq, power = welch(signal, fs=sfreq, nperseg=min(len(signal), max(2, round(2*sfreq))))
            total = max(float(power[freq >= .5].sum()), np.finfo(float).tiny)
            delta = float(power[(freq >= .5) & (freq <= 4)].sum() / total)
            alpha = float(power[(freq >= 8) & (freq <= 13)].sum() / total)
            eog = correlation(signal, ocular)
            front = correlation(signal, references)
            corr = max(eog, front)
            strong_eog = eog >= max(.8, self.eog_threshold)
            flagged = strong_eog or (corr >= self.eog_threshold and delta >= .5 and alpha < .25)
            if flagged:
                reason = tr("眼电参考高度相关") if strong_eog else tr("额区或眼电相关，且低频占优")
                bad.append(k)
                confidence[str(k)] = corr
            elif abs(kval) >= self.kurtosis_threshold or corr >= self.eog_threshold or delta >= .5:
                reason = tr("保留待复核：眼电证据不足")
            else:
                reason = ""
            metrics.append(dict(component=k, kurtosis=kval, eog_corr=corr, ocular_corr=eog,
                                frontal_corr=front, delta_fraction=delta, alpha_fraction=alpha,
                                flagged=flagged, reason=reason, label="EOG" if flagged else "unclassified"))
        return ArtifactProposal([], bad, [], confidence, self.name, {
            "metrics": metrics, "eog_threshold": self.eog_threshold,
            "kurtosis_threshold": self.kurtosis_threshold,
        })


class MneIcaLabelDetector(ArtifactDetector):
    name = "mne_icalabel"

    def detect(self, raw, *, ica=None, **kwargs) -> ArtifactProposal:
        from ..application.ica_spec import ICLABEL_ALL_CLASSES, ICLABEL_ARTIFACT_CLASSES
        if ica is None:
            raise ValueError(tr("mne_icalabel 检测需要已拟合 ICA"))
        try:
            from mne_icalabel import label_components
        except ImportError as exc:
            raise RuntimeError(tr("未安装 mne-icalabel；该检测器是可选插件")) from exc
        result = label_components(raw, ica, method="iclabel")
        labels = list(result.get("labels", []))
        probs = np.asarray(result.get("y_pred_proba", []))
        bad, confidence = [], {}
        artifact_labels = set(ICLABEL_ARTIFACT_CLASSES)
        thresholds = kwargs.get("thresholds")
        if thresholds is not None and (not isinstance(thresholds, dict) or not thresholds
                or set(thresholds)-artifact_labels or any(not 0 <= v <= 1 for v in thresholds.values())):
            raise ValueError(tr("无效 ICLabel 类别或概率阈值"))
        if probs.ndim != 1 or len(probs) != len(labels) or not np.isfinite(probs).all():
            raise ValueError(tr("ICLabel 未返回逐成分获胜类别概率"))

        # Capture full 7-class probability matrix populated by mne_icalabel (ica.labels_scores_)
        all_class_probs: list[dict[str, float]] = []
        raw_scores = getattr(ica, "labels_scores_", None)
        if raw_scores is not None:
            arr = np.asarray(raw_scores, dtype=float)
            if arr.ndim == 2 and arr.shape[0] == len(labels) and arr.shape[1] == len(ICLABEL_ALL_CLASSES) and np.isfinite(arr).all():
                for row in arr:
                    all_class_probs.append({cls: round(float(val), 4) for cls, val in zip(ICLABEL_ALL_CLASSES, row)})
        if not all_class_probs:
            for idx, label in enumerate(labels):
                key = str(label).casefold()
                row_map = {cls: 0.0 for cls in ICLABEL_ALL_CLASSES}
                if key in row_map:
                    row_map[key] = round(float(probs[idx]), 4)
                all_class_probs.append(row_map)

        active_classes = thresholds if thresholds is not None else artifact_labels
        for idx, label in enumerate(labels):
            key = str(label).casefold()
            row_map = all_class_probs[idx]
            matched_prob: float | None = None
            if thresholds is not None and raw_scores is not None:
                # Check full 7-class matrix against every configured artifact threshold
                best = max(
                    (row_map.get(cls, 0.0) for cls, thr in thresholds.items() if row_map.get(cls, 0.0) >= float(thr)),
                    default=None,
                )
                matched_prob = best
            elif key in active_classes and probs[idx] >= (thresholds or {}).get(key, 0):
                matched_prob = float(probs[idx])
            if matched_prob is not None:
                bad.append(idx)
                confidence[str(idx)] = float(matched_prob)

        return ArtifactProposal([], bad, [], confidence, self.name, {
            "labels": labels,
            "probabilities": probs.tolist(),
            "all_class_probs": all_class_probs,
            "classes": list(ICLABEL_ALL_CLASSES),
            "thresholds": thresholds,
        })



class EogCleaner:
    name = "base"

    def apply(self, raw, **kwargs):
        raise NotImplementedError


class IcaCleaner(EogCleaner):
    name = "ica"

    def apply(self, raw, *, ica, bad_ics=(), **kwargs):
        cleaned = raw.copy()
        ica.exclude = [int(x) for x in bad_ics if int(x) < int(ica.n_components_)]
        ica.apply(cleaned)
        return cleaned


class _WaveletCleaner(EogCleaner):
    name = "wavelet_rls"

    def __init__(self, clean):
        self.clean = clean

    def apply(self, raw, **kwargs):
        return self.clean(raw)


class EvokedAggregator:
    name = "base"

    def aggregate(self, epochs):
        raise NotImplementedError


class MeanAggregator(EvokedAggregator):
    name = "mean"

    def aggregate(self, epochs):
        return epochs.average()


class MedianAggregator(EvokedAggregator):
    name = "median"

    def aggregate(self, epochs):
        return _robust_evoked(epochs, np.median, self.name)


class TrimmedMeanAggregator(EvokedAggregator):
    name = "trimmed_mean"

    def __init__(self, proportion: float = 0.10):
        if not 0 <= proportion < 0.5:
            raise ValueError(tr("trimmed_mean proportion 必须在 [0, 0.5) 内"))
        self.proportion = float(proportion)

    def aggregate(self, epochs):
        def trimmed(x, axis=0):
            n = x.shape[axis]
            cut = int(np.floor(n * self.proportion))
            if n - 2 * cut < 1:
                return np.mean(x, axis=axis)
            ordered = np.sort(x, axis=axis)
            return np.mean(np.take(ordered, range(cut, n - cut), axis=axis), axis=axis)
        return _robust_evoked(epochs, trimmed, self.name,
                              proportion=self.proportion)


def _robust_evoked(epochs, reducer, name: str, **extra):
    import mne
    data = epochs.get_data(copy=True)
    values = reducer(data, axis=0)
    evoked = mne.EvokedArray(values, epochs.info.copy(), tmin=epochs.tmin,
                             nave=len(epochs), comment=name)
    evoked._strategy = {"name": name, "n_epochs": len(epochs), **extra}
    return evoked


def artifact_detector(name: str, **kwargs) -> ArtifactDetector:
    key = (name or "rule_based").casefold()
    if key == "autoreject":
        from .robust_epochs import AutoRejectDetector
        return AutoRejectDetector()
    if key in {"rule", "rule_based", "heuristic"}:
        return RuleBasedDetector(
            eog_threshold=kwargs.get("eog_threshold", 0.60),
            kurtosis_threshold=kwargs.get("kurtosis_threshold", 8.0))
    if key in {"mne_icalabel", "icalabel", "iclabel"}:
        return MneIcaLabelDetector()
    raise ValueError(tr("未知伪迹检测器：{name}", name=name))


def eog_cleaner(name: str, **kwargs) -> EogCleaner:
    key = (name or "ica").casefold()
    if key == "ica":
        return IcaCleaner()
    if key == "wavelet_rls":
        from ..plugins import load_plugin
        return _WaveletCleaner(load_plugin(key, "preprocess", disabled=kwargs.get("disabled", ())))
    raise ValueError(tr("未知去眼电策略：{name}", name=name))


def evoked_aggregator(name: str, **kwargs) -> EvokedAggregator:
    key = (name or "mean").casefold()
    if key == "kde":
        from .robust_epochs import KdeAggregator
        return KdeAggregator(kwargs.get("bandwidth_quantile", 0.5))
    if key == "mean":
        return MeanAggregator()
    if key == "median":
        return MedianAggregator()
    if key in {"trimmed_mean", "trimmed"}:
        return TrimmedMeanAggregator(float(kwargs.get("proportion", 0.10)))
    raise ValueError(tr("未知 ERP 聚合策略：{name}", name=name))


def available_strategies() -> dict[str, list[str]]:
    return {
        "artifact_detectors": ["rule_based", "mne_icalabel", "autoreject"],
        "eog_cleaners": ["ica", "wavelet_rls"],
        "evoked_aggregators": ["mean", "median", "trimmed_mean", "kde"],
    }
