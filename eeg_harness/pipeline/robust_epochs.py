# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Robust ERP aggregation and optional, review-only local AutoReject detector."""
import numpy as np
from .strategies import ArtifactDetector, ArtifactProposal, EvokedAggregator
from ..i18n import tr


class KdeAggregator(EvokedAggregator):
    name = "kde"

    def __init__(self, bandwidth_quantile=0.5):
        self.q = float(bandwidth_quantile)
        if not 0 < self.q < 1:
            raise ValueError("bandwidth_quantile must be between 0 and 1")

    def aggregate(self, epochs):
        import mne
        picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
        if not len(picks):
            raise ValueError("KDE needs good EEG channels")
        ep = epochs.copy().pick(picks)
        x = ep.get_data(copy=True)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("KDE needs finite nonempty epochs")
        if len(x) < 3:
            ev = mne.EvokedArray(x.mean(axis=0), ep.info.copy(), tmin=ep.tmin, nave=len(x), comment=self.name)
            ev._strategy = dict(name=self.name, fallback_to_mean=True, reason="n_trials_lt_3")
            return ev
        lo, hi = ep.baseline or (-0.1, 0.)
        mask = (ep.times >= (ep.tmin if lo is None else lo)) & (ep.times <= (0. if hi is None else hi))
        b = x[:, :, mask] if mask.sum() >= 2 else x
        if b.shape[-1] < 2:
            ev = mne.EvokedArray(x.mean(axis=0), ep.info.copy(), tmin=ep.tmin, nave=len(x), comment=self.name)
            ev._strategy = dict(name=self.name, fallback_to_mean=True, reason="insufficient_samples")
            return ev
        b = (b - b.mean(axis=-1, keepdims=True)).transpose(1, 0, 2).reshape(len(picks), -1)
        vals, vecs = np.linalg.eigh(b @ b.T / b.shape[1])
        # Ridge relative to the signal scale, including a flat-baseline fallback.
        scale = vals[-1] if vals[-1] > 0 else np.var(x)
        whitener = vecs / np.sqrt(np.maximum(vals, 0) + (scale if scale > 0 else 1.) * 1e-5)
        weights = None
        output = np.empty_like(x[0])
        capped = 0
        for i, frame in enumerate(x.transpose(2, 0, 1)):
            z = (frame - frame[0]) @ whitener
            center = np.median(z, axis=0)
            dist = np.linalg.norm(z - center, axis=1)
            h = np.quantile(dist, self.q)
            if h <= np.finfo(float).eps:
                weights = (dist <= np.finfo(float).eps).astype(float)
                weights /= weights.sum()
            else:
                def log_kernel(pos):
                    return -0.5 * np.sum(((z-pos)/h)**2, axis=1)
                prior = 0. if weights is None else log_kernel(weights @ z)
                for _ in range(64):
                    logw = prior + log_kernel(center)
                    weights = np.exp(logw - logw.max())
                    weights /= weights.sum()
                    nxt = weights @ z
                    if np.linalg.norm(nxt-center) <= h * 1e-6:
                        break
                    center = nxt
                else:
                    capped += 1
            output[:, i] = weights @ frame
        ev = mne.EvokedArray(output, ep.info.copy(), tmin=ep.tmin, nave=len(x), comment=self.name)
        ev._strategy = dict(name=self.name, bandwidth_quantile=self.q, baseline_samples=int(mask.sum()),
                            ridge_relative=1e-5, iteration_limit_frames=capped)
        return ev


class AutoRejectDetector(ArtifactDetector):
    name = "autoreject"

    def detect(self, raw=None, *, epochs=None, **kwargs):
        import mne
        if epochs is None:
            raise ValueError(tr("AutoReject 需要已分段的 Epochs"))
        picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
        if len(picks) < 19:
            raise ValueError(tr("EEH 空间插值策略至少需要 19 个良好 EEG 导联；低导联可选 trimmed_mean / kde"))
        xyz = np.array([epochs.info["chs"][i]["loc"][:3] for i in picks])
        if (not np.isfinite(xyz).all() or np.any(np.linalg.norm(xyz, axis=1)==0)
                or len(np.unique(xyz, axis=0)) != len(picks) or np.linalg.matrix_rank(xyz-xyz.mean(0)) < 3):
            raise ValueError(tr("AutoReject 需要有效、不重复的三维电极坐标"))
        if len(epochs) < 5:
            raise ValueError(tr("AutoReject 交叉验证至少需要 5 个试次"))
        try:
            from autoreject import AutoReject, __version__
        except ImportError as exc:
            raise RuntimeError(tr("可选插件未安装：python -m pip install 'eeg-harness[autoreject]'")) from exc
        self.model = AutoReject(picks=picks, n_interpolate=[1,4,8], cv=5, random_state=97,
                                thresh_method="random_search", n_jobs=1, verbose=False)
        ep = epochs.copy().load_data()
        self.model.fit(ep)
        log = self.model.get_reject_log(ep)
        repairs = {str(i): [log.ch_names[c] for c in np.flatnonzero(row == 2)]
                   for i,row in enumerate(log.labels) if not log.bad_epochs[i] and np.any(row == 2)}
        return ArtifactProposal([], [], np.flatnonzero(log.bad_epochs).tolist(), {}, self.name,
                                dict(interpolate=repairs, index_base=0, version=__version__,
                                     cv=5, seed=97, threshold_method="random_search"))
