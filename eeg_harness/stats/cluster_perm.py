# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""One-sample (including paired contrasts) cluster inference over subject maps."""

import numpy as np
from mne.stats import permutation_cluster_1samp_test
from ..measures.base import FeatureResult


def prepare(
    studies,
    sid,
    mt,
    *,
    mode,
    weights,
    threshold,
    permutations,
    seed,
    channel=None,
    roi=None,
    method=None,
    time_ms=None,
    frequency_hz=None,
    baseline_mode=None,
    baseline_ms=None
):
    if (
        mode not in ("time", "time_frequency", "spacetime")
        or type(seed) is not int
        or seed < 0
        or type(permutations) is not int
        or permutations < 2
        or not np.isfinite(threshold)
        or threshold <= 0
        or not weights
        or not all(np.isfinite(w) and w != 0 for w in weights.values())
        or (len(weights) > 1 and not np.isclose(sum(weights.values()), 0))
    ):
        raise ValueError("Invalid cluster design")
    from ..measures.common import interval

    subjects, maps, coordinates = [], [], None
    adjacency = None
    sensor_set = None
    members = studies.load(sid)["payload"]["members"]
    refs = mt["features"]
    if len(refs) != len(members):
        raise ValueError("Incomplete feature table")
    for m, ref in zip(members, refs):
        feat = FeatureResult.load(studies.root / sid / "features", ref)
        from ..measures.base import epoch_parents

        if feat.parents != epoch_parents(m):
            raise ValueError("Feature source mismatch")
        a = {ax["name"]: ax["values"] for ax in feat.tensor.axes}
        v = feat.tensor.values.astype(float)
        t = np.array(a["time_ms"])
        mask = interval(t, time_ms) if time_ms is not None else np.ones(len(t), bool)
        coords = {"time_ms": t[mask].tolist()}
        if feat.spec.kind == "tfr" and mode == "time_frequency":
            if channel not in a["channel"] or method not in a["method"]:
                raise ValueError("Select channel and TFR method")
            f = np.array(a["frequency_hz"])
            fm = (
                interval(f, frequency_hz)
                if frequency_hz is not None
                else np.ones(len(f), bool)
            )
            coords = {"frequency_hz": f[fm].tolist(), **coords}
            from ..measures.tfr import baseline

            policy = mt.get("summary_spec", {})
            bm = (
                baseline_mode
                if baseline_mode is not None
                else policy.get("mode", feat.spec.parameters["baseline_mode"])
            )
            bounds = (
                baseline_ms
                if baseline_ms is not None
                else policy.get("bounds", feat.spec.parameters["baseline_ms"])
            )
            data = sum(
                w
                * baseline(
                    v[
                        a["condition"].index(c),
                        a["method"].index(method),
                        a["channel"].index(channel),
                    ][fm],
                    t,
                    bm,
                    bounds,
                )[:, mask]
                for c, w in weights.items()
            )
        elif feat.spec.kind == "dual_gfp" and mode == "time":
            labels = sorted(feat.spec.parameters["channels"])
            if sensor_set is not None and sensor_set != labels:
                raise ValueError("GFP sensor sets differ between subjects")
            sensor_set = labels
            data = sum(
                w * v[a["condition"].index(c), a["method"].index(method), mask]
                for c, w in weights.items()
            )
        elif feat.spec.kind == "erp" and mode in ("time", "spacetime"):
            if any(
                r["flags"]
                for r in feat.rows
                if r["roi"] == roi and r["condition"] in weights
            ):
                raise ValueError("Resolve flagged ERP cells before cluster inference")
            if frequency_hz is not None:
                raise ValueError("Frequency range applies only to TFR")
            maps_by_condition = []
            labels = None
            for c, w in weights.items():
                entries = [
                    (ch, i)
                    for i, (cond, r, ch) in enumerate(a["condition_roi_channel"])
                    if cond == c and r == roi and (channel is None or ch == channel)
                ]
                if not entries:
                    raise ValueError("Missing ERP channels/condition")
                entries.sort()
                chs, idx = zip(*entries)
                if labels is not None and chs != labels:
                    raise ValueError("Unaligned condition channels")
                labels = chs
                block = v[list(idx)][:, mask]
                maps_by_condition.append(
                    w * (block.T if mode == "spacetime" else block.mean(axis=0))
                )
            data = sum(maps_by_condition)
            if sensor_set is not None and sensor_set != labels:
                raise ValueError("ERP sensor sets differ between subjects")
            sensor_set = labels
            if mode == "spacetime":
                from mne.channels import find_ch_adjacency
                from mne import pick_info

                ep = studies.read_epochs(m, preload=False)
                info = pick_info(ep.info, [ep.ch_names.index(n) for n in labels])
                xyz = np.array([ch["loc"][:3] for ch in info["chs"]])
                if (
                    not np.isfinite(xyz).all()
                    or len(np.unique(xyz, axis=0)) != len(labels)
                    or len(labels) < 3
                ):
                    raise ValueError("Real electrode positions required")
                adj, order = find_ch_adjacency(info, "eeg")
                idx = [order.index(n) for n in labels]
                adj = adj.tocsr()[idx][:, idx]
                if adjacency is not None and (adj != adjacency).nnz:
                    raise ValueError("Electrode adjacency mismatch")
                adjacency = adj
                coords["channel"] = list(labels)
        else:
            raise ValueError("Tensor incompatible with requested cluster mode")
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite subject map; check baseline and input")
        if coordinates is not None and coords != coordinates:
            raise ValueError("Tensor axes differ; align first")
        coordinates = coords
        subjects.append(m["subject_id"])
        maps.append(data)
    if len(set(subjects)) != len(subjects) or len(subjects) < 3:
        raise ValueError(
            "Require one contrast map per subject and at least three subjects"
        )
    return np.stack(maps), adjacency, coordinates, subjects


def fit(prepared, spec):
    data, adj, axes, subjects = prepared
    stat, clusters, pvals, h0 = permutation_cluster_1samp_test(
        data,
        threshold=spec["threshold"],
        n_permutations=spec["permutations"],
        seed=spec["seed"],
        adjacency=adj,
        tail=0,
        out_type="mask",
        verbose=False,
    )
    if not np.isfinite(stat).all():
        raise ValueError("Undefined cluster statistic: zero variance")
    from scipy.stats import t

    point_p = 2 * t.sf(abs(stat), len(subjects) - 1)
    return {
        "model": "cluster_permutation",
        "correction": "cluster-level FWER",
        "axes": axes,
        "mean_contrast": data.mean(axis=0).tolist(),
        "p_uncorrected": point_p.tolist(),
        "subjects": subjects,
        "spec": spec,
        "statistic": stat.tolist(),
        "null_size": len(h0),
        "clusters": [
            {"p_cluster": float(p), "indices": np.argwhere(mask).tolist()}
            for mask, p in zip(clusters, pvals)
        ],
    }


def single_subject_trials(left, right, *, seed=0, permutations=1000):
    """Two-sided temporal clusters on independent trials from one subject."""
    from scipy.stats import t
    from mne.stats import permutation_cluster_test, ttest_ind_no_p
    from functools import partial
    groups = [np.asarray(x, dtype=float) for x in (left, right)]
    if any(x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() for x in groups) or groups[0].shape[1] != groups[1].shape[1]:
        raise ValueError("insufficient_or_unaligned_trials")
    threshold = float(t.ppf(.975, min(len(x)-1 for x in groups)))
    stat, clusters, probabilities, null = permutation_cluster_test(
        groups, stat_fun=partial(ttest_ind_no_p, equal_var=False), threshold=threshold,
        n_permutations=permutations, seed=seed, tail=0, out_type="indices", verbose=False)
    return {"model":"single_subject_trials", "exploratory":True, "correction":"cluster-level FWER",
            "statistic":stat.tolist(), "null_size":len(null), "permutations":permutations,
            "clusters":[{"p_cluster":float(p), "indices":cluster[0].tolist()} for cluster,p in zip(clusters,probabilities)]}
