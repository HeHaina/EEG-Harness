# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Undirected band connectivity from cross spectra across independent epochs."""

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.signal.windows import hann
from .common import inputs, trials, interval, row, axis, result, sensor_xy

METHODS = ["coherence", "plv", "wpli"]


def matrices(coeff):
    # Trial × channel × frequency; estimate per frequency before band averaging.
    n = coeff.shape[1]
    out = np.zeros((3, n, n))
    for i in range(n):
        for j in range(i, n):
            a, b = coeff[:, i], coeff[:, j]
            cross = a * b.conj()
            amp = abs(cross)
            denom = (abs(a) ** 2).mean(0) * (abs(b) ** 2).mean(0)

            def div(x, y):
                return np.divide(x, y, out=np.zeros_like(x), where=y > 0)

            coh = div(abs(cross.mean(0)) ** 2, denom)
            plv = abs(div(cross, amp).mean(0))
            im = cross.imag
            # Suppress roundoff-sized imaginary cross power of zero-lag copies.
            im = np.where(abs(im) > 64 * np.finfo(float).eps * amp, im, 0.0)
            wpli = div(abs(im.mean(0)), abs(im).mean(0))
            out[:, i, j] = out[:, j, i] = np.clip(
                [coh.mean(), plv.mean(), wpli.mean()], 0, 1
            )
    return out


def graph(matrix, threshold, density=None):
    adj = matrix > threshold
    np.fill_diagonal(adj, False)
    if density is not None:
        if not 0 <= density <= 1: raise ValueError("density must be between zero and one")
        i,j = np.triu_indices(len(matrix),1)
        order = np.argsort(-matrix[i,j],kind="stable")[:int(np.floor(density*len(i)+.5))]
        adj[:] = False
        adj[i[order],j[order]] = adj[j[order],i[order]] = True

    def efficiency(a):
        if len(a) < 2:
            return 0.0
        d = shortest_path(
            np.ascontiguousarray(a, dtype=float), directed=False, unweighted=True
        )
        np.fill_diagonal(d, np.inf)
        return np.sum(1 / d) / (len(a) * (len(a) - 1))

    degree = adj.sum(1)
    clustering, local = [], []
    for mask in adj:
        sub = adj[mask][:, mask]
        clustering.append(
            sub.sum() / (len(sub) * (len(sub) - 1)) if len(sub) > 1 else 0.0
        )
        local.append(efficiency(sub))
    return degree, clustering, local, efficiency(adj)


def feature(epochs, member, *, bands, channels=None, threshold=0.5, rank_rtol=1e-7, density=None):
    picks, conditions = inputs(epochs, channels)
    if not bands or len(picks) < 2 or not 0 <= threshold <= 1 or not 0 < rank_rtol < 1:
        raise ValueError("Invalid connectivity settings")
    rows, values, ranks = [], [], {}
    for c in conditions:
        x = trials(epochs, c, picks)
        if len(x) < 2:
            raise ValueError("Connectivity needs multiple epochs")
        x -= x.mean(-1, keepdims=True)
        s = np.linalg.svd(
            x.transpose(1, 0, 2).reshape(len(picks), -1), compute_uv=False
        )
        rank = int(np.sum(s > s[0] * rank_rtol))
        ranks[c] = rank
        flags = ["rank_deficient"] if rank < len(picks) else []
        hz = np.fft.rfftfreq(x.shape[-1], 1 / epochs.info["sfreq"])
        coeff = np.fft.rfft(x * hann(x.shape[-1], sym=False), axis=-1)
        blocks = []
        for band, bounds in bands.items():
            if bounds[0] <= 0 or bounds[1] > epochs.info["sfreq"] / 2:
                raise ValueError("Invalid connectivity band")
            subset = coeff[..., interval(hz, bounds)]
            if (np.sum(abs(subset) ** 2, axis=(0, 2)) == 0).any():
                raise ValueError(
                    f"Zero band power: connectivity undefined in {c}/{band}"
                )
            block = matrices(subset)
            blocks.append(block)
            for method, mat in zip(METHODS, block):

                def add(roi, metric, v):
                    rows.append(
                        row(
                            member,
                            c,
                            roi,
                            metric,
                            "1",
                            v,
                            flags=flags,
                            band=band,
                            connectivity=method,
                        )
                    )

                deg, clust, local, glob = graph(mat, threshold, density)
                for i, ch in enumerate(picks):
                    for j in range(i + 1, len(picks)):
                        add(f"{ch}:{picks[j]}", method, mat[i, j])
                    for name, v in (
                        ("degree", deg[i]),
                        ("clustering", clust[i]),
                        ("local_efficiency", local[i]),
                    ):
                        add(ch, name, v)
                add("network", "global_efficiency", glob)
        values.append(blocks)
    return result(
        "connectivity",
        dict(
            bands=bands,
            channels=picks,
            threshold=threshold,
            density=density,
            rank_rtol=rank_rtol,
            effective_rank=ranks,
            warnings=["rank_deficient"] if min(ranks.values()) < len(picks) else [],
        ),
        rows,
        values,
        [
            axis("condition", conditions),
            axis("band", bands),
            axis("method", METHODS),
            {**axis("source", picks), "sensor_xy": sensor_xy(epochs)},
            axis("target", picks),
        ],
        "1",
        member,
    )
