# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Publication-ready Motor Imagery 0–4 s C3/C4 ERD/ERS curves and summary bundle exporter."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mne
import numpy as np
import pandas as pd

from ..application.wizard import record_display_name
from ..i18n import tr
from ..measures.erp import available_conditions
from ..measures.mi import erd_ers_curves
from .dl import publish


def _infer_condition_groups(epochs_by_branch: dict[str, mne.BaseEpochs]) -> list[tuple[str, str, str, list[str]]]:
    """Return list of (group_key, title, branch_key, conditions) for pure imagery vs motor-plan conditions."""
    groups: list[tuple[str, str, str, list[str]]] = []
    if "long" in epochs_by_branch and "short" in epochs_by_branch:
        c_long = sorted(available_conditions(epochs_by_branch["long"]))
        c_short = sorted(available_conditions(epochs_by_branch["short"]))
        if c_long:
            groups.append(("pure_imagery", tr("纯运动想象 (1/2)"), "long", c_long))
        if c_short:
            groups.append(("motor_plan", tr("先想后动规划 (3/4)"), "short", c_short))
        return groups

    # Single active epochs object: group conditions into pure (1/2, pure_*, long_*) and move (3/4, move_*, short_*)
    bkey = next(iter(epochs_by_branch))
    all_conds = sorted(available_conditions(epochs_by_branch[bkey]))
    pure = [c for c in all_conds if any(tok in c.lower() for tok in ("pure", "long", "c1_", "c2_")) or c in {"1", "2"}]
    move = [c for c in all_conds if any(tok in c.lower() for tok in ("move", "short", "plan", "c3_", "c4_")) or c in {"3", "4"}]
    if pure:
        groups.append(("pure_imagery", tr("纯运动想象 (1/2)"), bkey, pure))
    if move:
        groups.append(("motor_plan", tr("先想后动规划 (3/4)"), bkey, move))
    remaining = [c for c in all_conds if c not in pure and c not in move]
    if remaining:
        groups.append(("motor_imagery", tr("手部运动想象"), bkey, remaining))
    return groups


def _plot_erd_ers_panel(
    times_s: np.ndarray,
    channels: list[str],
    group_curves: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    title: str,
    out_stem: Path,
    individual_curves: dict[str, dict[str, dict[str, list[np.ndarray]]]] | None = None,
) -> list[Path]:
    """Render white-background 2-panel (C3 | C4) 0–4 s ERD/ERS curve figure as 300 DPI PNG and SVG."""
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk_font = next(
        (f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "WenQuanYi Micro Hei") if f in available_fonts),
        "DejaVu Sans",
    )

    fig = Figure(figsize=(10.5, 4.4), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(channels), sharey=True)
    if len(channels) == 1:
        axes = [axes]

    palette = ["#1F4E79", "#C0504D", "#2E7D32", "#7B1FA2"]
    conds = list(group_curves.keys())

    for ax, ch in zip(axes, channels):
        ax.set_facecolor("white")
        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
        ax.axvline(0.0, color="#888888", linestyle="--", linewidth=0.8)
        for ci, cond in enumerate(conds):
            color = palette[ci % len(palette)]
            for band, ls, alpha_fill in (("mu", "-", 0.18), ("beta", "--", 0.08)):
                entry = (group_curves.get(cond) or {}).get(band, {}).get(ch)
                if not entry:
                    continue
                mean_arr = np.asarray(entry["mean"], dtype=float)
                sem_arr = np.asarray(entry["sem"], dtype=float)
                if individual_curves and band == "mu":
                    for ind in (individual_curves.get(cond) or {}).get(band, {}).get(ch, []):
                        if len(ind) == len(times_s):
                            ax.plot(times_s, ind, color=color, alpha=0.18, linewidth=0.8)
                band_lbl = "mu (8-13Hz)" if band == "mu" else "beta (13-30Hz)"
                ax.plot(times_s, mean_arr, color=color, linestyle=ls, linewidth=1.8 if band == "mu" else 1.25,
                        label=f"{cond} · {band_lbl}")
                if np.any(sem_arr > 0):
                    ax.fill_between(times_s, mean_arr - sem_arr, mean_arr + sem_arr, color=color, alpha=alpha_fill, linewidth=0)
        ax.set_title(ch, fontsize=11, fontweight="bold", fontfamily=cjk_font)
        ax.set_xlabel("Time (s)", fontsize=9.5, fontfamily=cjk_font)
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("ERD / ERS (%)", fontsize=9.5, fontfamily=cjk_font)
    axes[-1].legend(prop={"family": cjk_font, "size": 7.8}, loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99, fontfamily=cjk_font)
    fig.text(
        0.5,
        0.01,
        "Pfurtscheller (1999) trial-averaged baseline (-0.5 to 0.0 s): negative % = ERD (suppression), positive % = ERS (increase)",
        ha="center",
        fontsize=8,
        color="#555555",
        fontfamily=cjk_font,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))

    saved: list[Path] = []
    for ext in ("png", "svg"):
        dest = out_stem.with_suffix(f".{ext}")
        fig.savefig(dest, dpi=300 if ext == "png" else None, facecolor="white")
        saved.append(dest)
    return saved


def export_mi_report(
    store,
    jids: list[str],
    out_dir: str | Path,
    *,
    channels: tuple[str, ...] = ("C3", "C4"),
    baseline: tuple[float, float] = (-0.5, 0.0),
    plot_window: tuple[float, float] = (0.0, 4.0),
) -> dict[str, Any]:
    """Export single-subject + group 0–4 s C3/C4 ERD/ERS curves (PNG 300 dpi + SVG) and summary CSV."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if not jids:
        raise ValueError(tr("没有可用于导出运动想象 ERD/ERS 报告的执行任务。"))

    summary_rows: list[dict[str, Any]] = []
    # group_key -> cond -> band -> ch -> list[np.ndarray]
    group_bucket: dict[str, dict[str, dict[str, dict[str, list[np.ndarray]]]]] = {}
    group_median_bucket: dict[str, dict[str, dict[str, dict[str, list[np.ndarray]]]]] = {}
    contributors: dict[tuple[str, str, str, str], list[tuple[str, int, int]]] = {}
    group_titles: dict[str, str] = {}
    group_times: dict[str, np.ndarray] = {}
    group_channels: dict[str, list[str]] = {}
    subject_ids: list[str] = []
    all_warnings: list[str] = []
    total_outlier_trials = 0
    robust_enabled_any = False

    with TemporaryDirectory(dir=out_root) as tmp:
        folder = Path(tmp) / "mi_report"
        folder.mkdir(parents=True, exist_ok=True)
        generated_plots: list[str] = []

        for jid in jids:
            cfg = store.load_config(jid) or {}
            job = store.load_job(jid) or {}
            mi_cfg = cfg.get("mi") or {}
            robust_trials = bool(mi_cfg.get("robust_trials", True))
            mad_threshold = float(mi_cfg.get("mad_threshold", 3.0))
            if robust_trials:
                robust_enabled_any = True
            sid = str((cfg.get("identity") or {}).get("subject_id") or "")
            if not sid:
                sid = record_display_name(job.get("input_root") or jid)
            safe_sid = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in sid)
            subject_ids.append(sid)

            # Load dual branches if present, otherwise active epochs
            ep_branches: dict[str, mne.BaseEpochs] = {}
            for bname in ("long", "short"):
                bp = store.active_path(jid, f"epochs:{bname}")
                if bp and bp.is_file():
                    ep_branches[bname] = mne.read_epochs(bp, preload=True, verbose=False)
            if not ep_branches:
                ep_path = store.active_path(jid, "epochs")
                if not ep_path or not ep_path.is_file():
                    raise ValueError(tr("任务 {jid} 尚未生成已审签的分段（Epochs）产物。", jid=jid))
                ep_branches["active"] = mne.read_epochs(ep_path, preload=True, verbose=False)

            groups = _infer_condition_groups(ep_branches)
            for gkey, gtitle, bkey, conds in groups:
                ep = ep_branches[bkey]
                avail_ch = [c for c in channels if c in ep.ch_names]
                if len(avail_ch) != len(channels):
                    raise ValueError("missing_mi_plot_channel")
                res = erd_ers_curves(
                    ep,
                    channels=tuple(avail_ch),
                    conditions=conds,
                    baseline=baseline,
                    plot_window=plot_window,
                    robust_trials=robust_trials,
                    mad_threshold=mad_threshold,
                )
                for wmsg in res.get("warnings") or []:
                    all_warnings.append(f"{sid}: {wmsg}")
                for qinfo in (res.get("trial_qc") or {}).values():
                    total_outlier_trials += len(qinfo.get("outlier_indices") or [])

                t_arr = np.asarray(res["times_s"], dtype=float)
                if not np.allclose(t_arr[[0, -1]], plot_window, atol=1 / ep.info["sfreq"], rtol=0):
                    raise ValueError("mi_plot_window_outside_epochs")
                group_titles[gkey] = gtitle
                group_channels[gkey] = list(res["channels"])
                if gkey not in group_times:
                    group_times[gkey] = t_arr

                # Render single-subject PNG + SVG
                stem = folder / f"sub-{safe_sid}_{gkey}_erd_ers"
                saved = _plot_erd_ers_panel(
                    t_arr,
                    list(res["channels"]),
                    res["curves"],
                    title=f"{sid} · {gtitle} ({plot_window[0]:g}–{plot_window[1]:g} s ERD/ERS)",
                    out_stem=stem,
                )
                generated_plots.extend(p.name for p in saved)

                # Accumulate summary rows & group curves
                for cond, band_map in res["curves"].items():
                    for band, ch_map in band_map.items():
                        for ch, stats in ch_map.items():
                            arr = np.asarray(stats["mean"], dtype=float)
                            med_arr = np.asarray(stats["median"], dtype=float)
                            ref_t = group_times[gkey]
                            if not np.array_equal(t_arr, ref_t):
                                arr = np.interp(ref_t, t_arr, arr)
                                med_arr = np.interp(ref_t, t_arr, med_arr)
                            group_bucket.setdefault(gkey, {}).setdefault(cond, {}).setdefault(band, {}).setdefault(ch, []).append(arr)
                            group_median_bucket.setdefault(gkey, {}).setdefault(cond, {}).setdefault(band, {}).setdefault(ch, []).append(med_arr)
                            counts = contributors.setdefault((gkey, cond, band, ch), [])
                            counts.append((sid, int(stats["n_trials"]), int(stats.get("n_outlier_trials") or 0)))
                            summary_rows.append({
                                "subject_id": sid,
                                "n_subjects": 1,
                                "group": gkey,
                                "condition": cond,
                                "channel": ch,
                                "band": band,
                                "mean_pct": round(float(stats["mean_pct"]), 3),
                                "median_pct": round(float(stats["median_pct"]), 3),
                                "min_erd_pct": round(float(stats["min_erd_pct"]), 3),
                                "max_ers_pct": round(float(stats["max_ers_pct"]), 3),
                                "mean_median_max_diff_pct": round(float(stats.get("mean_median_max_diff_pct") or 0.0), 3),
                                "n_trials": int(stats["n_trials"]),
                                "n_outlier_trials": int(stats.get("n_outlier_trials") or 0),
                                "outlier_trial_indices": ",".join(str(i) for i in (stats.get("outlier_trial_indices") or [])),
                                "mean_median_divergent": bool(stats.get("mean_median_divergent")),
                                "sign_convention": res["sign_convention"],
                            })

        # Render group-average figures
        for gkey, cond_map in group_bucket.items():
            ref_t = group_times[gkey]
            chs = group_channels[gkey]
            g_curves: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
            for cond, band_map in cond_map.items():
                for band, ch_map in band_map.items():
                    for ch, arrs in ch_map.items():
                        counts = contributors[gkey, cond, band, ch]
                        n_subjects = len({sid for sid, _, _ in counts})
                        mat = np.vstack(arrs)
                        med_mat = np.vstack(group_median_bucket[gkey][cond][band][ch])
                        mean_c = mat.mean(axis=0)
                        median_c = np.median(med_mat, axis=0)
                        sem_c = mat.std(axis=0, ddof=1) / np.sqrt(len(arrs)) if len(arrs) > 1 else np.zeros_like(mean_c)
                        g_max_diff = float(np.max(np.abs(mean_c - median_c)))
                        g_div = bool(g_max_diff >= 50.0 or abs(float(mean_c.mean()) - float(median_c.mean())) >= 25.0)
                        g_curves.setdefault(cond, {}).setdefault(band, {})[ch] = {
                            "mean": mean_c.tolist(),
                            "median": median_c.tolist(),
                            "sem": sem_c.tolist(),
                            "n_subjects": n_subjects,
                        }
                        summary_rows.append({
                            "subject_id": "GROUP_MEAN",
                            "group": gkey,
                            "condition": cond,
                            "channel": ch,
                            "band": band,
                            "mean_pct": round(float(mean_c.mean()), 3),
                            "median_pct": round(float(median_c.mean()), 3),
                            "min_erd_pct": round(float(mean_c.min()), 3),
                            "max_ers_pct": round(float(mean_c.max()), 3),
                            "mean_median_max_diff_pct": round(g_max_diff, 3),
                            "n_subjects": n_subjects,
                            "n_trials": sum(n for _, n, _ in counts),
                            "n_outlier_trials": sum(n for _, _, n in counts),
                            "outlier_trial_indices": "",
                            "mean_median_divergent": g_div,
                            "sign_convention": "negative_is_ERD_positive_is_ERS",
                        })
            stem = folder / f"group_{gkey}_erd_ers"
            saved = _plot_erd_ers_panel(
                ref_t,
                chs,
                g_curves,
                title=f"Group (n={len(set(subject_ids))}) · {group_titles[gkey]} ({plot_window[0]:g}–{plot_window[1]:g} s ERD/ERS)",
                out_stem=stem,
                individual_curves=cond_map,
            )
            generated_plots.extend(p.name for p in saved)

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(folder / "mi_erd_ers_summary.csv", index=False, encoding="utf-8-sig")
        meta = {
            "export_type": "mi_report",
            "n_subjects": len(set(subject_ids)),
            "subjects": sorted(set(subject_ids)),
            "groups": sorted(group_bucket.keys()),
            "channels": list(channels),
            "baseline_s": list(baseline),
            "plot_window_s": list(plot_window),
            "sign_convention": "negative_is_ERD_positive_is_ERS",
            "n_figures": len(generated_plots),
            "robust_trials": robust_enabled_any,
            "total_outlier_trials": total_outlier_trials,
            "warnings": all_warnings,
        }
        (folder / "mi_report_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        exported = publish(out_root, folder, meta)
    return {
        "directory": exported["directory"],
        "manifest": exported["manifest"],
        "summary": meta,
    }
