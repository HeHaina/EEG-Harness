# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Unified, owner- and branch-isolated delivery basket persistence & figure rendering."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from matplotlib.figure import Figure
import numpy as np

from ..core.objects import new_id, now_iso, object_hash, sha256_file
from ..core.store import JobStore, atomic_write_json
from ..i18n import tr
from .erp_core_demo import SUBJECTS, demo_path, demo_summary_metrics, demo_tier, read_demo, subject_equal


@dataclass(frozen=True)
class BasketOwner:
    kind: str  # "golden_cohort" | "golden_member" | "job"
    owner_id: str  # cohort_id | f"{cohort_id}:{subject_id}" | job_id
    version: str = ""  # "mean" | "kde" | plan/artifact version

    @property
    def is_golden(self) -> bool:
        return self.kind in {"golden_cohort", "golden_member"}

    @property
    def subject_id(self) -> str | None:
        if self.kind == "golden_member" and ":" in self.owner_id:
            return self.owner_id.split(":", 1)[1]
        return None


def _selection_path(owner: BasketOwner, *, home: Path, store: JobStore | None = None) -> Path:
    if owner.kind == "job":
        target_store = store or JobStore(home)
        return target_store.job_dir(owner.owner_id) / "work" / "report_selection.json"
    safe_ver = (owner.version or "mean").replace("/", "_")
    if owner.kind == "golden_member" and owner.subject_id:
        cohort_part = object_hash([owner.owner_id.split(":", 1)[0]])[:12]
        slug = f"{owner.subject_id}-{cohort_part}"
    else:
        slug = object_hash([owner.owner_id])[:12]
    return Path(home).resolve() / "_baskets" / f"{owner.kind}-{slug}-{safe_ver}.json"


def _signature_key(entry: dict) -> tuple:
    params = entry.get("view_params") or {}
    norm_params = tuple((k, json.dumps(params[k], sort_keys=True, ensure_ascii=False)) for k in sorted(params))
    return (
        entry.get("artifact_id") or "",
        entry.get("view_type") or entry.get("kind") or "",
        entry.get("path") or "",
        norm_params,
    )


def normalize_entry(raw: dict, owner: BasketOwner, index: int = 0) -> dict:
    meta = dict(raw.get("meta") or {})
    params = dict(raw.get("view_params") or meta.get("view_params") or {})
    if "channel" not in params and meta.get("channel"):
        params["channel"] = meta["channel"]
    if "condition" not in params and meta.get("condition"):
        params["condition"] = meta["condition"]
    if "band" not in params and meta.get("band"):
        params["band"] = meta["band"]
    if owner.version and "branch" not in params and owner.is_golden:
        params["branch"] = owner.version
    chapter = raw.get("chapter") or "分析图件"
    if chapter == "ERP 图像":
        chapter = "分析图件"
    title = raw.get("title") or raw.get("caption") or meta.get("caption") or meta.get("condition") or Path(str(raw.get("path") or "item")).name
    return {
        **raw,
        "item_id": raw.get("item_id") or f"BSK-{object_hash([owner.owner_id, owner.version, _signature_key(raw)])[:12]}",
        "owner_kind": raw.get("owner_kind") or owner.kind,
        "owner_id": raw.get("owner_id") or owner.owner_id,
        "run_or_branch": raw.get("run_or_branch") or owner.version,
        "artifact_id": raw.get("artifact_id") or "",
        "path": raw.get("path") or "",
        "kind": raw.get("kind") or "figure",
        "view_type": raw.get("view_type") or raw.get("kind") or "figure",
        "view_params": params,
        "title": title,
        "caption": raw.get("caption") or title,
        "chapter": chapter,
        "enabled": bool(raw.get("enabled", True)),
        "order": int(raw.get("order", index)),
        "added_at": raw.get("added_at") or now_iso(),
        "meta": meta,
    }


def load_basket(owner: BasketOwner, *, home: Path, store: JobStore | None = None) -> list[dict]:
    path = _selection_path(owner, home=home, store=store)
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return []
    except (OSError, json.JSONDecodeError):
        return []
    items = [normalize_entry(row, owner, i) for i, row in enumerate(rows) if isinstance(row, dict)]
    items.sort(key=lambda entry: entry.get("order", 0))
    for idx, item in enumerate(items):
        item["order"] = idx
    return items


def save_basket(owner: BasketOwner, items: list[dict], *, home: Path, store: JobStore | None = None) -> list[dict]:
    path = _selection_path(owner, home=home, store=store)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = []
    for idx, row in enumerate(items):
        entry = normalize_entry(row, owner, idx)
        entry["order"] = idx
        normalized.append(entry)
    atomic_write_json(path, normalized)
    return normalized


def add_basket_item(owner: BasketOwner, entry: dict, *, home: Path, store: JobStore | None = None) -> tuple[list[dict], bool]:
    items = load_basket(owner, home=home, store=store)
    candidate = normalize_entry(entry, owner, len(items))
    sig = _signature_key(candidate)
    existing = next((item for item in items if _signature_key(item) == sig), None)
    if existing is not None:
        was_enabled = existing.get("enabled", True)
        existing["enabled"] = True
        save_basket(owner, items, home=home, store=store)
        return items, not was_enabled
    items.append(candidate)
    saved = save_basket(owner, items, home=home, store=store)
    return saved, True


def toggle_basket_item(owner: BasketOwner, item_id: str, enabled: bool, *, home: Path, store: JobStore | None = None) -> list[dict]:
    items = load_basket(owner, home=home, store=store)
    for item in items:
        if item["item_id"] == item_id:
            item["enabled"] = bool(enabled)
    return save_basket(owner, items, home=home, store=store)


def move_basket_item(owner: BasketOwner, index: int, delta: int, *, home: Path, store: JobStore | None = None) -> tuple[list[dict], int]:
    items = load_basket(owner, home=home, store=store)
    target = index + delta
    if not (0 <= index < len(items) and 0 <= target < len(items)):
        return items, index
    items[index], items[target] = items[target], items[index]
    saved = save_basket(owner, items, home=home, store=store)
    return saved, target


def remove_basket_item(owner: BasketOwner, index: int, *, home: Path, store: JobStore | None = None) -> list[dict]:
    items = load_basket(owner, home=home, store=store)
    if 0 <= index < len(items):
        items.pop(index)
    return save_basket(owner, items, home=home, store=store)


def enabled_items(items: list[dict]) -> list[dict]:
    return [item for item in sorted(items, key=lambda row: row.get("order", 0)) if item.get("enabled", True)]


def _apply_font(fig: Figure, lang: str) -> None:
    if lang == "zh-CN":
        from matplotlib.text import Text
        families = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        for text in fig.findobj(match=Text):
            text.set_fontfamily(families)
        for ax in fig.axes:
            for tbl in ax.tables:
                for cell in tbl.get_celld().values():
                    cell.get_text().set_fontfamily(families)


def render_golden_item_figure(golden_root: Path, demo: dict, owner: BasketOwner, item: dict, *, lang: str = "zh-CN", negative_up: bool = False) -> tuple[Figure, str]:
    """Render an exact Figure for a Golden Demo basket item; raise loudly if product/channel absent."""
    view_type = item.get("view_type") or item.get("kind") or ""
    params = item.get("view_params") or {}
    branch = params.get("branch") or owner.version or "mean"
    subject = owner.subject_id
    if view_type == "golden_erp" or item.get("kind") == "erp":
        channel = params.get("channel")
        if not channel:
            raise ValueError(tr("交付篮中的 ERP 条目缺少目标导联参数，拒绝回退默认值。"))
        if branch == "kde" and "kde" not in demo:
            raise ValueError(tr("当前示范包未包含 KDE 稳健聚合分支产物。"))
        rel = demo["kde"]["erp"] if branch == "kde" else demo["erp"]
        with np.load(demo_path(golden_root, rel), allow_pickle=False) as archive:
            times = archive["times_s"] * 1000.0
            channels = list(map(str, archive["channels"]))
            if channel not in channels:
                raise ValueError(tr("当前示范结果中缺少导联 {channel} 的 ERP 产物。", channel=channel))
            waves = archive["waves_uv"][:, :, channels.index(channel)]
        individual, mean, sem = subject_equal(waves)
        if subject:
            if subject not in SUBJECTS:
                raise ValueError(tr("未知示范成员：{subject}", subject=subject))
            values, error = individual[SUBJECTS.index(subject)], None
        else:
            values, error = mean, sem
        compare_ch = params.get("compare_channel")
        labels = [tr("靶刺激", lang=lang), tr("非靶刺激", lang=lang), tr("靶减非靶", lang=lang)]
        colors = ("#4398c9", "#ce9b53", "#429c85")
        fig = Figure(figsize=(8.2, 3.6), layout="constrained")
        ax = fig.add_subplot()
        for idx, (label, color, curve) in enumerate(zip(labels, colors, values)):
            ax.plot(times, curve, color=color, label=label, lw=1.7)
            if error is not None:
                ax.fill_between(times, curve - error[idx], curve + error[idx], color=color, alpha=0.16)
        if compare_ch and compare_ch != channel and subject:
            if compare_ch not in channels:
                raise ValueError(tr("缺少对比导联 {channel} 的 ERP 产物。", channel=compare_ch))
            with np.load(demo_path(golden_root, rel), allow_pickle=False) as archive:
                other = archive["waves_uv"][SUBJECTS.index(subject), :, channels.index(compare_ch)]
            other_diff = other[0] - other[1]
            ax.plot(times, other_diff, "--", color="#9872c3", label=compare_ch, lw=1.4)
            ax.plot(times, values[2] - other_diff, ":", color="#a47c88", label=f"{channel} - {compare_ch}", lw=1.4)
        ax.axvline(0, color="0.5", linestyle="--", lw=0.7)
        ax.axhline(0, color="0.5", lw=0.5)
        if negative_up:
            ax.invert_yaxis()
        subject_label = subject or tr("整批总览", lang=lang)
        caption = f"ERP CORE P3 · {subject_label} · {channel} · ERP ({branch})"
        ax.set(xlabel=tr("时间 (ms)", lang=lang), ylabel="µV", title=caption)
        ax.legend(loc="best", fontsize=8.5, ncols=2, frameon=True)
        _apply_font(fig, lang)
        return fig, caption

    if not subject:
        raise ValueError(tr("整批总览缺少成员级 {kind} 图件，请在具体被试内选用。", kind=view_type))
    member = next((m for m in demo["members"] if m["subject_id"] == subject), None)
    if member is None:
        raise ValueError(tr("未知示范成员：{subject}", subject=subject))
    features = member.get("features") or {}
    key = {
        "feature_spectral": "spectral",
        "spectral": "spectral",
        "continuous_psd": "continuous_psd",
        "feature_tfr": "tfr",
        "tfr": "tfr",
        "feature_connectivity": "connectivity",
        "connectivity": "connectivity",
    }.get(view_type)
    if not key or key not in features:
        raise ValueError(tr("当前示范资源缺少 {subject} 的「{item}」产物（需完整本地示范包）。", subject=subject, item=item.get("title") or view_type))
    feat_path = demo_path(golden_root, features[key])
    if not feat_path.is_file():
        raise ValueError(tr("特征文件不存在：{path}", path=features[key]))

    if key == "spectral":
        from ..measures.base import FeatureResult
        channel = params.get("channel")
        condition = params.get("condition")
        band = params.get("band")
        power_mode = params.get("power") or "absolute_power"
        if not channel:
            raise ValueError(tr("频谱交付条目缺少导联参数。"))
        result = FeatureResult.load(feat_path.parent.parent, feat_path.parent.name)
        axes_map = {ax["name"]: ax["values"] for ax in result.tensor.axes}
        channels = list(axes_map.get("channel") or [])
        conditions = list(axes_map.get("condition") or [])
        if channel not in channels:
            raise ValueError(tr("频谱产物中不存在导联 {channel}。", channel=channel))
        if not condition or condition not in conditions:
            condition = conditions[0]
        bands = list((result.spec.parameters.get("bands") or {}).keys())
        if not band or (bands and band not in bands):
            band = "Alpha" if "Alpha" in bands else (bands[0] if bands else "")
        fig = Figure(figsize=(8.8, 5.8), layout="constrained")
        psd_ax, bar_ax, scalp_ax, info_ax = fig.subplots(2, 2).flat
        ci = conditions.index(condition)
        chi = channels.index(channel)
        freqs = np.asarray(axes_map["frequency_hz"], dtype=float)
        psd_vals = np.asarray(result.tensor.values[ci, chi], dtype=float)
        short_cond = condition if len(condition) <= 22 else condition[:20] + "…"
        psd_ax.plot(freqs, psd_vals, color="#4398c9", lw=1.7, label=f"{short_cond} · {channel}")
        psd_ax.set(xlabel="Hz", ylabel="µV²/Hz", title=f"{subject} · {channel} · PSD")
        psd_ax.legend(loc="best", fontsize=7.5, frameon=True)

        rows = [r for r in result.rows if r.get("method") == power_mode and r.get("value") is not None]
        power_lookup = {(r["condition"], r["band"], r["roi"]): float(r["value"]) for r in rows}
        if bands:
            width = 0.78 / max(1, len(conditions))
            for idx, cond in enumerate(conditions):
                short_c = cond if len(cond) <= 18 else cond[:16] + "…"
                bar_ax.bar(
                    np.arange(len(bands)) - 0.39 + (idx + 0.5) * width,
                    [power_lookup.get((cond, b, channel), np.nan) for b in bands],
                    width,
                    label=short_c,
                )
            bar_ax.set_xticks(range(len(bands)), bands, fontsize=8)
            bar_ax.legend(loc="upper right", fontsize=7.2, ncols=1, frameon=True)
        bar_ax.set_ylabel("µV²" if power_mode == "absolute_power" else tr("相对功率", lang=lang))
        bar_ax.set_title(tr("分频段功率", lang=lang))

        import mne
        sensor_xy = next((ax.get("sensor_xy") for ax in result.tensor.axes if ax.get("sensor_xy")), None)
        if not sensor_xy:
            pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
            sensor_xy = {name: pos[name][:2] for name in channels if name in pos}
        pts = [name for name in channels if name in sensor_xy and np.isfinite(power_lookup.get((condition, band, name), np.nan))]
        if pts:
            xy = np.asarray([sensor_xy[name][:2] for name in pts], dtype=float)
            xy = xy / (np.linalg.norm(xy, axis=1).max() or 1.0)
            vals = np.asarray([power_lookup[(condition, band, name)] for name in pts], dtype=float)
            from matplotlib.patches import Circle
            scalp_ax.add_patch(Circle((0, 0), 1.08, fill=False, color="#777777"))
            if len(xy) >= 3 and np.ptp(vals) > 0:
                scalp_ax.tricontourf(*xy.T, vals, levels=12, cmap="viridis")
            marks = scalp_ax.scatter(*xy.T, c=vals, s=28, cmap="viridis", edgecolor="white", linewidth=0.6, zorder=3)
            show_all = len(pts) <= 12
            for name, pair in zip(pts, xy):
                if name == channel:
                    scalp_ax.scatter(pair[0], pair[1], s=78, facecolors="none", edgecolor="#e2b45b", linewidth=1.8, zorder=4)
                    scalp_ax.annotate(name, pair, xytext=(5, 4), textcoords="offset points", fontsize=7.5,
                                      fontweight="bold", color="#202938",
                                      bbox=dict(boxstyle="round,pad=0.16", fc="#f7e8c6", ec="#c99335", lw=0.7), zorder=5)
                elif show_all:
                    scalp_ax.annotate(name, pair, xytext=(2, 2), textcoords="offset points", fontsize=6.2)
            scalp_ax.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
            fig.colorbar(marks, ax=scalp_ax, shrink=0.72, pad=0.04)
        scalp_ax.axis("off")
        scalp_ax.set_title(f"{band} ({channel})")

        metric_names = {
            "band_ratio": tr("频段比值", lang=lang),
            "frontal_asymmetry": tr("前额不对称", lang=lang),
            "permutation_entropy": tr("排列熵", lang=lang),
            "sample_entropy": tr("样本熵", lang=lang),
        }
        table_rows = []
        for row in result.rows:
            if row.get("condition") != condition or row.get("method") not in metric_names or row.get("value") is None:
                continue
            if row.get("roi") != channel and row.get("method") != "frontal_asymmetry":
                continue
            table_rows.append((metric_names[row["method"]], row.get("band") or row.get("roi"), f"{row['value']:.3g}"))
        info_ax.axis("off")
        if table_rows:
            tbl = info_ax.table(
                cellText=table_rows[:10],
                colLabels=[tr("指标", lang=lang), tr("频段 / 导联", lang=lang), tr("值", lang=lang)],
                colWidths=[0.38, 0.36, 0.26],
                loc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.2)
            tbl.scale(1.0, 1.22)
        caption = f"ERP CORE P3 · {subject} · {channel} · PSD ({condition} · {band})"
        _apply_font(fig, lang)
        return fig, caption

    if key == "tfr":
        from ..measures.base import FeatureResult
        from ..measures.tfr import baseline
        channel = params.get("channel")
        if not channel:
            raise ValueError(tr("时频交付条目缺少导联参数。"))
        result = FeatureResult.load(feat_path.parent.parent, feat_path.parent.name)
        axes_map = {ax["name"]: ax["values"] for ax in result.tensor.axes}
        channels = list(axes_map.get("channel") or [])
        conditions = list(axes_map.get("condition") or [])
        methods = list(axes_map.get("method") or [])
        if channel not in channels:
            raise ValueError(tr("时频产物中不存在导联 {channel}。", channel=channel))
        cond = params.get("A") or params.get("condition") or conditions[0]
        method = params.get("method") or methods[0]
        bl_mode = params.get("baseline") or "db"
        times = np.asarray(axes_map["time_ms"], dtype=float)
        freqs = np.asarray(axes_map["frequency_hz"], dtype=float)
        start = float(params.get("start", times[0]))
        end = float(params.get("end", min(0.0, float(times[-1]))))
        cube = baseline(result.tensor.values[conditions.index(cond), methods.index(method)], times, bl_mode, [start, end])
        mat = cube[channels.index(channel)]
        fig = Figure(figsize=(8.2, 4.0), layout="constrained")
        ax = fig.add_subplot()
        heat = ax.pcolormesh(times, freqs, mat, shading="auto")
        unit = {"db": "dB", "percent": "%", "zscore": "z"}.get(bl_mode, "1" if method == "itpc" else "µV²")
        fig.colorbar(heat, ax=ax, label=unit)
        caption = f"ERP CORE P3 · {subject} · {channel} · {method.upper()} ({cond})"
        ax.set(xlabel=tr("时间 (ms)", lang=lang), ylabel="Hz", title=caption)
        _apply_font(fig, lang)
        return fig, caption

    if key == "connectivity":
        from ..measures.base import FeatureResult
        result = FeatureResult.load(feat_path.parent.parent, feat_path.parent.name)
        axes_map = {ax["name"]: ax["values"] for ax in result.tensor.axes}
        cond = params.get("condition") or axes_map["condition"][0]
        band = params.get("band") or axes_map["band"][0]
        method = params.get("method") or axes_map["method"][0]
        mat = result.tensor.values[axes_map["condition"].index(cond), axes_map["band"].index(band), axes_map["method"].index(method)]
        names = list(axes_map["source"])
        fig = Figure(figsize=(6.8, 5.6), layout="constrained")
        ax = fig.add_subplot()
        im = ax.imshow(mat)
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(names)), axes_map["target"], rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        caption = f"ERP CORE P3 · {subject} · {band} · {method.upper()} ({cond})"
        ax.set_title(caption)
        _apply_font(fig, lang)
        return fig, caption

    raise ValueError(tr("不支持的交付视图类型：{kind}", kind=view_type))


def export_golden_tables(
    golden_root: Path,
    owner: BasketOwner,
    destination_dir: Path,
) -> Path:
    """Export Golden summary-metrics.csv and kde-sensitivity.csv filtered by owner.subject_id."""
    out = Path(destination_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subject = owner.subject_id
    summary = demo_summary_metrics(golden_root, branch=owner.version or "mean")
    norm_subject = str(subject or "").strip().upper()
    with (out / "summary-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow([
            "subject_id",
            "job_id",
            "physical_trials",
            "target_kept",
            "nontarget_kept",
            "target_300_600_uv",
            "nontarget_300_600_uv",
            "diff_300_600_uv",
        ])
        for m in summary["members"]:
            if norm_subject and str(m.get("subject_id") or "").strip().upper() != norm_subject:
                continue
            w.writerow([
                m["subject_id"],
                m["job_id"],
                m["physical_trials"],
                m["target_kept"],
                m["nontarget_kept"],
                m["target_300_600_uv"],
                m["nontarget_300_600_uv"],
                m["diff_300_600_uv"],
            ])

    kde_cmp = Path(golden_root) / "kde-sensitivity.csv"
    if kde_cmp.is_file():
        with kde_cmp.open("r", newline="", encoding="utf-8-sig") as src:
            reader = csv.DictReader(src)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if norm_subject:
            rows = [r for r in rows if str(r.get("subject_id") or "").strip().upper() == norm_subject]
        with (out / "kde-sensitivity.csv").open("w", newline="", encoding="utf-8") as dst:
            writer = csv.DictWriter(dst, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(rows)
    return out


def export_golden_vector_bundle(
    golden_root: Path,
    demo: dict,
    owner: BasketOwner,
    items: list[dict],
    destination_dir: Path,
    *,
    lang: str = "zh-CN",
    negative_up: bool = False,
) -> Path:
    selected = enabled_items(items)
    if not selected:
        raise ValueError(tr("当前交付篮为空，请先勾选至少一项内容。"))
    out = Path(destination_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    exported = []
    import matplotlib as mpl
    with mpl.rc_context({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False}):
        for idx, item in enumerate(selected, 1):
            fig, caption = render_golden_item_figure(golden_root, demo, owner, item, lang=lang, negative_up=negative_up)
            stem = f"{idx:02d}-{(item.get('view_params') or {}).get('channel', 'item')}-{item.get('view_type', 'fig')}"
            safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
            for ext in ("png", "svg", "pdf"):
                target = out / f"{safe_stem}.{ext}"
                fig.savefig(target, dpi=300, bbox_inches="tight", pad_inches=0.14)
            exported.append({"order": idx, "item_id": item["item_id"], "title": caption, "file_stem": safe_stem})
    atomic_write_json(out / "figures-manifest.json", {"owner": owner.owner_id, "branch": owner.version, "figures": exported})
    return out
