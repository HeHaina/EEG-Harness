# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Presentation helpers for the desktop only; never change report rcParams."""
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtCore import Qt

from ..i18n import N_, tr


def nav_icon(key, color="#D9DFEB"):
    bodies = {
        "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
        "workbench": '<path d="M3 12h3l2.5-6 3.5 12 2.5-8 2 2H21"/>',
        "database": (
            '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
            '<path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5"/>'
            '<path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3"/>'
        ),
        "settings": (
            '<circle cx="12" cy="12" r="3"/>'
            '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
            'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
            'A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
            'a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
            'A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
            'a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
            'a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
            'a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09'
            'a1.65 1.65 0 0 0-1.51 1z"/>'
        ),
        "sun": (
            '<circle cx="12" cy="12" r="4"/>'
            '<path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41'
            'M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/>'
        ),
        "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    }
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" '
        f'stroke="{color}" fill="none" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.75">'
        f'{bodies[key]}</svg>'
    )
    pix = QPixmap()
    pix.loadFromData(svg.encode(), "SVG")
    return QIcon(pix)


def config_rows(cfg):
    rows = []
    filt = cfg.get("filter") or {}
    if isinstance(filt, dict) and filt:
        rows.append((N_("带通滤波"), f"{filt.get('l_freq', '—')} – {filt.get('h_freq', '—')} Hz"))
    if cfg.get("reference"):
        rows.append((N_("重参考"), tr("全脑平均参考") if cfg["reference"] == "average" else str(cfg["reference"])))
    if cfg.get("reference_stage"):
        stage_source = {"pre_ica": N_("ICA 前"), "post_ica": N_("ICA 后")}.get(cfg["reference_stage"])
        stage = tr(stage_source) if stage_source else str(cfg["reference_stage"])  # i18n: dynamic
        rows.append((N_("参考时机"), stage))
    if cfg.get("resample"):
        rows.append((N_("采样率"), f"{cfg['resample']} Hz"))
    ep = cfg.get("epoch") or {}
    if isinstance(ep, dict) and all(isinstance(ep.get(k), (int, float)) for k in ("tmin", "tmax")):
        rows.append((N_("分段窗口"), f"{1000 * ep['tmin']:g} ～ {1000 * ep['tmax']:g} ms"))
    ica = cfg.get("ica") or {}
    if isinstance(ica, dict) and ica:
        method = ica.get("method") or "FastICA"
        count = ica.get("n_components", tr("自动"))
        rows.append((N_("ICA 分解"), tr("{count} 成分 · {method}", count=count, method=method)))
    return rows


def style_canvas(fig, tokens):
    from matplotlib.text import Text

    # Keep CJK fallback for user-provided file names and channel/event labels,
    # independently of the selected interface language and report rcParams.
    for text in fig.findobj(match=Text):
        families = list(text.get_fontfamily())
        if "Microsoft YaHei" not in families:
            text.set_fontfamily([*families, "Microsoft YaHei"])
    bg = tokens.get("CANVAS_BG", tokens["CARD"])
    fg = tokens["BODY"]
    fig.set_facecolor(bg)
    for ax in (axis for main in fig.axes for axis in (main, *main.child_axes)):
        for tables in ax.tables:
            for cell in tables.get_celld().values():
                label = cell.get_text()
                label.set_color(fg)
                label.set_fontfamily([*label.get_fontfamily(), "Microsoft YaHei"])
                cell.set_facecolor(bg)
                cell.set_edgecolor(tokens["LINE"])
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg)
        for spine in ax.spines.values():
            spine.set_color(tokens["LINE"])
        for item in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            item.set_color(fg)
        if ax.get_legend():
            leg = ax.get_legend()
            leg.get_frame().set_facecolor(tokens["CARD"])
            leg.get_frame().set_edgecolor(tokens["LINE"])
            for item in leg.get_texts():
                item.set_color(fg)


def export_figure(parent, fig, appearance, filename):
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    path, selected = QFileDialog.getSaveFileName(parent, tr("导出当前图"), filename,
                                                "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
    if not path:
        return
    from pathlib import Path
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix({"PNG": ".png", "PDF": ".pdf", "SVG": ".svg"}[selected.split()[0]])
    resolution, accepted = QInputDialog.getItem(parent, tr("导出当前图"), tr("图像分辨率"),
                                               ["300 DPI", "600 DPI"], editable=False)
    if accepted:
        export_white(fig, path, appearance, dpi=int(resolution.split()[0]))


def export_white(fig, path, appearance, *, dpi=300):
    """Temporarily switch the displayed canvas to print colours, including vector output."""
    try:
        style_canvas(fig, {"CARD": "#ffffff", "CANVAS_BG": "#ffffff", "BODY": "#222222", "LINE": "#888888"})
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    finally:
        style_canvas(fig, appearance.tokens)
        fig.canvas.draw_idle()


def preview_epoch_qc(
    epochs,
    engine: str,
    *,
    job_id: str | None = None,
    store=None,
) -> dict:
    """Compute non-mutating QC threshold/AutoReject preview without silent all-pass fallback."""
    import json
    from pathlib import Path
    import mne
    import numpy as np

    total = len(epochs) if epochs is not None else 0
    if epochs is None or total == 0:
        return {
            "keep_mask": np.zeros(0, dtype=bool),
            "bad_indices": set(),
            "passed": 0,
            "flagged": 0,
            "total": 0,
            "label": tr("人工复核"),
            "threshold_uv": None,
            "source_artifact": None,
            "zero_passed": True,
        }

    # Resolve real AutoReject artifact suggestion if explicitly selected & present
    source_artifact = None
    if engine == "autoreject_artifact" and store and job_id:
        manifest = store.load_manifest(job_id)
        active_ep = store.active_id(job_id, "epochs")
        prop_art = next(
            (
                a for a in reversed(manifest.artifacts)
                if a.kind == "review" and a.step == "detect_epoch_artifacts" and not a.meta.get("superseded")
                and active_ep in (a.parents or [])
            ),
            None,
        )
        if prop_art is not None:
            p = store.job_dir(job_id) / "work" / prop_art.path
            if p.is_file():
                payload = json.loads(p.read_text(encoding="utf-8"))
                bads = {int(i) for i in payload.get("bad_trials", []) if 0 <= int(i) < total}
                keep_mask = np.ones(total, dtype=bool)
                if bads:
                    keep_mask[sorted(bads)] = False
                return {
                    "keep_mask": keep_mask,
                    "bad_indices": bads,
                    "passed": int(keep_mask.sum()),
                    "flagged": len(bads),
                    "total": total,
                    "label": tr("AutoReject 建议 ({aid})", aid=prop_art.artifact_id),
                    "threshold_uv": None,
                    "source_artifact": prop_art.artifact_id,
                    "zero_passed": not bool(keep_mask.any()),
                }
        engine = "ptp150"

    if engine == "manual":
        keep_mask = np.ones(total, dtype=bool)
        return {
            "keep_mask": keep_mask,
            "bad_indices": set(),
            "passed": total,
            "flagged": 0,
            "total": total,
            "label": tr("人工复核"),
            "threshold_uv": None,
            "source_artifact": None,
            "zero_passed": False,
        }

    thresh_uv = 100 if engine == "ptp100" else 150
    picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    if len(picks):
        ptp = np.ptp(epochs.get_data(picks=picks), axis=2).max(axis=1)
        bad_idx = {int(i) for i in np.flatnonzero(ptp > (thresh_uv * 1e-6)).tolist()}
    else:
        bad_idx = set()
    keep_mask = np.ones(total, dtype=bool)
    if bad_idx:
        keep_mask[sorted(bad_idx)] = False
    passed = int(keep_mask.sum())
    return {
        "keep_mask": keep_mask,
        "bad_indices": bad_idx,
        "passed": passed,
        "flagged": total - passed,
        "total": total,
        "label": tr("±{u} µV 峰峰值阈值预览", u=thresh_uv),
        "threshold_uv": thresh_uv,
        "source_artifact": source_artifact,
        "zero_passed": passed == 0,
    }


def plot_epoch_agg_compare(
    fig,
    epochs,
    ch: str,
    method: str,
    method_label: str,
    tokens: dict,
    *,
    negative: bool = False,
    empty_reason: str = "",
):
    """Plot dashed arithmetic Mean vs active robust epoch estimator (KDE / Trimmed / Median) on one axis."""
    from ..pipeline.strategies import evoked_aggregator

    fig.clear()
    ax = fig.add_subplot()
    if epochs is None or not len(epochs) or ch not in epochs.ch_names:
        ax.text(0.5, 0.5, empty_reason or tr("暂无可对比的保留试次"), ha="center", va="center")
        ax.axis("off")
        style_canvas(fig, tokens)
        return
    mean_ev = evoked_aggregator("mean").aggregate(epochs)
    rob_ev = evoked_aggregator(method).aggregate(epochs)
    ci = mean_ev.ch_names.index(ch)
    sign = -1 if negative else 1
    t_ms = mean_ev.times * 1000.0
    if method != "mean":
        ax.plot(t_ms, mean_ev.data[ci] * (sign * 1e6), "--", color=tokens["MUTED"], lw=1.2, label=tr("常规算术平均 (Mean)"))
        ax.plot(t_ms, rob_ev.data[ci] * (sign * 1e6), color=tokens["GOLD"], lw=1.8, label=method_label)
    else:
        ax.plot(t_ms, mean_ev.data[ci] * (sign * 1e6), color=tokens["GOLD"], lw=1.8, label=tr("常规算术平均 (Mean)"))
    ax.axvline(0, color=tokens["LINE"], linestyle="--", lw=0.7)
    ax.axhline(0, color=tokens["LINE"], lw=0.5)
    ax.set(xlabel=tr("时间 (ms)"), ylabel="µV", title=tr("{ch} · 试次均值叠图对比 (n={n})", ch=ch, n=len(epochs)))
    ax.legend(loc="upper right", fontsize=8, ncols=2)
    style_canvas(fig, tokens)


def resolve_scalp_boxes(
    coords: dict[str, tuple[float, float]],
    channels: list[str],
    box_w: float,
    box_h: float,
    *,
    area: tuple[float, float, float, float] = (0.04, 0.10, 0.96, 0.95),
) -> dict[str, list[float]]:
    """Compute collision-free [left, bottom, width, height] boxes for 2D scalp subplots."""
    import numpy as np

    located = [ch for ch in channels if ch in coords]
    if not located:
        return {}
    raw_pts = np.asarray([coords[ch][:2] for ch in located], dtype=float)
    mins = raw_pts.min(axis=0)
    spans = np.maximum(np.ptp(raw_pts, axis=0), 0.01)
    norm = (raw_pts - mins) / spans
    x_lo, y_lo, x_hi, y_hi = area
    x_span = max(0.05, (x_hi - x_lo) - box_w * 1.1)
    y_span = max(0.05, (y_hi - y_lo) - box_h * 1.2)
    centers = np.column_stack([
        (x_lo + box_w * 0.55) + x_span * norm[:, 0],
        (y_lo + box_h * 0.60) + y_span * norm[:, 1],
    ])
    anchors = centers.copy()
    min_dx, min_dy = box_w * 1.12, box_h * 1.22
    for _ in range(80):
        moved = False
        for i in range(len(located)):
            for j in range(i + 1, len(located)):
                dx, dy = centers[j, 0] - centers[i, 0], centers[j, 1] - centers[i, 1]
                ox, oy = min_dx - abs(dx), min_dy - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        sx = 0.5 * ox * (1.0 if dx >= 0 else -1.0)
                        centers[i, 0] -= sx
                        centers[j, 0] += sx
                    else:
                        sy = 0.5 * oy * (1.0 if dy >= 0 else -1.0)
                        centers[i, 1] -= sy
                        centers[j, 1] += sy
        centers += 0.05 * (anchors - centers)
        centers[:, 0] = np.clip(centers[:, 0], x_lo + box_w * 0.52, x_hi - box_w * 0.52)
        centers[:, 1] = np.clip(centers[:, 1], y_lo + box_h * 0.52, y_hi - box_h * 0.52)
        if not moved:
            break
    return {
        ch: [float(c[0] - box_w * 0.5), float(c[1] - box_h * 0.5), box_w, box_h]
        for ch, c in zip(located, centers)
    }


from PySide6.QtWidgets import QPushButton, QStyle, QStyleOptionButton, QStylePainter


class IconRailButton(QPushButton):
    def paintEvent(self, event):
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = "" if not option.icon.isNull() else option.text[:2]
        painter.drawControl(QStyle.CE_PushButton, option)

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(32, 29)

    minimumSizeHint = sizeHint
