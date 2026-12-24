# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Draw the two labels inside a single list row, sized from its current font."""
from PySide6.QtCore import Qt, QSize, QRect
from PySide6.QtGui import QPalette, QFont
from PySide6.QtWidgets import QStyledItemDelegate, QStyle


from ..i18n import N_, tr

_SECTIONS = (N_("数据入场与体检"), N_("独立成分分析"), N_("分段与试次质控"),
             N_("连续波形核查"), N_("五维特征与统计"), N_("交付与导出中心"))
PHASE_LABELS = (N_("入场与预处理"), N_("ICA 复核"), *_SECTIONS[2:5])


def grouped_artifacts(artifacts):
    from .app import step_description

    groups = [[] for _ in _SECTIONS]
    types = {"event_evidence": (0, "CHK", N_("事件与通道复核")),
             "raw": (3, "RAW", N_("连续波形")), "ica_fit": (1, "ICA", N_("ICA 分解")),
             "epochs": (2, "EPO", N_("分段")), "evoked": (4, "ERP", N_("ERP 波形")),
             "table": (4, "TBL", N_("结果表")), "figure": (4, "FIG", N_("分析图")),
             "report": (5, "RPT", N_("报告草稿")), "dl_tensor": (4, "DL", N_("按被试导出 DL"))}
    features = {"dual_gfp": ("GFP", N_("双 GFP")), "spectral": ("PSD", N_("频谱")),
                "tfr": ("TFR", N_("时频")), "connectivity": ("NET", N_("脑网络"))}
    for artifact in artifacts:
        meta = artifact.get("meta", {})
        if meta.get("superseded"):
            continue
        kind, step = artifact["kind"], artifact["step"]
        section, badge, source = types.get(kind, (4, "FIG", N_("分析资料")))
        if step in {"ica", "ica_review"}:
            titles = {"ica_fit": N_("ICA 拟合模型"), "review": N_("ICA 剔除建议"), "figure": N_("ICA 预览图")}
            section, badge, source = 1, "ICA", titles.get(kind, N_("ICA 分解"))
        elif step in {"inspect_input", "intake"}:
            section, badge, source = 0, "CHK", N_("事件与通道复核")
        elif step in {"epochs", "artifact_review", "build_epochs", "epoch_quality", "detect_epoch_artifacts", "apply_epoch_repairs"}:
            section, badge = 2, "EPO"
            source = (N_("初次分段") if kind == "epochs" and step in {"build_epochs", "epochs"} else
                      N_("复核后分段") if kind == "epochs" else N_("分段与试次质控"))
        key = meta.get("feature_kind") or meta.get("kind") or step
        if key in features:
            badge, source = features[key]
        name = tr(source)  # i18n: dynamic
        summary = meta.get("condition") or meta.get("name") or (step_description(step, name) if badge != "CHK" else "")
        groups[section].append((artifact, badge, name, str(summary) if summary != name else ""))
    return [(name, items) for name, items in zip(_SECTIONS, groups) if items]


class ArtifactRow(QStyledItemDelegate):
    def sizeHint(self, option, index):
        h = option.fontMetrics.height()
        return QSize(60, 2 * h + 8 if index.data(Qt.UserRole + 3) else h + 10)

    def paint(self, painter, option, index):
        if not index.data(Qt.UserRole + 1):
            return super().paint(painter, option, index)
        fm = option.fontMetrics
        h = fm.height()
        rect = option.rect.adjusted(3, 1, -3, -1)
        palette = option.palette
        selected = bool(option.state & QStyle.State_Selected)
        painter.save()
        painter.setClipRect(option.rect)
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        painter.setPen(Qt.NoPen)
        if selected or option.state & QStyle.State_MouseOver:
            painter.setBrush(palette.highlight() if selected else palette.alternateBase())
            painter.drawRoundedRect(rect, 4, 4)
        kind = index.data(Qt.UserRole + 1) or ""
        width = min(fm.horizontalAdvance("XXXX") + 10, max(0, rect.width() // 3))
        badge = QRect(rect.left()+4, rect.center().y()-(h+4)//2, width, h+4)
        painter.setBrush(palette.alternateBase())
        painter.drawRoundedRect(badge, 4, 4)
        badge_font = QFont("Consolas", option.font.pointSize())
        painter.setFont(badge_font)
        painter.setPen(palette.color(QPalette.Text))
        painter.drawText(badge, Qt.AlignCenter, fm.elidedText(kind, Qt.ElideRight, max(0,width-4)))
        painter.setFont(option.font)
        text = rect.adjusted(width + 14, 0, -4, 0)
        summary = index.data(Qt.UserRole + 3)
        if summary:
            text.setBottom(text.center().y())
        if selected:
            painter.setPen(palette.color(QPalette.HighlightedText))
        painter.drawText(text, Qt.AlignVCenter | Qt.AlignLeft,
                         fm.elidedText(index.data(Qt.UserRole + 2) or "", Qt.ElideMiddle, max(0,text.width())))
        if summary:
            text.translate(0, h)
            painter.drawText(text, Qt.AlignVCenter | Qt.AlignLeft,
                             fm.elidedText(summary, Qt.ElideRight, text.width()))
        painter.restore()
