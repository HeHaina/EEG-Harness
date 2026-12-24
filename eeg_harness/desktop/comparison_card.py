# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from ..i18n import tr
from .i18n_qt import install as install_i18n
from PySide6.QtWidgets import QFrame, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem


def comparison_card(data):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    heading = QLabel()
    install_i18n().bind_text(heading, "版本对比")
    layout.addWidget(heading)
    tree = QTreeWidget()
    tree.setHeaderLabels(
        [tr("项目"), str(data.get("job_a") or tr("基准")), str(data.get("job_b") or tr("派生"))]
    )
    for d in data.get("config_diff", []):
        tree.addTopLevelItem(
            QTreeWidgetItem([d["key"], str(d["before"]), str(d["after"])])
        )
    epochs = data.get("epochs", {})
    if "before" in epochs:
        tree.addTopLevelItem(
            QTreeWidgetItem([tr("试次数"), str(epochs["before"]), str(epochs["after"])])
        )
    layout.addWidget(tree)
    if epochs.get("matched"):
        label = tr("相同锚点 {matched} · EEG 通道 {channels} · RMSE {rmse} µV · r {correlation}", matched=epochs["matched"], channels=epochs["channels"], rmse=epochs.get("rmse_uv"), correlation=epochs.get("median_r"))
    else:
        label = tr("波形未比较：{status}", status=str(epochs.get("status") or data.get("status") or tr("没有匹配的分段")))
    layout.addWidget(QLabel(label))
    for e in data.get("evoked_compare", []):
        tree.addTopLevelItem(
            QTreeWidgetItem(
                [
                    "Evoked · " + e["name"],
                    "RMSE (µV)",
                    str(e.get("rmse_uv", e.get("status"))),
                ]
            )
        )
    metrics = data.get("metrics", {})
    if metrics.get("matched"):
        group = QTreeWidgetItem(
            [
                tr("指标 · {count} 项", count=metrics["matched"]),
                tr("派生 − 基准"),
                metrics["unit"],
            ]
        )
        tree.addTopLevelItem(group)
        for m in metrics.get("differences", []):
            group.addChild(
                QTreeWidgetItem(
                    [
                        " / ".join(
                            str(m[k]) for k in ("condition", "channel", "window")
                        ),
                        "",
                        f"{m['delta']:.4g}",
                    ]
                )
            )

    return frame
