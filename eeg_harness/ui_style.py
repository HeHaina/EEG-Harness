# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""matplotlib 统一视觉：与界面概念图一致的 navy / cream / gold。"""
from __future__ import annotations

import matplotlib

NAVY = "#1C2644"
GOLD = "#C8A870"
TEAL = "#2F8F72"
INK = "#1A2030"
MUTED = "#5A6270"
GRID = "#D8D2C4"
CREAM = "#F0ECE3"


def apply_style() -> None:
    matplotlib.rcParams.update({
        "figure.facecolor": CREAM,
        "axes.facecolor": CREAM,
        "savefig.facecolor": CREAM,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "font.size": 10,
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
