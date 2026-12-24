# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Validated appearance settings and generated Qt styles, without a Qt dependency."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from ..i18n import N_, SUPPORTED_LANGS, base_lang, tr

PRESETS = {"paper": N_("暖纸 · 陶土橙"), "classic": N_("经典 · 深蓝米色"),
           "graphite": N_("石墨 · 简洁黑白"), "ocean": N_("海盐 · 蓝灰")}
PRESET_SHORT = {"paper": N_("暖纸"), "classic": N_("经典"),
                "graphite": N_("石墨"), "ocean": N_("海盐")}
ACCENTS = {"": N_("主题默认"), "#5B9DE3": N_("蓝色"), "#2F9D83": N_("青绿"),
           "#9A79DB": N_("紫色"), "#D58B43": N_("橙色"), "#CF6E91": N_("玫瑰")}
MIN_ZOOM, MAX_ZOOM = 75, 200
FORMAT = "eeg-harness.appearance"


def hex_color(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError(tr("颜色须使用 #RRGGBB，例如 #181818"))
    return value.upper()


@dataclass
class AppearanceConfig:
    mode: str = "system"
    preset: str = "paper"
    accent: str = ""
    colors: dict = field(default_factory=dict)
    font_family: str = ""
    font_size: int = 13
    zoom: int = 100
    density: str = "comfortable"
    radius: int = 6
    lang: str = "system"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppearanceConfig":
        if not isinstance(data, dict):
            raise ValueError(tr("外观配置必须是 JSON 对象"))
        allowed = set(cls.__dataclass_fields__)
        if set(data) - allowed:
            raise ValueError(tr("外观配置包含未知字段：{fields}", fields=", ".join(sorted(set(data) - allowed))))
        cfg = cls(**data)
        if (not isinstance(cfg.mode, str) or cfg.mode not in ("system", "light", "dark")
                or not isinstance(cfg.preset, str) or cfg.preset not in PRESETS):
            raise ValueError(tr("不支持的显示模式或主题"))
        if not isinstance(cfg.density, str) or cfg.density not in ("comfortable", "compact"):
            raise ValueError(tr("不支持的界面密度"))
        if not isinstance(cfg.lang, str) or len(cfg.lang) > 16:
            raise ValueError(tr("界面语言无效"))
        lowered = cfg.lang.strip().replace("_", "-").lower()
        heads = {code.lower().split("-")[0] for code in SUPPORTED_LANGS}
        if lowered != "system" and lowered.split("-")[0] not in heads:
            raise ValueError(tr("不支持的界面语言"))
        cfg.lang = "system" if lowered == "system" else base_lang(cfg.lang)
        for key, low, high in (("font_size", 11, 20), ("zoom", MIN_ZOOM, MAX_ZOOM), ("radius", 0, 16)):
            value = getattr(cfg, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(tr("{key} 须在 {low}–{high} 范围内", key=key, low=low, high=high))
        if (not isinstance(cfg.font_family, str) or len(cfg.font_family) > 160
                or re.search(r"[\"'{};\\\r\n]", cfg.font_family)):
            raise ValueError(tr("字体名称无效"))
        if cfg.accent:
            cfg.accent = hex_color(cfg.accent)
        elif not isinstance(cfg.accent, str):
            raise ValueError(tr("强调色无效"))
        if not isinstance(cfg.colors, dict) or set(cfg.colors) - {"light", "dark"}:
            raise ValueError(tr("自定义颜色须按 light/dark 保存"))
        normalized = {}
        for mode, values in cfg.colors.items():
            if not isinstance(values, dict) or set(values) - {"background", "foreground"}:
                raise ValueError(tr("不支持的自定义颜色字段"))
            normalized[mode] = {k: hex_color(v) for k, v in values.items()}
        cfg.colors = normalized
        return cfg


def mix(first: str, second: str, amount: float) -> str:
    a, b = hex_color(first)[1:], hex_color(second)[1:]
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-amount)+int(b[i:i+2],16)*amount):02X}"
                         for i in (0, 2, 4))


def contrast(first: str, second: str) -> float:
    def luminance(color):
        rgb = [int(hex_color(color)[i:i+2], 16) / 255 for i in (1, 3, 5)]
        return sum(weight * (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4)
                   for v, weight in zip(rgb, (.2126, .7152, .0722)))
    x, y = sorted((luminance(first), luminance(second)))
    return (y + .05) / (x + .05)


def readable_on(color: str) -> str:
    return max(("#FFFFFF", "#181412"), key=lambda text: contrast(text, color))


def resolve(config: AppearanceConfig, system_dark: bool = False) -> dict[str, str]:
    mode = "dark" if config.mode == "dark" or (config.mode == "system" and system_dark) else "light"
    dark = mode == "dark"
    defaults = {
        "paper": ("#F5F2EB", "#2B2925", "#2E2B27", "#D97757", "#21201E", "#F1EDE6"),
        "classic": ("#F0ECE3", "#1A2030", "#1C2644", "#C8A870", "#171D2B", "#ECEFF6"),
        "graphite": ("#F3F4F6", "#1B1F27", "#202227", "#5B9DE3", "#18191D", "#ECEFF5"),
        "ocean": ("#EDF3F5", "#1D3341", "#173B4C", "#3C91B4", "#14212B", "#E7F0F5"),
    }
    light_bg, light_fg, side, accent, dark_bg, dark_fg = defaults[config.preset]
    custom = config.colors.get(mode, {})
    bg = custom.get("background", dark_bg if dark else light_bg)
    fg = custom.get("foreground", dark_fg if dark else light_fg)
    accent = config.accent or accent
    if not dark and not config.accent and config.preset == "paper":
        accent = "#C96646"
    panel_tint = .06 if config.preset == "classic" else .032
    panel = mix(bg, "#FFFFFF", panel_tint) if dark else mix(bg, "#FFFFFF", .55)
    surface = mix(bg, "#FFFFFF", .068) if dark else mix(bg, "#FFFFFF", .92)
    elevated = mix(bg, fg, .075) if dark else mix(bg, fg, .048)
    hover = mix(bg, "#FFFFFF", .11) if dark else mix(bg, fg, .075)
    canvas_bg = mix(bg, "#000000", .18) if dark else mix(bg, "#FFFFFF", .76)
    line = mix(bg, fg, .09)
    line_strong = mix(bg, fg, .155)
    if dark:
        side = mix(bg, "#000000", .24)
    gold_hover = mix(accent, "#FFFFFF", .10) if dark else mix(accent, "#000000", .12)
    t = {
        "MODE": mode,
        "CREAM": bg,
        "PANEL": panel,
        "CREAM2": elevated,
        "HOVER": hover,
        "CANVAS_BG": canvas_bg,
        "INK": fg,
        "BODY": mix(fg, bg, .22),
        "MUTED": mix(fg, bg, .38),
        "HINT": mix(fg, bg, .48),
        "CARD": surface,
        "LINE": line,
        "LINE_STRONG": line_strong,
        "NAVY": side,
        "NAVY2": mix(side, "#FFFFFF", .10),
        "NAVY_HOVER": mix(side, "#FFFFFF", .065),
        "SIDE_FG": "#D9DFEB",
        "SIDE_HINT": "#8F97A8",
        "GOLD": accent,
        "GOLD2": gold_hover,
        "GOLD_SOFT": mix(bg, accent, .16),
        "GOLD_BORDER": mix(bg, accent, .34),
        "ACCENT_FG": readable_on(accent),
        "SELECTION": mix(surface, accent, .18),
        "TEAL": "#5CC098" if dark else "#26795D",
        "RED": "#F0806D" if dark else "#B8423B",
        "WAIT": "#E2B96F" if dark else "#9E6E1E",
        "BLUE": "#7DA8EB" if dark else "#3460A3",
    }
    for name in ("TEAL", "RED", "WAIT", "BLUE"):
        t[name + "_BG"] = mix(panel, t[name], .15 if dark else .11)
        t[name + "_BORDER"] = mix(panel, t[name], .32 if dark else .26)
    t["HOVER_FG"] = readable_on(t["GOLD2"])
    return t


def stylesheet(t: dict, config: AppearanceConfig, family: str) -> str:
    """Scale text and QSS geometry together; data/plot coordinates stay independent."""
    font = family.replace('"', "")
    pad = 4 if config.density == "compact" else 6
    radius = config.radius
    qss = f"""
    QMainWindow {{
        background: {t['CREAM']};
        color: {t['INK']};
        font-family: "{font}", "Segoe UI", "Microsoft YaHei UI", sans-serif;
        font-size: {config.font_size}px;
    }}
    QLabel, QCheckBox, QRadioButton {{ background: transparent; }}

    /* ---- 自定义无边框窗口标题栏与外框 ---- */
    QFrame#windowShell {{
        background: {t['CREAM']};
        border: 1px solid {t['LINE_STRONG']};
    }}
    QFrame#windowShell[maximized="true"] {{
        border: none;
    }}
    QFrame#winTitleBar {{
        background: {t['NAVY'] if t['MODE'] == 'dark' else t['PANEL']};
        border: none;
        border-bottom: 1px solid {t['LINE']};
    }}
    QLabel#winTitleDot {{
        color: {t['GOLD']};
        font-size: 9px;
        background: transparent;
    }}
    QLabel#winTitleText {{
        color: {'#D9D4CC' if t['MODE'] == 'dark' else t['INK']};
        font-size: {config.font_size - 1}px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#winTitleSub {{
        color: {'#757068' if t['MODE'] == 'dark' else t['MUTED']};
        font-size: {config.font_size - 3}px;
        letter-spacing: 0.6px;
        background: transparent;
    }}
    QPushButton#winCtrlBtn, QPushButton#winCloseBtn {{
        background: transparent;
        border: none;
        border-radius: 0px;
        padding: 0px;
    }}
    QPushButton#winCtrlBtn:hover {{
        background: {t['NAVY2'] if t['MODE'] == 'dark' else t['HOVER']};
        border: none;
    }}
    QPushButton#winCtrlBtn:pressed {{
        background: {t['HOVER']};
    }}
    QPushButton#winCloseBtn:hover {{
        background: #D94848;
        border: none;
    }}
    QPushButton#winCloseBtn:pressed {{
        background: #B93838;
    }}

    /* ---- 左侧主导航栏 ---- */
    QFrame#side {{
        background: {t['NAVY']};
        border-right: 1px solid {t['LINE']};
    }}
    QFrame#side > QFrame, QFrame#side > QWidget {{ background: transparent; border: none; }}
    QFrame#side QLabel#brandMark {{
        background: {t['GOLD']};
        color: {t['ACCENT_FG']};
        border-radius: 8px;
        font-weight: 700;
        font-size: {config.font_size}px;
    }}
    QFrame#side QLabel#brandTitle {{
        color: #F1EDE6;
        font-size: {config.font_size}px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#brandSub {{ color: {t['SIDE_HINT']}; font-size: {config.font_size - 2}px; }}
    QPushButton#nav {{
        background: transparent;
        color: {t['SIDE_HINT']};
        border: none;
        border-left: 3px solid transparent;
        border-radius: 0px;
        padding: 10px 14px;
        text-align: left;
        font-weight: 500;
    }}
    QPushButton#nav:hover {{
        background: {t['NAVY_HOVER']};
        color: #F5F7FA;
        border: none;
        border-left: 3px solid transparent;
    }}
    QPushButton#nav:checked, QPushButton#nav:checked:focus {{
        background: {t['NAVY2']};
        color: #FFFFFF;
        font-weight: 600;
        border: none;
        border-left: 3px solid {t['GOLD']};
        border-radius: 0px;
    }}
    QPushButton#nav:focus {{ outline: none; }}
    QPushButton#railTool {{
        background: transparent;
        color: {t['SIDE_HINT']};
        border: none;
        border-radius: 6px;
        padding: 5px 8px;
        text-align: left;
        font-size: {config.font_size - 1}px;
    }}
    QPushButton#railTool:hover {{
        background: {t['NAVY2']};
        color: #FFFFFF;
        border: none;
    }}
    QPushButton#railZoom {{
        background: transparent;
        color: {t['SIDE_HINT']};
        border: none;
        border-radius: 5px;
        padding: 4px 6px;
        font-family: Consolas, "{font}";
        font-size: {config.font_size - 2}px;
    }}
    QPushButton#railZoom:hover {{
        background: {t['NAVY2']};
        color: #FFFFFF;
        border: none;
    }}

    /* ---- 统一 48px 顶栏 ---- */
    QFrame#topbar {{
        background: {t['PANEL']};
        border-bottom: 1px solid {t['LINE']};
    }}
    QFrame#topbar > QWidget {{ background: transparent; }}
    QFrame#topDivider {{
        background: {t['LINE_STRONG']};
        border: none;
    }}
    QLabel#title {{ font-size: {config.font_size + 2}px; font-weight: 600; color: {t['INK']}; background: transparent; }}
    QLabel#canvasTitle {{ font-size: {config.font_size + 6}px; font-weight: 600; color: {t['INK']}; background: transparent; }}

    /* ---- 柔和状态胶囊（无硬边框） ---- */
    QLabel#chipOk, QLabel#chipRun, QLabel#chipWait, QLabel#chipFail, QLabel#chipIdle,
    QFrame#topbar QLabel#chipOk, QFrame#topbar QLabel#chipRun,
    QFrame#topbar QLabel#chipWait, QFrame#topbar QLabel#chipFail, QFrame#topbar QLabel#chipIdle,
    QFrame#batchSurface QLabel#chipRun {{
        padding: 4px 11px;
        border-radius: 12px;
        border: none;
        font-size: {config.font_size - 1}px;
        font-weight: 500;
    }}
    QLabel#chipOk, QFrame#topbar QLabel#chipOk {{ color: {t['TEAL']}; background: {t['TEAL_BG']}; }}
    QLabel#chipRun, QFrame#topbar QLabel#chipRun, QFrame#batchSurface QLabel#chipRun {{ color: {t['BLUE']}; background: {t['BLUE_BG']}; }}
    QLabel#chipWait, QFrame#topbar QLabel#chipWait {{ color: {t['WAIT']}; background: {t['WAIT_BG']}; }}
    QLabel#chipFail, QFrame#topbar QLabel#chipFail {{ color: {t['RED']}; background: {t['RED_BG']}; }}
    QLabel#chipIdle, QFrame#topbar QLabel#chipIdle {{ color: {t['BODY']}; background: {t['CARD']}; }}

    /* ---- 三级按钮系统：Ghost / Soft / Primary ---- */
    QPushButton, QToolButton {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE']};
        border-radius: {radius}px;
        padding: {pad}px 11px;
        font-weight: 500;
    }}
    QPushButton:hover, QToolButton:hover {{
        background: {t['HOVER']};
        border-color: {t['LINE_STRONG']};
    }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {t['HINT']};
        background: {t['PANEL']};
        border-color: {t['LINE']};
    }}
    QPushButton:focus {{ border-color: {t['GOLD_BORDER']}; outline: none; }}
    QPushButton::menu-indicator {{ image: none; width: 0px; }}

    QPushButton#ghost {{
        background: transparent;
        color: {t['BODY']};
        border: 1px solid transparent;
        padding: 5px 10px;
    }}
    QPushButton#ghost:hover {{
        background: {t['HOVER']};
        color: {t['INK']};
        border-color: transparent;
    }}
    QPushButton#ghost:checked {{
        background: {t['CARD']};
        color: {t['INK']};
        border-color: {t['LINE']};
    }}
    QPushButton#soft {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE']};
        padding: 5px 11px;
    }}
    QPushButton#soft:hover {{
        background: {t['HOVER']};
        border-color: {t['LINE_STRONG']};
    }}
    QPushButton#dangerGhost {{
        background: transparent;
        color: {t['RED']};
        border: 1px solid {t['RED_BORDER']};
        padding: 5px 11px;
    }}
    QPushButton#dangerGhost:hover {{
        background: {t['RED_BG']};
        border-color: {t['RED']};
    }}
    QPushButton#primary, QPushButton#gold, QPushButton#teal {{
        background: {t['GOLD']};
        color: {t['ACCENT_FG']};
        border: 1px solid {t['GOLD']};
        font-weight: 600;
        padding: {pad}px 14px;
    }}
    QPushButton#primary:hover, QPushButton#gold:hover, QPushButton#teal:hover {{
        background: {t['GOLD2']};
        border-color: {t['GOLD2']};
        color: {t['HOVER_FG']};
    }}
    QPushButton#primary:disabled {{
        background: {t['CREAM2']};
        border-color: {t['LINE']};
        color: {t['HINT']};
    }}

    /* ---- 独立预览防错横幅（绝不看 A 批 B） ---- */
    QTabWidget#workbenchInspector QTabBar::tab {{ padding-left: 6px; padding-right: 6px; }}
    QTextBrowser#reportPaper {{ background: #FFFFFF; color: #202938; border: 1px solid {t['LINE']}; border-radius: 4px; }}
    QFrame#stepGuide, QFrame#queueMemberBar, QFrame#workbenchDimensions {{ background: {t['PANEL']}; border: 1px solid {t['LINE']}; border-radius: {radius}px; }}
    QFrame#stepGuide QPushButton, QFrame#queueMemberBar QPushButton, QFrame#workbenchDimensions QPushButton {{ padding: 2px 5px; min-height: 18px; }}
    QPushButton#phasePill {{ background: transparent; border: 1px solid {t['LINE']}; color: {t['BODY']}; }}
    QPushButton#phasePill:checked {{ background: {t['CREAM2']}; border: 1px solid {t['GOLD']}; color: {t['INK']}; font-weight: 600; }}
    QPushButton#phasePill:disabled {{ color: {t['HINT']}; }}
    QFrame#previewBanner {{
        background: {t['WAIT_BG']};
        border: 1px solid {t['WAIT_BORDER']};
        border-radius: {radius}px;
    }}
    QFrame#previewBanner QLabel {{ color: {t['INK']}; background: transparent; }}
    QLabel#previewTag {{
        color: {t['WAIT']};
        font-weight: 600;
        background: transparent;
    }}

    /* ---- 拖放空画布与卡片 ---- */
    QFrame#dropCanvas {{
        background: {t['CANVAS_BG']};
        border: 1px dashed {t['LINE_STRONG']};
        border-radius: 12px;
    }}
    QFrame#dropCanvas QLabel {{ background: transparent; }}
    QFrame#card, QFrame#toolCard, QFrame#appearanceCard {{
        background: {t['PANEL']};
        border: 1px solid {t['LINE']};
        border-radius: 10px;
    }}
    QFrame#card > QLabel, QFrame#card > QCheckBox, QFrame#toolCard > QLabel, QFrame#appearanceCard > QLabel {{ background: transparent; }}
    QLabel#subtitle, QLabel#hint, QLabel#monoHint {{ color: {t['MUTED']}; font-size: {config.font_size - 1}px; }}
    QLabel#mono, QLabel#monoHint {{ font-family: "Cascadia Code", Consolas, "{font}"; }}
    QLabel#cardTitle {{ color: {t['MUTED']}; font-weight: 600; }}
    QLabel#sectionHead {{
        color: {t['MUTED']};
        font-size: {config.font_size - 2}px;
        font-weight: 600;
    }}
    QLabel#artifactKind {{
        background: {t['BLUE_BG']};
        color: {t['BLUE']};
        font-family: Consolas;
        padding: 2px 5px;
        border-radius: 4px;
    }}

    /* ---- 输入控件与弹出菜单 ---- */
    QMenu {{
        background: {t['PANEL']};
        color: {t['INK']};
        border: 1px solid {t['LINE_STRONG']};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 16px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background: {t['HOVER']};
        color: {t['INK']};
    }}
    QMenu::separator {{
        height: 1px;
        background: {t['LINE']};
        margin: 4px 8px;
    }}
    QLineEdit, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE']};
        border-radius: {radius}px;
        padding: {pad}px 9px;
        selection-background-color: {t['SELECTION']};
        selection-color: {t['INK']};
    }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
        border-color: {t['GOLD']};
    }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QAbstractItemView {{
        background: {t['PANEL']};
        color: {t['INK']};
        alternate-background-color: {t['CARD']};
        border: none;
        selection-background-color: {t['SELECTION']};
        selection-color: {t['INK']};
        outline: none;
    }}
    QListWidget::item {{
        margin: 1px 4px;
        padding: 6px 8px;
        border-radius: {radius}px;
    }}
    QListWidget::item:hover {{ background: {t['HOVER']}; }}
    QListWidget::item:selected {{ background: {t['SELECTION']}; color: {t['INK']}; }}
    QTableWidget {{
        background: {t['CANVAS_BG']};
        gridline-color: transparent;
        border: none;
    }}
    QTableWidget::item {{ padding: 5px 8px; border-bottom: 1px solid {t['LINE']}; }}
    QHeaderView::section {{
        background: {t['PANEL']};
        color: {t['MUTED']};
        border: none;
        border-bottom: 1px solid {t['LINE']};
        padding: 6px 8px;
        font-size: {config.font_size - 1}px;
        font-weight: 600;
    }}

    /* ---- 下划线式 Tabs（去老式方块边框） ---- */
    QTabWidget::pane {{ border: none; background: transparent; }}
    QTabBar {{ background: transparent; }}
    QTabBar::tab {{
        background: transparent;
        color: {t['MUTED']};
        border: none;
        border-bottom: 2px solid transparent;
        padding: 8px 12px;
        font-weight: 500;
    }}
    QTabBar::tab:hover {{ color: {t['INK']}; }}
    QTabBar::tab:selected {{
        color: {t['INK']};
        border-bottom: 2px solid {t['GOLD']};
        font-weight: 600;
    }}

    /* ---- 语义标签与复选框 ---- */
    QLabel#specSummary {{ background: {t['CARD']}; border-radius: {radius}px; padding: 10px; }}
    QLabel#toolBadge {{
        background: {t['NAVY']};
        color: {t['SIDE_FG']};
        border-radius: 4px;
        padding: 2px 6px;
        font-size: {config.font_size - 2}px;
    }}
    QLabel#reviewTag {{
        color: {t['WAIT']};
        background: {t['WAIT_BG']};
        border: none;
        border-radius: 10px;
        padding: 2px 8px;
        font-size: {config.font_size - 2}px;
        font-weight: 600;
    }}
    QLabel#stepMark[state="done"] {{ color: {t['TEAL']}; }}
    QLabel#stepMark[state="wait"], QLabel#waitingText {{ color: {t['WAIT']}; }}
    QLabel#stepMark[state="run"] {{ color: {t['BLUE']}; }}
    QLabel#stepMark[state="idle"] {{ color: {t['HINT']}; }}
    QLabel#flowDot {{ font-size: {config.font_size + 5}px; color: {t['HINT']}; }}
    QLabel#flowDot[flow="done"] {{ color: {t['TEAL']}; }}
    QLabel#flowDot[flow="now"] {{ color: {t['BLUE']}; font-weight: 600; }}
    QLabel#flowDot[flow="wait"] {{ color: {t['WAIT']}; }}
    QFrame#decisionBar {{
        background: {t['WAIT_BG']};
        border: 1px solid {t['WAIT_BORDER']};
        border-radius: 8px;
    }}
    QPushButton#queueChip {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 12px;
        padding: 4px 10px;
        color: {t['MUTED']};
    }}
    QPushButton#queueChip:hover {{ background: {t['HOVER']}; color: {t['INK']}; }}
    QPushButton#queueChip:checked {{
        background: {t['GOLD_SOFT']};
        border-color: {t['GOLD_BORDER']};
        color: {t['GOLD']};
        font-weight: 600;
    }}
    QFrame#worklistSelection {{ background: {t['SELECTION']}; border-radius: {radius}px; }}
    QPushButton#timelineToggle {{
        text-align: left;
        background: transparent;
        border: none;
        color: {t['BODY']};
        padding: 4px 6px;
    }}
    QPushButton#timelineToggle:hover {{ color: {t['INK']}; background: transparent; }}

    QCheckBox {{ spacing: 6px; color: {t['BODY']}; }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 4px;
        border: 1px solid {t['MUTED']};
        background: {t['PANEL']};
    }}
    QCheckBox::indicator:checked {{
        border: 1px solid {t['GOLD']};
        background: {t['GOLD']};
    }}

    /* ---- 细长现代滚动条与克制分隔条 ---- */
    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 6px; margin: 0 2px; }}
    QScrollBar::handle {{ background: {t['LINE_STRONG']}; border-radius: 3px; min-width: 20px; min-height: 20px; }}
    QScrollBar::handle:hover {{ background: {t['MUTED']}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
    QSplitter::handle:horizontal {{ width: 4px; background: {t['CREAM']}; }}
    QSplitter::handle:vertical {{ height: 9px; background: {t['CREAM']}; }}
    QSplitter::handle:hover {{ background: {t['GOLD']}; }}
    QSplitter#recordArtifactSplit::handle:vertical {{ height: 11px; background: {t['CREAM']}; }}
    QSplitter#recordArtifactSplit::handle:vertical:hover {{ background: {t['GOLD']}; }}

    QStatusBar {{
        background: {t['PANEL']};
        color: {t['MUTED']};
        border-top: 1px solid {t['LINE']};
        font-size: {config.font_size - 1}px;
    }}
    QStatusBar::item {{ border: none; }}
    QToolTip {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE_STRONG']};
        border-radius: 6px;
        padding: 6px 8px;
    }}
    QPushButton#modeChoice {{ padding: 10px 16px; min-width: 80px; min-height: 48px; }}
    QPushButton#modeChoice:checked {{ border: 2px solid {t['GOLD']}; background: {t['GOLD_SOFT']}; }}
    QPushButton#colorSwatch {{ min-width: 30px; padding: 6px; }}
    QLabel#appearanceHeading {{ font-size: {config.font_size + 8}px; font-weight: 600; }}
    QLabel#appearanceSection {{ font-size: {config.font_size + 2}px; font-weight: 600; }}
    """
    from .journal_style import rules
    qss += rules(t)
    scale = config.zoom / 100
    return re.sub(r"(\d+(?:\.\d+)?)px", lambda m: f"{float(m[1])*scale:.2f}px", qss)
