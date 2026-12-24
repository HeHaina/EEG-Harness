# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Journal-only surfaces; inherits the workbench palette and zoom."""

from PySide6.QtCore import QPropertyAnimation, QEasingCurve
from PySide6.QtWidgets import QGraphicsOpacityEffect


def reveal(widget):
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", widget)
    animation.setDuration(145)
    animation.setStartValue(0.2)
    animation.setEndValue(1.0)
    animation.setEasingCurve(QEasingCurve.OutCubic)
    animation.finished.connect(
        lambda: (
            widget.setGraphicsEffect(None)
            if widget.graphicsEffect() == effect
            else None
        )
    )
    widget._reveal_animation = animation
    animation.start(animation.DeletionPolicy.DeleteWhenStopped)


def rules(t):
    return f"""
    /* ---- 对话左侧会话栏（全高贴边面板，无多余外边距） ---- */
    QFrame#journalRail {{
        background: {t['PANEL']};
        border-right: 1px solid {t['LINE']};
        border-radius: 0px;
    }}
    QPushButton#newSessionBtn {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE']};
        border-radius: 7px;
        padding: 6px 10px;
        font-weight: 600;
    }}
    QPushButton#newSessionBtn:hover {{
        background: {t['HOVER']};
        border-color: {t['LINE_STRONG']};
    }}
    QFrame#journalRail QLineEdit {{
        background: {t['CARD']};
        color: {t['INK']};
        border: 1px solid {t['LINE']};
        border-radius: 6px;
        padding: 5px 9px;
    }}
    QFrame#journalRail QLineEdit:focus {{
        border-color: {t['GOLD']};
    }}
    QFrame#filterBar {{
        border-bottom: 1px solid {t['LINE']};
        background: transparent;
    }}
    QPushButton#journalTab {{
        color: {t['MUTED']};
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 6px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#journalTab:hover {{
        color: {t['INK']};
        background: {t['HOVER']};
    }}
    QPushButton#journalTab:checked {{
        color: {t['GOLD']};
        background: {t['GOLD_SOFT']};
        border: 1px solid {t['GOLD_BORDER']};
        font-weight: 600;
    }}
    QListWidget#journalSessions {{
        background: transparent;
        border: none;
        outline: none;
    }}
    QListWidget#journalSessions::item {{
        margin: 0px;
        padding: 0px;
        background: transparent;
    }}
    QPushButton#draftFoldBtn {{
        background: transparent;
        color: {t['MUTED']};
        border: 1px dashed {t['LINE_STRONG']};
        border-radius: 6px;
        padding: 7px 10px;
        text-align: left;
        font-size: 12px;
    }}
    QPushButton#draftFoldBtn:hover {{
        background: {t['CARD']};
        color: {t['INK']};
    }}

    /* ---- 单行克制上下文胶囊条 ---- */
    QFrame#chatPillBar {{
        background: {t['PANEL']};
        border-bottom: 1px solid {t['LINE']};
    }}
    QPushButton#ctxChip {{
        background: {t['CARD']};
        color: {t['BODY']};
        border: 1px solid {t['LINE']};
        border-radius: 12px;
        padding: 3px 11px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#ctxChip:hover {{
        border-color: {t['GOLD']};
        color: {t['INK']};
        background: {t['HOVER']};
    }}
    QPushButton#ctxChip::menu-indicator {{ image: none; width: 0px; }}
    QLabel#lockHint {{
        color: {t['HINT']};
        font-size: 11px;
        background: transparent;
    }}

    /* ---- 居中空状态与 2x2 快速启动卡 ---- */
    QFrame#journalEmpty {{
        background: transparent;
        border: none;
    }}
    QLabel#emptyBrandMark {{
        background: {t['GOLD']};
        color: {t['ACCENT_FG']};
        border-radius: 10px;
        font-size: 16px;
        font-weight: 700;
    }}
    QLabel#journalHero {{
        color: {t['INK']};
        font-size: 19px;
        font-weight: 600;
    }}
    QLabel#journalSubHero {{
        color: {t['MUTED']};
        font-size: 13px;
    }}
    QFrame#starterCard {{
        background: {t['PANEL']};
        border: 1px solid {t['LINE']};
        border-radius: 10px;
    }}
    QFrame#starterCard:hover {{
        background: {t['CARD']};
        border-color: {t['GOLD']};
    }}
    QLabel#starterTitle {{
        color: {t['INK']};
        font-size: 13px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#starterDesc {{
        color: {t['MUTED']};
        font-size: 11px;
        background: transparent;
    }}

    /* ---- 对话流：用户气泡、助手头像、折叠过程条、科研图卡与批处理卡 ---- */
    QFrame#userBubble {{
        background: {t['GOLD_SOFT']};
        border: 1px solid {t['GOLD_BORDER']};
        border-radius: 13px;
    }}
    QFrame#userBubble QLabel {{ background: transparent; color: {t['INK']}; }}
    QLabel#ehAvatar {{
        background: {t['CARD']};
        border: 1px solid {t['LINE_STRONG']};
        border-radius: 7px;
        color: {t['GOLD']};
        font-family: "Cascadia Code", Consolas, monospace;
        font-size: 10px;
        font-weight: 700;
    }}
    QFrame#procFold {{
        background: {t['PANEL']};
        border: 1px solid {t['LINE']};
        border-radius: 8px;
    }}
    QLabel#procLog {{
        background: {t['CANVAS_BG']};
        color: {t['BODY']};
        border-top: 1px solid {t['LINE']};
        padding: 8px 12px;
        font-family: "Cascadia Code", Consolas, monospace;
        font-size: 11px;
    }}
    QFrame#runCard {{
        background: transparent;
        border: none;
    }}
    QFrame#batchSurface, QWidget#figureSurface {{
        background: {t['PANEL']};
        border: 1px solid {t['LINE_STRONG']};
        border-radius: 12px;
    }}
    QFrame#batchSurface > QLabel, QWidget#figureSurface > QLabel {{ background: transparent; }}
    QFrame#figHead {{
        background: transparent;
        border-bottom: 1px solid {t['LINE']};
    }}
    QFrame#figFoot {{
        background: transparent;
        border-top: 1px solid {t['LINE']};
    }}
    QLabel#journalKicker {{ color: {t['GOLD']}; font-size: 11px; font-weight: 600; }}
    QFrame#resultKpi {{
        background: {t['CARD']};
        border: 1px solid {t['LINE']};
        border-radius: 7px;
    }}
    QFrame#resultKpi QLabel {{ color: {t['INK']}; }}
    QLabel#journalHeadline {{ color: {t['INK']}; font-size: 14px; font-weight: 600; }}
    QLabel#journalMeta {{ color: {t['MUTED']}; font-size: 12px; }}
    QPushButton#journalLink {{
        color: {t['BODY']};
        background: transparent;
        border: none;
        border-radius: 6px;
        padding: 4px 9px;
        font-size: 12px;
    }}
    QPushButton#journalLink:hover {{
        color: {t['INK']};
        background: {t['HOVER']};
    }}
    QPushButton#journalPill {{
        background: {t['CARD']};
        color: {t['BODY']};
        border: 1px solid {t['LINE']};
        border-radius: 12px;
        padding: 3px 10px;
        font-size: 11px;
    }}
    QPushButton#journalPill:hover {{
        color: {t['INK']};
        border-color: {t['LINE_STRONG']};
    }}
    QPushButton#journalPill:checked {{
        background: {t['GOLD_SOFT']};
        border-color: {t['GOLD_BORDER']};
        color: {t['GOLD']};
        font-weight: 600;
    }}
    QTableWidget#batchRows {{
        background: {t['CANVAS_BG']};
        gridline-color: transparent;
        border-top: 1px solid {t['LINE']};
        border-bottom: 1px solid {t['LINE']};
    }}
    QTableWidget#batchRows::item {{ padding: 5px 9px; }}

    /* ---- 底部浮层 Composer ---- */
    QFrame#journalComposer {{
        background: {t['CARD']};
        border: 1px solid {t['LINE_STRONG']};
        border-radius: 12px;
    }}
    QWidget#composerAttachBar {{ background: transparent; }}
    QFrame#journalComposer QTextEdit {{
        background: transparent;
        border: none;
        padding: 2px 4px;
    }}
    QFrame#composerDivider {{
        background: {t['LINE']};
        border: none;
    }}
    QPushButton#composerGhost {{
        background: transparent;
        color: {t['BODY']};
        border: none;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#composerGhost:hover {{
        background: {t['HOVER']};
        color: {t['INK']};
    }}
    QPushButton#composerGhost::menu-indicator {{ image: none; width: 0px; }}
    QPushButton#plannerPill {{
        background: {t['PANEL']};
        color: {t['BODY']};
        border: 1px solid {t['LINE']};
        border-radius: 12px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 500;
    }}
    QPushButton#plannerPill:hover {{
        border-color: {t['LINE_STRONG']};
        color: {t['INK']};
    }}
    QPushButton#plannerPill:checked {{
        background: {t['BLUE_BG']};
        border-color: {t['BLUE_BORDER']};
        color: {t['BLUE']};
    }}
    QPushButton#plannerPill:disabled {{
        background: {t['PANEL']};
        color: {t['MUTED']};
        border-color: {t['LINE']};
    }}
    QFrame#attachChip {{
        background: {t['PANEL']};
        border: 1px solid {t['LINE']};
        border-radius: 6px;
    }}
    QFrame#attachChip QLabel {{
        color: {t['BODY']};
        font-size: 11px;
        background: transparent;
    }}
    QPushButton#attachChipClose {{
        background: transparent;
        color: {t['MUTED']};
        border: none;
        padding: 0px 3px;
        font-size: 11px;
    }}
    QPushButton#attachChipClose:hover {{
        color: {t['INK']};
        background: transparent;
    }}
    QPushButton#sendNote {{
        background: {t['GOLD_SOFT']};
        color: {t['INK']};
        border: 1px solid {t['GOLD_BORDER']};
        padding: 5px 15px;
        border-radius: 7px;
        font-weight: 600;
    }}
    QPushButton#sendNote:hover {{
        background: {t['HOVER']};
        color: {t['INK']};
    }}

    /* ---- 右侧详情抽屉与分割线 ---- */
    QFrame#chatInspector {{
        background: {t['PANEL']};
        border-left: 1px solid {t['LINE']};
    }}
    QFrame#inspectorHead {{
        background: transparent;
        border-bottom: 1px solid {t['LINE']};
    }}
    QSplitter#journalSplit::handle:horizontal {{ width: 1px; background: {t['LINE']}; }}
    QSplitter#journalSplit::handle:hover {{ width: 3px; background: {t['GOLD']}; }}
    """
