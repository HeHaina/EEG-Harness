# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Height control between the workbench's records and artifact lists."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QSplitter, QSplitterHandle
from .i18n_qt import install as install_i18n


class _HeightHandle(QSplitterHandle):
    def __init__(self, parent):
        super().__init__(Qt.Vertical, parent)
        self.setFocusPolicy(Qt.StrongFocus)
        install_i18n().bind_text(self, "记录与产物列表高度", prop="accessibleName")
        install_i18n().bind_text(self, "上下拖动调整高度；键盘可用 Tab 选中后按 ↑ 或 ↓", prop="toolTip")

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        role = QPalette.Link if self.hasFocus() else QPalette.WindowText
        painter.fillRect((self.width() - 36) // 2, (self.height() - 3) // 2,
                         36, 3, self.palette().color(role))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Up, Qt.Key_Down):
            step = self.fontMetrics().height()
            self.moveSplitter(self.y() + (step if event.key() == Qt.Key_Down else -step))
            event.accept()
        else:
            super().keyPressEvent(event)


class RecordArtifactSplitter(QSplitter):
    def __init__(self):
        super().__init__(Qt.Vertical)
        self.setObjectName("recordArtifactSplit")
        self.setChildrenCollapsible(False)
        self.setHandleWidth(12)

    def createHandle(self):
        return _HeightHandle(self)
