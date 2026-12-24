# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""A table that grows inside an outer scroll page, including wrapped rows."""
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QHeaderView, QSizePolicy, QStyle, QStyleOptionViewItem, QStyledItemDelegate, QTableWidget


class ContentTable(QTableWidget):
    def __init__(self, columns, parent=None):
        super().__init__(0, columns, parent)
        self.setWordWrap(True)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setTextElideMode(Qt.ElideNone)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self._resize_timer = QTimer(self); self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self.fit_contents)
        self.horizontalHeader().sectionResized.connect(self.schedule_fit)
        self.model().rowsInserted.connect(self.schedule_fit)
        self.model().rowsRemoved.connect(self.schedule_fit)

    def schedule_fit(self, *_):
        self._resize_timer.start(0)

    def fit_contents(self):
        self.resizeRowsToContents()
        height = self.horizontalHeader().height() + 2 * self.frameWidth()
        height += sum(self.rowHeight(row) for row in range(self.rowCount()))
        if self.horizontalScrollBar().isVisible():
            height += self.horizontalScrollBar().sizeHint().height()
        self.setMinimumHeight(height + 4)
        self.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.schedule_fit()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.schedule_fit()


class ParameterDelegate(QStyledItemDelegate):
    """Wrap labels and values to the actual viewport, even for unbroken identifiers."""

    def sizeHint(self, option, index):
        table = self.parent()
        style = QStyleOptionViewItem(option)
        self.initStyleOption(style, index)
        size = super().sizeHint(option, index)
        width = table.columnWidth(index.column())
        if index.column() == 0:
            budget = max(80, round(table.viewport().width() * .47))
            size.setWidth(min(size.width(), budget))
            width = min(budget, width)
        if width > 16:
            height = style.fontMetrics.boundingRect(0, 0, width - 12, 10000,
                                                      Qt.TextWrapAnywhere, style.text).height()
            size.setHeight(max(size.height(), height + 9))
        return size

    def paint(self, painter, option, index):
        style = QStyleOptionViewItem(option)
        self.initStyleOption(style, index)
        text, style.text = style.text, ""
        renderer = style.widget.style() if style.widget else QApplication.style()
        renderer.drawControl(QStyle.CE_ItemViewItem, style, painter, style.widget)
        painter.save()
        painter.setClipRect(option.rect)
        painter.setFont(style.font)
        role = QPalette.HighlightedText if style.state & QStyle.State_Selected else QPalette.Text
        painter.setPen(style.palette.color(role))
        painter.drawText(option.rect.adjusted(6, 3, -6, -3), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWrapAnywhere, text)
        painter.restore()
