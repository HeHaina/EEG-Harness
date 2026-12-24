# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from PySide6.QtCore import Qt, QObject, QEvent
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QLineEdit,
)


class ComponentGrid(QFrame):
    def __init__(self, d):
        super().__init__()
        self.d = d
        layout = QVBoxLayout(self)
        header=QLabel(objectName="journalHeadline")
        install_i18n().bind_text(header, "成分证据")
        layout.addWidget(header)
        hint=QLabel(objectName="journalMeta")
        install_i18n().bind_text(hint, "点编号看证据，点状态切换剔除。")
        hint.setWordWrap(True);layout.addWidget(hint)
        self.cells = QGridLayout()
        layout.addLayout(self.cells)
        layout.addStretch(1)
        self.paging=[]
        nav = QHBoxLayout()
        layout.addLayout(nav)
        for title, delta in ((N_("上一页"), -1), (N_("下一页"), 1)):
            b = QPushButton()
            install_i18n().bind_text(b, title)  # i18n: dynamic
            nav.addWidget(b)
            self.paging.append(b)
            b.clicked.connect(lambda _, i=delta: self.show_page(self.page + i))
        self.page = 0
        self.labels = []
        install_i18n().bind_refresh(self, self._retranslate)

    def _retranslate(self):
        self.sync()
        d = self.d
        item = d.tree.currentItem()
        data = getattr(d, "data", None)
        if d.bound and item is not None and isinstance(data, dict) and data.get("source"):
            index = d.tree.indexOfTopLevelItem(item)
            if 0 <= index < len(d.items):
                draw_source(d, d.items[index][0])

    def show_page(self, page):
        self.page = min(max(0, page), max(0, (len(self.d.items) - 1) // 9))
        for i,b in enumerate(self.paging):
            b.setVisible(len(self.d.items)>9);b.setEnabled(self.page>0 if not i else (self.page+1)*9<len(self.d.items))
        while self.cells.count():
            self.cells.takeAt(0).widget().deleteLater()
        self.labels = []
        self.buttons = []
        for i, (k, it, _, _) in enumerate(
            self.d.items[self.page * 9 : self.page * 9 + 9]
        ):
            cell = QFrame(objectName="runCard")
            cell.setObjectName("procFold")
            v = QVBoxLayout(cell)
            v.setContentsMargins(6,6,6,6);v.setSpacing(4)
            focus = QPushButton(f"{i+1} · IC {k}")
            if not it.icon(0).isNull():
                focus.setIcon(it.icon(0))
            from PySide6.QtCore import QSize
            focus.setIconSize(QSize(40,40))
            focus.setToolTip(it.text(1))
            focus.clicked.connect(lambda _, item=it: self.d.tree.setCurrentItem(item))
            v.addWidget(focus)
            self.buttons.append(focus)
            caption=QLabel(it.text(1),objectName="journalMeta");caption.setAlignment(Qt.AlignCenter);v.addWidget(caption)
            b = QPushButton()
            v.addWidget(b)
            self.labels.append((b, it))
            b.clicked.connect(lambda _, n=i: self.toggle(n))
            self.cells.addWidget(cell, i // 3, i % 3)
        self.sync()
        if self.labels:
            self.d.tree.setCurrentItem(self.labels[0][1])

    def sync(self):
        for index, (b, it) in enumerate(self.labels):
            if not it.icon(0).isNull():
                self.buttons[index].setIcon(it.icon(0))

            b.setObjectName("dangerGhost" if it.checkState(0) == Qt.Checked else "soft")
            b.style().unpolish(b)
            b.style().polish(b)
            b.setText(tr("拟剔除") if it.checkState(0) == Qt.Checked else tr("保留"))

    def toggle(self, n):
        if n < len(self.labels):
            _, it = self.labels[n]
            it.setCheckState(
                0, Qt.Unchecked if it.checkState(0) == Qt.Checked else Qt.Checked
            )
            self.sync()


class ReviewKeys(QObject):
    def __init__(self, d):
        super().__init__(d)
        self.d = d
        self.held = set()
        self.blocked = False
        self.before = False
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, obj, e):
        d = self.d
        if (
            e.type() not in (QEvent.KeyPress, QEvent.KeyRelease)
            or not d.isActiveWindow()
        ):
            return False
        key = e.key()
        enter = (Qt.Key_Return, Qt.Key_Enter)
        if key not in (
            *enter,
            Qt.Key_Control,
            Qt.Key_Space,
            *range(Qt.Key_1, Qt.Key_9 + 1),
        ):
            return False
        press = e.type() == QEvent.KeyPress
        if not e.isAutoRepeat():
            if press:
                self.held.add(key)
            else:
                self.held.discard(key)
                if not self.held.intersection((*enter, Qt.Key_Control)):
                    self.blocked = False
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return False
        if key in enter and e.modifiers() & Qt.ControlModifier:
            if (
                press
                and not e.isAutoRepeat()
                and d.bound
                and not self.blocked
                and d.sign_btn.isEnabled()
            ):
                self.blocked = True
                d.sign(False)
            return True
        if not d.bound:
            return key in enter or key==Qt.Key_Space
        if d.gate == "review_ica" and key == Qt.Key_Space:
            if not e.isAutoRepeat():
                self.before = press
                d.draw()
            return True
        if d.gate == "review_ica" and Qt.Key_1 <= key <= Qt.Key_9 and not e.modifiers():
            if press and not e.isAutoRepeat():
                d.grid.toggle(key - Qt.Key_1)
            return True
        return False


def draw_source(d, k):
    import mne
    from .workbench_style import style_canvas

    s = d.data["source"]
    fig = d.source_fig
    fig.clear()
    a, b, c = fig.subplots(1, 3)
    try:
        f = d.data["fit"]
        from .viewers import topomap_inputs
        info, weights = topomap_inputs(f.info, f.get_components()[:, k])
        if info is None:
            a.text(0.5, 0.5, tr("缺少可用电极位置"), ha="center")
        else:
            mne.viz.plot_topomap(weights, info, axes=a, show=False, contours=0)
    except (ValueError, RuntimeError):
        a.text(0.5, 0.5, tr("缺少可用电极位置"), ha="center")
    a.set_title(f"IC {k}")
    b.plot(s["freqs"], s["psd_db"][k], lw=1)
    high = min(d.data["sf"] / 2, 65 if d.extended.isChecked() else 45)
    b.set(xlim=(1, high), xlabel="Hz", title="Source PSD (dB/Hz)")
    notch = d.data["notch"]
    if isinstance(notch, (int, float)):
        notch = [notch]
    limited = [n for n in (50, 60) if d.data["lowpass"] < n or n in notch]
    for n in limited:
        if n <= high:
            b.axvspan(n - 1, n + 1, alpha=0.18, color="gray")
    d.extended.setText(
        tr("{range} · 拟合输入 {low}–{high} Hz", range=tr("展开工频范围") if d.data["sf"] >= 120 else tr("工频范围受限"), low=f"{d.data['highpass']:g}", high=f"{d.data['lowpass']:g}")
        + (tr(" · 陷波 {notch} Hz", notch=notch) if notch else "")
        + (tr(" · 受采样或滤波范围限制，缺峰不能排除原信号工频") if limited else "")
    )
    d.extended.setEnabled(d.data["sf"] >= 120)
    d.extended.show()
    c.plot(s["times"], s["sources"][k], lw=0.7)
    c.set(title="Continuous IC source", xlabel="s")
    style_canvas(fig, d.w.appearance.tokens)
    d.source_canvas.show()
    d.source_canvas.draw_idle()
