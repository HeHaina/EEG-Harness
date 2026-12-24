# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Qt bindings for the interface translation layer.

Widgets register the Chinese source text once; :class:`I18nBridge` re-applies it
whenever the language changes. Bindings hold weak references, so rebuilt panels
(every chat refresh rebuilds the timeline) cannot leak or resurrect dead widgets.

Business logic must never read ``.text()`` to decide what to do. For selectable
values use :meth:`I18nBridge.bind_combo`, which keeps a stable ASCII code in
``itemData`` and only translates the visible label.
"""
from __future__ import annotations

import types
import weakref
from typing import Any, Callable, Iterable, Sequence

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication, QComboBox, QTableWidget, QTabWidget, QTreeWidget, QWidget,
)

from ..i18n import (
    add_listener, base_lang, direction, font_stack, get_lang, set_lang, tr,
)

#: Widget properties a binding may drive.
TEXT_PROPERTIES = ("text", "windowTitle", "placeholderText", "toolTip", "accessibleName")


def _ui_text(source: str, *, ctx: str = "", lang: str | None = None, **fmt: Any) -> str:
    """Translate registered Chinese sources; leave technical labels and symbols intact."""
    if any("\u3400" <= char <= "\u9fff" for char in source):
        return tr(source, ctx=ctx, lang=lang, **fmt)  # i18n: dynamic
    return source.format(**fmt) if fmt else source


def _alive(ref: weakref.ref | None) -> Any:
    try:
        return ref() if ref is not None else None
    except RuntimeError:
        return None


class I18nBridge(QObject):
    """Single source of live translation updates for a Qt application."""

    changed = Signal(str)

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        self._bindings: list[tuple[weakref.ref, Callable[[Any, str], None]]] = []
        self._refresh: list[tuple[weakref.ref, bool, Any]] = []
        self._applying = False
        self._remove_listener = add_listener(self._language_changed)

    # ---------------------------------------------------------------- binding
    def _add(self, widget: Any, apply: Callable[[Any, str], None]) -> None:
        try:
            ref = weakref.ref(widget)
        except TypeError:
            raise TypeError("i18n bindings need a QObject-derived widget")
        self._bindings.append((ref, apply))
        apply(widget, get_lang())

    def bind_text(self, widget: Any, source: str, *, prop: str = "text",
                  ctx: str = "", **fmt: Any) -> Any:
        """Translate ``source`` into ``widget.<prop>`` now and on every switch."""
        if prop not in TEXT_PROPERTIES:
            raise ValueError(f"unsupported property {prop!r}")

        def apply(target: Any, lang: str) -> None:
            target.setProperty(prop, _ui_text(source, ctx=ctx, lang=lang, **fmt))

        self._add(widget, apply)
        return widget

    def bind_tab(self, tabs: QTabWidget, index: int, source: str, *, ctx: str = "") -> QTabWidget:
        def apply(target: QTabWidget, lang: str) -> None:
            if 0 <= index < target.count():
                target.setTabText(index, _ui_text(source, ctx=ctx, lang=lang))

        self._add(tabs, apply)
        return tabs

    def bind_headers(self, table: Any, sources: Sequence[str], *, ctx: str = "") -> Any:
        """Translate table/tree header labels (kept in declaration order)."""
        labels = tuple(sources)

        def apply(target: Any, lang: str) -> None:
            texts = [_ui_text(source, ctx=ctx, lang=lang) for source in labels]
            if isinstance(target, QTableWidget):
                target.setHorizontalHeaderLabels(texts)
            elif isinstance(target, QTreeWidget):
                target.setHeaderLabels(texts)

        self._add(table, apply)
        return table

    def bind_combo(self, combo: QComboBox, items: Iterable[tuple[str, str]], *,
                   ctx: str = "") -> QComboBox:
        """Populate ``combo`` with ``(code, source)`` pairs.

        The code lives in ``itemData``; only the visible label is translated, and
        the current selection survives a language switch.
        """
        pairs = tuple(items)

        def apply(target: QComboBox, lang: str) -> None:
            current = target.currentData()
            blocked = target.blockSignals(True)
            try:
                target.clear()
                for code, source in pairs:
                    target.addItem(_ui_text(source, ctx=ctx, lang=lang), code)
                index = target.findData(current) if current is not None else -1
                target.setCurrentIndex(index if index >= 0 else 0)
            finally:
                target.blockSignals(blocked)

        self._add(combo, apply)
        return combo

    def bind_combo_labels(self, combo: QComboBox, mapping: dict[str, str]) -> QComboBox:
        """Translate an already-populated combo in place, keyed by ``itemData``."""

        def apply(target: QComboBox, lang: str) -> None:
            blocked = target.blockSignals(True)
            try:
                for index in range(target.count()):
                    code = target.itemData(index)
                    source = mapping.get(code)
                    if source:
                        target.setItemText(index, _ui_text(source, lang=lang))
            finally:
                target.blockSignals(blocked)

        self._add(combo, apply)
        return combo

    def bind_refresh(self, owner: Any, callback: Callable[..., None]) -> Any:
        """Re-run ``callback`` after a switch (self-painted or composite views).

        Pass a bound method, or a plain callable that takes the owner as its only
        argument, e.g. ``lambda card: card.repaint()``. A zero-argument closure is
        rejected on purpose: the bridge has to keep a plain function alive, and a
        closure over ``owner`` would therefore pin the owner in memory forever.
        """
        try:
            ref = weakref.ref(owner)
        except TypeError:
            raise TypeError("i18n refresh hooks need a QObject-derived owner")
        if isinstance(callback, types.MethodType):
            self._refresh.append((ref, True, weakref.WeakMethod(callback)))
            return owner
        code = getattr(callback, "__code__", None)
        if code is not None and code.co_argcount == 0:
            raise TypeError(
                "bind_refresh() needs the owner as an argument for plain functions "
                "(lambda owner: ...); a zero-argument closure would pin the owner"
            )
        self._refresh.append((ref, False, callback))
        return owner

    def bind_action(self, action: QAction, source: str, *, prop: str = "text",
                    ctx: str = "") -> QAction:
        """Translate a menu or toolbar action; ``prop`` is ``text`` or ``toolTip``."""
        setter = {"text": "setText", "toolTip": "setToolTip"}.get(prop)
        if setter is None:
            raise ValueError(f"unsupported action property {prop!r}")

        def apply(target: QAction, lang: str) -> None:
            getattr(target, setter)(_ui_text(source, ctx=ctx, lang=lang))

        self._add(action, apply)
        return action

    # ---------------------------------------------------------------- applying
    def apply(self) -> None:
        if self._applying:
            return
        self._applying = True
        try:
            lang = get_lang()
            live: list[tuple[weakref.ref, Callable[[Any, str], None]]] = []
            for ref, apply in self._bindings:
                target = _alive(ref)
                if target is None:
                    continue
                live.append((ref, apply))
                try:
                    apply(target, lang)
                except RuntimeError:
                    continue
            self._bindings = live
            hooks: list[tuple[weakref.ref, bool, Any]] = []
            for ref, is_method, held in self._refresh:
                target = _alive(ref)
                if target is None:
                    continue
                if is_method:
                    callback = held()
                    if callback is None:
                        continue
                    hooks.append((ref, True, held))
                    try:
                        callback()
                    except RuntimeError:
                        continue
                else:
                    hooks.append((ref, False, held))
                    try:
                        held(target)
                    except RuntimeError:
                        continue
            self._refresh = hooks
            self.apply_direction()
        finally:
            self._applying = False

    def apply_direction(self, lang: str | None = None) -> None:
        layout = Qt.RightToLeft if direction(lang) == "rtl" else Qt.LeftToRight
        if self.app.layoutDirection() != layout:
            self.app.setLayoutDirection(layout)

    def apply_font(self, lang: str | None = None, family: str = "") -> str:
        """Apply the language's preferred family unless the user chose one."""
        chosen = family or ""
        stack = font_stack(lang)
        used = chosen or (stack[0] if stack else "")
        if used and self.app.font().family() != used:
            font = self.app.font()
            font.setFamily(used)
            self.app.setFont(font)
        return used

    def _language_changed(self, lang: str) -> None:
        self.apply()
        self.changed.emit(lang)

    def close(self) -> None:
        self._remove_listener()
        self._bindings.clear()
        self._refresh.clear()


def install(app: QApplication | None = None) -> I18nBridge:
    """Create (once) and return the bridge bound to ``app``."""
    app = app or QApplication.instance()
    if app is None:
        raise RuntimeError("interface translation needs QApplication")
    bridge = getattr(app, "eeg_i18n", None)
    if bridge is None:
        bridge = I18nBridge(app)
        app.eeg_i18n = bridge
    return bridge


def bridge(app: QApplication | None = None) -> I18nBridge | None:
    app = app or QApplication.instance()
    return getattr(app, "eeg_i18n", None) if app is not None else None


def bind_text(widget: QWidget, source: str, **options: Any) -> QWidget:
    """Convenience wrapper: ``install().bind_text(...)``."""
    return install().bind_text(widget, source, **options)  # i18n: dynamic (pass-through)


def switch_language(lang: str) -> str:
    """Activate ``lang``; the bridge repaints every registered widget."""
    active = set_lang(base_lang(lang))
    bridge_instance = bridge()
    if bridge_instance is not None:
        bridge_instance.apply()
    return active


__all__ = [
    "I18nBridge", "TEXT_PROPERTIES", "bind_text", "bridge", "install", "switch_language",
]
