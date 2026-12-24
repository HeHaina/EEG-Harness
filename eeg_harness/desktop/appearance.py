# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Desktop-wide appearance, persistence, shortcuts and settings panel."""
from __future__ import annotations

import json
import os
from pathlib import Path
import weakref

from PySide6.QtCore import QObject, QSettings, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QKeySequence, QPainter, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QColorDialog, QComboBox, QFileDialog, QFrame,
    QHBoxLayout, QLabel, QLayout, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from ..i18n import ENV_LANG, N_, available_languages, base_lang, font_stack, get_lang, set_lang, tr
from .i18n_qt import install as install_i18n
from .appearance_theme import (
    ACCENTS, FORMAT, MAX_ZOOM, MIN_ZOOM, PRESETS, AppearanceConfig,
    contrast, hex_color, resolve, stylesheet,
)

SETTINGS_KEY = "appearance/v1"


def system_lang() -> str:
    """Language implied by the operating system locale."""
    from PySide6.QtCore import QLocale

    tag = QLocale.system().name().replace("-", "_").lower()
    head = tag.split("_", 1)[0]
    return {"zh": "zh-CN", "ja": "ja", "ar": "ar"}.get(head, "en")


class _AppearanceRelay(QObject):
    """A receiver whose Qt lifetime is tied to the owning widget."""
    def __init__(self, owner, callback):
        super().__init__(owner)
        self._callback = weakref.WeakMethod(callback)

    @Slot()
    def dispatch(self):
        callback = self._callback()
        if callback is not None:
            callback()


def connect_appearance(owner, manager, callback):
    relay = _AppearanceRelay(owner, callback)
    owner.__dict__.setdefault("_appearance_relays", []).append(relay)
    manager.changed.connect(relay.dispatch)


class AppearanceManager(QObject):
    changed = Signal()
    storage_error = Signal(str)

    def __init__(self, app: QApplication, settings: QSettings | None = None):
        super().__init__(app)
        self.app = app
        self.settings = settings if settings is not None else QSettings("EEG-Harness-Public", "Desktop")
        self.system_font = QFont(app.font())
        self.system_palette = QPalette(app.palette())
        self.windows = weakref.WeakSet()
        self._scaling = False
        self.load_warning = ""
        try:
            raw = self.settings.value(SETTINGS_KEY)
            self.config = AppearanceConfig.from_dict(json.loads(raw)) if raw else AppearanceConfig()
        except (ValueError, TypeError, KeyError):
            self.config = AppearanceConfig()
            self.load_warning = N_("已保存的外观配置无效，当前使用默认外观。")
        self.app.styleHints().colorSchemeChanged.connect(self._system_changed)
        self.apply()

    @property
    def system_dark(self) -> bool:
        scheme = self.app.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Unknown:
            return self.system_palette.color(QPalette.Window).lightness() < 128
        return scheme == Qt.ColorScheme.Dark

    @property
    def mode(self) -> str:
        return resolve(self.config, self.system_dark)["MODE"]

    def resolved_lang(self) -> str:
        """Concrete interface language: environment override, then setting, then OS."""
        override = os.environ.get(ENV_LANG, "").strip()
        if override:
            return base_lang(override)
        if self.config.lang != "system":
            return base_lang(self.config.lang)
        return system_lang()

    def _default_family(self, lang: str) -> str:
        installed = set(QFontDatabase.families())
        for family in font_stack(lang):
            if family in installed:
                return family
        return self.system_font.family()

    def update(self, **changes) -> None:
        data = self.config.to_dict()
        data.update(changes)
        updated = AppearanceConfig.from_dict(data)
        if updated == self.config:
            if get_lang() != self.resolved_lang():
                set_lang(self.resolved_lang())
            return
        self.config = updated
        self.apply()
        self.settings.setValue(SETTINGS_KEY, json.dumps(updated.to_dict(), ensure_ascii=False))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.storage_error.emit(tr("当前外观已应用，但无法写入本机外观设置。"))
        self.changed.emit()

    def reset(self) -> None:
        self.update(**AppearanceConfig().to_dict())

    def set_color(self, field: str, value: str) -> None:
        if field not in ("background", "foreground"):
            raise ValueError(tr("未知的颜色字段"))
        colors = self.config.to_dict()["colors"]
        colors.setdefault(self.mode, {})[field] = hex_color(value)
        self.update(colors=colors)

    def clear_color(self, field: str) -> None:
        colors = self.config.to_dict()["colors"]
        colors.get(self.mode, {}).pop(field, None)
        self.update(colors=colors)

    def set_zoom(self, value: int) -> None:
        self.update(zoom=max(MIN_ZOOM, min(MAX_ZOOM, value)))

    def export_text(self) -> str:
        return json.dumps({"format": FORMAT, "version": 1, "settings": self.config.to_dict()},
                          ensure_ascii=False, indent=2)

    def import_text(self, text: str) -> None:
        if len(text) > 64 * 1024:
            raise ValueError(tr("主题文件过大（最大 64 KB）"))
        try:
            data = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(tr("无法读取主题 JSON")) from exc
        if (not isinstance(data, dict) or data.get("format") != FORMAT
                or type(data.get("version")) is not int or data["version"] != 1
                or "settings" not in data):
            raise ValueError(tr("不支持的主题文件格式或版本"))
        cfg = AppearanceConfig.from_dict(data["settings"])
        self.update(**cfg.to_dict())

    def register_window(self, window: QWidget) -> None:
        """Scale page layouts without changing splitter ratios or processing state."""
        self.windows.add(window)
        ref = weakref.ref(window)
        window.destroyed.connect(lambda _=None, r=ref: self.windows.discard(r()))
        for sequence, change in (("Ctrl++", 10), ("Ctrl+=", 10), ("Ctrl+-", -10), ("Ctrl+0", 0)):
            shortcut = QShortcut(QKeySequence(sequence), window)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda delta=change: self.set_zoom(100 if delta == 0 else self.config.zoom + delta))
        self._scale_tree(window)

    def _scale_tree(self, widget: QWidget) -> None:
        if self._scaling:
            return
        self._scaling = True
        try:
            factor = self.config.zoom / 100
            layouts = widget.findChildren(QLayout)
            if widget.layout() and widget.layout() not in layouts:
                layouts.append(widget.layout())
            for layout in layouts:
                base = layout.property("appearanceBaseMargins")
                if base is None:
                    base = list(layout.getContentsMargins())
                    layout.setProperty("appearanceBaseMargins", base)
                    layout.setProperty("appearanceBaseSpacing", layout.spacing())
                layout.setContentsMargins(*(round(v * factor) for v in base))
                spacing = layout.property("appearanceBaseSpacing")
                if spacing is not None and spacing >= 0:
                    layout.setSpacing(round(spacing * factor))
            for target in [widget] + widget.findChildren(QWidget):
                icon_size = target.property("appearanceIconSize")
                if icon_size:
                    target.setIconSize(QSize(*(round(v * factor) for v in icon_size)))
                size = target.property("appearanceFixedSize")
                if size:
                    if size[0] >= 0:
                        target.setFixedWidth(round(size[0] * factor))
                    if size[1] >= 0:
                        target.setFixedHeight(round(size[1] * factor))
                for prop, setters in (("appearanceMaxSize", (target.setMaximumWidth, target.setMaximumHeight)),
                                      ("appearanceMinSize", (target.setMinimumWidth, target.setMinimumHeight))):
                    size = target.property(prop)
                    if size:
                        for value, setter in zip(size, setters):
                            if value >= 0:
                                setter(round(value * factor))
        finally:
            self._scaling = False

    def apply(self) -> None:
        tokens = resolve(self.config, self.system_dark)
        self.tokens = tokens
        lang = self.resolved_lang()
        set_lang(lang)
        family = self.config.font_family or self._default_family(lang)
        font = QFont(family)
        font.setPixelSize(round(self.config.font_size * self.config.zoom / 100))
        self.app.setFont(font)
        palette = QPalette(self.system_palette)
        roles = {QPalette.Window: "CREAM", QPalette.WindowText: "INK", QPalette.Base: "CARD",
                 QPalette.AlternateBase: "CREAM2", QPalette.Text: "INK", QPalette.Button: "CARD",
                 QPalette.ButtonText: "INK", QPalette.Highlight: "SELECTION", QPalette.HighlightedText: "INK",
                 QPalette.ToolTipBase: "CARD", QPalette.ToolTipText: "INK", QPalette.Link: "GOLD2",
                 QPalette.PlaceholderText: "HINT", QPalette.Light: "CREAM2", QPalette.Mid: "LINE",
                 QPalette.Dark: "LINE", QPalette.Shadow: "NAVY"}
        for role, token in roles.items():
            palette.setColor(role, QColor(tokens[token]))
        for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor(tokens["HINT"]))
        self._scaling = True
        try:
            self.app.setPalette(palette)
            self.app.setStyleSheet(stylesheet(tokens, self.config, family))
        finally:
            self._scaling = False
        for window in list(self.windows):
            try:
                self._scale_tree(window)
            except RuntimeError:
                self.windows.discard(window)

    def _system_changed(self, _scheme) -> None:
        if self.config.mode == "system":
            self.apply()
            self.changed.emit()



def ensure_manager() -> AppearanceManager:
    app = QApplication.instance()
    if app is None:
        raise RuntimeError(tr("外观设置需要 QApplication"))
    if not hasattr(app, "eeg_appearance"):
        install_i18n(app)
        app.eeg_appearance = AppearanceManager(app)
    return app.eeg_appearance


class ColorControl(QWidget):
    color_changed = Signal(str)
    reset_requested = Signal()

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self._invalid = False
        self.bridge = install_i18n()
        row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0)
        self.swatch = QPushButton(); self.swatch.setObjectName("colorSwatch")

        self.edit = QLineEdit(); self.edit.setMaxLength(7); self.edit.setMaximumWidth(125)
        self.edit.setProperty("appearanceMaxSize", [125, -1])
        self.reset_button = QPushButton()
        self.bridge.bind_text(self.reset_button, "重置")
        self.bridge.bind_text(self.reset_button, "使用当前主题的默认颜色", prop="toolTip")
        row.addWidget(self.swatch); row.addWidget(self.edit); row.addWidget(self.reset_button)
        self.error = QLabel(); self.error.setObjectName("hint"); row.addWidget(self.error)
        self.swatch.clicked.connect(self.choose)
        self.edit.editingFinished.connect(self.commit)
        self.reset_button.clicked.connect(self.reset_requested)
        self.value = "#FFFFFF"
        self.bridge.bind_refresh(self, self._retranslate)
        self._retranslate()

    def set_color(self, value: str, custom: bool) -> None:
        self.value = value
        self.edit.setText(value)
        pix = QPixmap(20, 20); pix.fill(QColor(value))
        self.swatch.setIcon(QIcon(pix))
        self.reset_button.setEnabled(custom)
        self._invalid = False
        self.error.clear()

    def _retranslate(self) -> None:
        title = tr(self.title)  # i18n: dynamic
        label = tr("选择{title}", title=title)
        self.swatch.setToolTip(label)
        self.swatch.setAccessibleName(label)
        self.edit.setAccessibleName(tr("{title}十六进制颜色", title=title))
        if self._invalid:
            self.error.setText(tr("请输入 #RRGGBB"))

    def choose(self) -> None:
        title = tr(self.title)  # i18n: dynamic
        color = QColorDialog.getColor(QColor(self.value), self, tr("选择{title}", title=title))
        if color.isValid():
            self.color_changed.emit(color.name().upper())

    def commit(self) -> None:
        try:
            color = hex_color(self.edit.text().strip())
        except ValueError:
            self.edit.setText(self.value)
            self._invalid = True
            self.error.setText(tr("请输入 #RRGGBB"))
            return
        self._invalid = False
        self.error.clear()
        self.color_changed.emit(color)


class AppearancePanel(QWidget):
    def __init__(self, manager: AppearanceManager, parent=None, *, width_control=None, width_cycle_cb=None, width_text: str = ""):
        super().__init__(parent)
        self.manager = manager
        self.bridge = install_i18n()
        self._loading = False
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        content = QWidget(); content.setMaximumWidth(1040)
        content.setProperty("appearanceMaxSize", [1040, -1])
        body = QVBoxLayout(content); body.setContentsMargins(28, 24, 28, 24); body.setSpacing(20)
        heading = QLabel(); heading.setObjectName("appearanceHeading")
        self.bridge.bind_text(heading, "外观")
        body.addWidget(heading)
        desc = QLabel()
        self.bridge.bind_text(desc, "即时生效并自动保存。浅色与深色的自定义颜色分别保留。")
        desc.setObjectName("hint"); desc.setWordWrap(True); body.addWidget(desc)

        language_card, language_body = self._card()
        self.language = QComboBox()
        # Each language keeps its endonym so a user who lands in an unfamiliar
        # interface can still recognise their own language; only the
        # "follow the system" row is translated.
        self.language.addItem("", "system")
        for tag, name in available_languages():
            self.language.addItem(name, tag)
        self.bridge.bind_combo_labels(self.language, {"system": "跟随系统"})
        self.language.setMaximumWidth(290)
        self.language.setProperty("appearanceMaxSize", [290, -1])
        self.language.currentIndexChanged.connect(lambda: self._update(lang=self.language.currentData()))
        self._row(language_body, N_("界面语言"), self.language)
        language_hint = QLabel()
        self.bridge.bind_text(
            language_hint, "界面文字即时切换；报告产物语言在「报告选材」中单独设置。")
        language_hint.setObjectName("hint"); language_hint.setWordWrap(True)
        language_body.addWidget(language_hint)
        body.addWidget(language_card)
        section = QLabel(); section.setObjectName("appearanceSection")
        self.bridge.bind_text(section, "视觉风格")
        body.addWidget(section)

        modes, modes_body = self._card()
        mode_row = QHBoxLayout(); mode_label = QLabel()
        self.bridge.bind_text(mode_label, "显示模式")
        mode_row.addWidget(mode_label); mode_row.addStretch(1)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for key, name in (("system", N_("跟随系统")), ("light", N_("浅色")), ("dark", N_("深色"))):
            button = QPushButton(name); button.setObjectName("modeChoice")
            self.bridge.bind_text(button, name)  # i18n: dynamic
            button.setIcon(self._mode_icon(key)); button.setIconSize(QSize(64, 40))
            button.setProperty("appearanceIconSize", [64, 40])
            button.setCheckable(True); self.mode_group.addButton(button); self.mode_buttons[key] = button
            button.clicked.connect(lambda _checked=False, value=key: self._update(mode=value))
            mode_row.addWidget(button)
        modes_body.addLayout(mode_row); body.addWidget(modes)

        visual, visual_body = self._card()
        self.preset = QComboBox()
        for key, label in PRESETS.items():
            self.preset.addItem(label, key)
        self.bridge.bind_combo_labels(self.preset, PRESETS)  # i18n: dynamic
        theme_controls = QWidget(); theme_row = QHBoxLayout(theme_controls); theme_row.setContentsMargins(0, 0, 0, 0)
        for label, callback in ((N_("导入"), self.import_theme), (N_("导出"), self.export_theme), (N_("复制"), self.copy_theme)):
            button = QPushButton(label); button.clicked.connect(callback); theme_row.addWidget(button)
            self.bridge.bind_text(button, label)  # i18n: dynamic
        theme_row.addWidget(self.preset)
        self._row(visual_body, N_("主题"), theme_controls)
        self.accent = QComboBox()
        for color, label in ACCENTS.items():
            self.accent.addItem(label, color)
        self.accent.addItem("", "custom")
        self.bridge.bind_combo_labels(self.accent, ACCENTS)  # i18n: dynamic
        self._row(visual_body, N_("强调色"), self.accent)
        self.background = ColorControl(N_("背景色"))
        self.foreground = ColorControl(N_("文字色"))
        self._row(visual_body, N_("背景"), self.background)
        self._row(visual_body, N_("文字"), self.foreground)
        self.font = QComboBox(); self.font.setMaximumWidth(290)
        self.font.setProperty("appearanceMaxSize", [290, -1])
        self.font.addItem("", "")
        self.bridge.bind_combo_labels(self.font, {"": "跟随系统"})
        for family in QFontDatabase.families():
            self.font.addItem(family, family)
        self._row(visual_body, N_("字体"), self.font)
        body.addWidget(visual)

        zoom_card, zoom_body = self._card()
        zoom_controls = QWidget(); zoom_row = QHBoxLayout(zoom_controls); zoom_row.setContentsMargins(0, 0, 0, 0)
        minus = QPushButton("−"); plus = QPushButton("＋"); reset_zoom = QPushButton()
        self.bridge.bind_text(minus, "缩小页面", prop="accessibleName")
        self.bridge.bind_text(plus, "放大页面", prop="accessibleName")
        self.bridge.bind_text(reset_zoom, "重置")
        self.zoom = QSpinBox(); self.zoom.setRange(MIN_ZOOM, MAX_ZOOM); self.zoom.setSuffix(" %"); self.zoom.setSingleStep(10)
        minus.clicked.connect(lambda: self.manager.set_zoom(self.manager.config.zoom - 10))
        plus.clicked.connect(lambda: self.manager.set_zoom(self.manager.config.zoom + 10))
        reset_zoom.clicked.connect(lambda: self.manager.set_zoom(100))
        for control in (minus, self.zoom, plus, reset_zoom):
            zoom_row.addWidget(control)
        self._row(zoom_body, N_("页面缩放"), zoom_controls)
        zoom_hint = QLabel()
        self.bridge.bind_text(zoom_hint, "Ctrl + + 放大 · Ctrl + − 缩小 · Ctrl + 0 恢复 100%\n文字、控件和间距同步缩放，波形时间轴与幅值由查看器单独调整。")
        zoom_hint.setObjectName("hint"); zoom_hint.setWordWrap(True); zoom_body.addWidget(zoom_hint)
        if width_cycle_cb is not None:
            self.width_button = QPushButton(width_text or tr("宽度 980px"))
            self.width_button.setCursor(Qt.PointingHandCursor)
            self.width_button.clicked.connect(lambda _=False: width_cycle_cb())
            self._row(zoom_body, N_("对话宽度"), self.width_button)
        elif width_control is not None:
            self._row(zoom_body, N_("对话宽度"), width_control)
        body.addWidget(zoom_card)

        self.advanced_button = QPushButton(tr("高级选项")); self.advanced_button.setCheckable(True)
        self.bridge.bind_refresh(self, self._advanced_text)
        body.addWidget(self.advanced_button, 0, Qt.AlignLeft)
        self.advanced, advanced_body = self._card()
        self.font_size = QSpinBox(); self.font_size.setRange(11, 20); self.font_size.setSuffix(" px")
        self.density = QComboBox()
        self.bridge.bind_combo(self.density, (("comfortable", N_("舒适")), ("compact", N_("紧凑"))))
        self.radius = QSpinBox(); self.radius.setRange(0, 16); self.radius.setSuffix(" px")
        self._row(advanced_body, N_("基础字号"), self.font_size)
        self._row(advanced_body, N_("界面密度"), self.density)
        self._row(advanced_body, N_("圆角"), self.radius)
        self.advanced.hide(); body.addWidget(self.advanced)
        self.notice = QLabel(); self.notice.setObjectName("hint"); self.notice.setWordWrap(True); body.addWidget(self.notice)
        footer = QHBoxLayout(); footer.addStretch(1)
        reset = QPushButton(); reset.clicked.connect(self.manager.reset); footer.addWidget(reset)
        self.bridge.bind_text(reset, "恢复默认外观")
        body.addLayout(footer); body.addStretch(1)
        scroll.setWidget(content)
        root = QVBoxLayout(self); root.setContentsMargins(0, 0, 0, 0); root.addWidget(scroll)

        self.preset.currentIndexChanged.connect(lambda: self._update(preset=self.preset.currentData()))
        self.accent.currentIndexChanged.connect(self._accent_changed)
        self.font.currentIndexChanged.connect(lambda: self._update(font_family=self.font.currentData()))
        self.background.color_changed.connect(lambda value: manager.set_color("background", value))
        self.foreground.color_changed.connect(lambda value: manager.set_color("foreground", value))
        self.background.reset_requested.connect(lambda: manager.clear_color("background"))
        self.foreground.reset_requested.connect(lambda: manager.clear_color("foreground"))
        self.zoom.valueChanged.connect(lambda value: self._update(zoom=value))
        self.font_size.valueChanged.connect(lambda value: self._update(font_size=value))
        self.density.currentIndexChanged.connect(lambda: self._update(density=self.density.currentData()))
        self.radius.valueChanged.connect(lambda value: self._update(radius=value))
        self.advanced_button.toggled.connect(self._toggle_advanced)
        connect_appearance(self, manager, self.sync)
        manager.storage_error.connect(self.notice.setText)
        self.bridge.bind_refresh(self, self._retranslate_dynamic)
        self.sync()

    @staticmethod
    def _mode_icon(mode):
        pix = QPixmap(128, 80); pix.fill(Qt.transparent)
        painter = QPainter(pix)
        for x, dark in ((0, False), (64, True)) if mode == "system" else ((0, mode == "dark"),):
            width = 64 if mode == "system" else 128
            painter.fillRect(x, 0, width, 80, QColor("#181818" if dark else "#FAFAFA"))
            painter.fillRect(x, 0, 17, 80, QColor("#303030" if dark else "#E2E5EA"))
            for y, length in ((18, .64), (32, .45), (46, .72), (60, .55)):
                color = "#68A9EF" if y == 46 else ("#747474" if dark else "#BDC4CC")
                painter.fillRect(x + 24, y, round((width - 30) * length), 4, QColor(color))
        painter.end()
        return QIcon(pix)

    @staticmethod
    def _card():
        frame = QFrame(); frame.setObjectName("appearanceCard")
        layout = QVBoxLayout(frame); layout.setContentsMargins(18, 12, 18, 12); layout.setSpacing(12)
        return frame, layout

    def _row(self, layout, title, control):
        row = QHBoxLayout(); row.setSpacing(18)
        label = QLabel(title); label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.bridge.bind_text(label, title)  # i18n: dynamic
        row.addWidget(label); row.addStretch(1); row.addWidget(control)
        layout.addLayout(row)
        return label

    def _update(self, **changes):
        if not self._loading:
            self.manager.update(**changes)

    def _toggle_advanced(self, checked):
        self.advanced.setVisible(checked)
        self._advanced_text()

    def _advanced_text(self):
        self.advanced_button.setText(tr("收起高级选项") if self.advanced_button.isChecked() else tr("高级选项"))

    def _accent_changed(self):
        if self._loading:
            return
        value = self.accent.currentData()
        if value == "custom":
            color = QColorDialog.getColor(QColor(self.manager.tokens["GOLD"]), self, tr("选择强调色"))
            if color.isValid():
                self.manager.update(accent=color.name().upper())
            self.sync()
        else:
            self.manager.update(accent=value)

    def sync(self):
        self._loading = True
        try:
            cfg, tokens = self.manager.config, self.manager.tokens
            self.mode_buttons[cfg.mode].setChecked(True)
            index = self.language.findData(cfg.lang)
            self.language.setCurrentIndex(index if index >= 0 else 0)
            self.preset.setCurrentIndex(self.preset.findData(cfg.preset))
            index = self.accent.findData(cfg.accent)
            self.accent.setCurrentIndex(index if index >= 0 else self.accent.findData("custom"))
            self.accent.setItemText(self.accent.findData("custom"), tr("自定义 {color}", color=cfg.accent) if index < 0 else tr("自定义…"))
            index = self.font.findData(cfg.font_family)
            if index < 0:
                self.font.addItem(tr("{family}（未安装，使用系统替代）", family=cfg.font_family), cfg.font_family)
                index = self.font.count() - 1
            self.font.setCurrentIndex(index)
            custom = cfg.colors.get(self.manager.mode, {})
            self.background.set_color(tokens["CREAM"], "background" in custom)
            self.foreground.set_color(tokens["INK"], "foreground" in custom)
            self.zoom.setValue(cfg.zoom); self.font_size.setValue(cfg.font_size); self.radius.setValue(cfg.radius)
            self.density.setCurrentIndex(self.density.findData(cfg.density))
            ratio = contrast(tokens["CREAM"], tokens["INK"])
            warning = tr(self.manager.load_warning) if self.manager.load_warning else ""  # i18n: dynamic
            self.notice.setText(tr("当前文字与背景对比较低，建议调整颜色。") if ratio < 4.5 else warning)
        finally:
            self._loading = False

    def _retranslate_dynamic(self):
        cfg = self.manager.config
        custom = self.accent.findData("custom")
        self.accent.setItemText(custom, tr("自定义 {color}", color=cfg.accent)
                                if self.accent.findData(cfg.accent) < 0 else tr("自定义…"))
        index = self.font.findData(cfg.font_family)
        if cfg.font_family and index >= 0 and cfg.font_family not in QFontDatabase.families():
            self.font.setItemText(index, tr("{family}（未安装，使用系统替代）", family=cfg.font_family))
        ratio = contrast(self.manager.tokens["CREAM"], self.manager.tokens["INK"])
        warning = tr(self.manager.load_warning) if self.manager.load_warning else ""  # i18n: dynamic
        self.notice.setText(tr("当前文字与背景对比较低，建议调整颜色。") if ratio < 4.5 else warning)

    def copy_theme(self):
        QApplication.clipboard().setText(self.manager.export_text())
        self.notice.setText(tr("当前外观配置已复制。"))

    def export_theme(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("导出外观主题"), "EEG-Harness-theme.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(self.manager.export_text(), encoding="utf-8")
                self.notice.setText(tr("已导出外观主题。"))
            except OSError as exc:
                QMessageBox.warning(self, tr("导出主题"), str(exc))

    def import_theme(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("导入外观主题"), "", "JSON (*.json)")
        if path:
            try:
                if Path(path).stat().st_size > 64 * 1024:
                    raise ValueError(tr("主题文件过大（最大 64 KB）"))
                self.manager.import_text(Path(path).read_text(encoding="utf-8-sig"))
                self.notice.setText(tr("已导入并应用外观主题。"))
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, tr("导入主题"), str(exc))
