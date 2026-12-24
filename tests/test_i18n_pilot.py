# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Pilot tests for the interface-language foundation (D1).

The shell is the only place translated today: navigation, page titles, the
four composer pills, the empty-state hero and the settings card. Everything here
guards that pilot plus the invariants the wider rollout depends on.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from eeg_harness import i18n
from eeg_harness.i18n import (
    I18nFormatError,
    I18nMissing,
    get_lang,
    ltr,
    msg_key,
    plural_category,
    set_lang,
    tr,
)
from eeg_harness.i18n.glossary import check_consistency

ROOT = Path(__file__).resolve().parents[1]
LOCALES = ROOT / "eeg_harness" / "i18n" / "locales"


def catalog(lang: str) -> dict:
    raw = json.loads((LOCALES / f"{lang}.json").read_text(encoding="utf-8"))
    return raw["messages"]


@pytest.fixture(autouse=True)
def restore_language():
    before = get_lang()
    yield
    set_lang(before)


@pytest.fixture(scope="module")
def audit():
    """The audit module, loaded straight from tools/ so tests use the real one."""
    spec = importlib.util.spec_from_file_location("check_i18n", ROOT / "tools" / "check_i18n.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- core lookup

def test_key_is_stable_and_context_salted():
    assert msg_key("确认") == msg_key("确认")
    assert len(msg_key("确认")) == 10
    assert msg_key("确认") != msg_key("确认", ctx="signoff")
    assert msg_key("确认", ctx="dialog") != msg_key("确认", ctx="signoff")


def test_source_language_returns_the_literal():
    set_lang("zh-CN")
    assert tr("发送") == "发送"
    assert tr("模式  {value}", value="半自动") == "模式  半自动"
    assert tr("确认", ctx="signoff") == "确认"


def test_translation_applies_with_named_placeholders():
    set_lang("en")
    assert tr("发送") == "Send"
    assert tr("● 批处理 · {n} 条待复核", n=3) == "● Batch · 3 awaiting review"
    assert tr("● {done}/{total} 完成 · {n} 异常", done=2, total=5, n=1) == (
        "● 2/5 done · 1 failed"
    )


def test_missing_translation_falls_back_to_the_source():
    set_lang("en")
    assert tr("这条文案故意没有译文") == "这条文案故意没有译文"
    assert tr("未收录 {value}", value="x") == "未收录 x"


def test_strict_mode_raises_instead_of_falling_back(monkeypatch):
    set_lang("en")
    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    with pytest.raises(I18nMissing):
        tr("这条文案故意没有译文")
    with pytest.raises(I18nFormatError):
        tr("数据  {value}", wrong="x")


def test_missing_entries_reports_nothing(audit):
    hits, _ = audit.collect()
    assert i18n.missing_entries("en", hits.keys()) == []


# ------------------------------------------------------------------- catalogs

def test_every_source_string_is_translated(audit):
    hits, problems = audit.collect()
    assert problems == []
    assert len(hits) >= 60
    english = catalog("en")
    untranslated = sorted(hit.source for hit in hits.values() if hit.key not in english)
    assert untranslated == []


def test_placeholders_match_between_languages(audit):
    zh, en = catalog("zh-CN"), catalog("en")
    assert set(zh) == set(en)
    for key, source in zh.items():
        assert audit.placeholders(source) == audit.placeholders(en[key]), key


def test_no_positional_or_fstring_sources(audit):
    zh = catalog("zh-CN")
    for source in zh.values():
        assert not audit.POSITIONAL.search(source), source


def test_glossary_terms_are_respected():
    zh, en = catalog("zh-CN"), catalog("en")
    pairs = [(zh[key], en[key]) for key in zh]
    assert check_consistency(pairs) == []


# ------------------------------------------------------- language metadata

def test_direction_and_font_stack():
    assert i18n.direction("en") == "ltr"
    assert i18n.direction("ar") == "rtl"
    assert i18n.font_stack("ja")[0] == "Yu Gothic UI"
    assert i18n.font_stack("zh-CN")[0] == "Microsoft YaHei"


def test_ltr_isolates_technical_text_only_in_rtl():
    set_lang("en")
    assert ltr("-200 ms") == "-200 ms"
    assert ltr("Fp1 / Pz") == "Fp1 / Pz"
    set_lang("ar")
    isolated = ltr("-200 ms")
    assert isolated.startswith("\u2066") and isolated.endswith("\u2069")
    assert "-200 ms" in isolated


def test_plural_categories():
    assert plural_category("en", 1) == "one"
    assert plural_category("en", 2) == "other"
    assert plural_category("ar", 0) == "zero"
    assert plural_category("zh-CN", 5) == "other"


# --------------------------------------------------------------- appearance

def test_config_round_trips_the_language():
    from eeg_harness.desktop.appearance_theme import AppearanceConfig

    data = AppearanceConfig().to_dict()
    assert data["lang"] == "system"
    assert AppearanceConfig.from_dict({**data, "lang": "en"}).lang == "en"
    assert AppearanceConfig.from_dict({**data, "lang": "en-US"}).lang == "en"
    assert AppearanceConfig.from_dict({**data, "lang": "system"}).lang == "system"


def test_config_rejects_unknown_language():
    from eeg_harness.desktop.appearance_theme import AppearanceConfig

    data = AppearanceConfig().to_dict()
    with pytest.raises(ValueError):
        AppearanceConfig.from_dict({**data, "lang": "fr"})
    with pytest.raises(ValueError):
        AppearanceConfig.from_dict({**data, "lang": "x" * 40})


# --------------------------------------------------------- plan data contract

def test_plan_payload_ignores_the_interface_language():
    from eeg_harness.agent.planner import UNSET_INPUT, parse_request

    set_lang("zh-CN")
    chinese = parse_request("把 ICA 成分数改成 99%，其他不变")
    set_lang("en")
    english = parse_request("把 ICA 成分数改成 99%，其他不变")
    assert chinese.parsed == english.parsed
    assert json.dumps(chinese.parsed, sort_keys=True, ensure_ascii=False) == json.dumps(
        english.parsed, sort_keys=True, ensure_ascii=False
    )
    assert chinese.parsed["input"] == UNSET_INPUT


# ------------------------------------------------------------------- the shell

def test_shell_switches_language(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from eeg_harness.desktop import app as desktop_app

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    application = QApplication.instance() or QApplication([])
    window = desktop_app.MainWindow()
    try:
        window.appearance.settings = QSettings(
            str(tmp_path / "appearance.ini"), QSettings.IniFormat
        )
        window.appearance.update(lang="en")
        application.processEvents()

        assert window.nav_btns["chat"].text() == "01  Chat"
        assert window.nav_btns["settings"].text() == "04  Settings"
        assert window.title_lbl.text() == "Chat"
        assert window.btn_toggle_sessions.text() == "Chats"
        assert window.btn_detail.text() == "Details · Provenance"
        assert window.btn_chat_workbench.text() == "Inspect in workbench"
        assert window.back.text() == "Back"
        assert window.btn_mode_toggle.text() in ("Switch to light", "Switch to dark")
        assert window.chat_input.placeholderText().startswith("Describe the analysis goal")

        window._refresh_chat_summary()
        assert window.pill_data.text().startswith("Data")
        window.new_session()
        application.processEvents()
        window._refresh_chat_summary()
        assert window.pill_data.text() == "Data  Not selected"
        assert window.pill_mode.text() == "Mode  Semi-auto"

        window.select_view("workbench")
        application.processEvents()
        assert window.title_lbl.text() == "Workbench"
        assert window.btn_delivery_center.text().startswith("Delivery & Export")
        assert window.wb_params.horizontalHeaderItem(0).text() == "Parameter"
        assert window.wb_process.text() == "10 steps"
        assert window.wb_retry.text() == "Retry current record"
        window._refresh_workbench()
        assert window.wb_next.text() == "Run"
        assert window.settings_tabs.tabText(0) == "Appearance"

        window.appearance.update(lang="zh-CN")
        application.processEvents()
        assert window.nav_btns["chat"].text() == "01  对话"
        assert window.title_lbl.text() == "工作台"
        assert window.btn_delivery_center.text().startswith("交付与导出中心")
        assert window.wb_params.horizontalHeaderItem(0).text() == "参数"
        assert window.wb_process.text() == "10 步精修"
        assert window.wb_next.text() == "运行"
        assert window.btn_toggle_sessions.text() == "会话"
        assert window.btn_detail.text() == "详情 · 追溯"
        assert window.settings_tabs.tabText(0) == "外观"
        assert window.chat_input.placeholderText().startswith("描述分析目标")
    finally:
        window.appearance.update(lang="system")
        window.close()
        window.deleteLater()
        application.processEvents()


def test_combo_binding_keeps_the_data_code(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication, QComboBox

    from eeg_harness.desktop.i18n_qt import install

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    application = QApplication.instance() or QApplication([])
    bridge = install(application)
    combo = QComboBox()
    bridge.bind_combo(combo, (("EEG", "EEG"), ("PSG", "PSG"), ("癫痫", "癫痫")))
    combo.setCurrentIndex(2)
    set_lang("en")
    bridge.apply()
    application.processEvents()
    assert combo.currentData() == "癫痫"
    assert combo.currentText() == "Epilepsy"
    set_lang("zh-CN")
    bridge.apply()
    application.processEvents()
    assert combo.currentData() == "癫痫"
    assert combo.currentText() == "癫痫"


def test_registered_tables_are_in_the_catalog():
    zh, en = catalog("zh-CN"), catalog("en")
    for source in ("选择脑电文件开始分析", "暖纸", "主题默认", "剔除", "模式"):
        key = msg_key(source)
        assert key in zh, source
        assert key in en, source


def test_bind_refresh_rejects_a_zero_argument_closure():
    from PySide6.QtWidgets import QApplication, QWidget

    from eeg_harness.desktop.i18n_qt import install

    QApplication.instance() or QApplication([])
    bridge = install()
    widget = QWidget()
    with pytest.raises(TypeError):
        bridge.bind_refresh(widget, lambda: widget.repaint())


def test_bind_refresh_accepts_a_bound_method():
    from PySide6.QtWidgets import QApplication, QWidget

    from eeg_harness.desktop.i18n_qt import install

    QApplication.instance() or QApplication([])
    calls = []

    class Panel(QWidget):
        def refresh(self):
            calls.append("refresh")

    panel = Panel()
    bridge = install()
    bridge.bind_refresh(panel, panel.refresh)
    set_lang("en")  # the language listener drives apply() itself
    assert calls == ["refresh"]


def test_bind_action_translates_menu_entries():
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QApplication, QMenu

    from eeg_harness.desktop.i18n_qt import install

    QApplication.instance() or QApplication([])
    menu = QMenu()
    action = QAction()
    menu.addAction(action)
    install().bind_action(action, "展开右侧产物与追溯")
    set_lang("en")
    install().apply()
    assert action.text() == "Show artifacts and provenance"
    set_lang("zh-CN")
    install().apply()
    assert action.text() == "展开右侧产物与追溯"


def test_starter_cards_translate(monkeypatch):
    from PySide6.QtWidgets import QApplication, QLabel

    from eeg_harness.desktop.chat_timeline import StarterCard
    from eeg_harness.desktop.i18n_qt import install

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    application = QApplication.instance() or QApplication([])
    install(application)
    card = StarterCard("选择脑电文件开始分析", "支持 EDF / BDF / FIF / CDT / SET，自动体检通道与事件流", lambda: None)
    set_lang("en")
    install().apply()
    texts = [label.text() for label in card.findChildren(QLabel)]
    assert "Choose an EEG file to begin" in texts
    set_lang("zh-CN")
    install().apply()
    texts = [label.text() for label in card.findChildren(QLabel)]
    assert "选择脑电文件开始分析" in texts


def test_preset_and_review_labels_follow_the_language(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from eeg_harness.desktop import app as desktop_app

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    application = QApplication.instance() or QApplication([])
    window = desktop_app.MainWindow()
    try:
        window.appearance.settings = QSettings(
            str(tmp_path / "appearance.ini"), QSettings.IniFormat
        )
        window.appearance.update(lang="en")
        application.processEvents()
        assert window.btn_theme_cycle.text() in (
            "Warm paper", "Classic", "Graphite", "Sea salt",
        )
        assert window.appearance_panel.language.itemText(0) == "Follow system"
        window.appearance.update(lang="zh-CN")
        application.processEvents()
        assert window.btn_theme_cycle.text() in ("暖纸", "经典", "石墨", "海盐")
        assert window.appearance_panel.language.itemText(0) == "跟随系统"
    finally:
        window.appearance.update(lang="system")
        window.close()
        window.deleteLater()
        application.processEvents()


def test_titlebar_accessibility_labels_follow_language_and_window_state(monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget

    from eeg_harness.desktop.titlebar import WindowTitleBar

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    application = QApplication.instance() or QApplication([])
    window = QWidget()
    bar = WindowTitleBar(window)
    try:
        set_lang("en")
        application.processEvents()
        assert bar.btn_min.toolTip() == bar.btn_min.accessibleName() == "Minimize"
        assert bar.btn_close.toolTip() == bar.btn_close.accessibleName() == "Close"
        assert bar.btn_max.toolTip() == bar.btn_max.accessibleName() == "Maximize"
        window.setWindowState(Qt.WindowMaximized)
        bar.sync_state()
        assert bar.btn_max.toolTip() == bar.btn_max.accessibleName() == "Restore"
        set_lang("zh-CN")
        assert bar.btn_max.toolTip() == bar.btn_max.accessibleName() == "还原"
        assert bar.btn_min.toolTip() == bar.btn_min.accessibleName() == "最小化"
    finally:
        window.close()
        window.deleteLater()
        application.processEvents()


def test_state_and_step_labels_translate_without_changing_source_values(monkeypatch):
    from eeg_harness.desktop.app import STATE_ZH, STEP_DESC, state_label, step_description

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    set_lang("en")
    assert state_label("running") == "Running"
    assert step_description("inspect_events") == "Check channel count, sampling rate, and events"
    assert state_label("unknown-state") == "unknown-state"
    assert step_description("unknown-step") == "unknown-step"
    assert STEP_DESC["inspect_events"] == "检查通道数、采样率与事件"
    assert STATE_ZH["running"] == "运行中"
    set_lang("zh-CN")
    assert state_label("running") == "运行中"


def test_appearance_and_secondary_page_controls_follow_language(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton
    from eeg_harness.desktop import app as desktop_app

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    application = QApplication.instance() or QApplication([])
    window = desktop_app.MainWindow()
    original_config = window.appearance.config.to_dict()
    try:
        window.appearance.settings = QSettings(str(tmp_path / "appearance.ini"), QSettings.IniFormat)
        window.appearance.update(lang="en", preset="graphite", density="compact")
        application.processEvents()
        panel = window.appearance_panel
        assert panel.preset.currentData() == "graphite"
        assert panel.preset.currentText() == "Graphite · plain monochrome"
        assert panel.density.currentData() == "compact"
        assert panel.density.currentText() == "Compact"
        assert panel.background.swatch.toolTip() == "Choose Background color"
        assert panel.background.edit.accessibleName() == "Background color hexadecimal color"
        assert panel.mode_buttons["light"].text() == "Light"
        assert panel.background.reset_button.text() == "Reset"
        assert panel.font.itemText(0) == "Follow system"
        for key, title in (("plan", "Plan & commands"), ("review", "Manual review"),
                           ("results", "Results & provenance"), ("report", "Report selection"),
                           ("spec", "Statistics")):
            window.select_view(key)
            assert window.title_lbl.text() == title
            assert not any("\u3400" <= ch <= "\u9fff" for ch in window.title_lbl.text())
        for key, expected in (("plan", "Parse plan"), ("results", "View data"),
                              ("report", "Save report configuration"), ("spec", "Freeze spec")):
            page = window.stack.widget(desktop_app.STACK_VIEWS.index(key))
            assert expected in [button.text() for button in page.findChildren(QPushButton)]
        window._refresh_review()
        review = window.stack.widget(desktop_app.STACK_VIEWS.index("review"))
        assert "No task selected" in [label.text() for label in review.findChildren(QLabel)]
        spec = window.stack.widget(desktop_app.STACK_VIEWS.index("spec"))
        assert "② Research question" in [label.text() for label in spec.findChildren(QLabel)]
        before = {key: window.spec_edits[key].currentData() for key in ("model", "correction", "fdr_family")}
        window.spec_edits["dv"].setText("unsaved_metric")
        window.appearance.update(lang="zh-CN")
        application.processEvents()
        assert panel.preset.currentData() == "graphite"
        assert panel.preset.currentText() == "石墨 · 简洁黑白"
        assert panel.density.currentData() == "compact"
        assert panel.density.currentText() == "紧凑"
        assert panel.mode_buttons["light"].text() == "浅色"
        assert panel.background.reset_button.text() == "重置"
        assert panel.background.swatch.toolTip() == "选择背景色"
        assert before == {key: window.spec_edits[key].currentData() for key in before}
        assert window.spec_edits["dv"].text() == "unsaved_metric"
    finally:
        window.appearance.update(**original_config)
        window.close()
        window.deleteLater()
        application.processEvents()


def test_workbench_status_text_is_localized_without_changing_codes(monkeypatch):
    from eeg_harness.desktop.app import MainWindow, epoch_qc_text
    from eeg_harness.core.file_inspector import READABLE

    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    try:
        set_lang("en")
        assert MainWindow._record_status_label(READABLE) == "Readable"
        assert MainWindow._record_status_label("unknown-code") == "unknown-code"
        assert epoch_qc_text({"n_anchor_events": 3, "n_epochs": 2,
                              "drop_reasons": {}, "excluded_before_epoching": 1}) == (
            "Retained 2 / 3 anchors sent to epoching · No epochs dropped; "
            "additional anchors that failed pre-epoch pairing: 1"
        )
        assert "Frozen (2026-01-01)" in MainWindow._spec_meta_text(
            {"version": 1, "spec_hash": "abc", "frozen_at": "2026-01-01"}
        )
    finally:
        set_lang("zh-CN")


def test_strict_english_main_window_views(monkeypatch, tmp_path):
    import sys
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.app import MainWindow

    callback_errors = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, value, traceback: callback_errors.append(value))
    monkeypatch.setenv(i18n.ENV_LANG, "en")
    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    monkeypatch.setenv("EEG_HARNESS_HOME", str(tmp_path / "runs"))
    application = QApplication.instance() or QApplication([])
    window = None
    try:
        set_lang("en")
        window = MainWindow()
        for view in ("chat", "workbench", "database", "settings"):
            window.select_view(view)
            window.i18n.apply()
            application.processEvents()
        assert not callback_errors, callback_errors
    finally:
        if window is not None:
            window.close()
            window.deleteLater()
            application.processEvents()
        set_lang("zh-CN")


def test_strict_bindings_preserve_technical_labels(monkeypatch):
    from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QTableWidget
    from eeg_harness.desktop.i18n_qt import install

    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    application = QApplication.instance() or QApplication([])
    bridge = install(application)
    label, combo, table = QLabel(), QComboBox(), QTableWidget(0, 2)
    try:
        set_lang("en")
        bridge.bind_text(label, "⋯")
        bridge.bind_combo(combo, (("eeg", "EEG"), ("psg", "PSG")))
        bridge.bind_headers(table, ("x", "y"))
        combo.setCurrentIndex(1)
        bridge.apply()
        assert label.text() == "⋯"
        assert combo.currentText() == "PSG" and combo.currentData() == "psg"
        assert table.horizontalHeaderItem(0).text() == "x"
        with pytest.raises(I18nMissing):
            tr("这条文案故意没有译文")
    finally:
        label.deleteLater()
        combo.deleteLater()
        table.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_strict_english_chat_cards(monkeypatch):
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton
    from eeg_harness.desktop.chat_timeline import gate_label
    from eeg_harness.desktop.comparison_card import comparison_card
    from eeg_harness.desktop.patch_card import widget as patch_widget

    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    application = QApplication.instance() or QApplication([])
    cards = []
    try:
        set_lang("en")
        assert gate_label("review_intake") == "Events and channels"
        cards.append(comparison_card({"job_a": "a", "job_b": "b", "epochs": {}}))
        proposal = {"base_job_id": "job-1", "changes": [], "restart_from": "build_epochs",
                    "invalidated_gates": ["review_intake"], "patch": {}, "status": "pending"}
        cards.append(patch_widget(None, "session", {"message_id": "m", "proposal": proposal}))
        for card in cards:
            for child in card.findChildren(QLabel) + card.findChildren(QPushButton):
                assert not any("\u3400" <= ch <= "\u9fff" for ch in child.text()), child.text()
    finally:
        for card in cards:
            card.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_chat_proposal_retranslates_without_losing_selection(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop import app as desktop

    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    monkeypatch.setattr(desktop, "QSettings", lambda *_: QSettings(str(tmp_path / "gui.ini"), QSettings.IniFormat))
    application = QApplication.instance() or QApplication([])
    window = None
    try:
        set_lang("zh-CN")
        window = desktop.MainWindow()
        sid = window._ensure_session()
        message = window.workspace.sessions.add_message(sid, "agent", "核对派生参数", kind="patch_proposal")
        structured = window.workspace.sessions.add_message(sid, "agent", '{"facts": "ok"}')
        proposal = {"base_job_id": "job-1", "changes": [], "restart_from": "build_epochs",
                    "invalidated_gates": ["review_intake"], "patch": {}, "status": "pending"}
        window.workspace.sessions.update_message(sid, message["message_id"], proposal=proposal)
        window._refresh_chat()
        key = "msg:" + message["message_id"] + "pending"
        window._chat_widgets[key].raw_checkbox.setChecked(True)
        mode = window.chat_mode.currentData()
        set_lang("en")
        window.i18n.apply()
        application.processEvents()
        card = window._chat_widgets[key]
        assert card.raw_checkbox.isChecked()
        assert card.raw_checkbox.text() == "Rerun from raw data"
        from PySide6.QtWidgets import QTreeWidget
        tree = window._chat_widgets["msg:" + structured["message_id"]].findChild(QTreeWidget)
        assert tree.topLevelItem(0).text(0) == "Run facts"
        assert window.chat_mode.currentData() == mode
        set_lang("zh-CN")
        window.i18n.apply()
        application.processEvents()
        assert window._chat_widgets[key].raw_checkbox.isChecked()
        assert window._chat_widgets[key].raw_checkbox.text() == "从原始数据重跑"
        tree = window._chat_widgets["msg:" + structured["message_id"]].findChild(QTreeWidget)
        assert tree.topLevelItem(0).text(0) == "执行事实"
    finally:
        if window is not None:
            window.close()
            window.deleteLater()
            application.processEvents()
        set_lang("zh-CN")


def test_intake_condition_labels_preserve_stored_values(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget
    from eeg_harness.core.objects import sha256_file
    from eeg_harness.desktop.i18n_qt import install
    from eeg_harness.desktop.intake_card import update_intake

    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    application = QApplication.instance() or QApplication([])
    card = QWidget()
    card.inline = QWidget(card)
    card.inline.setLayout(QVBoxLayout())
    card.primary = QPushButton(card)
    path = tmp_path / "work" / "input_evidence.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"counts": {"stim": {"1": 2, "2": 3}}, "channels": []}), encoding="utf-8")
    proposal = {"source": "stim", "conditions": {}, "drop": []}
    review = {"gate": "review_intake", "review_id": "rev", "proposal": proposal}
    model = SimpleNamespace(job_id="job", pending=review, snap={"manifest": {"artifacts": [
        {"sha256": sha256_file(path), "kind": "event_evidence"}]}})
    saved = []
    store = SimpleNamespace(job_dir=lambda jid: tmp_path,
                            load_review=lambda *args: SimpleNamespace(review_id="rev", decision="pending"))
    runner = SimpleNamespace(confirm_intake=lambda jid, data: saved.append(data))
    card.w = SimpleNamespace(store=store, runner=runner, worker=None,
                             _independent_preview=lambda: False,
                             _activate_chat_owner=lambda jid: True, run_to_gate=lambda: None)
    try:
        set_lang("en")
        update_intake(card, model)
        target = card._intake_fields["1"]
        target.setCurrentIndex(target.findData("目标"))
        ignored = card._intake_fields["2"]
        ignored.setCurrentIndex(ignored.findData(None))
        assert target.currentText() == "Target" and target.currentData() == "目标"
        assert ignored.currentText() == "Ignore"
        set_lang("zh-CN")
        install().apply()
        update_intake(card, model)
        assert card._intake_fields["1"].currentData() == "目标"
        assert card._intake_fields["2"].currentData() is None
        set_lang("en")
        install().apply()
        update_intake(card, model)
        assert card._intake_fields["1"].currentText() == "Target"
        pane = card.inline.layout().itemAt(0).widget()
        pane.findChild(QPushButton).click()
        assert saved[0]["conditions"] == {"目标": ["1"]}
    finally:
        card.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_chat_probe_result_retranslates(monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget
    from eeg_harness.desktop.chat_drop import ChatDrop
    from eeg_harness.i18n import N_

    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    application = QApplication.instance() or QApplication([])
    owner = QWidget()
    probe = ChatDrop(owner)
    try:
        probe.result = ((N_("正在读取文件头…"), {}), "detail")
        set_lang("en")
        assert probe.result == ("Reading file header…", "detail")
        set_lang("zh-CN")
        assert probe.result == ("正在读取文件头…", "detail")
    finally:
        owner.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_checker_validates_each_literal_call_and_escaped_braces(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("check_i18n_test", Path(__file__).resolve().parents[1] / "tools/check_i18n.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    # Source.where is relative to ROOT; isolate the synthetic module per test.
    checker.ROOT = tmp_path
    path = tmp_path / "placeholder_test.py"
    path.write_text('tr("共 {n} 条", n=2)\ntr("共 {n} 条")\ntr("模板 {{method}}")\n', encoding="utf-8")
    try:
        _, problems = checker.scan(checker.Source(path))
        assert len(problems) == 1
        assert ":2" in problems[0][0]
        assert checker.placeholders("{{method}} {n}") == {"n"}
    finally:
        path.unlink(missing_ok=True)


def test_escaped_template_and_missing_arguments_are_strict(monkeypatch):
    monkeypatch.setenv(i18n.ENV_STRICT, "1")
    source = "留空自动命名；或填写模板，例如 {{method}}_{{condition}}_{{roi}}"
    for language in ("zh-CN", "en"):
        assert "{method}_{condition}_{roi}" in tr(source, lang=language)
        with pytest.raises(I18nFormatError):
            tr("共 {n} 条执行，点击切换或查看追溯", lang=language)


def test_localized_catalog_prefers_default_context(monkeypatch):
    source = "同一个测试词"
    default = i18n.msg_key(source)
    contextual = i18n.msg_key(source, "alternate")
    def fake_catalog(language):
        if language == "zh-CN":
            return {default: source, contextual: source}
        return {default: "Default", contextual: "Contextual"}
    monkeypatch.setattr(i18n, "catalog", fake_catalog)
    assert i18n.localized_catalog("en")[source] == "Default"
    monkeypatch.setattr(i18n, "catalog", lambda language: ({contextual: source, default: source} if language == "zh-CN" else {default: "Default", contextual: "Contextual"}))
    assert i18n.localized_catalog("en")[source] == "Default"
    monkeypatch.setattr(i18n, "catalog", lambda language: ({contextual: source, default: source} if language == "zh-CN" else {contextual: "Contextual"}))
    assert i18n.localized_catalog("en")[source] == source


def test_closed_viewers_disconnect_appearance(monkeypatch, tmp_path):
    import sys
    import mne
    import numpy as np
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.appearance import ensure_manager
    from eeg_harness.desktop.viewers import EvokedViewer, ViewerPanel

    application = QApplication.instance() or QApplication([])
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, value, traceback: errors.append(value))
    manager = ensure_manager()
    original = manager.config.to_dict()
    evoked = mne.EvokedArray(np.zeros((1, 20)), mne.create_info(["Cz"], 100, "eeg"), tmin=0)
    panels = [ViewerPanel(tmp_path / "plain"), EvokedViewer(tmp_path / "wave.fif", evoked=evoked)]
    try:
        for panel in panels:
            panel.close()
            panel.deleteLater()
        application.sendPostedEvents(None, QEvent.DeferredDelete)
        application.processEvents()
        set_lang("en")
        manager.update(mode="light" if original["mode"] == "dark" else "dark")
        application.processEvents()
        assert not errors, errors
    finally:
        manager.update(**original)
        set_lang("zh-CN")


def test_canvas_font_fallback_survives_english_ui():
    from matplotlib.figure import Figure
    from eeg_harness.desktop.workbench_style import style_canvas

    fig = Figure()
    ax = fig.subplots()
    ax.set_title("中文文件名")
    try:
        set_lang("en")
        style_canvas(fig, {"CARD": "#ffffff", "BODY": "#000000", "LINE": "#888888"})
        assert "Microsoft YaHei" in ax.title.get_fontfamily()
    finally:
        set_lang("zh-CN")


def test_feature_display_keeps_source_code_on_language_switch(tmp_path):
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.feature_viewers import FrozenView
    from eeg_harness.desktop.i18n_qt import install

    class TestView(FrozenView):
        def plot(self, figure, state):
            figure.subplots().set_title(state["display"])

    application = QApplication.instance() or QApplication([])
    panel = TestView(tmp_path / "feature")
    panel.setup()
    combo = panel.combo("display", "显示", ["矩阵", "网络"])
    combo.setCurrentIndex(1)
    try:
        set_lang("en")
        install().apply()
        application.processEvents()
        assert combo.currentText() == "Network"
        assert panel.state()["display"] == "网络"
        set_lang("zh-CN")
        install().apply()
        application.processEvents()
        assert combo.currentText() == "网络"
        assert panel.state()["display"] == "网络"
    finally:
        panel.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_evoked_plot_axes_follow_language(tmp_path):
    import mne
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.i18n_qt import install
    from eeg_harness.desktop.viewers import EvokedViewer

    application = QApplication.instance() or QApplication([])
    data = mne.EvokedArray(np.zeros((1, 20)), mne.create_info(["Cz"], 100, "eeg"), tmin=0, comment="矩阵 ERP")
    panel = EvokedViewer(tmp_path / "evoked.fif", evoked=data)
    try:
        set_lang("en")
        install().apply()
        application.processEvents()
        assert panel.canvas.figure.axes[0].get_xlabel() == "Time (ms)"
        assert panel.canvas.figure.axes[0].get_ylabel() == "Amplitude (µV)"
        assert panel.condition.currentText() == "Matrix ERP"
        assert panel.evokeds[0].comment == "矩阵 ERP"
        set_lang("zh-CN")
        install().apply()
        application.processEvents()
        assert panel.canvas.figure.axes[0].get_xlabel() == "时间 (ms)"
        assert panel.canvas.figure.axes[0].get_ylabel() == "幅值 (µV)"
        assert panel.condition.currentText() == "矩阵 ERP"
    finally:
        panel.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_viewer_dialog_controls_follow_language(tmp_path):
    from PySide6.QtWidgets import QApplication, QPushButton
    from eeg_harness.desktop.i18n_qt import install
    from eeg_harness.desktop.viewers import ViewerDialog, ViewerPanel

    application = QApplication.instance() or QApplication([])
    dialog = ViewerDialog(ViewerPanel(tmp_path / "data"))
    try:
        set_lang("en")
        install().apply()
        application.processEvents()
        assert dialog.btn_max.text() == "Maximize"
        assert dialog.btn_full.text() == "Full screen"
        assert "Save and continue" in [button.text() for button in dialog.findChildren(QPushButton)]
        set_lang("zh-CN")
        install().apply()
        application.processEvents()
        assert dialog.btn_max.text() == "最大化"
        assert dialog.btn_full.text() == "全屏"
    finally:
        dialog.close()
        dialog.deleteLater()
        application.processEvents()
        set_lang("zh-CN")


def test_worklist_flags_short_header_without_overwriting_review(tmp_path):
    from eeg_harness.application.worklist import Worklist
    from eeg_harness.desktop.worklist_page import row_traits

    records = Worklist(tmp_path / "runs")
    for suffix, count, seconds in [("bdf", 4, 1.0), ("edf", 20, 5.0), ("edf", -1, None)]:
        path = tmp_path / f"record-{count}.{suffix}"
        version = b"\xffBIOSEMI" if suffix == "bdf" else b"0       "
        path.write_bytes(version.ljust(236) + f"{count:<8}0.25    32  ".encode())
        row = records.register(path)
        assert row.get("header_duration_s") == seconds
        assert row["qc"] == "未核对"
        assert ("flagged" in row_traits(row, "")) == (seconds == 1.0)
    records.rebuild()
    assert sum("flagged" in row_traits(row, "") for row in records.rows()) == 1


def test_localized_worklist_prefill_keeps_batch_route(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop import app as desktop, harness_chat

    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    monkeypatch.setattr(desktop, "QSettings", lambda *_: QSettings(str(tmp_path / "gui.ini"), QSettings.IniFormat))
    monkeypatch.setattr(harness_chat, "handle_run_turn", lambda *args: False)
    application = QApplication.instance() or QApplication([])
    window = None
    try:
        set_lang("en")
        window = desktop.MainWindow()
        set_lang("en")
        window.i18n.apply()
        routes = []
        sources = [tmp_path / "a.fif", tmp_path / "b.fif"]
        for source in sources:
            source.touch()
        paths = [str(source) for source in sources]
        monkeypatch.setattr(window.worklist_page, "selected", lambda: [{"path": path} for path in paths])
        monkeypatch.setattr(window.worklist_page, "start_draft", lambda paths: routes.append(paths))
        monkeypatch.setattr(window, "select_view", lambda *_: None)
        previews = []
        monkeypatch.setattr(window, "_drop_records", previews.append)
        window.worklist_page.actions["workbench"].click()
        assert previews == [paths]
        window.worklist_page.to_chat()
        assert window.chat_input.toPlainText() == "Batch routing"
        assert window.chat_input.property("worklistRoutePending")
        window.chat_send()
        assert routes == [paths]
        assert not window.chat_input.property("worklistRoutePending")
        sources[1].rename(tmp_path / "moved.fif")
        window.worklist_page.actions["workbench"].click()
        assert previews == [paths]
        assert paths[1] in window.worklist_page.status.text()
    finally:
        if window is not None:
            window.close()
            window.deleteLater()
            application.processEvents()
        set_lang("zh-CN")


@pytest.mark.parametrize("text,action", [
    ("list plugins", "list_capabilities"), ("search documentation", "search_eeh_docs"),
    ("diagnose job", "diagnose_job"), ("compare two runs", "compare_runs"),
])
def test_english_offline_actions(text, action):
    from eeg_harness.agent.harness_loop import classify
    assert classify(text) == action


@pytest.mark.parametrize("text,expected", [
    ("set ICA components to 20", {"ica": {"n_components": 20}}),
    ("set ICA components to 90% and reference after ICA", {"ica": {"n_components": 0.9}, "reference_stage": "post_ica"}),
    ("set baseline -200 to 0 ms", {"epoch": {"baseline": [-0.2, 0.0]}}),
    ("disable baseline", {"epoch": {"baseline": None}}),
    ("set bandpass 1 to 40 Hz", {"filter": {"l_freq": 1.0, "h_freq": 40.0}}),
    ("re-reference to M1/M2", {"reference": "linked_mastoids", "reference_channels": ["M1", "M2"]}),
    ("mark Cz as bad channel and interpolate, keep others unchanged", {"record_interpolate": ["Cz"]}),
])
def test_english_offline_patches(text, expected):
    from eeg_harness.agent.harness_loop import classify, patch_for
    assert classify(text) == "propose_fork_patch"
    assert patch_for(text) == expected


def test_english_planner_preserves_report_and_epoch_intent():
    from eeg_harness.agent.planner import parse_request
    assert parse_request("EEG epochs only").intent == "run_epochs_only"
    result = parse_request("EEG ANOVA without report")
    assert "run_stats" in result.steps and "generate_report" not in result.steps
    assert "report_final" not in result.gates
    assert "plot_diff_wave" in parse_request("EEG difference wave and inference").steps

@pytest.mark.parametrize("language,expected", [("zh-CN", "未知时间窗规则：bad"), ("en", "Unknown time window rule: bad")])
def test_backend_validation_error_follows_ui_language(language, expected):
    import numpy as np
    from eeg_harness.measures.window_rules import window_slice
    try:
        set_lang(language)
        with pytest.raises(ValueError, match=expected):
            window_slice(np.array([0.0, 1.0]), (0.0, 1.0), rule="bad")
    finally:
        set_lang("zh-CN")


def test_unregistered_tool_reason_is_safe_in_strict_mode(monkeypatch):
    from eeg_harness.tools.registry import localized_unavailable_reason
    monkeypatch.setenv("EEG_HARNESS_I18N_STRICT", "1")
    try:
        set_lang("en")
        assert localized_unavailable_reason("动态外部异常: E42") == "动态外部异常: E42"
    finally:
        set_lang("zh-CN")


def test_default_language_and_web_catalog_are_source_keyed(monkeypatch):
    from eeg_harness.api.app import i18n_catalog
    monkeypatch.delenv(i18n.ENV_LANG, raising=False)
    set_lang(None)
    assert i18n.get_lang() == "en"
    assert i18n.base_lang("fr-FR") == "en"
    assert i18n_catalog("")["map"]["发送"] == "Send"
    assert i18n_catalog("zh-CN")["map"]["发送"] == "发送"


@pytest.mark.parametrize("locale,expected", [("zh_CN", "zh-CN"), ("en_US", "en"), ("fr_FR", "en")])
def test_desktop_system_language(monkeypatch, locale, expected):
    import PySide6.QtCore as core
    from eeg_harness.desktop.appearance import system_lang
    class Locale:
        @staticmethod
        def system():
            return Locale()
        def name(self):
            return locale
    monkeypatch.setattr(core, "QLocale", Locale)
    assert system_lang() == expected


@pytest.mark.parametrize("locale,saved,expected", [("zh-CN", "", "zh-CN"), ("en-US", "", "en"), ("fr-FR", "", "en"), ("zh-CN", "en", "en")])
def test_web_initial_language(locale, saved, expected):
    from PySide6.QtQml import QJSEngine
    from PySide6.QtCore import QCoreApplication
    app = QCoreApplication.instance() or QCoreApplication([])
    text = (ROOT / "eeg_harness" / "ui" / "index.html").read_text(encoding="utf8")
    expression = next(line.strip().removeprefix("const defaultLang = ").removesuffix(";") for line in text.splitlines() if "const defaultLang =" in line)
    engine = QJSEngine()
    result = engine.evaluate("var navigator={language:" + json.dumps(locale) + "}; var saved=" + json.dumps(saved) + "; saved || (" + expression + ")")
    assert not result.isError()
    assert result.toString() == expected


def test_pipeline_errors_remain_source_language_when_interface_is_english(tmp_path, monkeypatch):
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.core.store import JobStore
    from eeg_harness.pipeline.runner import Runner
    from eeg_harness.pipeline.steps import STEP_REGISTRY
    store = JobStore(tmp_path / "runs")
    plan = Plan("JOB-i18n", "test", "test", steps=[PlanStep(id="bad", name="test_i18n_error")])
    store.create_job(plan)
    def fail(_ctx):
        assert tr("发送", lang="en") == "Send"
        raise ValueError(tr("t1 必须大于 t0"))
    monkeypatch.setitem(STEP_REGISTRY, "test_i18n_error", fail)
    try:
        set_lang("en")
        result = Runner(store).run(plan.job_id)
        assert "t1 必须大于 t0" in result["error"]
        events = list(store.job_dir(plan.job_id).glob("*.jsonl"))
        assert events and "t1 必须大于 t0" in events[0].read_text(encoding="utf8")
        assert tr("发送") == "Send"
    finally:
        set_lang("zh-CN")


def test_stale_input_translation_keeps_protocol_prefix():
    try:
        set_lang("en")
        assert tr("stale_input：Epochs 已换版").startswith("stale_input:")
    finally:
        set_lang("zh-CN")


def test_bilingual_rules_benchmark():
    from benchmarks.run_planner_eval import run
    for language in ("zh", "en"):
        result = run("rules", language)
        assert len(result["results"]) == 28
        assert all(row["ok"] for row in result["results"])


def test_preflight_explains_errors_in_language_and_scope(tmp_path):
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.pipeline.preflight import preflight_check
    plan = Plan("JOB-preflight", "test", "test", steps=[PlanStep(id="step", name="eog_rls")])
    try:
        set_lang("en")
        result = preflight_check(plan, {}, tmp_path)
        assert result["errors"][0]["code"] == "unsupported_release_steps"
        assert result["errors"][0]["message"] == "This release does not support the selected steps: eog_rls"
        with i18n.source_language_scope():
            source = preflight_check(plan, {}, tmp_path)
        assert source["errors"][0]["message"] == "当前版本不支持所选步骤：eog_rls"
    finally:
        set_lang("zh-CN")


def test_benchmark_accepts_openai_compatible_endpoint_and_reasoning(monkeypatch):
    from benchmarks import run_planner_eval as evaluation
    rows = json.loads((ROOT / "benchmarks" / "planner_eval.json").read_text(encoding="utf8"))
    answers = {row["prompt"]: row for row in rows if row["lang"] == "en"}
    calls = []
    def fake_chat(messages, *, cfg, **kwargs):
        calls.append((cfg.base_url, cfg.model, cfg.extra, kwargs))
        row = answers[messages[-1]["content"]]
        args = {"template": row["template"]} if "template" in row else {}
        if "patch" in row:
            args = {"n_components": row["patch"].get("ica", {}).get("n_components"), "reference_stage": row["patch"].get("reference_stage")}
        return {"tool_calls": [{"function": {"name": row["action"], "arguments": json.dumps(args)}}]}
    monkeypatch.setattr(evaluation.llm, "chat", fake_chat)
    # Normalize the patch as the production tool parser would.
    result = evaluation.run("api", "en", "http://localhost:9999/v1", "test-model", reasoning_effort="none")
    assert len(calls) == 28
    assert all(base == "http://localhost:9999/v1" and model == "test-model" and extra["reasoning_effort"] == "none" and "max_tokens" not in kwargs for base, model, extra, kwargs in calls)
    assert all(row["ok"] for row in result["results"])


def test_public_bids_event_reconciliation_detects_mismatch(tmp_path):
    from types import SimpleNamespace
    import mne
    from benchmarks.verify_public import check_bids_events
    raw = SimpleNamespace(info={"sfreq": 100.0}, annotations=mne.Annotations([1.0, 2.0], [0, 0], ["target", "standard"]))
    events = tmp_path / "events.tsv"
    events.write_text("sample\tvalue\n100\ttarget\n200\tstandard\n", encoding="utf8")
    assert check_bids_events(raw, events) == 2
    events.write_text("sample\tvalue\n101\ttarget\n200\tstandard\n", encoding="utf8")
    with pytest.raises(ValueError, match="differs"):
        check_bids_events(raw, events)


@pytest.mark.parametrize("step,cutoff,baseline,expected", [
    ("build_epochs", 0.5, [-0.2, 0], True),
    ("compute_erp", 1.0, [-0.4, 0], True),
    ("compute_erp", 0.1, [-0.2, 0], False),
    ("compute_erp", 0.5, [-0.6, 0], False),
    ("compute_erp", 0.5, None, False),
    ("filter", 1.0, [-0.2, 0], False),
])
def test_highpass_baseline_advisory(tmp_path, step, cutoff, baseline, expected):
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.pipeline.preflight import preflight_check
    plan = Plan("JOB-warning", "test", "test", steps=[PlanStep(id="step", name=step)])
    config = {"filter": {"l_freq": cutoff}, "epoch": {"baseline": baseline}}
    try:
        for lang in ("zh-CN", "en"):
            set_lang(lang)
            result = preflight_check(plan, config, tmp_path)
            warning = [w for w in result["warnings"] if w["code"] == "highpass_baseline_interaction"]
            assert bool(warning) == expected
            assert not result["errors"]
            if warning:
                assert warning[0]["step"] == "preprocess"
                assert ("baseline" if lang == "en" else "基线") in warning[0]["message"]
    finally:
        set_lang("zh-CN")


def test_job_error_display_preserves_persisted_source(tmp_path, monkeypatch):
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.core.store import JobStore
    from eeg_harness.pipeline.runner import Runner
    from eeg_harness.pipeline.steps import STEP_REGISTRY
    from eeg_harness.api.app import _display_job
    store = JobStore(tmp_path / "runs")
    plan = Plan("JOB-error", "test", "test", steps=[PlanStep(id="s1", name="error_test")])
    store.create_job(plan)
    def fail(_ctx):
        raise ValueError(tr("t1 必须大于 t0"))
    monkeypatch.setitem(STEP_REGISTRY, "error_test", fail)
    try:
        set_lang("en")
        job = Runner(store).run(plan.job_id)
        result = _display_job(job)
        assert result["error_display"] == "s1/error_test: ValueError: t1 must be greater than t0"
        assert "t1 必须大于 t0" in store.load_job(plan.job_id)["error"]
        assert result["error"] == store.load_job(plan.job_id)["error"]
        assert i18n.localized_job_error("s/x: ValueError: 未注册的中文") == "s/x: ValueError: 未注册的中文"
        assert i18n.localized_job_error("s/x: ValueError: 未注册工具：abc") == "s/x: ValueError: Unregistered tool: abc"
    finally:
        set_lang("zh-CN")


def test_strict_english_file_inspection_and_unknown_job(tmp_path, monkeypatch):
    from eeg_harness.core.file_inspector import inspect_file
    from eeg_harness.core.objects import Plan, PlanStep
    from eeg_harness.core.store import JobStore
    from eeg_harness.pipeline.runner import Runner
    monkeypatch.setenv("EEG_HARNESS_I18N_STRICT", "1")
    try:
        set_lang("en")
        empty = tmp_path / "empty.edf"
        empty.touch()
        assert inspect_file(empty).reason == "Empty file (0 bytes)"
        assert inspect_file(tmp_path / "missing.edf").reason == "Input path does not exist"
        store = JobStore(tmp_path / "runs")
        plan = Plan("JOB-unknown", "test", "test", steps=[PlanStep(id="s1", name="unknown_step")])
        store.create_job(plan)
        job = Runner(store).run(plan.job_id)
        assert job["error"] == "未知步骤：unknown_step"
        assert i18n.localized_job_error(job) == "Unknown step: unknown_step"
    finally:
        set_lang("zh-CN")
