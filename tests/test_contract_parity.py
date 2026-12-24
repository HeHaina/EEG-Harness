# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Contract parity between the tool registry and the runner step table.

A declared tool that points at nothing, or an executable step that no tool
declares, is a silent hole in the audit trail. These tests keep the two tables
in step and keep the human-readable summary a display value only: the Chinese
source string is what any payload may carry, never the translated one.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from eeg_harness.i18n import LOCALES_DIR, catalog, msg_key, set_lang, tr

SHIPPED = tuple(sorted(p.stem for p in Path(LOCALES_DIR).glob("*.json")))
from eeg_harness.pipeline.runner import STEP_REGISTRY
from eeg_harness.tools import registry

CJK_RANGES = (
    (0x2E80, 0x9FFF),
    (0x3000, 0x303F),
    (0xFF00, 0xFFEF),
)


def has_cjk(text: str) -> bool:
    return any(lo <= ord(ch) <= hi for ch in text for lo, hi in CJK_RANGES)


def resolve(dotted: str):
    """Import the longest importable prefix, then walk the remaining attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        target = module
        for attr in parts[cut:]:
            target = getattr(target, attr)
        return target
    raise ImportError(dotted)


TOOLS = sorted(registry.REGISTRY.values(), key=lambda spec: spec.name)


def test_registry_is_populated():
    assert len(TOOLS) > 40
    assert not any(spec.kind not in registry._TOOL_KINDS for spec in TOOLS)


def test_every_tool_declares_a_resolvable_implementation():
    broken = []
    for spec in TOOLS:
        if not spec.impl_path:
            broken.append((spec.name, "missing impl_path"))
            continue
        try:
            assert callable(resolve(spec.impl_path)) or resolve(spec.impl_path)
        except (ImportError, AttributeError, AssertionError) as exc:
            broken.append((spec.name, f"{spec.impl_path}: {type(exc).__name__}"))
    assert broken == []


def test_steps_and_tools_cover_each_other():
    declared = {spec.step for spec in TOOLS if spec.step}
    executable = set(STEP_REGISTRY)
    assert executable - declared == set(), "step executable but no tool declares it"
    assert declared - executable == set(), "tool declares a step the runner cannot run"


def test_parameters_do_not_overlap():
    for spec in TOOLS:
        assert not set(spec.params) & set(spec.optional_params), spec.name


def test_every_summary_is_translated():
    assert "zh-CN" in SHIPPED and "en" in SHIPPED
    for spec in TOOLS:
        key = msg_key(spec.summary_zh)
        for lang in SHIPPED:
            assert key in catalog(lang), (spec.name, lang)
        english = tr(spec.summary_zh, lang="en")
        assert english and not has_cjk(english), (spec.name, english)


def test_summary_is_display_only():
    """The stored field stays Chinese; only the property follows the language."""
    try:
        set_lang("en")
        for spec in TOOLS:
            assert has_cjk(spec.summary_zh)
            assert not has_cjk(spec.summary)
            assert spec.summary != spec.summary_zh
    finally:
        set_lang("zh-CN")
    for spec in TOOLS:
        assert spec.summary == spec.summary_zh


def test_unavailable_tools_stay_registered():
    sample = TOOLS[0]
    original = sample.unavailable_reason
    try:
        sample.unavailable_reason = tr("用户在设置中停用")
        assert sample.name in registry.REGISTRY
        assert sample not in registry.available_tools()
    finally:
        sample.unavailable_reason = original
    assert sample in registry.available_tools()


def test_unknown_tool_is_rejected():
    with pytest.raises(KeyError):
        registry.get("no_such_tool")


def test_replay_sources_close_package_relative_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "eeg_harness"
    paths = [line.strip() for line in (root / "report/replay_sources.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    def module_for(path):
        if path == "__init__.py":
            return "eeg_harness"
        if path.endswith("/__init__.py"):
            return "eeg_harness." + path[:-12].strip("/").replace("/", ".")
        return "eeg_harness." + path[:-3].replace("/", ".")
    modules = {module_for(path) for path in paths if path.endswith(".py")}
    missing = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        module = module_for(path)
        package = module if path.endswith("__init__.py") else module.rsplit(".", 1)[0]
        for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            parts = package.split(".")
            base = ".".join(parts[:len(parts) - node.level + 1])
            if node.module:
                base += "." + node.module
            if base not in modules:
                missing.append((path, node.lineno, base))
            for alias in node.names:
                target = base + "." + alias.name
                relative = target.removeprefix("eeg_harness.").replace(".", "/")
                if ((root / (relative + ".py")).is_file() or (root / relative / "__init__.py").is_file()) and target not in modules:
                    missing.append((path, node.lineno, target))
    assert not missing, missing


def test_disabled_tool_reason_is_localized_without_leaking_code(monkeypatch):
    from eeg_harness.i18n import set_lang
    sample = TOOLS[0]
    previous = sample.unavailable_reason
    monkeypatch.setenv("EEG_HARNESS_I18N_STRICT", "1")
    try:
        sample.unavailable_reason = registry.USER_DISABLED
        set_lang("en")
        messages = registry.check_call(sample.name, {})
        assert any("Tool unavailable" in message for message in messages)
        assert all(registry.USER_DISABLED not in message for message in messages)
        assert sample.unavailable_reason == registry.USER_DISABLED
    finally:
        sample.unavailable_reason = previous
        set_lang("zh-CN")
