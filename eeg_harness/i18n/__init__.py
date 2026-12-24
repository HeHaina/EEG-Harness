# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Interface translation with content-hash keys and Chinese source fallback.

The Chinese source string is the message identity: ``msg_key()`` hashes it, so a
catalog entry can never drift silently when the source is edited, and a missing
entry always degrades to the Chinese text instead of a bare key.

Only display text goes through :func:`tr`. Values written to ``plan.json``,
``analysis_spec.json``, ``review_decision.json`` or ``artifact_manifest.json``
must stay language independent, so those modules never call :func:`tr`.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

SOURCE_LANG = "zh-CN"
DEFAULT_LANG = "en"
ENV_LANG = "EEG_HARNESS_LANG"
ENV_STRICT = "EEG_HARNESS_I18N_STRICT"

LOCALES_DIR = Path(__file__).resolve().parent / "locales"

#: Per-language metadata: endonym, English name, text direction, preferred font
#: stack and the CLDR plural categories the language actually uses.
LANGUAGES: dict[str, dict[str, Any]] = {
    "zh-CN": {
        "name": "简体中文",
        "english": "Simplified Chinese",
        "direction": "ltr",
        "fonts": ("Microsoft YaHei", "Segoe UI", "Arial"),
        "plural": ("other",),
    },
    "en": {
        "name": "English",
        "english": "English",
        "direction": "ltr",
        "fonts": ("Segoe UI", "Microsoft YaHei", "Arial"),
        "plural": ("one", "other"),
    },
    # Registered ahead of translation work so layout, font and plural code paths
    # are already exercised; catalogs may legitimately be empty.
    "ja": {
        "name": "日本語",
        "english": "Japanese",
        "direction": "ltr",
        "fonts": ("Yu Gothic UI", "Meiryo", "Microsoft YaHei", "Segoe UI"),
        "plural": ("other",),
    },
    "ar": {
        "name": "العربية",
        "english": "Arabic",
        "direction": "rtl",
        "fonts": ("Segoe UI", "Tahoma", "Arial"),
        "plural": ("zero", "one", "two", "few", "many", "other"),
    },
}

SUPPORTED_LANGS: tuple[str, ...] = tuple(LANGUAGES)

_ALIASES = {
    "zh": "zh-CN", "zh-cn": "zh-CN", "zh-hans": "zh-CN", "zh-sg": "zh-CN",
    "zh-hant": "zh-CN", "zh-tw": "zh-CN", "zh-hk": "zh-CN",
    "en-us": "en", "en-gb": "en", "en": "en",
    "ja-jp": "ja", "ja": "ja",
    "ar-sa": "ar", "ar": "ar",
}


class I18nError(Exception):
    """Base class for translation failures."""


class I18nMissing(I18nError):
    """A catalog entry is missing while strict mode is enabled."""

    def __init__(self, key: str, source: str, lang: str):
        super().__init__(f"missing {lang} translation for {source!r} (key {key})")
        self.key = key
        self.source = source
        self.lang = lang


class I18nFormatError(I18nError):
    """A translation template does not accept the placeholders it was given."""


_lock = threading.RLock()
_current: str | None = None
_source_scope: ContextVar[bool] = ContextVar("i18n_source_scope", default=False)
_catalogs: dict[str, dict[str, Any]] = {}
_listeners: list[Callable[[str], None]] = []


def base_lang(tag: str | None) -> str:
    """Normalize a locale tag such as ``en_GB`` or ``zh-Hans`` to a known language."""
    if not tag:
        return DEFAULT_LANG
    text = str(tag).strip().replace("_", "-")
    lowered = text.lower()
    if lowered in _ALIASES:
        return _ALIASES[lowered]
    head = lowered.split("-", 1)[0]
    for candidate in SUPPORTED_LANGS:
        if candidate.lower().split("-", 1)[0] == head:
            return candidate
    return DEFAULT_LANG


def direction(lang: str | None = None) -> str:
    """``"ltr"`` or ``"rtl"`` for the given or active language."""
    return LANGUAGES[resolve_lang(lang)]["direction"]


def font_stack(lang: str | None = None) -> tuple[str, ...]:
    """Preferred font families, most specific first, for the given language."""
    return tuple(LANGUAGES[resolve_lang(lang)]["fonts"])


def language_name(lang: str, *, english: bool = False) -> str:
    meta = LANGUAGES[resolve_lang(lang)]
    return str(meta["english"] if english else meta["name"])


def available_languages() -> list[tuple[str, str]]:
    """``(tag, endonym)`` pairs for building a language picker."""
    return [(tag, str(meta["name"])) for tag, meta in LANGUAGES.items()]


def resolve_lang(lang: str | None = None) -> str:
    if lang is None:
        return get_lang()
    return base_lang(lang)


def _strict() -> bool:
    return os.environ.get(ENV_STRICT, "").strip() not in ("", "0", "false", "False")


def msg_key(source: str, ctx: str = "") -> str:
    """Stable key for a source string, optionally disambiguated by a context salt."""
    payload = source if not ctx else f"{ctx}\x00{source}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _load(lang: str) -> dict[str, Any]:
    lang = base_lang(lang)
    cached = _catalogs.get(lang)
    if cached is not None:
        return cached
    messages: dict[str, Any] = {}
    path = LOCALES_DIR / f"{lang}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        body = raw.get("messages", raw) if isinstance(raw, dict) else {}
        if isinstance(body, dict):
            messages = {str(k): v for k, v in body.items() if not str(k).startswith("_")}
    except (OSError, ValueError, TypeError):
        messages = {}
    _catalogs[lang] = messages
    return messages


def catalog(lang: str) -> Mapping[str, Any]:
    """Read-only view of a language catalog, keyed by :func:`msg_key`."""
    return _load(lang)


def reload_catalogs() -> None:
    """Drop cached catalogs, for tests and for the translation checker."""
    with _lock:
        _catalogs.clear()


def supported_languages() -> tuple[str, ...]:
    """Every language this build knows about, translated or not."""
    return SUPPORTED_LANGS


def localized_catalog(lang: str | None = None) -> dict[str, Any]:
    """Flat ``{中文原文: 译文}`` table, for clients that cannot hash.

    The desktop shells look strings up by :func:`msg_key`; a browser has no
    SHA-1 handy, so the Web UI asks the API for this already-resolved table
    instead of carrying its own copy of the word list.
    """
    code = resolve_lang(lang)
    sources = catalog(SOURCE_LANG)
    target: Mapping[str, Any] = {} if code == SOURCE_LANG else catalog(code)
    table: dict[str, Any] = {}
    for key, source in sources.items():
        if not isinstance(source, str):
            continue
        if code == SOURCE_LANG:
            table[source] = source
            continue
        default_key = msg_key(source)
        if key == default_key:
            table[source] = target.get(key, source)
        elif sources.get(default_key) != source and source not in table:
            entry = target.get(key)
            if entry is not None:
                table[source] = entry
    return table


def localized_job_error(job: Mapping[str, Any] | str | None, *, lang: str | None = None) -> str:
    """Localize registered source messages for display without modifying a job.

    Unknown text is preserved. The stored exception prefix and protocol tokens
    remain intact, and named substitutions are taken from the source message.
    """
    import re
    from string import Formatter

    text = str(job.get("error") or "") if isinstance(job, Mapping) else str(job or "")
    language = resolve_lang(lang)
    if not text:
        return text
    if language == SOURCE_LANG:
        # Also reverse-translate known English catalog messages back to Chinese when a job failed under en locale.
        source_catalog, en_catalog = catalog(SOURCE_LANG), catalog("en")
        prefix = ""
        match = re.match(r"^([^:\n]+/[^:\n]+: [A-Za-z_][A-Za-z_0-9.]*: )", text)
        if match:
            prefix, text = match.group(1), text[match.end():]
        en_to_zh: list[tuple[int, str, str]] = []
        for k, en_msg in en_catalog.items():
            zh_msg = source_catalog.get(k)
            if not isinstance(en_msg, str) or not isinstance(zh_msg, str) or k != msg_key(zh_msg):
                continue
            if en_msg == text:
                return prefix + zh_msg
            try:
                parts = list(Formatter().parse(en_msg))
            except ValueError:
                continue
            if not any(field is not None for _, field, _, _ in parts):
                continue
            pattern, fields, literal_length = [], set(), 0
            for literal, field, spec, conversion in parts:
                literal_length += len(literal)
                pattern.append(re.escape(literal))
                if field is not None:
                    if spec or conversion or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field):
                        break
                    pattern.append(f"(?P={field})" if field in fields else f"(?P<{field}>.+?)")
                    fields.add(field)
            else:
                en_to_zh.append((literal_length, "".join(pattern), zh_msg))
        for _, pattern, zh_msg in sorted(en_to_zh, key=lambda item: -item[0]):
            matched = re.fullmatch(pattern, text, flags=re.DOTALL)
            if matched:
                try:
                    return prefix + zh_msg.format(**matched.groupdict())
                except (KeyError, ValueError, IndexError):
                    continue
        return prefix + text
    source_catalog, target_catalog = catalog(SOURCE_LANG), catalog(language)
    prefix = ""
    match = re.match(r"^([^:\n]+/[^:\n]+: [A-Za-z_][A-Za-z_0-9.]*: )", text)
    if match:
        prefix, text = match.group(1), text[match.end():]

    def translate_message(message: str) -> str:
        key = msg_key(message)
        if source_catalog.get(key) == message and isinstance(target_catalog.get(key), str):
            return target_catalog[key]
        candidates = []
        for key, source in source_catalog.items():
            target = target_catalog.get(key)
            if not isinstance(source, str) or not isinstance(target, str) or key != msg_key(source):
                continue
            try:
                parts = list(Formatter().parse(source))
            except ValueError:
                continue
            if not any(field is not None for _, field, _, _ in parts):
                continue
            pattern, fields, literal_length = [], set(), 0
            for literal, field, spec, conversion in parts:
                literal_length += len(literal)
                pattern.append(re.escape(literal))
                if field is not None:
                    if spec or conversion or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field):
                        break
                    pattern.append(f"(?P={field})" if field in fields else f"(?P<{field}>.+?)")
                    fields.add(field)
            else:
                candidates.append((literal_length, "".join(pattern), target))
        for _, pattern, target in sorted(candidates, key=lambda item: -item[0]):
            matched = re.fullmatch(pattern, message, flags=re.DOTALL)
            if matched:
                try:
                    return target.format(**matched.groupdict())
                except (KeyError, ValueError, IndexError):
                    continue
        return message

    result = translate_message(text)
    if result == text and "；" in text:
        parts = text.split("；")
        translated = [translate_message(part) for part in parts]
        if translated != parts:
            result = "; ".join(translated)
    return prefix + result


def plural_category(lang: str, count: Any) -> str:
    """CLDR plural category for ``count`` in ``lang``."""
    lang = base_lang(lang)
    try:
        n = abs(int(count))
    except (TypeError, ValueError):
        return "other"
    if lang in ("ja",) or lang == SOURCE_LANG:
        return "other"
    if lang == "ar":
        if n == 0:
            return "zero"
        if n == 1:
            return "one"
        if n == 2:
            return "two"
        if 3 <= n % 100 <= 10:
            return "few"
        if 11 <= n % 100 <= 99:
            return "many"
        return "other"
    return "one" if n == 1 else "other"


def _select(entry: Any, lang: str, fmt: Mapping[str, Any]) -> str:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        count = fmt.get("n", fmt.get("count"))
        category = plural_category(lang, count) if count is not None else "other"
        value = entry.get(category)
        if value is None:
            value = entry.get("other")
        if value is None and entry:
            value = next(iter(entry.values()))
        return str(value) if value is not None else ""
    return str(entry)


def tr(source: str, /, *, ctx: str = "", lang: str | None = None, **fmt: Any) -> str:
    """Translate ``source`` (Chinese) into the active or requested language.

    ``ctx`` salts the hash so homographs such as 确认 (Confirm) and 确认 (Sign off)
    can hold different translations while still falling back to the same source.
    Placeholders must be named; ``{n}``/``{count}`` also drives CLDR plurals.
    """
    target = SOURCE_LANG if lang is None and _source_scope.get() else resolve_lang(lang)
    key = msg_key(source, ctx)
    template = source
    if target != SOURCE_LANG:
        entry = _load(target).get(key)
        if entry is None:
            if _strict():
                raise I18nMissing(key, source, target)
        else:
            template = _select(entry, target, fmt)
    if not fmt and "{" not in template and "}" not in template:
        return template
    try:
        return template.format(**fmt)
    except (KeyError, IndexError, ValueError) as exc:
        if _strict():
            raise I18nFormatError(
                f"{target} translation for {source!r} cannot take {sorted(fmt)}"
            ) from exc
        try:
            return source.format(**fmt)
        except (KeyError, IndexError, ValueError):
            return source


@contextmanager
def source_language_scope():
    """Keep implicitly translated persisted pipeline data in the source language.

    Explicit language arguments continue to work, including report rendering.
    The override is local to the current execution context and does not change
    the interface language or notify UI listeners.
    """
    token = _source_scope.set(True)
    try:
        yield
    finally:
        _source_scope.reset(token)


#: Short alias used by interface modules.
t = tr


def N_(source: str) -> str:
    """Mark a literal for extraction without translating it.

    Use it for static tables (button labels, preset names, catalog rows) whose
    values are looked up later through :func:`tr`. It returns the source string
    unchanged, so wrapping a table costs nothing at runtime; the audit in
    ``tools/check_i18n.py`` collects the literal and ``tr`` still sees a plain
    string when the table is read.
    """
    return source


def ltr(text: str) -> str:
    """Isolate a technical token so an RTL paragraph cannot mirror it."""
    if direction() != "rtl" or not text:
        return text
    return "\u2066" + text + "\u2069"


def get_lang() -> str:
    with _lock:
        if _current is not None:
            return _current
    return base_lang(os.environ.get(ENV_LANG) or DEFAULT_LANG)


def set_lang(lang: str | None) -> str:
    """Activate a language and notify listeners. ``None`` restores the default."""
    global _current
    resolved = None if lang is None else base_lang(lang)
    with _lock:
        if resolved == _current:
            return get_lang()
        _current = resolved
    active = get_lang()
    for callback in list(_listeners):
        try:
            callback(active)
        except Exception:  # a broken listener must not break the switch
            continue
    return active


def add_listener(callback: Callable[[str], None]) -> Callable[[], None]:
    """Register ``callback(lang)``; returns a function that unregisters it."""
    with _lock:
        _listeners.append(callback)

    def remove() -> None:
        with _lock:
            if callback in _listeners:
                _listeners.remove(callback)

    return remove


def missing_entries(lang: str, keys: Iterable[str]) -> list[str]:
    """Keys absent from ``lang``'s catalog, for coverage reporting."""
    body = _load(lang)
    return [key for key in keys if key not in body]


def report_lang(config: Any = None) -> str:
    """Language for a generated report, independent of the interface language.

    ``config`` may be a mapping or an object carrying ``report_lang``/``lang``.
    Defaults to the active interface language when nothing is specified.
    """
    value = None
    if isinstance(config, Mapping):
        value = config.get("report_lang") or config.get("lang")
    elif config is not None:
        value = getattr(config, "report_lang", None) or getattr(config, "lang", None)
    return base_lang(value) if value else get_lang()


__all__ = [
    "DEFAULT_LANG", "ENV_LANG", "ENV_STRICT", "I18nError", "I18nFormatError", "N_",
    "I18nMissing", "LANGUAGES", "LOCALES_DIR", "SOURCE_LANG", "SUPPORTED_LANGS",
    "add_listener", "available_languages", "base_lang", "catalog", "direction", "localized_job_error",
    "font_stack", "get_lang", "language_name", "localized_catalog", "ltr",
    "missing_entries", "msg_key", "plural_category", "reload_catalogs",
    "report_lang", "resolve_lang", "set_lang", "source_language_scope", "supported_languages", "t", "tr",
]
