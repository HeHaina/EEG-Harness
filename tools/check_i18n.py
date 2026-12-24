# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Audit the interface translation catalogs against the source tree.

Every user-visible Chinese string handed to :func:`eeg_harness.i18n.tr`, to a
``bind_*`` helper, or marked with ``N_`` is keyed the same way the runtime keys
it, then compared with ``eeg_harness/i18n/locales/*.json``.

Usage::

    python tools/check_i18n.py             # report only, exit 1 on errors
    python tools/check_i18n.py --sync      # add newly written source strings
    python tools/check_i18n.py --strict    # also fail on untranslated keys
    python tools/check_i18n.py --list-missing

Checks performed:

1. ``tr`` and the ``bind_*`` helpers must receive the source text as a literal.
   A variable is only accepted when the call site carries a ``# i18n: dynamic``
   comment, which means the literal is registered elsewhere with ``N_()``.
   Anything else silently escapes every catalog, so it is an error.
2. A translated string built with an f-string can never match a catalog entry,
   so ``tr(f"...")`` is an error.
3. Positional placeholders (``{}``, ``%s``) break word order in other languages;
   only named ``{count}`` style placeholders are accepted.
4. The placeholder set must be identical between source and translation.
5. Every ``{placeholder}`` in a source string must be passed by the call site.
6. Glossary terms are used consistently in the translations.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "eeg_harness"
LOCALES = PACKAGE / "i18n" / "locales"
SOURCE_LANG = "zh-CN"
TRANSLATED = ("en",)

CJK = re.compile(r"[\u3400-\u9fff]")
NAMED = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")
POSITIONAL = re.compile(r"(?<!\{)\{\}(?!\})|%[sdrf]")
ANNOTATION = "# i18n: dynamic"

TR_CALLS = {"tr", "t"}
MARKER_CALLS = {"N_"}

UI_HTML = PACKAGE / "ui" / "index.html"
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
CSS_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"(?<![:\w])//[^\n]*")
JS_STRING = re.compile(r'"([^"\n]*)"')
#: name -> index of the argument that carries the source text
BIND_ARGS = {
    "bind_text": 1,
    "bind_tab": 2,
    "bind_action": 1,
    "bind_headers": 1,
    "bind_combo": 1,
    "bind_combo_labels": 1,
}


def msg_key(source: str, ctx: str = "") -> str:
    """Mirror of :func:`eeg_harness.i18n.msg_key`, kept dependency-free."""
    payload = source if not ctx else f"{ctx}\x00{source}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


class Hit:
    __slots__ = ("source", "ctx", "path", "line", "kwargs", "declared")

    def __init__(self, source, ctx, path, line, kwargs=None, declared=False):
        self.source, self.ctx, self.path, self.line = source, ctx, path, line
        self.kwargs = kwargs or set()
        self.declared = declared

    @property
    def key(self) -> str:
        return msg_key(self.source, self.ctx)

    def where(self) -> str:
        return f"{self.path.relative_to(ROOT).as_posix()}:{self.line}"


class Source:
    """One parsed module plus its raw lines, for annotation lookups."""

    def __init__(self, path: Path):
        self.path = path
        self.text = path.read_text(encoding="utf-8-sig")
        self.lines = self.text.splitlines()
        self.rel = path.relative_to(ROOT).as_posix()
        try:
            self.tree: ast.Module | None = ast.parse(self.text, filename=str(path))
            self.error: str | None = None
        except SyntaxError as exc:  # pragma: no cover - reported, not raised
            self.tree = None
            self.error = f"syntax error: {exc}"

    def annotated(self, lineno: int) -> bool:
        if 1 <= lineno <= len(self.lines):
            return ANNOTATION in self.lines[lineno - 1]
        return False


def _literal(node) -> str | None:
    """Resolve a string literal, including implicit and ``+`` concatenation."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _strings_in(node) -> list[tuple[str, int]]:
    """Every string literal inside an argument expression, with its line."""
    found: list[tuple[str, int]] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            found.append((child.value, getattr(child, "lineno", 0)))
    return found


def _ctx_of(call: ast.Call) -> str:
    for keyword in call.keywords:
        if keyword.arg == "ctx":
            value = _literal(keyword.value)
            if value is not None:
                return value
    return ""


def _name_of(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _report(module: "Source", node: ast.Call, name: str, argument, problems) -> None:
    """Explain why a source argument cannot be audited."""
    if isinstance(argument, ast.JoinedStr):
        problems.append((f"{module.rel}:{node.lineno}",
                         f"{name}() received an f-string; use plain source text with "
                         "named placeholders"))
    elif not module.annotated(node.lineno):
        problems.append((f"{module.rel}:{node.lineno}",
                         f"{name}() source is not a literal; register it with N_() and "
                         f"add '{ANNOTATION}'"))


def scan(module: Source) -> tuple[list[Hit], list[tuple[str, str]]]:
    """Return (hits, problems) for one module."""
    if module.tree is None:
        return [], [(module.rel, module.error or "syntax error")]

    hits: list[Hit] = []
    problems: list[tuple[str, str]] = []

    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Call):
            continue
        name = _name_of(node)
        if name in MARKER_CALLS:
            source = _literal(node.args[0]) if node.args else None
            if source is None:
                problems.append((f"{module.rel}:{node.lineno}",
                                 "N_() needs a string literal"))
                continue
            if CJK.search(source):
                hits.append(Hit(source, "", module.path, node.lineno, declared=True))
            continue

        index = 0 if name in TR_CALLS else BIND_ARGS.get(name)
        if index is None:
            continue
        if len(node.args) <= index:
            continue
        argument = node.args[index]
        keywords = {keyword.arg for keyword in node.keywords if keyword.arg}
        source_literal = _literal(argument)
        if name in TR_CALLS | {"bind_text"} and source_literal is not None:
            if not any(keyword.arg is None for keyword in node.keywords):
                expected = set(NAMED.findall(source_literal))
                reserved = {"ctx", "lang"} if name in TR_CALLS else {"ctx", "prop"}
                supplied = keywords - reserved
                if expected != supplied:
                    problems.append((f"{module.rel}:{node.lineno}",
                                     f"call placeholders {sorted(expected)} do not match passed arguments {sorted(supplied)}"))
        if name in TR_CALLS:
            source = _literal(argument)
            if source is None:
                _report(module, node, name, argument, problems)
                continue
            hits.append(Hit(source, _ctx_of(node), module.path, node.lineno, keywords))
            continue
        # bind_combo/bind_combo_labels/bind_headers take a container of sources,
        # and every string inside it is user-visible, so all of them are collected.
        pool = _strings_in(argument)
        visible = [(text, line) for text, line in pool if CJK.search(text)]
        if not visible:
            # A dict subscript such as ``row["label"]`` yields the key as a string
            # literal, so "the pool is non-empty" cannot mean "the text is
            # audited": only a literal argument, or a CJK string inside a
            # container literal, proves the source is actually visible here.
            if _literal(argument) is None:
                _report(module, node, name, argument, problems)
            continue
        for text, line in visible:
            hits.append(Hit(text, _ctx_of(node), module.path, line or node.lineno, keywords))

    return hits, problems


def _blank(text: str, pattern: re.Pattern) -> str:
    """Replace regex matches with spaces, keeping offsets and line numbers."""
    return pattern.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def scan_web() -> list[Hit]:
    """User-visible strings in the single-page UI.

    The page has no SHA-1 implementation: it asks ``/api/i18n/{lang}`` for a
    resolved ``{中文原文: 译文}`` table. So every Chinese literal it carries -
    ``tr("...")`` arguments, ``data-i18n`` attribute values and the label
    dictionaries it renders - has to exist in the catalogs. Comments are
    blanked first so documentation does not become a translation task.
    """
    if not UI_HTML.is_file():
        return []
    text = UI_HTML.read_text(encoding="utf-8-sig")
    for pattern in (HTML_COMMENT, CSS_COMMENT, LINE_COMMENT):
        text = _blank(text, pattern)
    hits: list[Hit] = []
    for match in JS_STRING.finditer(text):
        literal = match.group(1)
        if not CJK.search(literal):
            continue
        line = text.count("\n", 0, match.start()) + 1
        hits.append(Hit(literal, "", UI_HTML, line))
    return hits


def collect() -> tuple[dict[str, Hit], list[tuple[str, str]]]:
    hits: dict[str, Hit] = {}
    problems: list[tuple[str, str]] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        module = Source(path)
        found, issues = scan(module)
        problems.extend(issues)
        for hit in found:
            if not CJK.search(hit.source):
                continue
            if POSITIONAL.search(hit.source):
                problems.append(
                    (hit.where(), f"positional placeholder in {hit.source!r}; use {{name}}")
                )
            hits.setdefault(hit.key, hit)
    for hit in scan_web():
        if POSITIONAL.search(hit.source):
            problems.append(
                (hit.where(), f"positional placeholder in {hit.source!r}; use {{name}}")
            )
        hits.setdefault(hit.key, hit)
    return hits, problems


def load(lang: str) -> dict:
    path = LOCALES / f"{lang}.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    body = raw.get("messages", raw) if isinstance(raw, dict) else {}
    return {str(k): v for k, v in body.items() if not str(k).startswith("_")}


def placeholders(value) -> set[str]:
    if isinstance(value, str):
        return set(NAMED.findall(value))
    if isinstance(value, dict):
        found: set[str] = set()
        for part in value.values():
            found |= placeholders(part)
        return found
    return set()


def dump(lang: str, messages: dict, note: str) -> None:
    LOCALES.mkdir(parents=True, exist_ok=True)
    body = {
        "_comment": note,
        "language": lang,
        "messages": {key: messages[key] for key in sorted(messages)},
    }
    path = LOCALES / f"{lang}.json"
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def glossary_problems(zh: dict, en: dict) -> list[tuple[str, str]]:
    sys.path.insert(0, str(ROOT))
    try:
        from eeg_harness.i18n.glossary import check_consistency
    finally:
        sys.path.pop(0)
    issues: list[tuple[str, str]] = []
    for key, source in zh.items():
        translation = en.get(key)
        if not isinstance(translation, str):
            continue
        for _source, _text, term, expected in check_consistency([(source, translation)]):
            issues.append((f"en.json:{key}",
                           f"{term!r} should read {expected!r} in {translation!r}"))
    return issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit interface translation catalogs.")
    parser.add_argument("--sync", action="store_true", help="write new zh-CN source strings")
    parser.add_argument("--strict", action="store_true", help="fail when en is incomplete")
    parser.add_argument("--list-missing", action="store_true", help="print untranslated sources")
    args = parser.parse_args(argv)

    hits, problems = collect()
    zh = load("zh-CN")
    en = load("en")

    if args.sync:
        merged = dict(zh)
        added = 0
        for key, hit in hits.items():
            if key not in merged:
                merged[key] = hit.source
                added += 1
        dump(SOURCE_LANG, merged, "Generated source catalog. Keys are sha1(source)[:10].")
        zh = merged
        print(f"zh-CN.json: +{added} key(s), {len(merged)} total")

    missing_zh = [hit for key, hit in hits.items() if key not in zh]
    orphan_zh = [key for key in zh if key not in hits]
    missing_en: list[Hit] = []
    bad_placeholders: list[tuple[Hit, str, str]] = []
    for key, hit in hits.items():
        value = en.get(key)
        if value is None:
            missing_en.append(hit)
            continue
        expected = set(NAMED.findall(hit.source))
        got = placeholders(value)
        if got != expected:
            bad_placeholders.append((hit, str(sorted(expected)), str(sorted(got))))

    total = len(hits)
    translated = total - len(missing_en)
    print(f"source strings : {total}")
    print(f"zh-CN entries  : {len(zh)} (missing {len(missing_zh)}, orphan {len(orphan_zh)})")
    print(f"en coverage    : {translated}/{total} ({0 if not total else translated * 100 // total}%)")
    if args.list_missing:
        for hit in sorted(missing_en, key=lambda h: h.where()):
            print(f"  untranslated  {hit.where()}  {hit.source[:70]!r}")
    for hit, expected, got in bad_placeholders:
        problems.append(
            (hit.where(), f"placeholder mismatch for {hit.source[:50]!r}: "
                          f"source {expected} translation {got}")
        )
    for hit in missing_zh:
        problems.append((hit.where(), f"missing zh-CN key {hit.key} for {hit.source[:60]!r}"))
    for key in orphan_zh:
        print(f"  note: zh-CN key {key} no longer appears in source")
    problems.extend(glossary_problems(zh, en))

    for where, message in problems:
        print(f"ERROR {where}  {message}")
    if problems:
        print(f"\n{len(problems)} problem(s).")
        return 1
    if args.strict and missing_en:
        print(f"\nstrict: {len(missing_en)} untranslated string(s).")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
