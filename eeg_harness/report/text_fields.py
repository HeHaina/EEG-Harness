# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Minimal OOXML text-field renderer for installations without docxtpl."""
import re

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

from ..i18n import tr

FIELD = re.compile(r"{{\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*}}")


def render_fields(template, values):
    doc = Document(template)

    def value(match):
        obj = values
        for key in match[1].split("."):
            if not isinstance(obj, dict) or key not in obj:
                raise ValueError(tr("模板字段未找到：{field}", field=match[1]))
            obj = obj[key]
        if obj is None or isinstance(obj, (dict, list, tuple)):
            raise ValueError(tr("字段 {field} 不是文本值；复杂模板需要 docxtpl", field=match[1]))
        return str(obj)

    for part in doc.part.package.parts:
        if part is not doc.part and not str(part.partname).startswith(("/word/header", "/word/footer")):
            continue
        for el in part.element.iter(qn("w:p")):
            runs = Paragraph(el, doc).runs
            text = "".join(r.text for r in runs)
            # Right to left: keep original offsets and surrounding Word formatting.
            for match in reversed(list(FIELD.finditer(text))):
                offset = 0
                for run in runs:
                    s, end = offset, offset + len(run.text)
                    offset = end
                    if s < match.end() and end > match.start():
                        head = run.text[:max(0, match.start()-s)]
                        tail = run.text[max(0, match.end()-s):]
                        run.text = head + (value(match) if s <= match.start() else "") + tail
    return doc
