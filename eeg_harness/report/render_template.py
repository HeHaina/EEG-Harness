# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from ..core.store import atomic_output
from .bundle import ReportBundle
from ..i18n import report_lang, tr


def _flat(bundle: ReportBundle) -> dict:
    data = bundle.to_dict()
    data.update({"PATIENT_NAME": bundle.identity.get("patient_name", bundle.identity.get("name", "")),
                 "TEST_INFO": bundle.test.get("description", ""),
                 "COMPONENT": ", ".join(bundle.profile.get("components", [])),
                 "TEST_RESULTS": bundle.conclusion.get("text", ""),
                 "DOCTOR_NAME": bundle.signature.get("doctor", bundle.signature.get("doctor_name", ""))})
    return data


def render_template(bundle: ReportBundle, template: str | Path, output: str | Path) -> Path:
    """Render a DOCX template from the same bundle.

    docxtpl is used when installed.  A small text-placeholder fallback keeps
    the engine usable in the base installation and preserves the source file.
    """
    lang = report_lang(bundle.profile)
    template, output = Path(template), Path(output)
    if not template.is_file():
        raise FileNotFoundError(template)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = _flat(bundle)
    from .preflight import inspect_template, texts
    values.update(ERP_IMAGES=bundle.figures, METRICS=bundle.display_metrics(),
                  STATISTICS=bundle.statistics, SIGNATURE=bundle.signature)
    check = inspect_template(template, values)
    if check["unknown"] or check["missing"]:
        raise ValueError(tr("模板预检：未知 {unknown}，缺值 {missing}", unknown=check["unknown"], missing=check["missing"]))
    if output.resolve() == template.resolve():
        raise ValueError(tr("输出文件不能覆盖源模板"))
    def finish(doc):
        from docx import Document
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=output.parent) as folder:
            tmp = Path(folder)/"report.docx"
            doc.save(str(tmp))
            if any("{{" in s or "{%" in s for s in texts(tmp)):
                raise ValueError(tr("模板仍含未替换字段"))
            final = Document(tmp)
            status_txt = tr("已签署", lang=lang) if bundle.signature.get("status") == "SIGNED" else tr("草稿 · 待签署", lang=lang)
            for section in final.sections:
                section.footer.add_paragraph(status_txt + " · " +
                    tr("责任签核人：{doctor}", doctor=bundle.signature.get("doctor") or tr("待签核", lang=lang), lang=lang))
            with atomic_output(output) as stream:
                final.save(stream)
        return output
    try:
        from docxtpl import DocxTemplate
    except ImportError:
        from .text_fields import render_fields
        return finish(render_fields(template, values))
    doc = DocxTemplate(str(template))
    from docxtpl import InlineImage
    from docx.shared import Inches
    values["ERP_IMAGES"] = [InlineImage(doc, str(fig["path"]), width=Inches(6.0))
                            for fig in bundle.figures if Path(fig.get("path", "")).is_file()]
    values["METRICS"] = bundle.display_metrics()
    values["STATISTICS"] = bundle.statistics
    values["SIGNATURE"] = bundle.signature
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment
    doc.render(values, jinja_env=SandboxedEnvironment(undefined=StrictUndefined), autoescape=True)
    return finish(doc)
