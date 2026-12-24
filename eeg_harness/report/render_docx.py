# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .bundle import ReportBundle
from ..i18n import N_, report_lang, tr


def _set_page(section, layout: dict) -> None:
    from docx.shared import Cm
    section.top_margin = Cm(float(layout.get("top_margin_cm", 2.54)))
    section.bottom_margin = Cm(float(layout.get("bottom_margin_cm", 2.54)))
    section.left_margin = Cm(float(layout.get("left_margin_cm", 3.18)))
    section.right_margin = Cm(float(layout.get("right_margin_cm", 3.18)))


def _add_table(doc, rows: list[dict], lang: str) -> None:
    if not rows:
        doc.add_paragraph(tr("无数据", lang=lang))
        return
    from docx.shared import Pt

    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    table = doc.add_table(rows=1, cols=len(keys))
    table.style = "Light Grid Accent 1"
    table.autofit = True
    compact_font = Pt(8.5 if len(keys) >= 6 else (9.0 if len(keys) >= 4 else 10.0))
    for cell, key in zip(table.rows[0].cells, keys):
        cell.text = str(key)
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.size = compact_font
    for row in rows:
        cells = table.add_row().cells
        for cell, key in zip(cells, keys):
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.6g}"
            cell.text = str(value)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = compact_font


def render_docx(bundle: ReportBundle, output: str | Path) -> Path:
    """Render the built-in report without any Qt dependency."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Inches, Pt
    from PIL import Image
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    bundle.validate()
    lang = report_lang(bundle.profile)
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    for section in doc.sections:
        layout = bundle.profile.get("layout", {})
        if layout.get("compact"):
            section.page_width, section.page_height = Cm(21), Cm(29.7)
            layout = {**layout, "left_margin_cm": 2., "right_margin_cm": 2., "top_margin_cm": 1.55, "bottom_margin_cm": 1.55}
        _set_page(section, layout)
        header = section.header
        row = header.add_table(1, 2, width=Inches(6.5)).rows[0]
        logo = bundle.profile.get("institution", {}).get("logo_path", "")
        if logo and Path(logo).is_file():
            try:
                row.cells[0].paragraphs[0].add_run().add_picture(logo, width=Inches(0.5))
            except Exception:
                row.cells[0].text = ""
        row.cells[1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        row.cells[1].paragraphs[0].add_run(str(bundle.profile.get("institution", {}).get("name", ""))).font.size = Pt(10)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        page_marker = "\ufff0"
        page_label = tr("第 {page} 页", page=page_marker, lang=lang)
        before_page, after_page = page_label.split(page_marker, 1)
        footer.add_run(before_page)
        field_begin = OxmlElement("w:fldChar"); field_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
        field_end = OxmlElement("w:fldChar"); field_end.set(qn("w:fldCharType"), "end")
        for element in (field_begin, instr, field_end):
            footer.add_run()._r.append(element)
        footer.add_run(after_page)
        status_label = tr("已签署", lang=lang) if bundle.signature.get("status") == "SIGNED" else tr("草稿 · 待签署", lang=lang)
        footer.add_run(" · " + status_label
                       + " · " + tr("责任签核人：{doctor}", doctor=bundle.signature.get("doctor") or tr("待签核", lang=lang), lang=lang))
        if bundle.profile.get("layout", {}).get("show_page_border", True):
            borders = OxmlElement("w:pgBorders"); borders.set(qn("w:offsetFrom"), "page")
            for name in ("top", "left", "bottom", "right"):
                border = OxmlElement(f"w:{name}"); border.set(qn("w:val"), "single"); border.set(qn("w:sz"), "4"); border.set(qn("w:space"), "24"); border.set(qn("w:color"), "000000"); borders.append(border)
            section._sectPr.append(borders)
    style = doc.styles["Normal"]; style.font.name = "Microsoft YaHei"; style.font.size = Pt(10.5)
    chapters = [chapter for chapter in bundle.profile.get("chapters", [])
                if chapter != "statistics" or bool(bundle.statistics)]
    labels = {"identity": N_("基本信息"), "test": N_("测试信息"), "figures": N_("分析图件"),
              "metrics": N_("波形参数"), "statistics": N_("统计结果"), "conclusion": N_("测试结果"),
              "signature": N_("医生签名和日期")}
    compact = bool(bundle.profile.get("layout", {}).get("compact"))
    display_metrics = bundle.compact_metrics() if compact else bundle.display_metrics()
    title = str(bundle.profile.get("institution", {}).get("title", "ERP 分析报告"))
    doc.add_heading(tr("ERP 分析报告", lang=lang) if title == "ERP 分析报告" else title, level=1)
    status_display = tr("已签署", lang=lang) if bundle.signature.get("status") == "SIGNED" else tr("草稿 · 待签署", lang=lang)
    doc.add_paragraph(tr("报告状态：{status}　生成时间：{timestamp}", status=status_display, timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"), lang=lang))
    for number, chapter in enumerate(chapters, 1):
        source = labels.get(chapter)
        label = tr(source, lang=lang) if source else chapter  # i18n: dynamic
        doc.add_heading(f"{number} {label}", level=2)
        if chapter == "identity":
            if compact:
                pairs = list(bundle.compact_identity(lang).items())
                if pairs:
                    table = doc.add_table(rows=0, cols=4)
                    for offset in range(0, len(pairs), 2):
                        for cell, value in zip(table.add_row().cells, [part for pair in pairs[offset:offset+2] for part in pair]):
                            cell.text = str(value)
            else:
                _add_table(doc, [bundle.identity] if bundle.identity else [], lang)
        elif chapter == "test":
            if compact:
                for label, value in bundle.compact_protocol(lang).items():
                    doc.add_paragraph(f"{label} · {value}")
                for note in bundle.test.get("review_notes", []):
                    doc.add_paragraph(str(note))
            else:
                _add_table(doc, [bundle.test] if bundle.test else [], lang)
        elif chapter == "figures":
            sec = doc.sections[-1]
            avail_w_in = max(3.0, (sec.page_width - sec.left_margin - sec.right_margin) / 914400.0) * 0.96
            for fig in bundle.figures:
                path = Path(fig.get("path", ""))
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                    with Image.open(path) as image:
                        width, height = image.size
                    ratio = width / max(1, height)
                    fit_w = min(avail_w_in, 6.2, 4.3 * ratio)
                    picture = doc.add_paragraph()
                    picture.paragraph_format.keep_with_next = True
                    picture.add_run().add_picture(str(path), width=Inches(fit_w))
                caption = str(fig.get("caption", "" if compact else path.name))
                provenance = fig.get("provenance", {})
                if caption and (not compact or Path(caption).suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}):
                    paragraph = doc.add_paragraph()
                    paragraph.add_run(caption).italic = True
                    paragraph.paragraph_format.keep_with_next = bool(provenance)
                if provenance:
                    doc.add_paragraph(tr("归属：{member} · 执行 {job} · 图件 {artifact} · 复核 {review}",
                                         member=provenance.get("member") or "—", job=provenance["job_id"],
                                         artifact=provenance["artifact_id"],
                                         review=", ".join(provenance.get("reviews", {}).values()) or "—", lang=lang))
        elif chapter == "metrics":
            _add_table(doc, display_metrics, lang)
            for row in display_metrics:
                if str(row.get("source", "")).lower().endswith(".json"):
                    for label, value in row.items():
                        if label != "source" and not isinstance(value, (dict, list)):
                            doc.add_paragraph(f"{label} · {value}")
        elif chapter == "statistics" and bundle.statistics:
            _add_table(doc, bundle.statistics[:8] if compact else bundle.statistics, lang)
        elif chapter == "conclusion":
            conclusion = bundle.conclusion_text(lang)
            for line in conclusion.splitlines() or [""]:
                doc.add_paragraph(line)
            if compact:
                doc.add_paragraph("________________________________________")
                doc.add_paragraph("________________________________________")
        elif chapter == "signature":
            signer = doc.add_paragraph(tr("医生：{doctor}　日期：{date}", doctor=bundle.signature.get("doctor", bundle.signature.get("doctor_name", "")), date=bundle.signature.get("date", ""), lang=lang))
            image = Path(bundle.signature.get("image_path") or "")
            if compact and image.is_file():
                signer.paragraph_format.keep_with_next = True
                with Image.open(image) as signature:
                    width, height = signature.size
                doc.add_picture(str(image), width=Inches(min(1.5, .8 * width / height)))
    if not compact and bundle.profile.get("output", {}).get("include_trace", True):
        # Keep the signed/trace section's stable document position when an
        # empty optional chapter (currently statistics) is hidden.
        trace_number = len(bundle.profile.get("chapters", [])) + 1
        doc.add_heading(f"{trace_number} " + tr("待确认事项", lang=lang), level=2)
        doc.add_paragraph(tr("报告 ID：{report}\n配置哈希：{config}\n内容哈希：{content}", report=bundle.report_id, config=bundle.profile.get("config_hash", ""), content=bundle.bundle_hash, lang=lang))
    doc.save(out)
    return out
