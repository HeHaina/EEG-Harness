# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import html
from pathlib import Path

from .bundle import ReportBundle
from ..i18n import N_, report_lang, tr


def _table(rows: list[dict], lang: str) -> str:
    if not rows:
        return "<p>" + tr("无数据", lang=lang) + "</p>"
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    head = "".join(f"<th>{html.escape(str(k))}</th>" for k in keys)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(k, '')))}</td>" for k in keys) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(bundle: ReportBundle, output: str | Path | None = None) -> str:
    p = bundle.profile
    lang = report_lang(p)
    title = p.get("institution", {}).get("title", "ERP 分析报告")
    if title == "ERP 分析报告":
        title = tr("ERP 分析报告", lang=lang)
    parts = ["<!doctype html><html><head><meta charset='utf-8'><style>body{font-family:'Microsoft YaHei',sans-serif;margin:24px auto;max-width:740px;color:#202938;line-height:1.5;overflow-wrap:anywhere}h1{border-bottom:1px solid #ccd3df;padding-bottom:10px}h2{margin-top:24px;color:#263b63}table{border-collapse:collapse;width:100%;table-layout:fixed;margin:8px 0 20px}th,td{border:1px solid #cbd5e1;padding:6px;text-align:left;font-size:12.5px;word-break:break-word}th{background:#eef3f8}figure{margin:12px 0 18px}img{max-width:100%;height:auto;display:block;margin:6px 0}figcaption{font-style:italic;font-size:12.5px;color:#334155}p.prov{font-size:11.5px;color:#64748b;margin:2px 0 10px}small{color:#687386}</style></head><body>"]
    parts.append(f"<h1>{html.escape(title)}</h1>")
    status_code = bundle.signature.get("status", "DRAFT")
    status_label = tr("已签署", lang=lang) if status_code == "SIGNED" else tr("草稿 · 待签署", lang=lang)
    doctor = html.escape(str(bundle.signature.get("doctor") or tr("待签核", lang=lang)))
    parts.append(f"<p>{html.escape(status_label)} · " + tr("责任签核人：{doctor}", doctor=doctor, lang=lang) + "</p>")
    compact = bool(p.get("layout", {}).get("compact"))
    sections = [chapter for chapter in p.get("chapters", [])
                if chapter != "statistics" or bool(bundle.statistics)]
    labels = {"identity": N_("基本信息"), "test": N_("测试信息"), "figures": N_("分析图件"),
              "metrics": N_("波形参数"), "statistics": N_("统计结果"), "conclusion": N_("测试结果"),
              "signature": N_("医生签名和日期")}
    for number, chapter in enumerate(sections, 1):
        source = labels.get(chapter)
        label = tr(source, lang=lang) if source else chapter  # i18n: dynamic
        parts.append(f"<h2>{number} {html.escape(label)}</h2>")
        if chapter == "identity":
            identity = bundle.compact_identity(lang) if compact else bundle.identity
            parts.append(_table([identity] if identity else [], lang))
        elif chapter == "test":
            test = bundle.test
            if compact:
                test = bundle.compact_protocol(lang)
            if test or not compact:
                parts.append(_table([test] if test else [], lang))
            if compact:
                parts.extend("<p>" + html.escape(note) + "</p>" for note in bundle.test.get("review_notes", []))
        elif chapter == "figures":
            for fig in bundle.figures:
                raw_path = Path(str(fig.get("path", "")))
                path = html.escape(raw_path.resolve().as_uri() if raw_path.exists() else str(raw_path))
                caption = str(fig.get("caption") or raw_path.name)
                parts.append(f"<figure><img src='{path}' width='620'><figcaption>{html.escape(caption)}</figcaption></figure>")
                provenance = fig.get("provenance") or {}
                if provenance and provenance.get("job_id") and provenance.get("artifact_id"):
                    prov_txt = tr(
                        "归属：{member} · 执行 {job} · 图件 {artifact} · 复核 {review}",
                        member=provenance.get("member") or "—",
                        job=provenance["job_id"],
                        artifact=provenance["artifact_id"],
                        review=", ".join((provenance.get("reviews") or {}).values()) or "—",
                        lang=lang,
                    )
                    parts.append(f"<p class='prov'>{html.escape(prov_txt)}</p>")
        elif chapter == "metrics":
            metrics = bundle.compact_metrics() if compact else bundle.display_metrics()
            parts.append(_table(metrics, lang))
        elif chapter == "statistics" and bundle.statistics:
            parts.append(_table(bundle.statistics[:8] if compact else bundle.statistics, lang))
        elif chapter == "conclusion":
            conclusion = bundle.conclusion_text(lang)
            parts.append("<p>" + html.escape(conclusion).replace("\n", "<br>") + "</p>")
        elif chapter == "signature":
            sig = bundle.signature
            sig_state = tr("已签署", lang=lang) if sig.get("status") == "SIGNED" else tr("草稿 · 待签署", lang=lang)
            parts.append(f"<p>{html.escape(str(sig.get('doctor', sig.get('doctor_name', ''))))}　{html.escape(str(sig.get('date', '')))}</p><p>{tr('状态：{status}', status=html.escape(sig_state), lang=lang)}</p>")
            image = Path(sig.get("image_path") or "")
            if image.is_file() and image.suffix.lower() == ".png":
                parts.append(f"<p><img src='{html.escape(image.resolve().as_uri())}' width='110'></p>")
    if not compact and p.get("output", {}).get("include_trace", True):
        trace = tr("报告 ID：{report}　配置哈希：{config}　内容哈希：{content}", report=html.escape(bundle.report_id), config=html.escape(str(p.get("config_hash", ""))[:16]), content=html.escape(bundle.bundle_hash[:16]), lang=lang)
        parts.append("<hr><small>" + trace + "</small>")
    parts.append("</body></html>")
    text = "".join(parts)
    if output:
        out = Path(output); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text, encoding="utf-8")
    return text
