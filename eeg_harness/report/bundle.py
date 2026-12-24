# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.objects import canonical_json, sha256_bytes
from ..i18n import N_, tr
from .profile import ReportProfile


def figure_provenance(store, job_id, artifact_id, member):
    reviews = {review.gate: review.review_id for review in store.load_reviews(job_id)
               if review.gate != "report_final" and review.decided_by == "user"
               and review.decision in {"accept", "modify", "reject"}}
    return {"job_id": job_id, "artifact_id": artifact_id, "member": member, "reviews": reviews}


@dataclass
class ReportBundle:
    """Pure JSON report content assembled from already-computed local artifacts."""
    report_id: str
    job_id: str
    profile: dict[str, Any]
    identity: dict[str, Any] = field(default_factory=dict)
    test: dict[str, Any] = field(default_factory=dict)
    figures: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    statistics: list[dict[str, Any]] = field(default_factory=list)
    conclusion: dict[str, Any] = field(default_factory=dict)
    signature: dict[str, Any] = field(default_factory=lambda: {"status": "DRAFT", "doctor": "", "date": ""})
    trace: dict[str, Any] = field(default_factory=dict)
    bundle_hash: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "ReportBundle":
        item = cls(**copy.deepcopy(data))
        item.validate()
        return item

    def validate(self) -> None:
        if not self.report_id or not self.job_id:
            raise ValueError(tr("报告必须包含 report_id 和 job_id"))
        ReportProfile.from_dict(self.profile)
        if self.signature.get("status") not in {"DRAFT", "SIGNED"}:
            raise ValueError(tr("报告签发状态必须是 DRAFT 或 SIGNED"))
        for fig in self.figures:
            if not isinstance(fig, dict) or not fig.get("path"):
                raise ValueError(tr("报告图表必须包含 path"))

    def freeze(self) -> None:
        self.validate()
        body = self.to_dict(include_hash=False)
        self.bundle_hash = sha256_bytes(canonical_json(body).encode("utf-8"))

    def to_dict(self, include_hash: bool = True) -> dict:
        value = {
            "report_id": self.report_id, "job_id": self.job_id, "profile": self.profile,
            "identity": self.identity, "test": self.test, "figures": self.figures,
            "metrics": self.metrics, "statistics": self.statistics,
            "conclusion": self.conclusion, "signature": self.signature, "trace": self.trace,
        }
        if include_hash:
            value["bundle_hash"] = self.bundle_hash
        return value

    def save(self, path: str | Path) -> None:
        if not self.bundle_hash:
            self.freeze()
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def display_metrics(self) -> list[dict[str, Any]]:
        """Apply ReportProfile metric switches without changing source artifacts."""
        enabled = self.profile.get("metrics") or {}
        rows = []
        for source in self.metrics:
            row = dict(source)
            if not enabled.get("mean", True):
                row.pop("mean_uv", None)
                row.pop("mean", None)
            if not enabled.get("peak", True):
                row.pop("peak_uv", None)
                row.pop("peak", None)
            if not enabled.get("latency", True):
                row.pop("peak_latency_ms", None)
                row.pop("latency_ms", None)
            if not enabled.get("duration", False):
                row.pop("duration", None)
                row.pop("duration_ms", None)
            rows.append(row)
        return rows

    def compact_identity(self, lang: str) -> dict[str, Any]:
        labels = {"subject_id": N_("受试者编号"), "group": N_("组别"), "session_id": N_("访视编号"),
                  "record_name": N_("记录名称"), "patient_id": N_("登记编号") if self.identity.get("subject_id") else N_("受试者编号"),
                  "patient_name": N_("姓名"), "gender": N_("性别"), "age": N_("年龄")}
        return {tr(label, lang=lang): self.identity[key]  # i18n: dynamic
                for key, label in labels.items() if self.identity.get(key) not in (None, "")}

    def conclusion_text(self, lang: str) -> str:
        text = str(self.conclusion.get("text", ""))
        if text == "本报告为草稿，需人工复核内容、选材与导出范围。":
            text = tr("本报告为草稿，需人工复核内容、选材与导出范围。", lang=lang)
        counts = self.conclusion.get("observed_counts") or {}
        if counts:
            summary = " · ".join(f"{condition}: {n}" for condition, n in counts.items())
            text = "\n".join(filter(None, (text, tr("各条件保留试次：{counts}", counts=summary, lang=lang))))
        return text

    def compact_protocol(self, lang: str) -> dict[str, Any]:
        fields = {}
        applied_filter = self.test.get("filter") or {}
        low, high = applied_filter.get("l_freq"), applied_filter.get("h_freq")
        if low is not None or high is not None:
            fields[tr("带通滤波", lang=lang)] = f"{low if low is not None else '—'}–{high if high is not None else '—'} Hz"
        reference = self.test.get("reference")
        labels = {"average": N_("全脑平均参考"), "linked_mastoids": N_("双侧乳突参考"),
                  "mastoids": N_("双侧乳突参考"), "none": N_("不重参考")}
        if isinstance(reference, str) and reference in labels:
            fields[tr("重参考", lang=lang)] = tr(labels[reference], lang=lang)  # i18n: dynamic
        return fields

    def compact_metrics(self) -> list[dict[str, Any]]:
        fields = {"condition", "component", "channel", "channels", "mean_uv", "peak_uv", "peak_latency_ms", "n_trials"}
        rows = self.display_metrics()
        components = [{k: v for k, v in row.items() if k in fields}
                      for row in rows if row.get("component")]
        if components:
            return components

        windows = self.test.get("metric_windows") or {}
        measurements = []
        for row in rows:
            if not row.get("window") or not row.get("channel") or row.get("mean_uv") is None:
                continue
            window = row["window"]
            if window in windows:
                start, end = windows[window]
                window = f"{window} ({start * 1000:g}–{end * 1000:g} ms)"
            measurements.append({
                "condition": row.get("condition", ""), "channel": row["channel"],
                "window": window, "n_trials": row.get("n_trials", ""), "mean_uv": row["mean_uv"],
            })
        return measurements

    @classmethod
    def load(cls, path: str | Path) -> "ReportBundle":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
