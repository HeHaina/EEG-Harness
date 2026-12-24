# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.objects import canonical_json, sha256_bytes
from ..i18n import tr


DEFAULT_CHAPTERS = ["identity", "test", "figures", "metrics", "statistics", "conclusion", "signature"]


@dataclass
class ReportProfile:
    """A validated, serialisable report configuration.

    The profile only controls presentation and selection.  It never changes an
    upstream EEG analysis specification.
    """
    profile_id: str = "erp_default"
    institution: dict[str, Any] = field(default_factory=lambda: {"name": "", "logo_path": "", "title": "ERP 分析报告"})
    layout: dict[str, Any] = field(default_factory=dict)
    chapters: list[str] = field(default_factory=lambda: list(DEFAULT_CHAPTERS))
    components: list[str] = field(default_factory=list)
    metrics: dict[str, bool] = field(default_factory=lambda: {"mean": True, "peak": True, "latency": True, "duration": False})
    output: dict[str, Any] = field(default_factory=lambda: {"filename": "{patient_id}_{record_name}.docx", "include_trace": True})
    template_path: str = ""
    provenance: dict[str, str] = field(default_factory=dict)
    layers: list[str] = field(default_factory=list)
    config_hash: str = ""
    report_lang: str = ""

    @classmethod
    def from_dict(cls, values: dict | None) -> "ReportProfile":
        values = copy.deepcopy(values or {})
        known = {"profile_id", "institution", "layout", "chapters", "components", "metrics", "output", "template_path", "provenance", "layers", "config_hash", "report_lang"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(tr("报告配置存在未知字段：{fields}", fields=", ".join(sorted(unknown))))
        profile = cls(**values)
        profile.validate()
        profile.freeze()
        return profile

    @classmethod
    def from_file(cls, path: str | Path) -> "ReportProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        if self.report_lang not in {"", "zh-CN", "en"}:
            raise ValueError(tr("报告语言必须是跟随界面、简体中文或英文"))
        if not self.profile_id.strip():
            raise ValueError(tr("报告 profile_id 不能为空"))
        if not self.chapters or len(set(self.chapters)) != len(self.chapters):
            raise ValueError(tr("报告章节必须非空且不能重复"))
        unknown = set(self.chapters) - set(DEFAULT_CHAPTERS)
        if unknown:
            raise ValueError(tr("未知报告章节：{chapters}", chapters=", ".join(sorted(unknown))))
        if not isinstance(self.components, list) or any(not isinstance(c, str) or not c.strip() for c in self.components):
            raise ValueError(tr("components 必须是成分名称数组"))
        if not isinstance(self.metrics, dict):
            raise ValueError(tr("metrics 必须是对象"))
        if not any(bool(v) for v in self.metrics.values()):
            raise ValueError(tr("至少选择一个报告指标"))
        if self.template_path and not Path(self.template_path).is_file():
            raise ValueError(tr("报告模板不存在：{path}", path=self.template_path))

    def freeze(self) -> None:
        body = self.to_dict(include_hash=False)
        self.config_hash = sha256_bytes(canonical_json(body).encode("utf-8"))

    def to_dict(self, include_hash: bool = True) -> dict:
        value = {
            "profile_id": self.profile_id,
            "institution": self.institution,
            "layout": self.layout,
            "chapters": self.chapters,
            "components": self.components,
            "metrics": self.metrics,
            "output": self.output,
            "template_path": self.template_path,
            "provenance": self.provenance,
            "layers": self.layers,
        }
        if self.report_lang:
            value["report_lang"] = self.report_lang
        if include_hash:
            value["config_hash"] = self.config_hash
        return value
