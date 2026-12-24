# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Reusable, explicit intake rules with incompatible-record reporting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class IntakeRule:
    cluster_id: str
    rename: dict[str, str] = field(default_factory=dict)
    drop: list[str] = field(default_factory=list)
    event_source: str = "annotations"
    event_map: dict[str, list[str]] = field(default_factory=dict)
    mode: str = "task"

    def validate(self, profile: dict[str, Any]) -> list[str]:
        errors = []
        channels = {row["name"]: row for row in profile.get("channels", [])}
        if any(name not in channels for name in self.rename):
            errors.append("rename 引用了不存在的通道")
        if any(name not in channels for name in self.drop):
            errors.append("drop 引用了不存在的通道")
        names = [self.rename.get(name, name) for name in channels if name not in self.drop]
        if len({name.casefold() for name in names}) != len(names):
            errors.append("标准化后通道名称冲突")
        if self.event_source not in profile.get("event_sources", {}) and self.mode == "task":
            errors.append(f"事件源不存在：{self.event_source}")
        if not any(row.get("kind") == "eeg" and row["name"] not in self.drop for row in profile.get("channels", [])):
            errors.append("规则会删除全部 EEG 通道")
        return errors

    def apply(self, profile: dict[str, Any]) -> dict[str, Any]:
        errors = self.validate(profile)
        result = {"path": profile.get("path", ""), "cluster_id": self.cluster_id,
                  "status": "incompatible" if errors else "accepted",
                  "errors": errors, "rule": self.to_dict()}
        if not errors:
            result["normalized_channels"] = [self.rename.get(row["name"], row["name"])
                                              for row in profile.get("channels", []) if row["name"] not in self.drop]
        return result

    def to_dict(self) -> dict:
        return {"cluster_id": self.cluster_id, "rename": self.rename, "drop": self.drop,
                "event_source": self.event_source, "event_map": self.event_map, "mode": self.mode}


def apply_rule(rule: IntakeRule, profiles: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [rule.apply(profile) for profile in profiles]
    return {"cluster_id": rule.cluster_id, "accepted": [row for row in rows if row["status"] == "accepted"],
            "incompatible": [row for row in rows if row["status"] == "incompatible"],
            "total": len(rows)}
