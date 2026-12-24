# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Deterministic schema clustering for batch intake."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .profiler import profile_file


@dataclass
class SchemaCluster:
    cluster_id: str
    fingerprint: str
    members: list[str] = field(default_factory=list)
    profiles: list[dict[str, Any]] = field(default_factory=list)
    candidate_rule: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"cluster_id": self.cluster_id, "fingerprint": self.fingerprint,
                "members": self.members, "profiles": self.profiles,
                "candidate_rule": self.candidate_rule}


def cluster_profiles(profiles: Iterable[dict[str, Any]]) -> list[SchemaCluster]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for profile in profiles:
        groups.setdefault(profile.get("schema_fingerprint", "SCH-unknown"), []).append(profile)
    result = []
    for fingerprint in sorted(groups):
        items = groups[fingerprint]
        cluster_id = "CL-" + hashlib.sha256(fingerprint.encode()).hexdigest()[:12]
        result.append(SchemaCluster(
            cluster_id=cluster_id, fingerprint=fingerprint,
            members=[str(item.get("path", "")) for item in items], profiles=items,
            candidate_rule=items[0].get("suggested_rule", {}) if items else {},
        ))
    return result


def cluster_sources(paths: Iterable[str | Path], *, sample_seconds: float = 10.0) -> list[SchemaCluster]:
    return cluster_profiles(profile_file(path, sample_seconds=sample_seconds) for path in paths)
