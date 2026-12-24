# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""EEG-harness 的五个核心对象。

设计约束（来自架构讨论）：
  1. 所有界面都只是这五个对象的不同查看方式；
  2. 对象落盘为 JSON，append-only 事件单独走 jsonl；
  3. 任何一个 artifact 都必须能沿 trace 倒推回输入、配置、算法版本与人工决定。
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..i18n import tr


# ---------------------------------------------------------------- helpers

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def object_hash(obj: Any) -> str:
    """对象级指纹：用于 config_hash / spec_hash / plan_hash。"""
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------- 1. plan

@dataclass
class PlanStep:
    """一个可执行步骤。gate 非空表示该步骤执行完必须等待人工复核。"""
    id: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    gate: str | None = None
    depends_on: list[str] = field(default_factory=list)
    optional: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Plan:
    """plan.json —— agent 对自然语言请求的结构化理解。"""
    job_id: str
    raw_request: str
    intent: str
    source: str = "nl"              # nl | manual | api
    input_root: str = ""
    profile_id: str = "default"
    steps: list[PlanStep] = field(default_factory=list)
    requires_review: list[str] = field(default_factory=list)
    parsed: dict[str, Any] = field(default_factory=dict)   # INTERPRETED AS 那几个 chip
    created_at: str = field(default_factory=now_iso)
    plan_hash: str = ""

    def __post_init__(self) -> None:
        if not self.plan_hash:
            self.plan_hash = object_hash(self.to_dict())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        d = dict(d)
        d["steps"] = [PlanStep(**s) for s in d.get("steps", [])]
        return cls(**d)

    @property
    def gates(self) -> list[str]:
        return [s.gate for s in self.steps if s.gate]


# ---------------------------------------------------------------- 2. analysis spec

@dataclass
class AnalysisSpec:
    """analysis_spec.json —— 研究设计、模型、比较与校正的可执行定义。

    冻结后不可静默修改：任何改动都会生成新版本，旧版本保留在 job 目录。
    """
    spec_id: str
    version: int = 1
    dv: str = "value"                       # 因变量列名（long format）
    between: list[str] = field(default_factory=lambda: ["group"])
    within: list[str] = field(default_factory=lambda: ["side", "channel", "window"])
    subject: str = "sid"
    model: str = "mixed_anova"              # mixed_anova | rm_anova | ttest
    correction: str = "gg"                  # gg | none
    fdr_family: str = "bh"
    alpha: float = 0.05
    simple_effects: bool = True
    effect_size: str = "cohens_d"
    ci_method: str = "bootstrap"
    ci_n: int = 5000
    primary_endpoint: str = ""
    prespecified: list[str] = field(default_factory=list)
    exploratory: list[str] = field(default_factory=list)
    # 个体水平关联（centred Pearson + LOO + bootstrap）与校正模型（HC3）
    subject_table: str = ""                       # 被试级宽表路径（可选；留空则从 long 指标表透视）
    correlations: list[dict] = field(default_factory=list)   # [{"x": "col", "y": "col"}]
    additive: list[dict] = field(default_factory=list)       # [{"dv": "col", "covariates": ["sex"]}]
    review_gates: list[str] = field(default_factory=lambda: ["stats_decisions"])
    frozen_at: str | None = None
    frozen_by: str | None = None
    spec_hash: str = ""

    def __post_init__(self) -> None:
        if not self.spec_hash:
            self._rehash()

    def _rehash(self) -> None:
        body = {k: v for k, v in asdict(self).items() if k != "spec_hash"}
        self.spec_hash = sha256_bytes(canonical_json(body).encode("utf-8"))

    def touch(self) -> None:
        self.version += 1
        self._rehash()

    def freeze(self, who: str = "user") -> None:
        self.frozen_at = now_iso()
        self.frozen_by = who
        self._rehash()

    @property
    def is_frozen(self) -> bool:
        return bool(self.frozen_at)

    def validate(self) -> list[str]:
        errs = []
        if not self.dv:
            errs.append("dv 不能为空")
        if self.model not in {"mixed_anova", "rm_anova"}:
            errs.append(f"未知模型：{self.model}")
        if self.model == "mixed_anova" and not self.between:
            errs.append("mixed_anova 需要至少一个组间因素")
        if self.model == "rm_anova" and not self.within:
            errs.append("rm_anova 需要至少一个被试内因素")
        if self.correction not in {"gg", "none"}:
            errs.append(f"未知校正：{self.correction}")
        if self.fdr_family not in {"bh", "none"}:
            errs.append(f"未知校正家族：{self.fdr_family}")
        if self.ci_n < 100:
            errs.append("bootstrap 次数过少")
        for i, c in enumerate(self.correlations):
            if not isinstance(c, dict) or not c.get("x") or not c.get("y"):
                errs.append(f"correlations[{i}] 需要 x 与 y")
        for i, a in enumerate(self.additive):
            if not isinstance(a, dict) or not a.get("dv"):
                errs.append(f"additive[{i}] 需要 dv")
        return errs

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisSpec":
        return cls(**d)


# ---------------------------------------------------------------- 3. review decision

@dataclass
class ReviewDecision:
    """review_decision.json —— agent 建议、人做决定、系统留痕。"""
    review_id: str
    job_id: str
    gate: str
    subject: str = ""
    proposed_by: str = "agent"
    proposal: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    decision: str = "pending"           # pending | accept | reject | modify
    decided_by: str | None = None
    decided_at: str | None = None
    applied: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def decide(self, decision: str, decided_by: str, note: str = "", applied: dict | None = None) -> None:
        if decision not in {"accept", "reject", "modify"}:
            raise ValueError(tr("非法复核结果：{decision}", decision=decision))
        if self.decision != "pending":
            # 同一决定只生效一次；被拒/已决闸门须显式 reopen（E09）
            raise ValueError(tr("闸门 {gate} 已复核（{decision}），不能重复决定；请重开闸门生成新提案", gate=self.gate, decision=self.decision))
        self.decision = decision
        self.decided_by = decided_by
        self.decided_at = now_iso()
        self.note = note
        if applied is not None:
            self.applied = applied

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ReviewDecision":
        return cls(**d)


# ---------------------------------------------------------------- 4. artifact manifest

@dataclass
class Artifact:
    """一个产物。parents 记录它是从哪些 artifact 派生出来的。"""
    artifact_id: str
    kind: str                       # raw | epochs | evoked | figure | table | report | metrics
    path: str                       # job 目录相对路径
    sha256: str = ""
    step: str = ""
    parents: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Artifact":
        return cls(**d)


@dataclass
class Trace:
    """追溯链：一张图为什么长这样，全部依据在这里。"""
    input_hash: str = ""
    config_hash: str = ""
    spec_hash: str = ""
    plan_hash: str = ""
    algorithm_version: str = "0.1.0"
    removed_components: list[int] = field(default_factory=list)
    flagged_channels: list[str] = field(default_factory=list)
    rejected_epochs: int = 0
    warnings: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)   # review_id 列表

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        return cls(**d)


@dataclass
class ArtifactManifest:
    """artifacts.json —— 结果与追溯页面的唯一数据源。"""
    job_id: str
    artifacts: list[Artifact] = field(default_factory=list)
    trace: Trace = field(default_factory=Trace)

    def add(self, artifact: Artifact) -> Artifact:
        self.artifacts.append(artifact)
        return artifact

    def by_kind(self, kind: str) -> list[Artifact]:
        return [a for a in self.artifacts if a.kind == kind]

    def get(self, artifact_id: str) -> Artifact | None:
        return next((a for a in self.artifacts if a.artifact_id == artifact_id), None)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "trace": self.trace.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ArtifactManifest":
        return cls(
            job_id=d["job_id"],
            artifacts=[Artifact.from_dict(a) for a in d.get("artifacts", [])],
            trace=Trace.from_dict(d.get("trace", {})),
        )


# ---------------------------------------------------------------- 5. event log

@dataclass
class Event:
    """event_log.jsonl 的一行。append-only，不修改历史。"""
    ts: str
    job_id: str
    actor: str          # system | agent | user | pipeline
    action: str         # plan.created | step.started | gate.awaiting | review.accepted | ...
    target: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- config profile

@dataclass
class Profile:
    """一组可复用的处理参数。EffectiveConfig = profile + 覆盖 + 版本。"""
    profile_id: str
    values: dict[str, Any]
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_PROFILES: dict[str, Profile] = {
    "erp_default": Profile(
        profile_id="erp_default",
        description="常规 ERP：0.1–30 Hz、平均参考、ICA、-200~800 ms",
        values={
            "filter": {"l_freq": 0.1, "h_freq": 30.0},
            "reference": "average",
            "resample": 250,
            "ica": {"n_components": 15, "method": "fastica", "eog_threshold": 0.60},
            "epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
            "event_id": {"Target": 1, "NonTarget": 2},
        },
    ),
    "p300_default": Profile(
        profile_id="p300_default",
        description="P300 标准：0.1–20 Hz、-200~800 ms、200–500 ms 主窗",
        values={
            "filter": {"l_freq": 0.1, "h_freq": 20.0},
            "reference": "average",
            "resample": 250,
            "ica": {"n_components": 15, "method": "fastica", "eog_threshold": 0.60},
            "epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
            "event_id": {"Target": 1, "NonTarget": 2},
        },
    ),
}
