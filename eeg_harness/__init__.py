# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""eeg-harness：面向 EEG/ERP 研究的统计分析与人工复核 harness。"""

__version__ = "0.1.0"

from .core.objects import (  # noqa: F401
    AnalysisSpec,
    Artifact,
    ArtifactManifest,
    Event,
    Plan,
    PlanStep,
    Profile,
    ReviewDecision,
    Trace,
    DEFAULT_PROFILES,
)
from .core.store import JobState, JobStore  # noqa: F401
