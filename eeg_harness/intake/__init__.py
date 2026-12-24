# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Batch intake profiling, schema clustering, and reusable rules."""

from .profiler import profile_file, profile_source, normalize_channel_name
from .cluster import SchemaCluster, cluster_profiles, cluster_sources
from .rules import IntakeRule, apply_rule

__all__ = ["profile_file", "profile_source", "normalize_channel_name",
           "SchemaCluster", "cluster_profiles", "cluster_sources", "IntakeRule", "apply_rule"]
