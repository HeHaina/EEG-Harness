# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Headless readers for heterogeneous EEG/PSG sources."""

from .registry import detect_format, inspect_source, open_source, read_raw
from .tile import get_waveform_tile

__all__ = ["detect_format", "inspect_source", "open_source", "read_raw", "get_waveform_tile"]
