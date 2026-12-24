# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest configuration.

The interface source language is Chinese, and a good number of assertions check
Chinese text. Pin the language for the whole session so the suite behaves the
same on a developer machine, an English CI image, and a Japanese desktop; the
i18n tests that need another language opt out explicitly.
"""
import pytest

from eeg_harness.config import prepare_mne_config

# Some test modules import MNE directly during collection, before either application entry point.
prepare_mne_config()


@pytest.fixture(autouse=True)
def pin_interface_language(monkeypatch):
    monkeypatch.setenv("EEG_HARNESS_LANG", "zh-CN")
