# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Compatibility exports for scripts that use the original light desktop theme.

The live desktop uses AppearanceManager and appearance_theme.stylesheet instead.
"""
from .appearance_theme import AppearanceConfig, resolve, stylesheet

_config = AppearanceConfig(mode="light")
_tokens = resolve(_config)
globals().update({key: value for key, value in _tokens.items() if key != "MODE"})
QSS = stylesheet(_tokens, _config, "Microsoft YaHei")
