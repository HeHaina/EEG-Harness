# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read bundled metadata. Discovery does not import or execute extensions."""

from importlib import import_module

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..i18n import tr


def plugin_manifests():
    manifests = []
    for path in sorted(Path(__file__).parent.glob("*/plugin.json")):
        manifest = json.loads(path.read_bytes())
        missing = []
        for dependency in manifest.get("requires_python", ()):
            try:
                version(dependency)
            except PackageNotFoundError:
                missing.append(dependency)
        manifest["status"] = (
            tr("缺依赖：{deps}", deps=", ".join(missing))
            if missing
            else tr("依赖已安装")
        )
        manifests.append(manifest)
    return manifests


# Only explicitly registered bundled adapters can be loaded by the host.
_ENTRY_POINTS = {
    ("wavelet_rls", "preprocess"): (".wavelet_rls", "clean"),
    ("truly_topomap", "visualization"): (".truly_topomap", "render"),
    ("rule_based", "detector"): ("..pipeline.strategies", "RuleBasedDetector"),
}


def load_plugin(name, capability, *, disabled=()):
    if name in disabled or (name, capability) not in _ENTRY_POINTS:
        raise ValueError(tr("插件不可用于当前操作：{name}", name=name))
    module, symbol = _ENTRY_POINTS[name, capability]
    return getattr(import_module(module, __name__), symbol)
