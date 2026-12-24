# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Resolve the four configuration layers used by every later module.

The resolver deliberately returns an ordinary JSON object.  GUI, batch jobs and
the future harness can therefore consume the same frozen representation without
importing Qt or sharing mutable configuration objects.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ..core.objects import canonical_json, sha256_bytes
from ..i18n import tr


def load_json(path: str | Path | None, default: dict | None = None) -> dict:
    if not path:
        return copy.deepcopy(default or {})
    p = Path(path)
    if not p.exists():
        return copy.deepcopy(default or {})
    value = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(tr("配置文件必须是 JSON 对象：{path}", path=p))
    return value


def load_erp_components(path: str | Path | None = None) -> dict:
    """Load the shipped ERP component knowledge base."""
    if path is None:
        path = Path(__file__).parent / "presets" / "erp_components.json"
    value = load_json(path)
    for name, spec in value.items():
        if not isinstance(spec, dict) or spec.get("polarity") not in {"pos", "neg"}:
            raise ValueError(tr("ERP 成分 {name} 缺少显式 polarity pos/neg", name=name))
    return value


def load_paradigms(path=None):
    """Validate the five declarations before a template can be offered for routing."""
    templates = load_json(path or Path(__file__).parent / "presets/paradigms_v1.json")
    for key,t in templates.items():
        try:
            pre,epoch,proc,features,stats = (t[k] for k in ("prerequisites","epoching","processing","features","statistics"))
            valid = (
                len(t)==5 and pre["objects"] and set(pre["objects"]) <= {"raw","epochs"}
                and pre["mode"] in {"task","resting"} and pre["min_eeg"]>=1
                and isinstance(pre["required_channels"],list) and pre["montage"]
                and 0 < proc["filter"]["l_freq"] < proc["filter"]["h_freq"]
                and {"review_intake","review_epochs"} <= set(proc["gates"])
                and features and set(features) <= {"erp","mi","spectral","connectivity"}
                and stats["outputs"] and stats["whitelist"] and set(stats["whitelist"]) <= {"paired","lmm"}
            )
            if pre["mode"]=="task":
                valid = valid and epoch["event_map"] and epoch["tmin"] < epoch["tmax"]
            else:
                valid = valid and epoch["win_len_s"]>0 and 0 <= epoch["overlap"] < 1
        except (KeyError,TypeError) as exc:
            raise ValueError(tr("范式模板结构错误：{key}", key=key)) from exc
        if not valid: raise ValueError(tr("范式模板声明无效：{key}", key=key))
    if not templates: raise ValueError(tr("没有范式模板"))
    return templates


def _merge(base: dict[str, Any], patch: dict[str, Any], source: str,
           provenance: dict[str, str], prefix: str = "") -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (patch or {}).items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out[key] = _merge(out.get(key) if isinstance(out.get(key), dict) else {},
                              value, source, provenance, path)
        else:
            out[key] = copy.deepcopy(value)
            provenance[path] = source
    return out


def resolve_config(system_default: dict | None = None,
                   paradigm_preset: dict | None = None,
                   institution_batch: dict | None = None,
                   run_override: dict | None = None,
                   *, layer_names: tuple[str, str, str, str] =
                   ("system_default", "paradigm_preset", "institution_batch", "run_override"),
                   profile_id: str = "default") -> dict:
    """Merge four layers from low to high precedence and record each leaf's source."""
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for name, layer in zip(layer_names,
                           (system_default, paradigm_preset, institution_batch, run_override)):
        values = _merge(values, layer or {}, name, provenance)
    result = dict(values)
    result["profile_id"] = profile_id
    result["provenance"] = provenance
    result["layers"] = list(layer_names)
    result["config_hash"] = sha256_bytes(canonical_json(result).encode("utf-8"))
    return result


def save_effective_config(path: str | Path, config: dict) -> dict:
    """Write a stable, human-readable frozen configuration and return it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return config
