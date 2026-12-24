# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local PHI isolation vault using a random key and HMAC pseudonyms."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any

from .store import atomic_write_json
from ..i18n import tr


class Vault:
    """Keep real identifiers local while exposing stable pseudo IDs downstream."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.key_path = self.root / "vault.key"
        self.map_path = self.root / "vault.json"
        if self.key_path.exists():
            self._key = self.key_path.read_bytes()
        else:
            self._key = secrets.token_bytes(32)
            self.key_path.write_bytes(self._key)
            try:
                os.chmod(self.key_path, 0o600)
            except OSError:
                pass

    def _load(self) -> dict[str, dict[str, str]]:
        if not self.map_path.exists():
            return {}
        try:
            value = json.loads(self.map_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            raise ValueError(tr("Vault 映射文件损坏：{path}", path=self.map_path))

    def _save(self, value: dict) -> None:
        atomic_write_json(self.map_path, value, chmod=0o600)

    def pseudonym(self, patient_id: str, *, namespace: str = "subject") -> str:
        value = str(patient_id).strip()
        if not value:
            raise ValueError(tr("patient_id 不能为空"))
        digest = hmac.new(self._key, f"{namespace}\0{value}".encode("utf-8"), hashlib.sha256).hexdigest()[:12]
        pseudo = f"SUB-{digest.upper()}"
        mapping = self._load()
        bucket = mapping.setdefault(namespace, {})
        bucket.setdefault(pseudo, value)
        self._save(mapping)
        return pseudo

    def resolve(self, pseudo_id: str, *, namespace: str = "subject") -> str:
        value = self._load().get(namespace, {}).get(str(pseudo_id))
        if value is None:
            raise KeyError(tr("Vault 中不存在假名：{pseudo_id}", pseudo_id=pseudo_id))
        return value

    def has(self, pseudo_id: str, *, namespace: str = "subject") -> bool:
        return str(pseudo_id) in self._load().get(namespace, {})

    def pseudonymize_identity(self, identity: dict[str, Any]) -> dict[str, Any]:
        result = dict(identity or {})
        real = result.get("patient_id") or result.get("subject_id") or result.get("hospital_id")
        if real:
            pseudo = self.pseudonym(str(real))
            result["pseudo_id"] = pseudo
            result["subject_id"] = pseudo
            result.pop("patient_id", None)
            result.pop("hospital_id", None)
        # Names never enter the computational bundle; they remain vault-only.
        result.pop("patient_name", None)
        result.pop("name", None)
        return result

    @property
    def key_fingerprint(self) -> str:
        return hashlib.sha256(self._key).hexdigest()[:16]
