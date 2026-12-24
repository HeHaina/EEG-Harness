# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Layer 2 contract: scalar MT rows and an axis-labelled, content-addressed tensor.

Plugins operate on one recording; StudyStore pins the source epochs and links
the combined MT to its specification and per-record tensor receipts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import numpy as np

from ..core.objects import canonical_json, object_hash, sha256_file

MT_COLUMNS = ("record_id", "subject_id", "condition", "roi", "method",
              "window_name", "band", "unit", "value", "flags")


@dataclass(frozen=True)
class FeatureSpec:
    kind: str
    parameters: dict
    version: str = "1"

    def __post_init__(self):
        if not self.kind or not self.version or not isinstance(self.parameters, dict):
            raise ValueError("FeatureSpec requires a kind, version and parameters")
        json.dumps(self.parameters, allow_nan=False)


@dataclass
class TensorArtifact:
    values: np.ndarray
    # Ordered list: dimension order must survive canonical JSON key sorting.
    axes: list[dict]
    unit: str

    def normalized(self):
        source = np.asarray(self.values)
        if source.dtype.kind not in "iuf":
            raise ValueError("Tensor must contain real numbers")
        values = np.ascontiguousarray(source, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("Tensor contains nonfinite values")
        if values.ndim != len(self.axes) or not self.axes or not self.unit:
            raise ValueError("Tensor axis count and unit are required")
        names = set()
        for axis, size in zip(self.axes, values.shape):
            if (not isinstance(axis.get("name"), str) or not axis["name"]
                    or axis["name"] in names or len(axis["values"]) != size):
                raise ValueError("Invalid tensor axes")
            names.add(axis["name"])
        return values


@dataclass
class FeatureResult:
    spec: FeatureSpec
    rows: list[dict]
    tensor: TensorArtifact
    parents: dict  # source artifact identifier -> full SHA-256

    def validate(self):
        if not self.parents or any(not re.fullmatch("[a-f0-9]{64}", h)
                                   for h in self.parents.values()):
            raise ValueError("FeatureResult requires hashed parents")
        for row in self.rows:
            if set(MT_COLUMNS) - row.keys() or not isinstance(row["flags"], list):
                raise ValueError("Incomplete MT row")
            if row["value"] is None and not row["flags"]:
                raise ValueError("Missing MT value without a quality flag")
            if row["value"] is not None and (type(row["value"]) not in (int, float)
                                             or not math.isfinite(row["value"])):
                raise ValueError("MT value must be a finite scalar or flagged null")
        return self.tensor.normalized()

    def save(self, root):
        values = self.validate()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as staging:
            folder = Path(staging) / "result"
            folder.mkdir()
            np.savez_compressed(folder / "tensor.npz", values=values)
            for name, data in (("mt.json", self.rows), ("axes.json", {
                    "axes": self.tensor.axes, "unit": self.tensor.unit})):
                (folder / name).write_bytes(json.dumps(data, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode("utf-8"))
            manifest = {"schema": 1, "spec": asdict(self.spec), "parents": self.parents,
                        "files": {p.name: sha256_file(p) for p in folder.iterdir()}}
            digest = object_hash(manifest)
            (folder / "manifest.json").write_bytes(canonical_json(manifest).encode("utf-8"))
            target = root / digest
            for attempt in range(6):
                try:
                    folder.rename(target)
                    break
                except OSError:
                    if target.is_dir():
                        self._verified(root, digest)
                        break
                    if attempt == 5:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        return digest

    @staticmethod
    def _verified(root, digest):
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid feature digest")
        folder = Path(root) / digest
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (object_hash(manifest) != digest or manifest["schema"] != 1
                or set(manifest["files"]) != {"tensor.npz", "axes.json", "mt.json"}
                or any(sha256_file(folder / name) != expected
                       for name, expected in manifest["files"].items())):
            raise ValueError("Feature artifact hash mismatch")
        return folder, manifest

    @classmethod
    def load(cls, root, digest):
        folder, manifest = cls._verified(root, digest)
        axes = json.loads((folder / "axes.json").read_bytes())
        with np.load(folder / "tensor.npz", allow_pickle=False) as archive:
            tensor = TensorArtifact(archive["values"], **axes)
        return cls(FeatureSpec(**manifest["spec"]), json.loads((folder / "mt.json").read_bytes()),
                   tensor, manifest["parents"])


def epoch_parents(member):
    return {f"{member['job_id']}:{member['epochs_artifact_id']}:{name}": digest
            for name, digest in member["epochs_files"].items()}
