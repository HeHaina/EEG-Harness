# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Create a pinned table that the existing report-selection UI/engine can consume."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import pandas as pd
from ..core.objects import object_hash, sha256_file
from .dl import publish


def material(studies, study_id, source_id):
    studies.load(study_id)
    root = studies.root / study_id / "exports"
    if source_id.startswith(("RT-", "MT-")):
        obj = studies.get(study_id, source_id, source_id[:2])
        data = obj["payload"]
        digest = obj["sha256"]
        if data.get("model") == "cluster_permutation":
            spec = data["spec"]
            common = {
                "model": data["model"],
                "contrast": json.dumps(spec["weights"], ensure_ascii=False),
                "n_subjects": len(data["subjects"]),
                "seed": spec["seed"],
                "threshold": spec["threshold"],
                "permutations_requested": spec["permutations"],
                "null_size": data["null_size"],
                "correction": data["correction"],
            }
            rows = [
                {
                    **common,
                    "cluster": i,
                    "bins": len(c["indices"]),
                    "p_cluster": c["p_cluster"],
                }
                for i, c in enumerate(data["clusters"], 1)
            ] or [{**common, "bins": 0}]
        elif data.get("model") == "lmm":
            rows = [
                {
                    **r,
                    "model": "LMM",
                    "n": data["subjects"],
                    "observations": data["observations"],
                    "warnings": "; ".join(data["warnings"]),
                }
                for r in data["rows"]
            ]
        else:
            rows = data["rows"]
    else:
        if not re.fullmatch("[a-f0-9]{64}", source_id):
            raise ValueError("Invalid DL export ID")
        folder = root / source_id
        m = json.loads((folder / "export_manifest.json").read_bytes())
        digest = m.pop("sha256")
        if (
            digest != source_id
            or object_hash(m) != digest
            or set(m["files"]) != {"X.npy", "y.npy", "subject_ids.npy"}
        ):
            raise ValueError("Invalid DL manifest")
        if any(sha256_file(folder / n) != h for n, h in m["files"].items()):
            raise ValueError("Modified DL data")
        rows = [
            {
                "fold": i,
                "train_trials": len(f["train"]),
                "test_trials": len(f["test"]),
                "split": "GroupKFold(subject_id)",
                "sfreq": m["spec"]["sfreq"],
                "normalization": m["spec"]["normalization"],
            }
            for i, f in enumerate(m["folds"], 1)
        ]
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        pd.DataFrame(rows).to_csv(
            folder / "report.csv", index=False, encoding="utf-8-sig"
        )
        out = publish(root, folder, {"source_id": source_id, "parents": [digest]})
    return {
        "kind": "table",
        "path": str(Path(out["directory"]) / "report.csv"),
        "source_sha256": digest,
        "sha256": out["manifest"]["files"]["report.csv"],
        "caption": source_id,
    }
