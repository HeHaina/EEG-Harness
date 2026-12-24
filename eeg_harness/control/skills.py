# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Only a locally approved, redacted project excerpt may leave the workspace."""

from importlib.resources import files
from pathlib import Path
from ..core.objects import sha256_file

BUILTINS = ("erp_difference_wave", "resting_psd_qc", "study_stats_review", "local_equipment_adaptation")
class Skills:
    def __init__(self, enabled=True, published=None):
        self.enabled = enabled
        # Host-only (path, reviewed SHA). This file must already be suitable
        # for sending to an external client; never accept paths in MCP calls.
        self.published = published

    def names(self):
        if not self.enabled:
            return []
        names = list(BUILTINS)
        if self.published:
            path, sha = self.published
            if (
                Path(path).is_file()
                and Path(path).stat().st_size <= 32768
                and sha256_file(path) == sha
            ):
                names.append("project_published")
        return names

    def read(self, name):
        if name not in self.names():
            raise ValueError("unknown or unapproved skill")
        if name == "project_published":
            from hashlib import sha256

            path, h = self.published
            data = Path(path).read_bytes()
            if sha256(data).hexdigest() != h:
                raise ValueError("published skill changed")
            return {"id": name, "text": data.decode("utf-8-sig"), "source_hash": h}
        return {
            "id": name,
            "text": files("eeg_harness.skills")
            .joinpath(name + ".md")
            .read_text(encoding="utf8"),
        }
