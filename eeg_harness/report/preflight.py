# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read the joined Word runs, including table cells and headers/footers."""

from zipfile import ZipFile
from xml.etree import ElementTree as ET
from jinja2 import meta
from jinja2.sandbox import SandboxedEnvironment

KNOWN = set(
    "report_id job_id profile identity test figures metrics statistics conclusion signature trace bundle_hash PATIENT_NAME TEST_INFO COMPONENT TEST_RESULTS DOCTOR_NAME ERP_IMAGES METRICS STATISTICS SIGNATURE".split()
)
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def texts(path):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name == "word/document.xml" or (
                name.startswith(("word/header", "word/footer"))
                and name.endswith(".xml")
            ):
                for para in ET.fromstring(archive.read(name)).findall(".//w:p", NS):
                    yield "".join(t.text or "" for t in para.findall(".//w:t", NS))


def inspect_template(path, values=None):
    content = "\n".join(texts(path))
    import re

    content = re.sub(r"{%\s*(?:p|tr|tc|r)\s+", "{% ", content)
    from jinja2 import nodes

    tree = SandboxedEnvironment().parse(content)
    used = meta.find_undeclared_variables(tree)
    missing = set(
        k for k in used & KNOWN if values is not None and values.get(k) in (None, "")
    )
    if values is not None:
        for node in tree.find_all(nodes.Getattr):
            keys = []
            parent = node
            while isinstance(parent, nodes.Getattr):
                keys.insert(0, parent.attr)
                parent = parent.node
            if not isinstance(parent, nodes.Name) or parent.name not in used & KNOWN:
                continue
            v = values.get(parent.name)
            for k in keys:
                if not isinstance(v, dict) or k not in v:
                    missing.add(".".join([parent.name, *keys]))
                    break
                v = v[k]
    return {
        "matched": sorted(used & KNOWN),
        "unknown": sorted(used - KNOWN),
        "missing": sorted(missing),
    }
