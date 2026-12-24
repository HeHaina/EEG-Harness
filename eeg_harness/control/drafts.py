# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Optional offline draft of an explicit A-minus-B request; never an executor."""

import re
from .policy import ERP


def difference_draft(text, context):
    labels = {n.casefold(): k for k, n in context["conditions"].items()}
    for canonical, aliases in {
        "target": ["靶刺激", "靶"],
        "standard": ["标准刺激", "标准"],
    }.items():
        key = next((labels[n] for n in [canonical, *aliases] if n in labels), None)
        if key:
            labels.update({n: key for n in [canonical, *aliases]})
    if not labels:
        return {"action": ERP, "params": {}}
    alt = "|".join(re.escape(n) for n in sorted(labels, key=len, reverse=True))
    match = re.fullmatch(
        rf"(?:请|帮我|给我|画出|画|用|计算|显示|the difference of |plot )*\s*({alt})\s*(?:减去|减|−|-|minus)\s*({alt})(?:的)?\s*(?:差异波|差值|difference wave)?[。！.!]?",
        text.strip(),
        re.I,
    )
    pair = [labels[x.casefold()] for x in match.groups()] if match else []
    return {
        "action": ERP,
        "params": {"conditions": pair} if len(set(pair)) == 2 else {},
    }
