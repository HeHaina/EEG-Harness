"""Local identity table. Only topology and scientific facts cross the provider boundary."""
from pathlib import Path
import re

from ..agent.intent import assert_redacted_payload, sanitize_research_prompt
from ..application.wizard import infer_subject_and_task, record_display_name


_TASK_HINTS = {
    "1back": "1back",
    "1-back": "1back",
    "2back": "2back",
    "2-back": "2back",
    "nback": "nback",
    "gonogo": "gonogo",
    "go_nogo": "gonogo",
    "go-nogo": "gonogo",
    "resting": "resting",
    "rest": "resting",
    "静息": "resting",
    "闭眼": "resting",
    "睁眼": "resting",
    "mi": "mi",
    "hand_mi": "mi",
    "motor": "mi",
    "运动想象": "mi",
    "erp": "erp",
    "p300": "erp",
    "oddball": "erp",
    "tfr": "tfr",
    "ssvep": "ssvep",
}


class HandleRegistry:
    def __init__(self, table=None):
        self.table = table if table is not None else {}

    def bind(self, kind, value):
        mapping = self.table.setdefault(kind, {})
        if value not in mapping:
            mapping[value] = f"{kind}-{len(mapping) + 1:02d}"
        return mapping[value]

    @staticmethod
    def _infer_hint(task: str, group_name: str) -> str:
        low_t = str(task or "").strip().casefold()
        if low_t in _TASK_HINTS:
            return _TASK_HINTS[low_t]
        hay = f"{task or ''} {group_name or ''}".casefold()
        for key, canonical in _TASK_HINTS.items():
            if key in hay:
                return canonical
        return "unknown"

    def topology(self, path):
        path = Path(path).resolve()
        subject, task = infer_subject_and_task(str(path))
        group = path.parent.parent if path.parent.name.casefold() == subject.casefold() else path.parent
        subj = self.bind("SUBJ", subject)
        grp = self.bind("GRP", str(group))
        hint = self._infer_hint(task, f"{group.name} {path.parent.name} {path.stem}")
        slot_key = subj + "::" + (task or (hint if hint != "unknown" else grp))
        return {"record": self.bind("REC", str(path)), "subject_handle": subj, "group_handle": grp,
                "slot": self.bind("SLOT", slot_key), "task_hint": hint}

    def sanitize(self, text):
        mapping = {**self.table.get("SUBJ", {}), **self.table.get("REC", {}), **self.table.get("GRP", {}), **self.table.get("PARADIGM", {})}
        for src in sorted(mapping, key=len, reverse=True):
            if not src:
                continue
            text = re.sub(r"(?<![a-zA-Z0-9])" + re.escape(src) + r"(?![a-zA-Z0-9])", lambda _: mapping[src], text, flags=re.I)
        handles = frozenset(handle for kind in ("JOB", "ART") for handle in self.table.get(kind, {}).values())
        text = sanitize_research_prompt(text, public_handles=handles)
        # Keep suffix-only output requests while rejecting identifying filenames.
        text = re.sub(r"(?<![A-Za-z0-9_.])\.(fif|csv|docx|png|json|set|edf|bdf|fdt|jpg|py)(?![A-Za-z0-9_])", r"\1", text, flags=re.I)
        text = re.sub(r"[A-Za-z0-9_-]+\.(?:fif|csv|docx|png|json|set|edf|bdf|fdt|jpg|py)\b", "[文件]", text, flags=re.I)
        self.check(text)
        return text

    sanitize_inbound_user_text = sanitize

    def check(self, value):
        import json
        # JOB/ART short handles overlap the historic internal-ID detector. Exempt
        # only complete tokens actually assigned by this session, even inside JSON.
        text = json.dumps(value, ensure_ascii=False)
        for kind in ("JOB", "ART"):
            for handle in self.table.get(kind, {}).values():
                text = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(handle) + r"(?![A-Za-z0-9_-])", "[handle]", text)
        assert_redacted_payload(text)

    def display(self, text):
        subj_by_h = {h: subject for subject, h in self.table.get("SUBJ", {}).items()}
        names = {h: record_display_name(path) for path, h in self.table.get("REC", {}).items()}
        names.update(subj_by_h)
        for slot_raw, h in self.table.get("SLOT", {}).items():
            if "::" in slot_raw:
                s_tok, t_tok = slot_raw.split("::", 1)
                s_disp = subj_by_h.get(s_tok, s_tok)
                t_disp = "" if t_tok.startswith("GRP-") else t_tok
                names[h] = f"{s_disp} · {t_disp}" if t_disp else s_disp
            else:
                names[h] = slot_raw
        return re.sub(r"(?:REC|SUBJ|SLOT)-\d+(?!\d)", lambda m: names.get(m[0], m[0]), str(text or ""))

    dealias_outbound_agent_text = display
