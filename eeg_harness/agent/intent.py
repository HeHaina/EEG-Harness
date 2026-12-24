# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Unified Intent schema, offline/model compiler, cross-store checks, and privacy redaction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from pathlib import Path
from typing import Any

from ..core.addressing import (
    make_view_spec,
    resolve_parent_lineage,
    resolve_store_for_spec,
)
from ..i18n import tr
from ..tools.registry import ACTION_CAPABILITIES, project_capabilities
from . import llm


@dataclass
class Intent:
    action_id: str
    target_ref: str = "active"
    compute_params: dict[str, Any] = field(default_factory=dict)
    view_params: dict[str, Any] = field(default_factory=dict)
    origin: str = "rules"  # "ui" | "rules" | "model"
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IntentError(ValueError):
    def __init__(self, reason_code: str, message: str):
        super().__init__(message)
        self.reason_code = reason_code


_FORBIDDEN_LEAK_PATTERNS = (
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"/(?:Users|home|var|tmp|mnt|etc|data)/", re.I),
    re.compile(r"\.(?:set|fdt|fif|bdf|edf|sqlite|json|py|csv|docx|png|jpg)\b", re.I),
    re.compile(r"\b(?!(?:task_hint|task_bindings|task_scope|task_id)\b)(?:JOB|SES|PR|ART|MSG|TASK)[_-][A-Za-z0-9_-]{2,}\b|\bMRN[_-]?\d+\b", re.I),
    re.compile(r"\b[0-9a-f]{24,64}\b", re.I),
    re.compile(r"\bS0[1-5]\b"),
)

_STANDARD_EEG_CHANNELS = (
    "Fp1", "Fp2", "FP1", "FP2", "Fpz", "FpZ",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "F9", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "P10",
    "PO7", "PO3", "PO1", "POz", "PO2", "PO4", "PO8",
    "O1", "Oz", "O2", "O9", "O10", "Iz", "M1", "M2", "A1", "A2",
    "CB1", "CB2", "HEO", "VEO", "EKG", "Trigger", "HEOG", "VEOG", "EOG", "ECG", "EMG", "STI", "Status",
)

_STANDARD_CHANNEL_SET = {c.casefold(): c for c in _STANDARD_EEG_CHANNELS}

_SAFE_STANDARD_CONDITIONS = {
    "target": "Target",
    "nontarget": "NonTarget",
    "standard": "Standard",
    "deviant": "Deviant",
    "novel": "Novel",
    "frequent": "Frequent",
    "rare": "Rare",
    "go": "Go",
    "nogo": "NoGo",
    "congruent": "Congruent",
    "incongruent": "Incongruent",
    "control": "Control",
    "oddball": "Oddball",
    "stimulus": "Stimulus",
    "response": "Response",
    "rest": "Rest",
    "eyes_open": "EyesOpen",
    "eyes_closed": "EyesClosed",
}

_ALLOW_DOMAIN_KEYWORDS = (
    "单试次热图", "试次热图", "单试次", "稳健聚合", "算术平均", "核密度",
    "高通滤波", "低通滤波", "带通滤波", "重新滤波", "重滤波", "重新计算", "重跑",
    "地形图", "连接图", "热图", "平均波", "已有结果", "现有结果", "原结果",
    "不要", "先不要", "暂不", "先别", "别", "勿", "不用", "无需", "不必", "禁止",
    "取消", "不能", "不可以", "不改", "不做", "不重", "不追", "不执行",
    "只看", "仅看", "仅查看", "只查看", "只读", "已有", "现有", "原本", "结果",
    "方案", "草案", "计划", "建议", "执行", "运行", "重算",
    "低通", "高通", "带通", "滤波", "放宽到", "放宽至", "放宽",
    "调到", "调至", "调为", "改到", "改为", "改成", "换成", "换为", "改用",
    "使用", "设为", "查看", "看看", "看", "显示", "画一下", "画", "追加", "补算",
    "计算", "对比", "比较", "通道", "导联", "矩阵", "头皮", "网络", "频段", "平均",
    "个成分", "成分", "分量", "方差",
)

_ALLOW_EN_DOMAIN_WORDS = (
    "single-trial heatmap", "single trial heatmap", "trial heatmap",
    "low-pass", "lowpass", "high-pass", "highpass", "band-pass", "bandpass",
    "switch to", "change to", "do not", "don't", "dont", "just show",
    "only show", "only view", "read-only", "read only", "connectivity",
    "topomap", "heatmap", "network", "matrix", "scalp", "filter",
    "epochs", "epoch", "evoked", "channel", "channels", "compute",
    "recompute", "recalculate", "rerun", "re-run", "compare", "switch",
    "change", "alpha", "beta", "theta", "delta", "gamma", "wpli", "plv",
    "coh", "psd", "tfr", "itpc", "ica", "eog", "kde", "mean", "erp",
    "existing", "result", "results", "proposal", "plan", "draft",
    "execute", "run", "apply", "derive", "components", "component",
    "show", "view", "plot", "open", "add", "use", "not", "never",
    "without", "avoid", "skip", "cancel", "just", "only", "no",
)

_ALLOW_FILLER_TERMS = (
    "cited_1", "active", "@引用", "引用对象", "那张引用", "刚才那张", "刚才这版",
    "这个通道", "当前导联", "this channel", "刚才", "这张", "这版", "当前",
    "再看看", "一下", "给我", "先给我", "让我", "先", "再", "从", "到", "把",
    "将", "的", "或者", "或", "和", "与", "但是", "但", "只", "仅", "->", "→",
)

_INTENT_SIGNAL_SET = {
    "单试次热图", "试次热图", "单试次", "稳健聚合", "算术平均", "核密度",
    "高通滤波", "低通滤波", "带通滤波", "重新滤波", "重滤波", "重新计算", "重跑",
    "地形图", "连接图", "热图", "平均波", "已有结果", "现有结果", "原结果",
    "低通", "高通", "带通", "滤波", "放宽", "放宽到", "放宽至",
    "换成", "换为", "改用", "追加", "补算", "计算", "对比", "比较", "矩阵", "网络",
    "只看", "仅看", "仅查看", "只查看", "只读", "方案", "草案", "计划", "重算",
    "single-trial heatmap", "single trial heatmap", "trial heatmap",
    "low-pass", "lowpass", "high-pass", "highpass", "band-pass", "bandpass",
    "connectivity", "topomap", "heatmap", "network", "matrix", "filter",
    "compute", "recompute", "recalculate", "rerun", "re-run", "compare",
    "alpha", "beta", "theta", "delta", "gamma", "wpli", "plv", "coh",
    "psd", "tfr", "itpc", "ica", "kde", "mean", "erp", "evoked",
    "existing", "result", "results", "proposal", "plan", "just show", "only show",
    "show", "view", "plot", "open",
}

_ALLOW_PLAN_KEYWORDS = (
    *_ALLOW_DOMAIN_KEYWORDS,
    "事件相关电位", "静息态", "静息", "流程", "模板", "步骤", "预处理",
    "陷波", "重参考", "平均参考", "降采样", "坏道", "插值", "坏段",
    "独立成分", "眼电", "伪迹", "剔除", "暂停", "停下来", "人工", "复核",
    "确认", "审查", "闸门", "分段", "切片", "基线校正", "基线", "条件平均",
    "差异波", "指标表", "指标", "长表", "统计", "推断", "方差分析", "显著性",
    "置换检验", "校正", "多重比较", "宽表", "生成图表", "出图", "画图", "图表",
    "图", "报告", "草稿", "导出", "保存", "处理", "跑", "分析", "最后", "之后",
    "然后", "按", "以", "用", "采用", "并", "只要", "跳过", "取消", "照常", "暂缓", "恢复", "先别", "不出", "不要", "不用", "暂不", "保留", "窗口", "统计表", "阈值", "沿用", "照旧", "至", "时频", "频带", "模式", "已有",
)

_ALLOW_PLAN_EN_WORDS = (
    *_ALLOW_EN_DOMAIN_WORDS,
    "p300", "p3", "n400", "n170", "ern", "mmn", "lrp", "oddball", "resting",
    "template", "pipeline", "workflow", "process", "analyze", "preprocess",
    "notch", "rereference", "average reference", "resample", "downsample",
    "bad channels", "interpolate", "artifact", "artifacts", "reject", "pause",
    "stop", "wait", "review", "confirm", "approve", "gate", "gates",
    "epoching", "baseline", "difference wave", "contrast", "metrics",
    "table", "wide table", "stats", "statistics", "anova", "permutation",
    "lmm", "fdr", "correction", "figures", "figure", "plots", "report",
    "cancel", "defer", "resume", "keep", "word", "csv", "without", "not", "window", "subtract", "percent", "zscore", "db", "export", "save", "then", "after", "finally", "with", "using", "by",
)

_PLAN_SIGNAL_SET = {
    *_INTENT_SIGNAL_SET,
    "p300", "p3", "n400", "n170", "ern", "mmn", "lrp", "oddball", "resting",
    "流程", "模板", "预处理", "分段", "切片", "指标表", "指标", "统计", "推断",
    "方差分析", "置换检验", "宽表", "出图", "画图", "生成图表", "图表", "报告",
    "复核", "确认", "闸门", "独立成分", "眼电", "伪迹", "重参考", "降采样",
    "pipeline", "template", "workflow", "preprocess", "epoching", "metrics",
    "stats", "statistics", "anova", "permutation", "fdr", "report", "figures",
    "review", "gate", "gates", "table", "wide table",
}


def _strip_identifying_clauses(src: str) -> str:
    """Pre-strip paths, filenames, inline key:value notes, explicit IDs, hashes, and sample numbers."""
    text = str(src or "").replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[A-Za-z]:[\\/][^\s\"'，。；;]+", " ", text)
    text = re.sub(r"(?:^|\s)/[^\s\"'，。；;]+", " ", text)
    text = re.sub(r"\S+\.(?:set|fdt|fif|bdf|edf|sqlite|json|py|csv|docx|png|jpg|vhdr|cnt|raw)\b", " ", text, flags=re.I)
    text = re.sub(
        r"(?:备注|说明|患者|病人|姓名|病历号|病历|住院号|门诊号|路径|clinicnote|note|remark|patient|name|mrn|path)\s*[:：=]\s*[^\s,;；，。]+",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"(?:样本|受试者|被试|病例|病历|编号|记录|住院|门诊|患者|序号|sample|subject|patient|case|record|id|no\.?)\s*[#:：_-]?\s*[A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(r"\b(?:JOB|SES|PR|ART|MSG|TASK)[_-][A-Za-z0-9_-]{2,}\b|\bMRN[_-]?\d+\b", " ", text, flags=re.I)
    text = re.sub(r"\bS0\d+\b", " ", text, flags=re.I)
    text = re.sub(r"\b[0-9a-f]{16,64}\b", " ", text, flags=re.I)
    return text


def _apply_local_aliases(stripped: str, alias_map: dict[str, Any] | None) -> str:
    """Replace local real custom channel/condition names with their ephemeral aliases before scanning."""
    if not alias_map:
        return stripped
    out = stripped
    rev_pairs: list[tuple[str, str]] = []
    for target in alias_map.values():
        if not isinstance(target, dict):
            continue
        for kind_key in ("channel_map", "condition_map"):
            mapping = target.get(kind_key)
            if isinstance(mapping, dict):
                for alias_name, real_name in mapping.items():
                    if real_name and alias_name:
                        rev_pairs.append((str(real_name), str(alias_name)))
    for real_name, alias_name in sorted(rev_pairs, key=lambda kv: len(kv[0]), reverse=True):
        out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(real_name)}(?![A-Za-z0-9_])", f" {alias_name} ", out, flags=re.I)
    return out


def _is_semantically_bound_number(stripped: str, start: int, end: int, raw_tok: str) -> bool:
    """Allow numeric values ONLY when attached to a physical unit or EEG domain parameter cue."""
    num_head = re.match(r"(-?\d+(?:\.\d+)?)", raw_tok)
    if not num_head:
        return False
    val = abs(float(num_head.group(1)))
    if val > 2000.0:
        return False
    if re.search(r"(?:Hz|ms|s|µV|uV|%|％)\s*$", raw_tok, re.I):
        return True
    # An interval may supply its unit only after its second endpoint.
    if re.match(r"^\s*(?:至|到|to|[-–—~])\s*-?\d+(?:\.\d+)?\s*(?:Hz|ms|s|µV|uV|%)\b", stripped[end:], re.I):
        return True
    before = stripped[max(0, start - 20):start]
    after = stripped[end:min(len(stripped), end + 16)]
    if re.match(r"^\s*(?:个\s*)?(?:成分|分量|导联|通道|试次|次|components?|channels?|trials?|epochs?)\b", after, re.I):
        return True
    if re.search(
        r"(?:低通|高通|带通|截止|频率|滤波器?|方差|比例|阈值|放宽[为成到至]?|改[为成到]|调[为成至]|设[为成]|low[- ]?pass|high[- ]?pass|band[- ]?pass|cutoff|filter|from|to|->|→)\s*$",
        before,
        re.I,
    ):
        return True
    if val <= 1.0 and re.search(r"(?:alpha|p|q|fdr|方差|variance)\s*[=:：]?\s*$", before, re.I):
        return True
    return False


def _scan_allowlist(
    src: str,
    *,
    cn_vocab: tuple[str, ...],
    en_vocab: tuple[str, ...],
    signal_set: set[str],
    redacted_context: dict[str, Any] | None = None,
    alias_map: dict[str, Any] | None = None,
    allow_p300_token: bool = False,
) -> str:
    stripped = _apply_local_aliases(_strip_identifying_clauses(src), alias_map)
    ctx = redacted_context or {}
    chan_map: dict[str, str] = dict(_STANDARD_CHANNEL_SET)
    for ch in (*(ctx.get("available_channels") or ()), ctx.get("default_channel") or ""):
        c_str = str(ch or "").strip()
        if c_str and re.fullmatch(r"(?:channel_\d+|[A-Za-z][A-Za-z0-9]{0,7})", c_str):
            if c_str.casefold() in _STANDARD_CHANNEL_SET or c_str.startswith("channel_"):
                chan_map.setdefault(c_str.casefold(), c_str)

    cond_aliases = {
        str(c).casefold(): str(c)
        for c in (ctx.get("conditions") or ())
        if str(c).startswith("condition_") or str(c).casefold() in _SAFE_STANDARD_CONDITIONS
    }
    cn_terms = sorted(
        {*cn_vocab, *(t for t in _ALLOW_FILLER_TERMS if any("\u4e00" <= c <= "\u9fff" for c in t))},
        key=len,
        reverse=True,
    )
    en_base = {*en_vocab, "from", "to", "for", "of", "at", "this", "active", "cited_1"}
    if allow_p300_token:
        en_base.add("p300")
    en_terms = sorted(en_base, key=len, reverse=True)
    alias_terms = sorted(
        {
            *(k for k in (alias_map or {}) if k in {"active", "cited_1"}),
            *(c for c in chan_map.values() if c.startswith("channel_")),
            *(c for c in cond_aliases.values() if c.startswith("condition_")),
        },
        key=len,
        reverse=True,
    )
    ch_terms = sorted(chan_map.values(), key=len, reverse=True)

    cn_alt = "|".join(re.escape(t) for t in cn_terms)
    en_alt = "|".join(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" for t in en_terms)
    ch_alt = "|".join(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" for t in ch_terms)
    ep_alt = (
        "|".join(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" for t in alias_terms)
        if alias_terms
        else r"(?!x)x"
    )
    num_pat = r"(?<![A-Za-z0-9_.-])(-?\d{1,4}(?:\.\d{1,2})?(?:\s*(?:Hz|ms|s|µV|uV|%|％))?)(?![A-Za-z0-9_])"
    arrow_pat = r"(?:->|→)"

    scanner = re.compile(
        f"(?:{ep_alt})|(?:{ch_alt})|(?:{en_alt})|(?:{cn_alt})|@引用|cited_1|active|{arrow_pat}|{num_pat}",
        re.IGNORECASE,
    )
    tokens: list[str] = []
    has_signal = False
    for m in scanner.finditer(stripped):
        raw_tok = m.group(0).strip()
        low = raw_tok.casefold()
        if low in cond_aliases:
            tokens.append(cond_aliases[low])
            continue
        if low in chan_map:
            tokens.append(chan_map[low])
            continue
        if re.fullmatch(num_pat, raw_tok, re.I):
            if _is_semantically_bound_number(stripped, m.start(), m.end(), raw_tok):
                tokens.append(re.sub(r"\s+", " ", raw_tok))
            continue
        norm_tok = low if low in signal_set or low in {"from", "to", "for", "of", "at", "this", "active", "cited_1"} else raw_tok
        tokens.append(norm_tok)
        if low in signal_set or raw_tok in signal_set:
            has_signal = True

    if not has_signal or not tokens:
        return ""
    return " ".join(tokens)


def project_user_request(
    text: str,
    redacted_context: dict[str, Any] | None = None,
    *,
    alias_map: dict[str, Any] | None = None,
) -> str:
    """Strictly project follow-up free-text onto a closed domain allowlist keeping negation & semantic numbers."""
    return _scan_allowlist(
        text,
        cn_vocab=_ALLOW_DOMAIN_KEYWORDS,
        en_vocab=_ALLOW_EN_DOMAIN_WORDS,
        signal_set=_INTENT_SIGNAL_SET,
        redacted_context=redacted_context,
        alias_map=alias_map,
        allow_p300_token=False,
    )


def project_plan_request(text: str) -> str:
    """Strictly project initial planning free-text onto a closed planning workflow allowlist."""
    return _scan_allowlist(
        text,
        cn_vocab=_ALLOW_PLAN_KEYWORDS,
        en_vocab=_ALLOW_PLAN_EN_WORDS,
        signal_set=_PLAN_SIGNAL_SET,
        redacted_context=None,
        alias_map=None,
        allow_p300_token=True,
    )


def sanitize_research_prompt(text: str, *, alias_map: dict[str, Any] | None = None,
                             public_handles: frozenset[str] = frozenset()) -> str:
    """Privacy-safe sanitizer for planning & follow-up prompts.

    Strips filesystem paths, raw filenames with identifying stems, explicit PII fields,
    internal IDs and hashes, while preserving full EEG domain instructions (event code
    mappings, intervals like 1–30 Hz / -0.2–0 s / 0–4 s, paradigm names, channels,
    and requested deliverables).
    """
    src = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    src = _apply_local_aliases(src, alias_map)
    # Strip quoted/backticked paths first (may contain spaces), then bare paths (stop at whitespace)
    src = re.sub(r"[`\"'][A-Za-z]:[\\/][^`\"'\r\n]+[`\"']", " [目录] ", src)
    src = re.sub(r"[A-Za-z]:[\\/][^\s\"'`\r\n，。；;]+", " [目录] ", src)
    src = re.sub(r"[`\"']/(?:Users|home|var|tmp|mnt|etc|data|opt|srv)/[^`\"'\r\n]+[`\"']", " [目录] ", src, flags=re.I)
    src = re.sub(r"(?:^|\s)/(?:Users|home|var|tmp|mnt|etc|data|opt|srv)/[^\s\"'`\r\n，。；;]+", " [目录] ", src, flags=re.I)
    # Strip identifying filenames (keep bare format tokens like ".fif", ".csv", ".docx", "X.npy")
    src = re.sub(
        r"(?<![A-Za-z0-9_.])[A-Za-z0-9_\u4e00-\u9fff-]{2,}\.(?:cdt|set|fdt|bdf|edf|vhdr|cnt|raw|sqlite|sqlite3|json|py|jpg|jpeg)\b",
        " [文件] ",
        src,
        flags=re.I,
    )
    # Strip explicit PII key-value clauses
    src = re.sub(
        r"(?:患者|病人|姓名|病历号|病历|住院号|门诊号|clinicnote|patient|name|mrn)\s*[:：=]\s*[^\s,;；，。]+",
        " [已脱敏] ",
        src,
        flags=re.I,
    )
    def redact_id(match):
        token = match.group()
        if token in public_handles and re.fullmatch(r"(?:JOB|ART)-[0-9]{2,}", token):
            return token
        return " [ID] "

    src = re.sub(r"\b(?:JOB|SES|PR|ART|MSG|TASK|REV)[_-][A-Za-z0-9_-]{2,}\b|\bMRN[_-]?\d+\b", redact_id, src, flags=re.I)
    src = re.sub(r"\b[0-9a-f]{24,64}\b", " [HASH] ", src, flags=re.I)
    # Collapse excessive whitespace while preserving line structure
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in src.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


_NEG_CUE_RE = re.compile(
    r"(?:不要|先不要|暂不|先不|别|勿|无需|不用|不必|禁止|取消|不能|不可以|不改|不做|不重|不追|不计|不跑|不算|不执行)"
    r"|\b(?:do\s+not|don't|dont|no|never|without|skip|avoid|cancel|stop|not)\b",
    re.I,
)
_READ_ONLY_RE = re.compile(
    r"(?:只看|仅看|仅查看|只查看|只读)"
    r"|\b(?:just\s+(?:show|view|open|inspect)|only\s+(?:show|view|open)|read[- ]?only)\b",
    re.I,
)
_EXISTING_RES_RE = re.compile(
    r"(?:已有结果|已有|现有结果|现有|原结果|原本|\bexisting\b)",
    re.I,
)
_PROPOSAL_CUE_RE = re.compile(
    r"(?:方案|草案|建议|计划|\b(?:proposal|plan|draft)\b)",
    re.I,
)


def analyze_request_constraints(text: str, *, alias_map: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract local non-overridable constraints (negations, read-only, proposal-only, allowed view)."""
    norm = _apply_local_aliases(str(text or "").replace("\u2019", "'").replace("\u2018", "'"), alias_map)
    raw_clauses = [c.strip() for c in re.split(r"[，,。；;\n]+", norm) if c.strip()]
    clauses: list[str] = []
    for cl in raw_clauses:
        sub = [s.strip() for s in re.split(r"(?=(?:只看|仅看|仅查看|只查看|\bjust\s+(?:show|view|open)\b|\bonly\s+(?:show|view|open)\b))", cl, flags=re.I) if s.strip()]
        clauses.extend(sub)

    forbidden_actions: set[str] = set()
    proposal_only = False
    preserve_completed = False
    read_only = bool(_READ_ONLY_RE.search(norm))
    wants_existing = bool(_EXISTING_RES_RE.search(norm) or read_only)
    prefer_existing_kind = "connectivity" if re.search(r"wpli|连接|connectivity", norm, re.I) else "auto"
    allowed_view_channel: str | None = None

    has_proposal_cue = bool(_PROPOSAL_CUE_RE.search(norm))
    for cl in clauses:
        negated = bool(_NEG_CUE_RE.search(cl))
        if negated:
            # Scoped negation protecting completed/sibling jobs (e.g. "仅重试失败任务 JOB-xxx，不要重跑已完成记录")
            # must NOT turn the entire turn into global read-only mode.
            scoped_completed = bool(
                re.search(r"已完成|已通过|成功|其他记录|其它记录|其余记录|兄弟记录|completed|finished|other\s+records?", cl, re.I)
            )
            if scoped_completed:
                preserve_completed = True
                continue
            if re.search(r"wpli|追加|补算|connectivity", cl, re.I):
                forbidden_actions.add("alpha_wpli")
            if re.search(r"\bKDE\b|核密度", cl, re.I):
                forbidden_actions.add("fork_kde")
            if re.search(r"低通|滤波|low[- ]?pass|filter", cl, re.I):
                forbidden_actions.add("fork_lowpass")
            if re.search(r"重算|重新计算|重跑|计算|派生|\brecomput(?:e|ation)\b|\brecalculat(?:e|ion)\b|\brerun\b|\bre-?run\b|\bderive\b", cl, re.I):
                forbidden_actions.update({"alpha_wpli", "fork_kde", "fork_lowpass"})
                read_only = True
            if re.search(r"执行|运行|跑|创建|\b(?:execute|run|apply)\b", cl, re.I):
                if has_proposal_cue:
                    proposal_only = True
                else:
                    forbidden_actions.update({"alpha_wpli", "fork_kde", "fork_lowpass"})
        else:
            # Check positive view channel inside non-negated clauses (e.g. "只看 Pz", "just show the existing Pz result")
            m_ch = re.search(
                r"(?<![A-Za-z0-9_])(channel_\d+|" + "|".join(re.escape(c) for c in sorted(_STANDARD_EEG_CHANNELS, key=len, reverse=True)) + r")(?![A-Za-z0-9_])",
                cl,
                re.I,
            )
            if m_ch:
                tok = m_ch.group(1)
                allowed_view_channel = tok if tok.startswith("channel_") else _STANDARD_CHANNEL_SET.get(tok.casefold(), tok)

    # Also detect channel mentioned alongside existing result when positive clause didn't isolate it
    if allowed_view_channel is None and wants_existing:
        m_ch_any = re.search(
            r"(?<![A-Za-z0-9_])(channel_\d+|" + "|".join(re.escape(c) for c in sorted(_STANDARD_EEG_CHANNELS, key=len, reverse=True)) + r")(?![A-Za-z0-9_])",
            norm,
            re.I,
        )
        if m_ch_any:
            tok = m_ch_any.group(1)
            allowed_view_channel = tok if tok.startswith("channel_") else _STANDARD_CHANNEL_SET.get(tok.casefold(), tok)

    if read_only and not proposal_only:
        forbidden_actions.update({"alpha_wpli", "fork_kde", "fork_lowpass"})

    return {
        "forbidden_actions": forbidden_actions,
        "read_only": read_only,
        "proposal_only": proposal_only,
        "preserve_completed": preserve_completed,
        "wants_existing_result": wants_existing,
        "prefer_existing_kind": prefer_existing_kind,
        "allowed_view_channel": allowed_view_channel,
        "clauses": clauses,
    }


def assert_redacted_payload(payload: Any) -> None:
    """Reject accidental leakage of paths, persistent IDs, hashes, or subject IDs."""
    for ensure_ascii in (False, True):
        text = json.dumps(payload, ensure_ascii=ensure_ascii)
        for pat in _FORBIDDEN_LEAK_PATTERNS:
            m = pat.search(text)
            if m:
                raise ValueError(f"Privacy redaction violation: forbidden token matching {pat.pattern}")


def parse_text_to_intent(
    text: str,
    *,
    active_ref: str = "active",
    default_channel: str = "Pz",
) -> Intent | None:
    """Deterministically parse natural-language launch intents respecting local negation constraints."""
    norm = str(text or "").replace("\u2019", "'").replace("\u2018", "'").strip()
    clean = norm.rstrip("。.!！")
    constraints = analyze_request_constraints(clean)
    forbidden = constraints["forbidden_actions"]
    target_ref = "cited_1" if re.search(r"cited_1|@引用|引用对象|那张引用", clean, re.I) else active_ref

    # 1. Single-trial channel heatmap (render_only)
    m_img = re.search(
        r"(?:看|查看|显示|画|画一下|open|show|view|plot)\s*(?:这个通道|当前导联|this channel|([A-Za-z][A-Za-z0-9_]{0,31}))?\s*(?:的)?\s*(?:单试次热图|试次热图|热图|single[- ]?trial\s+heatmap|trial\s+heatmap)",
        clean,
        re.I,
    )
    if (m_img or re.fullmatch(r"([A-Za-z][A-Za-z0-9_]{0,31})\s*(?:的)?\s*(?:单试次热图|试次热图|热图)", clean, re.I)) and "epoch_image" not in forbidden:
        if m_img:
            ch = m_img.group(1) or default_channel or "Pz"
        else:
            m2 = re.match(r"([A-Za-z][A-Za-z0-9_]{0,31})", clean)
            ch = m2.group(1) if m2 else (default_channel or "Pz")
        return Intent(
            action_id="epoch_image",
            target_ref=target_ref,
            compute_params={},
            view_params={"channel": ch, "view_type": "epoch_image"},
            origin="rules",
            raw_text=text,
        )

    # 2. Append Alpha wPLI (append_compute) - never when negated or read-only!
    if (
        "alpha_wpli" not in forbidden
        and not constraints["read_only"]
        and re.search(r"(?:追加|补算|计算|看|add|compute|show)\s*Alpha\s+wPLI|\balpha[_\s]+wpli\b", clean, re.I)
    ):
        if re.search(r"矩阵|matrix", clean, re.I):
            dmode = "matrix"
        elif re.search(r"头皮|网络|scalp|network|连接图", clean, re.I):
            dmode = "network"
        else:
            dmode = "network"
        return Intent(
            action_id="alpha_wpli",
            target_ref=target_ref,
            compute_params={"band": "alpha", "fmin": 8.0, "fmax": 13.0},
            view_params={"display_mode": dmode, "channel": default_channel or "Pz", "view_type": "connectivity"},
            origin="rules",
            raw_text=text,
        )

    # 3. Fork/derive KDE aggregation (fork_derive) - allow proposal-only ("先给我 KDE 的方案，别执行"), never when KDE itself forbidden or read-only!
    kde_match = re.search(
        r"(?:这张|这版|把当前|将当前|刚才那张|改用|使用|换成|换为|switch(?:\s+to)?|change(?:\s+to)?|use)\s*.*?(?:\bKDE\b|核密度)"
        r"|(?:^|[\s，,])(?:换成|改用)\s*(?:\bKDE\b|核密度)"
        r"|(?:给|看|出|生成).{0,8}(?:\bKDE\b|核密度).{0,8}(?:方案|草案|建议|proposal)",
        clean,
        re.I,
    )
    if kde_match and "fork_kde" not in forbidden and (constraints["proposal_only"] or not constraints["read_only"]):
        return Intent(
            action_id="fork_kde",
            target_ref=target_ref,
            compute_params={"aggregator": "kde"},
            view_params={"channel": default_channel or "Pz", "view_type": "erp", "branch": "kde"},
            origin="rules",
            raw_text=text,
        )

    # 4. Fork/derive Low-pass cutoff (fork_derive, e.g. 30 -> 40 Hz)
    m_lp_from_to = re.search(
        r"(?:低通|lowpass|low[- ]pass)\s*(?:滤波)?\s*(?:从)?\s*(\d+(?:\.\d+)?)\s*(?:Hz)?\s*(?:改到|改为|调到|调至|放宽到|放宽至|换成|to|->|→)\s*(\d+(?:\.\d+)?)\s*(?:Hz)?",
        clean,
        re.I,
    )
    m_lp_to = re.search(
        r"(?:低通|lowpass|low[- ]pass)\s*(?:滤波)?\s*(?:改[为成到]|调[为成至]|设[为成]|放宽[为成到至]|to)\s*(\d+(?:\.\d+)?)\s*(?:Hz)?",
        clean,
        re.I,
    )
    if (m_lp_from_to or m_lp_to) and "fork_lowpass" not in forbidden and (constraints["proposal_only"] or not constraints["read_only"]):
        h_freq = float(m_lp_from_to.group(2) if m_lp_from_to else m_lp_to.group(1))
        return Intent(
            action_id="fork_lowpass",
            target_ref=target_ref,
            compute_params={"h_freq": h_freq},
            view_params={"channel": default_channel or "Pz", "view_type": "erp"},
            origin="rules",
            raw_text=text,
        )

    return None


def detect_target_conflict(
    text: str,
    cited_refs: list[dict] | None,
    active_context: dict | None = None,
) -> dict | None:
    """Detect conflict between explicit citation and user text; keep snapshot intact."""
    if not cited_refs:
        return None
    cited = cited_refs[-1]
    cited_jid = str(cited.get("job_id") or "")
    cited_subj = str(cited.get("subject_id") or "")
    text_jobs = re.findall(r"\bJOB-[A-Za-z0-9_-]+\b", text)
    text_subjs = re.findall(r"\bS0[1-5]\b", text, re.I)

    conflict_reason = ""
    alt_label = ""
    if text_jobs and cited_jid and text_jobs[0] != cited_jid:
        conflict_reason = tr("引用对象 {cited} 与文本中指定的 {mentioned} 不一致", cited=cited_jid, mentioned=text_jobs[0])
        alt_label = text_jobs[0]
    elif text_subjs and cited_subj and text_subjs[0].upper() != cited_subj.upper():
        conflict_reason = tr("引用被试 {cited} 与文本中的 {mentioned} 不一致", cited=cited_subj, mentioned=text_subjs[0].upper())
        alt_label = text_subjs[0].upper()
    elif (
        active_context
        and active_context.get("job_id")
        and cited_jid
        and str(active_context.get("job_id")) != cited_jid
        and re.search(
            r"当前这人|当前记录|当前这个|当前画布|current\s+(?:subject|record|person)|this\s+(?:subject|person)",
            text,
            re.I,
        )
    ):
        active_jid = str(active_context.get("job_id") or "")
        active_subj = str(active_context.get("subject_id") or "")
        active_label = f"{active_subj} · {active_jid}" if active_subj and active_jid else (active_jid or active_subj)
        conflict_reason = tr("引用对象 {cited} 与文本所指的当前对象 {mentioned} 不一致", cited=cited_jid, mentioned=active_label)
        alt_label = active_label

    if not conflict_reason:
        return None
    cited_label = f"{cited_subj} · {cited_jid}" if cited_subj and cited_jid else (cited_jid or cited_subj)
    return {
        "conflict": True,
        "reason": conflict_reason,
        "choices": [
            {"id": "use_cited", "label": tr("按引用对象继续：{target}", target=cited_label)},
            {"id": "use_text", "label": tr("改用文本指定：{target}", target=alt_label)},
        ],
    }


def _probe_source_lowpass(path: Path) -> tuple[float | None, float]:
    """Header-only probe for pre-existing low-pass cutoff below Nyquist."""
    try:
        from ..io.registry import read_raw

        with read_raw(path, preload=False) as raw:
            sf = float(raw.info.get("sfreq") or 0.0)
            lp = raw.info.get("lowpass")
            if lp is not None and sf > 0:
                lp_f = float(lp)
                # Treat lowpass strictly below Nyquist - 0.5 Hz as genuinely pre-filtered
                if 0.0 < lp_f < (sf / 2.0 - 0.5):
                    return lp_f, sf
            return None, sf
    except Exception:
        return None, 0.0


def _find_lineage_filter_state(chain: list[dict], golden_store=None) -> dict[str, Any]:
    """Inspect cross-store parent lineage for high-bandwidth continuous raw & ICA presence."""
    has_ica = False
    sfreq = 0.0
    lowest_upstream_h_freq = None
    source_lowpass_hz = None
    high_bw_raw_node = None

    for node in chain:
        cfg = node.get("config") or {}
        filt = cfg.get("filter") or {}
        if filt.get("h_freq") is not None:
            hf = float(filt["h_freq"])
            if lowest_upstream_h_freq is None or hf < lowest_upstream_h_freq:
                lowest_upstream_h_freq = hf
        plan = node.get("plan")
        if plan and any(s.name in {"ica_review", "apply_ica"} for s in plan.steps):
            has_ica = True
        man = node.get("manifest")
        raw_arts = [a for a in (man.artifacts if man else []) if a.kind == "raw"]
        for art in raw_arts:
            if art.meta.get("sfreq"):
                sfreq = max(sfreq, float(art.meta["sfreq"]))
            art_lp = art.meta.get("lowpass_hz")
            if art_lp is None and filt.get("h_freq") is None:
                high_bw_raw_node = node
        # Check continuous input_manifest (raw source before preprocess)
        im = node.get("input_manifest") or {}
        recs = im.get("records") or []
        if recs:
            rec0 = recs[0]
            rec_sfreq = float((rec0.get("metadata") or {}).get("sfreq") or rec0.get("sfreq") or sfreq or 0.0)
            if rec_sfreq:
                sfreq = max(sfreq, rec_sfreq)
            p_raw = Path(str(rec0.get("path") or ""))
            pre_lp = rec0.get("pre_filtered_h_freq")
            if pre_lp is None and p_raw.is_file():
                probed_lp, probed_sf = _probe_source_lowpass(p_raw)
                if probed_sf:
                    sfreq = max(sfreq, probed_sf)
                if probed_lp is not None:
                    pre_lp = probed_lp
            if pre_lp is not None:
                pre_lp_f = float(pre_lp)
                if source_lowpass_hz is None or pre_lp_f < source_lowpass_hz:
                    source_lowpass_hz = pre_lp_f
                if lowest_upstream_h_freq is None or pre_lp_f < lowest_upstream_h_freq:
                    lowest_upstream_h_freq = pre_lp_f
            if p_raw.is_file() and pre_lp is None and filt.get("h_freq") is None:
                high_bw_raw_node = node
            # Golden members reference original read-only continuous FIF/raw or pre-lowpass source
            if node.get("source_kind") == "golden" and pre_lp is None:
                high_bw_raw_node = node

    # Check if root node itself has raw continuous artifact & higher Nyquist (even if current job applied 30 Hz)
    root = chain[-1] if chain else None
    if root and high_bw_raw_node is None:
        root_cfg = root.get("config") or {}
        root_filt = root_cfg.get("filter") or {}
        im = root.get("input_manifest") or {}
        recs = im.get("records") or []
        if recs and Path(str(recs[0].get("path") or "")).is_file():
            pre_lp = recs[0].get("pre_filtered_h_freq")
            if pre_lp is None:
                probed_lp, probed_sf = _probe_source_lowpass(Path(str(recs[0].get("path"))))
                if probed_sf:
                    sfreq = max(sfreq, probed_sf)
                pre_lp = probed_lp
            if pre_lp is not None:
                pre_lp_f = float(pre_lp)
                if source_lowpass_hz is None or pre_lp_f < source_lowpass_hz:
                    source_lowpass_hz = pre_lp_f
                if lowest_upstream_h_freq is None or pre_lp_f < lowest_upstream_h_freq:
                    lowest_upstream_h_freq = pre_lp_f
            else:
                high_bw_raw_node = root
        elif root.get("source_kind") == "golden" and root_filt.get("h_freq") is None:
            high_bw_raw_node = root

    return {
        "has_ica": has_ica,
        "sfreq": sfreq,
        "lowest_upstream_h_freq": lowest_upstream_h_freq,
        "source_lowpass_hz": source_lowpass_hz,
        "has_high_bw_raw": high_bw_raw_node is not None,
        "root_node": root,
    }


def project_redacted_context(
    store,
    job_id: str,
    *,
    golden_store=None,
    cited_refs: list[dict] | None = None,
    default_channel: str = "Pz",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Project ONLY non-sensitive structural metadata & short-lived aliases for remote models."""
    chain = resolve_parent_lineage(store, job_id, workspace_store=store, golden_store=golden_store)
    has_epochs = bool(store.active_id(job_id, "epochs")) if job_id and store.exists(job_id) else False
    reviews = {r.gate: r for r in store.load_reviews(job_id)} if job_id and store.exists(job_id) else {}
    ep_rev = reviews.get("review_epochs")
    has_reviewed = bool(
        has_epochs
        and (
            (ep_rev and ep_rev.decision == "accept")
            or any((store.load_config(job_id) or {}).get("confirmed_intake") for _ in (1,))
        )
    )
    if ep_rev and ep_rev.decision in {"pending", "reject"}:
        has_reviewed = False
    plan = store.load_plan(job_id) if job_id and store.exists(job_id) else None
    has_erp = bool(plan and any(s.name == "compute_erp" for s in plan.steps)) or bool(
        store.exists(job_id) and any(a.kind == "evoked" for a in store.load_manifest(job_id).artifacts)
    )
    lin = _find_lineage_filter_state(chain, golden_store)
    cfg = store.load_config(job_id) or {}
    raw_channels: list[str] = []
    if has_epochs:
        try:
            from ..control.context import project

            raw_channels = list(project(store, job_id)[3].values())[:64]
        except Exception:
            raw_channels = []

    channel_map: dict[str, str] = {}
    rev_channel_map: dict[str, str] = {}
    safe_channels: list[str] = []
    ch_counter = 0
    for raw_ch in raw_channels:
        c_str = str(raw_ch or "").strip()
        if not c_str:
            continue
        if c_str.casefold() in _STANDARD_CHANNEL_SET:
            canon = _STANDARD_CHANNEL_SET[c_str.casefold()]
            safe_channels.append(canon)
        else:
            if c_str not in rev_channel_map:
                ch_counter += 1
                alias = f"channel_{ch_counter}"
                rev_channel_map[c_str] = alias
                channel_map[alias] = c_str
            safe_channels.append(rev_channel_map[c_str])

    def_ch_raw = str(default_channel or "Pz").strip()
    if def_ch_raw.casefold() in _STANDARD_CHANNEL_SET:
        safe_default_channel = _STANDARD_CHANNEL_SET[def_ch_raw.casefold()]
    elif def_ch_raw in rev_channel_map:
        safe_default_channel = rev_channel_map[def_ch_raw]
    elif def_ch_raw:
        ch_counter += 1
        safe_default_channel = f"channel_{ch_counter}"
        rev_channel_map[def_ch_raw] = safe_default_channel
        channel_map[safe_default_channel] = def_ch_raw
    else:
        safe_default_channel = "Pz"

    raw_conditions = sorted((cfg.get("confirmed_intake") or {}).get("conditions", {}).keys()) or ["Target", "NonTarget"]
    condition_map: dict[str, str] = {}
    safe_conditions: list[str] = []
    cond_counter = 0
    for raw_cond in raw_conditions:
        cond_str = str(raw_cond or "").strip()
        if not cond_str:
            continue
        if cond_str.casefold() in _SAFE_STANDARD_CONDITIONS:
            safe_conditions.append(_SAFE_STANDARD_CONDITIONS[cond_str.casefold()])
        else:
            cond_counter += 1
            alias = f"condition_{cond_counter}"
            condition_map[alias] = cond_str
            safe_conditions.append(alias)

    alias_map: dict[str, dict[str, Any]] = {
        "active": {
            "job_id": job_id,
            "store_root": str(store.root.resolve()),
            "channel_map": channel_map,
            "condition_map": condition_map,
        }
    }
    if cited_refs:
        cited = cited_refs[-1]
        alias_map["cited_1"] = {
            "job_id": cited.get("job_id") or job_id,
            "store_root": cited.get("store_root") or str(store.root.resolve()),
            "artifact_id": cited.get("artifact_id") or "",
            "channel_map": dict(channel_map),
            "condition_map": dict(condition_map),
        }

    caps = project_capabilities(
        {
            "has_epochs": has_epochs,
            "has_reviewed_epochs": has_reviewed,
            "has_erp": has_erp,
            "has_high_bw_raw": lin["has_high_bw_raw"],
        }
    )
    redacted = {
        "target_aliases": sorted(alias_map.keys()),
        "default_channel": safe_default_channel,
        "available_channels": safe_channels,
        "conditions": safe_conditions,
        "sfreq_hz": lin["sfreq"] or 256.0,
        "current_filter": cfg.get("filter") or {},
        "capabilities": caps,
    }
    assert_redacted_payload(redacted)
    return redacted, alias_map


_INTENT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_intent",
        "description": "Select at most ONE action from available capabilities or request clarification.",
        "parameters": {
            "type": "object",
            "properties": {
                "action_id": {"type": "string", "enum": sorted(ACTION_CAPABILITIES.keys()) + ["clarify"]},
                "target_ref": {"type": "string", "description": "Short alias such as 'active' or 'cited_1'."},
                "compute_params": {"type": "object"},
                "view_params": {"type": "object"},
                "clarify_options": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["action_id", "target_ref"],
            "additionalProperties": False,
        },
    },
}


def model_parse_intent(
    text: str,
    redacted_context: dict[str, Any],
    *,
    model_caller=None,
    alias_map: dict[str, dict[str, Any]] | None = None,
) -> Intent | dict[str, Any]:
    """Call OpenAI-compatible model with strictly redacted & allowlist-projected request (max 2 calls)."""
    assert_redacted_payload(redacted_context)
    projected_text = project_user_request(text, redacted_context, alias_map=alias_map)
    if not projected_text:
        raise IntentError("unprojectable_private_text", tr("未检测到允许发送的参数或视图指令，已保留在本地处理。"))

    caller = model_caller or llm.chat
    messages = [
        {
            "role": "system",
            "content": (
                "You map EEG follow-up requests to ONE structured intent using only allowed aliases "
                "(e.g., 'active', 'cited_1', 'channel_1', 'condition_1') and capabilities. Never invent raw paths or IDs."
            ),
        },
        {
            "role": "user",
            "content": json.dumps({"request": projected_text, "context": redacted_context}, ensure_ascii=False),
        },
    ]
    last_err = ""
    for _attempt in range(2):
        assert_redacted_payload({"messages": messages, "tools": [_INTENT_TOOL]})
        resp = caller(messages, tools=[_INTENT_TOOL], tool_choice={"type": "function", "function": {"name": "submit_intent"}})
        calls = resp.get("tool_calls") or []
        if len(calls) > 1:
            last_err = "Multiple tool calls rejected; request at most ONE action per turn."
            messages.append({"role": "user", "content": last_err})
            continue
        raw_args = {}
        if calls:
            fn = calls[0].get("function") or {}
            if fn.get("name") != "submit_intent":
                last_err = "Unexpected tool name."
                messages.append({"role": "user", "content": last_err})
                continue
            raw_args = json.loads(fn.get("arguments") or "{}")
        elif resp.get("content"):
            raw_args = json.loads(resp["content"])
        else:
            last_err = "Empty model response."
            messages.append({"role": "user", "content": last_err})
            continue
        aid = str(raw_args.get("action_id") or "")
        if aid == "clarify":
            return {"mode": "clarify", "options": raw_args.get("clarify_options") or []}
        if aid not in ACTION_CAPABILITIES:
            last_err = f"Unknown action_id: {aid}"
            messages.append({"role": "user", "content": last_err})
            continue
        tref = str(raw_args.get("target_ref") or "").strip()
        allowed_aliases = set(redacted_context.get("target_aliases") or [])
        if not tref or tref not in allowed_aliases:
            raise IntentError("invalid_target_ref", tr("模型返回了无效或未登记的目标别名，已中止操作，请明确目标对象。"))
        view_p = dict(raw_args.get("view_params") or {})
        comp_p = dict(raw_args.get("compute_params") or {})
        ret_ch = str(view_p.get("channel") or "").strip()
        if ret_ch.startswith("channel_"):
            allowed_ch = set(redacted_context.get("available_channels") or []) | {str(redacted_context.get("default_channel") or "")}
            if ret_ch not in allowed_ch:
                raise IntentError("invalid_target_ref", tr("模型返回了未登记的通道别名，已中止操作，请明确目标对象。"))
        ret_cond = str(comp_p.get("condition") or view_p.get("condition") or "").strip()
        if ret_cond.startswith("condition_") and ret_cond not in set(redacted_context.get("conditions") or []):
            raise IntentError("invalid_target_ref", tr("模型返回了未登记的条件别名，已中止操作，请明确目标对象。"))
        return Intent(
            action_id=aid,
            target_ref=tref,
            compute_params=comp_p,
            view_params=view_p,
            origin="model",
            raw_text=projected_text,
        )
    raise llm.LLMError(last_err or tr("模型未返回有效结构化动作"))


def compile_intent(
    intent: Intent,
    *,
    workspace,
    session_id: str,
    job_id: str,
    target_store=None,
    golden_store=None,
    alias_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Single shared compiler validating object requirements, lineage, and output payload."""
    if intent.action_id not in ACTION_CAPABILITIES:
        raise IntentError("unknown_action", tr("未注册的动作：{action}", action=intent.action_id))

    if alias_map is not None:
        if not intent.target_ref:
            raise IntentError("invalid_target_ref", tr("请先选定有效的执行记录"))
        if intent.target_ref not in alias_map:
            if intent.target_ref == "active" and not alias_map and not job_id and intent.action_id == "epoch_image":
                raise IntentError("missing_epochs_averaged_only", tr("当前对象没有单试次分段。仍可查看已有平均波。"))
            raise IntentError("invalid_target_ref", tr("请先选定有效的执行记录"))
        resolved_target = dict(alias_map[intent.target_ref] or {})
        eff_jid = str(resolved_target.get("job_id") or "")
        eff_store = resolve_store_for_spec(resolved_target, workspace.store, golden_store)
        raw_root = str(resolved_target.get("store_root") or "")
        if raw_root:
            cand_root = Path(raw_root).resolve()
            if target_store is not None and target_store.root.resolve() == cand_root:
                eff_store = target_store
            elif eff_store.root.resolve() != cand_root and cand_root.is_dir():
                from ..core.store import JobStore as _JobStore
                eff_store = _JobStore(cand_root)
    else:
        if not intent.target_ref or intent.target_ref != "active":
            raise IntentError("invalid_target_ref", tr("请先选定有效的执行记录"))
        eff_jid = str(job_id or "")
        eff_store = target_store or workspace.store
        if intent.action_id == "epoch_image" and (not eff_jid or not eff_store.exists(eff_jid)):
            raise IntentError("missing_epochs_averaged_only", tr("当前对象没有单试次分段。仍可查看已有平均波。"))

    if not eff_jid or not eff_store.exists(eff_jid):
        raise IntentError("invalid_target_ref", tr("请先选定有效的执行记录"))

    source_kind = "golden" if (golden_store is not None and eff_store.root.resolve() == golden_store.root.resolve()) else "workspace"
    cfg = eff_store.load_config(eff_jid) or {}
    subject_id = str((cfg.get("identity") or {}).get("subject_id") or "")

    target_meta = (alias_map.get(intent.target_ref) or {}) if alias_map is not None else {}
    channel_map = dict(target_meta.get("channel_map") or {})
    condition_map = dict(target_meta.get("condition_map") or {})

    def _resolve_channel(raw_ch: str, fallback: str = "Pz") -> str:
        c = str(raw_ch or fallback or "Pz").strip()
        if c.startswith("channel_"):
            if c not in channel_map:
                raise IntentError("invalid_target_ref", tr("未登记的通道别名：{ch}，请重新明确目标对象。", ch=c))
            return channel_map[c]
        return c

    raw_cond = str(intent.compute_params.get("condition") or intent.view_params.get("condition") or "").strip()
    if raw_cond.startswith("condition_") and raw_cond not in condition_map:
        raise IntentError("invalid_target_ref", tr("未登记的条件别名：{cond}，请重新明确目标对象。", cond=raw_cond))

    # 1. render_only: single-trial Pz heatmap
    if intent.action_id == "epoch_image":
        if not eff_store.active_id(eff_jid, "epochs"):
            raise IntentError(
                "missing_epochs_averaged_only",
                tr("当前对象没有单试次分段。仍可查看已有平均波。"),
            )
        from ..control.dispatcher import bind_record_action

        ch = _resolve_channel(intent.view_params.get("channel"), "Pz")
        binding = bind_record_action(eff_store, eff_jid, "epoch_image", {"channel": ch})
        binding["source_kind"] = source_kind
        binding["store_root"] = str(eff_store.root.resolve())
        binding["origin_session_id"] = session_id
        binding["view_spec"] = make_view_spec(view_type="epoch_image", channel=binding["params"]["channel"])
        return {"mode": "record_action", "binding": binding, "intent": intent.to_dict()}

    # 2. append_compute: Alpha wPLI (compute_params separated from view_params)
    if intent.action_id == "alpha_wpli":
        from ..control.dispatcher import bind_record_action

        if not eff_store.active_id(eff_jid, "epochs"):
            raise IntentError("missing_epochs", tr("当前对象缺少分段数据，无法追加 Alpha wPLI。"))
        binding = bind_record_action(eff_store, eff_jid, "alpha_wpli", {})
        ch = _resolve_channel(intent.view_params.get("channel"), "Pz")
        dmode = str(intent.view_params.get("display_mode") or "network")
        binding["source_kind"] = source_kind
        binding["store_root"] = str(eff_store.root.resolve())
        binding["origin_session_id"] = session_id
        binding["compute_params"] = {"band": "alpha", "fmin": 8.0, "fmax": 13.0}
        binding["view_spec"] = make_view_spec(
            view_type="connectivity",
            channel=ch,
            method="wpli",
            band="alpha",
            display_mode=dmode,
        )
        return {"mode": "record_action", "binding": binding, "intent": intent.to_dict()}

    # 3. fork_derive: switch to KDE aggregation
    if intent.action_id == "fork_kde":
        from ..application.derive import deep_merge, diff_dicts
        from ..application.record_patch import validate

        patch = {"erp": {"aggregator": "kde"}}
        validate(eff_store, eff_jid, cfg, patch)
        new_cfg = deep_merge(cfg, patch)
        changes = diff_dicts(cfg, new_cfg)
        if not changes:
            raise IntentError("no_op_patch", tr("当前版本已是 KDE 聚合"))
        ch = _resolve_channel(intent.view_params.get("channel"), "Pz")
        return {
            "mode": "fork_proposal",
            "base": eff_jid,
            "subject_id": subject_id,
            "patch": patch,
            "changes": changes,
            "compare": True,
            "ica_refit_required": False,
            "view_spec": make_view_spec(
                view_type="erp",
                channel=ch,
                conditions=["Target", "NonTarget"],
                contrast_direction="Target-NonTarget",
                branch="kde",
            ),
            "intent": intent.to_dict(),
        }

    # 4. fork_derive: low-pass filter (30 -> 40 Hz) with cross-store source check
    chain = resolve_parent_lineage(eff_store, eff_jid, workspace_store=workspace.store, golden_store=golden_store)
    lin = _find_lineage_filter_state(chain, golden_store)
    cur_filt = cfg.get("filter") or {}
    l_freq = float(intent.compute_params.get("l_freq") if intent.compute_params.get("l_freq") is not None else cur_filt.get("l_freq", 0.1))
    h_freq = float(intent.compute_params.get("h_freq") if intent.compute_params.get("h_freq") is not None else 40.0)
    sfreq = lin["sfreq"] or 256.0
    if not (0.0 <= l_freq < h_freq < sfreq / 2.0):
        raise IntentError(
            "invalid_filter_range",
            tr("带通须满足 0 ≤ 下限 < 上限 < 实际采样率的一半（当前 {sfreq} Hz）", sfreq=f"{sfreq:g}"),
        )
    src_lp = lin.get("source_lowpass_hz")
    if src_lp is not None and h_freq > float(src_lp) + 1e-3 and not lin["has_high_bw_raw"]:
        raise IntentError(
            "missing_high_bandwidth_raw",
            tr(
                "当前链路已存在 {prev} Hz 低通且无更宽带原始连续记录，无法恢复到 {target} Hz。",
                prev=f"{float(src_lp):g}",
                target=f"{h_freq:g}",
            ),
        )
    if (cur_filt.get("h_freq") is not None and h_freq > float(cur_filt["h_freq"])) and not lin["has_high_bw_raw"]:
        raise IntentError(
            "missing_high_bandwidth_raw",
            tr(
                "当前链路已存在 {prev} Hz 低通且无更宽带原始连续记录，无法恢复到 {target} Hz。",
                prev=f"{float(cur_filt['h_freq']):g}",
                target=f"{h_freq:g}",
            ),
        )
    from ..application.derive import deep_merge, diff_dicts

    patch = {"filter": {"l_freq": l_freq, "h_freq": h_freq}}
    new_cfg = deep_merge(cfg, patch)
    changes = diff_dicts(cfg, new_cfg)
    if not changes:
        raise IntentError("no_op_patch", tr("带通参数与当前版本一致，无需派生"))
    return {
        "mode": "fork_proposal",
        "base": eff_jid,
        "subject_id": subject_id,
        "patch": patch,
        "changes": changes,
        "compare": True,
        "ica_refit_required": bool(lin["has_ica"]),
        "warnings": [tr("修改滤波截止频率将从预处理起重新滤波并重拟 ICA")] if lin["has_ica"] else [],
        "view_spec": make_view_spec(view_type="erp", channel=_resolve_channel(intent.view_params.get("channel"), "Pz")),
        "intent": intent.to_dict(),
    }
