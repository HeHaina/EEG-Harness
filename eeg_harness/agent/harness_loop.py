# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..i18n import tr


def build_working_context(
    workspace,
    session_id: str,
    active_job_id: str | None = None,
    viewing_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造严格脱敏的会话工作记忆快照（控制在 ~600 tokens 内，不含真实姓名/电压/绝对路径）。"""
    session = workspace.sessions.get(session_id)
    store = workspace.store
    ids = [
        r["job_id"]
        for r in session["runs"]
        if re.fullmatch(r"JOB-[0-9a-fA-F]{1,32}", r["job_id"])
    ]
    if active_job_id and active_job_id not in ids:
        raise ValueError(tr("请选择当前对话中的执行"))
    active = None
    if active_job_id:
        snap = store.snapshot(active_job_id)
        cfg = snap.get("config") or {}
        n = (cfg.get("ica") or {}).get("n_components")
        active = {
            "job_id": active_job_id,
            "state": (
                snap["job"]["state"]
                if snap["job"]["state"]
                in {
                    "created",
                    "running",
                    "awaiting_review",
                    "completed",
                    "cancelled",
                    "failed",
                }
                else "unknown"
            ),
            "ica_components": n if type(n) in (int, float) else None,
            "reference_stage": (
                cfg.get("reference_stage")
                if cfg.get("reference_stage") in ("pre_ica", "post_ica")
                else None
            ),
            "artifacts": [
                {"id": a["artifact_id"], "kind": a["kind"]}
                for a in snap["manifest"]["artifacts"][-8:]
                if not a["meta"].get("superseded")
                and re.fullmatch(r"ART-[a-fA-F0-9]{1,32}", a["artifact_id"])
                and a["kind"]
                in {
                    "epochs",
                    "raw",
                    "evoked",
                    "metrics",
                    "table",
                    "ica_fit",
                    "figure",
                    "comparison",
                }
            ],
        }
    target = next(
        (
            a
            for a in (active or {}).get("artifacts", [])
            if a["id"] == (viewing_target or {}).get("id")
        ),
        None,
    )
    return {"active_job": active, "recent_runs": ids[-8:], "viewing_target": target}


def search_eeh_docs(
    query: str, root: Path | None = None, limit: int = 3
) -> list[dict[str, str]]:
    """只读检索本地 docs/ 与 skills/，让回答严格忠于软件真实功能。"""
    base = root or Path(__file__).resolve().parents[2]
    tokens = [t.casefold() for t in query.split() if len(t.strip()) >= 2]
    hits = []
    for folder in (base / "docs", base / "eeg_harness" / "skills"):
        if not folder.is_dir():
            continue
        for md in folder.rglob("*.md"):
            text = md.read_text(encoding="utf-8", errors="ignore")
            low = text.casefold()
            score = sum(low.count(tok) for tok in tokens) if tokens else 0
            if score > 0:
                hits.append((score, md.name, text[:900]))
    hits.sort(key=lambda x: x[0], reverse=True)
    return [{"doc": name, "excerpt": excerpt} for _, name, excerpt in hits[:limit]]


def classify(text):
    import re

    from ..application.record_patch import parse
    if parse(text):
        return "propose_fork_patch"
    t = text.strip()
    if (re.search(r"\bdifference\s+wave\b", t, re.I)
            and re.search(r"\bsignifican(?:ce|t)\b", t, re.I)
            and not re.search(r"\d+\s*ms\b", t, re.I)):
        return "clarify"
    if re.search(r"\b(?:which|what)\s+(?:step|components?)\b.{0,48}\b(?:stop|stopped|removed)\b", t, re.I):
        return "diagnose_job"
    if re.search(r"\b(?:how|why)\b.{0,80}\b(?:event pairing|ICLabel)\b", t, re.I):
        return "search_eeh_docs"
    if re.search(r"\bcompare\b.{0,40}\b(?:previous|prior|last)\s+(?:run|version)\b", t, re.I):
        return "compare_runs"
    if re.search(r"\b(?:list|show|available|query)\b.{0,32}\b(?:plugins|capabilities)\b", t, re.I):
        return "list_capabilities"
    if re.search(r"\b(?:search|find|read|show)\b.{0,32}\b(?:docs|documentation|manual)\b", t, re.I):
        return "search_eeh_docs"
    if re.search(r"\b(?:diagnose|inspect)\b.{0,32}\b(?:job|run|task)\b", t, re.I):
        return "diagnose_job"
    if re.search(r"\bcompare\s+(?:the\s+)?(?:two\s+)?(?:runs|versions)\b", t, re.I):
        return "compare_runs"
    if re.search(r"\b(?:set|change)\b.{0,24}\bICA\b.{0,24}\bcomponents?\b|\breference\b.{0,20}\b(?:before|after)\s+ICA\b", t, re.I):
        return "propose_fork_patch"
    if (
        ("显著" in t or "显著性" in t)
        and "差异波" in t
        and not re.search(r"\d+\s*(?:ms|毫秒)", t, re.I)
    ):
        return "clarify"
    if any(x in t for x in ("有哪些插件","可用插件","有哪些功能")): return "list_capabilities"
    if any(x in t for x in ("怎么填", "帮助文档", "查文档", "为什么提示")):
        return "search_eeh_docs"
    if any(x in t for x in ("诊断执行", "停在哪", "丢了多少", "删了哪些", "删了什么","为什么停","停在哪里")):
        return "diagnose_job"
    if any(
        x in t for x in ("其他不变", "其它不变", "改成", "派生", "沿用上一版", "改为")
    ):
        return "propose_fork_patch"
    if re.search(r"对比两版|比较两版|跟上一版比|对比执行|跟刚才那版比", t):
        return "compare_runs"
    return None


def patch_for(text):
    import re
    from ..application.derive import validate_patch

    from ..application.record_patch import parse
    if (explicit := parse(text)) is not None:
        return explicit
    patch = {}
    english_ica = re.search(r"\b(?:set|change)\s+(?:the\s+)?ICA\s+components?\s+(?:to\s+)?(\d+(?:\.\d+)?)(%?)(?![\w.])", text, re.I)
    english_stage = list(re.finditer(r"\breference\s+(before|after)\s+ICA\b", text, re.I))
    if english_ica or english_stage:
        remainder = text
        for match in sorted(([english_ica] if english_ica else []) + english_stage, key=lambda item: item.start(), reverse=True):
            remainder = remainder[:match.start()] + " " + remainder[match.end():]
        remainder = re.sub(r"\b(?:and|then|keep|all|other|others|unchanged|the)\b|[\s,;.!]", "", remainder, flags=re.I)
        if remainder or len(english_stage) > 1:
            raise ValueError(tr("还有未识别的要求；为避免只改一半，未创建执行。请分别说明要改的参数。"))
        if english_ica:
            value, percent = english_ica.groups()
            patch["ica"] = {"n_components": float(value) / 100 if percent else float(value) if "." in value else int(value)}
        if english_stage:
            patch["reference_stage"] = "pre_ica" if english_stage[0][1].lower() == "before" else "post_ica"
        validate_patch(patch)
        return patch
    num = re.search(
        r"(?:成分数?|ICA)\s*(?:数)?\s*(?:改[为成]|设为|用)?\s*(\d+(?:\.\d+)?)\s*([%％]?)",
        text,
        re.I,
    )
    if re.search(r"(?:不要|别|不改|不要改|还是|或者)", text):
        raise ValueError(tr("参数要求可能含否定或多个备选，请明确唯一改动。"))
    # Only commit a fully understood request. An unknown extra clause might be
    # another requested change; never silently keep only the ICA part.
    residue = text
    if num:
        residue = text[: num.start()] + text[num.end() :]
    residue = re.sub(
        r"参考(?:时机)?(?:放在|放|置于|在|改到|改为)?\s*ICA\s*(?:之前|之后|前面|后面|前|后)|pre_ica|post_ica",
        "",
        residue,
        flags=re.I,
    )
    residue = re.sub(
        r"JOB-[a-zA-Z0-9]+|其他不变|其它不变|其余不变|跟|与|和|对比|比较|比一下|那版|这版|上一版|当前版|刚才|方差|解释率|把|请|再|的|ICA|成分数|派生|沿用|[，,。；;：:\s]",
        "",
        residue,
        flags=re.I,
    )
    if residue:
        raise ValueError(
            tr("还有未识别的要求；为避免只改一半，未创建执行。请分别说明要改的参数。")
        )
    if num:
        x, percent = num.groups()
        patch["ica"] = {
            "n_components": (
                float(x) / 100 if percent else float(x) if "." in x else int(x)
            )
        }
    if "pre_ica" in text or re.search(r"参考.{0,7}ICA\s*(?:之)?前", text, re.I):
        patch["reference_stage"] = "pre_ica"
    if "post_ica" in text or re.search(r"参考.{0,7}ICA\s*(?:之)?后", text, re.I):
        if "reference_stage" in patch: raise ValueError(tr("参考时机冲突，请选定一个。"))
        patch["reference_stage"] = "post_ica"
    if re.search("滤波|降采样|FastICA|Infomax|阈值|事件映射|窗口", text, re.I):
        raise ValueError(tr("检测到其他参数要求；请在配置页逐项核对，未生成部分补丁。"))
    validate_patch(patch)
    return patch


def harness_turn(workspace, sid, jid, text, use_model=False, viewing_target=None):
    import re
    from ..application.derive import compare_runs, deep_merge, diff_dicts
    from ..report.facts import build_execution_facts

    tool = classify(text)
    if not tool and use_model and jid:
        from .model_proposal import projected_request
        if projected_request(text):
            tool = "propose_fork_patch"
    if not tool:
        return None
    ctx = build_working_context(workspace, sid, jid, viewing_target)
    if tool=="list_capabilities":
        from ..plugins import plugin_manifests
        return {"reply":[{"name":p["name"],"status":p["status"]} for p in plugin_manifests()]}
    if tool == "clarify":
        return {"reply": tr("请明确要比较的条件、电极与时间窗；尚未创建统计任务。")}
    if tool == "search_eeh_docs":
        terms = (
            " ".join(re.findall(r"[A-Za-z_][\w-]*|配对|事件|量表|参考", text, re.ASCII))
            or text
        )
        return {"reply": search_eeh_docs(terms) or tr("本地说明中未找到匹配项。")}
    if not jid:
        raise ValueError(tr("先在执行下拉框选定基准版本"))
    requested = re.findall(r"JOB-[a-zA-Z0-9]+", text)
    jobs = [r["job_id"] for r in workspace.sessions.get(sid)["runs"]]
    if any(j not in jobs for j in requested):
        raise ValueError(tr("执行不属于本对话"))
    if tool == "compare_runs":
        parent = workspace.store.load_plan(jid).parsed.get("forked_from")
        pair = list(
            dict.fromkeys(
                requested
                if len(requested) >= 2
                else requested + [jid] if requested else [jid, parent]
            )
        )
        if len(pair) != 2 or not all(j in jobs for j in pair):
            raise ValueError(tr("请明确要比较的两个 JOB 编号。"))
        return {"reply": compare_runs(workspace.store, *pair)}
    if requested and requested != [jid]:
        raise ValueError(tr("请求编号与当前选择不同，请先切换基准执行"))
    if tool == "diagnose_job":
        snap = workspace.store.snapshot(jid)
        return {
            "reply": {
                "facts": build_execution_facts(workspace.store, jid),
                "error": snap["job"].get("error"),
                "step": snap["job"].get("current_step"),
                "warnings": [
                    e["detail"]
                    for e in snap["events"]
                    if e["action"].startswith("preflight.")
                ],
            }
        }
    try:
        patch = patch_for(text)
    except ValueError:
        if not use_model:
            raise
        from .model_proposal import proposal
        patch = proposal(ctx, text)
    cfg = workspace.store.load_config(jid)
    if not cfg:
        raise ValueError(tr("当前执行没有冻结配置"))
    from ..application.record_patch import validate
    validate(workspace.store, jid, cfg, patch)
    diff = diff_dicts(cfg, deep_merge(cfg, patch))
    if not diff:
        raise ValueError(tr("这些参数已经生效，无须派生"))
    return {
        "base": jid,
        "patch": patch,
        "changes": diff,
        "compare": bool(re.search("比|对照|compare", text, re.I) or "erp" in patch),
    }


