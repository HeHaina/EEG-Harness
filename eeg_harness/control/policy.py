# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Policy uses confirmed facts only. Skill prose is never an input."""

import math
from ..core.objects import object_hash

ERP = "erp_difference"


def decision(state, **detail):
    return {"state": state, **detail}


def decide(c, action, params, expected=None):
    if expected is not None and expected != c["refs"]:
        return decision("stale_input", expected_refs=expected, current_refs=c["refs"])
    if action == "inspect_input":
        return decision("ready")
    if action == "study_stats":
        if c.get("stale"):
            return decision("stale_input", current_refs=c["refs"])
        if "checks" in c:
            if c["duplicate_count"]:
                return decision("missing_params", missing=["resolve_duplicate_records"])
            checks = c["checks"]
            if not checks:
                return decision("missing_params", missing=["design_check"])
            if len(checks) != 1:
                return decision(
                    "missing_params",
                    missing=["select_design_check"],
                    candidates=list(checks),
                )
            cid, item = next(iter(checks.items()))
            rv = item["reviews"]
            if (
                item["verdict"] == "ok"
                and len(rv) == 1
                and rv[0]["decision"] == "accept"
            ):
                return decision(
                    "ready",
                    check_id=cid,
                    review_id=rv[0]["review_id"],
                    route="study_workbench",
                )
            return decision(
                "awaiting_review",
                check_id=cid,
                review_id=rv[-1]["review_id"] if rv else cid,
                prior_decisions=[r["decision"] for r in rv],
                route="study_workbench",
            )
        r = c.get("reviews", {}).get("stats_decisions") or {}
        return decision(
            "awaiting_review",
            review_id=r.get("review_id"),
            decision=r.get("decision"),
            requires="study_design_check_and_matching_RV",
            route="study_workbench",
        )
    if action not in {ERP, "extract_erp", "resting_psd", "inspect_mapping"}:
        raise ValueError("unknown action")
    if not c["refs"].get("epochs_id"):
        return decision("missing_params", missing=["epochs"])
    if action != "resting_psd" and not c["has_mapping"]:
        r = c["reviews"].get("review_intake", {})
        return decision(
            "missing_params",
            missing=["confirmed_event_mapping"],
            review_id=r.get("review_id"),
        )
    if action == "inspect_mapping":
        return decision("ready")
    for g in ("review_ica", "review_eog", "review_intake"):
        r = c["reviews"].get(g, {})
        if r.get("decision") in ("pending", "reject"):
            return decision(
                "awaiting_review", review_id=r["review_id"], decision=r["decision"]
            )
    if not c["epoch_reviewed"] or c["job_state"] == "running":
        r = c["reviews"].get("review_epochs", {})
        if r.get("decision") not in ("pending", "reject"):
            r = {}
        return decision(
            "awaiting_review",
            review_id=r.get("review_id") or "REVIEW-" + c["binding"][:24],
            decision=r.get("decision", "pending"),
        )
    if action != ERP:
        return decision("ready", route="study_workbench")
    if not isinstance(params, dict) or set(params) - {
        "conditions",
        "channel",
        "window_ms",
    }:
        raise ValueError("invalid arguments")
    pair = params.get("conditions")
    ch = params.get("channel")
    win = params.get("window_ms")
    missing = []
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(not isinstance(k, str) or k not in c["conditions"] for k in pair)
        or pair[0] == pair[1]
    ):
        missing.append("ordered_conditions")
    if not isinstance(ch, str) or ch not in c["channels"]:
        missing.append("channel")
    if not (
        isinstance(win, list)
        and len(win) == 2
        and all(type(x) in (int, float) and math.isfinite(x) for x in win)
        and c["time_ms"][0] - 1e-7 <= win[0] < win[1] <= c["time_ms"][1] + 1e-7
    ):
        missing.append("window_ms")
    return (
        decision(
            "missing_params",
            missing=missing,
            candidates={k: c[k] for k in ("conditions", "channels", "time_ms")},
        )
        if missing
        else decision("ready")
    )


def available_actions(c, params=None, expected_refs=None):
    names = (
        ["study_stats"]
        if "study_id" in c["refs"]
        else [
            "inspect_input",
            "inspect_mapping",
            "extract_erp",
            ERP,
            "resting_psd",
            "study_stats",
        ]
    )
    return {
        name: {
            **decide(c, name, params or {}, expected_refs),
            "external_submit": name == ERP,
        }
        for name in names
    }
