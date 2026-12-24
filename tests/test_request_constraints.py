"""Request-constraint coverage (V3 batch 2): extraction, proposal gating, verifier gap.

References the shared wording from the acceptance report; assertions drive on
generic fields and structured receipts, not on specific test ids or paths.
"""
from __future__ import annotations

import pytest

from eeg_harness.agent import llm
from eeg_harness.application.cohort_state import ensure_cohort_state
from eeg_harness.cli import _service
from eeg_harness.runtime import request_constraints as rc
from eeg_harness.runtime.guards import GuardError
from eeg_harness.runtime.turn_tools import TurnTools
from eeg_harness.runtime.verifier import research_goal
from test_minimal_cost_rework import _make_erp_fif, _run_completed_wideband_erp_job

COMPOUND = "两个任务都统计 Cz 和 Pz，图只画 Cz。只把 1-back 的 P300 窗改成 300–500 ms，另一项照旧，先别导脚本。"


def _run_mounted(ws, sid, mid, tmp_path):
    raw_g = _make_erp_fif(tmp_path / "data" / "gonogo" / "S03" / "s03-raw.fif", seed=3)
    raw_1 = _make_erp_fif(tmp_path / "data" / "1back" / "S27" / "s27-raw.fif", seed=4)
    ws.sessions.update_draft(sid, input=str(tmp_path / "data"), worklist_paths=[str(raw_g), str(raw_1)])
    j_g = _run_completed_wideband_erp_job(ws, sid, raw_g, "S03", "gonogo", mid)
    j_1 = _run_completed_wideband_erp_job(ws, sid, raw_1, "S27", "1back", mid)
    ensure_cohort_state(ws, sid)
    return raw_g, raw_1, j_g, j_1


def test_extract_compound_constraints_cover_all_explicit_items():
    ctx = {"tasks": ["1back", "gonogo"], "channels": ["Cz", "Pz", "C3", "C4"]}
    got = rc.extract_constraints(COMPOUND, ctx)
    fields = {(c["field"], c["op"]) for c in got["constraints"]}
    assert ("stats.channels", "contains_all") in fields
    assert ("display.channels", "ordered") in fields
    assert ("metrics.window_s", "replace_one") in fields
    assert ("metrics.windows", "preserve") in fields
    assert ("delivery.mne_script", "forbid_create") in fields

    stats = next(c for c in got["constraints"] if c["field"] == "stats.channels")
    assert stats["value"] == ["Cz", "Pz"] and stats["tasks"] == ["1back", "gonogo"]
    display = next(c for c in got["constraints"] if c["field"] == "display.channels")
    assert display["value"] == ["Cz"]
    window = next(c for c in got["constraints"] if c["field"] == "metrics.window_s")
    assert window["tasks"] == ["1back"] and window["name"] == "P300"
    assert window["value"] == pytest.approx([0.3, 0.5])
    preserve = next(c for c in got["constraints"] if c["field"] == "metrics.windows")
    assert preserve["tasks"] == ["gonogo"]


def test_channel_tokens_are_whole_words_and_order_is_kept():
    ctx = {"tasks": ["1back"], "channels": ["Cz", "C3", "C33", "C4"]}
    got = rc.extract_constraints("图按 C4、C3 的顺序画，统计只看 C3", ctx)
    display = next(c for c in got["constraints"] if c["field"] == "display.channels")
    assert display["value"] == ["C4", "C3"]
    stats = next(c for c in got["constraints"] if c["field"] == "stats.channels")
    assert stats["value"] == ["C3"] and stats["op"] == "exact_set"


def test_compare_reports_missing_channel_and_forbidden_script():
    ctx = {"tasks": ["1back", "gonogo"], "channels": ["Cz", "Pz"]}
    got = rc.extract_constraints(COMPOUND, ctx)
    projection = dict(
        tasks=["1back", "gonogo"],
        stats_channels={"1back": ["Cz"], "gonogo": ["Cz"]},
        display_channels=["Cz"],
        metric_windows={"1back": {"P300": [0.3, 0.5]}, "gonogo": {"early": [0, 0.3]}},
        deliveries={"mne_script": "pending"},
        requested_deliverables=["mne_script"],
    )
    issues = rc.compare_constraints(got, projection)
    missing = {(i["field"], i.get("task"), tuple(i.get("missing") or ())) for i in issues}
    assert ("stats.channels", "1back", ("Pz",)) in missing
    assert ("stats.channels", "gonogo", ("Pz",)) in missing
    assert ("delivery.mne_script", None, ("not_requested",)) in missing


def test_patch_window_constraints_reject_partial_or_cross_task_plan(tmp_path):
    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    mid = ws.sessions.add_message(sid, "user", "双任务 ERP")["message_id"]
    _run_mounted(ws, sid, mid, tmp_path)

    tools = TurnTools(ws, sid, "只把 1-back 的 P300 窗改成 300–500 ms，另一项照旧", mid)
    assert any(c["field"] == "metrics.window_s" for c in tools.constraints["constraints"])
    # Complete replacement map: only the named window changed, other windows kept.
    good = {"metric_windows": {"early": [0.0, 0.3], "late": [0.3, 0.6], "P300": [0.3, 0.5]}}

    # Wrong task: targeting the other task violates the explicit 1-back scope and preserve rule.
    with pytest.raises(GuardError, match="request_coverage_mismatch") as bad_task:
        tools.propose_pipeline("task", "patch", good, target_tasks=["gonogo"])
    assert bad_task.value.receipt["error_code"] == "request_coverage_mismatch"
    assert any(i.get("task") == "gonogo" for i in bad_task.value.receipt["issues"])
    assert not tools.ctrl.snapshot().get("followup_proposal")

    # Incomplete replacement map: dropping the untouched named windows is rejected.
    partial = {"metric_windows": {"P300": [0.3, 0.5]}}
    with pytest.raises(GuardError, match="request_coverage_mismatch") as partial_error:
        tools.propose_pipeline("task", "patch", partial, target_tasks=["1back"])
    assert any("unchanged:" in (i.get("missing") or [""])[0]
               for i in partial_error.value.receipt["issues"])
    assert not tools.ctrl.snapshot().get("followup_proposal")

    # Correct local patch is accepted and only the target task is targeted.
    tools.propose_pipeline("task", "patch", good, target_tasks=["1back"])
    proposal = tools.ctrl.snapshot()["followup_proposal"]
    assert proposal["args"]["patch"]["metric_windows"] == good["metric_windows"]
    assert set(proposal["jobs"]) and all(
        ws.store.load_config(j).get("task") == "1back" for j in proposal["jobs"])


def test_compose_rejects_first_proposal_missing_channel_then_accepts_repair(tmp_path, monkeypatch):
    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    raw_g = _make_erp_fif(tmp_path / "data" / "gonogo" / "S03" / "s03-raw.fif", seed=3)
    raw_1 = _make_erp_fif(tmp_path / "data" / "1back" / "S27" / "s27-raw.fif", seed=4)
    ws.sessions.update_draft(sid, input=str(tmp_path / "data"), worklist_paths=[str(raw_g), str(raw_1)])
    mid = ws.sessions.add_message(sid, "user", "双任务 ERP")["message_id"]
    base = TurnTools(ws, sid, "双任务 ERP", mid)
    subjects = [dict(subject=r["subject_handle"], tasks=[dict(task=r["task_hint"], record=r["record"],
                event_map={"target": ["11"], "standard": ["22"]})]) for r in base.records]
    base.configure_study(subjects=subjects)

    tools = TurnTools(ws, sid, COMPOUND, mid)
    spec = dict(analysis_goal="erp",
                preprocess={"filter": {"l_freq": 0.1, "h_freq": 30.0}, "reference": "average"},
                epoching={"enabled": True, "tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
                deliverables=["erp_figures", "stats_table"],
                study_report={"channels": ["Cz"], "conditions": ["target", "standard"],
                              "windows": {"P300": [0.3, 0.5]}},
                plot_options={"channels": ["Cz"]})
    with pytest.raises(GuardError, match="request_coverage_mismatch") as missing:
        tools.propose_pipeline("cohort", "compose", dict(spec))
    issues = missing.value.receipt["issues"]
    assert {i["field"] for i in issues} == {"stats.channels"}
    assert all(i["missing"] == ["Pz"] for i in issues)
    assert not tools.ctrl.snapshot().get("proposed_plan")

    repaired = dict(spec, study_report={"channels": ["Cz", "Pz"], "conditions": ["target", "standard"],
                                        "windows": {"P300": [0.3, 0.5]}})
    tools.propose_pipeline("cohort", "compose", repaired)
    pending = tools.ctrl.snapshot()["proposed_plan"]
    assert pending["spec"]["study_report"]["channels"] == ["Cz", "Pz"]
    assert tools.ctrl.snapshot().get("phase") == "awaiting_plan_confirm"
    assert tools.mode == "awaiting_plan_confirm"


def test_display_constraint_rejects_extra_channel_and_verifier_flags_requirement(tmp_path):
    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    mid = ws.sessions.add_message(sid, "user", "双任务 ERP")["message_id"]
    _run_mounted(ws, sid, mid, tmp_path)

    tools = TurnTools(ws, sid, "图只画 Cz", mid)
    with pytest.raises(GuardError, match="request_coverage_mismatch") as extra:
        tools.update_deliverables({}, {"channels": ["Cz", "Pz"]})
    assert any(i["field"] == "display.channels" for i in extra.value.receipt["issues"])
    assert not ws.sessions.get(sid)["draft"].get("plot_options")

    receipt = tools.update_deliverables({}, {"channels": ["Cz"]})
    assert receipt["plot_options"]["channels"] == ["Cz"]

    # Verifier: a stored requirement that the accepted state does not cover is a gap.
    tools.ctrl.change("runtime.request_constraints", lambda s, _: s.update(
        request_constraints={"version": 1, "constraints": [
            {"field": "display.channels", "op": "ordered", "value": ["Cz", "Pz"], "source": "user_declared"}]}))
    goal = research_goal(ws, sid)
    assert goal["request_coverage"] and not goal["request_coverage"]["complete"]
    assert "request_coverage_mismatch" in goal["gaps"]
