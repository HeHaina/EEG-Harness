"""V3.1 correctness regressions: cross-turn constraints, per-slot scope,
heterogeneous group windows, confirmation binding, and artifact semantics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from shutil import copytree

import pytest

from eeg_harness.agent import llm
from eeg_harness.agent.orchestrator import run_chat_turn
from eeg_harness.application.cohort_state import ensure_cohort_state
from eeg_harness.cli import _service
from eeg_harness.core.objects import sha256_file
from eeg_harness.export.tables import deliver_study_report
from eeg_harness.runtime import request_constraints as rc
from eeg_harness.runtime.agent_loop import confirm_plan
from eeg_harness.runtime.cohort_gates import confirm_stats_gate, ensure_stats_gate
from eeg_harness.runtime.coordinator import SessionCoordinator
from eeg_harness.runtime.feature_delivery import materialize as materialize_features
from eeg_harness.runtime.followup import turn as followup_turn
from eeg_harness.runtime.guards import GuardError, check_authority
from eeg_harness.runtime.turn_tools import TurnTools
from eeg_harness.runtime.verifier import research_goal
from test_interaction_contracts import make_raw, process, setup_study, sign
from test_minimal_cost_rework import _make_erp_fif, _run_completed_wideband_erp_job


def _setup_dual_task(tmp_path):
    store, ws = _service(tmp_path / "ws")
    sid = ws.sessions.create()["session_id"]
    raw_g = _make_erp_fif(tmp_path / "data" / "gonogo" / "S03" / "s03-raw.fif", seed=3)
    raw_1 = _make_erp_fif(tmp_path / "data" / "1back" / "S27" / "s27-raw.fif", seed=4)
    ws.sessions.update_draft(sid, input=str(tmp_path / "data"), worklist_paths=[str(raw_g), str(raw_1)])
    mid = ws.sessions.add_message(sid, "user", "双任务 ERP")["message_id"]
    j_g = _run_completed_wideband_erp_job(ws, sid, raw_g, "S03", "gonogo", mid)
    j_1 = _run_completed_wideband_erp_job(ws, sid, raw_1, "S27", "1back", mid)
    ensure_cohort_state(ws, sid)
    ctrl = SessionCoordinator(ws, sid)
    ctrl.change("runtime.enabled", lambda s, _: s.update(planner_version=3))
    return ws, sid, j_g, j_1


def _study_jobs(tmp_path, subjects_and_windows, *, channels=("Cz", "Pz")):
    mapping = {"match": ["11"], "other": ["22"]}
    paths, tasks = [], []
    for idx, (subj, task, _) in enumerate(subjects_and_windows):
        paths.append(
            make_raw(
                tmp_path / "inputs" / f"{subj}_{task}",
                idx + 1,
                ["C3", "C4", "Cz", "Pz", "Fz", "Oz"],
                ["eeg"] * 6,
                [11, 22] * 6,
            )
        )
        tasks.append((subj, task, mapping))
    params = {
        "epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0]},
        "study_report": {
            "channels": list(channels),
            "conditions": ["match", "other"],
            "windows": {"P300": [0.3, 0.5]},
        },
    }
    ws, sid, jobs, _ = setup_study(tmp_path, paths, tasks, params)
    for jid, (_, _, windows) in zip(jobs, subjects_and_windows):
        cfg = ws.store.load_config(jid)
        cfg["study_report"] = {
            **cfg["study_report"],
            "windows": windows,
        }
        ws.store.save_config(jid, cfg)
        process(ws, sid, jid)
        sign(ws, sid, jid, "review_epochs")
        sign(ws, sid, jid, "stats_decisions")
    return ws, sid, jobs


# ---------------------------------------------------------------------------
# 1. Cross-turn constraint ledger & generalization hygiene
# ---------------------------------------------------------------------------

def test_cross_turn_ledger_inherits_overrides_revokes_and_clears_on_mount(tmp_path, monkeypatch):
    ws, sid, _, _ = _setup_dual_task(tmp_path)
    monkeypatch.setattr(llm, "is_configured", lambda: True)

    t1 = "两项任务都统计 Cz 和 Pz，图只画 Cz，先别导脚本。"
    t2 = "只把 1-back 的 P300 窗换成 300–500 ms，另一项照旧。"
    t3 = "继续。"
    t4 = "图改成画 Pz。"
    t5 = "现在可以导脚本。"

    replies = iter([
        {"tool_calls": [{"function": {"name": "update_deliverables",
                                      "arguments": json.dumps({"changes": {}, "plot_options": {"channels": ["Cz"]}})}}]},
        {"content": "已记录第一轮要求。"},
        {"tool_calls": [{"function": {"name": "propose_pipeline",
                                      "arguments": json.dumps({
                                          "scope": "task", "mode": "patch", "target_tasks": ["1back"],
                                          "spec_or_patch": {"metric_windows": {"early": [0.0, 0.3], "late": [0.3, 0.6], "P300": [0.3, 0.5]}},
                                      })}}]},
        {"content": "已记录第二轮改窗要求。"},
        {"content": "继续按已有约束处理。"},
        {"tool_calls": [{"function": {"name": "update_deliverables",
                                      "arguments": json.dumps({"changes": {}, "plot_options": {"channels": ["Pz"]}})}}]},
        {"content": "已将绘图通道改为 Pz。"},
        {"tool_calls": [{"function": {"name": "update_deliverables",
                                      "arguments": json.dumps({"changes": {"mne_script": "pending"}})}}]},
        {"content": "已允许并登记脚本导出。"},
    ])
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: next(replies))

    r1 = run_chat_turn(ws, sid, t1, use_model=True)
    r2 = run_chat_turn(ws, sid, t2, use_model=True)
    r3 = run_chat_turn(ws, sid, t3, use_model=True)

    ledger = SessionCoordinator(ws, sid).snapshot().get("request_constraints") or {}
    assert ledger.get("version") == 2
    items = ledger.get("constraints") or []
    by_field = {}
    for item in items:
        by_field.setdefault(item["field"], []).append(item)

    assert "stats.channels" in by_field
    assert by_field["stats.channels"][0]["value"] == ["Cz", "Pz"]
    assert by_field["stats.channels"][0]["source_turn_id"] == r1["user_message_id"]
    assert by_field["stats.channels"][0]["inherited"] is True

    assert "display.channels" in by_field
    assert by_field["display.channels"][0]["value"] == ["Cz"]
    assert by_field["display.channels"][0]["source_turn_id"] == r1["user_message_id"]
    assert by_field["display.channels"][0]["inherited"] is True

    assert "delivery.mne_script" in by_field
    assert by_field["delivery.mne_script"][0]["op"] == "forbid_create"
    assert by_field["delivery.mne_script"][0]["source_turn_id"] == r1["user_message_id"]
    assert by_field["delivery.mne_script"][0]["inherited"] is True

    win = by_field["metrics.window_s"][0]
    assert win["tasks"] == ["1back"] and win["name"] == "P300" and win["value"] == pytest.approx([0.3, 0.5])
    assert win["source_turn_id"] == r2["user_message_id"]
    assert win["inherited"] is True

    pres = by_field["metrics.windows"][0]
    assert pres["tasks"] == ["gonogo"] and pres["op"] == "preserve"
    assert pres["source_turn_id"] == r2["user_message_id"]
    assert pres["inherited"] is True
    assert r3["ok"] is True

    # Explicit override supersedes Turn 1 display.channels
    run_chat_turn(ws, sid, t4, use_model=True)
    ledger4 = SessionCoordinator(ws, sid).snapshot()["request_constraints"]
    disp4 = [c for c in ledger4["constraints"] if c["field"] == "display.channels"]
    assert len(disp4) == 1 and disp4[0]["value"] == ["Pz"]
    assert any(h["field"] == "display.channels" and h["value"] == ["Cz"] and h["status"] == "superseded"
               for h in ledger4.get("history", []))

    # Explicit revocation removes script forbid_create and archives it
    run_chat_turn(ws, sid, t5, use_model=True)
    ledger5 = SessionCoordinator(ws, sid).snapshot()["request_constraints"]
    assert not [c for c in ledger5["constraints"] if c["field"] == "delivery.mne_script" and c["op"] == "forbid_create"]
    assert any(h["field"] == "delivery.mne_script" and h["status"] == "revoked"
               for h in ledger5.get("history", []))

    # Mount change clears stale request_constraints
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    ws.sessions.update_draft(sid, input=str(other_dir))
    assert "request_constraints" not in SessionCoordinator(ws, sid).snapshot()


def test_dynamic_task_names_negative_window_and_semantic_hygiene():
    for tasks in (["oddball", "flanker"], ["n170", "stroop"]):
        got = rc.extract_constraints(
            f"只把 {tasks[0]} 的 N170 窗改成 -200–0 ms，另一个不变。",
            {"tasks": tasks, "channels": ["Cz", "Pz"]},
        )
        win = next(c for c in got["constraints"] if c["field"] == "metrics.window_s")
        assert win["tasks"] == [tasks[0]]
        assert win["value"] == pytest.approx([-0.2, 0.0])
        pres = next(c for c in got["constraints"] if c["field"] == "metrics.windows")
        assert pres["tasks"] == [tasks[1]]

    # Reference channel must not be added to display.channels
    ref = rc.extract_constraints("以 Cz 为参考，画 Pz。", {"tasks": ["oddball"], "channels": ["Cz", "Pz"]})
    disp = [c for c in ref["constraints"] if c["field"] == "display.channels"]
    assert len(disp) == 1 and disp[0]["value"] == ["Pz"]

    # Replaced old value must not be kept
    swap = rc.extract_constraints("图把 C3 换成 C4。", {"tasks": ["oddball"], "channels": ["C3", "C4"]})
    disp_swap = [c for c in swap["constraints"] if c["field"] == "display.channels"]
    assert len(disp_swap) == 1 and disp_swap[0]["value"] == ["C4"]

    # Negated channel must not become a positive display requirement
    neg = rc.extract_constraints("不画 Pz。", {"tasks": ["oddball"], "channels": ["Cz", "Pz"]})
    assert not [c for c in neg["constraints"] if c["field"] == "display.channels" and "Pz" in (c.get("value") or [])]

    # Choice phrase must not force both channels together
    choice = rc.extract_constraints("图看 Cz 或 Pz 任选一个。", {"tasks": ["oddball"], "channels": ["Cz", "Pz"]})
    assert not [c for c in choice["constraints"] if c["field"] == "display.channels" and set(c.get("value") or []) == {"Cz", "Pz"}]

    # Read-only comparison must not produce mutation constraints
    ro = rc.extract_constraints("比较 80 与 100，不修改。", {"tasks": ["oddball"], "channels": ["Cz", "Pz"]})
    assert ro["constraints"] == []

    # Invalid reversed range goes to unresolved instead of silently creating a bogus constraint
    bad_rng = rc.extract_constraints("把 oddball 的 P300 窗改成 500–300 ms。", {"tasks": ["oddball"], "channels": ["Cz"]})
    assert not [c for c in bad_rng["constraints"] if c["field"] == "metrics.window_s"]
    assert bad_rng.get("unresolved")

    # Model cannot supply internal constraint/policy authority fields
    for key in ("request_constraints", "request_coverage", "window_policy_confirmed"):
        with pytest.raises(GuardError, match="human_gate_mandatory"):
            check_authority({key: True})


# ---------------------------------------------------------------------------
# 2. Per-slot / per-subject heterogeneous detection
# ---------------------------------------------------------------------------

def test_per_slot_heterogeneous_channels_and_windows_are_not_masked_by_first_subject(tmp_path):
    ws, sid, jobs = _study_jobs(
        tmp_path,
        [("S01", "taskA", {"P300": [0.3, 0.5]}), ("S02", "taskA", {"P300": [0.35, 0.55]})],
        channels=("Cz", "Pz"),
    )
    cfg2 = ws.store.load_config(jobs[1])
    cfg2["study_report"] = {**cfg2["study_report"], "channels": ["Cz"]}
    cfg2["metric_windows"] = {"P300": [0.35, 0.55]}
    ws.store.save_config(jobs[1], cfg2)
    cfg1 = ws.store.load_config(jobs[0])
    cfg1["metric_windows"] = {"P300": [0.3, 0.5]}
    ws.store.save_config(jobs[0], cfg1)

    ctrl = SessionCoordinator(ws, sid)
    ctrl.change("runtime.request_constraints", lambda s, _: s.update(request_constraints={
        "version": 2,
        "constraints": [
            {"field": "stats.channels", "op": "contains_all", "tasks": ["taskA"], "value": ["Cz", "Pz"], "status": "active", "source": "user_declared"},
            {"field": "metrics.window_s", "op": "replace_one", "tasks": ["taskA"], "name": "P300", "value": [0.3, 0.5], "status": "active", "source": "user_declared"},
        ],
    }))
    goal = research_goal(ws, sid)
    assert goal["request_coverage"] is not None and not goal["request_coverage"]["complete"]
    issues = goal["request_coverage"]["issues"]
    assert any(i["field"] == "stats.channels" and "S02" in str(i.get("slot", "")) and i["missing"] == ["Pz"] for i in issues)
    assert any(i["field"] == "metrics.window_s" and "S02" in str(i.get("slot", "")) for i in issues)
    assert "request_coverage_mismatch" in goal["gaps"]

    # TurnTools._patch_projection must inspect every slot rather than only the first per task
    mid = ws.sessions.add_message(sid, "user", "检查")["message_id"]
    tools = TurnTools(ws, sid, "把 taskA 的 P300 窗改成 300–500 ms", mid)
    proj = tools._patch_projection(tools.slots, {"metric_windows": {"P300": [0.3, 0.5]}})
    assert len(proj["slot_prior_windows"]) == 2
    assert proj["heterogeneous_windows"]


# ---------------------------------------------------------------------------
# 3. Same-name different-window group statistics mixing protection
# ---------------------------------------------------------------------------

def test_heterogeneous_named_windows_blocked_by_default_and_tracked_when_individualized(tmp_path):
    ws, sid, jobs = _study_jobs(
        tmp_path,
        [
            ("S01", "1back", {"P300": [0.3, 0.5]}),
            ("S02", "1back", {"P300": [0.35, 0.55]}),
            ("S03", "1back", {"P300": [0.3, 0.5]}),
        ],
    )
    # Default uniform policy must block merging
    with pytest.raises(ValueError, match="heterogeneous_metric_windows"):
        deliver_study_report(ws.store, jobs, tmp_path / "out_uniform", kind="stats_table")

    # Cohort gate exposes conflict and requires explicit individualized policy + basis
    card = ensure_stats_gate(ws, sid, jobs)
    assert card["evidence"].get("heterogeneous_windows")
    with pytest.raises(ValueError, match="heterogeneous_metric_windows_require_policy"):
        confirm_stats_gate(ws, sid, card, "accept", "cli-user")

    basis = "individualized P300 peak latency per subject"
    receipt = confirm_stats_gate(
        ws, sid, card, "accept", "cli-user",
        window_policy="individualized", window_policy_basis=basis,
    )
    assert receipt["window_policy"] == "individualized"

    result = deliver_study_report(
        ws.store, jobs, tmp_path / "out_ind", kind="stats_table",
        window_policy="individualized", window_policy_basis=basis,
    )
    folder = Path(result["directory"])
    manifest = json.loads((folder / "export_manifest.json").read_text("utf8"))
    assert manifest["window_policy"] == "individualized"
    assert manifest["window_policy_basis"] == basis
    assert manifest["subject_windows"]["1back"]["P300"]["S02"] == [350.0, 550.0]

    with (folder / "long.csv").open(encoding="utf8") as fh:
        long_rows = list(csv.DictReader(fh))
    s02_rows = [r for r in long_rows if r["subject_id"] == "S02"]
    assert s02_rows and all(float(r["window_start_ms"]) == 350.0 and float(r["window_end_ms"]) == 550.0 for r in s02_rows)

    with (folder / "group.csv").open(encoding="utf8") as fh:
        group_rows = list(csv.DictReader(fh))
    assert group_rows
    for row in group_rows:
        assert row["window_policy"] == "individualized"
        assert row["window_policy_basis"] == basis
        assert "S01" in row["window_bounds_ms"] and "S02" in row["window_bounds_ms"]
        assert "350" in row["window_bounds_ms"] and "550" in row["window_bounds_ms"]


# ---------------------------------------------------------------------------
# 4. Confirmation binding & mixed rework sequencing
# ---------------------------------------------------------------------------

def test_confirm_plan_rejects_constraint_violation_and_stale_token(tmp_path):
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

    bad_spec = dict(
        analysis_goal="erp",
        preprocess={"filter": {"l_freq": 0.1, "h_freq": 30.0}, "reference": "average"},
        epoching={"enabled": True, "tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]},
        deliverables=["erp_figures", "stats_table"],
        study_report={"channels": ["Cz"], "conditions": ["target", "standard"], "windows": {"P300": [0.3, 0.5]}},
        plot_options={"channels": ["Cz"]},
    )
    ctrl = SessionCoordinator(ws, sid)
    pending = {
        "id": "PLAN-bad", "message_id": mid, "spec": bad_spec,
        "selected_records": sorted(r["record"] for r in base.records),
        "mount_id": ws.sessions.get(sid)["draft"]["mount_id"],
        "goal": "两项任务都统计 Cz 和 Pz", "unified": True,
        "study_spec": ws.sessions.get(sid)["draft"]["study_spec"],
    }
    ctrl.change("runtime.test_plan", lambda s, _: s.update(
        proposed_plan=pending,
        request_constraints={"version": 2, "constraints": [
            {"field": "stats.channels", "op": "contains_all", "tasks": ["1back", "gonogo"], "value": ["Cz", "Pz"], "status": "active", "source": "user_declared"},
        ]},
    ))
    with pytest.raises(ValueError, match="request_coverage_mismatch"):
        confirm_plan(ws, sid, pending)

    # Stale token rejected
    with pytest.raises(ValueError, match="stale_plan"):
        confirm_plan(ws, sid, {**pending, "id": "PLAN-old"})


def test_followup_rechecks_constraints_and_defers_delivery_until_rework_adopted(tmp_path):
    ws, sid, _, _ = _setup_dual_task(tmp_path)
    mid = ws.sessions.add_message(sid, "user", "只把 1-back 的 P300 窗改成 300–500 ms")["message_id"]
    tools = TurnTools(ws, sid, "只把 1-back 的 P300 窗改成 300–500 ms，另一项照旧", mid)
    good = {"metric_windows": {"early": [0.0, 0.3], "late": [0.3, 0.6], "P300": [0.3, 0.5]}}
    tools.propose_pipeline("task", "patch", good, target_tasks=["1back"])
    proposal = tools.ctrl.snapshot()["followup_proposal"]

    # Registering display update while rework is pending defers instead of claiming completion on old version
    res = tools.update_deliverables({}, {"channels": ["Cz"]})
    assert res["status"] in {"delivery_followup_pending", "delivery_request_registered"}
    snap = tools.ctrl.snapshot()
    assert snap.get("pending_delivery_followup") is not None

    # Injecting a conflicting active constraint causes confirm-time rejection
    tools.ctrl.change("runtime.constraint_drift", lambda s, _: s.update(
        request_constraints={"version": 2, "constraints": [
            {"field": "metrics.window_s", "op": "replace_one", "tasks": ["1back"], "name": "P300", "value": [0.35, 0.55], "status": "active", "source": "user_declared"},
        ]},
    ))
    out = followup_turn(ws, sid, "执行已确认方案 " + proposal["id"], use_model=False)
    assert out["mode"] in {"stale_proposal", "request_coverage_mismatch"}


# ---------------------------------------------------------------------------
# 5. Deep artifact semantic verification (stats_table & feature_table_csv)
# ---------------------------------------------------------------------------

def test_verifier_catches_tampered_stats_table_and_feature_table_with_updated_hashes(tmp_path):
    ws, sid, jobs = _study_jobs(
        tmp_path,
        [("S01", "1back", {"P300": [0.3, 0.5]}), ("S02", "1back", {"P300": [0.3, 0.5]})],
        channels=("Cz", "Pz"),
    )
    res = deliver_study_report(ws.store, jobs, tmp_path / "out_stats", kind="stats_table")
    orig_dir = Path(res["directory"])
    slots = ensure_cohort_state(ws, sid)["slots"]
    slot_keys = list(slots.keys())
    from eeg_harness.application.cohort_state import compute_cohort_fingerprint, delivery_item_digest
    fp = compute_cohort_fingerprint(ws, sid, ["stats_table"])
    digest = delivery_item_digest("stats_table", fp["members"], {})

    def set_item(folder: Path):
        outputs = [{"path": str(p), "sha256": sha256_file(p)} for p in sorted(folder.iterdir()) if p.is_file()]
        ws.sessions.update_draft(sid, requested_deliverables=["stats_table"], last_deliverables_stamp=fp["digest"])
        SessionCoordinator(ws, sid).change("runtime.test_item", lambda s, _: s.update(
            deliverables={"stats_table": {"kind": "stats_table", "status": "fresh", "outputs": outputs}},
            materialized_items={"stats_table": {
                "id": "stats_table", "kind": "stats_table", "status": "fresh",
                "depends_on_slots": slot_keys, "input_lineage_digest": digest, "outputs": outputs,
            }},
        ))

    # Baseline valid stats_table passes
    set_item(orig_dir)
    assert "invalid_output:stats_table" not in research_goal(ws, sid)["gaps"]

    # (a) Delete one row from long.csv and update hash -> must fail
    tamper_a = tmp_path / "tamper_a"
    copytree(orig_dir, tamper_a)
    lines = (tamper_a / "long.csv").read_text("utf8").splitlines()
    (tamper_a / "long.csv").write_text("\n".join(lines[:-1]) + "\n", "utf8")
    set_item(tamper_a)
    assert "invalid_output:stats_table" in research_goal(ws, sid)["gaps"]

    # (b) Replace last row with duplicate of first data row (same row count!) -> must fail
    tamper_b = tmp_path / "tamper_b"
    copytree(orig_dir, tamper_b)
    lines = (tamper_b / "long.csv").read_text("utf8").splitlines()
    lines[-1] = lines[1]
    (tamper_b / "long.csv").write_text("\n".join(lines) + "\n", "utf8")
    set_item(tamper_b)
    assert "invalid_output:stats_table" in research_goal(ws, sid)["gaps"]

    # (c) Alter n_subjects in group.csv -> must fail
    tamper_c = tmp_path / "tamper_c"
    copytree(orig_dir, tamper_c)
    with (tamper_c / "group.csv").open(encoding="utf8") as fh:
        grows = list(csv.DictReader(fh))
        gfields = list(grows[0].keys())
    grows[0]["n_subjects"] = "99"
    with (tamper_c / "group.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=gfields)
        w.writeheader()
        w.writerows(grows)
    set_item(tamper_c)
    assert "invalid_output:stats_table" in research_goal(ws, sid)["gaps"]

    # feature_table_csv: deleting a channel row and updating hash must fail
    feat_dir = tmp_path / "out_feat"
    feat = materialize_features(ws, jobs, "feature_table_csv", feat_dir, {})
    fp_f = compute_cohort_fingerprint(ws, sid, ["feature_table_csv"])
    digest_f = delivery_item_digest("feature_table_csv", fp_f["members"], {})

    def set_feat(outputs):
        ws.sessions.update_draft(sid, requested_deliverables=["feature_table_csv"], last_deliverables_stamp=fp_f["digest"])
        SessionCoordinator(ws, sid).change("runtime.test_feat", lambda s, _: s.update(
            deliverables={"feature_table_csv": {"kind": "feature_table_csv", "status": "fresh", "outputs": outputs}},
            materialized_items={"feature_table_csv": {
                "id": "feature_table_csv", "kind": "feature_table_csv", "status": "fresh",
                "depends_on_slots": slot_keys, "input_lineage_digest": digest_f, "outputs": outputs,
            }},
        ))

    set_feat(feat["files"])
    assert "invalid_output:feature_table_csv" not in research_goal(ws, sid)["gaps"]

    csv_path = feat_dir / "erp-metrics.csv"
    flines = csv_path.read_text("utf-8-sig").splitlines()
    csv_path.write_text("\n".join(flines[:-1]) + "\n", "utf-8-sig")
    set_feat([{"path": str(csv_path), "sha256": sha256_file(csv_path), "kind": "csv"}])
    assert "invalid_output:feature_table_csv" in research_goal(ws, sid)["gaps"]


def test_public_goal_resolves_slot_handles_and_ledger_exposes_stats_channels(tmp_path):
    ws, sid, jobs = _study_jobs(
        tmp_path,
        [("S01", "taskA", {"P300": [0.3, 0.5]}), ("S02", "taskA", {"P300": [0.3, 0.5]})],
        channels=("Cz", "Pz"),
    )
    cfg2 = ws.store.load_config(jobs[1])
    cfg2["study_report"] = {**cfg2["study_report"], "channels": ["Cz"]}
    ws.store.save_config(jobs[1], cfg2)
    SessionCoordinator(ws, sid).change("runtime.request_constraints", lambda s, _: s.update(request_constraints={
        "version": 2,
        "constraints": [
            {"field": "stats.channels", "op": "contains_all", "tasks": ["taskA"], "value": ["Cz", "Pz"], "status": "active", "source": "user_declared"},
        ],
    }))
    mid = ws.sessions.add_message(sid, "user", "核对")["message_id"]
    tools = TurnTools(ws, sid, "核对统计导", mid)
    pub = research_goal(ws, sid, registry=tools.registry, public=True)
    issues = pub["request_coverage"]["issues"]
    assert issues
    s02_slot = next(r["slot"] for r in tools.slots if r["adopted"] == tools.registry.table["JOB"][jobs[1]])
    assert all(i["slot"] != "SLOT-UNKNOWN" for i in issues)
    assert any(i["slot"] == s02_slot and i["missing"] == ["Pz"] for i in issues)

    ledger = tools.inspect_ledger(scope="slots")
    by_slot = {r["slot"]: r["parameters"].get("stats_channels") for r in ledger["slots"]}
    assert by_slot[s02_slot] == ["Cz"]
    other_slot = next(r["slot"] for r in tools.slots if r["slot"] != s02_slot)
    assert by_slot[other_slot] == ["Cz", "Pz"]


def test_same_turn_patch_and_update_deliverables_stages_followup(tmp_path, monkeypatch):
    from eeg_harness.runtime.unified_loop import run_turn

    ws, sid, _, _ = _setup_dual_task(tmp_path)
    monkeypatch.setattr(llm, "is_configured", lambda: True)

    def model(messages, **kwargs):
        return {"tool_calls": [
            {"function": {"name": "propose_pipeline", "arguments": json.dumps({
                "scope": "task", "mode": "patch", "target_tasks": ["1back"],
                "spec_or_patch": {"metric_windows": {"early": [0.0, 0.3], "late": [0.3, 0.6], "P300": [0.3, 0.5]}},
            })}},
            {"function": {"name": "update_deliverables", "arguments": json.dumps({
                "changes": {}, "plot_options": {"channel": "Cz"},
            })}},
        ]}

    monkeypatch.setattr(llm, "chat", model)
    result = run_turn(ws, sid, "只把 1-back 的 P300 窗改成 300–500 ms，另一项照旧，图只画 Cz")
    assert result["mode"] == "awaiting_action_confirm"
    snap = SessionCoordinator(ws, sid).snapshot()
    assert snap.get("followup_proposal") is not None
    assert snap["pending_delivery_followup"]["plot_options"] == {"channel": "Cz"}
    assert "后续交付修改已暂存" in result["reply"]
    trace_path = ws.sessions._path(sid).with_name("runtime_trace.jsonl")
    rows = [json.loads(line) for line in trace_path.read_text("utf8").splitlines() if line.strip()]
    assert rows[-1]["final_message"]["error_codes"] == []


def test_sequential_patch_then_update_deliverables_stages_followup(tmp_path, monkeypatch):
    from eeg_harness.runtime.unified_loop import run_turn

    ws, sid, _, _ = _setup_dual_task(tmp_path)
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    seen_rounds = []

    def model(messages, tools=None, **kwargs):
        seen_rounds.append([t["function"]["name"] for t in (tools or [])])
        if len(seen_rounds) == 1:
            return {"tool_calls": [
                {"function": {"name": "propose_pipeline", "arguments": json.dumps({
                    "scope": "task", "mode": "patch", "target_tasks": ["1back"],
                    "spec_or_patch": {"metric_windows": {"early": [0.0, 0.3], "late": [0.3, 0.6], "P300": [0.3, 0.5]}},
                })}},
            ]}
        assert [t["function"]["name"] for t in (tools or [])] == ["update_deliverables"]
        return {"tool_calls": [
            {"function": {"name": "update_deliverables", "arguments": json.dumps({
                "changes": {}, "plot_options": {"channel": "Cz"},
            })}},
        ]}

    monkeypatch.setattr(llm, "chat", model)
    result = run_turn(ws, sid, "只把 1-back 的 P300 窗改成 300–500 ms，另一项照旧，图只画 Cz")
    assert len(seen_rounds) == 2
    assert result["mode"] == "awaiting_action_confirm"
    snap = SessionCoordinator(ws, sid).snapshot()
    assert snap.get("followup_proposal") is not None
    assert snap["pending_delivery_followup"]["plot_options"] == {"channel": "Cz"}
    assert "后续交付修改已暂存" in result["reply"]
    trace_path = ws.sessions._path(sid).with_name("runtime_trace.jsonl")
    rows = [json.loads(line) for line in trace_path.read_text("utf8").splitlines() if line.strip()]
    assert rows[-1]["final_message"]["error_codes"] == []


def test_unresolved_questions_preserves_missing_channel_question_phrased_with_meiyou_wufa(tmp_path):
    from eeg_harness.runtime.decisions import unresolved_questions

    ws, sid, _ = _study_jobs(
        tmp_path,
        [("S01", "taskA", {"P300": [0.3, 0.5]}), ("S02", "taskA", {"P300": [0.3, 0.5]})],
        channels=("Cz", "Pz"),
    )
    session = ws.sessions.get(sid)
    constraints = {
        "version": 2,
        "constraints": [
            {"field": "stats.channels", "op": "contains_all", "tasks": ["taskA"], "value": ["Cz", "Pz"], "status": "active", "source": "user_declared"},
        ],
    }
    args = {
        "questions": [{
            "id": "q_pz_subj02",
            "question": "SUBJ-02 原始记录没有 Pz，无法统计，请确认口径",
            "field": "stats.channels",
            "tasks": ["taskA"],
            "slots": ["SLOT-02"],
            "options": [{"id": "cz_only", "label": "仅统计 Cz"}, {"id": "exclude", "label": "剔除该被试"}],
        }],
    }
    kept = unresolved_questions(session, args, constraints, ["taskA"], [{"slot": "SLOT-01", "task": "taskA"}, {"slot": "SLOT-02", "task": "taskA"}])
    assert [q["id"] for q in kept["questions"]] == ["q_pz_subj02"]


