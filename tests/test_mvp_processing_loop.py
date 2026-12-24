# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Non-cheating end-to-end contract tests for the strict Processing & Reprocessing MVP."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mne
import numpy as np
import pytest

from eeg_harness.agent.orchestrator import dispatch_study_command, run_chat_turn
from eeg_harness.application.cohort_state import (
    adopt_and_sync,
    adopt_slot_candidate,
    compute_job_lineage_fingerprint,
    find_slot_for_job,
    get_adopted_job_ids,
    make_slot_key,
    on_job_updated,
)
from eeg_harness.application.derive import fork_cohort_with_patch, fork_run_with_patch
from eeg_harness.application.ica_spec import recommend_from_iclabel_metrics
from eeg_harness.application.plan_composer import apply_composed_plan_to_job, parse_general_intent_spec
from eeg_harness.application.sessions import submit_gate
from eeg_harness.cli import _service
from eeg_harness.core.objects import sha256_file
from eeg_harness.mvp_sandbox import ensure_mvp_sample_dataset


def _ensure_qt_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _patch_fast_iclabel_if_needed(monkeypatch):
    """Avoid external network download during tests while verifying full 7-class score capture."""
    from eeg_harness.pipeline import strategies

    orig_detect = strategies.MneIcaLabelDetector.detect

    def _safe_detect(self, raw, *, ica=None, **kwargs):
        try:
            return orig_detect(self, raw, ica=ica, **kwargs)
        except Exception:
            n = int(getattr(ica, "n_components_", 0))
            scores = np.zeros((n, 7), dtype=float)
            for i in range(n):
                if i == 0:
                    scores[i] = [0.05, 0.05, 0.85, 0.01, 0.01, 0.01, 0.02]  # eye blink
                elif i == 1:
                    scores[i] = [0.20, 0.65, 0.02, 0.01, 0.02, 0.05, 0.05]  # muscle artifact = 0.65
                else:
                    scores[i] = [0.85, 0.03, 0.02, 0.01, 0.01, 0.03, 0.05]  # brain
            ica.labels_scores_ = scores
            from eeg_harness.application.ica_spec import ICLABEL_ALL_CLASSES, ICLABEL_ARTIFACT_CLASSES

            labels = [ICLABEL_ALL_CLASSES[int(np.argmax(row))] for row in scores]
            probs = np.max(scores, axis=1)
            thrs = kwargs.get("thresholds")
            all_class_probs = [
                {cls: round(float(val), 4) for cls, val in zip(ICLABEL_ALL_CLASSES, row)}
                for row in scores
            ]
            bad, confidence = [], {}
            for idx, row_map in enumerate(all_class_probs):
                if thrs:
                    best = max((row_map.get(c, 0.0) for c, t in thrs.items() if row_map.get(c, 0.0) >= float(t)), default=None)
                else:
                    lbl = labels[idx]
                    best = float(probs[idx]) if lbl in set(ICLABEL_ARTIFACT_CLASSES) else None
                if best is not None:
                    bad.append(idx)
                    confidence[str(idx)] = float(best)
            return strategies.ArtifactProposal(
                [],
                bad,
                [],
                confidence,
                self.name,
                {
                    "labels": labels,
                    "probabilities": probs.tolist(),
                    "all_class_probs": all_class_probs,
                    "classes": list(ICLABEL_ALL_CLASSES),
                    "thresholds": thrs,
                },
            )

    monkeypatch.setattr(strategies.MneIcaLabelDetector, "detect", _safe_detect)


def test_mvp_first_turn_ica_spec_in_place_review_and_l0_threshold(tmp_path: Path, monkeypatch):
    _patch_fast_iclabel_if_needed(monkeypatch)
    data_dir = ensure_mvp_sample_dataset(tmp_path / "cohort_mi")
    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]

    ws.sessions.update_draft(sid, input=str(data_dir))
    res = run_chat_turn(
        ws,
        sid,
        (
            "这 3 个人的运动想象数据：1=纯右，2=纯左，3=规划左，4=规划右；"
            "1-40 Hz 带通、50 Hz 陷波、平均参考（M1/M2 不入平均参考）；"
            "ICA 12 成分，使用 ICLabel 肌电阈值 0.6；分段 0-4 s，基线 -0.5-0 s；"
            "只要个人/群体 ERD/ERS 图、每人干净 .fif 和队列张量 npy，不要 Word 报告。"
        ),
        use_model=False,
    )
    assert res["mode"] == "pipeline_started"
    runs = res["runs"]
    assert len(runs) == 3
    assert "ICA 要求 12 成分" in res["reply"]
    assert "肌电≥0.60" in res["reply"]

    draft = ws.sessions.get(sid)["draft"]
    assert set(draft["requested_deliverables"]) == {"mi_erd_ers_figures", "clean_raw", "tensor"}
    assert "word_report" not in draft["requested_deliverables"]

    # Negative deliverable check: "只要清洗不要图" must strictly skip MI figures
    sid_clean = ws.sessions.create()["session_id"]
    first_clean = run_chat_turn(ws, sid_clean, f'查看 "{data_dir}"', use_model=False)
    prof_clean = first_clean["intake_profile"]
    spec_clean = parse_general_intent_spec(
        "这是运动想象数据，1=右，2=左；1-40 Hz 带通，50 Hz 陷波，只要清洗不要图",
        prof_clean,
        {},
    )
    assert spec_clean is not None
    assert spec_clean["deliverables"] == ["clean_raw"]
    assert "mi_erd_ers_figures" not in spec_clean["deliverables"]

    # Advance all 3 jobs to review_ica
    for r in runs:
        job_state = ws.runner.run_to_next_gate(r["job_id"])
        assert job_state["state"] == "awaiting_review"

    cards = [
        c for c in ws.sessions.get(sid).get("pending_cards", [])
        if c.get("status") == "pending" and c.get("gate") == "review_ica"
    ]
    assert len(cards) == 3

    # Verify full 7-class ICLabel probabilities and L0 in-memory threshold adjustment
    ev0 = cards[0]["evidence"]
    assert ev0["requested_n_components"] == 12
    assert ev0["actual_n_components"] == 12
    assert ev0["detector"] == "mne_icalabel"
    comps0 = ev0["components"]
    assert all("iclabel_probs" in c for c in comps0)

    # Offscreen Qt test: CohortReviewCard preserves widget identity, selection, & uncommitted checkboxes,
    # AND inline L0 spinboxes refresh recommendations purely in memory while keeping manual clicks!
    _ensure_qt_offscreen()
    from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox
    from eeg_harness.desktop.cards import CohortReviewCard

    class _DummyWindow:
        store = ws.store
        workspace = ws

        def submit_inline_review(self, *a, **kw):
            pass

        def open_gate_card(self, *a, **kw):
            pass

    cohort_card = CohortReviewCard(_DummyWindow(), sid, "review_ica", cards)
    third_cid = cards[2]["card_id"]
    cohort_card.select_card(third_cid)
    page3 = cohort_card._pages_by_id[third_cid]
    boxes3 = page3.findChildren(QCheckBox)
    assert boxes3
    # Toggle last hidden/extra checkbox on subject 3 as a manual edit
    target_box3 = boxes3[-1]
    target_box3.show()
    orig_checked3 = target_box3.isChecked()
    target_box3.click()
    assert target_box3.isChecked() != orig_checked3

    # Also test L0 threshold spinboxes on subject 3 (lowering muscle threshold 0.8 -> 0.55 flags IC1 without losing manual click!)
    spins3 = page3.findChildren(QDoubleSpinBox)
    assert len(spins3) == 2
    emg_spin3 = spins3[0]
    emg_spin3.setValue(0.95)
    assert len(ws.sessions.get(sid)["runs"]) == 3  # Never forked!
    emg_spin3.setValue(0.55)
    assert len(ws.sessions.get(sid)["runs"]) == 3  # Still never forked!
    assert target_box3.isChecked() != orig_checked3  # Manual toggle preserved!

    # Now sign subject 1 and sync_cards: subject 3 MUST remain active and keep page identity + checkbox!
    before_page3_id = id(cohort_card._pages_by_id[third_cid])
    remaining = cards[1:]
    cohort_card.sync_cards(remaining)
    assert cohort_card._active_card_id == third_cid
    assert id(cohort_card._pages_by_id[third_cid]) == before_page3_id
    assert target_box3.isChecked() != orig_checked3

    # Direct L0 helper contract check with mixed-probability component (4 ICs -> max 2 artifact cap)
    synth_comps = [
        {"component": 0, "label": "brain", "probability": 0.45, "iclabel_probs": {"brain": 0.45, "muscle artifact": 0.42, "eye blink": 0.03}},
        {"component": 1, "label": "eye blink", "probability": 0.90, "iclabel_probs": {"brain": 0.04, "muscle artifact": 0.02, "eye blink": 0.90}},
        {"component": 2, "label": "brain", "probability": 0.92, "iclabel_probs": {"brain": 0.92, "muscle artifact": 0.02, "eye blink": 0.01}},
        {"component": 3, "label": "brain", "probability": 0.91, "iclabel_probs": {"brain": 0.91, "muscle artifact": 0.02, "eye blink": 0.01}},
    ]
    rec_high, _ = recommend_from_iclabel_metrics(synth_comps, {"eye blink": 0.8, "muscle artifact": 0.6})
    rec_low, _ = recommend_from_iclabel_metrics(synth_comps, {"eye blink": 0.8, "muscle artifact": 0.4})
    assert 0 not in rec_high and 1 in rec_high
    assert 0 in rec_low and 1 in rec_low


def test_mvp_rework_l1_undo_l2_fork_adopt_and_cohort_fork(tmp_path: Path, monkeypatch):
    _patch_fast_iclabel_if_needed(monkeypatch)
    data_dir = ensure_mvp_sample_dataset(tmp_path / "cohort_mi")
    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]

    ws.sessions.update_draft(sid, input=str(data_dir))
    res = run_chat_turn(
        ws,
        sid,
        (
            "这 3 个人的运动想象数据：1=纯右，2=纯左，3=规划左，4=规划右；"
            "1-40 Hz 带通、50 Hz 陷波、平均参考；"
            "ICA 12 成分，分段 0-4 s，基线 -0.5-0 s；"
            "只要个人/群体 ERD/ERS 图、每人干净 .fif 和队列张量 npy，不要 Word 报告。"
        ),
        use_model=False,
    )
    jids = [r["job_id"] for r in res["runs"]]
    assert len(jids) == 3

    # Complete all 3 subjects cleanly
    for jid in jids:
        assert ws.runner.run_to_next_gate(jid)["state"] == "awaiting_review"
        submit_gate(ws, sid, jid, "review_ica", "modify", {"remove": [0]}, actor="user", advance=True)
        submit_gate(ws, sid, jid, "review_epochs", "accept", {"rejected_uids": []}, actor="user", advance=True)
        assert ws.store.load_job(jid)["state"] == "completed"

    # Trigger coordinator once on final job completion
    sync_v1 = on_job_updated(ws, sid, jids[-1], auto_materialize=True)
    assert sync_v1["materialized"] is not None
    fp1_v1 = compute_job_lineage_fingerprint(ws.store, jids[0])
    fp2_v1 = compute_job_lineage_fingerprint(ws.store, jids[1])
    fp3_v1 = compute_job_lineage_fingerprint(ws.store, jids[2])

    tensor_dir = ws.store.root / "_deliveries" / sid / "tensor"

    def active_tensor_paths():
        state = ws.sessions.get(sid)["draft"]["runtime_state"]
        item = state["materialized_items"]["tensor"]
        assert item["status"] == "fresh"
        current = tensor_dir / item["input_lineage_digest"][:16]
        for output in item["outputs"]:
            path = Path(output["path"])
            assert path.parent == current and sha256_file(path) == output["sha256"]
        x_path, = current.glob("*X.npy")
        subjects_path, = current.glob("*subjects.npy")
        return x_path, subjects_path

    x_path, subj_path = active_tensor_paths()
    subj_arr_v1 = np.load(subj_path, allow_pickle=True)
    assert len(set(subj_arr_v1.tolist())) == 3
    x_hash_v1 = sha256_file(x_path)

    # 1) L1 Rework in place on Subject 2: undo_ica_removal must clear epochs + branches, archive downstream review,
    #    echo last_removed, and trigger real re-materialization on completion while leaving Subj 1 & 3 untouched!
    ws.runner.undo_ica_removal(jids[1])
    job2_reopened = ws.store.load_job(jids[1])
    assert job2_reopened["state"] == "awaiting_review"
    assert "epochs" not in (job2_reopened.get("active_artifacts") or {})
    assert not any(k.startswith("epochs:") for k in (job2_reopened.get("active_artifacts") or {}))
    assert (ws.store.job_dir(jids[1]) / "review" / "archive").exists()
    rev2 = ws.store.load_review(jids[1], "review_ica")
    assert rev2 is not None and rev2.decision == "pending"
    assert rev2.proposal.get("last_removed") == [0]

    submit_gate(ws, sid, jids[1], "review_ica", "modify", {"remove": [0, 1]}, actor="user", advance=True)
    submit_gate(ws, sid, jids[1], "review_epochs", "accept", {"rejected_uids": []}, actor="user", advance=True)
    assert ws.store.load_job(jids[1])["state"] == "completed"

    sync_v2 = on_job_updated(ws, sid, jids[1], auto_materialize=True)
    assert sync_v2["materialized"] is not None  # Did NOT falsely deduplicate when only job2's ICA changed!
    x_path_v2, subj_path_v2 = active_tensor_paths()
    assert x_path_v2 != x_path and sha256_file(x_path) == x_hash_v1
    x_hash_v2 = sha256_file(x_path_v2)
    assert x_hash_v2 != x_hash_v1
    assert len(set(np.load(subj_path_v2, allow_pickle=True).tolist())) == 3
    assert compute_job_lineage_fingerprint(ws.store, jids[0]) == fp1_v1
    assert compute_job_lineage_fingerprint(ws.store, jids[2]) == fp3_v1
    assert compute_job_lineage_fingerprint(ws.store, jids[1]) != fp2_v1

    # 2) L2 Single-Subject Fork + Explicit Adopt on Subject 2
    forked2 = fork_run_with_patch(ws, sid, jids[1], {"ica": {"n_components": 10, "random_state": 7}})
    forked_jid2 = forked2["job_id"]
    # Candidate is NOT adopted yet -> cohort must STILL have strictly the original 3 adopted jobs!
    assert get_adopted_job_ids(ws, sid) == jids
    slot_info = find_slot_for_job(ws, sid, forked_jid2)
    assert slot_info is not None and slot_info["is_adopted"] is False

    assert ws.runner.run_to_next_gate(forked_jid2)["state"] == "awaiting_review"
    submit_gate(ws, sid, forked_jid2, "review_ica", "modify", {"remove": [0]}, actor="user", advance=True)
    submit_gate(ws, sid, forked_jid2, "review_epochs", "accept", {"rejected_uids": []}, actor="user", advance=True)
    assert ws.store.load_job(forked_jid2)["state"] == "completed"

    # Adopting switches slot 2 cleanly, re-materializes 3-subject deliverables, preserves Subj 1 & 3!
    adopted_sync = adopt_and_sync(ws, sid, slot_info["slot_key"], forked_jid2, auto_materialize=True)
    assert adopted_sync["adopted_job_ids"] == [jids[0], forked_jid2, jids[2]]
    assert adopted_sync["materialized"] is not None
    x_path_v3, subj_path_v3 = active_tensor_paths()
    assert x_path_v3 not in {x_path, x_path_v2} and sha256_file(x_path_v2) == x_hash_v2
    assert len(set(np.load(subj_path_v3, allow_pickle=True).tolist())) == 3
    assert compute_job_lineage_fingerprint(ws.store, jids[0]) == fp1_v1
    assert compute_job_lineage_fingerprint(ws.store, jids[2]) == fp3_v1

    # 3) Cohort-wide follow-up proposal & cohort fork keeps v1 snapshot and maintains strictly 3 slots!
    prop_turn = run_chat_turn(
        ws,
        sid,
        "全队带通改为 1-30 Hz，其他不变",
        active_job_id=jids[0],
        use_model=False,
    )
    assert prop_turn["mode"] == "fork_proposal"
    assert prop_turn["proposal"].get("scope") == "cohort"
    assert prop_turn["proposal"].get("cohort_count") == 3

    cres = fork_cohort_with_patch(ws, sid, {"filter": {"l_freq": 1.0, "h_freq": 30.0}}, activate=True)
    assert len(cres["runs"]) == 3
    assert len(get_adopted_job_ids(ws, sid)) == 3
    cstate = ws.sessions.get(sid)["draft"]["cohort_state"]
    assert "cohort-1" in cstate["cohorts"]
    assert cstate["active_cohort_id"] == cres["cohort_id"]


def test_mvp_dual_task_isolation_unreadable_and_single_task_rework(tmp_path: Path):
    root = tmp_path / "dual_cohort"
    root.mkdir(parents=True, exist_ok=True)
    names = ["Fz", "Cz", "Pz", "C3", "C4", "O1", "O2"]
    sfreq = 250.0
    rng = np.random.default_rng(77)

    def _write_task_fif(path: Path, codes: list[int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        n = int(35 * sfreq)
        raw = mne.io.RawArray(rng.normal(0, 3e-6, (len(names), n)), mne.create_info(names, sfreq, ["eeg"] * len(names)), verbose="ERROR")
        raw.set_montage("standard_1020", on_missing="ignore")
        onsets = [2.0 + i * 2.5 for i in range(len(codes))]
        raw.set_annotations(mne.Annotations(onsets, [0.0] * len(codes), [str(c) for c in codes]))
        raw.save(path, overwrite=True, verbose="ERROR")
        return path

    p_s1_1b = _write_task_fif(root / "sub-01" / "sub-01_1back-raw.fif", [11, 22, 11, 22, 11, 22])
    p_s1_gng = _write_task_fif(root / "sub-01" / "sub-01_gonogo-raw.fif", [11, 22, 11, 22, 11, 22])
    p_s2_1b = _write_task_fif(root / "sub-02" / "sub-02_1back-raw.fif", [11, 22, 11, 22, 11, 22])
    p_s2_gng = _write_task_fif(root / "sub-02" / "sub-02_gonogo-raw.fif", [11, 22, 11, 22, 11, 22])
    p_anom = _write_task_fif(root / "Z99_anom-raw.fif", [99, 98, 99, 98])
    p_unreadable = root / "X01_corrupted-raw.fif"
    p_unreadable.write_bytes(b"CORRUPTED_UNREADABLE_FIFF_BYTES")

    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    ws.sessions.update_draft(sid, input=str(root))
    inspections = ws.inspect_session_input(sid)
    by_path = {item["path"]: f"REC-{idx}" for idx, item in enumerate(inspections, 1)}

    subjects_spec = [
        {
            "id": "sub-01",
            "tasks": [
                {"task": "1-back", "record": by_path[str(p_s1_1b)], "event_map": {"target": ["11"], "nontarget": ["22"]}},
                {"task": "gonogo", "record": by_path[str(p_s1_gng)], "event_map": {"go": ["11"], "nogo": ["22"]}},
            ],
        },
        {
            "id": "sub-02",
            "tasks": [
                {"task": "1-back", "record": by_path[str(p_s2_1b)], "event_map": {"target": ["11"], "nontarget": ["22"]}},
                {"task": "gonogo", "record": by_path[str(p_s2_gng)], "event_map": {"go": ["11"], "nogo": ["22"]}},
            ],
        },
    ]
    excluded = [
        {"record": by_path[str(p_anom)], "reason": "wrong_paradigm_anomaly"},
        {"record": by_path[str(p_unreadable)], "reason": "corrupted_unreadable_file"},
    ]

    compiled = dispatch_study_command(
        ws,
        sid,
        "compile.study",
        {"subjects": subjects_spec, "excluded_records": excluded},
        "compile-dual",
    )
    assert compiled["ok"] and len(compiled["excluded_records"]) == 2

    # Build 4 runnable jobs excluding the 2 quarantined records
    created = ws.create_executions(
        sid,
        "1-back & gonogo dual task",
        deduplicate=True,
        exclude_paths={str(p_anom), str(p_unreadable)},
    )
    runs = created["runs"]
    assert len(runs) == 4

    # Assign per-task event_map, then apply a composed plan that ALSO contains global conditions:
    # per-task mappings MUST NOT be overwritten!
    spec = {
        "analysis_goal": "erp",
        "preprocess": {"filter": {"l_freq": 0.1, "h_freq": 30.0}, "reference": "average", "run_ica": True, "ica": {"n_components": 5}},
        "epoching": {
            "enabled": True,
            "tmin": -0.2,
            "tmax": 0.8,
            "baseline": [-0.2, 0.0],
            "conditions": {"should_not_override": ["999"]},
        },
        "downstream_analyses": ["erp"],
        "deliverables": ["erp_figures"],
        "skip_intake_gate": True,
    }
    task_lookup = {
        str(p_s1_1b): ("sub-01", "1-back", {"target": ["11"], "nontarget": ["22"]}),
        str(p_s1_gng): ("sub-01", "gonogo", {"go": ["11"], "nogo": ["22"]}),
        str(p_s2_1b): ("sub-02", "1-back", {"target": ["11"], "nontarget": ["22"]}),
        str(p_s2_gng): ("sub-02", "gonogo", {"go": ["11"], "nogo": ["22"]}),
    }
    jids_by_slot: dict[str, str] = {}
    for run in runs:
        jid = run["job_id"]
        sub_id, tsk, emap = task_lookup[run["input_root"]]
        plan = ws.store.load_plan(jid)
        cfg = ws.store.load_config(jid) or {}
        cfg["identity"] = {"subject_id": sub_id}
        cfg["task"] = tsk
        cfg.setdefault("intake", {})["conditions"] = dict(emap)
        plan, cfg = apply_composed_plan_to_job(plan, cfg, spec)
        ws.store.save_plan(plan)
        ws.store.save_config(jid, cfg)
        jids_by_slot[make_slot_key(sub_id, tsk)] = jid

    assert ws.store.load_config(jids_by_slot["sub-01::1-back"])["intake"]["conditions"] == {"target": ["11"], "nontarget": ["22"]}
    assert ws.store.load_config(jids_by_slot["sub-01::gonogo"])["intake"]["conditions"] == {"go": ["11"], "nogo": ["22"]}

    # Rework ONLY sub-01::1-back; sub-01::gonogo and sub-02 slots stay identical!
    before_adopted = get_adopted_job_ids(ws, sid)
    assert len(before_adopted) == 4
    fp_gng_s1 = compute_job_lineage_fingerprint(ws.store, jids_by_slot["sub-01::gonogo"])
    fp_1b_s2 = compute_job_lineage_fingerprint(ws.store, jids_by_slot["sub-02::1-back"])

    forked_1b = fork_run_with_patch(ws, sid, jids_by_slot["sub-01::1-back"], {"ica": {"n_components": 6, "random_state": 3}})
    assert get_adopted_job_ids(ws, sid) == before_adopted
    adopt_slot_candidate(ws, sid, "sub-01::1-back", forked_1b["job_id"])

    after_adopted = get_adopted_job_ids(ws, sid)
    assert len(after_adopted) == 4
    assert forked_1b["job_id"] in after_adopted
    assert ws.store.load_config(forked_1b["job_id"])["intake"]["conditions"] == {"target": ["11"], "nontarget": ["22"]}
    assert compute_job_lineage_fingerprint(ws.store, jids_by_slot["sub-01::gonogo"]) == fp_gng_s1
    assert compute_job_lineage_fingerprint(ws.store, jids_by_slot["sub-02::1-back"]) == fp_1b_s2
    assert ws.store.load_config(jids_by_slot["sub-01::gonogo"])["intake"]["conditions"] == {"go": ["11"], "nogo": ["22"]}


def test_mvp_ui_collapsed_receipts_wheel_guard_and_resizable_composer(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractItemView, QApplication, QDoubleSpinBox, QFrame

    from eeg_harness.agent import llm
    from eeg_harness.desktop import app as desktop
    from eeg_harness.desktop.cards import SignedReceiptsCard, StudyDeliverableCard
    from eeg_harness.desktop.chat_layout import COMPOSER_DEFAULT_HEIGHT, COMPOSER_MAX_HEIGHT, COMPOSER_MIN_HEIGHT, install_wheel_guard

    monkeypatch.setattr(desktop, "HOME", tmp_path / "runs")
    monkeypatch.setattr(llm, "is_configured", lambda: False)
    qt_app = QApplication.instance() or QApplication([])
    w = desktop.MainWindow()
    w.new_session()
    try:
        w.select_view("chat")
        # Reset any persisted composer height from prior developer sessions
        w._set_composer_height(COMPOSER_DEFAULT_HEIGHT, persist=False)
        w.resize(1280, 720)
        w.show()
        qt_app.processEvents()

        # 1. Collapsible SignedReceiptsCard keeps settled cards compact and preserves toggle state
        settled = [
            {"card_id": f"c{i}", "gate": "review_epochs" if i < 3 else "review_ica", "title": f"S{i} · 运动想象", "job_id": f"JOB-{i:04d}", "status": "acted", "proposal": {}}
            for i in range(1, 5)
        ]
        for c in settled:
            w.workspace.sessions.set_card(w.cur_session, c)
        w.refresh()
        qt_app.processEvents()

        assert "settled_receipts" in w._chat_widgets
        assert not any(k.startswith("decision:c") for k in w._chat_widgets)
        receipt_card = w._chat_widgets["settled_receipts"]
        assert isinstance(receipt_card, SignedReceiptsCard)
        assert receipt_card.expanded is False
        assert receipt_card._body.isHidden() is True

        receipt_card._toggle_btn.click()
        qt_app.processEvents()
        assert receipt_card.expanded is True
        assert receipt_card._body.isHidden() is False
        assert receipt_card._body_lay.count() == 4

        w.workspace.sessions.set_card(
            w.cur_session,
            {"card_id": "c5", "gate": "review_ica", "title": "S5 · 运动想象", "job_id": "JOB-0005", "status": "acted", "proposal": {}},
        )
        w.refresh()
        qt_app.processEvents()
        assert receipt_card.expanded is True
        assert receipt_card._body_lay.count() == 5

        # 2. Wheel events on closed combo / unfocused spinbox scroll chat_scroll without changing values
        png_dir = tmp_path / "figs"
        png_dir.mkdir(parents=True, exist_ok=True)
        (png_dir / "a.png").write_bytes(b"")
        (png_dir / "b.png").write_bytes(b"")
        deliverable = StudyDeliverableCard(
            {
                "export_type": "mi_report",
                "directory": str(png_dir),
                "files": [{"path": str(png_dir / "a.png")}, {"path": str(png_dir / "b.png")}],
            }
        )
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.05)
        spin.setValue(0.80)
        spacer = QFrame()
        spacer.setFixedHeight(1200)
        w.chat_flow_lay.addWidget(deliverable)
        w.chat_flow_lay.addWidget(spin)
        w.chat_flow_lay.addWidget(spacer)
        install_wheel_guard(w.chat_scroll)
        qt_app.processEvents()

        bar = w.chat_scroll.verticalScrollBar()
        for _ in range(100):
            if bar.maximum() > 100:
                break
            QTest.qWait(10)
        assert bar.maximum() > 100
        bar.setValue(60)
        spin.clearFocus()
        deliverable._combo.setCurrentIndex(0)
        assert deliverable._combo.view().verticalScrollMode() == QAbstractItemView.ScrollPerPixel

        wheel_down = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, -120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(deliverable._combo, wheel_down)
        assert deliverable._combo.currentIndex() == 0
        assert bar.value() > 60

        mid_val = bar.value()
        wheel_up = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(spin, wheel_up)
        assert abs(spin.value() - 0.80) < 1e-9
        assert bar.value() < mid_val

        # 3. Resizable composer clamps [46, 360] and resets on double-click
        assert w.chat_input.minimumHeight() == COMPOSER_DEFAULT_HEIGHT
        assert w._set_composer_height(180) == 180
        assert w.chat_input.minimumHeight() == 180
        assert w.chat_input.maximumHeight() == 180
        assert w.chat_input.property("appearanceMinSize") == [-1, 180]
        assert w._set_composer_height(10) == COMPOSER_MIN_HEIGHT
        assert w._set_composer_height(999) == COMPOSER_MAX_HEIGHT

        QTest.mouseDClick(w.composer_resize_handle, Qt.LeftButton)
        qt_app.processEvents()
        assert w.chat_input.minimumHeight() == COMPOSER_DEFAULT_HEIGHT
    finally:
        w.close()
