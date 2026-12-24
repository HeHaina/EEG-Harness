"""Batch 1 verification: HandleRegistry topology, profiler v2 high-res projection, and AskDecisionCard."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mne
import numpy as np

from eeg_harness.agent.intent import assert_redacted_payload
from eeg_harness.cli import _service
from eeg_harness.core.file_inspector import inspect_file
from eeg_harness.intake.profiler import intake_profile_v2
from eeg_harness.runtime.decisions import answer_card, create_card, supersede_pending_cards
from eeg_harness.runtime.handles import HandleRegistry


def _make_raw_fif(path: Path, *, sfreq: float = 250.0, with_events: bool = True, lowpass: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ch_names = ["Fp1", "Fz", "Cz", "Pz", "C3", "C4", "O1", "O2", "M1", "M2", "CB1", "CB2", "HEO", "VEO", "EKG", "Trigger"]
    ch_types = ["eeg"] * 12 + ["eog", "eog", "ecg", "stim"]
    info = mne.create_info(ch_names, sfreq, ch_types)
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 15e-6, size=(len(ch_names), int(sfreq * 20)))
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
    if lowpass is not None:
        raw.filter(None, lowpass, verbose="ERROR")
    if with_events:
        onsets = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        descs = ["800000", "11", "22", "11", "22", "800001"]
        raw.set_annotations(mne.Annotations(onsets, [0.0] * len(onsets), descs))
    raw.save(path, overwrite=True, verbose="ERROR")
    return path


def test_handle_registry_dual_task_topology_privacy_and_dealias(tmp_path):
    reg = HandleRegistry()
    root = tmp_path / "patient_study_secret_dir"
    paths_1back = [root / "队列A_1back" / f"S0{i}" / "record.cdt" for i in range(1, 6)]
    paths_gonogo = [root / "队列B_gonogo" / f"S0{i}" / "record.cdt" for i in range(1, 6)]
    topos_a = [reg.topology(p) for p in paths_1back]
    topos_b = [reg.topology(p) for p in paths_gonogo]

    # 10 records -> 5 unique subjects, 10 distinct slots, 2 distinct folder groups
    assert len({t["subject_handle"] for t in topos_a + topos_b}) == 5
    assert len({t["slot"] for t in topos_a + topos_b}) == 10
    assert len({t["group_handle"] for t in topos_a + topos_b}) == 2
    assert all(t["task_hint"] == "1back" for t in topos_a)
    assert all(t["task_hint"] == "gonogo" for t in topos_b)

    # Zero leakage of raw directory names or subject IDs
    assert_redacted_payload({"a": topos_a, "b": topos_b})
    sanitized = reg.sanitize(f"请只把 {root} 里的 S03 的 gonogo 坏段阈值改为 ±80 µV")
    assert "S03" not in sanitized and "patient_study_secret_dir" not in sanitized
    assert "SUBJ-03" in sanitized

    job = reg.bind("JOB", "JOB-abc12345")
    artifact = reg.bind("ART", "ART-abc12345")
    reply = reg.sanitize(f"{job} / {artifact} / JOB-99 / ART-01-suffix / JOB-abc12345 / ART-abc12345")
    assert reply.startswith("JOB-01 / ART-01") and reply.count("[ID]") == 4
    reg.check(reply)

    # Outbound dealiasing restores REC, SUBJ, and SLOT cleanly
    s03_gonogo_slot = topos_b[2]["slot"]
    shown = reg.display(f"已为 {s03_gonogo_slot}（{topos_b[2]['subject_handle']}）派生候选版本")
    assert "S03" in shown and "gonogo" in shown and s03_gonogo_slot not in shown


def test_intake_profile_v2_exposes_channel_roles_isi_resting_and_missing_companions(tmp_path):
    evt_path = _make_raw_fif(tmp_path / "队列A_1back" / "S01" / "sub-S01-raw.fif", with_events=True, lowpass=30.0)
    rest_path = _make_raw_fif(tmp_path / "静息闭眼" / "S01" / "rest-raw.fif", with_events=False)
    missing_cdt = tmp_path / "异常记录" / "X01" / "record.cdt"
    missing_cdt.parent.mkdir(parents=True, exist_ok=True)
    missing_cdt.write_bytes(b"incomplete")

    inspections = [inspect_file(p).to_dict() for p in (evt_path, rest_path, missing_cdt)]
    reg = HandleRegistry()
    profile, _ = intake_profile_v2(inspections, claims={"sfreq": 1000, "n_channels": 64}, handle_registry=reg)
    reg.check(profile)
    rows = profile["records"]
    assert len(rows) == 3

    r_evt, r_rest, r_miss = rows
    assert r_evt["scalp_count"] == 8
    assert r_evt["n_eeg_channels"] == inspections[0]["metadata"]["n_eeg_channels"]
    assert r_evt["n_located"] == inspections[0]["metadata"]["n_located"] >= 8
    assert set(r_evt["mastoid_channels"]) == {"M1", "M2"}
    assert set(r_evt["no_position_channels"]) == {"CB1", "CB2"}
    assert set(r_evt["aux_channels"]) == {"HEO", "VEO", "EKG"}
    assert r_evt["bookkeeping_candidates"] == ["800000", "800001"]
    assert r_evt["total_experimental_events"] == 4
    assert r_evt["adjacent_events"]["pairs"] == [
        {"from": "11", "to": "22", "count": 2, "min_ms": 2000.0, "max_ms": 2000.0},
        {"from": "22", "to": "11", "count": 1, "min_ms": 2000.0, "max_ms": 2000.0},
    ]
    assert r_evt["eventless_continuous"] is False
    assert abs(r_evt["isi_summary_ms"]["median"] - 2000.0) < 10.0
    assert r_evt["pre_filtered_lowpass_hz"] is not None and r_evt["pre_filtered_lowpass_hz"] <= 30.5
    assert "sfreq" in r_evt["claim_differences"]

    assert r_rest["eventless_continuous"] is True
    assert r_rest["total_experimental_events"] == 0
    assert r_rest["task_hint"] == "resting"

    assert r_miss["status"] == "missing_companion"
    assert ".dpa" in (r_miss.get("missing_extensions") or [])


def test_ask_decision_card_ui_and_bidirectional_supersede(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.cards import AskDecisionCard

    _, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]
    payload = {
        "settled_summary": ["带通 0.1–30 Hz · 50 Hz 陷波 · 平均参考已锁定"],
        "questions": [
            {
                "id": "triage",
                "category": "anomaly_triage",
                "question": "X01 缺少 .dpa 伴生文件、X02 事件码为三位数，如何处置？",
                "options": [
                    {"id": "isolate", "label": "跳过 X01 并隔离 X02，其余 10 条照跑", "description": "不影响 5 位正常受试者的双任务统计", "recommended": True},
                    {"id": "abort", "label": "先暂停全部任务，我补齐文件后再跑"},
                ],
                "allow_custom": True,
            }
        ],
    }
    card = create_card(ws.sessions, sid, payload)

    app = QApplication.instance() or QApplication([])
    captured = {}

    def on_submit(ans):
        captured["ans"] = ans
        return bool(answer_card(ws.sessions, sid, card["card_id"], ans))

    widget = AskDecisionCard(card, on_submit)
    assert widget.confirm.objectName() == "primary"
    widget.confirm.click()
    app.processEvents()
    assert captured["ans"]["triage"]["options"] == ["isolate"]
    assert not widget.isEnabled()
    assert any("[Human Decision]" in m.get("content", "") for m in ws.sessions.get(sid)["agent_ledger"])

    # Bidirectional equivalence: typing supersedes a second pending ask_decision card
    card2 = create_card(ws.sessions, sid, payload)
    assert supersede_pending_cards(ws.sessions, sid) is True
    stored = next(c for c in ws.sessions.get(sid)["pending_cards"] if c["card_id"] == card2["card_id"])
    assert stored["status"] == "expired" and stored["reason"] == "superseded_by_user_reply"
    widget.deleteLater()
    app.processEvents()
