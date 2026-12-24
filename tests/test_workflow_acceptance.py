# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Desktop checks for portable workflows and version-bound operations."""
import mne
import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox

from eeg_harness.application import protocols
from eeg_harness.application.guided import compile_raw
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.objects import Plan
from eeg_harness.core.store import JobStore
from eeg_harness.desktop.harness_chat import handle_run_turn
from eeg_harness.desktop.patch_card import resolve


@pytest.fixture(scope="module")
def accepted_jobs(tmp_path_factory):
    root = tmp_path_factory.mktemp("workflow-check")
    workspace = WorkspaceService(JobStore(root / "jobs"))
    jobs = workspace.store
    for i in (1, 2):
        raw = mne.io.RawArray(np.random.default_rng(i).normal(size=(6, 2400)) * 1e-6,
                              mne.create_info(["Fp1", "Fz", "C3", "C4", "Cz", "Pz"], 200, "eeg"), verbose=False)
        raw.set_montage("standard_1020")
        codes = ["11", "12"] * 4
        raw.set_annotations(mne.Annotations(np.arange(1, 9), [0.] * 8, codes))
        source = root / f"record-{i}-raw.fif"
        raw.save(source, verbose=False)
        jid = f"JOB-c0ffee{i}"
        plan = compile_raw(Plan(jid, "P3", "test", input_root=str(source)))
        jobs.create_job(plan)
        jobs.save_config(jid, {"reference": "average", "ica": {"n_components": 4, "method": "fastica"},
                               "record_interpolate": ["Fz"], "identity": {"subject_id": f"S00{i}"},
                               "filter": {"l_freq": 1, "h_freq": 40},
                               "epoch": {"tmin": -.2, "tmax": .6, "baseline": [-.2, 0]}})
        runner = workspace.runner
        assert runner.run(jid)["state"] == "awaiting_review"
        runner.confirm_intake(jid, {"source": "annotations", "conditions": {"Target": ["11"], "Other": ["12"]},
                                    "rules": [], "drop": [], "rename": {}})
        assert runner.run(jid)["state"] == "awaiting_review"
        review = jobs.load_review(jid, "review_ica")
        review.decide("modify", "user", applied={"remove": [3]})
        jobs.save_review(review)
        assert runner.run(jid)["state"] == "awaiting_review"
        runner.confirm_epochs(jid)
        assert runner.run(jid)["state"] == "completed"
    return jobs


@pytest.fixture
def desktop(accepted_jobs, monkeypatch):
    from eeg_harness.desktop import app as module

    monkeypatch.setattr(module, "HOME", accepted_jobs.root)
    app = QApplication.instance() or QApplication([])
    window = module.MainWindow()
    sid = window.workspace.new_session()["session_id"]
    window.cur_session = sid
    msg = window.workspace.sessions.add_message(sid, "user", "P3")
    for i in (1, 2):
        window.workspace.sessions.link_run(sid, {"job_id": f"JOB-c0ffee{i}"}, msg["message_id"])
    window.cur = "JOB-c0ffee1"
    window.refresh()
    yield app, window, sid
    window.close()
    app.processEvents()


def test_save_same_confirmed_workflow_from_workbench_and_chat(desktop):
    from eeg_harness.desktop.chat_timeline import RunCard, RunCardModel

    app, window, _ = desktop
    label = "把这次分析存为我的流程"

    def accept():
        dialog = app.activeModalWidget()
        next(button for button in dialog.findChildren(QPushButton) if button.text() == label).click()

    action = next(action for action in window.wb_process.menu().actions() if action.text() == label)
    QTimer.singleShot(0, accept)
    action.trigger()
    root = window.store.root / "_protocols"
    first, = list(root.glob("*.json"))
    payload = protocols.load(window.store.root, first.stem)
    assert payload["values"]["ica"]["method"] == "fastica"
    first.unlink()
    card = RunCard(window, RunCardModel(window.cur, "P3", window.store.snapshot(window.cur)))
    QTimer.singleShot(0, accept)
    card.save_flow.click()
    assert list(root.glob("*.json")) == [first]
    restarted = JobStore(window.store.root)
    assert protocols.load(restarted.root, first.stem) == payload


def test_conflicting_dictionary_and_numeric_only_evidence(accepted_jobs):
    template = protocols.project_execution(accepted_jobs, "JOB-c0ffee1")
    template["values"]["reference_channels"] = ["M1", "M2"]
    profiles = [{"path": "other", "sfreq": 200, "channels": [],
                 "event_sources": {"annotations": {"11": 4, "12": 4}}}]
    numeric, = protocols.preview_protocol_match(template, profiles)
    conflict, = protocols.preview_protocol_match(template, [{**profiles[0], "event_dictionary": {"11": "Non-target"}}])
    assert numeric["events"][0]["semantic"] == "unverified"
    assert conflict["events"][0] == dict(code="11", conditions=["Target"], count=4, actual="Non-target", semantic="conflict")
    assert conflict["missing_reference"] == ["M1", "M2"]
    assert "record_interpolate" not in template["values"]
    assert "remove" not in template["values"]["ica"]
    for field in ("bad_trials", "bad_intervals_s"):
        assert field not in template["values"]["intake"]


def test_offline_card_opens_original_owner_and_kde_confirmation_is_idempotent(desktop, monkeypatch):
    from eeg_harness.desktop.chat_timeline import message_widget
    from eeg_harness.desktop.viewers import EpochsViewer

    _, window, sid = desktop
    seen = []
    monkeypatch.setattr(EpochsViewer, "open_trial_image", lambda panel, channel: seen.append((panel.job_id, channel)))
    window.chat_use_model.setChecked(False)
    assert handle_run_turn(window, sid, "查看 Pz 试次热图")
    last = window.workspace.sessions.get(sid)["messages"][-1]
    window.cur = "JOB-c0ffee2"
    window.load_snapshot()
    card = message_widget(window, last)
    card.findChild(QPushButton).click()
    assert seen == [("JOB-c0ffee1", "Pz")]
    assert handle_run_turn(window, sid, "聚合改为 KDE，与上一版对比")
    proposal = window.workspace.sessions.get(sid)["messages"][-1]
    assert proposal["proposal"]["base_job_id"] == "JOB-c0ffee1"
    window.cur = "JOB-c0ffee2"
    first = resolve(window, sid, proposal["message_id"], True, True)
    resolve(window, sid, proposal["message_id"], True, True)
    runs = window.workspace.sessions.get(sid)["runs"]
    assert sum(run["job_id"] == first for run in runs) == 1
    assert window.workspace.runner.run(first)["state"] == "completed"
    assert any(art.step == "reuse_reviewed_epochs" for art in window.store.load_manifest(first).artifacts)


def test_external_average_same_missing_epochs_at_button_and_offline_chat(desktop, tmp_path, monkeypatch):
    _, window, sid = desktop
    source = tmp_path / "average-ave.fif"
    evoked = mne.EvokedArray(np.ones((1, 100)) * 1e-6, mne.create_info(["Pz"], 100, "eeg"), verbose=False)
    evoked.save(source, verbose=False)
    assert window.open_path_viewer(str(source), standalone=True, embed=True)
    window.chat_use_model.setChecked(False)
    seen = []
    monkeypatch.setattr(QMessageBox, "information", lambda _, title, text: seen.append(text))
    window.propose_workbench_action("epoch_image")
    assert handle_run_turn(window, sid, "查看 Pz 试次热图")
    reply = window.workspace.sessions.get(sid)["messages"][-1]["text"]
    assert seen == [reply]
    assert "没有单试次分段" in reply
