# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import numpy as np
import mne
import pytest

from eeg_harness import cli
from eeg_harness.application.sessions import SessionStore
from eeg_harness.core.store import JobStore


def _make_raw_fif(tmp_path):
    sfreq = 250.0
    ch_names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "Oz", "F3", "F4"]
    rng = np.random.default_rng(7)
    data = rng.normal(0, 15e-6, size=(len(ch_names), int(sfreq * 6)))
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(mne.Annotations(onset=[1.0, 2.5, 4.0], duration=[0.1, 0.1, 0.1], description=["1", "2", "1"]))
    out = tmp_path / "sample-raw.fif"
    raw.save(out, overwrite=True, verbose="ERROR")
    return out


def _run_cli(capsys, argv):
    code = cli.main(argv)
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_cli_session_chat_proposal_and_export(tmp_path, capsys):
    ws_dir = tmp_path / "runs"
    raw_path = _make_raw_fif(tmp_path)

    code, res_new = _run_cli(capsys, ["session", "new", "--workspace", str(ws_dir), "--data", str(raw_path), "--json"])
    assert code == 0
    assert res_new["ok"] is True
    sid = res_new["session_id"]
    assert len(res_new["runs"]) == 1
    jid = res_new["runs"][0]["job_id"]

    # Negation gate: must not create proposal or mutate
    code, res_neg = _run_cli(
        capsys,
        ["chat", "--workspace", str(ws_dir), "--session", sid, "--message", "不要追加 Alpha wPLI，只查看已有结果", "--no-use-model", "--json"],
    )
    assert code == 0
    assert res_neg["mode"] == "negated_gate"
    assert "proposal_id" not in res_neg

    # Proposal creation (lowpass parameter fork)
    code, res_prop = _run_cli(
        capsys,
        ["chat", "--workspace", str(ws_dir), "--session", sid, "--message", "把低通改到 20 Hz", "--no-use-model", "--json"],
    )
    assert code == 0
    assert res_prop["mode"] == "fork_proposal"
    pid = res_prop["proposal_id"]
    assert pid.startswith("PR-")

    # Verify SessionStore persistence (GUI-compatible)
    sessions = SessionStore(ws_dir / "_sessions")
    sess = sessions.get(sid)
    assert any((m.get("proposal") or {}).get("proposal_id") == pid for m in sess["messages"])

    # Approve proposal
    code, res_app = _run_cli(
        capsys,
        ["proposal", "approve", "--workspace", str(ws_dir), "--session", sid, "--id", pid, "--json"],
    )
    assert code == 0
    assert res_app["status"] == "accepted"
    derived_id = res_app["derived_job_id"]
    assert JobStore(ws_dir).exists(derived_id)

    # Target conflict clarification (explicit ID)
    code, res_clarify = _run_cli(
        capsys,
        [
            "chat",
            "--workspace",
            str(ws_dir),
            "--session",
            sid,
            "--active-record",
            derived_id,
            "--active-card",
            jid,
            "--message",
            f"把 {derived_id} 的低通改成 15 Hz",
            "--no-use-model",
            "--json",
        ],
    )
    assert code == 0
    assert res_clarify["mode"] == "clarify"
    assert res_clarify["provider"] == "rules"
    assert res_clarify["intent_origin"] == "local_gate"

    # Target conflict clarification (deictic "当前这人" vs cited card)
    code, res_deictic = _run_cli(
        capsys,
        [
            "chat",
            "--workspace",
            str(ws_dir),
            "--session",
            sid,
            "--active-record",
            derived_id,
            "--active-card",
            jid,
            "--message",
            "把当前这人的低通改成 15 Hz",
            "--no-use-model",
            "--json",
        ],
    )
    assert code == 0
    assert res_deictic["mode"] == "clarify"
    assert len(res_deictic["choices"]) == 2

    # Word export
    exp_dir = tmp_path / "exports"
    code, res_exp = _run_cli(
        capsys,
        ["export", "--workspace", str(ws_dir), "--session", sid, "--type", "word", "--out", str(exp_dir), "--json"],
    )
    assert code == 0
    assert len(res_exp["files"]) == 1
    assert res_exp["files"][0]["path"].endswith(".docx")


@pytest.mark.parametrize("use_memberships", [False, True])
def test_cli_session_add_dedup_review_and_cohort_tensor(tmp_path, capsys, use_memberships):
    ws_dir = tmp_path / "runs"
    raw_a = _make_raw_fif(tmp_path / "sub_a" if (tmp_path / "sub_a").mkdir(exist_ok=True) or True else tmp_path)
    # Create exact byte copy for dedup check, plus a second distinct recording
    dup_dir = tmp_path / "sub_a_copy"
    dup_dir.mkdir()
    raw_a_dup = dup_dir / "sample-raw.fif"
    raw_a_dup.write_bytes(raw_a.read_bytes())

    sub_b_dir = tmp_path / "sub_b"
    sub_b_dir.mkdir()
    sfreq = 250.0
    ch_names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "Oz", "F3", "F4"]
    rng = np.random.default_rng(19)
    data_b = rng.normal(0, 15e-6, size=(len(ch_names), int(sfreq * 6)))
    info_b = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw_b_obj = mne.io.RawArray(data_b, info_b, verbose="ERROR")
    raw_b_obj.set_annotations(mne.Annotations(onset=[1.0, 2.5, 4.0], duration=[0.1, 0.1, 0.1], description=["1", "2", "1"]))
    raw_b = sub_b_dir / "sample-raw.fif"
    raw_b_obj.save(raw_b, overwrite=True, verbose="ERROR")

    code, res_new = _run_cli(capsys, ["session", "new", "--workspace", str(ws_dir), "--data", str(raw_a), "--json"])
    assert code == 0
    sid = res_new["session_id"]
    jid_a = res_new["runs"][0]["job_id"]

    # Add duplicate + distinct recording to same session
    code, res_add = _run_cli(
        capsys,
        ["session", "add", "--workspace", str(ws_dir), "--session", sid, "--data", str(raw_a_dup), str(raw_b), "--json"],
    )
    assert code == 0
    assert len(res_add["duplicates"]) == 1
    assert len(res_add["runs"]) == 1
    jid_b = res_add["runs"][0]["job_id"]

    # Session status reports both runs
    code, res_stat = _run_cli(capsys, ["session", "status", "--workspace", str(ws_dir), "--session", sid, "--json"])
    assert code == 0
    assert res_stat["run_count"] == 2

    # Review list & submit on jid_a (if any pending gate exists)
    code, res_rlist = _run_cli(capsys, ["review", "list", "--workspace", str(ws_dir), "--session", sid, "--job-id", jid_a, "--json"])
    assert code == 0
    assert len(res_rlist["jobs"]) == 1

    # Save synthetic epochs artifacts into both jobs and verify multi-job cohort tensor export
    store = JobStore(ws_dir)
    for jid, subj_id, seed in ((jid_a, "SUB-A", 1), (jid_b, "SUB-B", 2)):
        work = store.job_dir(jid) / "work"
        work.mkdir(parents=True, exist_ok=True)
        ep_data = np.random.default_rng(seed).normal(0, 10e-6, size=(4, len(ch_names), 50))
        events = np.array([[10, 0, 1], [30, 0, 2], [50, 0, 1], [70, 0, 2]])
        ep_obj = mne.EpochsArray(ep_data, mne.create_info(ch_names, sfreq, "eeg"), events=events, event_id={"c1": 1, "c2": 2}, verbose="ERROR")
        if use_memberships:
            import pandas as pd
            names = ["right", "left"] if jid == jid_a else ["left", "right"]
            with mne.use_log_level("ERROR"):
                ep_obj.metadata = pd.DataFrame({"eh_condition_ids": [json.dumps([name]) for name in names * 2]})
        ep_file = work / "epochs-epo.fif"
        ep_obj.save(ep_file, overwrite=True, verbose="ERROR")
        man = store.load_manifest(jid)
        from eeg_harness.core.objects import Artifact, new_id, sha256_file
        art = Artifact(artifact_id=new_id("ART"), kind="epochs", step="build_epochs", path="epochs-epo.fif", sha256=sha256_file(ep_file))
        man.artifacts.append(art)
        store.save_manifest(man)
        store.activate(jid, "epochs", art)
        cfg = store.load_config(jid) or {}
        if use_memberships:
            cfg["confirmed_intake"] = {"conditions": {"right": ["9"], "left": ["5"]}}
        cfg["identity"] = {"subject_id": subj_id}
        store.save_config(jid, cfg)

    exp_dir = tmp_path / "tensor_out"
    code, res_tensor = _run_cli(
        capsys,
        ["export", "--workspace", str(ws_dir), "--session", sid, "--type", "tensor", "--job-ids", jid_a, jid_b, "--out", str(exp_dir), "--json"],
    )
    assert code == 0
    meta_entry = next(f for f in res_tensor["files"] if f["path"].endswith("tensor_meta.json"))
    meta = json.loads(open(meta_entry["path"], encoding="utf-8").read())
    assert meta["shape"] == [8, 8, 50]
    assert meta["channels"] == ch_names
    assert meta["subjects"] == ["SUB-A", "SUB-B"]
    assert meta["n_folds"] == 2
    assert meta["event_id"] == ({"right": 9, "left": 5} if use_memberships else {"c1": 1, "c2": 2})
    labels = exp_dir / "cohort-2-y.npy"
    assert np.load(labels).tolist() == ([9, 5] * 2 + [5, 9] * 2 if use_memberships else [1, 2] * 4)
    from eeg_harness.runtime.verifier import _tensor_matches
    members = [{"job_id": jid_a, "subject_id": "SUB-A"}, {"job_id": jid_b, "subject_id": "SUB-B"}]
    assert _tensor_matches(list(exp_dir.iterdir()), members, store)
    np.save(labels, np.roll(np.load(labels), 1))
    assert not _tensor_matches(list(exp_dir.iterdir()), members, store)
    if use_memberships:
        opts = {"conditions": ["left"]}
        args = ["export", "--workspace", str(ws_dir), "--session", sid, "--type", "tensor",
                "--job-ids", jid_a, jid_b, "--out", str(exp_dir), "--json", "--tensor-options"]
        code, reply = _run_cli(capsys, [*args, json.dumps(opts)])
        assert code == 0, reply
        assert np.load(labels).tolist() == [5, 5, 5, 5]
        meta = json.loads((exp_dir / "cohort-2-tensor_meta.json").read_text(encoding="utf8"))
        assert meta["epoch_indices_by_job"] == {jid_a: [1, 3], jid_b: [0, 2]}
        assert _tensor_matches(list(exp_dir.iterdir()), members, store, opts)
        assert not _tensor_matches(list(exp_dir.iterdir()), members, store)
        merged = {"labels": {"right": 0, "left": 0}}
        assert _run_cli(capsys, [*args, json.dumps(merged)])[0] == 0
        assert np.load(labels).tolist() == [0] * 8
        for invalid in ({"conditions": ["unknown"]}, {"labels": {"left": True}},
                        {"conditions": ["right"], "labels": {"left": 1}}, {"labels": {}}):
            assert _run_cli(capsys, [*args, json.dumps(invalid)])[0] == 1
        assert _tensor_matches(list(exp_dir.iterdir()), members, store, merged)


def test_cohort_labels_reject_ambiguous_trials_and_align_codebooks():
    import pandas as pd
    from types import SimpleNamespace
    from eeg_harness.export.dl import cohort_labels

    def config(job):
        codes = [1, 2] if job == "A" else [2, 1]
        return {"confirmed_intake": {"conditions": {"right": [codes[0]], "left": [codes[1]]}}}

    ep = mne.EpochsArray(np.ones((2, 1, 10)), mne.create_info(["Cz"], 100, "eeg"),
                         metadata=pd.DataFrame({"eh_condition_ids": ['["right"]', '["left"]']}), verbose="ERROR")
    store = SimpleNamespace(load_config=config)
    mapping, y = cohort_labels(store, {"A": ep, "B": ep})
    assert mapping == {"left": 1, "right": 2}
    assert y.tolist() == [2, 1, 2, 1]
    ep.metadata.loc[0, "eh_condition_ids"] = '["right", "left"]'
    with pytest.raises(ValueError, match="single_condition"):
        cohort_labels(store, {"A": ep})


def test_cohort_script_export_covers_each_job_and_rolls_back_on_error(tmp_path, capsys, monkeypatch):
    from eeg_harness.report import script_export
    from eeg_harness.core.objects import Plan
    from pathlib import Path

    store, ws = cli._service(tmp_path / "runs")
    sid = ws.sessions.create()["session_id"]
    jobs = ["JOB-0001", "JOB-0002"]
    for job in jobs:
        store.create_job(Plan(job, "export", "erp"))
        ws.sessions.link_run(sid, {"job_id": job})
    out = tmp_path / "scripts"
    args = ["export", "--workspace", str(store.root), "--session", sid, "--type", "mne",
            "--job-ids", *jobs, "--out", str(out), "--json"]

    def fail_second(store, job, dest):
        if job == jobs[1]:
            raise ValueError("unverified")
        dest.write_bytes(job.encode())

    monkeypatch.setattr(script_export, "export_preprocessing", fail_second)
    assert _run_cli(capsys, args)[0] == 1
    assert not list(out.rglob("*.zip"))
    monkeypatch.setattr(script_export, "export_preprocessing", lambda store, job, dest: dest.write_bytes(job.encode()))
    code, reply = _run_cli(capsys, args)
    assert code == 0
    assert [Path(f["path"]).read_text() for f in reply["files"]] == jobs


def test_cli_proposal_reject(tmp_path, capsys):
    ws_dir = tmp_path / "runs"
    raw_path = _make_raw_fif(tmp_path)
    code, res_new = _run_cli(capsys, ["session", "new", "--workspace", str(ws_dir), "--data", str(raw_path), "--json"])
    assert code == 0
    sid = res_new["session_id"]

    code, res_prop = _run_cli(
        capsys,
        ["chat", "--workspace", str(ws_dir), "--session", sid, "--message", "把低通改到 25 Hz", "--no-use-model", "--json"],
    )
    assert code == 0
    pid = res_prop["proposal_id"]

    code, res_rej = _run_cli(
        capsys,
        ["proposal", "reject", "--workspace", str(ws_dir), "--session", sid, "--id", pid, "--json"],
    )
    assert code == 0
    assert res_rej["status"] == "cancelled"
    assert res_rej["derived_job_id"] is None
