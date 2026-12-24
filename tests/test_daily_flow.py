# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
import numpy as np
import pytest
from eeg_harness.application import protocols
from eeg_harness.application.record_patch import parse, validate
from eeg_harness.desktop.chat_drop import primary_paths
from eeg_harness.application.sessions import SessionStore


def test_session_and_drop(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    sid = store.create()["session_id"]
    job = tmp_path / "JOB-synthetic"
    job.mkdir()
    store.link_run(sid, {"job_id": job.name})
    store.organize(sid, title="新对话", pinned=True, archived=True)
    store.add_message(sid, "user", "保留标题")
    assert (
        store.get(sid)["title"] == "新对话"
        and job.is_dir()
        and store.get(sid)["runs"][0]["job_id"] == job.name
    )
    vh, dat, mark = [
        tmp_path / name for name in ("s.vhdr", "stream.eeg", "events.vmrk")
    ]
    vh.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nDataFile=stream.eeg\nMarkerFile=events.vmrk\n"
    )
    dat.touch()
    mark.touch()
    assert primary_paths([mark, dat, vh]) == [str(vh)]
    for names in (
        ("a.cdt", "a.cdt.dpa", "a.cdt.cef"),
        ("a.set", "a.fdt"),
        ("sub-a_eeg.edf", "sub-a_events.tsv"),
    ):
        files = [tmp_path / n for n in names]
        for f in files:
            f.touch()
        assert primary_paths(files) == [str(files[0])]


def test_protocol(tmp_path):
    cfg = dict(
        subject_id="private",
        record_interpolate=["Fp1"],
        reference_channels=["M1", "M2"],
        filter={"l_freq": 1, "h_freq": 40},
        epoch={"baseline": [-0.2, 0]},
        confirmed_intake={
            "source": "annotations",
            "conditions": {"A": ["1"]},
            "drop": ["Fp1", "EOG"],
            "bad_trials": [42],
        },
    )
    p = protocols.project(cfg, [], [dict(name="EOG", type="eog")])
    ident = protocols.save(tmp_path, p)
    assert protocols.load(tmp_path, ident) == p
    assert all(x not in json.dumps(p) for x in ("private", "Fp1", "bad_trials"))
    base = dict(
        path="synthetic",
        sfreq=200,
        channels=[dict(name=c, kind="eeg") for c in ("M1", "M2", "EOG")],
        event_sources={"annotations": {"1": 3}},
    )
    rows = protocols.preview_protocol_match(
        p,
        [
            base,
            {**base, "event_sources": {"annotations": {"11": 3}}},
            {**base, "bads": ["M2"]},
        ],
    )
    assert [r["status"] for r in rows] == ["match", "map", "conflict"]


def test_frozen_visits_and_wide(tmp_path):
    from test_study_stats import make_member
    from eeg_harness.core.store import JobStore
    from eeg_harness.core.study import StudyStore
    from eeg_harness.application.study_series import wide, series

    jobs = JobStore(tmp_path)
    st = StudyStore(jobs)
    members = [make_member(jobs, i) for i in (1, 2, 3)]
    for m in members:
        job_state=jobs.load_job(m["job_id"]);job_state["state"]="completed";jobs.save_job(job_state)
    for m, v in zip(members, ("pre", "post", "pre")):
        m["identity"] = dict(subject_id="S", session_id=v)
    with pytest.raises(ValueError):
        st.create(members, design="longitudinal")
    with pytest.raises(ValueError):
        st.create(members[:2], design="cross_sectional")
    sid = st.create(
        members[:2],
        design="longitudinal",
        excluded_members=[dict(job_id="JOB-3", reason="superseded_fork")],
    )["id"]
    x, waves = series(st, sid, "face_intact", "P7")
    rows = wide(st, sid, "face_intact", "P7", 100, 200)
    assert len(waves) == 2 and len(rows) == 1 and rows[0]["study_id"] == sid
    assert {m["job_id"] for m, _ in waves} == {
        rows[0]["pre | job_id"],
        rows[0]["post | job_id"],
    }
    assert st.refresh(sid)["id"] == sid


def test_baseline_end_to_end(tmp_path):
    import mne
    from eeg_harness.core.store import JobStore
    from eeg_harness.core.objects import Plan
    from eeg_harness.application.guided import compile_raw
    from eeg_harness.application.workspace import WorkspaceService
    from eeg_harness.application.derive import fork_run_with_patch
    from eeg_harness.desktop.patch_card import propose, resolve
    from eeg_harness.agent.harness_loop import harness_turn

    raw = mne.io.RawArray(
        np.random.default_rng(7).normal(size=(5, 2000)) * 1e-6,
        mne.create_info(["Fp1", "Fz", "C3", "C4", "Pz"], 200, "eeg"),
        verbose=False,
    )
    raw.set_montage("standard_1020")
    raw.set_annotations(mne.Annotations([1, 3, 5, 7], [0] * 4, ["1", "2"] * 2))
    path = tmp_path / "synthetic_raw.fif"
    raw.save(path, verbose=False)
    ws = WorkspaceService(JobStore(tmp_path / "runs"))
    sid = ws.new_session()["session_id"]
    store = ws.store
    jid = "JOB-c0ffee"
    plan = Plan(jid, "合成 ERP", "test", input_root=str(path))
    compile_raw(plan)
    store.create_job(plan)
    ws.sessions.link_run(sid, dict(job_id=jid, input_root=str(path)))
    cfg = dict(
        ica={"n_components": 3},
        filter={"l_freq": 1, "h_freq": 40},
        reference="average",
        epoch={"tmin": -0.2, "tmax": 0.6, "baseline": None},
    )
    store.save_config(jid, cfg)

    def run(j, gate):
        state = ws.runner.run(j)
        assert state["state"] == "awaiting_review", state
        rv = store.load_review(j, gate)
        assert rv and rv.decision == "pending"
        return rv

    rv = run(jid, "review_intake")
    ws.runner.confirm_intake(
        jid, {**rv.proposal, "conditions": {"A": ["1"], "B": ["2"]}}
    )
    rv = run(jid, "review_ica")
    rv.decide("modify", "user", applied={"remove": []})
    store.save_review(rv)
    run(jid, "review_epochs")
    ws.runner.confirm_epochs(jid)
    assert ws.runner.run(jid)["state"] == "completed"
    before = store.snapshot(jid)
    with pytest.raises(ValueError, match="双侧"):
        validate(store, jid, cfg, parse("重参考换成 M1/M2 双侧乳突"))
    with pytest.raises(ValueError, match="带通"):
        validate(store, jid, cfg, parse("带通改成 1-100 Hz"))
    assert parse("带通改成 1-40 Hz，再删通道") is None
    window = SimpleNamespace(
        workspace=ws, store=store, cur=jid, cur_session=sid, worker=None
    )
    text = "基线改成 -150~0 ms，跟上一版比一下"
    turn = harness_turn(ws, sid, jid, text, False)

    def draft():
        msg = ws.sessions.add_message(sid, "user", text)
        propose(window, sid, msg, turn, text)
        return ws.sessions.get(sid)["messages"][-1]["message_id"]

    mid = draft()
    assert resolve(window, sid, mid, False, True) is None
    assert len(ws.sessions.get(sid)["runs"]) == 1
    mid = draft()
    child = resolve(window, sid, mid, True, True)
    assert resolve(window, sid, mid, True, True) is None
    assert len(ws.sessions.get(sid)["runs"]) == 2
    run(child, "review_epochs")
    assert store.load_review(child, "review_ica") is None
    assert any(
        e["action"] == "ica.reused_reviewed_raw"
        for e in store.snapshot(child)["events"]
    )
    assert store.load_config(child)["epoch"]["baseline"] == [-0.15, 0]
    assert store.snapshot(jid) == before
    ws.runner.confirm_epochs(child)
    assert ws.runner.run(child)["state"] == "completed"
    (a,) = store.load_manifest(child).by_kind("comparison")
    from eeg_harness.desktop.overlay_card import overlay

    _, ch, t, y, z = overlay(
        store, child, store.job_dir(child) / "work" / a.path, a.sha256, {jid, child}
    )
    assert ch == "Pz" and np.isfinite(y - z).all() and abs((y - z).mean()) > 1e-6

    from eeg_harness.report.reproduce import export_reproduction
    import subprocess, sys, zipfile
    archive=tmp_path/"repro.zip"
    export_reproduction(store,child,archive)
    bundle=tmp_path/"external"
    with zipfile.ZipFile(archive) as z:
        assert {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"} <= set(z.namelist())
        frozen = json.loads(z.read("snapshot.json"))
        assert frozen["plan"]["raw_request"] == frozen["plan"]["input_root"] == ""
        assert frozen["input_manifest"]["records"][0].keys() == {"sha256"}
        assert all("decided_by" not in item for item in frozen["reviews"])
        z.extractall(bundle)
    proc=subprocess.run([sys.executable,str(bundle/"reproduce.py"),str(path),str(tmp_path/"replay")],cwd=bundle,capture_output=True,timeout=90)
    assert proc.returncode==0,(proc.stderr or proc.stdout).decode(errors="replace")
    audit=json.loads((tmp_path/"replay/verification.json").read_bytes())
    assert audit["expected"] and not audit["mismatches"]


def test_source_psd_is_continuous_ic():
    import mne
    from scipy.signal import welch
    from eeg_harness.pipeline.review_preview import source_evidence

    raw = mne.io.RawArray(
        np.random.default_rng(431).normal(size=(4, 600)) * 1e-6,
        mne.create_info(["Fz", "Pz", "C3", "C4"], 100, "eeg"),
        verbose=False,
    )
    fit = mne.preprocessing.ICA(n_components=3, random_state=4, max_iter=30).fit(
        raw, verbose=False
    )
    proof = source_evidence(raw, fit, start=50, seconds=2)
    real = fit.get_sources(raw).get_data()[:, 50:250]
    f, power = welch(real, fs=100, nperseg=200, axis=-1)
    np.testing.assert_allclose(proof["sources"], real)
    np.testing.assert_allclose(proof["psd_db"], 10 * np.log10(power))
    np.testing.assert_array_equal(proof["freqs"], f)


from test_chat_journal import window, job, wait


def test_qt_drop_binding_and_review_keys(window, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt, QEvent
    from PySide6.QtGui import QDropEvent, QKeyEvent
    from eeg_harness.desktop.review_modal import ReviewFlowController
    import mne

    app, w = window
    p = tmp_path / "drop_raw.fif"
    raw = mne.io.RawArray(
        np.zeros((2, 300)), mne.create_info(["C3", "C4"], 100, "eeg"), verbose=False
    )
    raw.set_annotations(mne.Annotations([1], [0], ["1"]))
    raw.save(p, verbose=False)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p))])
    event = QDropEvent(
        QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
    )
    w.select_view("chat")
    w.dropEvent(event)
    wait(app, lambda: "1 类事件" in w.chat_drop.result[0])
    sid = w.cur_session
    old = w.chat_drop.key
    assert not w.workspace.sessions.get(sid)["runs"]
    w.new_session()
    w.chat_drop.updated(old, "错误回填", "")
    assert w.chat_drop.result is None or "错误回填" not in w.chat_drop.result[0]
    msg = w.workspace.sessions.add_message(w.cur_session, "user", "合成批次")[
        "message_id"
    ]
    a, b = [job(w, j, msg, "review_ica") for j in ("JOB-aa", "JOB-bb")]
    w.cur = a
    w.refresh()
    d = ReviewFlowController(w, [a, b])
    d.show()
    d.activateWindow()
    d.grid.setFocus()
    wait(app, lambda: d.sign_btn.isEnabled())

    def send(kind, key, mod=Qt.NoModifier, repeat=False):
        evt = QKeyEvent(kind, key, mod, "", repeat)
        app.sendEvent(d, evt)

    saved = d.payload()
    send(QEvent.KeyPress, Qt.Key_Space)
    assert d.keys.before
    send(QEvent.KeyRelease, Qt.Key_Space, repeat=True)
    assert d.keys.before and d.payload() == saved
    send(QEvent.KeyRelease, Qt.Key_Space)
    assert not d.keys.before
    send(QEvent.KeyPress, Qt.Key_Control, Qt.ControlModifier)
    send(QEvent.KeyPress, Qt.Key_Return, Qt.ControlModifier)
    wait(app, lambda: d.idx == 1 and d.sign_btn.isEnabled())
    send(QEvent.KeyPress, Qt.Key_Return, Qt.ControlModifier, True)
    assert d.w.store.load_review(b, "review_ica").decision == "pending"
    send(QEvent.KeyRelease, Qt.Key_Return, Qt.ControlModifier)
    send(QEvent.KeyRelease, Qt.Key_Control)
    assert not d.keys.blocked
    d.reject()
    wait(app, lambda: not w.worker)


def test_qt_pending_card_no_double_submit(window, monkeypatch):
    from eeg_harness.desktop.patch_card import propose
    from PySide6.QtWidgets import QPushButton

    app, w = window
    sid = w.cur_session
    s = w.workspace.sessions
    msg = s.add_message(sid, "user", "合成修改")
    jid = job(w, "JOB-abc", msg["message_id"])
    w.cur = jid
    turn = dict(
        base=jid,
        patch={"ica": {"n_components": 3}},
        changes=[dict(key="ica.n_components", before=2, after=3)],
        compare=False,
    )

    def card():
        propose(w, sid, msg, turn, "合成修改")
        w.refresh()
        app.processEvents()
        return next(v for k, v in w._chat_widgets.items() if k.endswith("pending"))

    def button(widget, name):
        return next(b for b in widget.findChildren(QPushButton) if b.text() == name)

    btn = button(card(), "取消")
    btn.click()
    assert len(s.get(sid)["runs"]) == 1
    monkeypatch.setattr(w, "run_to_gate", lambda: None)
    widget = card()
    btn = button(widget, "确认建新版")
    btn.click()
    btn.click()
    st = s.get(sid)
    assert (
        len(st["runs"]) == 2
        and st["messages"][-1]["proposal"]["derived_job_id"] == st["runs"][-1]["job_id"]
    )


def test_protocol_qt_preview_before_creation(window, tmp_path):
    from PySide6.QtWidgets import QPushButton, QApplication
    from PySide6.QtCore import QTimer
    import mne

    app, w = window
    folder = tmp_path / "batch"
    folder.mkdir()
    for name, codes in (("one", ["1", "2"]), ("two", ["11", "12"])):
        raw = mne.io.RawArray(
            np.random.default_rng(9).normal(size=(3, 800)) * 1e-6,
            mne.create_info(["C3", "C4", "Pz"], 200, "eeg"),
            verbose=False,
        )
        raw.set_annotations(mne.Annotations([1, 2], [0, 0], codes))
        raw.save(folder / (name + "_raw.fif"), verbose=False)
    protocol = protocols.project(
        dict(
            confirmed_intake=dict(
                source="annotations", conditions={"A": ["1"], "B": ["2"]}
            )
        ),
        [],
    )
    ident = protocols.save(w.store.root, protocol)
    sid = w.cur_session
    w.workspace.sessions.update_draft(sid, protocol_id=ident)
    w.chat_drop.attach([str(folder)])
    wait(
        app,
        lambda: any(
            m["kind"] == "protocol_preview"
            for m in w.workspace.sessions.get(sid)["messages"]
        ),
    )
    session = w.workspace.sessions.get(sid)
    assert not session["runs"]
    with pytest.raises(ValueError, match="匹配清单"):
        w.workspace.create_executions(sid, "计算ERP", guided=True)

    def accept():
        dialog = QApplication.activeModalWidget()
        next(
            b
            for b in dialog.findChildren(QPushButton)
            if b.text() == "只挂载已确认的匹配记录"
        ).click()

    QTimer.singleShot(20, accept)
    next(
        b
        for b in w.chat_flow.findChildren(QPushButton)
        if b.text() == "核对清单与事件映射"
    ).click()
    session = w.workspace.sessions.get(sid)
    assert not session["runs"] and len(session["draft"]["protocol_matches"]) == 1
    runs = w.workspace.create_executions(sid, "计算ERP", guided=True)["runs"]
    assert (
        len(runs) == 1
        and "one_raw.fif" in runs[0]["input_root"]
        and w.store.load_plan(runs[0]["job_id"]).parsed["protocol_id"] == ident
    )


def test_inline_event_roles_guard():
    from eeg_harness.desktop.intake_card import is_simple_intake
    ev={"counts":{"annotations":{"1":7,"2":4}},"channels":[{"name":"Pz","type":"eeg"}]}
    p={"source":"annotations","conditions":{},"rename":{},"drop":[]}
    assert is_simple_intake(p,ev)
    assert not is_simple_intake(p,{**ev,"counts":{**ev["counts"],"stim":{"1":7}}})
    assert not is_simple_intake({**p,"rules":[{}]},ev)
    assert not is_simple_intake(p,{**ev,"counts":{"annotations":{str(i):1 for i in range(5)}}})


@pytest.mark.parametrize("adopt", [False, True])
def test_wavelet_candidate_waits_for_review(tmp_path, adopt):
    import json
    import mne
    from eeg_harness.core.store import JobStore
    from eeg_harness.application.workspace import WorkspaceService
    pytest.importorskip("pywt")

    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    raw = mne.io.RawArray(np.random.default_rng(731).normal(0, 1e-6, (8, 1600)),
                          mne.create_info(names, 128, "eeg"), verbose=False)
    raw.set_annotations(mne.Annotations([1, 3, 5, 7], [0]*4, ["1", "2"]*2))
    input_path = tmp_path / "case-raw.fif"
    raw.save(input_path, verbose="ERROR")
    config = tmp_path / "wavelet.json"
    config.write_text(json.dumps({"eog_cleanup": "wavelet_rls"}), encoding="utf8")
    store = JobStore(tmp_path / "runs")
    workspace = WorkspaceService(store)
    sid = workspace.new_session()["session_id"]
    workspace.sessions.update_draft(sid, input=str(input_path), config=str(config))
    created = workspace.create_executions(sid, "ERP", guided=True)
    job = created["runs"][0]["job_id"]
    runner = workspace.runner
    assert runner.run(job)["state"] == "awaiting_review"
    intake = store.load_review(job, "review_intake")
    runner.confirm_intake(job, {**intake.proposal, "conditions": {"A":["1"], "B":["2"]}})
    assert runner.run(job)["state"] == "awaiting_review"
    review = store.load_review(job, "review_eog")
    assert review.proposal["treated_channels"] == names
    assert store.active_id(job, "raw") == review.proposal["source_artifact"]
    review.decide("modify", "test", applied={"adopt": adopt})
    store.save_review(review)
    assert runner.run(job)["state"] == "awaiting_review"
    active = store.active_id(job, "raw")
    assert (active != review.proposal["source_artifact"]) == adopt
    if adopt:
        path = store.active_path(job, "raw")
        assert path and path.exists()
        manifest = store.load_manifest(job)
        assert next(a for a in manifest.artifacts if a.artifact_id == active).step == "apply_wavelet_eog"
    runner.confirm_epochs(job)
    result = runner.run(job)
    if result["state"] == "awaiting_review":
        final = store.load_review(job, "report_final")
        assert final and final.decision == "pending"
        final.decide("accept", "test")
        store.save_review(final)
        result = runner.run(job)
    assert result["state"] == "completed", result
