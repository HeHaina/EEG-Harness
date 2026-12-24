"""Synthetic interaction contracts through local chat, command and delivery entry points."""
from pathlib import Path
import json
import numpy as np
import mne
import pandas as pd
import pytest

from eeg_harness.agent.intent import assert_redacted_payload
from eeg_harness.agent.orchestrator import run_chat_turn, dispatch_study_command
from eeg_harness.application.sessions import SessionStore, CommandRegistry, submit_gate
from eeg_harness.cli import _service
from eeg_harness.core.objects import sha256_file


def make_raw(folder, seed, names, kinds, codes, *, spike=False, rate=250):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    onsets = 1 + np.arange(len(codes)) * 1.7 + rng.uniform(0, 0.15, len(codes))
    n = int((onsets[-1] + 6) * rate)
    x = rng.normal(0, 2e-6, (len(names), n))
    if spike:
        idx = int((onsets[0]+.1)*rate)
        x[names.index("Cz"),idx:idx+10] += 500e-6
    raw = mne.io.RawArray(x, mne.create_info(names, rate, kinds), verbose=False)
    raw.set_montage("standard_1020", on_missing="ignore")
    raw.set_annotations(mne.Annotations(onsets, np.zeros(len(codes)), list(map(str,codes))))
    path = folder / "signal-raw.fif"
    raw.save(path, verbose=False)
    return path


def setup_study(tmp_path, paths, task_maps, params):
    store,ws = _service(tmp_path/"workspace")
    sid = ws.sessions.create()["session_id"]
    first = run_chat_turn(ws,sid,f'ERP "{tmp_path / "inputs"}"',use_model=False)
    assert first["mode"] == "intake_profile" and not ws.sessions.get(sid)["runs"]
    records = {item["path"]:f"REC-{n}" for n,item in enumerate(ws.inspect_session_input(sid),1)}
    subjects = {}
    for path,(subject,task,mapping) in zip(paths,task_maps):
        subjects.setdefault(subject,[]).append(dict(record=records[str(path)],task=task,event_map=mapping))
    value = {"subjects":[dict(id=subject,tasks=tasks) for subject,tasks in subjects.items()]}
    run = lambda cmd, args, key:dispatch_study_command(ws,sid,cmd,args,key)
    one = run("compile.study",value,"compile")
    assert one == run("compile.study",value,"compile")
    result = run("apply.template",params,"start")
    assert len(result["runs"]) == len(paths), result
    return ws,sid,[r["job_id"] for r in result["runs"]],first["intake_profile"]


def sign(ws,sid,jid,gate,applied=None):
    review = ws.store.load_review(jid,gate)
    assert review and review.decision == "pending", ws.store.load_job(jid)
    return submit_gate(ws,sid,jid,gate,"accept",applied,actor="cli-user")


def process(ws,sid,jid):
    store=ws.store
    assert ws.runner.run(jid)["state"]=="awaiting_review",store.load_job(jid)
    rv=store.load_review(jid,"review_intake")
    sign(ws,sid,jid,"review_intake",rv.proposal)
    sign(ws,sid,jid,"review_ica",{"remove":[]})
    rv=store.load_review(jid,"review_epochs")
    assert rv and rv.decision=="pending",store.load_job(jid)
    return rv


def test_old_session_and_focus(tmp_path):
    store,ws=_service(tmp_path)
    s=ws.sessions.create();sid=s["session_id"]
    old={k:v for k,v in s.items() if k not in {"pending_cards","journal_head"}}
    path=ws.sessions._path(sid);path.write_text(json.dumps(old),encoding="utf8")
    before=path.read_bytes()
    assert SessionStore(ws.sessions.root).get(sid)==old and before==path.read_bytes()
    # The version-one fixture has no journal; use a fresh, separate session for replay.
    sid=ws.sessions.create()["session_id"]
    ws.sessions.update_focus(sid,"select",{"job_id":"JOB-0001","origin":"canvas"})
    registry=CommandRegistry(ws,sid)
    r=registry.dispatch("propose.focus",{"job_id":"JOB-0002"},"same")
    assert registry.dispatch("propose.focus",{"job_id":"JOB-0002"},"same")==r
    assert r["focus"]["job_id"]=="JOB-0001"
    with pytest.raises(ValueError,match="idempotency_conflict"):
        registry.dispatch("propose.focus",{},"same")
    assert [e["type"] for e in ws.sessions.events(sid)].count("focus.proposed")==1
    ws.sessions.set_card(sid,{"card_id":"CARD-1","status":"pending"})
    assert SessionStore(ws.sessions.root).get(sid)["pending_cards"][0]["status"]=="pending"
    assert ws.sessions.replay(sid)=={k:v for k,v in ws.sessions.get(sid).items() if k!="journal_head"}


def test_mapping_card_replacement_and_atomic_acceptance(tmp_path):
    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    make_raw(tmp_path / "inputs", 1, ["Cz", "Pz"], ["eeg"] * 2, [11, 22])
    ws.sessions.update_draft(sid, input=str(tmp_path / "inputs"))

    def declare(code, key):
        task = dict(task="erp", record="REC-1", event_map={"target": [code]})
        args = {"subjects": [dict(id="S1", tasks=[task])]}
        return dispatch_study_command(ws, sid, "compile.study", args, key)

    original = declare("11", "original")
    first = declare("22", "first")
    second = declare("22", "second")
    registry = CommandRegistry(ws, sid)
    with pytest.raises(ValueError, match="stale_card"):
        registry.dispatch("review.submit", dict(card_id=first["card_id"], decision="accept"), "old")
    assert ws.sessions.get(sid)["draft"]["study_spec"] == original["study_id"]
    declare("11", "restore")
    with pytest.raises(ValueError, match="stale_card"):
        registry.dispatch("review.submit", dict(card_id=second["card_id"], decision="accept"), "obsolete")
    latest = declare("22", "latest")
    args = dict(card_id=latest["card_id"], decision="accept")
    receipt = registry.dispatch("review.submit", args, "accept")
    assert receipt == registry.dispatch("review.submit", args, "accept")
    session = ws.sessions.get(sid)
    assert [c["status"] for c in session["pending_cards"]] == ["expired", "expired", "acted"]
    assert session["draft"]["study_spec"] == session["pending_cards"][-1]["proposal"]["study"]
    assert ws.sessions.replay(sid) == {k: v for k, v in session.items() if k != "journal_head"}


def test_private_intake_projection(tmp_path):
    path=make_raw(tmp_path/"inputs",1,["Cz","Pz","CUSTOM_PRIVATE"],["eeg"]*3,[11,"PRIVATE_MARK",800000])
    renamed=path.with_name("SYNTH_PRIVATE-raw.fif");path.rename(renamed)
    _,ws=_service(tmp_path/"workspace");sid=ws.sessions.create()["session_id"]
    result=run_chat_turn(ws,sid,f'EEG "{renamed}"',use_model=False)
    profile=result["intake_profile"];text=json.dumps(profile)
    assert_redacted_payload(profile)
    assert all(x not in text for x in ("CUSTOM_PRIVATE","PRIVATE_MARK","SYNTH_PRIVATE",str(tmp_path)))
    assert "CH_CUSTOM_" in text and "EV_TEXT_" in text and '"11"' in text
    assert not ws.sessions.get(sid)["runs"]
    # Mount identity includes companion evidence even when the same handle is reused.
    args = {"subjects": [{"id": "S1", "tasks": [{"task": "erp", "record": "REC-1", "event_map": {"event": ["11"]}}]}]}
    dispatch_study_command(ws, sid, "compile.study", args, "declare")
    alternate = make_raw(renamed.parent, 2, ["Cz", "Pz"], ["eeg"] * 2, [11, 22])
    alternate.replace(renamed)  # Simulate an external acquisition replacement at the mounted path.
    with pytest.raises(ValueError, match="study_mount_changed"):
        dispatch_study_command(ws, sid, "apply.template", {}, "start")
    assert not ws.sessions.get(sid)["runs"]


def test_motor_contract(tmp_path):
    montage=mne.channels.make_standard_montage("standard_1020")
    mandatory=["C3","C4","Cz","Pz"]
    scalp=mandatory+[c for c in montage.ch_names if c not in mandatory+["M1","M2","A1","A2","T3","T4","T5","T6"]][:56]
    template=Path(__file__).parents[1]/"eeg_harness/config/presets/study_template_motor.json"
    params=json.loads(template.read_text(encoding="utf8"))["parameters"]
    paths=[];tasks=[]
    for i in range(5):
        names=scalp+["M1","M2"]+([] if i==4 else ["CB1","CB2"])+["HEO","VEO","EKG","EMG","Trigger"]
        codes=[1,2,3,4,13,14]*2+([800000,800001] if i<2 else [])
        paths.append(make_raw(tmp_path/"inputs"/f"S{i+1}",i,names,["eeg"]*(len(names)-5)+["misc"]*5,codes,rate=1000))
        tasks.append((f"S{i+1}","motor",params["conditions"]))
    hashes=[sha256_file(p) for p in paths]
    ws,sid,jobs,profile=setup_study(tmp_path,paths,tasks,params)
    assert profile["drift"]["n_channels"]==[67,69] and "event_sets" in profile["drift"]
    for jid in jobs:
        process(ws,sid,jid)
        store=ws.store
        with mne.io.read_raw_fif(store.active_path(jid,"raw"),preload=True,verbose=False) as raw:
            assert len(raw.copy().pick("eeg").ch_names)==60
            assert np.abs(raw.get_data(picks="eeg").mean(axis=0)).max()<1e-11
        assert store.active_id(jid,"epochs")==store.active_id(jid,"epochs:long")
        assert store.active_id(jid,"epochs")!=store.active_id(jid,"epochs:short")
        sign(ws,sid,jid,"review_epochs")
    for branch,t in (("long",1126),("short",1376)):
        result=dispatch_study_command(ws,sid,"run.measure",{"analysis_type":"mi","branch_id":branch,
                        "baseline":[-.5,0],"task":[0,1.5],"transition":[1.5,2.5],"rebound":[2.5,4] if branch=="long" else [3.8,4.8]},branch,jobs[0])
        man=ws.store.load_manifest(jobs[0]);art=man.get(result["artifacts"][1]);mt=json.loads((ws.store.job_dir(jobs[0])/"work"/art.path).read_text(encoding="utf8"))
        measures={(row["roi"],row["method"]) for row in mt}
        assert {(ch,m) for ch in ["C3","C4"] for m in ["mu_erd","beta_ers"]}<=measures
        result=dispatch_study_command(ws,sid,"export.deliverable",{"export_type":"tensor","branch_id":branch},"tensor-"+branch)
        files={Path(f["path"]).name:Path(f["path"]) for f in result["files"]}
        x=np.load(files["X.npy"]);y=np.load(files["y.npy"]);subjects=np.load(files["subjects.npy"])
        assert x.shape==(20,60,t) and len(y)==len(subjects)==20
        meta=json.loads(files["tensor_meta.json"].read_text(encoding="utf8"))
        assert len(meta["folds"])==5 and all(not set(f["train_subjects"])&set(f["test_subjects"]) for f in meta["folds"])
    tfr=dispatch_study_command(ws,sid,"run.measure",{"analysis_type":"tfr","branch_id":"long","channels":["C3","C4"]},"tfr",jobs[0])
    assert len(tfr["artifacts"])==2 and all(ws.store.load_manifest(jobs[0]).get(a) for a in tfr["artifacts"])
    output=dispatch_study_command(ws,sid,"export.deliverable",{"export_type":"clean_raw"},"clean")
    assert sum(f["path"].endswith(".fif") for f in output["files"])==5
    assert hashes==[sha256_file(p) for p in paths]


def test_dual_task_contract(tmp_path):
    paths=[];tasks=[]
    maps={"A":{"match":["11"],"other":["22"]},"B":{"rare":["11"],"usual":["22"]}}
    for i in range(5):
        for task,mapping in maps.items():
            codes=[11,22,55,66]*3+([123] if i==1 else [])
            paths.append(make_raw(tmp_path/"inputs"/f"S{i+1}"/task,i*2+int(task=="B"),["C3","C4","Cz","Pz","Fz","Oz"],["eeg"]*6,codes,spike=True))
            tasks.append((f"S{i+1}",task,mapping))
    (tmp_path/"inputs"/"incomplete.cdt").write_bytes(b"synthetic")
    windows={"N2_200_300":[.2,.3],"P3_300_500":[.3,.5]}
    params={"epoch":{"tmin":-.2,"tmax":.8,"baseline":[-.2,0]},"study_report":{"tasks":{t:{"conditions":list(m),"windows":windows} for t,m in maps.items()}}}
    ws,sid,jobs,profile=setup_study(tmp_path,paths,tasks,params)
    assert "event_sets" in profile["drift"] and any(r["status"]!="readable" for r in profile["records"])
    for jid in jobs:
        rv=process(ws,sid,jid)
        assert rv.proposal["suggested_rejected_uids"]
        ep=mne.read_epochs(ws.store.active_path(jid,"epochs"),preload=False,verbose=False)
        assert len(ep)==6
        if jid == jobs[0]:
            uid = ep.metadata.iloc[0]["eh_event_uid"]
            # A browser save has already removed this physical trial.
            from eeg_harness.core.objects import Artifact, new_id
            parent = ws.store.active_id(jid,"epochs")
            edited = ep.load_data().drop([0], reason="USER")
            rel = f"versions/{new_id('EP')}-epo.fif"
            path = ws.store.job_dir(jid)/"work"/rel
            edited.save(path, verbose=False)
            art = Artifact(new_id("ART"),"epochs",rel,sha256_file(path),"manual_edit",parents=[parent])
            manifest = ws.store.load_manifest(jid);manifest.add(art);ws.store.save_manifest(manifest);ws.store.activate(jid,"epochs",art)
            receipt = sign(ws,sid,jid,"review_epochs",{"rejected_uids":[uid]})
            assert receipt["applied"]["rejected_indices"]==[0]
            assert ws.store.active_id(jid,"epochs")==art.artifact_id
        elif jid == jobs[1]:
            receipt = sign(ws,sid,jid,"review_epochs",{"rejected_indices":[1]})
            assert receipt["applied"]["rejected_uids"]==[ep.metadata.iloc[1]["eh_event_uid"]]
        else:
            sign(ws,sid,jid,"review_epochs")
        from eeg_harness.runtime.turn_tools import _epoch_facts
        facts = _epoch_facts(ws.store, jid)
        assert facts['epochs_rejected_at_review'] == (1 if jid in jobs[:2] else 0)
        assert facts['n_epochs'] == len(mne.read_epochs(ws.store.active_path(jid, 'epochs'), preload=False, verbose=False))
        sign(ws,sid,jid,"stats_decisions")
    from eeg_harness.runtime.turn_tools import TurnTools
    tools = TurnTools(ws, sid, '核对分段', 'aggregate')
    ledger = tools.inspect_ledger('facts')
    assert ledger['n_slots'] == 10 and ledger['total_epochs'] == 58
    first = ledger['facts'][0]
    selected = tools.inspect_ledger('facts', target_slots=[first['slot']])
    assert selected['n_slots'] == 1 and selected['total_epochs'] == first['n_epochs']
    from eeg_harness.export.tables import deliver_study_report
    result = dispatch_study_command(ws, sid, "export.deliverable", {"export_type": "study_report"}, "draft")
    folder = Path(result["files"][0]["path"]).parent
    tab = pd.read_csv(folder / "long.csv")
    assert result["status"] == "pending"
    args = {"card_id": result["card_id"], "decision": "accept", "actor": "cli-user"}
    signed = CommandRegistry(ws, sid).dispatch("review.submit", args, result["card_id"] + ":accept")
    assert Path(signed["signed_directory"], "report.docx").is_file()
    repeated = dispatch_study_command(ws, sid, "export.deliverable", {"export_type": "study_report"}, "after-signature")
    assert repeated["status"] == "acted" and repeated["card_id"] == result["card_id"]
    assert list(tab.columns)==["subject_id","task","condition","channel","window","mean_uv","n_trials","aggregator","window_start_ms","window_end_ms"]
    assert tab.subject_id.nunique()==5 and set(tab.window)==set(windows)
    assert set(pd.read_csv(folder/"group.csv").n_subjects)=={5}
    assert len(list(folder.glob('record-*.png')))==len(list(folder.glob('record-*.svg')))==30
    assert (folder/"report.docx").stat().st_size>1000
    single=deliver_study_report(ws.store,jobs[:1],tmp_path/"single")
    clusters=json.loads((Path(single['directory'])/'clusters.json').read_text(encoding='utf8'))
    assert all(r['exploratory'] and r['permutations']==1000 for r in clusters.values())


def test_refit_expires_pending_card(tmp_path):
    from eeg_harness.core.objects import Plan, Artifact, ReviewDecision
    from eeg_harness.application.sessions import publish_review
    ws_store, ws = _service(tmp_path)
    session = ws.sessions.create(); sid = session["session_id"]
    plan = Plan(job_id="JOB-0001",raw_request="review",intent="erp",parsed={"session_id":sid})
    ws_store.create_job(plan)
    ws.sessions.link_run(sid,{"job_id":plan.job_id})
    def add_fit(name):
        rel = f"{name}.bin";path=ws_store.job_dir(plan.job_id)/"work"/rel
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
        art=Artifact(name,"ica_fit",rel,sha256_file(path),"ica")
        manifest=ws_store.load_manifest(plan.job_id);manifest.add(art);ws_store.save_manifest(manifest)
        ws_store.activate(plan.job_id,"ica_fit",art)
    add_fit("fit1")
    review=ReviewDecision("CARD-1",plan.job_id,"review_ica");ws_store.save_review(review)
    publish_review(ws_store,plan,review)
    add_fit("fit2")
    with pytest.raises(ValueError,match="upstream_changed"):
        submit_gate(ws,sid,plan.job_id,"review_ica","accept")
    assert ws.sessions.get(sid)["pending_cards"][0]["status"]=="expired"
    assert ws_store.load_review(plan.job_id,"review_ica").decision=="pending"
    assert ws_store.active_id(plan.job_id,"epochs") is None
    assert not (ws_store.load_config(plan.job_id) or {}).get("identity")


def test_interrupted_command_cannot_repeat_mutation(tmp_path):
    import sqlite3
    from eeg_harness.core.objects import object_hash
    _, ws = _service(tmp_path)
    sid = ws.sessions.create()["session_id"]
    registry = CommandRegistry(ws, sid)
    args = {"job_id": "JOB-0001", "phase": 2}
    registry.dispatch("propose.focus", args, "original")
    path = ws.sessions._path(sid).with_name("commands.sqlite3")
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO receipts VALUES (?,?,NULL)", ("interrupted", object_hash(["propose.focus", args])))
    with pytest.raises(ValueError, match="command_interrupted"):
        registry.dispatch("propose.focus", args, "interrupted")
    assert sum(event["type"] == "focus.proposed" for event in ws.sessions.events(sid)) == 1


def test_standard_channel_whitelist_and_dc_offset_preprocessing(tmp_path):
    from eeg_harness.intake.profiler import intake_profile_v2

    montage = mne.channels.make_standard_montage("standard_1020")
    scalp = ["C3", "C4", "Cz", "Pz"] + [
        c for c in montage.ch_names if c not in ["C3", "C4", "Cz", "Pz", "M1", "M2", "A1", "A2", "T3", "T4", "T5", "T6"]
    ][:12]
    names1 = scalp + ["M1", "M2", "CB1", "CB2", "HEO", "VEO", "EKG", "EMG", "Trigger", "CUSTOM_PRIVATE"]
    names2 = scalp + ["M1", "M2", "HEO", "VEO", "EKG", "EMG", "Trigger", "CUSTOM_PRIVATE"]

    def _save_dc(folder, names, dc_v):
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7)
        n = 250 * 14
        x = rng.normal(0, 5e-6, (len(names), n)) + dc_v
        kinds = ["eeg"] * (len(names) - 6) + ["misc"] * 5 + ["eeg"]
        raw = mne.io.RawArray(x, mne.create_info(names, 250, kinds), verbose=False)
        raw.set_montage("standard_1020", on_missing="ignore")
        raw.set_annotations(mne.Annotations([2.0, 5.0, 8.0], [0, 0, 0], ["1", "2", "1"]))
        p = folder / "record-raw.fif"
        raw.save(p, verbose=False)
        return p

    p1 = _save_dc(tmp_path / "inputs" / "A01", names1, 0.05)  # +50 mV pure DC offset, normal AC
    p2 = _save_dc(tmp_path / "inputs" / "A02", names2, 0.0)
    h1 = sha256_file(p1)

    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    ws.sessions.update_draft(sid, input=str(tmp_path / "inputs"), worklist_paths=[str(tmp_path / "inputs")])
    items = ws.inspect_session_input(sid)
    profile, _ = intake_profile_v2(items)
    assert_redacted_payload(profile)
    blob = json.dumps(profile)
    for std_ch in ("M1", "M2", "CB1", "CB2", "HEO", "VEO", "EKG", "EMG", "Trigger"):
        assert std_ch in blob
    assert "CUSTOM_PRIVATE" not in blob and "CH_CUSTOM_" in blob
    assert profile["drift"]["missing_channels_by_record"].get("REC-2") == ["CB1", "CB2"]
    assert profile["records"][0]["dc_only_blocking"] is True

    # Run step_preprocess on the pure-DC recording with l_freq=1.0: should auto-remove DC on workspace copy!
    from eeg_harness.core.objects import Plan, PlanStep, new_id
    plan = Plan(
        job_id=new_id("JOB"),
        raw_request="dc test",
        intent="erp",
        input_root=str(p1),
        steps=[PlanStep("d0", "discover_records"), PlanStep("p1", "preprocess")],
        parsed={"session_id": sid},
    )
    ws.store.create_job(plan)
    ws.store.save_config(plan.job_id, {
        "filter": {"l_freq": 1.0, "h_freq": 40.0},
        "reference": "average",
        "exclude_from_eeg": ["M1", "M2", "CB1", "CB2", "HEO", "VEO", "EKG", "EMG", "Trigger", "CUSTOM_PRIVATE"],
    })
    res = ws.runner.run(plan.job_id)
    assert res["state"] == "completed", res
    assert sha256_file(p1) == h1  # original file untouched


def test_between_window_drift_requires_verified_highpass(tmp_path):
    from eeg_harness.core.objects import Plan, PlanStep, new_id
    from eeg_harness.intake.profiler import assess_signal_quality
    from eeg_harness.runtime.guards import check_plan, GuardError

    rate = 250
    times = np.arange(120 * rate) / rate
    info = mne.create_info(["Cz", "Pz"], rate, "eeg")
    waves = np.sin(2 * np.pi * np.array([[8], [10]]) * times)
    raw = mne.io.RawArray(5e-5 * (times - 60) + 10e-6 * waves, info, verbose=False)
    qc = assess_signal_quality(raw)
    assert not qc["ok"] and qc["suggested_scale_factor"] is None
    assert qc["suggested_actions"] == ["verify_highpass"]
    assert max(qc["window_ac_rms_v"]) < 1e-3 < qc["median_ac_rms_v"]
    high_ac = mne.io.RawArray(raw.get_data() + 0.004 * waves, info, verbose=False)
    assert assess_signal_quality(high_ac)["suggested_actions"] == ["apply_unit_scale_0.001"]
    row = dict(record="REC-01", status="readable", sfreq=rate, baseline_drift=True,
               qc_blocking_codes=qc["blocking_codes"])
    with pytest.raises(GuardError, match="highpass_required"):
        check_plan({"analysis_goal": "preprocess_only"}, [row], {})
    cfg = {"filter": {"l_freq": 1, "h_freq": 40}}
    spec = check_plan({"analysis_goal": "preprocess_only", "preprocess": cfg}, [row], {})
    assert not spec["skip_intake_gate"]
    path = tmp_path / "drift-raw.fif"
    raw.save(path, verbose=False)
    original = sha256_file(path)
    store, ws = _service(tmp_path / "work")
    plan = Plan(job_id=new_id("JOB"), raw_request="drift", intent="erp", input_root=str(path),
                steps=[PlanStep("discover", "discover_records"), PlanStep("clean", "preprocess")])
    store.create_job(plan)
    store.save_config(plan.job_id, cfg)
    assert ws.runner.run(plan.job_id)["state"] == "completed"
    with mne.io.read_raw_fif(store.active_path(plan.job_id, "raw"), verbose=False) as cleaned:
        assert 5e-6 < np.std(cleaned.get_data()[:, rate:-rate]) < 9e-6
    assert sha256_file(path) == original


def test_mi_erd_ers_0_4s_curves_and_report_export(tmp_path):
    montage = mne.channels.make_standard_montage("standard_1020")
    scalp = ["C3", "C4", "Cz", "Pz", "Fz", "Oz"] + [
        c for c in montage.ch_names if c not in ["C3", "C4", "Cz", "Pz", "Fz", "Oz", "M1", "M2", "A1", "A2"]
    ][:10]
    paths = []
    tasks = []
    cond_map = {"pure_right": ["1"], "pure_left": ["2"], "move_left": ["3"], "move_right": ["4"]}
    for i in range(3):
        codes = [1, 2, 3, 4] * 3
        paths.append(make_raw(tmp_path / "inputs" / f"A0{i+1}", 20 + i, scalp, ["eeg"] * len(scalp), codes, rate=250))
        tasks.append((f"A0{i+1}", "motor", cond_map))

    params = {
        "filter": {"l_freq": 1.0, "h_freq": 40.0},
        "reference": "average",
        "epoch": {"tmin": -0.5, "tmax": 4.0, "baseline": [-0.5, 0.0]},
        "conditions": cond_map,
        "review_gates": ["review_intake", "review_ica", "review_epochs"],
    }
    ws, sid, jobs, _ = setup_study(tmp_path, paths, tasks, params)
    for jid in jobs:
        process(ws, sid, jid)
        sign(ws, sid, jid, "review_epochs")

    out = dispatch_study_command(ws, sid, "export.deliverable", {"export_type": "mi_report"}, "mi-export")
    assert out["mode"] == "exported"
    assert out["deliverable_card_data"]["export_type"] == "mi_report"
    names = {Path(f["path"]).name for f in out["files"]}
    assert "group_pure_imagery_erd_ers.png" in names and "group_pure_imagery_erd_ers.svg" in names
    assert "group_motor_plan_erd_ers.png" in names and "group_motor_plan_erd_ers.svg" in names
    assert "mi_erd_ers_summary.csv" in names
    df = pd.read_csv(next(Path(f["path"]) for f in out["files"] if f["path"].endswith("mi_erd_ers_summary.csv")))
    assert set(df["channel"]) >= {"C3", "C4"}
    assert set(df["band"]) == {"mu", "beta"}
    assert set(df["sign_convention"]) == {"negative_is_ERD_positive_is_ERS"}
    assert "GROUP_MEAN" in set(df["subject_id"])
    for _, rows in df.groupby(["group", "condition", "channel", "band"]):
        individuals = rows[rows.subject_id != "GROUP_MEAN"]
        aggregate = rows[rows.subject_id == "GROUP_MEAN"].iloc[0]
        assert aggregate.n_subjects == individuals.subject_id.nunique()
        assert aggregate.n_trials == individuals.n_trials.sum()
        assert aggregate.n_outlier_trials == individuals.n_outlier_trials.sum()


def test_dual_task_triage_excluded_records_in_single_chat(tmp_path):
    root = tmp_path / "inputs"
    chs = ["Fz", "Cz", "Pz", "C3", "C4", "Oz"]
    # 10 clean records: S01..S05 x (1back, gonogo)
    for i in range(1, 6):
        make_raw(root / f"S0{i}_1back", 100 + i, chs, ["eeg"] * 6, [11, 22, 55, 66] * 3, rate=250)
        make_raw(root / f"S0{i}_gonogo", 200 + i, chs, ["eeg"] * 6, [11, 22, 55, 66] * 3, rate=250)
    # 2 unreadable missing-companion .cdt files (X01)
    (root / "X01_1back").mkdir(parents=True, exist_ok=True)
    (root / "X01_1back" / "record.cdt").write_bytes(b"synthetic")
    (root / "X01_gonogo").mkdir(parents=True, exist_ok=True)
    (root / "X01_gonogo" / "record.cdt").write_bytes(b"synthetic")
    # 2 code-mismatched records (X02 with 3-digit codes 101/202)
    make_raw(root / "X02_1back", 301, chs, ["eeg"] * 6, [101, 202] * 3, rate=250)
    make_raw(root / "X02_gonogo", 302, chs, ["eeg"] * 6, [101, 202] * 3, rate=250)

    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    first_prompt = (
        f'目录 "{root}" 里有 1-back 和 Go/NoGo 两个任务。'
        "1-back 里 11 是匹配，22 是不匹配，55/66 是按键响应码；"
        "Go/NoGo 里 11 是 Go，22 是 NoGo。"
        "预处理 1-40 Hz 带通，50 Hz 陷波，平均参考，分段 -0.2~0.8 s，基线 -0.2~0 s。"
    )
    r1 = run_chat_turn(ws, sid, first_prompt, use_model=False)
    assert r1["mode"] == "intake_profile"
    assert r1.get("intake_card_data") is not None
    assert r1["intake_card_data"]["total_records"] == 14
    assert r1["intake_card_data"]["unreadable_count"] == 2
    assert r1["intake_card_data"]["mismatched_count"] == 2
    assert r1["intake_card_data"]["included_count"] == 10
    # 55/66 declared as response codes must NOT trigger unknown-code warnings on gonogo!
    assert "55/66" not in r1["reply"]
    assert any(c["gate"] == "study_triage" and c["status"] == "pending" for c in ws.sessions.get(sid)["pending_cards"])

    # Natural triage reply in the SAME chat window -> compiles study with excluded_records & starts 10 jobs!
    r2 = run_chat_turn(ws, sid, "X01 跳过，X02 先隔离，其余照跑", use_model=False)
    assert r2["ok"] is True and r2["mode"] == "pipeline_started", r2
    assert len(r2["runs"]) == 10
    assert len(ws.sessions.get(sid)["draft"].get("excluded_records") or []) == 2
    assert r2.get("plan_summary_card") is not None
    assert r2["plan_summary_card"]["n_subjects"] == 5
    # Verify NO raw JSON dump in chat reply
    assert '{"conditions"' not in r2["reply"]
    # Verify study_triage card is now acted
    triage_cards = [c for c in ws.sessions.get(sid)["pending_cards"] if c["gate"] == "study_triage"]
    assert triage_cards and all(c["status"] == "acted" for c in triage_cards)


def test_gui_adjustable_chat_width_and_structured_cards(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("EEG_HARNESS_WORKSPACE", str(tmp_path / "ws"))
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.app import MainWindow
    from eeg_harness.desktop.cards import IntakeSummaryCard, PlanSummaryCard, StudyDeliverableCard
    from eeg_harness.desktop.chat_timeline import decision_card

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        # 1. Adjustable chat width via side margin buttons + preset pill
        w0 = win._chat_width_px
        win.btn_chat_widen_left.click()
        assert win._chat_width_px == w0 + 140
        assert win.chat_flow.maximumWidth() == win.composer_shell.maximumWidth() == w0 + 140
        win.btn_chat_narrow_right.click()
        assert win._chat_width_px == w0
        # Cycle through to full adaptive width
        for _ in range(4):
            win.pill_chat_width.click()
            if win._chat_width_full:
                break
        assert win._chat_width_full is True
        assert win.chat_flow.maximumWidth() > 100000

        # 2. Structured cards render cleanly
        ic = IntakeSummaryCard({
            "total_records": 2, "readable_count": 1, "unreadable_count": 1, "mismatched_count": 0,
            "unique_subjects": ["A01"], "unique_tasks": [], "needs_triage": True,
            "rows": [
                {"record": "REC-1", "display_name": "A01", "status": "readable", "n_channels": 69, "scalp_count": 60,
                 "mastoid_channels": ["M1", "M2"], "no_position_channels": ["CB1", "CB2"], "aux_channels": ["HEO"],
                 "sfreq": 1000.0, "duration_s": 300.0, "experimental_codes": ["1", "2"], "dc_only_blocking": True},
                {"record": "REC-2", "display_name": "X01", "status": "missing_companion", "reason": "missing .dpa"},
            ],
        })
        pc = PlanSummaryCard({"n_runs": 5, "n_subjects": 5, "tasks": ["motor"], "params": ["带通 1–40 Hz", "平均参考"]})
        sc = StudyDeliverableCard({"export_type": "mi_report", "directory": str(tmp_path), "files": []})
        assert ic is not None and pc is not None and sc is not None

        # 3. Upgraded study_triage decision card
        sid = win._ensure_session()
        dc = decision_card(win, sid, {
            "card_id": "CARD-T1", "job_id": None, "gate": "study_triage", "status": "pending",
            "proposal": {"action_label": "跳过异常并继续", "reply_text": "X01 跳过，X02 隔离，其余照跑"},
            "evidence": {"unreadable": [{"record": "REC-11", "display_name": "X01", "reason": "缺 .dpa"}],
                         "mismatched": [], "included_count": 10, "unique_subjects": ["S01", "S02"]},
        })
        assert dc is not None
    finally:
        win.close()
        app.processEvents()


def test_premounted_dir_general_face_building_grouping_and_no_unwanted_report(tmp_path):
    root = tmp_path / "inputs"
    chs = ["Fz", "Cz", "Pz", "C3", "C4", "Oz"]
    for i in range(1, 3):
        make_raw(root / f"P0{i}", 400 + i, chs, ["eeg"] * 6, [11, 21, 31, 41, 51, 52, 53, 54], rate=250)

    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    # Simulate GUI "+ 挂载" BEFORE sending the prompt!
    ws.sessions.update_draft(sid, input=str(root), worklist_paths=[str(root)])

    prompt = (
        "11 21 31 41 这四个事件名统一归类为 face，51 52 53 54 这四个事件名统一归类为 building。"
        "预处理 1-40 Hz 带通，50 Hz 陷波，平均参考，分段 -0.2~0.8 s，基线 -0.2~0 s。"
        "只要 ERP 图和干净 .fif，不要 Word 报告。"
    )
    res = run_chat_turn(ws, sid, prompt, use_model=False)
    assert res["ok"] is True and res["mode"] == "pipeline_started", res
    assert len(res["runs"]) == 2
    sess = ws.sessions.get(sid)
    # Pre-mount profiling MUST have run!
    assert sess["draft"].get("intake_profile")
    assert any(m.get("intake_card_data") for m in sess["messages"])

    jid0 = res["runs"][0]["job_id"]
    plan0 = ws.store.load_plan(jid0)
    cfg0 = ws.store.load_config(jid0)
    assert cfg0["filter"] == {"l_freq": 1.0, "h_freq": 40.0}
    assert cfg0["notch"] == [50.0]
    assert cfg0["epoch_qc_mode"] == "adaptive" and cfg0["epoch_qc_uv"] == 200.0
    assert cfg0["intake"]["conditions"] == {"face": ["11", "21", "31", "41"], "building": ["51", "52", "53", "54"]}
    step_names = [s.name for s in plan0.steps]
    assert "compute_erp" in step_names
    assert "generate_report" not in step_names
    assert "review_intake" not in plan0.requires_review

    # Runs straight to review_ica WITHOUT stopping at review_intake!
    job_after = ws.runner.run(jid0)
    assert job_after["state"] == "awaiting_review"
    pending = [r.gate for r in ws.store.load_reviews(jid0) if r.decision == "pending"]
    assert pending == ["review_ica"]
    sign(ws, sid, jid0, "review_ica", {"remove": []})
    sign(ws, sid, jid0, "review_epochs", {"rejected_uids": []})
    assert ws.store.load_job(jid0)["state"] == "completed"


def test_premounted_mi_baseline_expansion_and_auto_cohort_deliverables(tmp_path):
    from eeg_harness.application.plan_composer import materialize_session_deliverables

    root = tmp_path / "inputs"
    montage = mne.channels.make_standard_montage("standard_1020")
    scalp = ["C3", "C4", "Cz", "Pz", "Fz", "Oz"] + [
        c for c in montage.ch_names if c not in ["C3", "C4", "Cz", "Pz", "Fz", "Oz", "M1", "M2", "A1", "A2"]
    ][:10]
    for i in range(1, 4):
        make_raw(root / f"A0{i}", 500 + i, scalp, ["eeg"] * len(scalp), [1, 2, 3, 4] * 3, rate=250)

    _, ws = _service(tmp_path / "workspace")
    sid = ws.sessions.create()["session_id"]
    ws.sessions.update_draft(sid, input=str(root), worklist_paths=[str(root)])

    prompt = (
        "这 3 个人是手部运动想象数据。\n"
        "> 事件码：1 = 右手（纯想象），2 = 左手（纯想象），3 = 左手（先想后动），4 = 右手（先想后动）。\n"
        "> 预处理：1–40 Hz 带通、50 Hz 陷波、平均参考。\n"
        "> 分段两段都取 0-4 s，基线取 -0.5-0 s。\n"
        "> 我要个人和群体 ERD/ERS 曲线、每人一份处理完的 .fif 和队列张量 npy。"
    )
    res = run_chat_turn(ws, sid, prompt, use_model=False)
    assert res["ok"] is True and res["mode"] == "pipeline_started", res
    assert len(res["runs"]) == 3

    for r in res["runs"]:
        jid = r["job_id"]
        plan = ws.store.load_plan(jid)
        cfg = ws.store.load_config(jid)
        # Baseline -0.5-0 s auto-expanded tmin to -0.5!
        assert cfg["epoch"]["tmin"] == -0.5 and cfg["epoch"]["tmax"] == 4.0
        assert cfg["epoch"]["baseline"] == [-0.5, 0.0]
        assert cfg["filter"] == {"l_freq": 1.0, "h_freq": 40.0}
        # No unwanted ERP or Word report steps!
        snames = [s.name for s in plan.steps]
        assert "compute_erp" not in snames and "generate_report" not in snames
        assert "review_intake" not in plan.requires_review
        # Run through ICA + Epochs -> Completed
        ws.runner.run(jid)
        sign(ws, sid, jid, "review_ica", {"remove": []})
        sign(ws, sid, jid, "review_epochs", {"rejected_uids": []})
        assert ws.store.load_job(jid)["state"] == "completed"

    # Auto-materialize ONLY the 3 requested cohort deliverables
    mat = materialize_session_deliverables(ws, sid)
    assert mat is not None
    card = mat["deliverable_card_data"]
    assert card["scope"] == "cohort"
    sec_types = [s["export_type"] for s in card["sections"]]
    assert set(sec_types) == {"mi_report", "clean_raw", "tensor"}
    assert "study_report" not in sec_types and "word" not in sec_types
    # Idempotent: calling again does not duplicate the card
    assert materialize_session_deliverables(ws, sid) is None


def test_gui_thinking_bar_inline_cohort_review_and_raw_dc_centering(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("EEG_HARNESS_WORKSPACE", str(tmp_path / "ws"))
    from PySide6.QtWidgets import QApplication
    from eeg_harness.desktop.app import MainWindow
    from eeg_harness.desktop.cards import CohortReviewCard
    from eeg_harness.desktop.delivery_dialog import DeliveryCenterDialog
    from eeg_harness.desktop.viewers import RawViewer

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        # 1. Codex-style thinking bar
        from types import SimpleNamespace
        win._chat_turns = {win.cur_session: SimpleNamespace(stage="正在思考…")}
        win._refresh_chat()
        assert not win.chat_thinking_bar.isHidden()
        assert win.chat_send_btn.isEnabled() and win.chat_send_btn.property("stopAction")
        win.chat_input.setPlainText("补充要求")
        assert not win.chat_send_btn.property("stopAction") and not win.chat_cancel_btn.isHidden()
        win._chat_turns.clear()
        win.chat_input.clear()
        win._refresh_chat()
        assert win.chat_thinking_bar.isHidden()
        assert win.chat_send_btn.isEnabled()

        # 2. Inline CohortReviewCard switches between sibling subjects
        sid = win._ensure_session()
        crc = CohortReviewCard(win, sid, "review_ica", [
            {"card_id": "C1", "job_id": None, "gate": "review_ica", "status": "pending", "proposal": {"remove": [0]}, "evidence": {"components": [{"component": 0, "eog_corr": 0.9, "kurtosis": 5.0, "flagged": True}]}},
            {"card_id": "C2", "job_id": None, "gate": "review_ica", "status": "pending", "proposal": {"remove": [1]}, "evidence": {"components": [{"component": 1, "eog_corr": 0.8, "kurtosis": 6.0, "flagged": True}]}},
        ])
        assert crc._stack.currentIndex() == 0
        crc.select_index(1)
        assert crc._stack.currentIndex() == 1

        # 3. RawViewer default DC display centering on -3.5 mV raw data
        rng = np.random.default_rng(9)
        x = rng.normal(0, 10e-6, (4, 250 * 6)) - 3.5e-3
        raw = mne.io.RawArray(x, mne.create_info(["Fp1", "Fp2", "C3", "C4"], 250, ["eeg"] * 4), verbose=False)
        dc_fif = tmp_path / "dc_offset-raw.fif"
        raw.save(dc_fif, verbose=False)
        viewer = RawViewer(dc_fif)
        assert viewer.remove_dc_display.isChecked() is True
        viewer.draw()
        assert viewer._view is not None and viewer._view["dc_centered"] is True
        assert viewer._view["max_dc_mv"] > 3.0
        assert "3.5" in viewer.status.text() or "3.4" in viewer.status.text() or "mV" in viewer.status.text()

        # 4. Dual-scope DeliveryCenterDialog
        dlg = DeliveryCenterDialog(win)
        assert dlg.btn_scope_cohort is not None and dlg.btn_scope_single is not None
        dlg.select_scope("cohort")
        assert dlg.scope_stack.currentIndex() == 0
        dlg.select_scope("single")
        assert dlg.scope_stack.currentIndex() == 1
        dlg.close()

        # 5. Markdown rendering, REC de-aliasing, known event code preservation, and ChoiceCard
        from eeg_harness.agent.orchestrator import sanitize_outbound_text, _dealias_inbound_reply, _extract_clarify_choices
        from eeg_harness.desktop.cards import ChoiceCard
        from eeg_harness.desktop.chat_timeline import render_chat_markdown

        s_out = sanitize_outbound_text(
            "排除 800000 和 800001，病历号 998123 不要发出去",
            alias_map={"known_event_codes": {"800000", "800001"}},
        )
        assert "800000" in s_out and "800001" in s_out and "998123" not in s_out

        fake_items = [
            {"path": str(tmp_path / "cohortA" / "A01" / "record.cdt"), "object_type": "raw", "status": "readable"},
            {"path": str(tmp_path / "cohortB" / "B01" / "record.cdt"), "object_type": "raw", "status": "readable"},
        ]
        fake_prof = {"records": [{"record": "REC-1"}, {"record": "REC-2"}]}
        dealiased = _dealias_inbound_reply("两组对比：REC-1 与 REC-2，选 1 还是 2？", fake_items, fake_prof)
        assert "cohortA/A01 (REC-1)" in dealiased and "cohortB/B01 (REC-2)" in dealiased
        choices = _extract_clarify_choices(dealiased, fake_items, fake_prof)
        assert len(choices) == 3
        cc = ChoiceCard(choices, window=win)
        assert len(cc.buttons) == 3

        html_out = render_chat_markdown("**已锁定**\n- 事件码 `1/2` 保留\n1. 第一项\n<script>x</script>")
        assert "<b>已锁定</b>" in html_out and "<code" in html_out and "<script>" not in html_out

        # 6. LPS -> RAS 180-deg Z-rotation montage orientation check (e.g. Curry .dpa)
        from eeg_harness.intake.profiler import normalize_montage_orientation
        info_lps = mne.create_info(["Fp1", "Fp2", "Oz", "C3", "C4"], 250, ["eeg"] * 5)
        info_lps.set_montage("standard_1020")
        for ch in info_lps["chs"]:
            ch["loc"][0] = -ch["loc"][0]
            ch["loc"][1] = -ch["loc"][1]
        assert normalize_montage_orientation(info_lps) == "lps_to_ras_180z"
        assert normalize_montage_orientation(info_lps) is None  # idempotent
        assert info_lps["chs"][0]["loc"][1] > 0 and info_lps["chs"][2]["loc"][1] < 0
        assert info_lps["chs"][3]["loc"][0] < 0 and info_lps["chs"][4]["loc"][0] > 0
    finally:
        win.close()
        app.processEvents()


