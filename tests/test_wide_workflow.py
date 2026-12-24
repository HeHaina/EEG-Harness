# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pandas as pd
import pytest

from eeg_harness.application.wide_stats import build_request, create_execution
from eeg_harness.application.workspace import WorkspaceService
from eeg_harness.core.store import JobStore
from eeg_harness.stats.wide_workflow import GATE


def make_table(path):
    rng = np.random.default_rng(201)
    frame = pd.DataFrame(rng.normal(size=(12, 6)),
                         columns=["L_C3", "L_Cz", "L_C4", "R_C3", "R_Cz", "R_C4"])
    frame["subject_id"] = [f"S{i:02}" for i in range(12)]
    frame["group_code"] = np.repeat([0, 1], 6)
    frame.loc[6:, "L_C3"] += 2
    frame.to_csv(path, index=False)


def accept(ws, job_id, decision="accept"):
    review = ws.store.load_review(job_id, GATE)
    review.decide(decision, "test")
    ws.store.save_review(review)


def test_chat_only_uses_requested_file_and_preserves_human_gate(tmp_path, monkeypatch):
    from eeg_harness.agent import llm

    from eeg_harness.core.objects import sha256_file
    source = tmp_path / "example.csv"
    make_table(source)
    make_table(tmp_path / "other.csv")
    variables = [c for c in pd.read_csv(source).columns if c not in ("subject_id", "group_code")]
    source.with_suffix(".columns.json").write_text(json.dumps({
        "schema_version": 1, "csv_sha256": sha256_file(source), "row_grain": "subject",
        "row_keys": ["subject_id", "group_code"], "group_labels": {"0": "Control", "1": "Intervention"},
        "factors": ["side", "channel"],
        "columns": [{"variable": name, "side": name[0], "channel": name[2:]} for name in variables],
    }), encoding="utf8")
    ws = WorkspaceService(JobStore(tmp_path / "runs"))
    sid = ws.new_session()["session_id"]
    ws.sessions.update_draft(sid, input=str(source), mode="auto")
    cfg = llm.LLMConfig("https://example.invalid", model="test-model")
    monkeypatch.setattr(llm, "load_config", lambda: cfg)
    requests = []

    def reply(messages, **kwargs):
        requests.append(messages)
        return {"content": '{"alpha":0.04,"estimator":"student"}' if len(requests) > 1
                else '{"path":"not an allowed parameter"}', "model": cfg.model}

    monkeypatch.setattr(llm, "chat", reply)
    result = ws.create_executions(sid, f"宽表 Welch 组间检验，统计表，读取 \"{source}\"",
                                  guided=True, send_model=True)
    assert len(requests) == 2
    assert str(source) not in str(requests) and "S01" not in str(requests)
    assert len(result["runs"]) == 1
    jid = result["runs"][0]["job_id"]
    plan = ws.store.load_plan(jid)
    assert plan.parsed["source"] == "llm"
    config = plan.steps[0].params["request"]
    assert [i["name"] for i in config["inputs"]] == ["example.csv"]
    assert config["options"]["estimator"] == "welch" and config["options"]["alpha"] == .04
    assert ws.runner.run(jid)["state"] == "awaiting_review"
    assert all(a.kind in {"input_table", "wide_design"} for a in ws.store.load_manifest(jid).artifacts)
    assert ws.runner.run(jid)["state"] == "awaiting_review"
    source.write_text("changed on disk", encoding="utf8")
    accept(ws, jid)
    assert ws.runner.run(jid)["state"] == "completed"
    result = pd.read_csv(ws.store.job_dir(jid) / "work/wide/table_01_between.csv").set_index("cell")
    assert result.at["L_C3", "delta"] > 0 and result.at["L_C3", "student_df"] == 10
    assert "student_p" in result and "welch_p" in result


def test_manual_config_does_not_run_unselected_tests_and_refusal_stops(tmp_path):
    src = tmp_path / "manual.csv"
    make_table(src)
    ws = WorkspaceService(JobStore(tmp_path / "runs"))
    sid = ws.new_session()["session_id"]
    config = build_request([(src, "side")], {"tests": ["paired"], "outputs": ["figures"]})
    jid = create_execution(ws, sid, "manual", config, manual=True)["job_id"]
    assert ws.runner.run(jid)["state"] == "awaiting_review"
    accept(ws, jid, "reject")
    assert ws.runner.run(jid)["state"] == "awaiting_review"
    assert not any(a.kind == "figure" for a in ws.store.load_manifest(jid).artifacts)
    jid = create_execution(ws, sid, "manual", config, manual=True)["job_id"]
    ws.runner.run(jid)
    accept(ws, jid)
    assert ws.runner.run(jid)["state"] == "completed"
    summary = json.loads((ws.store.job_dir(jid) / "work/wide/summary.json").read_text(encoding="utf8"))
    assert summary["reference_status"] == "not_requested"
    assert summary["tables"][0]["result_rows"] == {"paired": 18}
    assert [a.kind for a in ws.store.load_manifest(jid).artifacts] == [
        "input_table", "wide_design", "figure", "audit_summary"]




def test_generic_midline_paired_and_scalar_statistics(tmp_path):
    from eeg_harness.stats.wide_workflow import summarize, execute
    rng = np.random.default_rng(44)
    frame = pd.DataFrame({"subject_id": range(12), "A_Pz": rng.normal(size=12), "B_Pz": rng.normal(size=12)})
    path = tmp_path / "wide.csv"
    frame.to_csv(path, index=False)
    req = build_request([(path, "condition_channel")], {"tests": ["paired"]})
    item, spec = req["inputs"][0], req["options"]
    assert summarize(path, item, spec, False)["bh_paired"] == 1
    result, _ = execute(path, item, spec, {})
    assert result["paired"].iloc[0].delta == pytest.approx((frame.A_Pz-frame.B_Pz).mean())
    frame = frame.rename(columns={"A_Pz": "Pz"}).drop(columns="B_Pz")
    frame["group_code"] = [0,1]*6
    frame.to_csv(path, index=False)
    for layout in ("scalar", "channel"):
        req = build_request([(path, layout)], {"tests": ["between"]})
        result, _ = execute(path, req["inputs"][0], req["options"], {})
        assert result["between"].cell.tolist() == ["Pz"]


def test_long_scalar_pairing_joins_on_subject(tmp_path):
    from eeg_harness.stats.wide_workflow import execute
    frame = pd.DataFrame({"subject_id": ["01", "02", "03", "03", "01", "02"],
                          "condition": ["A"]*3 + ["B"]*3, "value": [3, 7, 5, 3, 2, 4]})
    path = tmp_path / "scalar.csv"
    frame.to_csv(path, index=False)
    req = build_request([(path, "scalar")], {"tests": ["paired"]})
    result, _ = execute(path, req["inputs"][0], req["options"], {})
    assert result["paired"].iloc[0].delta == pytest.approx(2.)
