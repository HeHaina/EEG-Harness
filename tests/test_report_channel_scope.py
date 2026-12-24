"""Figure display scope and statistics channel scope are independent (V3 batch 4)."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from eeg_harness.export.tables import deliver_study_report
from test_interaction_contracts import make_raw, process, setup_study, sign


def _study(tmp_path, channels, windows):
    mapping = {"match": ["11"], "other": ["22"]}
    paths, tasks = [], []
    for i in range(2):
        paths.append(make_raw(tmp_path / "inputs" / f"S{i+1}", i,
                              ["C3", "C4", "Cz", "Pz", "Fz", "Oz"], ["eeg"] * 6, [11, 22] * 6))
        tasks.append((f"S{i+1}", "task", mapping))
    params = {"epoch": {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0]},
              "study_report": {"channels": channels, "conditions": ["match", "other"],
                               "windows": windows}}
    ws, sid, jobs, _ = setup_study(tmp_path, paths, tasks, params)
    for jid in jobs:
        process(ws, sid, jid)
        sign(ws, sid, jid, "review_epochs")
        sign(ws, sid, jid, "stats_decisions")
    return ws, sid, jobs


def test_figure_channels_do_not_shrink_statistics_table(tmp_path):
    ws, sid, jobs = _study(tmp_path, ["Cz", "Pz"], {"P3_300_500": [0.3, 0.5]})
    result = deliver_study_report(ws.store, jobs, tmp_path / "out", kind="study_report",
                                  plot_options={"channel": "Cz"})
    folder = Path(result["directory"])
    frame = pd.read_csv(folder / "long.csv")
    assert set(frame["channel"]) == {"Cz", "Pz"}
    svg = next(folder.glob("record-*-conditions.svg"))
    meta = json.loads(ET.parse(svg).findtext(".//{*}description"))
    assert meta["channels"] == ["Cz"]


def test_two_display_channels_do_not_add_statistics_channels(tmp_path):
    ws, sid, jobs = _study(tmp_path, ["Cz"], {"P3_300_500": [0.3, 0.5]})
    result = deliver_study_report(ws.store, jobs, tmp_path / "out", kind="study_report",
                                  plot_options={"channels": ["Pz", "Cz"]})
    folder = Path(result["directory"])
    frame = pd.read_csv(folder / "long.csv")
    assert set(frame["channel"]) == {"Cz"}
    svg = next(folder.glob("record-*-difference.svg"))
    meta = json.loads(ET.parse(svg).findtext(".//{*}description"))
    assert meta["channels"] == ["Pz", "Cz"]
