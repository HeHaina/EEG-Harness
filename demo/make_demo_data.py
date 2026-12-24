# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""生成演示数据。

两份：
  1. demo/data/sample_p300.fif —— 合成 EEG（32 通道、250 Hz、约 2 分钟、40 试次）
  2. demo/synthetic_metrics.csv    —— 合成被试 × 手别 × 通道 × 时窗 的 long-format 指标表
                                （形状与 harness 的 compute_metrics 输出一致）
所有数字都是合成的，仅用于跑通流程，不代表任何真实研究结果。
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(os.environ.get("EEG_HARNESS_DEMO_DIR", Path(__file__).resolve().parent)).resolve()
DATA = HERE / "data"


def make_eeg(seed: int = 7) -> Path:
    import mne

    rng = np.random.default_rng(seed)
    sfreq = 250.0
    ch_names = ["Fz", "Cz", "Pz", "C3", "C4", "F3", "F4", "P3", "P4", "O1", "O2",
                "F7", "F8", "T7", "T8", "CP3", "CP4", "FC3", "FC4", "PO3", "PO4",
                "F1", "F2", "C1", "C2", "P1", "P2", "AF3", "AF4", "FCz", "CPz", "Oz"]
    n_ch = len(ch_names)
    n_trials = 40
    trial_s = 3.0
    n_times = int(sfreq * trial_s * n_trials + sfreq)

    data = rng.standard_normal((n_ch, n_times)) * 4e-6

    # 试次级 ERP：Target 有更大 P300 样成分
    onsets = []
    for i in range(n_trials):
        onset = int(sfreq * (1.0 + i * trial_s))
        onsets.append(onset)
        cond = 1 if i % 2 == 0 else 2
        amp = 3.2e-6 if cond == 1 else 1.4e-6
        t = np.arange(int(0.8 * sfreq)) / sfreq
        bump = amp * np.exp(-((t - 0.32) ** 2) / (2 * 0.06 ** 2))
        for ci, ch in enumerate(ch_names):
            w = 1.0 if ch in {"Pz", "Cz", "CPz", "P3", "P4"} else 0.45
            data[ci, onset:onset + len(t)] += w * bump

    info = mne.create_info(ch_names + ["STI"], sfreq, ch_types=["eeg"] * n_ch + ["stim"])
    raw = mne.io.RawArray(np.vstack([data, np.zeros((1, n_times))]), info, verbose="ERROR")
    raw.set_montage("standard_1020")
    stim = np.zeros(n_times)
    for i, onset in enumerate(onsets):
        stim[onset] = 1 if i % 2 == 0 else 2
    raw._data[n_ch] = stim

    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "sample_p300.fif"
    raw.save(path, overwrite=True, verbose="ERROR")
    print(f"EEG → {path}  ({n_ch} ch, {sfreq:.0f} Hz, {n_times/sfreq:.0f}s)")
    return path


def make_metrics(seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    n_a, n_b = 16, 16
    rows = []
    for i in range(n_a + n_b):
        group = "A" if i < n_a else "B"
        base = rng.normal(-0.15, 0.5)
        for side in ["L", "R"]:
            for ch in ["C3", "C4"]:
                for w in ["early", "middle", "late"]:
                    v = base + rng.normal(0, 0.35)
                    # 组间差异模拟：B 组在左侧 C4 中晚期抑制更强
                    if group == "B" and side == "L" and ch == "C4" and w in {"middle", "late"}:
                        v -= 0.55
                    if group == "B" and side == "R" and ch == "C3" and w == "early":
                        v -= 0.35
                    rows.append({"sid": f"S{i:03d}", "group": group, "side": side,
                                 "channel": ch, "window": w, "value": float(v)})
    df = pd.DataFrame(rows)
    path = HERE / "synthetic_metrics.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"metrics → {path}  ({len(df)} 行, {df.sid.nunique()} 人)")
    return path


def make_subject_measures(seed: int = 23) -> Path:
    """被试级宽表：用于个体水平关联与校正模型。

    设计：maintenance 与 prego_auc 预置中等正相关，与 pmbr 弱负相关；
    sex 作为校正协变量。数值仍为合成数据。
    """
    rng = np.random.default_rng(seed)
    n_a, n_b = 16, 16
    rows = []
    for i in range(n_a + n_b):
        group = "A" if i < n_a else "B"
        maintenance = rng.normal(0.0, 1.0) + (0.8 if group == "B" else 0.0)
        prego = 0.42 * maintenance + rng.normal(0, 0.9)
        pmbr = -0.18 * maintenance + rng.normal(0, 1.0)
        rows.append({
            "sid": f"S{i:03d}",
            "group": group,
            "sex": rng.choice(["F", "M"]),
            "maintenance": float(maintenance),
            "prego_auc": float(prego),
            "pmbr": float(pmbr),
        })
    df = pd.DataFrame(rows)
    path = HERE / "subject_measures.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"subject measures → {path}  ({len(df)} 行)")
    return path


if __name__ == "__main__":
    make_eeg()
    make_metrics()
    make_subject_measures()
