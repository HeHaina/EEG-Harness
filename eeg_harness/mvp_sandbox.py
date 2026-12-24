# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0
"""Generate a lightweight, deterministic 3-subject synthetic MI dataset for MVP testing."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

STANDARD_EEG_20 = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]


def build_synthetic_mi_raw(seed: int = 101, *, duration_s: float = 90.0, sfreq: float = 250.0):
    """Create a 20-EEG + VEO + M1/M2 synthetic Motor Imagery RawArray with blink & EMG bursts."""
    import mne

    rng = np.random.default_rng(seed)
    ch_names = list(STANDARD_EEG_20) + ["VEO", "M1", "M2"]
    ch_types = ["eeg"] * len(STANDARD_EEG_20) + ["eog", "misc", "misc"]
    n_times = int(duration_s * sfreq)
    t = np.arange(n_times, dtype=float) / sfreq
    data = rng.standard_normal((len(ch_names), n_times)) * 4e-6

    # Ongoing baseline mu (10 Hz) over sensorimotor strip + alpha over occipital
    mu_wave = np.sin(2.0 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi)) * 7e-6
    beta_wave = np.sin(2.0 * np.pi * 20.0 * t + rng.uniform(0, 2 * np.pi)) * 2.5e-6
    idx_c3 = ch_names.index("C3")
    idx_c4 = ch_names.index("C4")
    idx_cz = ch_names.index("Cz")
    idx_fp1 = ch_names.index("Fp1")
    idx_fp2 = ch_names.index("Fp2")
    idx_t7 = ch_names.index("T7")
    idx_t8 = ch_names.index("T8")
    idx_veo = ch_names.index("VEO")

    c3_mu_env = np.ones(n_times, dtype=float)
    c4_mu_env = np.ones(n_times, dtype=float)

    # Place 16 spaced trials across [3.0, duration_s - 6.0] so [-0.5, 4.0] s never overlaps
    trial_codes = [1, 2, 3, 4] * 4
    rng.shuffle(trial_codes)
    onsets_s: list[float] = []
    descs: list[str] = []
    step_s = (duration_s - 9.0) / max(1, len(trial_codes) - 1)

    for k, code in enumerate(trial_codes):
        onset_s = 3.0 + k * step_s
        onsets_s.append(onset_s)
        descs.append(str(code))
        i0 = int((onset_s + 0.3) * sfreq)
        i1 = int((onset_s + 3.4) * sfreq)
        if code in {1, 4}:  # Right hand -> contralateral C3 suppression
            c3_mu_env[i0:i1] *= 0.35
            c4_mu_env[i0:i1] *= 1.15
        else:  # Left hand -> contralateral C4 suppression
            c4_mu_env[i0:i1] *= 0.35
            c3_mu_env[i0:i1] *= 1.15

    data[idx_c3] += mu_wave * c3_mu_env + beta_wave * c3_mu_env
    data[idx_c4] += mu_wave * c4_mu_env + beta_wave * c4_mu_env
    data[idx_cz] += 0.6 * mu_wave

    # Inject frontal eye blinks every ~7 s
    for b_t in np.arange(5.0, duration_s - 4.0, 7.2):
        bi = int(b_t * sfreq)
        span = int(0.35 * sfreq)
        if bi + span < n_times:
            blink = 65e-6 * np.sin(np.linspace(0, np.pi, span))
            data[idx_veo, bi:bi + span] += blink
            data[idx_fp1, bi:bi + span] += 0.55 * blink
            data[idx_fp2, bi:bi + span] += 0.55 * blink

    # Inject temporal high-frequency EMG (28-36 Hz) bursts on T7/T8
    emg_sig = (
        np.sin(2.0 * np.pi * 29.0 * t) * 14e-6
        + np.sin(2.0 * np.pi * 35.0 * t + 0.7) * 11e-6
    )
    for m_t in np.arange(8.0, duration_s - 5.0, 11.0):
        mi = int(m_t * sfreq)
        span = int(1.6 * sfreq)
        if mi + span < n_times:
            data[idx_t7, mi:mi + span] += emg_sig[mi:mi + span]
            data[idx_t8, mi:mi + span] += 0.85 * emg_sig[mi:mi + span]

    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=["eeg"] * len(ch_names))
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="ignore")
    raw.set_channel_types({"VEO": "eog", "M1": "misc", "M2": "misc"}, verbose="ERROR")
    annot = mne.Annotations(
        onset=onsets_s,
        duration=[0.0] * len(onsets_s),
        description=descs,
    )
    raw.set_annotations(annot, verbose="ERROR")
    return raw


def ensure_mvp_sample_dataset(out_dir: str | Path) -> Path:
    """Create a 3-subject lightweight MI `.fif` cohort under out_dir (idempotent)."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    subjects = [
        ("sub-01", 101),
        ("sub-02", 202),
        ("sub-03", 303),
    ]
    for sid, seed in subjects:
        sub_dir = root / sid
        sub_dir.mkdir(parents=True, exist_ok=True)
        fif_path = sub_dir / f"{sid}_mi_raw.fif"
        if not fif_path.is_file():
            raw = build_synthetic_mi_raw(seed=seed)
            raw.save(fif_path, overwrite=True, verbose="ERROR")
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare lightweight 3-subject synthetic MI dataset for MVP testing.")
    parser.add_argument("--out", default="runs/_mvp_sample_data", help="Output dataset directory")
    args = parser.parse_args()
    out = ensure_mvp_sample_dataset(args.out)
    print(f"[MVP Sandbox] Ready (3 subjects): {out}")
    print("=" * 72)
    print(" EEG-Harness MVP 最小处理与返工闭环测试指引")
    print("=" * 72)
    print(f" 1. 已准备好 3 人轻量化测试数据目录（也可挂载你自己的队列）:\n    {out}")
    print(" 2. 对话区点击 '+ 挂载' 选择上方目录后，可复制这句首问测试全链参数直达:")
    print("    这 3 个人的运动想象数据：1=纯右，2=纯左，3=规划左，4=规划右；1-40 Hz 带通、")
    print("    50 Hz 陷波、平均参考（M1/M2 不入平均参考，VEO 为辅助导不入头皮 ICA）；")
    print("    ICA 12 成分，使用 ICLabel 肌电阈值 0.6；分段 0-4 s，基线 -0.5-0 s；")
    print("    只要个人/群体 ERD/ERS 图、每人干净 .fif 和队列张量 npy，不要 Word 报告。")
    print(" 3. 重点体验 4 件事：")
    print("    - 行内 ICA 卡调 L0 '肌电/眼电阈值' -> 仅刷新建议、保留手动勾选")
    print("    - 签完 1 人 -> 队列卡原地更新，不回跳到第 1 人")
    print("    - 跑完交付后去工作台点 '撤销剔除并重选 ICA' 或 '比较设置' -> 点 '采用此版本并更新队列'")
    print("    - 原对话交付卡看指纹是否刷新、人数是否仍为 3 人；再试 '全队带通改为 1-30 Hz，其他不变'")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
