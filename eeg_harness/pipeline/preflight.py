# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

from ..i18n import tr


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _available_ram_mb() -> float | None:
    try:
        import psutil  # 可选依赖

        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:
        return None


def preflight_check(
    plan,
    config: dict[str, Any],
    work_dir: str | Path,
    *,
    input_bytes: int = 0,
) -> dict[str, list[dict[str, str]]]:
    """返回 {'errors': [...], 'warnings': [...]}。errors 非空时禁止进入执行循环。"""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    step_names = {s.name for s in plan.steps}

    unsupported = {"eog_rls", "plot_gfp", "plot_itpc"}.intersection(step_names)
    if unsupported:
        errors.append({"code": "unsupported_release_steps", "step": "preflight",
                       "message": tr("当前版本不支持所选步骤：{steps}", steps=", ".join(sorted(unsupported)))})
    for name in ("filter", "ica"):
        section = config.get(name) or {}
        for engine in (section.get("engine"), config.get(f"{name}_engine")):
            if engine not in (None, "mne"):
                errors.append({"code": "unsupported_engine", "step": name,
                               "message": tr("当前版本不支持所选处理引擎")})
                break
    from .strategies import artifact_detector
    for name in ((config.get("ica") or {}).get("artifact_detector"),
                 (config.get("artifact_detection") or {}).get("detector"),
                 config.get("artifact_detector")):
        if name is not None:
            try:
                artifact_detector(name)
            except ValueError:
                errors.append({"code": "unsupported_detector", "step": "preflight",
                               "message": tr("当前版本不支持所选伪迹检测器")})

    stage = config.get("reference_stage", "pre_ica")
    if stage not in ("pre_ica", "post_ica") or (
        stage == "post_ica"
        and (config.get("reference") != "average" or "apply_ica" not in step_names)
    ):
        errors.append(
            {
                "code": "invalid_reference_stage",
                "step": "preprocess",
                "message": tr("后置平均参考需要 average 和 apply_ica 步骤。"),
            }
        )
    # This advisory is non-blocking and leaves the processing configuration untouched.
    highpass = (config.get("filter") or {}).get("l_freq")
    epoch_cfg = config.get("epoch") or {}
    baseline = epoch_cfg.get("baseline")
    if (step_names.intersection({"epoch", "evoked", "build_epochs", "compute_erp"})
            and isinstance(highpass, (int, float)) and not isinstance(highpass, bool)
            and highpass >= 0.5 and isinstance(baseline, (list, tuple)) and len(baseline) == 2):
        start = epoch_cfg.get("tmin") if baseline[0] is None else baseline[0]
        end = epoch_cfg.get("tmax") if baseline[1] is None else baseline[1]
        if (isinstance(start, (int, float)) and not isinstance(start, bool)
                and isinstance(end, (int, float)) and not isinstance(end, bool)
                and start < end <= 0 and (end - start < 0.5 or start > -0.5)):
            warnings.append({
                "code": "highpass_baseline_interaction", "step": "preprocess",
                "message": tr("高通滤波 ≥ 0.5 Hz 已滤除慢漂移；叠加短刺激前基线可能将基线噪声引入试次（Delorme, 2023），偏高高通也可能使慢 ERP 波形失真（Tanner 等, 2016）。建议结合分叉对比核查波形。"),
            })

    # 1. ICA 与 ICLabel 依赖检查
    if "ica_review" in step_names or "apply_ica" in step_names:
        ica_cfg = config.get("ica") or {}
        n_comp = ica_cfg.get("n_components", 15)
        if (
            type(n_comp) not in (int, float)
            or (isinstance(n_comp, float) and not (0.0 < n_comp < 1.0))
            or (isinstance(n_comp, int) and n_comp < 2)
        ):
            errors.append(
                {
                    "code": "invalid_ica_n_components",
                    "step": "ica_review",
                    "message": tr("ICA n_components={components} 无效：请使用至少 2 的整数或 (0, 1) 方差解释率。", components=repr(n_comp)),
                }
            )
        if str(ica_cfg.get("artifact_detector") or "").casefold() in {
            "mne_icalabel",
            "icalabel",
            "iclabel",
        } and not _has_module("mne_icalabel"):
            errors.append(
                {
                    "code": "missing_dependency",
                    "step": "ica_review",
                    "message": tr("配置指定了 ICLabel，但当前环境未安装 mne-icalabel；该步骤不能静默等价替换为启发式阈值。"),
                }
            )
        if (
            str(ica_cfg.get("artifact_detector") or "").casefold()
            in {"mne_icalabel", "icalabel", "iclabel"}
            and config.get("reference_stage", "pre_ica") == "post_ica"
        ):
            warnings.append(
                {
                    "code": "iclabel_reference_mismatch",
                    "step": "ica_review",
                    "message": tr("ICLabel 训练于平均参考（CAR）拓扑；当前 reference_stage=post_ica，分类结果需人工核对。"),
                }
            )

    # 2. AutoReject 依赖检查
    if (
        "detect_epoch_artifacts" in step_names
        or (
            "detect_artifacts" in step_names
            and (config.get("artifact_detection") or {}).get("detector") == "autoreject"
        )
    ) and not _has_module("autoreject"):
        errors.append(
            {
                "code": "missing_dependency",
                "step": "detect_epoch_artifacts",
                "message": tr("当前计划包含 AutoReject 步骤，但环境未安装 autoreject。"),
            }
        )

    # 3. 物理资源防呆（磁盘空间 + 可选内存估算）
    out_root = Path(work_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(out_root).free / (1024 * 1024)
    need_disk_mb = max(200.0, (input_bytes / (1024 * 1024)) * 4.0)
    if free_mb < need_disk_mb:
        errors.append(
            {
                "code": "insufficient_disk",
                "step": "preflight",
                "message": tr("输出盘剩余 {free} MB，低于安全估算 {needed} MB，请清理空间或更换运行目录。", free=f"{free_mb:.0f}", needed=f"{need_disk_mb:.0f}"),
            }
        )
    ram_mb = _available_ram_mb()
    need_ram_mb = max(512.0, (input_bytes / (1024 * 1024)) * 6.0)
    if ram_mb is not None and ram_mb < need_ram_mb:
        warnings.append(
            {
                "code": "low_memory",
                "step": "preflight",
                "message": tr("可用内存 {available} MB 偏紧（估算需求约 {needed} MB），建议单路串行执行。", available=f"{ram_mb:.0f}", needed=f"{need_ram_mb:.0f}"),
            }
        )

    return {"errors": errors, "warnings": warnings}
