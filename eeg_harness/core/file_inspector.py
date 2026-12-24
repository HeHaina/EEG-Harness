# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any

from ..i18n import tr


READABLE = "readable"
MISSING_COMPANION = "missing_companion"
MISSING_DEPENDENCY = "missing_dependency"
UNSUPPORTED_VERSION = "unsupported_version"
CORRUPT = "corrupt"

_SIGNAL_SUFFIXES = {
    ".fif", ".edf", ".bdf", ".gdf", ".set", ".vhdr", ".cnt", ".raw",
    ".cdt", ".dat", ".eeg", ".mat", ".mff",
}
_COMPANION_SUFFIXES = {".vmrk", ".fdt", ".dpa", ".dpo", ".ceo"}
_TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".svg", ".webp", ".gif"}
_TEXT_SUFFIXES = {".json", ".txt", ".log", ".md"}


@dataclass
class FileInspection:
    path: str
    format: str
    object_type: str = "unknown"
    status: str = READABLE
    reason: str = ""
    reader: str = ""
    companions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    operations: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return self.status == READABLE

    def to_dict(self) -> dict:
        return asdict(self)


def _channel_naming_style(ch_names: list[str]) -> str:
    eeg_like = [str(c) for c in ch_names if not str(c).upper().startswith(("STI", "EOG", "ECG", "EMG", "STATUS", "EMPTY"))]
    sample = eeg_like or [str(c) for c in ch_names]
    if any(re.match(r"^\s*EEG[ _:-]+.*(?:REF|LE|RE|A1|A2)$", c, re.I) for c in sample):
        return "prefixed_ref"
    if any(re.match(r"^\s*EEG[ _:-]+", c, re.I) for c in sample):
        return "prefixed"
    return "bare"


def _raw_metadata(raw) -> dict[str, Any]:
    from ..intake.profiler import assess_signal_quality, channel_type, coordinate_evidence, normalize_channel_name
    channel_types: dict[str, int] = {}
    eeg_channels: list[str] = []
    try:
        for name, kind in zip(raw.ch_names, raw.get_channel_types()):
            channel_types[kind] = channel_types.get(kind, 0) + 1
            if kind == "eeg" or channel_type(name, kind) == "eeg":
                eeg_channels.append(name)
    except Exception:
        pass
    sfreq = float(raw.info["sfreq"])
    coords = coordinate_evidence(raw.info)
    try:
        qc = assess_signal_quality(raw, sample_seconds=10.0)
    except Exception:
        qc = {}
    return {
        "n_channels": len(raw.ch_names),
        "n_eeg_channels": int(channel_types.get("eeg", len(eeg_channels))),
        "channels": list(raw.ch_names),
        "channel_types": channel_types,
        "channel_naming_style": _channel_naming_style(eeg_channels or list(raw.ch_names)),
        "normalized_eeg_channels": sorted({normalize_channel_name(c).casefold() for c in eeg_channels}),
        "coord_status": coords.get("coord_status", "missing"),
        "n_located": len(coords["located_channels"]),
        "sfreq": sfreq,
        "duration_s": float(raw.n_times / sfreq) if sfreq else 0.0,
        "n_annotations": len(raw.annotations),
        "meas_date": str(raw.info.get("meas_date") or ""),
        "signal_quality": qc,
    }


def _fif_candidates(path: Path) -> list[str]:
    name = path.name.lower()
    if name.endswith(("-epo.fif", "_epo.fif")) or "epoch" in name:
        return ["epochs", "evoked", "ica", "raw"]
    if name.endswith(("-ave.fif", "_ave.fif")) or "evoked" in name:
        return ["evoked", "epochs", "ica", "raw"]
    if "ica" in name:
        return ["ica", "raw", "epochs", "evoked"]
    return ["raw", "epochs", "evoked", "ica"]


def _read_fif(path: Path) -> tuple[str, str, dict[str, Any]]:
    import mne

    errors = []
    for kind in _fif_candidates(path):
        try:
            if kind == "raw":
                obj = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
                return kind, "mne.io.read_raw_fif", _raw_metadata(obj)
            if kind == "epochs":
                obj = mne.read_epochs(path, preload=False, verbose="ERROR")
                return kind, "mne.read_epochs", {
                    "n_epochs": len(obj),
                    "conditions": list(obj.event_id),
                    "event_id": dict(obj.event_id),
                    "tmin": float(obj.tmin),
                    "tmax": float(obj.tmax),
                    "sfreq": float(obj.info["sfreq"]),
                    "n_channels": len(obj.ch_names),
                    "channels": list(obj.ch_names),
                    "n_dropped": sum(1 for entry in obj.drop_log if entry),
                }
            if kind == "evoked":
                obj = mne.read_evokeds(path, verbose="ERROR")
                items = obj if isinstance(obj, list) else [obj]
                first = items[0]
                return kind, "mne.read_evokeds", {
                    "conditions": [item.comment or f"Evoked {i + 1}" for i, item in enumerate(items)],
                    "n_conditions": len(items),
                    "tmin": float(first.tmin),
                    "tmax": float(first.tmax),
                    "sfreq": float(first.info["sfreq"]),
                    "n_channels": len(first.ch_names),
                    "channels": list(first.ch_names),
                }
            obj = mne.preprocessing.read_ica(path, verbose="ERROR")
            return kind, "mne.preprocessing.read_ica", {
                "n_components": int(obj.n_components_),
                "n_channels": len(obj.ch_names),
                "channels": list(obj.ch_names),
                "requires_raw_association": True,
            }
        except (ValueError, TypeError, OSError, AttributeError) as exc:
            errors.append(f"{kind}: {exc}")
    try:
        ev = mne.read_events(path, verbose="ERROR")
        return "events_only", "mne.read_events", {
            "n_events": int(len(ev)),
            "event_codes": sorted({int(x[2]) for x in ev})[:50] if len(ev) else [],
        }
    except (ValueError, TypeError, OSError, AttributeError):
        pass
    raise ValueError(tr("FIF 内部对象无法识别；{errors}", errors=" | ".join(errors[-2:])))


def _read_signal(path: Path) -> tuple[str, str, dict[str, Any]]:
    if path.suffix.lower() == ".eeg" and path.with_suffix(".21E").exists():
        from ..io.registry import inspect_source
        metadata = inspect_source(path)
        return "raw", "eeg_harness.io.nihon_kohden", metadata
    import mne

    suffix = path.suffix.lower()
    readers = {
        ".edf": mne.io.read_raw_edf,
        ".bdf": mne.io.read_raw_bdf,
        ".gdf": mne.io.read_raw_gdf,
        ".set": mne.io.read_raw_eeglab,
        ".vhdr": mne.io.read_raw_brainvision,
        ".cnt": mne.io.read_raw_cnt,
        ".raw": mne.io.read_raw_egi,
        ".cdt": mne.io.read_raw_curry,
        ".dat": mne.io.read_raw_curry,
        ".eeg": mne.io.read_raw_nihon,
        ".mat": mne.io.read_raw_fieldtrip,
        ".mff": mne.io.read_raw_egi,
    }
    reader = readers[suffix]
    if suffix in {".edf", ".bdf"}:
        from ..io.registry import read_edf_bdf
        raw = read_edf_bdf(reader, path)
    elif suffix == ".set":
        from ..io.registry import read_eeglab_mat
        raw = read_eeglab_mat(reader, str(path), preload=False, verbose="ERROR")
    else:
        raw = reader(str(path), preload=False, verbose="ERROR")
    return "raw", f"mne.io.{reader.__name__}", _raw_metadata(raw)


def _brainvision_companions(path: Path) -> tuple[list[str], list[str]]:
    found: list[str] = []
    missing: list[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return found, [str(path)]
    for key in ("DataFile", "MarkerFile"):
        line = next((line for line in text.splitlines()
                     if line.strip().lower().startswith(key.lower() + "=")), None)
        if not line:
            missing.append(tr("{name} 未声明 {key}", name=path.name, key=key))
            continue
        referenced = line.split("=", 1)[1].strip().strip('"')
        candidate = path.parent / referenced
        if not candidate.exists():
            candidate = next((p for p in path.parent.iterdir()
                              if p.name.casefold() == referenced.casefold()), candidate)
        if candidate.exists():
            found.append(str(candidate))
        else:
            missing.append(str(candidate))
    return found, missing


def _curry_companions(path: Path) -> list[str]:
    names = {f"{base}{ext}".casefold()
             for base in (path.stem, path.name)
             for ext in (".ceo", ".dpa", ".dpo")}
    return [str(item) for item in sorted(path.parent.iterdir())
            if item.is_file() and item.name.casefold() in names]


def _biosemi_companions(path: Path) -> list[str]:
    if path.name.casefold() != "data.bdf":
        return []
    siblings = {item.name.casefold(): item for item in path.parent.iterdir() if item.is_file()}
    if "evt.bdf" not in siblings:
        return []
    return [str(siblings[name]) for name in ("evt.bdf", "recordinformation.json") if name in siblings]


def _classify_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return MISSING_DEPENDENCY, tr("缺依赖：{error}", error=exc)
    if isinstance(exc, FileNotFoundError):
        return MISSING_COMPANION, tr("缺配套文件：{error}", error=exc)
    message = str(exc)
    if isinstance(exc, NotImplementedError) or "version" in message.lower() and "support" in message.lower():
        return UNSUPPORTED_VERSION, tr("已识别但版本不支持：{message}", message=message)
    return CORRUPT, tr("损坏或结构不符：{error_type}: {message}", error_type=type(exc).__name__, message=message)


def inspect_file(path: str | Path, read: bool = True) -> FileInspection:
    p = Path(path).expanduser().resolve()
    folder = p if p.is_dir() else p.parent
    if (p.is_dir() or p.name in {"export_manifest.json", "X.npy"}) and (folder / "X.npy").is_file():
        result = FileInspection(str(p), "dl_tensor", object_type="dl_tensor")
        result.operations = ["view"]
        return result
    if p.is_dir() and p.suffix.casefold() == ".slp":
        result = FileInspection(str(p), "compumedics_slp", object_type="raw")
        result.reader = "eeg_harness.io.compumedics.CompumedicsSource"
        result.operations = ["view", "slice", "sleep_stages", "preprocess"]
        result.modes = ["PSG", "sleep"]
        if not read:
            result.reason = tr("仅完成格式检查，尚未读取 STUDYCFG.XML")
            return result
        try:
            from ..io.registry import inspect_source
            result.metadata = inspect_source(p)
            result.companions = [str(p / "STUDYCFG.XML")] if (p / "STUDYCFG.XML").exists() else []
        except Exception as exc:
            result.status, result.reason = _classify_error(exc)
        return result
    suffix = p.suffix.lower()
    result = FileInspection(path=str(p), format=suffix.lstrip(".") or ("directory" if p.is_dir() else "unknown"))
    if not p.exists():
        result.status = CORRUPT
        result.reason = tr("输入路径不存在")
        return result

    if p.is_file() and p.stat().st_size == 0:
        result.status = CORRUPT
        result.reason = tr("空文件（0 字节）")
        return result

    if suffix == ".erp" and p.is_file():
        with p.open("rb") as stream:
            header = stream.read(20)
        if header.startswith((b"MATLAB 5.0 MAT-file", b"MATLAB 7.3 MAT-file", b"\x89HDF")):
            result.object_type, result.format = "matrix", "erp_mat"
            result.operations = ["view"]
            result.reason = tr("需要确认矩阵或 ERP 结构元数据")
            if read:
                from ..io.condition_erp import read_erplab
                try:
                    data, channels, _, conditions = read_erplab(p)
                except (ImportError, OSError, ValueError, TypeError, NotImplementedError, IndexError):
                    pass
                else:
                    result.object_type = "condition_erp"
                    result.reason = ""
                    result.metadata = {"channels": channels, "conditions": conditions,
                                       "shape": list(data.shape), "unit": "V"}
            return result

    if p.is_dir() and suffix == ".slp":
        result.format = "slp"
        result.object_type = "raw"
        result.reader = "eeg_harness.io.compumedics"
        if not read:
            result.reason = tr("仅完成目录格式检查，尚未读取内部对象")
            return result
        try:
            from ..io.registry import inspect_source
            result.metadata = inspect_source(p)
            result.operations = ["view", "tile", "preprocess", "sleep_stages"]
            result.modes = ["PSG", "睡眠", "癫痫"]
        except Exception as exc:
            result.status, result.reason = _classify_error(exc)
        return result

    companions: list[str] = []
    if suffix == ".cdt":
        result.companions = _curry_companions(p)
    elif suffix == ".bdf":
        result.companions = _biosemi_companions(p)
    if suffix in {".mat", ".npy"}:
        result.object_type, result.reader = "matrix", "需要确认矩阵元数据"
        result.operations = ["view"]
        return result
    if p.name in {"tensor.npz","manifest.json"} and (p.parent/"axes.json").is_file():
        import json
        try:
            kind = json.loads((p.parent/"manifest.json").read_bytes())["spec"]["kind"]
            if kind in {"erp", "tfr", "spectral", "connectivity", "mi", "dual_gfp"}:
                result.object_type, result.reader = "feature", "Layer 2: "+kind
                result.operations = ["view"]
                return result
        except (OSError, ValueError, KeyError, TypeError):
            pass
    evidence_kinds = {"input_evidence.json": "intake_check", "ica_proposal.json": "ica_evidence",
                      "artifact_proposal.json": "epoch_qc"}
    if (p.name in evidence_kinds or p.name.endswith("-trial-evidence.json")
            or (suffix == ".json" and p.name.startswith("AR-") and p.name.endswith("-proposal.json"))):
        result.object_type = evidence_kinds.get(p.name, "epoch_qc")
        result.operations = ["view"]
        return result
    if p.name.startswith("RT-") and suffix==".json":
        import json
        try:
            if json.loads(p.read_bytes()).get("payload",{}).get("model")=="cluster_permutation":
                result.object_type, result.reader = "cluster", "Layer 3: cluster permutation"
                return result
        except (OSError, ValueError, AttributeError):
            pass
    if suffix == ".vhdr":
        companions, missing = _brainvision_companions(p)
        result.companions = companions
        if missing:
            result.status = MISSING_COMPANION
            result.reason = "；".join(missing)
            result.reader = "mne.io.read_raw_brainvision"
            result.object_type = "raw"
            return result
    if suffix not in _SIGNAL_SUFFIXES | _TABLE_SUFFIXES | _IMAGE_SUFFIXES | _TEXT_SUFFIXES | {".docx", ".pdf", ".rtf"}:
        result.status = UNSUPPORTED_VERSION
        result.reason = tr("未登记读取器；不会仅凭扩展名猜测内部结构")
        return result
    if not read:
        result.reason = tr("仅完成格式与配套文件检查，尚未读取内部对象")
        return result

    try:
        if suffix == ".fif":
            kind, reader, metadata = _read_fif(p)
        elif suffix in _SIGNAL_SUFFIXES:
            kind, reader, metadata = _read_signal(p)
        elif suffix in _TABLE_SUFFIXES:
            import pandas as pd
            if suffix == ".csv":
                frame = pd.read_csv(p)
            elif suffix == ".tsv":
                frame = pd.read_csv(p, sep="\t")
            else:
                frame = pd.read_excel(p)
            kind, reader = "metrics", f"pandas.read_{'excel' if suffix in {'.xls', '.xlsx'} else 'csv'}"
            metadata = {"columns": list(map(str, frame.columns)), "n_rows": len(frame),
                        "preview": frame.head(5).astype(str).to_dict("records")}
        elif suffix in _IMAGE_SUFFIXES:
            kind, reader, metadata = "figure", "desktop.image_preview", {}
        elif suffix in {".docx", ".pdf", ".rtf"}:
            kind, reader, metadata = "report", "desktop.report_preview", {}
        elif suffix in _TEXT_SUFFIXES:
            from ..io.condition_erp import epochs_path, array_prefix, read_tensor
            if suffix == ".json" and epochs_path(p) and array_prefix(p):
                shape = read_tensor(p).shape
                kind, reader = "condition_erp", "条件 ERP"
                metadata = {"shape": list(shape), "axes": ["condition", "channel", "time"]}
            else:
                kind, reader = "text", "desktop.text_preview"
                with p.open(encoding="utf-8-sig", errors="replace") as stream:
                    metadata = {"size_bytes": p.stat().st_size, "lines": sum(1 for _ in stream)}
        else:
            raise ValueError(tr("没有可用读取器"))
        result.object_type = kind
        result.reader = reader
        result.metadata = metadata
        if kind == "raw":
            ch_joined = " ".join(str(c) for c in (metadata.get("channels") or [])).casefold()
            n_eeg = int(metadata.get("n_eeg_channels", metadata.get("channel_types", {}).get("eeg", 0)))
            n_ch = int(metadata.get("n_channels") or 0)
            is_bdf_companion = (
                suffix == ".bdf"
                and (
                    p.name.casefold().endswith("#.bdf")
                    or "empty event data" in ch_joined
                    or (n_ch <= 1 and n_eeg == 0)
                )
            )
            is_fif_events_only = (
                suffix == ".fif"
                and (
                    "eventsonly" in p.stem.casefold()
                    or (n_eeg == 0 and n_ch <= 2 and any(tok in ch_joined for tok in ("event", "sti", "empty")))
                )
            )
            if is_bdf_companion:
                result.object_type = "companion"
                result.reason = tr("伴生空事件/辅助 BDF（如 Empty Event Data），已隔离，不创建被试分析任务")
                result.operations = ["view"]
                return result
            if is_fif_events_only:
                result.object_type = "events_only"
                result.reason = tr("纯事件 FIF 文件（EventsOnly），已隔离，不创建被试分析任务")
                result.operations = ["view"]
                return result
        if kind == "events_only":
            result.operations = ["view"]
            result.reason = tr("纯事件 FIF 文件（EventsOnly），已隔离，不创建被试分析任务")
            return result
        if kind == "raw":
            result.operations = ["view", "annotate", "preprocess", "average_reference"]
            result.modes = ["EEG", "PSG", "癫痫"]
        elif kind == "epochs":
            result.operations = ["view", "review_epochs", "select_conditions", "average", "plot"]
            result.modes = ["ERP", "MI"]
        elif kind == "evoked":
            result.operations = ["view", "compare", "measure", "plot"]
            result.modes = ["ERP", "MI"]
        elif kind == "condition_erp":
            result.operations = ["view", "compare", "plot"]
            result.modes = ["ERP"]
        elif kind == "ica":
            result.operations = ["view_components", "associate_raw"]
            result.modes = ["EEG"]
        elif kind == "metrics":
            result.operations = ["view_table", "statistics", "plot"]
        else:
            result.operations = ["preview", "select_for_report"]
    except Exception as exc:
        headers = {Path(name).suffix.lower() for name in result.companions} & {".dpa", ".dpo"}
        if suffix == ".cdt" and isinstance(exc, FileNotFoundError) and headers == {".dpo"}:
            result.status = MISSING_COMPANION
            result.reason = tr("已找到 .dpo，当前 Curry 读取器仍需同名 .cdt.dpa 参数头。")
        elif suffix == ".cdt" and not headers:
            result.status = MISSING_COMPANION
            result.reason = tr("缺少 Curry 参数头文件（.dpa 或 .dpo）：{error}", error=exc)
        else:
            result.status, result.reason = _classify_error(exc)
    return result


def inspect_directory(path: str | Path, read: bool = True) -> list[FileInspection]:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return [inspect_file(root, read=read)]
    if (root/"dataset_description.json").is_file():
        return [inspect_file(f,read=read) for f in sorted(root.glob("sub-*/**/eeg/*_eeg.*"))
                if f.suffix.lower() in {".vhdr",".edf",".bdf",".set",".fif"} and f.is_file()]
    paths = []
    owned = set()
    for header in root.rglob("*.vhdr"):
        found, _missing = _brainvision_companions(header)
        owned.update(str(Path(item).resolve()).casefold() for item in found)
    for data in root.rglob("*"):
        if data.is_file() and data.name.casefold() == "data.bdf":
            owned.update(str(Path(item).resolve()).casefold() for item in _biosemi_companions(data))
    for candidate in sorted(root.rglob("*")):
        if candidate.is_dir() and candidate.suffix.lower() == ".slp":
            paths.append(candidate)
            continue
        # A Compumedics directory is one logical record; its DAT/XML/STAG
        # members must not be surfaced again as independent signal files.
        if any(parent.suffix.lower() == ".slp" for parent in candidate.parents):
            continue
        suffix = candidate.suffix.lower()
        if suffix in _COMPANION_SUFFIXES or str(candidate.resolve()).casefold() in owned:
            continue
        if any(parent.suffix.lower() == ".mff" for parent in candidate.parents if parent != candidate):
            continue
        if suffix in _SIGNAL_SUFFIXES | _TABLE_SUFFIXES | _IMAGE_SUFFIXES | {".docx", ".pdf", ".rtf", ".erp"}:
            if candidate.is_file() or suffix == ".mff" and candidate.is_dir():
                paths.append(candidate)
    return [inspect_file(candidate, read=read) for candidate in paths]


def detect_cohort_schema_drift(inspections: list[Any]) -> dict[str, Any]:
    """Compare sampling rate, EEG channel counts, naming styles, and 3D coordinates across multi-file inputs."""
    norm_items = [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in inspections]
    signal_items = [
        item for item in norm_items
        if item.get("status") == READABLE and item.get("object_type") in {"raw", "epochs"}
    ]
    if len(signal_items) < 2:
        return {"detected": False, "code": "", "reasons": [], "message": "", "details": {}}

    sfreqs = sorted({round(float((item.get("metadata") or {}).get("sfreq", 0.0)), 3) for item in signal_items if (item.get("metadata") or {}).get("sfreq")})
    eeg_counts = sorted({
        int((item.get("metadata") or {}).get("n_eeg_channels") or (item.get("metadata") or {}).get("n_channels") or 0)
        for item in signal_items
    })
    naming_styles = sorted({
        str((item.get("metadata") or {}).get("channel_naming_style") or "")
        for item in signal_items
        if (item.get("metadata") or {}).get("channel_naming_style")
    })
    coord_states = sorted({
        str((item.get("metadata") or {}).get("coord_status") or "missing")
        for item in signal_items
        if (item.get("metadata") or {}).get("coord_status")
    })
    formats = sorted({str(item.get("format") or "") for item in signal_items if item.get("format")})

    reasons: list[str] = []
    messages: list[str] = []
    if len(sfreqs) > 1:
        reasons.append("sampling_rate")
        messages.append(tr("采样率不一致（{rates} Hz）", rates=" / ".join(f"{r:g}" for r in sfreqs)))
    if len(eeg_counts) > 1:
        reasons.append("eeg_channel_count")
        messages.append(tr("EEG 导联数不一致（{counts} 导）", counts=" / ".join(str(c) for c in eeg_counts)))
    if len(naming_styles) > 1:
        reasons.append("channel_naming_style")
        messages.append(tr("通道命名风格不一致（{styles}）", styles=" vs ".join(naming_styles)))
    if len(coord_states) > 1:
        reasons.append("coord_completeness")
        messages.append(tr("3D 电极坐标完整度不一致（{states}）", states=" / ".join(coord_states)))
    if reasons and len(formats) > 1:
        reasons.append("cross_format")
        messages.append(tr("跨格式混排（{formats}）", formats=" / ".join(formats)))

    detected = bool(reasons)
    return {
        "detected": detected,
        "code": "cohort_schema_drift" if detected else "",
        "reasons": reasons,
        "message": tr("cohort_schema_drift：检测到同批次跨文件参数漂移：{detail}", detail="；".join(messages)) if detected else "",
        "details": {
            "formats": formats,
            "sfreqs": sfreqs,
            "eeg_channel_counts": eeg_counts,
            "naming_styles": naming_styles,
            "coord_states": coord_states,
            "record_count": len(signal_items),
        },
    }
