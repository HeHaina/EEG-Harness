# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Format detection and headless reader dispatch."""
from __future__ import annotations

from ..i18n import tr

from pathlib import Path
import warnings

from .compumedics import CompumedicsSource
from .nihon_kohden import NihonKohdenSource


MNE_READERS = {
    ".edf": "read_raw_edf", ".bdf": "read_raw_bdf", ".gdf": "read_raw_gdf",
    ".set": "read_raw_eeglab", ".vhdr": "read_raw_brainvision",
    ".cnt": "read_raw_cnt", ".fif": "read_raw_fif",
    ".mff": "read_raw_egi", ".raw": "read_raw_egi",
    ".cdt": "read_raw_curry", ".dat": "read_raw_curry",
}


def detect_format(path: str | Path) -> str:
    p = Path(path).expanduser().resolve()
    if p.is_dir() and p.suffix.casefold() == ".slp":
        return "compumedics_slp"
    suffix = p.suffix.casefold()
    if suffix == ".eeg" and any(
            q.name.casefold() == p.with_suffix(".21E").name.casefold()
            for q in p.parent.iterdir()):
        return "nihon_kohden_eeg"
    if suffix in MNE_READERS:
        return suffix[1:]
    return "unknown"


def edf_header_duration(path: Path) -> float | None:
    """Read declared EDF/BDF signal duration without loading samples or annotations."""
    import math

    if path.suffix.casefold() not in {".edf", ".bdf"}:
        return None
    try:
        with path.open("rb") as stream:
            header = stream.read(256)
        if len(header) != 256 or header[:8] not in {b"0       ", b"\xffBIOSEMI"}:
            return None
        records = int(header[236:244])
        seconds = float(header[244:252])
    except (OSError, ValueError):
        return None
    duration = records * seconds
    if records > 0 and seconds > 0 and math.isfinite(duration):
        return duration
    return None


def _attach_bdf_events(raw, path: Path, encoding):
    """Use the signal clock for split BDF exports with one TAL per event record."""
    import mne
    import numpy as np

    sidecars = [f for f in path.parent.iterdir() if f.name.casefold() == "evt.bdf" and f.is_file()]
    if not sidecars:
        return
    if len(sidecars) != 1:
        raise ValueError(tr("存在多个 evt.bdf，请核对事件文件。"))
    sidecar = sidecars[0]
    with sidecar.open("rb") as stream:
        header = stream.read(288)
    if (header[:8] != b"\xffBIOSEMI" or header[192:197] != b"BDF+C"
            or header[252:256].strip() != b"2" or header[256:288] != b"Empty Event DataBDF Annotations "):
        raise ValueError(tr("无法确认 evt.bdf 的独立事件格式，请核对配套文件。"))
    with path.open("rb") as stream:
        start = stream.read(184)[168:184]
    if raw.info["meas_date"] is None or start != header[168:184]:
        raise ValueError(tr("data.bdf 与 evt.bdf 的起始时间不一致或缺失，请核对时间偏移。"))
    # The dummy event signal can be much shorter than the acquisition. Reading it
    # as Raw would silently crop markers after its final dummy sample.
    events = mne.read_annotations(str(sidecar), encoding=encoding or "utf8")
    duration = raw.n_times / raw.info["sfreq"]
    if (len(events) != int(header[236:244]) or not np.isfinite(events.onset).all()
            or not np.isfinite(events.duration).all() or (events.duration < 0).any()
            or (events.onset < 0).any() or (events.onset >= duration).any()
            or (events.onset + events.duration > duration).any()):
        raise ValueError(tr("evt.bdf 事件数量异常或时间超出主记录，请核对事件时间轴。"))
    if len(raw.annotations):
        if (np.array_equal(raw.annotations.description, events.description)
                and np.array_equal(raw.annotations.onset, events.onset)
                and np.array_equal(raw.annotations.duration, events.duration)):
            return
        raise ValueError(tr("主记录与 evt.bdf 的事件不一致，请确认事件来源。"))
    raw.set_annotations(events)


def read_edf_bdf(reader, path, *, preload=False, encoding=None):
    raw = _read_edf_bdf_signal(reader, path, preload=preload, encoding=encoding)
    if Path(path).name.casefold() == "data.bdf":
        _attach_bdf_events(raw, Path(path), encoding)
    return raw


def _read_edf_bdf_signal(reader, path, *, preload, encoding):
    options = dict(preload=preload, verbose="ERROR")
    if encoding is not None:
        return reader(str(path), encoding=encoding, **options)
    try:
        return reader(str(path), **options)
    except Exception as exc:
        if "invalid byte in at least one annotations channel" not in str(exc).lower():
            raise
    # Latin-1 transports each original byte intact. Decode the valid UTF-8
    # portions and leave malformed bytes visible instead of inventing labels.
    raw = reader(str(path), encoding="latin1", **options)
    names = set(raw.annotations.description)
    mapping = {s: s.encode("latin1").decode("utf8", "backslashreplace") for s in names}
    raw.annotations.rename({s: v for s, v in mapping.items() if s != v})
    warnings.warn(tr("EDF/BDF 注释含非 UTF-8 字节，无法解码部分已用十六进制转义保留。"),
                  RuntimeWarning, stacklevel=2)
    return raw


def read_eeglab_mat(reader, path, **options):
    """Retry MATLAB v5 character arrays using the byte order recorded in the header."""
    try:
        return reader(path, **options)
    except TypeError as exc:
        if "buffer is too small for requested array" not in str(exc) or "uint16_codec" in options:
            raise
        with Path(path).open("rb") as stream:
            marker = stream.read(128)[126:128]
        codec = {b"IM": "utf-16-le", b"MI": "utf-16-be"}.get(marker)
        if not codec:
            raise
    return reader(path, uint16_codec=codec, **options)


def open_source(path: str | Path, *, preload: bool = False, **kwargs):
    p = Path(path).expanduser().resolve()
    fmt = detect_format(p)
    if fmt == "compumedics_slp":
        allowed = {k: v for k, v in kwargs.items() if k in {"target_fs"}}
        return CompumedicsSource(p, **allowed)
    if fmt == "nihon_kohden_eeg":
        return NihonKohdenSource(p, preload=preload)
    reader_name = MNE_READERS.get(fmt) or MNE_READERS.get("." + fmt)
    if reader_name:
        import mne
        reader = getattr(mne.io, reader_name)
        if fmt in {"edf", "bdf"}:
            raw = read_edf_bdf(reader, p, preload=preload, encoding=kwargs.get("encoding"))
        elif fmt == "set":
            options = {"uint16_codec": kwargs["uint16_codec"]} if kwargs.get("uint16_codec") else {}
            raw = read_eeglab_mat(reader, str(p), preload=preload, verbose="ERROR", **options)
        else:
            raw = reader(str(p), preload=preload, verbose="ERROR")
        from ..intake.profiler import normalize_montage_orientation
        normalize_montage_orientation(raw.info)
        return raw
    raise ValueError(tr("没有可用的无头读取器：{path}", path=p))


def read_raw(path: str | Path, **kwargs):
    source = open_source(path, **kwargs)
    return source.raw() if hasattr(source, "raw") else source


def inspect_source(path: str | Path) -> dict:
    p = Path(path).expanduser().resolve()
    fmt = detect_format(p)
    if fmt == "compumedics_slp":
        return CompumedicsSource(p).metadata()
    if fmt == "nihon_kohden_eeg":
        return NihonKohdenSource(p).metadata()
    raw = open_source(p, preload=False)
    return {"format": fmt, "path": str(p), "channels": list(raw.ch_names),
            "sfreq": float(raw.info["sfreq"]), "n_channels": len(raw.ch_names),
            "n_samples": int(raw.n_times), "duration_s": float(raw.n_times / raw.info["sfreq"]),
            "annotations": [str(d) for d in raw.annotations.description]}
