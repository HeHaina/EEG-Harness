# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Headless Nihon Kohden EEG-1200A reader.

The binary layout differs between EEG-1200A exports.  MNE already contains
the maintained decoder, so it is used for the full Raw object when available.
Sidecar parsing and tile access stay in this adapter, which means callers do
not need a GUI or an EDF conversion step.  A small memmap path is provided for
exports that ship a JSON layout sidecar (useful for validation fixtures and
future device variants).
"""
from __future__ import annotations

from ..i18n import tr

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_PHI_KEYS = {"patient_id", "patient_name", "name", "surname", "givenname",
             "dob", "birthdate", "hospital_id", "hospital", "address"}


def _redact_payload(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        removed = []
        for key, item in value.items():
            if str(key).casefold() in _PHI_KEYS:
                removed.append(str(key))
            else:
                out[key] = _redact_payload(item)
        if removed:
            out["phi_fields_present"] = sorted(set(removed))
        return out
    if isinstance(value, list):
        return [_redact_payload(item) for item in value]
    return value


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "cp932", "shift_jis", "euc_jp", "latin1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin1", errors="replace")


def _sidecar_text(path: Path) -> str:
    return _decode(path.read_bytes()) if path.is_file() else ""


def parse_sidecars(path: str | Path) -> dict[str, Any]:
    """Extract best-effort channel/time metadata without reading EEG samples."""
    eeg = Path(path).expanduser().resolve()
    stem = eeg.with_suffix("")
    result: dict[str, Any] = {"path": str(eeg), "format": "nihon_kohden_eeg",
                              "companions": [], "channels": []}
    for suffix in (".21E", ".PNT", ".JSON", ".json"):
        candidate = stem.with_suffix(suffix)
        if candidate.is_file():
            result["companions"].append(str(candidate))
            if candidate.suffix.lower() == ".json":
                try:
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        result.update(_redact_payload(payload))
                except (OSError, json.JSONDecodeError):
                    pass
            elif candidate.suffix.upper() == ".21E":
                text = _sidecar_text(candidate)
                # Different exports use one label per line or a label table;
                # retain only plausible channel-like tokens.
                labels = []
                for line in text.splitlines():
                    tokens = re.findall(r"[A-Za-z][A-Za-z0-9 _-]{0,15}", line)
                    if tokens:
                        label = tokens[-1].strip()
                        if label and label.casefold() not in {"channel", "name", "number"}:
                            labels.append(label)
                result["channels"] = list(dict.fromkeys(labels))[:256]
            else:
                text = _sidecar_text(candidate)
                # PNT may contain patient and operator text.  Keep only an
                # integrity hint in the computational metadata.
                import hashlib
                result["pnt_bytes"] = {"length": len(text),
                                       "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    layout = result.get("layout") or {}
    if isinstance(layout, dict):
        result.setdefault("sfreq", layout.get("sfreq"))
        result.setdefault("n_channels", layout.get("n_channels"))
    return result


@dataclass
class NihonKohdenSource:
    path: Path
    preload: bool = False

    def __post_init__(self) -> None:
        self.path = Path(self.path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.sidecars = parse_sidecars(self.path)
        self._raw = None

    @property
    def format(self) -> str:
        return "nihon_kohden_eeg"

    def _open_layout_memmap(self):
        layout = self.sidecars.get("layout") or self.sidecars
        if not isinstance(layout, dict) or not layout.get("sfreq") or not layout.get("n_channels"):
            return None
        dtype = np.dtype(layout.get("dtype", "<i2"))
        offset = int(layout.get("data_offset", 0))
        mm = np.memmap(self.path, dtype=dtype, mode="r", offset=offset)
        n_channels = int(layout["n_channels"])
        n_samples = mm.size // n_channels
        return mm[: n_samples * n_channels].reshape(n_samples, n_channels).T, float(layout["sfreq"])

    def _read_eeg1200a_binary(self):
        """Decode the V01.00 EEG-1200A layout used by the clinical export.

        This fallback decodes the EEG-1200A binary layout directly when MNE
        cannot open the file.
        """
        content = self.path.read_bytes()
        version = content[:16].decode("ascii", errors="ignore").strip("\x00")
        if "EEG-1200A" not in version:
            raise ValueError(tr("非 EEG-1200A 文件：{version}", version=version))
        base = self.path.with_suffix("")
        labels = {}
        for candidate in (base.with_suffix(".21E"), base.with_suffix(".21e")):
            if not candidate.is_file():
                continue
            section = None
            for line in candidate.read_text(encoding="ascii", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("["):
                    section = line.upper()
                elif section == "[ELECTRODE]" and "=" in line:
                    key, value = line.split("=", 1)
                    try:
                        labels[int(key)] = value.strip()
                    except ValueError:
                        continue
            break
        if len(content) < 0x3F2:
            raise ValueError(tr("EEG-1200A 文件头不完整"))
        ctl_addr = struct.unpack_from("<I", content, 0x0092)[0]
        data_addr = struct.unpack_from("<I", content, ctl_addr + 18)[0]
        sfreq = struct.unpack_from("<H", content, data_addr + 26)[0] & 0x3FFF
        ext1 = struct.unpack_from("<I", content, 0x03EE)[0]
        ext2 = struct.unpack_from("<I", content, ext1 + 18)[0]
        ext3 = struct.unpack_from("<I", content, ext2 + 20)[0]
        num_ch_raw = struct.unpack_from("<H", content, ext3 + 68)[0]
        num_channels = num_ch_raw + 1
        if not sfreq or not num_ch_raw or num_channels > 256:
            raise ValueError(tr("EEG-1200A 文件头中的采样率或通道数无效"))
        indices, names = [], []
        for i in range(num_ch_raw):
            idx = struct.unpack_from("<H", content, ext3 + 72 + i * 10)[0]
            indices.append(idx)
            names.append(labels.get(idx, f"CH{idx}"))
        record_address = ext3 + 72 + num_ch_raw * 10
        n_samples = (len(content) - record_address) // (num_channels * 2)
        if n_samples <= 0:
            raise ValueError(tr("EEG-1200A 没有可用采样数据"))
        digital = np.frombuffer(content[record_address:record_address + n_samples * num_channels * 2],
                                dtype="<u2").reshape(num_channels, n_samples, order="F")
        micro = set(range(0, 42)) | {74, 75} | set(range(78, 1096))
        data = np.empty((num_ch_raw, n_samples), dtype=np.float64)
        for i, idx in enumerate(indices):
            gain = 1e-6 * 6399.902 / 65535 if idx in micro else 1e-3 * 24005.46 / 65535
            data[i] = (digital[i].astype(np.float64) - 32768.0) * gain
        return data, names, float(sfreq)

    def raw(self):
        if self._raw is not None:
            return self._raw
        mapped = self._open_layout_memmap()
        if mapped is not None:
            data, sfreq = mapped
            import mne
            names = self.sidecars.get("channels") or [f"EEG{i + 1}" for i in range(data.shape[0])]
            names = list(names)[: data.shape[0]]
            if len(names) < data.shape[0]:
                names.extend(f"EEG{i + 1}" for i in range(len(names), data.shape[0]))
            info = mne.create_info(names, sfreq, ["eeg"] * len(names))
            self._raw = mne.io.RawArray(np.asarray(data, dtype=float), info, verbose="ERROR")
            return self._raw
        try:
            import mne
            self._raw = mne.io.read_raw_nihon(str(self.path), preload=self.preload, verbose="ERROR")
            return self._raw
        except Exception as mne_exc:
            try:
                data, names, sfreq = self._read_eeg1200a_binary()
                import mne
                info = mne.create_info(names, sfreq, ["eeg"] * len(names))
                self._raw = mne.io.RawArray(data, info, verbose="ERROR")
                return self._raw
            except Exception as fallback_exc:
                raise RuntimeError(
                    tr("MNE 与 EEG-1200A 备用解析均失败：MNE={mne}; fallback={fallback}", mne=mne_exc, fallback=fallback_exc)) from fallback_exc

    def metadata(self) -> dict[str, Any]:
        meta = dict(self.sidecars)
        try:
            raw = self.raw()
            meta.update({"n_channels": len(raw.ch_names), "channels": list(raw.ch_names),
                         "sfreq": float(raw.info["sfreq"]),
                         "n_samples": int(raw.n_times),
                         "duration_s": float(raw.n_times / raw.info["sfreq"]),
                         "annotations": [str(x) for x in raw.annotations.description]})
        except Exception as exc:
            meta["read_error"] = f"{type(exc).__name__}: {exc}"
        return meta

    def read_tile(self, channels=None, t0: float = 0.0, t1: float | None = None):
        raw = self.raw()
        if t1 is None:
            t1 = raw.times[-1] + 1.0 / raw.info["sfreq"]
        picks = channels or list(raw.ch_names)
        return raw.copy().crop(max(0.0, t0), max(t0, t1), include_tmax=False).get_data(picks=picks)

    def close(self) -> None:
        self._raw = None
