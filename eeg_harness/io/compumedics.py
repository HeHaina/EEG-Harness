# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Headless Compumedics/Profusion SLP reader."""
from __future__ import annotations

from ..i18n import tr

import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


STAGE_MAPPING = {
    0: ("Unscored", "?"), 1: ("N1", "N1"), 2: ("N2", "N2"),
    3: ("N3", "N3"), 4: ("N4", "N4"), 5: ("REM", "R"),
    10: ("Wake", "W"), 128: ("Unsure", "?"), 129: ("Movement", "M"),
    138: ("Unscored", "?"),
}
_PHI_KEYS = {"surname", "givenname", "dob", "socialsecurityno", "address",
             "homephone", "businessphone", "guardian"}


def _child(element, name: str, default=None):
    child = next((item for item in list(element) if item.tag.casefold() == name.casefold()), None)
    return child.text if child is not None and child.text is not None else default


def parse_studycfg(folder: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    root = Path(folder).expanduser().resolve()
    cfg = next((p for p in (root / "STUDYCFG.XML", root / "STUDYCFG.xml") if p.is_file()), None)
    if cfg is None:
        raise FileNotFoundError(tr("缺少 STUDYCFG.XML：{root}", root=root))
    xml = ET.parse(cfg).getroot()
    raw_header = {item.tag: item.text for item in list(xml)
                  if list(item) == [] and item.text is not None}
    header = {key: value for key, value in raw_header.items()
              if key.casefold() not in _PHI_KEYS}
    header["phi_fields_present"] = sorted(key for key in raw_header
                                          if key.casefold() in _PHI_KEYS)
    channels = {}
    channels_node = next((item for item in list(xml) if item.tag.casefold() == "channels"), None)
    for element in (list(channels_node) if channels_node is not None else []):
        label = _child(element, "Label")
        if not label:
            continue
        item = {
            "filename": _child(element, "Filename", ""),
            "rate": float(_child(element, "Rate", 0) or 0),
            "type": int(float(_child(element, "Type", 1) or 1)),
            "sensitivity": float(_child(element, "Sensitivity", 1) or 1),
            "unit": _child(element, "UnitOfMeasure", "") or "",
            "group": int(float(_child(element, "Group", -1) or -1)),
            "discrete": _child(element, "DiscreteData") is not None,
        }
        channels[str(label)] = item
    return header, channels


def _read_dat(path: Path, dtype=np.float32):
    return np.memmap(path, dtype=dtype, mode="r")


@dataclass
class CompumedicsSource:
    path: Path
    target_fs: float | None = 256.0

    def __post_init__(self) -> None:
        self.path = Path(self.path).expanduser().resolve()
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)
        self.header, self.channels = parse_studycfg(self.path)
        self._stages = None

    @property
    def format(self) -> str:
        return "compumedics_slp"

    def _channel_path(self, name: str) -> Path:
        item = self.channels[name]
        path = self.path / item["filename"]
        if not path.exists():
            path = next((p for p in self.path.iterdir() if p.name.casefold() == Path(item["filename"]).name.casefold()), path)
        return path

    def read_channel(self, name: str) -> np.ndarray:
        item = self.channels[name]
        path = self._channel_path(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.casefold() == ".d16":
            raise NotImplementedError(tr("D16 按需解码需要设备专用压缩参数，请先导出 DAT/EDF"))
        data = np.asarray(_read_dat(path), dtype=float)
        # ``Sensitivity`` in STUDYCFG is a display setting.  DAT float32
        # samples already carry the physical value, so it must not be used as
        # an additional ADC gain here.
        if str(item.get("unit", "")).casefold() == "v":
            data *= 1e6
        return data

    def _read_channel_slice(self, name: str, start: int, stop: int) -> np.ndarray:
        item = self.channels[name]
        path = self._channel_path(name)
        if path.suffix.casefold() == ".d16":
            raise NotImplementedError(tr("D16 按需解码需要设备专用压缩参数，请先导出 DAT/EDF"))
        mm = _read_dat(path)
        data = np.asarray(mm[max(0, start):max(0, stop)], dtype=float)
        # See read_channel: this field is display metadata, not a scale
        # factor for the float32 DAT samples.
        if str(item.get("unit", "")).casefold() == "v":
            data *= 1e6
        return data

    def read_tile(self, channels=None, t0: float = 0.0, t1: float | None = None,
                  target_fs: float | None = None):
        names = list(channels or self.channels)
        arrays, fs = [], []
        common_fs = float(target_fs or self.target_fs or 0)
        for name in names:
            item = self.channels[name]
            rate = float(item["rate"])
            requested_stop = None if t1 is None else int(round(t1 * rate))
            start = max(0, int(round(t0 * rate)))
            path = self._channel_path(name)
            n_samples = path.stat().st_size // np.dtype(np.float32).itemsize
            stop = n_samples if requested_stop is None else min(n_samples, requested_stop)
            tile = self._read_channel_slice(name, start, stop)
            if common_fs and abs(rate - common_fs) > 1e-9:
                from scipy.signal import resample_poly
                from math import gcd
                a, b = int(round(common_fs)), int(round(rate))
                g = gcd(a, b)
                tile = resample_poly(tile, a // g, b // g)
            arrays.append(tile)
            fs.append(common_fs or rate)
        if not arrays:
            return np.empty((0, 0)), float(self.target_fs or 0)
        common = min(len(x) for x in arrays)
        return np.vstack([x[:common] for x in arrays]), float(fs[0])

    def sleep_stages(self):
        if self._stages is None:
            files = sorted(self.path.glob("SLP*.DAT"), key=lambda p: p.stat().st_mtime)
            self._stages = np.fromfile(files[-1], dtype=np.uint8) if files else np.array([], dtype=np.uint8)
        return self._stages.copy()

    def metadata(self) -> dict[str, Any]:
        rows = []
        for name, item in self.channels.items():
            path = self._channel_path(name)
            rows.append({"name": name, **item, "path": str(path),
                         "exists": path.is_file()})
        return {"format": self.format, "path": str(self.path), "header": self.header,
                "channels": rows, "sleep_stage_count": int(len(self.sleep_stages()))}

    def raw(self, target_fs: float | None = None):
        import mne
        from scipy.signal import resample_poly
        target = float(target_fs or self.target_fs or max((float(v["rate"]) for v in self.channels.values()
                                                          if not v["discrete"] and v["rate"]), default=256))
        selected = []
        for name, item in self.channels.items():
            label = name.casefold()
            if item["discrete"] or item["type"] != 1:
                continue
            # Keep high-frequency electrophysiology in Raw; respiration and
            # oximetry remain available through read_tile/metadata.
            if any(token in label for token in ("spo2", "pulse", "pleth", "airflow", "thor", "abdo", "snore", "nasal")):
                continue
            selected.append(name)
        arrays, names = [], []
        for name in selected:
            item = self.channels[name]
            data = self.read_channel(name)
            rate = float(item["rate"])
            if rate != target:
                from math import gcd
                up, down = int(round(target)) // gcd(int(round(target)), int(round(rate))), int(round(rate)) // gcd(int(round(target)), int(round(rate)))
                data = resample_poly(data, up, down)
            arrays.append(np.asarray(data, dtype=float)[:])
            names.append(name)
        if not arrays:
            raise ValueError(tr("SLP 中没有可转换的高频电生理通道"))
        n = min(map(len, arrays))
        data = np.vstack([x[:n] for x in arrays])
        types = []
        for name in names:
            label = name.casefold()
            types.append("eog" if "eog" in label or label in {"e1", "e2"} else
                         "emg" if "emg" in label or "chin" in label or "leg" in label else
                         "ecg" if "ecg" in label else "eeg")
        # Convert µV back to the V convention expected by MNE.
        data = data * 1e-6
        return mne.io.RawArray(data, mne.create_info(names, target, types), verbose="ERROR")


def read_compumedics(path: str | Path, **kwargs):
    return CompumedicsSource(Path(path), **kwargs)
