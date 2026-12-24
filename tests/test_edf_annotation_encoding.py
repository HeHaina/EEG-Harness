# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

import mne
import pytest

from eeg_harness.io.registry import read_edf_bdf


def test_truncated_utf8_preserves_events_and_readable_prefix():
    data = "合并".encode()[:-1]
    class Recording:
        annotations = mne.Annotations([1, 2], [0, 0.5], ["T1", data.decode("latin1")])

    def reader(path, encoding="utf8", **opts):
        if encoding == "utf8":
            raise Exception("Encountered invalid byte in at least one annotations channel.")
        assert encoding == "latin1"
        return Recording()

    with pytest.warns(RuntimeWarning, match="UTF-8"):
        raw = read_edf_bdf(reader, "fixture.bdf")
    assert raw.annotations.description.tolist() == ["T1", r"合\xe5\xb9"]
    assert raw.annotations.onset.tolist() == [1, 2]
    assert raw.annotations.duration.tolist() == [0, 0.5]


def test_structural_error_is_not_reinterpreted_as_encoding():
    def reader(path, **opts):
        assert "encoding" not in opts
        raise ValueError("bad header")

    with pytest.raises(ValueError, match="bad header"):
        read_edf_bdf(reader, "broken.edf")


_VENDOR_TAL_PAYLOAD = bytes.fromhex("fe 83 d4 9a b0 fd da e3 c8 81 94 ff d2 89 a1 c3 fe 9c d7 eb a3 d9 f5 86")


def test_binary_vendor_subrecord_preserves_neighboring_events():
    with pytest.raises(UnicodeDecodeError):
        _VENDOR_TAL_PAYLOAD.decode("utf-8")

    class Recording:
        annotations = mne.Annotations([1, 2, 3], [0.1, 0, 0.2],
                                      ["T1", _VENDOR_TAL_PAYLOAD.decode("latin1"), "T2"])

    def reader(path, encoding="utf8", **opts):
        if encoding == "utf8":
            raise Exception("Encountered invalid byte in at least one annotations channel.")
        assert encoding == "latin1"
        return Recording()

    with pytest.warns(RuntimeWarning, match="UTF-8"):
        raw = read_edf_bdf(reader, "fixture.bdf")
    assert raw.annotations.description[[0, 2]].tolist() == ["T1", "T2"]
    assert raw.annotations.onset[[0, 2]].tolist() == [1, 3]
    assert raw.annotations.duration[[0, 2]].tolist() == [0.1, 0.2]


@pytest.mark.parametrize("case", ["ok", "clock", "outside", "count", "conflict"])
def test_split_bdf_uses_main_clock_and_checks_event_evidence(tmp_path, monkeypatch, case):
    from datetime import datetime, timezone
    import numpy as np

    signal = tmp_path / "data.bdf"
    event = tmp_path / "evt.bdf"
    start = b"01.01.2512.00.00"
    signal.write_bytes(b" " * 168 + start)
    header = bytearray(b" " * 288)
    header[:8] = b"\xffBIOSEMI"
    header[168:184] = start if case != "clock" else b"01.01.2512.00.01"
    header[192:197] = b"BDF+C"
    header[236:237] = b"3" if case == "count" else b"2"
    header[252:253] = b"2"
    header[256:288] = b"Empty Event DataBDF Annotations "
    event.write_bytes(header)
    raw = mne.io.RawArray(np.zeros((1, 1000)), mne.create_info(["Cz"], 100, "eeg"), verbose=False)
    raw.set_meas_date(datetime(2025, 1, 1, 12, tzinfo=timezone.utc))
    if case == "conflict":
        raw.set_annotations(mne.Annotations([1], [0], ["other"]))
    # The second event is later than the two one-second placeholder records.
    markers = mne.Annotations([1, 10 if case == "outside" else 9.5], [0, 0], ["1", "2"])
    monkeypatch.setattr(mne, "read_annotations", lambda path, **kwargs: markers)
    if case == "ok":
        result = read_edf_bdf(lambda *args, **kwargs: raw, signal)
        assert result.annotations.onset.tolist() == [1, 9.5]
        assert result.annotations.description.tolist() == ["1", "2"]
    else:
        with pytest.raises(ValueError, match="evt.bdf"):
            read_edf_bdf(lambda *args, **kwargs: raw, signal)
