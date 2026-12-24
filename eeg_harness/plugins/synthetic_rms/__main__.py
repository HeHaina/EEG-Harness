# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Run an opt-in, standalone example with generated input and audited output."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np


def run(output: Path):
    time = np.arange(256) / 256
    voltage_v = 10e-6 * np.sin(2 * np.pi * 8 * time)
    rms_uv = float(np.sqrt(np.mean(voltage_v**2))) * 1e6
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["channel", "rms_uv", "input_kind", "source_sha256"])
    writer.writerow(["SYN001", rms_uv, "synthetic_voltage_v", source_sha256])
    with output.open("x", encoding="utf8", newline="") as stream:
        stream.write(buffer.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
