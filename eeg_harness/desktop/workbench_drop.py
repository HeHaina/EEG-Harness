# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local file drops for the workbench. No job is created or started here."""
from pathlib import Path
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget
from ..core.file_inspector import inspect_directory


class DropWorkbench(QWidget):
    filesDropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)

    @staticmethod
    def paths(event):
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        if self.paths(event):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dropEvent(self, event):
        paths = self.paths(event)
        if paths:
            event.setDropAction(Qt.CopyAction)
            event.accept()
            self.filesDropped.emit(paths)


def record_paths(paths):
    records = []
    for value in paths:
        p = Path(value)
        if p.is_dir() and p.suffix.lower() not in {".mff", ".slp"} and not (p / "X.npy").is_file():
            records.extend(Path(item.path) for item in inspect_directory(p, read=False))
            continue
        if p.name.casefold() == "evt.bdf":
            primary = [f for f in p.parent.iterdir() if f.name.casefold() == "data.bdf" and f.is_file()]
            if len(primary) == 1:
                p = primary[0]
        companion = {".vmrk": ".vhdr", ".fdt": ".set", ".21e": ".eeg",
                     ".dpa": ".dat", ".ceo": ".dat", ".eeg": ".vhdr"}.get(p.suffix.lower())
        if companion and p.with_suffix(companion).is_file():
            p = p.with_suffix(companion)
        records.append(p)
    return list(dict.fromkeys(str(p.resolve()) for p in records))
