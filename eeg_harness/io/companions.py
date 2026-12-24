# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Find acquisition companion files for freezing an input, not for dataset discovery."""
from pathlib import Path


def signal_companions(path):
    from ..core.file_inspector import inspect_file
    p=Path(path).resolve()
    files={Path(s).resolve() for s in inspect_file(p,read=False).companions}
    ext=p.suffix.lower()
    if ext==".set":
        # EEGLAB can reference an FDT with a different basename.
        from scipy.io import loadmat
        from .registry import read_eeglab_mat
        adjacent = p.with_suffix(".fdt")
        try:
            mat = read_eeglab_mat(loadmat, p, variable_names=["EEG", "data"], simplify_cells=True)
            data = mat.get("EEG", mat).get("data")
            if isinstance(data, str):
                # Match MNE's fallback for relocated SET/FDT pairs with stale names.
                declared = (p.parent / data).resolve()
                files.add(adjacent if not declared.is_file() and adjacent.is_file() else declared)
        except NotImplementedError:  # v7.3: preserve the conventional adjacent pair.
            if adjacent.is_file():
                files.add(adjacent)
    if ext in {".dat",".cdt"}:
        extensions=(".dap",".rs3",".ceo") if ext==".dat" else (".cdt.dpa",".cdt.cef",".cdt.ceo",".cdt.dpo")
        files.update(p.with_suffix(s) for s in extensions if p.with_suffix(s).is_file())
    return sorted(files-{p})
