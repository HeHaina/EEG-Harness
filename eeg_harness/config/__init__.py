# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration resolution for the local EEG pipeline."""

from .resolver import resolve_config, load_json, load_erp_components, save_effective_config

def prepare_mne_config():
    """Allow CLI and desktop startup with a read-only Windows profile."""
    import os
    from pathlib import Path

    if os.name != "nt" or "_MNE_FAKE_HOME_DIR" in os.environ:
        return
    appdata = os.environ.get("APPDATA")
    home = Path(appdata) if appdata and (Path(appdata) / ".mne").is_dir() else Path.home()
    config = home / ".mne" / "mne-python.json"
    try:
        # MNE opens existing preferences in r+ mode even for a read during import.
        with config.open("r+"):
            pass
    except FileNotFoundError:
        return
    except PermissionError:
        import atexit
        import tempfile
        import warnings

        temporary = tempfile.TemporaryDirectory(prefix="eeh-mne-", ignore_cleanup_errors=True)
        atexit.register(temporary.cleanup)
        os.environ["_MNE_FAKE_HOME_DIR"] = temporary.name
        warnings.warn("MNE preferences are inaccessible. Using temporary defaults for this process.",
                      RuntimeWarning, stacklevel=2)


__all__ = ["resolve_config", "load_json", "load_erp_components", "save_effective_config"]
