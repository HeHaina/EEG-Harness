"""Exercise the process boundary with the standard handles used by the desktop."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from eeg_harness.core.store import JobStore
from eeg_harness.runtime.dsp_worker import dispatch


@pytest.mark.skipif(sys.platform != "win32", reason="Windows windowless launcher")
def test_windowless_parent_receives_result_despite_library_output(tmp_path, monkeypatch):
    exe = Path(sys.executable).with_name("pythonw.exe")
    if not exe.exists():
        pytest.skip("pythonw unavailable")
    JobStore(tmp_path).save_job({"job_id": "JOB-windowless", "state": "completed"})
    # Model Python and native library output during interpreter shutdown.
    (tmp_path / "sitecustomize.py").write_text(
        "import atexit, os, sys\n"
        "if 'eeg_harness.runtime.dsp_worker' in sys.orig_argv:\n"
        "    atexit.register(lambda: print('shutdown log', file=sys.stderr))\n"
        "    atexit.register(os.write, 1, b'native log\\n')\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), str(root)]))
    script = tmp_path / "windowless.py"
    script.write_text(
        "from pathlib import Path\nimport json\n"
        "from eeg_harness.runtime.dsp_worker import dispatch\n"
        "p = Path(__file__).parent\n"
        "r = dispatch('run', dict(workspace=str(p), job_id='JOB-windowless', max_steps=1))\n"
        "(p/'receipt.json').write_text(json.dumps(r))\n", encoding="utf-8")
    subprocess.run([str(exe), str(script)], creationflags=subprocess.DETACHED_PROCESS,
                   check=True, timeout=60)
    assert json.loads((tmp_path / "receipt.json").read_text())["state"] == "completed"


def test_abrupt_exit_reports_step_code_and_stderr(tmp_path, monkeypatch):
    # Terminate a real child after the last durable event, before any receipt.
    (tmp_path / "sitecustomize.py").write_text(
        "import os, sys\n"
        "if 'eeg_harness.runtime.dsp_worker' in sys.orig_argv:\n"
        "    sys.stdin.readline()\n"
        "    print('{\"type\":\"event\",\"data\":{\"target\":\"step_ica\"}}', flush=True)\n"
        "    os.write(2, b'worker diagnostic')\n"
        "    os._exit(29)\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    seen = []
    with pytest.raises(RuntimeError, match=r"exit=29, last=step_ica.*worker diagnostic"):
        dispatch("run", {"job_id": "JOB-test"}, on_event=seen.append)
    assert seen == [{"target": "step_ica"}]
