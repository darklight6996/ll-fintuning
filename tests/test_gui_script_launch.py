"""`python gui/server.py` must be able to import core.* and gui.* (script launch
puts gui/, not the repo root, on sys.path)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_server_run_as_script_can_import_core_and_gui(tmp_path):
    code = (
        "import runpy, sys\n"
        f"sys.path[0] = {str(ROOT / 'gui')!r}\n"
        f"runpy.run_path({str(ROOT / 'gui' / 'server.py')!r}, run_name='server_under_test')\n"
        "import core.scope, gui.session\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
