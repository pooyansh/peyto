"""The platform image never imports Prefect: only ``prefect_flows`` does, and on request."""

from __future__ import annotations

import subprocess
import sys


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)


def test_importing_the_scheduler_does_not_import_prefect() -> None:
    done = _run(
        "import sys, peyto.scheduler, peyto.scheduler.cli, peyto.scheduler.tick;"
        "bad = [m for m in sys.modules if m == 'prefect' or m.startswith('prefect.')];"
        "print(bad); sys.exit(bool(bad))"
    )
    assert done.returncode == 0, done.stdout


def test_the_prefect_module_explains_a_missing_prefect() -> None:
    done = _run("import sys; sys.modules['prefect'] = None; import peyto.scheduler.prefect_flows")
    assert done.returncode != 0
    assert "peyto[prefect]" in done.stderr
