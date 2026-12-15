"""Launch the showcase stack with its data kept in a local folder.

    uv run python -m showcase.launch             # up, data in showcase/out/data
    uv run python -m showcase.launch --data-dir /some/abs/path
    uv run python -m showcase.launch --down      # stop; the data folder is kept

It copies ``showcase/deploy.showcase.yaml`` to ``showcase/out/deploy.local.yaml`` with
``storage.data_dir`` set to the chosen folder, renders it with ``peyto-deploy render`` and runs
``docker compose up`` through ``peyto-deploy compose``. Postgres, Feast, the registry, MLflow and
the model runs keep their data under ``<data dir>/peyto``, so a restart or ``--down`` loses nothing.
Everything under ``showcase/out/`` is git-ignored.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = ["DEFAULT_DATA_DIR", "LOCAL_CONFIG", "TEMPLATE", "local_config", "main"]

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "showcase" / "deploy.showcase.yaml"
LOCAL_CONFIG = REPO_ROOT / "showcase" / "out" / "deploy.local.yaml"
DEFAULT_DATA_DIR = REPO_ROOT / "showcase" / "out" / "data"
PROFILES = ("--profile", "registry", "--profile", "serve")
_DATA_DIR_LINE = re.compile(r"^(\s*data_dir:)\s*\S.*$", re.MULTILINE)


def local_config(template: str, data_dir: Path) -> str:
    """The template with ``storage.data_dir`` replaced by ``data_dir``.

    Raises:
        ValueError: ``data_dir`` is relative or contains ``$`` (the deploy config refuses both),
            or the template does not have exactly one ``data_dir`` line.
    """
    if not data_dir.is_absolute() or "$" in str(data_dir):
        raise ValueError(f"data dir must be an absolute path without '$': {data_dir}")
    text, count = _DATA_DIR_LINE.subn(lambda m: f"{m.group(1)} {data_dir}", template)
    if count != 1:
        raise ValueError(f"expected one data_dir line in the template, found {count}")
    return text


def _run(cmd: Sequence[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m showcase.launch", description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="where the stack keeps its data"
    )
    parser.add_argument("--down", action="store_true", help="stop the stack, keep the data")
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    LOCAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_CONFIG.write_text(local_config(TEMPLATE.read_text(), data_dir))

    deploy = ["uv", "run", "peyto-deploy", "-c", str(LOCAL_CONFIG.relative_to(REPO_ROOT))]
    try:
        if args.down:
            _run([*deploy, "compose", "--", *PROFILES, "down"])
            return 0
        _run([*deploy, "render"])
        _run([*deploy, "compose", "--", *PROFILES, "up", "-d", "--build"])
    except subprocess.CalledProcessError as exc:
        print(f"launch failed: {exc}", file=sys.stderr)
        return exc.returncode or 1
    print(f"stack is up; data in {data_dir / 'peyto'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
