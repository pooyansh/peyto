"""Print a digest of the history ``peyto.experiment.build_inputs`` returns for a spec.

Run inside a container of the cloud overlay with this file on stdin and three arguments: the
spec as YAML or JSON text, the origin and the knowledge time (both ISO-8601 UTC)::

    docker compose run --rm --no-deps -T sdk-client SPEC ORIGIN AS_OF < cloud_history_probe.py

The feature source comes from the container's environment (``PEYTO_FEATURES_DSN`` for the
``feature_reader`` login in ``sdk-client``, Feast in ``worker-exp``), so the same script shows
what each reader sees. Prints one JSON line with the row count, the series, the last period and
a SHA-256 over every ``(series_id, ds, y)`` row. No credential is read or printed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from typing import Any

from peyto.config.secrets import resolve_or_exit
from peyto.experiment import build_inputs

__all__ = ["main"]

ARGUMENT_COUNT = 3


def _digest(rows: list[tuple[str, str, float]]) -> str:
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def main(argv: list[str]) -> int:
    """Build the inputs for ``argv`` (spec, origin, as_of) and print their digest."""
    if len(argv) != ARGUMENT_COUNT:
        print("usage: cloud_history_probe.py SPEC ORIGIN AS_OF", file=sys.stderr)
        return 2
    resolve_or_exit()
    spec, origin, as_of = argv
    inputs = build_inputs(spec, datetime.fromisoformat(origin), as_of=datetime.fromisoformat(as_of))
    table = inputs.history.sort_by([("series_id", "ascending"), ("ds", "ascending")])
    sids: list[Any] = table.column("series_id").to_pylist()
    stamps: list[Any] = table.column("ds").to_pylist()
    values: list[Any] = table.column("y").to_pylist()
    rows = [
        (str(sid), ds.isoformat(), float(y))
        for sid, ds, y in zip(sids, stamps, values, strict=True)
    ]
    summary = {
        "rows": len(rows),
        "series": sorted({r[0] for r in rows}),
        "last_ds": max((r[1] for r in rows), default=None),
        "sha256": _digest(rows),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
