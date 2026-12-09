"""The scheduler's last-fired file: an optimisation, never a source of truth.

The file is a flat list of ``[spec, rule, instant]``; the earlier nested ``{spec: {rule:
instant}}`` form is still read.

Losing or corrupting it only costs repeated ``POST /v1/chains`` calls inside the catch-up
window; the API's idempotency keys collapse them. So reads never raise (a bad file is an
empty state) and a failed write is logged and ignored.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from peyto.scheduler.plan import RuleKey
from peyto.timegrid import to_utc

__all__ = ["FireState"]

log = logging.getLogger(__name__)


class FireState:
    """Last fired instant per (spec, rule), kept in memory and mirrored to a JSON file.

    Args:
        path: The JSON file, or ``None`` to keep the state in memory only.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._fired: dict[RuleKey, datetime] = self._load()

    @property
    def last_fired(self) -> Mapping[RuleKey, datetime]:
        """The last fired instant of every rule seen so far."""
        return dict(self._fired)

    def advance(self, key: RuleKey, instant: datetime) -> None:
        """Record ``instant`` for ``key``; never moves a rule backwards."""
        instant = to_utc(instant)
        current = self._fired.get(key)
        if current is None or instant > current:
            self._fired[key] = instant

    def save(self) -> None:
        """Write the file atomically; a failure is logged, not raised."""
        if self._path is None:
            return
        body = [[spec, rule, at.isoformat()] for (spec, rule), at in sorted(self._fired.items())]
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".scheduler-state-")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(body, handle, indent=1, sort_keys=True)
            Path(tmp).replace(self._path)
        except OSError:
            log.exception("could not write the scheduler state file %s", self._path)

    def _load(self) -> dict[RuleKey, datetime]:
        if self._path is None or not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):  # the earlier nested {spec: {rule: instant}} format
                raw = [
                    [spec, rule, at] for spec, rules in raw.items() for rule, at in rules.items()
                ]
            return {(spec, rule): to_utc(datetime.fromisoformat(at)) for spec, rule, at in raw}
        except (OSError, ValueError, AttributeError, TypeError):
            log.warning("ignoring unreadable scheduler state file %s", self._path)
            return {}
