"""Lineage for alias moves: the ``on_promoted`` hook of :mod:`peyto.promotion.service`."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from peyto.lineage.datasets import Namespaces, alias_dataset, model_dataset
from peyto.lineage.port import EventType, ForecastManifest, LineageEmitter, RunEvent

__all__ = ["promotion_event", "promotion_hook"]

log = logging.getLogger(__name__)
PROMOTE_KIND = "promote"


def promotion_event(
    spec: str,
    from_version: int | None,
    to_version: int,
    *,
    namespaces: Namespaces,
    now: datetime | None = None,
) -> RunEvent:
    """The ``{spec}.promote`` COMPLETE event: the new champion version in, the alias out.

    A promotion has no ``core.runs`` row, so its run id is a fresh UUID. Rollbacks look the
    same: the version the alias moves to is the input.
    """
    return RunEvent(
        event_type=EventType.COMPLETE,
        event_time=now or datetime.now(UTC),
        run_id=str(uuid.uuid4()),
        job_name=f"{spec}.{PROMOTE_KIND}",
        job_type=PROMOTE_KIND,
        inputs=(model_dataset(namespaces, spec, to_version),),
        outputs=(alias_dataset(namespaces, spec),),
        manifest=ForecastManifest(
            spec_name=spec, model_version=to_version, previous_version=from_version
        ),
    )


def promotion_hook(
    emitter: LineageEmitter, namespaces: Namespaces | None = None
) -> Callable[[str, int | None, int], None]:
    """An ``on_promoted`` callback that emits the promotion event through ``emitter``."""
    ns = namespaces or Namespaces.from_env()

    def on_promoted(name: str, from_version: int | None, to_version: int) -> None:
        emitter.emit(promotion_event(name, from_version, to_version, namespaces=ns))

    return on_promoted
