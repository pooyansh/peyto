"""A replaceable scheduler: fires chains through the public API and nothing else (SCH-1..4).

``plan`` decides what is due (pure), ``client`` talks to the API, ``state`` remembers the last
fired instants as an optimisation, ``tick`` and ``cli`` run the loop. Plain cron or Prefect can
replace all of it: they only need ``GET /v1/schedules`` and ``POST /v1/chains``.
"""

from peyto.scheduler.client import ApiClient, ApiError, ApiRejected, ApiUnavailable, ChainCreated
from peyto.scheduler.plan import Fire, Schedule, due_fires
from peyto.scheduler.state import FireState

__all__ = [
    "ApiClient",
    "ApiError",
    "ApiRejected",
    "ApiUnavailable",
    "ChainCreated",
    "Fire",
    "FireState",
    "Schedule",
    "due_fires",
]
