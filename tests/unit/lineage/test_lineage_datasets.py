"""Dataset names per job kind, and the promotion event."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from peyto.lineage import DatasetRef, EventType
from peyto.lineage.datasets import Namespaces, job_datasets
from peyto.lineage.port import RunEvent
from peyto.lineage.promotion import promotion_event, promotion_hook
from peyto.specs.model import ForecastSpec

sys.path.insert(0, str(Path(__file__).parents[2] / "integration"))
from api_job_support import spec_content

NS = Namespaces()
PG = "postgres://postgres:5432"


@pytest.fixture
def spec() -> ForecastSpec:
    return ForecastSpec.model_validate(spec_content("entity_daily"))


def _datasets(kind: str, spec: ForecastSpec | None, **kw: object) -> tuple[list[str], list[str]]:
    args = {"purpose": "official", "model_version": None, **kw}
    ins, outs = job_datasets(NS, kind=kind, spec_name="entity_daily", spec=spec, **args)  # type: ignore[arg-type]
    return [f"{d.namespace}|{d.name}" for d in ins], [f"{d.namespace}|{d.name}" for d in outs]


def test_predict_reads_feature_views_and_the_model_and_writes_forecasts(
    spec: ForecastSpec,
) -> None:
    ins, outs = _datasets("predict", spec, model_version=7)
    assert ins == [
        "feast://forecasting|target_recent",
        "feast://forecasting|target_daily",
        "mlflow://mlflow:5000|models/entity_daily/versions/7",
    ]
    assert outs == [f"{PG}|forecast_app.forecast.forecasts"]


def test_adhoc_predict_writes_the_adhoc_table(spec: ForecastSpec) -> None:
    assert _datasets("predict", spec, purpose="adhoc")[1] == [
        f"{PG}|forecast_app.forecast.adhoc_forecasts"
    ]


def test_evaluate_reads_forecasts_and_actuals_and_writes_accuracy(spec: ForecastSpec) -> None:
    ins, outs = _datasets("evaluate", spec, model_version=3)
    assert f"{PG}|forecast_app.forecast.forecasts" in ins
    assert "feast://forecasting|labels_daily_v1" in ins
    assert outs == [f"{PG}|forecast_app.monitoring.accuracy"]


def test_materialize_writes_the_online_tables(spec: ForecastSpec) -> None:
    assert _datasets("materialize", spec)[1] == [
        f"{PG}|feast.online.target_recent",
        f"{PG}|feast.online.target_daily",
    ]
    assert _datasets("materialize", None)[1] == [f"{PG}|feast.online"]


def test_without_a_spec_only_platform_tables_remain() -> None:
    assert _datasets("predict", None) == ([], [f"{PG}|forecast_app.forecast.forecasts"])


def test_promotion_event_has_the_challenger_in_and_the_alias_out() -> None:
    event = promotion_event(
        "entity_daily", 3, 4, namespaces=NS, now=datetime(2026, 12, 8, tzinfo=UTC)
    )
    assert event.event_type is EventType.COMPLETE
    assert event.job_name == "entity_daily.promote"
    assert event.inputs == (
        DatasetRef("mlflow://mlflow:5000", "models/entity_daily/versions/4", "4"),
    )
    assert event.outputs == (
        DatasetRef("mlflow://mlflow:5000", "models/entity_daily/aliases/champion"),
    )
    assert event.manifest is not None
    assert (event.manifest.model_version, event.manifest.previous_version) == (4, 3)


def test_promotion_hook_emits_through_the_emitter() -> None:
    class Collect:
        failures = 0
        events: list[RunEvent]

        def __init__(self) -> None:
            self.events = []

        def emit(self, event: RunEvent) -> None:
            self.events.append(event)

        def flush(self, timeout: float = 5.0) -> None: ...

        def close(self) -> None: ...

    emitter = Collect()
    promotion_hook(emitter, NS)("entity_daily", None, 1)
    assert [e.job_name for e in emitter.events] == ["entity_daily.promote"]


def test_failed_deliveries_are_recorded_as_data_checks_on_the_sink() -> None:
    from peyto.lineage import EventType as Kind
    from peyto.monitor import InMemorySink
    from peyto.worker.lineage import CHECK_NAME, sink_failure_hook

    sink = InMemorySink()
    event = RunEvent(
        Kind.START, datetime(2026, 12, 8, tzinfo=UTC), "r", "entity_daily.evaluate", "evaluate"
    )
    sink_failure_hook(sink)(event, RuntimeError("down"))
    [check] = sink.data_checks
    assert (check["spec"], check["check"], check["value"]) == ("entity_daily", CHECK_NAME, 1.0)
    assert check["details"]["error"] == "RuntimeError: down"
