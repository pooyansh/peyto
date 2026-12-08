"""Emitted events validate against the pinned OpenLineage JSON schemas (vendored here)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from peyto.lineage import (
    DatasetRef,
    EventType,
    ForecastManifest,
    ParentRun,
    RunEvent,
)
from peyto.lineage.openlineage import serialize

SCHEMAS = Path(__file__).parent / "schemas"
RUN_ID = "0b0d9a4e-3d4f-4a52-9a3c-1f3f4f5a6b7c"
PARENT_ID = "9c8d7e6f-5a4b-4c3d-8e2f-1a0b9c8d7e6f"
EVENT_SCHEMA = "https://openlineage.io/spec/2-0-2/OpenLineage.json"
T = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _registry() -> Registry:
    registry: Registry = Registry()
    for path in SCHEMAS.glob("*.json"):
        doc = json.loads(path.read_text("utf-8"))
        registry = registry.with_resource(doc["$id"], Resource.from_contents(doc))
    return registry


def _validate(instance: Any, schema_url: str) -> None:
    validator = Draft202012Validator({"$ref": schema_url}, registry=_registry())
    errors = sorted(validator.iter_errors(instance), key=str)
    assert not errors, [e.message for e in errors]


def _event(kind: EventType = EventType.COMPLETE, **overrides: Any) -> RunEvent:
    base = RunEvent(
        event_type=kind,
        event_time=T,
        run_id=RUN_ID,
        job_name="entity_daily.train",
        job_type="train",
        nominal_time=T,
        parent=ParentRun(PARENT_ID, "entity_daily.backtest"),
        inputs=(DatasetRef("feast://forecasting", "target_daily"),),
        outputs=(DatasetRef("mlflow://mlflow:5000", "models/entity_daily/versions/7", "7"),),
        manifest=ForecastManifest(
            spec_name="entity_daily", spec_version=2, image_tag="img:1", attempt=1, seed=42
        ),
        model_selection="champion",
    )
    return RunEvent(**{**base.__dict__, **overrides})


@pytest.mark.parametrize(
    "event",
    [
        _event(EventType.START),
        _event(EventType.COMPLETE),
        _event(EventType.FAIL, error="boom"),
        _event(EventType.ABORT, error="deferred"),
        _event(nominal_time=None, parent=None, manifest=None, model_selection=None),
    ],
    ids=["start", "complete", "fail", "abort", "minimal"],
)
def test_event_validates_against_the_pinned_run_event_schema(event: RunEvent) -> None:
    doc = json.loads(serialize(event, "forecast-platform"))
    _validate(doc, f"{EVENT_SCHEMA}#/$defs/RunEvent")


def test_standard_facets_validate_against_their_own_schemas() -> None:
    doc = json.loads(serialize(_event(EventType.FAIL, error="boom"), "forecast-platform"))
    facets: list[dict[str, Any]] = [
        *doc["run"]["facets"].values(),
        *doc["job"]["facets"].values(),
        *(f for d in doc["inputs"] + doc["outputs"] for f in d["facets"].values()),
    ]
    standard = [f for f in facets if f["_schemaURL"].startswith("https://openlineage.io/spec/")]
    assert {f["_schemaURL"].split("#")[0].rsplit("/", 1)[1] for f in standard} == {
        "NominalTimeRunFacet.json",
        "ParentRunFacet.json",
        "ErrorMessageRunFacet.json",
        "JobTypeJobFacet.json",
        "DatasourceDatasetFacet.json",
        "DatasetVersionDatasetFacet.json",
    }
    for facet in standard:
        _validate(facet, facet["_schemaURL"])  # a client upgrade without re-vendoring fails here


def test_run_id_job_name_and_nominal_time_follow_the_design() -> None:
    doc = json.loads(serialize(_event(), "forecast-platform"))
    assert doc["run"]["runId"] == RUN_ID
    assert doc["job"] == {
        "namespace": "forecast-platform",
        "name": "entity_daily.train",
        "facets": doc["job"]["facets"],
    }
    assert doc["run"]["facets"]["nominalTime"]["nominalStartTime"] == T.isoformat()
    parent = doc["run"]["facets"]["parent"]
    assert parent["run"]["runId"] == PARENT_ID
    assert parent["job"] == {
        "namespace": "forecast-platform",
        "name": "entity_daily.backtest",
        "facets": {},
    }


def test_custom_facets_carry_the_manifest_and_the_model_selection() -> None:
    doc = json.loads(serialize(_event(), "forecast-platform"))["run"]["facets"]
    manifest = doc["forecastManifest"]
    assert (manifest["specName"], manifest["specVersion"], manifest["attempt"]) == (
        "entity_daily",
        2,
        1,
    )
    assert "plugin" not in manifest or manifest["plugin"] is None
    assert doc["modelSelection"]["selection"] == "champion"


def test_failure_carries_the_error_message_facet() -> None:
    doc = json.loads(serialize(_event(EventType.FAIL, error="boom"), "forecast-platform"))
    assert doc["run"]["facets"]["errorMessage"]["message"] == "boom"
    assert doc["eventType"] == "FAIL"
