"""The notebook SDK reads through the Feast feature source."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from feast import FeatureStore
from testcontainers.community.postgres import PostgresContainer

from peyto.experiment import backtest_local, build_inputs, entity_frame
from peyto.features.feast import FeastFeatureSource
from peyto.specs.model import ForecastSpec

DATASET = "target_values"
DAY = timedelta(days=1)
T0 = datetime(2026, 3, 1, tzinfo=UTC)
KNOWN = datetime(2026, 1, 1, tzinfo=UTC)
N_DAYS = 20
SERIES = ("a", "b")
STEPS = 2


def _spec() -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "nbf", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": DATASET, "column": "y"},
                "features": {
                    "feast_project": "peyto",
                    "feature_service": "fs",
                    "history_window": 30,
                    "history": {"feature_view": DATASET, "column": "y"},
                },
            },
            "time": {
                "timezone": "UTC",
                "grid": {"kind": "fixed", "every": "1d"},
                "data_lag": "6h",
                "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
            },
            "model": {
                "plugin": "seasonal_naive",
                "plugin_version": ">=0.1,<1",
                "params": {"season_length": 1},
            },
            "horizon": {"steps": STEPS, "gap": 0},
            "backtest": {"strategy": "expanding", "n_origins": 2, "step": 1, "metrics": ["wape"]},
            "monitoring": {"actuals": {"feature_service": "l"}},
        }
    )


@pytest.fixture
def source(
    feast_store: FeatureStore,
    postgres_container: PostgresContainer,
    features_db: str,
    features_conns: dict[str, psycopg.Connection[Any]],
) -> FeastFeatureSource:
    features_conns["super"].execute("TRUNCATE features.target_values")
    for sid in SERIES:
        for i in range(N_DAYS):
            features_conns["loader"].execute(
                "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
                " VALUES (%s, %s, %s, %s)",
                (sid, (T0 + i * DAY).isoformat(), float(i), KNOWN),
            )

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=postgres_container.get_container_host_ip(),
            port=int(postgres_container.get_exposed_port(5432)),
            user="feature_reader",
            dbname=features_db,
            autocommit=True,
        )

    return FeastFeatureSource(feast_store, connect)


def test_notebook_reads_and_backtests_through_feast(source: FeastFeatureSource) -> None:
    origin = T0 + (N_DAYS - 5) * DAY
    inputs = build_inputs(_spec(), origin, source=source)
    assert sorted(set(inputs.history["series_id"].to_pylist())) == list(SERIES)
    assert inputs.history.num_rows == len(SERIES) * (N_DAYS - 4)
    frame = entity_frame(_spec(), [origin], source=source)
    assert len(frame) == len(SERIES) * STEPS
    out = backtest_local(_spec(), source=source, as_of=T0 + 30 * DAY)
    assert list(out.by_h["h"]) == [1, 2]
