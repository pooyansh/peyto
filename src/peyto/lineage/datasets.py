"""Dataset names for lineage events, following the OpenLineage naming conventions.

Postgres tables are ``database.schema.table`` in namespace ``postgres://host:port``; Feast
feature views live in ``feast://<project>``; model versions in ``mlflow://host:port`` as
``models/<spec>/versions/<n>``. Workers name the feature views themselves (from the spec), so
lineage looks the same whichever Feast version is pinned.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from peyto.lineage.port import DatasetRef
from peyto.specs.model import ForecastSpec

__all__ = [
    "CHAMPION_ALIAS",
    "DEFAULT_MLFLOW_NAMESPACE",
    "DEFAULT_POSTGRES_NAMESPACE",
    "Namespaces",
    "alias_dataset",
    "job_datasets",
    "model_dataset",
]

DEFAULT_POSTGRES_NAMESPACE = "postgres://postgres:5432"
DEFAULT_MLFLOW_NAMESPACE = "mlflow://mlflow:5000"
POSTGRES_NS_ENV = "PEYTO_LINEAGE_POSTGRES_NAMESPACE"
MLFLOW_NS_ENV = "PEYTO_LINEAGE_MLFLOW_NAMESPACE"
APP_DATABASE = "forecast_app"
FEAST_DATABASE_PREFIX = "feast"
CHAMPION_ALIAS = "champion"
_OFFICIAL = "official"


@dataclass(frozen=True)
class Namespaces:
    """Where the platform's Postgres and MLflow live, as lineage namespaces."""

    postgres: str = DEFAULT_POSTGRES_NAMESPACE
    mlflow: str = DEFAULT_MLFLOW_NAMESPACE

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Namespaces:
        """Read ``PEYTO_LINEAGE_POSTGRES_NAMESPACE`` and ``PEYTO_LINEAGE_MLFLOW_NAMESPACE``."""
        source = os.environ if env is None else env
        return cls(
            postgres=source.get(POSTGRES_NS_ENV) or DEFAULT_POSTGRES_NAMESPACE,
            mlflow=source.get(MLFLOW_NS_ENV) or DEFAULT_MLFLOW_NAMESPACE,
        )

    def table(self, schema: str, table: str) -> DatasetRef:
        """A table of the platform database."""
        return DatasetRef(self.postgres, f"{APP_DATABASE}.{schema}.{table}")


def model_dataset(ns: Namespaces, spec: str, version: int) -> DatasetRef:
    """One registered model version."""
    return DatasetRef(ns.mlflow, f"models/{spec}/versions/{version}", str(version))


def alias_dataset(ns: Namespaces, spec: str, alias: str = CHAMPION_ALIAS) -> DatasetRef:
    """A model alias (the champion pointer a promotion moves)."""
    return DatasetRef(ns.mlflow, f"models/{spec}/aliases/{alias}")


def _feature_views(spec: ForecastSpec) -> list[str]:
    features = spec.data.features
    views = [features.history.feature_view, spec.data.target.feature_view]
    if features.events is not None:
        views.append(features.events.feature_view)
    return list(dict.fromkeys(views))


def _feast_namespace(spec: ForecastSpec) -> str:
    return f"feast://{spec.data.features.feast_project}"


def _feast_inputs(spec: ForecastSpec | None) -> tuple[DatasetRef, ...]:
    if spec is None:
        return ()
    namespace = _feast_namespace(spec)
    return tuple(DatasetRef(namespace, view) for view in _feature_views(spec))


def _online_outputs(ns: Namespaces, spec: ForecastSpec | None) -> tuple[DatasetRef, ...]:
    if spec is None:
        return (DatasetRef(ns.postgres, f"{FEAST_DATABASE_PREFIX}.online"),)
    return tuple(
        DatasetRef(ns.postgres, f"{FEAST_DATABASE_PREFIX}.online.{view}")
        for view in _feature_views(spec)
    )


def _model_inputs(
    ns: Namespaces, spec_name: str | None, version: int | None
) -> tuple[DatasetRef, ...]:
    if spec_name is None or version is None:
        return ()
    return (model_dataset(ns, spec_name, version),)


def job_datasets(
    ns: Namespaces,
    *,
    kind: str,
    spec_name: str | None,
    spec: ForecastSpec | None,
    purpose: str,
    model_version: int | None,
) -> tuple[tuple[DatasetRef, ...], tuple[DatasetRef, ...]]:
    """The datasets a job of ``kind`` reads and writes, as far as they are known up front.

    ``train`` outputs its new model version only once it exists (see
    :func:`peyto.worker.lineage.end_event`); ``spec`` may be None when the spec could not
    be loaded, in which case the feature views are left out.

    Returns:
        ``(inputs, outputs)``.
    """
    feast = _feast_inputs(spec)
    model = _model_inputs(ns, spec_name, model_version)
    if kind == "predict":
        table = "forecasts" if purpose == _OFFICIAL else "adhoc_forecasts"
        return feast + model, (ns.table("forecast", table),)
    if kind == "backtest":
        return feast, (ns.table("forecast", "backtests"),)
    if kind == "evaluate":
        actuals: tuple[DatasetRef, ...] = ()
        if spec is not None:
            actuals = (DatasetRef(_feast_namespace(spec), spec.monitoring.actuals.feature_service),)
        return (ns.table("forecast", "forecasts"), *actuals, *model), (
            ns.table("monitoring", "accuracy"),
        )
    if kind == "materialize":
        return feast, _online_outputs(ns, spec)
    return feast, ()
