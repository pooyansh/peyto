"""Mapping of platform run events onto the pinned OpenLineage client's event model.

This is the only module (with the emitters) that imports ``openlineage``; it needs the
``lineage`` extra. Standard facets use the client's generated classes, so names and schema URLs
follow the pinned release. The custom facets ``forecastManifest`` and ``modelSelection`` are
declared here.
"""

from __future__ import annotations

from importlib import metadata
from typing import ClassVar

import attr
from openlineage.client import event_v2 as ol
from openlineage.client.generated.base import RunFacet
from openlineage.client.generated.dataset_version_dataset import DatasetVersionDatasetFacet
from openlineage.client.generated.datasource_dataset import DatasourceDatasetFacet
from openlineage.client.generated.error_message_run import ErrorMessageRunFacet
from openlineage.client.generated.job_type_job import JobTypeJobFacet
from openlineage.client.generated.nominal_time_run import NominalTimeRunFacet
from openlineage.client.generated.parent_run import Job as ParentJob
from openlineage.client.generated.parent_run import ParentRunFacet
from openlineage.client.generated.parent_run import Run as ParentRunRef
from openlineage.client.serde import Serde

from peyto.lineage.port import DatasetRef, ForecastManifest, RunEvent

__all__ = [
    "PRODUCER",
    "ForecastManifestRunFacet",
    "ModelSelectionRunFacet",
    "serialize",
    "to_openlineage",
]

INTEGRATION = "peyto"
# Placeholder until the project has a public repository: facet schemas are not fetched.
_FACET_SCHEMA_BASE = "https://peyto.invalid/spec/facets/1-0-0"


def _version() -> str:
    try:
        return metadata.version("peyto")
    except metadata.PackageNotFoundError:
        return "0"


PRODUCER = f"https://peyto.invalid/producer/{_version()}"


@attr.define
class ForecastManifestRunFacet(RunFacet):
    """Spec, plugin, image and model version behind a run (custom ``forecastManifest`` facet)."""

    specName: str | None = attr.field(default=None)
    specVersion: int | None = attr.field(default=None)
    specHash: str | None = attr.field(default=None)
    plugin: str | None = attr.field(default=None)
    pluginVersion: str | None = attr.field(default=None)
    imageTag: str | None = attr.field(default=None)
    feastRepoSha: str | None = attr.field(default=None)
    modelVersion: int | None = attr.field(default=None)
    seed: int | None = attr.field(default=None)
    attempt: int | None = attr.field(default=None)
    previousVersion: int | None = attr.field(default=None)
    _additional_skip_redact: ClassVar[list[str]] = [
        "specName",
        "specVersion",
        "specHash",
        "plugin",
        "pluginVersion",
        "imageTag",
        "feastRepoSha",
        "modelVersion",
        "seed",
        "attempt",
        "previousVersion",
    ]

    @staticmethod
    def _get_schema() -> str:
        return f"{_FACET_SCHEMA_BASE}/ForecastManifestRunFacet.json#/$defs/ForecastManifestRunFacet"


@attr.define
class ModelSelectionRunFacet(RunFacet):
    """How the model version was chosen: ``champion``, ``explicit`` or ``rerun``."""

    selection: str = attr.field()
    _additional_skip_redact: ClassVar[list[str]] = ["selection"]

    @staticmethod
    def _get_schema() -> str:
        return f"{_FACET_SCHEMA_BASE}/ModelSelectionRunFacet.json#/$defs/ModelSelectionRunFacet"


def _manifest_facet(m: ForecastManifest) -> ForecastManifestRunFacet:
    return ForecastManifestRunFacet(
        producer=PRODUCER,
        specName=m.spec_name,
        specVersion=m.spec_version,
        specHash=m.spec_hash,
        plugin=m.plugin,
        pluginVersion=m.plugin_version,
        imageTag=m.image_tag,
        feastRepoSha=m.feast_repo_sha,
        modelVersion=m.model_version,
        seed=m.seed,
        attempt=m.attempt,
        previousVersion=m.previous_version,
    )


def _run_facets(event: RunEvent, namespace: str) -> dict[str, RunFacet]:
    facets: dict[str, RunFacet] = {}
    if event.nominal_time is not None:
        facets["nominalTime"] = NominalTimeRunFacet(nominalStartTime=event.nominal_time.isoformat())
    if event.parent is not None:
        facets["parent"] = ParentRunFacet(
            run=ParentRunRef(runId=event.parent.run_id),
            job=ParentJob(namespace=namespace, name=event.parent.job_name),
        )
    if event.manifest is not None:
        facets["forecastManifest"] = _manifest_facet(event.manifest)
    if event.model_selection is not None:
        facets["modelSelection"] = ModelSelectionRunFacet(
            producer=PRODUCER, selection=event.model_selection
        )
    if event.error is not None:
        facets["errorMessage"] = ErrorMessageRunFacet(
            message=event.error, programmingLanguage="python"
        )
    return facets


def _dataset_facets(ref: DatasetRef) -> dict[str, object]:
    facets: dict[str, object] = {
        "dataSource": DatasourceDatasetFacet(name=ref.namespace, uri=ref.namespace)
    }
    if ref.version is not None:
        facets["version"] = DatasetVersionDatasetFacet(datasetVersion=ref.version)
    return facets


def _inputs(refs: tuple[DatasetRef, ...]) -> list[ol.InputDataset]:
    return [
        ol.InputDataset(namespace=r.namespace, name=r.name, facets=_dataset_facets(r))  # type: ignore[arg-type]
        for r in refs
    ]


def _outputs(refs: tuple[DatasetRef, ...]) -> list[ol.OutputDataset]:
    return [
        ol.OutputDataset(namespace=r.namespace, name=r.name, facets=_dataset_facets(r))  # type: ignore[arg-type]
        for r in refs
    ]


def to_openlineage(event: RunEvent, namespace: str) -> ol.RunEvent:
    """The client's run event for ``event`` under job namespace ``namespace``."""
    return ol.RunEvent(
        eventType=ol.RunState(event.event_type.value),
        eventTime=event.event_time.isoformat(),
        run=ol.Run(runId=event.run_id, facets=_run_facets(event, namespace)),
        job=ol.Job(
            namespace=namespace,
            name=event.job_name,
            facets={
                "jobType": JobTypeJobFacet(
                    processingType="BATCH", integration=INTEGRATION, jobType=event.job_type
                )
            },
        ),
        inputs=_inputs(event.inputs),
        outputs=_outputs(event.outputs),
        producer=PRODUCER,
    )


def serialize(event: RunEvent, namespace: str) -> str:
    """The OpenLineage JSON of ``event`` (one line)."""
    return str(Serde.to_json(to_openlineage(event, namespace)))
