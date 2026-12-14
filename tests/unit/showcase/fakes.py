"""In-memory stand-ins for the API and the host operations of a showcase run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from showcase.results import HorizonRow, ImageRecord

__all__ = ["FakeApi", "FakeOps"]

GATE_REFUSAL = "skill_vs_snaive -0.02 is below the minimum 0.0"


class FakeApi:
    """The API routes the driver calls, with a configurable gate."""

    def __init__(self, refuse: frozenset[str] = frozenset()) -> None:
        self.refuse = refuse  # plugin:engine labels whose promotion the gate refuses
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.specs: list[dict[str, Any]] = []
        self.jobs: dict[str, dict[str, Any]] = {}
        self.versions: list[int] = []
        self.version_spec: dict[int, int] = {}
        self.champion: int | None = None
        self.promotions: list[dict[str, Any]] = []
        self.job_state: dict[str, str] = {}  # job id -> state (default SUCCEEDED)
        self.job_state: dict[str, str] = {}  # job id -> state (default SUCCEEDED)

    def wait_jobs(self, key: str, job_ids: list[str], timeout: float, what: str) -> None:
        """Every job is already done."""
        assert all(j in self.jobs for j in job_ids)

    def call(self, method: str, path: str, key: str, ok: tuple[int, ...], **kw: Any) -> Any:
        """Dispatch on method and path."""
        self.calls.append((method, path, kw))
        body = kw.get("json", {})
        if method == "GET" and path.startswith("/v1/jobs/"):
            return {"state": self.job_state.get(path.rsplit("/", 1)[1], "SUCCEEDED")}
        if method == "GET" and path.startswith("/v1/jobs/"):
            return {"state": self.job_state.get(path.rsplit("/", 1)[1], "SUCCEEDED")}
        if (method, path) == ("POST", "/v1/specs"):
            return self._register(body)
        if (method, path) == ("POST", "/v1/runs"):
            return self._submit(body)
        if path.endswith("/versions") and method == "GET":
            return [{"number": n} for n in self.versions]
        if path.endswith("/gate"):
            return {
                "passed": False,
                "reasons": [],
                "checks": [{"name": "backtest_exists", "status": "passed", "reason": ""}],
            }
        if method == "PUT" and path.endswith("/aliases/champion"):
            return self._promote(body)
        if path.endswith("/promotions"):
            return {"items": list(reversed(self.promotions)), "total": len(self.promotions)}
        if path.endswith("/metrics"):
            return {"metrics": {"wape": 0.8, "mae": 1.1, "skill_vs_snaive": 0.05, "n_cells": 5600},
                    "champion_metrics": None, "origins": []}  # fmt: skip
        if path == "/v1/forecasts":
            return {"model_version": self.champion, "n_rows": 5600}
        raise AssertionError(f"unexpected call {method} {path}")

    def _register(self, doc: dict[str, Any]) -> dict[str, Any]:
        self.specs.append(doc)
        return {"version": len(self.specs)}

    def _submit(self, body: dict[str, Any]) -> dict[str, Any]:
        job_id = f"00000000-0000-0000-0000-{len(self.jobs):012d}"
        self.jobs[job_id] = body
        if body["kind"] == "train":
            self.versions.append(len(self.versions) + 1)
            self.version_spec[self.versions[-1]] = body["version"]
        return {"job_id": job_id}

    def _promote(self, body: dict[str, Any]) -> dict[str, Any]:
        spec = self.specs[self.version_spec[body["version"]] - 1]
        label = f"{spec['model']['plugin']}:{spec['model']['params'].get('engine', '')}"
        if label in self.refuse:
            return {"detail": "gate failed", "reasons": [GATE_REFUSAL]}
        previous = self.champion
        self.champion = body["version"]
        self.promotions.append(
            {"kind": "promote", "from_version": previous, "to_version": body["version"],
             "actor": "approver", "reason": body["reason"], "state": "DONE",
             "created_at": "2016-01-01T00:00:00Z"}
        )  # fmt: skip
        return {"champion": body["version"], "previous": previous}


class FakeOps:
    """Host operations that only record what they were asked to do."""

    def __init__(self) -> None:
        self.loaded: list[tuple[Path, str]] = []
        self.built = 0

    def load_observations(self, parquet: Path, loaded_at: str) -> None:
        """Record the load."""
        self.loaded.append((parquet, loaded_at))

    def build_images(self, admin_key: str) -> list[ImageRecord]:
        """Record the build."""
        self.built += 1
        return [
            ImageRecord(
                plugin="mlf_gbm",
                ref="localhost:5050/peyto/models/mlf_gbm@sha256:ab",
                size_bytes=900 * 1024 * 1024,
                build_seconds=240.0,
            )
        ]

    def run_id(self, job_id: str) -> str:
        """A run id derived from the job."""
        return f"run-{job_id[-4:]}"

    def backtest_by_h(self, job_id: str) -> list[HorizonRow]:
        """Two horizons of accuracy."""
        return [
            HorizonRow(h=1, n_cells=200, wape=0.7, mae=1.0),
            HorizonRow(h=2, n_cells=200, wape=0.9, mae=1.2),
        ]
