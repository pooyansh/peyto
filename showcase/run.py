"""Drive the M5 showcase through a running peyto stack, over the public API.

    uv run python -m showcase.run m5 [--engines lightgbm,catboost] [--project NAME]

Bring the stack up first (see ``showcase/README.md``), with the ``registry`` and ``serve``
profiles and ``showcase/deploy.showcase.yaml``. The steps, each recorded in
``showcase/out/m5/results.json`` and skipped when already done:

1. load ``showcase/out/m5.parquet`` into the feature store (``peyto-load`` in the api container);
2. register ``m5_ca1_units`` with ``seasonal_naive``, backtest, train and promote it (the first
   champion, with approval);
3. build the base image and the ``mlf_gbm`` image into the local registry;
4. per engine: a new spec version (``mlf_gbm`` on that engine, compute profile ``big``), backtest,
   train, then ask for promotion and record the gate's verdict and reasons;
5. backfill official forecasts at four origins in 2016 with the final champion.

The helpers for keys and the API client come from ``scripts/compose_smoke.py``.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import yaml

from scripts.compose_smoke import Api, SmokeError, create_key
from showcase.data.common import local_midnight_utc
from showcase.ops import DockerOps, Ops, OpsError
from showcase.results import (
    BackfillRecord,
    ModelRecord,
    Results,
    load_results,
    save_results,
)

__all__ = ["Client", "Session", "backfill_origins", "engine_spec", "main", "run_m5"]

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = REPO_ROOT / "showcase" / "specs" / "m5_ca1_units.yaml"
OUT_DIR = REPO_ROOT / "showcase" / "out" / "m5"
OBSERVATIONS = REPO_ROOT / "showcase" / "out" / "m5.parquet"
TZ = "America/Los_Angeles"
LAST_DAY = date(2016, 5, 22)  # the last day with sales
HORIZON = 28
BACKFILL_ORIGINS = 4
BACKFILL_STEP = 7
GBM_PLUGIN = "mlf_gbm"
PLUGIN_VERSION = ">=0.1,<1"
BIG = "big"
ENGINES = ("lightgbm", "catboost")
BENCHMARK = "seasonal_naive"
DEFAULT_TIMEOUT = 3600.0


class Client(Protocol):
    """The part of ``compose_smoke.Api`` the driver uses."""

    def call(self, method: str, path: str, key: str, ok: tuple[int, ...], **kw: Any) -> Any:
        """One authenticated request."""
        ...

    def wait_jobs(self, key: str, job_ids: list[str], timeout: float, what: str) -> None:
        """Wait until every job SUCCEEDED."""
        ...


@dataclass
class Session:
    """What the steps share: the API, the host operations, keys and the record."""

    api: Client
    ops: Ops
    keys: dict[str, str]
    results: Results
    results_path: Path
    spec_name: str
    base_spec: dict[str, Any]
    timeout: float = DEFAULT_TIMEOUT
    observations: Path = OBSERVATIONS
    clock: Any = field(default=time.monotonic)

    def save(self) -> None:
        """Persist the record (called after every step)."""
        save_results(self.results, self.results_path)

    def say(self, text: str) -> None:
        """Progress line."""
        print(text, flush=True)


def backfill_origins(
    last_day: date = LAST_DAY,
    n: int = BACKFILL_ORIGINS,
    step: int = BACKFILL_STEP,
    horizon: int = HORIZON,
) -> list[datetime]:
    """Period starts (UTC) of ``n`` origins ``step`` days apart whose targets are all known.

    The newest origin is ``horizon`` days before ``last_day``, so every forecast can be scored.
    """
    newest = last_day - timedelta(days=horizon)
    days = [newest - timedelta(days=step * k) for k in reversed(range(n))]
    return [local_midnight_utc(d, TZ) for d in days]


def engine_spec(base: dict[str, Any], engine: str) -> dict[str, Any]:
    """``base`` with the model block replaced by ``mlf_gbm`` on ``engine`` (compute ``big``)."""
    doc = copy.deepcopy(base)
    doc["model"] = {
        **base["model"],
        "plugin": GBM_PLUGIN,
        "plugin_version": PLUGIN_VERSION,
        "params": {"engine": engine, "clip_min": 0.0},
        "compute": BIG,
    }
    return doc


def _step(session: Session, name: str) -> bool:
    """True when step ``name`` still has to run."""
    if name in session.results.done:
        session.say(f"[skip] {name}: done in {session.results.done[name]:.0f}s")
        return False
    return True


def _finish(session: Session, name: str, started: float) -> None:
    session.results.done[name] = session.clock() - started
    session.save()


_DEAD_STATES = ("FAILED", "CANCELLED", "DEAD")


def _record(session: Session, label: str, plugin: str, params: dict[str, Any]) -> ModelRecord:
    found = session.results.model(label)
    if found is not None:
        return found
    created = ModelRecord(label=label, plugin=plugin, params=params)
    session.results.models.append(created)
    return created


def _job(session: Session, kind: str, key: str, version: int, origin: datetime) -> str:
    body = {
        "spec": session.spec_name,
        "version": version,
        "kind": kind,
        "origin": origin.isoformat(),
    }
    job = session.api.call("POST", "/v1/runs", key, (202,), json=body)
    return str(job["job_id"])


def _usable_job(session: Session, key: str, job_id: str | None) -> str | None:
    """``job_id`` unless the API reports it FAILED, CANCELLED or DEAD (then ``None``: resubmit)."""
    if job_id is None:
        return None
    job = session.api.call("GET", f"/v1/jobs/{job_id}", key, (200,))
    if job["state"] in _DEAD_STATES:
        session.say(f"job {job_id} is {job['state']}: submitting a new one")
        return None
    return job_id


def evaluate_model(session: Session, record: ModelRecord, doc: dict[str, Any]) -> None:
    """Register ``doc`` as a spec version, backtest it, train it and fill ``record``."""
    modeler = session.keys["modeler"]
    last = local_midnight_utc(LAST_DAY, TZ)
    if record.spec_version is None:
        registered = session.api.call("POST", "/v1/specs", modeler, (200, 201), json=doc)
        record.spec_version = int(registered["version"])
        session.save()
        session.say(f"{record.label}: spec {session.spec_name} v{record.spec_version}")
    assert record.spec_version is not None
    if record.backtest_seconds is None:
        record.backtest_job = _usable_job(session, modeler, record.backtest_job)
    if record.backtest_job is None:
        record.backtest_job = _job(session, "backtest", modeler, record.spec_version, last)
        session.save()
    if record.backtest_seconds is None:
        started = session.clock()
        session.api.wait_jobs(modeler, [record.backtest_job], session.timeout, f"{record.label}")
        record.backtest_seconds = session.clock() - started
        _collect_backtest(session, record)
        session.save()
    if record.train_seconds is None:
        record.train_job = _usable_job(session, modeler, record.train_job)
    if record.train_job is None:
        record.train_job = _job(session, "train", modeler, record.spec_version, last)
        session.save()
    if record.train_seconds is None:
        started = session.clock()
        session.api.wait_jobs(modeler, [record.train_job], session.timeout, f"{record.label} train")
        record.train_seconds = session.clock() - started
        record.model_version = _newest_version(session)
        session.save()
    session.say(f"{record.label}: backtest {record.metrics}, model v{record.model_version}")


def _collect_backtest(session: Session, record: ModelRecord) -> None:
    assert record.backtest_job is not None
    job = session.api.call("GET", f"/v1/jobs/{record.backtest_job}", session.keys["viewer"], (200,))
    if not job.get("run_id"):
        raise RuntimeError(f"backtest job {record.backtest_job} has no run id yet")
    record.backtest_run = str(job["run_id"])
    body = session.api.call(
        "GET", f"/v1/runs/{record.backtest_run}/metrics", session.keys["viewer"], (200,)
    )
    record.metrics = {k: float(v) for k, v in body["metrics"].items()}
    champion = body.get("champion_metrics")
    record.champion_metrics = (
        None if champion is None else {k: float(v) for k, v in champion.items()}
    )
    record.by_h = session.ops.backtest_by_h(record.backtest_job, record.backtest_run)


def _newest_version(session: Session) -> int:
    versions = session.api.call(
        "GET", f"/v1/models/{session.spec_name}/versions", session.keys["viewer"], (200,)
    )
    return max(int(v["number"]) for v in versions)


def request_promotion(session: Session, record: ModelRecord, reason: str) -> None:
    """Dry-run the gate, then ask for the champion alias as the approver; record the verdict."""
    assert record.model_version is not None
    name, version = session.spec_name, record.model_version
    record.gate = session.api.call(
        "GET", f"/v1/models/{name}/versions/{version}/gate", session.keys["viewer"], (200,)
    )
    outcome = session.api.call(
        "PUT",
        f"/v1/models/{name}/aliases/champion",
        session.keys["approver"],
        (200, 409),
        json={"version": version, "reason": reason},
    )
    if "champion" in outcome:
        record.verdict, record.reasons = "promoted", []
    else:
        record.verdict = "refused"
        record.reasons = [str(r) for r in outcome.get("reasons", [])] or [
            str(outcome.get("detail"))
        ]
    session.save()
    session.say(f"{record.label}: {record.verdict} {record.reasons}")


def champion_record(session: Session) -> ModelRecord | None:
    """The model that is champion now: the last one whose promotion this run recorded.

    Also stores the audit trail (``GET /v1/models/{name}/promotions``) in the results.
    """
    page = session.api.call(
        "GET", f"/v1/models/{session.spec_name}/promotions", session.keys["viewer"], (200,)
    )
    session.results.promotions = list(page["items"])
    promoted = [m for m in session.results.models if m.verdict == "promoted"]
    return promoted[-1] if promoted else None


def backfill(session: Session, champion: ModelRecord) -> None:
    """One official predict per origin with the champion; read back what was published."""
    admin = session.keys["admin"]
    for origin in backfill_origins():
        if any(b.origin == origin for b in session.results.backfills):
            continue
        started = session.clock()
        body = {
            "spec": session.spec_name,
            "version": champion.spec_version,
            "kind": "predict",
            "origin": origin.isoformat(),
            "purpose": "official",
        }
        job = str(session.api.call("POST", "/v1/runs", admin, (202,), json=body)["job_id"])
        session.api.wait_jobs(admin, [job], session.timeout, f"backfill {origin:%Y-%m-%d}")
        page = session.api.call(
            "GET", "/v1/forecasts", session.keys["viewer"], (200,),
            params={"spec": session.spec_name, "origin": origin.isoformat(), "limit": 1},
        )  # fmt: skip
        served = page["model_version"]
        if served != champion.model_version:
            print(
                f"warning: backfill {origin:%Y-%m-%d} was served by v{served}, not the champion "
                f"v{champion.model_version} (an earlier official job may have been replayed)",
                file=sys.stderr,
            )
            session.results.warnings.append(
                f"backfill {origin:%Y-%m-%d}: served by v{served}, champion is "
                f"v{champion.model_version}"
            )
        session.results.backfills.append(
            BackfillRecord(
                origin=origin,
                job=job,
                model_version=page["model_version"],
                n_rows=page["n_rows"],
                seconds=session.clock() - started,
            )
        )
        session.save()
        session.say(
            f"backfill {origin:%Y-%m-%d}: {page['n_rows']} rows by v{page['model_version']}"
        )


def run_m5(session: Session, engines: Sequence[str]) -> Results:
    """Run every step that is not recorded as done; returns the record."""
    if _step(session, "load"):
        started = session.clock()
        loaded_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        session.ops.load_observations(session.observations, loaded_at)
        _finish(session, "load", started)
    if _step(session, "benchmark"):
        started = session.clock()
        bench = _record(session, BENCHMARK, BENCHMARK, session.base_spec["model"]["params"])
        evaluate_model(session, bench, session.base_spec)
        request_promotion(session, bench, "first champion: the seasonal naive benchmark")
        _finish(session, "benchmark", started)
    if _step(session, "images"):
        started = session.clock()
        session.results.images = session.ops.build_images(session.keys["admin"])
        _finish(session, "images", started)
    for engine in engines:
        step = f"engine:{engine}"
        if not _step(session, step):
            continue
        started = session.clock()
        doc = engine_spec(session.base_spec, engine)
        record = _record(session, f"{GBM_PLUGIN}/{engine}", GBM_PLUGIN, doc["model"]["params"])
        evaluate_model(session, record, doc)
        request_promotion(session, record, f"showcase: {GBM_PLUGIN} on {engine}")
        _finish(session, step, started)
    champion = champion_record(session)
    if champion is None:
        session.say("no champion: nothing to backfill")
    elif _step(session, "backfill"):
        started = session.clock()
        backfill(session, champion)
        _finish(session, "backfill", started)
    session.save()
    return session.results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the showcase against a running stack.")
    parser.add_argument("dataset", choices=["m5"])
    parser.add_argument("--engines", default=",".join(ENGINES), help="comma separated")
    parser.add_argument(
        "--project", default=os.environ.get("PEYTO_SMOKE_PROJECT", "peyto"), help="compose project"
    )
    parser.add_argument(
        "--api-url", default=os.environ.get("PEYTO_SMOKE_API_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per job")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--fresh", action="store_true", help="ignore a previous results.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    args = _parser().parse_args(argv)
    engines = [e for e in args.engines.split(",") if e]
    unknown = [e for e in engines if e not in ENGINES]
    if unknown:
        print(f"unknown engine(s) {unknown}; choose from {list(ENGINES)}", file=sys.stderr)
        return 2
    base = yaml.safe_load(SPEC_FILE.read_text(encoding="utf-8"))
    results_path = args.out / "results.json"
    if args.fresh:
        results_path.unlink(missing_ok=True)
    tag = f"{int(time.time()):x}"
    try:
        keys = {
            role: create_key(args.project, f"showcase-{role}-{tag}", role)
            for role in ("admin", "modeler", "approver", "viewer")
        }
        session = Session(
            api=Api(args.api_url),
            ops=DockerOps(args.project, args.api_url, args.out),
            keys=keys,
            results=load_results(results_path, dataset="m5", spec=base["metadata"]["name"]),
            results_path=results_path,
            spec_name=base["metadata"]["name"],
            base_spec=base,
            timeout=args.timeout,
        )
        run_m5(session, engines)
    except (SmokeError, OpsError) as exc:
        print(f"showcase run stopped: {exc}", file=sys.stderr)
        return 1
    print(f"results: {results_path}\nnext: uv run python -m showcase.report m5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
