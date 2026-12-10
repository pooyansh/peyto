"""scripts/compose_smoke: replicas are grouped by service and every replica must be healthy."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from compose_smoke import Report, check_containers, group_by_service, service_status


def _container(
    service: str, n: int, state: str = "running", health: str = "healthy"
) -> dict[str, Any]:
    return {
        "ID": f"{service}-{n}",
        "Name": f"p-{service}-{n}",
        "Service": service,
        "State": state,
        "Health": health,
        "ExitCode": 0,
    }


def _runner(containers: list[dict[str, Any]]) -> Any:
    def run(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        lines = "\n".join(json.dumps(c) for c in containers)
        return subprocess.CompletedProcess(args, 0, stdout=lines, stderr="")

    return run


def test_group_by_service_keeps_every_replica() -> None:
    grouped = group_by_service([_container("api", 1), _container("api", 2), _container("db", 1)])
    assert [c["ID"] for c in grouped["api"]] == ["api-1", "api-2"]
    assert len(grouped["db"]) == 1


def test_a_service_fails_when_one_replica_is_not_running() -> None:
    infos = [_container("api", 1), _container("api", 2, state="exited", health="")]
    ok, detail = service_status(infos, one_shot=False)
    assert not ok and "p-api-2" in detail and "p-api-1" not in detail


def test_a_service_fails_when_a_replica_is_unhealthy_even_if_it_comes_last() -> None:
    infos = [_container("api", 1), _container("api", 2, health="unhealthy")]
    assert service_status(infos, one_shot=False)[0] is False


def test_a_service_passes_when_every_replica_is_healthy() -> None:
    assert service_status([_container("api", n) for n in (1, 2)], one_shot=False)[0]


def test_one_shot_needs_a_clean_exit_in_every_container() -> None:
    done = _container("migrate", 1, state="exited", health="")
    failed = {**done, "ID": "migrate-2", "ExitCode": 1}
    assert service_status([done], one_shot=True)[0]
    assert not service_status([done, failed], one_shot=True)[0]


def test_check_containers_records_a_failure_for_a_dead_second_replica() -> None:
    containers = [_container("api", 1), _container("api", 2, state="exited", health="")]
    report = Report(services=("api",))
    check_containers(_runner(containers), report, one_shots=())
    assert report.checks["api"] == [(False, "p-api-2: state=exited health=none")]
