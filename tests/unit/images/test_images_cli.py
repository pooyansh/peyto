"""``peyto-model image build``: the order of its steps, and what stops it."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from image_fakes import BUILT_DIGEST, FakeCatalog, FakeDocker

from peyto.images.cli import main
from peyto.images.process import CommandResult
from peyto.plugins.discovery import discover_plugins

BASE = f"registry.example.com/peyto/base@sha256:{'a' * 64}"
REPOSITORY = "registry.example.com/peyto/models"
PLUGIN = "seasonal_naive"


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "key"
    path.write_text("k\n", encoding="utf-8")
    return path


def _build(
    docker: FakeDocker,
    catalog: FakeCatalog,
    key_file: Path,
    *extra: str,
    repository: str = REPOSITORY,
) -> int:
    argv = ["image", "build", "--plugin", PLUGIN, "--repository", repository, "--base", BASE]
    argv += ["--api", "http://api.test", "--key-file", str(key_file), *extra]
    return main(argv, run=docker, discover=discover_plugins, transport=catalog.transport())


def test_build_order_buildx_describe_conformance_smoke_post(
    key_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()

    code = _build(docker, catalog, key_file)

    assert code == 0
    assert docker.calls == [
        f"describe:{PLUGIN}",  # the base's own facts (peyto version, python)
        "buildx",
        f"describe:{PLUGIN}",
        f"conformance:{PLUGIN}",
        "run:fit",
        "run:predict",
    ]
    assert catalog.requests == ["GET /v1/model-images", "POST /v1/model-images"]
    [row] = catalog.posted
    assert row["ref"] == f"{REPOSITORY}@{BUILT_DIGEST}"
    assert row["repository"] == REPOSITORY
    assert row["plugin"] == PLUGIN
    assert row["conformance"] == "passed"
    assert row["contract"] == "1.0"
    assert capsys.readouterr().out.strip() == f"{REPOSITORY}@{BUILT_DIGEST}"


def test_build_stops_on_failing_conformance(key_file: Path) -> None:
    docker, catalog = FakeDocker(conformance_ok=False), FakeCatalog()

    code = _build(docker, catalog, key_file)

    assert code == 1
    assert "run:fit" not in docker.calls
    assert catalog.posted == []


def test_failing_conformance_can_be_recorded_as_failed(key_file: Path) -> None:
    docker, catalog = FakeDocker(conformance_ok=False), FakeCatalog()

    code = _build(docker, catalog, key_file, "--allow-failing-conformance")

    assert code == 0
    assert catalog.posted[0]["conformance"] == "failed"
    assert "run:predict" in docker.calls


@pytest.mark.parametrize("op", ["fit", "predict"])
def test_build_stops_on_failing_smoke_run(
    key_file: Path, op: str, capsys: pytest.CaptureFixture[str]
) -> None:
    docker, catalog = FakeDocker(fail_op=op), FakeCatalog()

    code = _build(docker, catalog, key_file)

    assert code == 1
    assert catalog.posted == []
    assert f"smoke {op} failed" in capsys.readouterr().err


def test_build_stops_when_the_image_build_fails(key_file: Path) -> None:
    docker, catalog = FakeDocker(build_ok=False), FakeCatalog()

    assert _build(docker, catalog, key_file) == 1
    assert docker.calls == [f"describe:{PLUGIN}", "buildx"]
    assert catalog.posted == []


def test_build_skips_existing_lock_hash(key_file: Path) -> None:
    first_docker, catalog = FakeDocker(), FakeCatalog()
    assert _build(first_docker, catalog, key_file) == 0

    docker = FakeDocker()
    assert _build(docker, catalog, key_file) == 0

    assert "buildx" not in docker.calls
    assert len(catalog.posted) == 1


def test_a_changed_base_digest_builds_again(key_file: Path) -> None:
    catalog = FakeCatalog()
    _build(FakeDocker(), catalog, key_file)
    other = BASE.replace("a" * 64, "b" * 64)
    docker = FakeDocker()

    argv = ["image", "build", "--plugin", PLUGIN, "--repository", REPOSITORY, "--base", other]
    argv += ["--api", "http://api.test", "--key-file", str(key_file)]

    code = main(argv, run=docker, discover=discover_plugins, transport=catalog.transport())

    assert code == 0 and "buildx" in docker.calls


@pytest.mark.parametrize("repository", ["peyto/models", "models", "library/peyto"])
def test_repository_must_be_registry_qualified(
    key_file: Path, repository: str, capsys: pytest.CaptureFixture[str]
) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()

    code = _build(docker, catalog, key_file, repository=repository)

    assert code == 1
    assert docker.calls == []
    assert "registry host" in capsys.readouterr().err


def test_describe_and_conformance_run_without_network(key_file: Path) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()
    _build(docker, catalog, key_file)

    checks = [a for a in docker.argvs if a[:2] == ["docker", "run"]]

    assert len(checks) == 5  # base describe, describe, conformance, fit, predict
    for argv in checks:
        assert argv[argv.index("--network") + 1] == "none"
        assert "--read-only" in argv
        assert argv[argv.index("--tmpfs") + 1] == "/tmp"
    inspect = [a for a in checks if any(c in a for c in ("describe", "conformance"))]
    assert all(a[a.index("--user") + 1] == "10001:10001" for a in inspect)
    smoke = [a for a in checks if "run" in a[-5:]]
    assert len(smoke) == 2
    assert all(any(x.endswith(":ro") for x in a) for a in smoke)  # the input is read-only


def test_the_generated_dockerfile_names_the_plugin_and_the_base(key_file: Path) -> None:
    docker = FakeDocker()
    _build(docker, FakeCatalog(), key_file)

    [dockerfile] = docker.dockerfiles
    assert dockerfile.startswith(f"FROM {BASE}\n")
    assert f"describe --plugin {PLUGIN} >" in dockerfile


def test_unknown_plugin_is_reported(key_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()
    argv = ["image", "build", "--plugin", "nope", "--repository", REPOSITORY, "--base", BASE]
    argv += ["--api", "http://api.test", "--key-file", str(key_file)]

    code = main(argv, run=docker, discover=discover_plugins, transport=catalog.transport())

    assert code == 1
    assert "not installed" in capsys.readouterr().err


def test_base_must_be_pinned_by_digest(key_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["image", "build", "--plugin", PLUGIN, "--repository", REPOSITORY]
    argv += ["--base", f"{REPOSITORY}:base", "--api", "http://api.test"]
    argv += ["--key-file", str(key_file)]

    code = main(
        argv, run=FakeDocker(), discover=discover_plugins, transport=FakeCatalog().transport()
    )

    assert code == 1
    assert "pinned by digest" in capsys.readouterr().err


def test_list_prints_the_active_images(key_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    catalog = FakeCatalog()
    _build(FakeDocker(), catalog, key_file)
    capsys.readouterr()

    code = main(
        ["image", "list", "--api", "http://api.test", "--key-file", str(key_file)],
        transport=catalog.transport(),
    )

    assert code == 0
    assert f"{PLUGIN}\t" in capsys.readouterr().out


def test_base_build_builds_the_wheel_then_pushes_the_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "peyto"
    (project / "deploy" / "model-base").mkdir(parents=True)
    (project / "deploy" / "model-base" / "Dockerfile").write_text("FROM scratch\n")
    seen: list[list[str]] = []

    def run(
        argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        seen.append(list(argv))
        if argv[0] == "uv":
            out = Path(argv[argv.index("--out-dir") + 1])
            out.mkdir(parents=True)
            (out / "peyto-0.1.0-py3-none-any.whl").write_bytes(b"w")
        else:
            Path(argv[argv.index("--metadata-file") + 1]).write_text(
                json.dumps({"containerimage.digest": BUILT_DIGEST})
            )
        return CommandResult(0)

    code = main(["base", "build", "--repository", REPOSITORY, "--project", str(project)], run=run)

    assert code == 0
    assert [a[0] for a in seen] == ["uv", "docker"]
    assert f"{REPOSITORY}:base-0.1.0-c1" in seen[1]
    assert str(project / "deploy" / "model-base" / "Dockerfile") in seen[1]
    assert capsys.readouterr().out.strip() == f"{REPOSITORY}@{BUILT_DIGEST}"


def test_a_row_recorded_with_failed_conformance_is_not_a_good_build(
    key_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = FakeCatalog()
    assert (
        _build(FakeDocker(conformance_ok=False), catalog, key_file, "--allow-failing-conformance")
        == 0
    )
    docker = FakeDocker()

    code = _build(docker, catalog, key_file)

    assert code == 1
    assert "failed conformance" in capsys.readouterr().err
    assert "buildx" not in docker.calls
    assert _build(FakeDocker(), catalog, key_file, "--allow-failing-conformance") == 0


def test_a_build_for_another_repository_is_not_skipped(key_file: Path) -> None:
    catalog = FakeCatalog()
    _build(FakeDocker(), catalog, key_file)
    docker = FakeDocker()

    code = _build(docker, catalog, key_file, repository="other.example.com/peyto/models")

    assert code == 0 and "buildx" in docker.calls
    assert catalog.posted[-1]["repository"] == "other.example.com/peyto/models"


def test_a_retired_image_with_the_same_lock_fails_early(
    key_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = FakeCatalog()
    _build(FakeDocker(), catalog, key_file)
    catalog.rows[0]["retired_at"] = "2026-12-12T00:00:00Z"
    docker = FakeDocker()

    code = _build(docker, catalog, key_file)

    assert code == 1
    assert "retired" in capsys.readouterr().err
    assert "buildx" not in docker.calls


def test_a_describe_missing_a_key_fails_before_anything_is_recorded(
    key_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from peyto.runner import ops

    real = ops.describe
    monkeypatch.setattr(
        ops, "describe", lambda n, p: {k: v for k, v in real(n, p).items() if k != "params_schema"}
    )
    catalog = FakeCatalog()

    code = _build(FakeDocker(), catalog, key_file)

    assert code == 1
    assert catalog.posted == []
    assert "params_schema" in capsys.readouterr().err


ECR_REPOSITORY = "123456789012.dkr.ecr.eu-west-1.amazonaws.com/prod/models"


def _platform(argv: Sequence[str]) -> str | None:
    return argv[argv.index("--platform") + 1] if "--platform" in argv else None


def test_default_platform_arm64_for_ecr_repo(key_file: Path) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()

    assert _build(docker, catalog, key_file, repository=ECR_REPOSITORY) == 0

    (buildx,) = [a for a in docker.argvs if a[:3] == ["docker", "buildx", "build"]]
    assert _platform(buildx) == "linux/arm64"


def test_an_explicit_platform_wins_over_the_ecr_default(key_file: Path) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()

    code = _build(docker, catalog, key_file, "--platform", "linux/amd64", repository=ECR_REPOSITORY)
    assert code == 0
    (buildx,) = [a for a in docker.argvs if a[:3] == ["docker", "buildx", "build"]]
    assert _platform(buildx) == "linux/amd64"


def test_no_platform_is_added_for_another_registry(key_file: Path) -> None:
    docker, catalog = FakeDocker(), FakeCatalog()

    assert _build(docker, catalog, key_file) == 0
    (buildx,) = [a for a in docker.argvs if a[:3] == ["docker", "buildx", "build"]]
    assert _platform(buildx) is None


def test_base_build_defaults_to_arm64_for_an_ecr_repo(tmp_path: Path) -> None:
    project = tmp_path / "peyto"
    (project / "deploy" / "model-base").mkdir(parents=True)
    (project / "deploy" / "model-base" / "Dockerfile").write_text("FROM scratch\n")
    seen: list[list[str]] = []

    def run(
        argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> CommandResult:
        seen.append(list(argv))
        if argv[0] == "uv":
            out = Path(argv[argv.index("--out-dir") + 1])
            out.mkdir(parents=True)
            (out / "peyto-0.1.0-py3-none-any.whl").write_bytes(b"w")
        else:
            Path(argv[argv.index("--metadata-file") + 1]).write_text(
                json.dumps({"containerimage.digest": BUILT_DIGEST})
            )
        return CommandResult(0)

    args = ["base", "build", "--repository", ECR_REPOSITORY, "--project", str(project)]
    assert main(args, run=run) == 0
    assert _platform(seen[1]) == "linux/arm64"
