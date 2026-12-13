"""Building a model image and recording it, and building the base image.

``build_image`` stops at the first failing step and records nothing before every check passed:

1. lock the plugin and check it against the base's peyto;
2. skip when the catalog already has this lock hash;
3. ``docker buildx build --push`` (which runs ``uv pip check`` and ``describe`` in the build);
4. ``describe``, ``conformance`` and a fit-then-predict smoke run in the pushed image, without
   network;
5. record the image through the API.
"""

from __future__ import annotations

import json
import platform as host_platform
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from peyto.contracts import Forecaster
from peyto.executor.port import ImageRef
from peyto.images.api import CatalogClient, CatalogError
from peyto.images.context import ContextError, write_context
from peyto.images.lock import (
    LockError,
    TargetEnv,
    check_peyto_compat,
    image_tag,
    lock_hash,
    plugin_lock,
)
from peyto.images.lock import plugin_owner as owner_of
from peyto.images.process import Runner
from peyto.images.sandbox import sandbox_command
from peyto.images.smoke import SmokeFailed, smoke_run
from peyto.runner.contract import CONTRACT_VERSION, ContractError, check_contract

__all__ = ["BuildError", "BuildOptions", "BuiltImage", "build_base", "build_image"]

BUILTIN_PROBE = "seasonal_naive"  # a plugin every base image has, to read the base's own facts
DIGEST_KEY = "containerimage.digest"
LOG_TAIL_CHARS = 1500
_REQUIRED_DESCRIPTION = (
    "name",
    "version",
    "contract",
    "capabilities",
    "params_schema",
    "retrain_strategies",
    "python",
    "peyto_version",
)
_MACHINES = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
_MINOR = re.compile(r"^(\d+\.\d+)")
Log = Callable[[str], None]


class BuildError(RuntimeError):
    """A build step failed; nothing was recorded."""


@dataclass(frozen=True)
class BuildOptions:
    """What ``peyto-model image build`` was asked to do.

    Attributes:
        plugin: The plugin to build an image for (installed in this environment).
        repository: ``<registry host>/<path>`` to push to.
        base: The base image, pinned by digest.
        platform: ``docker buildx --platform`` value; the daemon's own when None.
        allow_failing_conformance: Record an image whose conformance failed (as ``failed``).
        smoke_params: Plugin params for the smoke fit.
    """

    plugin: str
    repository: str
    base: ImageRef
    platform: str | None = None
    allow_failing_conformance: bool = False
    smoke_params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BuiltImage:
    """The result of a build: the recorded row, or the existing one when nothing was built."""

    ref: ImageRef
    row: Mapping[str, Any]
    built: bool


def _tail(text: str) -> str:
    text = text.strip()
    return f"\n{text[-LOG_TAIL_CHARS:]}" if text else ""


def _check_repository(repository: str) -> None:
    try:
        ImageRef.parse(f"{repository}@sha256:{'0' * 64}")
    except ValueError as exc:
        raise BuildError(
            f"repository {repository!r} must start with a registry host (a dotted name, "
            "host:port or localhost), for example localhost:5050/peyto/models"
        ) from exc


def _json_of(text: str, what: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BuildError(f"{what} printed no JSON") from exc
    if not isinstance(data, dict):
        raise BuildError(f"{what} printed no JSON object")
    return data


def _buildx(
    run: Runner, context: Path, repository: str, tag: str, platform: str | None, metadata: Path
) -> ImageRef:
    argv = ["docker", "buildx", "build", "--push", "--provenance=false", "--sbom=false"]
    argv += ["--metadata-file", str(metadata), "--tag", f"{repository}:{tag}"]
    if platform:
        argv += ["--platform", platform]
    done = run([*argv, str(context)])
    if done.returncode != 0:
        raise BuildError(f"docker buildx build failed:{_tail(done.stderr or done.stdout)}")
    try:
        digest = json.loads(metadata.read_text("utf-8"))[DIGEST_KEY]
        return ImageRef.parse(f"{repository}@{digest}")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise BuildError("the build wrote no image digest (--metadata-file)") from exc


def _describe(run: Runner, image: ImageRef, plugin: str, what: str = "describe") -> dict[str, Any]:
    done = run(sandbox_command(image, ["describe", "--plugin", plugin]))
    if done.returncode != 0:
        raise BuildError(f"{what} failed in {image}:{_tail(done.stderr)}")
    return _json_of(done.stdout, what)


def _conformance(run: Runner, image: ImageRef, plugin: str) -> dict[str, Any]:
    done = run(sandbox_command(image, ["conformance", "--plugin", plugin]))
    try:
        return _json_of(done.stdout, "conformance")
    except BuildError:
        raise BuildError(f"conformance did not run in {image}:{_tail(done.stderr)}") from None


def _check_description(description: Mapping[str, Any], plugin: str, version: str) -> None:
    missing = [k for k in _REQUIRED_DESCRIPTION if k not in description]
    if missing:
        raise BuildError(f"the image's describe lacks {', '.join(missing)}")
    if description.get("name") != plugin or description.get("version") != version:
        raise BuildError(
            f"the image describes {description.get('name')} {description.get('version')}, "
            f"expected {plugin} {version}"
        )
    try:
        check_contract(str(description.get("contract", "")))
    except ContractError as exc:
        raise BuildError(str(exc)) from exc


def _row(
    ref: ImageRef,
    description: Mapping[str, Any],
    *,
    digest_hash: str,
    conformance: str,
    requirements: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "ref": str(ref),
        "repository": ref.repository,
        "lock_hash": digest_hash,
        "plugin": description["name"],
        "plugin_version": description["version"],
        "capabilities": description["capabilities"],
        "params_schema": description["params_schema"],
        "retrain_strategies": description["retrain_strategies"],
        "contract": description["contract"],
        "python": description["python"],
        "peyto_version": description["peyto_version"],
        "conformance": conformance,
        "requirements": list(requirements),
    }


def _target(base_facts: Mapping[str, Any], platform: str | None) -> TargetEnv:
    """The environment of the image, for judging requirement markers."""
    wanted = platform.rsplit("/", 1)[-1] if platform else host_platform.machine().lower()
    return TargetEnv(
        python_full_version=str(base_facts.get("python", TargetEnv().python_full_version)),
        platform_machine=_MACHINES.get(wanted, wanted),
    )


def _existing(
    catalog: CatalogClient, options: BuildOptions, version: str, hash_hex: str
) -> Mapping[str, Any] | None:
    """The recorded image to reuse, or None to build.

    Raises:
        BuildError: If this lock was already built into this repository but the row cannot be
            reused (it was retired, or it was recorded with failed conformance and this build
            does not accept that). A rebuild would produce the same digest and be refused.
    """
    for row in catalog.list_images(options.plugin, include_retired=True):
        if row.get("lock_hash") != hash_hex or row.get("repository") != options.repository:
            continue
        if row.get("plugin_version") != version:
            continue
        if row.get("retired_at"):
            raise BuildError(
                f"image {row['ref']} with this lock was retired; recording it again is not "
                "supported, so change the base image or the plugin version"
            )
        if row.get("conformance") != "passed" and not options.allow_failing_conformance:
            raise BuildError(
                f"image {row['ref']} with this lock was recorded with failed conformance; "
                "fix the plugin and bump its version, or pass --allow-failing-conformance"
            )
        return row
    return None


def build_image(
    options: BuildOptions,
    *,
    run: Runner,
    catalog: CatalogClient,
    plugins: Mapping[str, type[Forecaster]],
    log: Log = lambda _: None,
) -> BuiltImage:
    """Build, check, push and record the image of one plugin.

    Args:
        options: What to build.
        run: Runs ``docker`` and ``uv``.
        catalog: The catalog API (read to skip an unchanged build, written to record).
        plugins: Installed plugins by name.
        log: Receives progress lines.

    Returns:
        The recorded image (``built`` is False when the catalog already had it).

    Raises:
        BuildError: If a step failed; nothing was recorded.
    """
    _check_repository(options.repository)
    cls = plugins.get(options.plugin)
    if cls is None:
        raise BuildError(f"plugin {options.plugin!r} is not installed in this environment")
    try:
        base_facts = _describe(run, options.base, BUILTIN_PROBE, "describe of the base image")
        lock = plugin_lock(cls, _target(base_facts, options.platform))
        owner = owner_of(cls)
        if owner is not None:
            check_peyto_compat(owner, str(base_facts["peyto_version"]))
    except (LockError, KeyError) as exc:
        raise BuildError(f"{type(exc).__name__}: {exc}") from exc
    python = _MINOR.match(str(base_facts.get("python", "")))
    hash_hex = lock_hash(lock, python[1] if python else "unknown", options.base.digest)
    tag = image_tag(cls.name, cls.version, hash_hex)
    try:
        known = _existing(catalog, options, cls.version, hash_hex)
    except CatalogError as exc:
        raise BuildError(str(exc)) from exc
    if known is not None:
        log(f"{options.plugin} {cls.version} is already recorded as {known['ref']}")
        return BuiltImage(ImageRef.parse(str(known["ref"])), known, built=False)
    with tempfile.TemporaryDirectory(prefix="peyto-image-") as scratch:
        work = Path(scratch)
        try:
            context = write_context(
                work / "context", base=options.base, plugin=options.plugin, lock=lock, run=run
            )
        except ContextError as exc:
            raise BuildError(str(exc)) from exc
        log(f"building {options.repository}:{tag}")
        ref = _buildx(run, context, options.repository, tag, options.platform, work / "meta.json")
        log(f"pushed {ref}")
        description = _describe(run, ref, options.plugin)
        _check_description(description, cls.name, cls.version)
        report = _conformance(run, ref, options.plugin)
        passed = bool(report.get("ok"))
        if not passed and not options.allow_failing_conformance:
            failed = dict(report.get("failed") or {})
            raise BuildError(f"conformance failed in {ref}: {json.dumps(failed, sort_keys=True)}")
        log("describe ok; conformance " + ("passed" if passed else "FAILED (allowed)"))
        try:
            requirements = smoke_run(
                run, ref, description, params=options.smoke_params, workdir=work
            )
        except SmokeFailed as exc:
            raise BuildError(str(exc)) from exc
        log("smoke fit and predict ok")
    row = _row(
        ref,
        description,
        digest_hash=hash_hex,
        conformance="passed" if passed else "failed",
        requirements=requirements if requirements is not None else lock.lines,
    )
    try:
        stored = catalog.record(row)
    except CatalogError as exc:
        raise BuildError(str(exc)) from exc
    log(f"recorded {ref}")
    return BuiltImage(ref, stored, built=True)


def _wheel_version(wheel: Path) -> str:
    return wheel.name.split("-")[1]


def build_base(
    repository: str,
    *,
    run: Runner,
    project: Path,
    platform: str | None = None,
    log: Log = lambda _: None,
) -> ImageRef:
    """Build the peyto wheel, build the base image from it and push it.

    Args:
        repository: ``<registry host>/<path>`` to push to.
        run: Runs ``uv`` and ``docker``.
        project: The peyto source tree (holds ``pyproject.toml`` and ``deploy/model-base``).
        platform: ``docker buildx --platform`` value.
        log: Receives progress lines.

    Returns:
        The pushed base image, pinned by digest.

    Raises:
        BuildError: If a step failed.
    """
    _check_repository(repository)
    dockerfile = project / "deploy" / "model-base" / "Dockerfile"
    if not dockerfile.is_file():
        raise BuildError(f"{dockerfile} not found: run this from a peyto source checkout")
    with tempfile.TemporaryDirectory(prefix="peyto-base-") as scratch:
        work = Path(scratch)
        dist = work / "dist"
        built = run(["uv", "build", "--wheel", "--out-dir", str(dist), str(project)])
        wheels = sorted(dist.glob("peyto-*.whl")) if built.returncode == 0 else []
        if not wheels:
            raise BuildError(f"uv build produced no peyto wheel:{_tail(built.stderr)}")
        major = CONTRACT_VERSION.split(".")[0]
        tag = f"base-{_wheel_version(wheels[0])}-c{major}"
        argv = ["docker", "buildx", "build", "--push", "--provenance=false", "--sbom=false"]
        argv += ["--metadata-file", str(work / "meta.json"), "--file", str(dockerfile)]
        argv += ["--tag", f"{repository}:{tag}"]
        if platform:
            argv += ["--platform", platform]
        log(f"building {repository}:{tag}")
        done = run([*argv, str(work)])
        if done.returncode != 0:
            raise BuildError(f"docker buildx build failed:{_tail(done.stderr or done.stdout)}")
        try:
            digest = json.loads((work / "meta.json").read_text("utf-8"))[DIGEST_KEY]
            return ImageRef.parse(f"{repository}@{digest}")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise BuildError("the build wrote no image digest (--metadata-file)") from exc
