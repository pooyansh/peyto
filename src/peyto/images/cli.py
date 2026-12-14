"""``peyto-model``: build model images, record them in the catalog and list them.

Commands:

- ``base build --repository REG/REPO`` builds and pushes the runner base image and prints its ref;
- ``image build --plugin NAME --repository REG/REPO --base REF --api URL --key-file F`` builds,
  checks, pushes and records the image of an installed plugin;
- ``image list --api URL --key-file F`` lists the active images.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from peyto.contracts import Forecaster
from peyto.executor.port import ImageRef
from peyto.images.api import CatalogClient, CatalogError, read_key
from peyto.images.build import BuildError, BuildOptions, build_base, build_image
from peyto.images.process import Runner, SubprocessRunner
from peyto.plugins.discovery import PluginError, discover_plugins

__all__ = ["main"]

# ECR hosts: Fargate model tasks run on ARM64, so builds for ECR default to it.
_ECR_HOST = re.compile(r"^\d{12}\.dkr\.ecr(?:-fips)?\.[a-z0-9-]+\.amazonaws\.com(?:\.cn)?$")
ECR_PLATFORM = "linux/arm64"

Discover = Callable[[], Mapping[str, type[Forecaster]]]
FAILURE = 1
USAGE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-model", description=__doc__)
    groups = parser.add_subparsers(dest="group", required=True)
    base = groups.add_parser("base", help="the runner base image").add_subparsers(
        dest="command", required=True
    )
    base_build = base.add_parser("build", help="build and push the base image")
    base_build.add_argument("--repository", required=True)
    base_build.add_argument("--platform")
    base_build.add_argument("--project", type=Path, default=Path.cwd())
    image = groups.add_parser("image", help="model images").add_subparsers(
        dest="command", required=True
    )
    build = image.add_parser("build", help="build, check, push and record a plugin's image")
    build.add_argument("--plugin", required=True)
    build.add_argument("--repository", required=True)
    build.add_argument("--base", required=True, help="the base image, name@sha256:digest")
    build.add_argument("--platform")
    build.add_argument("--allow-failing-conformance", action="store_true")
    build.add_argument("--smoke-params", default="{}", help="plugin params (JSON) of the smoke fit")
    listing = image.add_parser("list", help="list the active images")
    for sub in (build, listing):
        sub.add_argument("--api", required=True)
        sub.add_argument("--key-file", required=True, type=Path)
    return parser


def default_platform(repository: str, platform: str | None) -> str | None:
    """``platform`` as given, else ``linux/arm64`` when ``repository`` is on an ECR host."""
    if platform or not _ECR_HOST.match(repository.partition("/")[0]):
        return platform
    return ECR_PLATFORM


def _say(text: str) -> None:
    print(text, file=sys.stderr)


def _client(args: argparse.Namespace, transport: httpx.BaseTransport | None) -> CatalogClient:
    return CatalogClient(args.api, read_key(args.key_file), transport=transport)


def _smoke_params(text: str) -> dict[str, Any]:
    try:
        params = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BuildError(f"--smoke-params is not JSON: {exc.msg}") from exc
    if not isinstance(params, dict):
        raise BuildError("--smoke-params must be a JSON object")
    return params


def _image_build(
    args: argparse.Namespace,
    run: Runner,
    discover: Discover,
    transport: httpx.BaseTransport | None,
) -> int:
    try:
        base = ImageRef.parse(args.base)
    except ValueError as exc:
        raise BuildError(f"--base: {exc}") from exc
    try:
        plugins = discover()
    except PluginError as exc:
        raise BuildError(f"plugin discovery failed: {exc}") from exc
    options = BuildOptions(
        plugin=args.plugin,
        repository=args.repository,
        base=base,
        platform=default_platform(args.repository, args.platform),
        allow_failing_conformance=args.allow_failing_conformance,
        smoke_params=_smoke_params(args.smoke_params),
    )
    client = _client(args, transport)
    try:
        built = build_image(options, run=run, catalog=client, plugins=plugins, log=_say)
    finally:
        client.close()
    print(built.ref)
    return 0


def _image_list(args: argparse.Namespace, transport: httpx.BaseTransport | None) -> int:
    client = _client(args, transport)
    try:
        rows = client.list_images()
    finally:
        client.close()
    for row in rows:
        print(f"{row['plugin']}\t{row['plugin_version']}\t{row['conformance']}\t{row['ref']}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    run: Runner | None = None,
    discover: Discover = discover_plugins,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Entry point of ``peyto-model``; returns the exit code.

    Args:
        argv: Command line (default ``sys.argv``).
        run: Runs ``docker`` and ``uv`` (tests replace it).
        discover: Lists the installed plugins (tests replace it).
        transport: Replaces the network of the catalog client (tests).
    """
    args = _parser().parse_args(argv)
    runner = run or SubprocessRunner()
    try:
        if args.group == "base":
            ref = build_base(
                args.repository,
                run=runner,
                project=args.project,
                platform=default_platform(args.repository, args.platform),
                log=_say,
            )
            print(ref)
            return 0
        if args.command == "build":
            return _image_build(args, runner, discover, transport)
        return _image_list(args, transport)
    except (BuildError, CatalogError) as exc:
        print(f"peyto-model: {exc}", file=sys.stderr)
        return FAILURE


if __name__ == "__main__":
    sys.exit(main())
