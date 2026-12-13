"""``peyto-secrets``: create, list and pass on a deployment's secrets.

    peyto-secrets [-c peyto.deploy.yaml] init [--store keychain|file|aws] [--dir D] [--namespace N]
                                              [--https-port P] [--tofu-outputs FILE] [--force]
    peyto-secrets [-c …] list [store options]
    peyto-secrets [-c …] exec [store options] [--https-port P] -- <command> [args]

Settings come from the deployment file when it exists; flags override them. Without a file
the store is the keychain under ``peyto/local``. ``exec`` puts every secret into the child's
environment as ``PEYTO_SECRET_<NAME>`` (nothing is written under the repo or ``secrets/``),
including the ones derived at use (``dex_config``), and returns the child's exit code. Values
are never printed.

The ``aws`` store writes Secrets Manager slots the OpenTofu module created, from the
developer's own session (``AWS_PROFILE`` after ``aws sso login``). ``init`` needs
``--tofu-outputs`` (the JSON of ``tofu output -json``) for the database endpoints; ``exec`` is
refused, because the services read Secrets Manager themselves.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from peyto.deploy.config import ConfigError, load_config, resolve_dir
from peyto.secrets_cli.catalog import (
    COMPOSE_SECRETS,
    DEFAULT_HTTPS_PORT,
    DERIVED_AT_USE,
    EXECUTOR_SECRETS,
    FORCE_WARNING,
    aws_secret_names,
    derived_at_use,
    ensure_aws_secrets,
    ensure_local_secrets,
    env_var_for,
)
from peyto.secrets_cli.stores import AwsStore, FileStore, SecretStore, StoreError, open_keychain

__all__ = ["Settings", "aws_client", "main", "open_store", "secret_env"]

EXIT_OK, EXIT_INCOMPLETE, EXIT_USAGE, EXIT_NOT_FOUND, EXIT_INTERRUPTED = 0, 1, 2, 127, 130
DEFAULT_NAMESPACE = "peyto/local"
HTTPS_PORT_ENV = "PEYTO_HTTPS_PORT"
EMPTY_VALUE = "\n"  # Compose writes no file for an empty value; the readers strip one newline


@dataclass(frozen=True)
class Settings:
    """Where the secrets live and the one deployment setting that shapes a derived secret."""

    store: str
    folder: Path
    namespace: str
    https_port: int
    region: str | None = None  # the aws store: the deployment's region and secret prefix
    secret_prefix: str | None = None
    serve_enabled: bool = True  # whether the deployment has a dsn_serve slot
    docker_models: bool = False  # models.executor: docker, so a launcher_token is needed


def _settings(ns: argparse.Namespace) -> Settings:
    root: Path = ns.root.resolve()
    config_path = resolve_dir(ns.config, root)
    config = load_config(config_path) if config_path.exists() else None
    if config is not None and config.secrets.store == "none":
        raise ConfigError(f"deployment {config.name!r} needs no secrets (secrets.store: none)")
    return Settings(
        store=ns.store or (config.secrets.store if config else "keychain"),
        folder=resolve_dir(ns.dir or (config.secrets.dir if config else "secrets"), root),
        namespace=ns.namespace or (config.secret_namespace if config else DEFAULT_NAMESPACE),
        https_port=ns.https_port
        or (config.front_door.https_port if config else None)
        or int(os.environ.get(HTTPS_PORT_ENV) or DEFAULT_HTTPS_PORT),
        region=config.aws.region if config and config.aws else None,
        secret_prefix=config.secret_prefix if config and config.target == "aws" else None,
        serve_enabled=config.services.serve.enabled if config else True,
        docker_models=config.models.executor == "docker" if config else False,
    )


def aws_client(region: str) -> Any:
    """A Secrets Manager client from the default credential chain (``AWS_PROFILE`` and SSO).

    Raises:
        StoreError: boto3 is not installed (``peyto[secrets-aws]``).
    """
    try:
        import boto3
    except ImportError:
        raise StoreError("the aws store needs boto3: install peyto[secrets-aws]") from None
    return boto3.client("secretsmanager", region_name=region)


def open_store(settings: Settings) -> SecretStore:
    """The store the settings name."""
    if settings.store == "file":
        return FileStore(settings.folder)
    if settings.store == "keychain":
        return open_keychain(settings.namespace)
    if settings.store == "aws":
        if settings.region is None or settings.secret_prefix is None:
            raise StoreError("the aws store needs a deployment file with target aws (-c FILE)")
        known = aws_secret_names(serve_enabled=settings.serve_enabled)
        return AwsStore(aws_client(settings.region), settings.secret_prefix, known)
    raise StoreError(f"peyto-secrets does not handle the {settings.store!r} store yet")


def secret_env(store: SecretStore, *, https_port: int) -> dict[str, str]:
    """``PEYTO_SECRET_<NAME>`` -> value for the secrets the compose overlay maps.

    Only ``COMPOSE_SECRETS`` are exported (never the CA key or the demo passwords and hashes),
    each read with ``store.get`` rather than taken from the store's listing. ``dex_config`` is
    always derived afresh for ``https_port``. An empty store gives an empty mapping (the caller
    reports it).

    Raises:
        StoreError: A derived secret lacks an input; the message names it, never a value.
    """
    env: dict[str, str] = {}
    for name in (*COMPOSE_SECRETS, *EXECUTOR_SECRETS):  # the token is exported when there is one
        value = None if name in DERIVED_AT_USE else store.get(name)
        if value is not None:
            env[env_var_for(name)] = value if value else EMPTY_VALUE
    if not env:
        return env
    try:
        derived = derived_at_use(store, https_port=https_port)
    except KeyError as exc:
        raise StoreError(f"{store.label} lacks {exc.args[0]}; run peyto-secrets init") from None
    env.update({env_var_for(name): value for name, value in derived.items()})
    return env


def _tofu_hosts(path: Path | None) -> tuple[str, str]:
    """``(app_db_address, features_db_address)`` from ``tofu output -json``."""
    if path is None:
        raise StoreError("init for the aws store needs --tofu-outputs FILE (tofu output -json)")
    try:
        outputs = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise StoreError(f"cannot read the tofu outputs {path}: {type(exc).__name__}") from None
    hosts = []
    for key in ("app_db_address", "features_db_address"):
        entry = outputs.get(key) if isinstance(outputs, dict) else None
        value = entry.get("value") if isinstance(entry, dict) else None
        if not isinstance(value, str) or not value:
            raise StoreError(f"the tofu outputs {path} lack a value for {key}")
        hosts.append(value)
    return hosts[0], hosts[1]


def _init(
    store: SecretStore, settings: Settings, force: bool, hosts: tuple[str, str] | None
) -> int:
    if force:
        print(FORCE_WARNING, file=sys.stderr)
    if hosts is not None:
        report = ensure_aws_secrets(
            store,
            app_host=hosts[0],
            features_host=hosts[1],
            force=force,
            serve_enabled=settings.serve_enabled,
        )
    else:
        report = ensure_local_secrets(
            store,
            force=force,
            https_port=settings.https_port,
            materialize=isinstance(store, FileStore),
            launcher_token=settings.docker_models,
        )
    for line in report:
        print(line)
    print(f"{len(report)} secret(s) written to {store.label}")
    return EXIT_OK


def _list(store: SecretStore) -> int:
    catalog = store.known if isinstance(store, AwsStore) else COMPOSE_SECRETS
    present = {name for name in catalog if store.get(name) is not None}
    for name in catalog:
        state = "present" if name in present else "derived" if name in DERIVED_AT_USE else "missing"
        print(f"{state}  {name}")
    required = set(catalog) - set(DERIVED_AT_USE)
    return EXIT_OK if present >= required else EXIT_INCOMPLETE


def _exec(store: SecretStore, settings: Settings, command: list[str]) -> int:
    env = secret_env(store, https_port=settings.https_port)
    if not env:
        print(
            f"peyto-secrets: no secrets in {store.label}; run peyto-secrets init", file=sys.stderr
        )
        return EXIT_USAGE
    try:
        return subprocess.run(command, env={**os.environ, **env}, check=False).returncode
    except FileNotFoundError:
        print(f"peyto-secrets: command not found: {command[0]}", file=sys.stderr)
        return EXIT_NOT_FOUND
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


def _parser() -> argparse.ArgumentParser:
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(prog="peyto-secrets", description=summary)
    parser.add_argument("-c", "--config", type=Path, default=Path("peyto.deploy.yaml"))
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--store", choices=["keychain", "file", "aws"])
    common.add_argument("--dir", type=Path)
    common.add_argument("--namespace")
    common.add_argument("--https-port", type=int, help="Caddy's port, part of the Dex config")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", parents=[common])
    init.add_argument("--force", action="store_true", help="rotate every secret")
    init.add_argument("--tofu-outputs", type=Path, help="aws: the JSON of `tofu output -json`")
    sub.add_parser("list", parents=[common])
    run = sub.add_parser("exec", parents=[common])
    run.add_argument("command_line", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``peyto-secrets``; returns the process exit code."""
    parser = _parser()
    ns = parser.parse_args(argv)
    try:
        settings = _settings(ns)
        if settings.store == "aws" and ns.command == "exec":
            raise StoreError(
                "exec is not available for aws: services read Secrets Manager themselves"
            )
        hosts = (
            _tofu_hosts(ns.tofu_outputs)
            if settings.store == "aws" and ns.command == "init"
            else None
        )
        store = open_store(settings)
        if ns.command == "init":
            return _init(store, settings, ns.force, hosts)
        if ns.command == "list":
            return _list(store)
        command = ns.command_line[1:] if ns.command_line[:1] == ["--"] else ns.command_line
        if not command:
            parser.error("exec needs a command after --")
        return _exec(store, settings, command)
    except (ConfigError, StoreError) as exc:
        print(f"peyto-secrets: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
