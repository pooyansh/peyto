"""``peyto-deploy``: render a deployment file, check it, and run docker compose with it.

    peyto-deploy [-c peyto.deploy.yaml] [--root .] render [--out DIR]
    peyto-deploy [-c …] check [--out DIR] [--live] [--timeout 10]
    peyto-deploy [-c …] compose [--out DIR] -- <docker compose arguments>

Exit codes: 0 ok, 1 a check failed (or files are stale), 2 bad deployment file or usage.
"""

from __future__ import annotations

import argparse
import os
import re
import ssl
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from peyto.deploy.check import (
    compose_secret_names,
    dex_port_problem,
    missing_file_secrets,
    model_notes,
    probes_for,
    resolve_to_loopback,
    run_probes,
    stale_files,
)
from peyto.deploy.config import (
    COMPOSE_TARGETS,
    ConfigError,
    DeployConfig,
    load_config,
    resolve_dir,
)
from peyto.deploy.render import RenderError, default_out, render, write_rendered
from peyto.deploy.render.compose import compose_args
from peyto.deploy.storage import data_dir_problems, ensure_data_dirs
from peyto.secrets_cli.catalog import COMPOSE_SECRETS, DERIVED_AT_USE, EXECUTOR_SECRETS
from peyto.secrets_cli.cli import secret_env
from peyto.secrets_cli.stores import SecretStore, StoreError, open_keychain

__all__ = ["main", "probe_address"]

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2
DEFAULT_TIMEOUT = 10.0
MIN_COMPOSE = (2, 24)  # several --env-file flags
ALL_INTERFACES = ("0.0.0.0", "::")
# Compose subcommands that never mount a volume: they need no data folders.
READ_ONLY_COMMANDS = (
    *("ps", "logs", "config", "down", "ls", "images", "top", "version", "port", "events"),
    *("stop", "kill", "rm", "pause", "unpause", None),
)
# Global options that take a separate value (``--profile executor``, ``--ansi never``).
OPTIONS_WITH_VALUE = (
    *("--profile", "--ansi", "--env-file", "-f", "--file", "-p", "--project-name", "--parallel"),
    *("--project-directory", "--progress"),
)


def _out(config: DeployConfig, root: Path, given: Path | None) -> tuple[Path, str]:
    """The output folder as a path, and as the compose command names it."""
    path = given if given is not None else root / default_out(config)
    path = path if path.is_absolute() else root / path
    try:
        return path, str(path.relative_to(root))
    except ValueError:
        return path, str(path)


def _repo_env(root: Path) -> bool:
    """The repository has a ``.env``: compose commands name it before ``peyto.env``."""
    return (root / ".env").is_file()


def _secrets_folder(config: DeployConfig, root: Path) -> Path:
    return resolve_dir(config.secrets.dir, root)


def _render(config: DeployConfig, root: Path, out: Path | None) -> int:
    path, shown = _out(config, root, out)
    files = render(config, shown, repo_env=_repo_env(root))
    for written in write_rendered(files, path):
        print(f"wrote {written}")
    for created in ensure_data_dirs(config):  # the printed command needs them to exist
        print(f"created {created}")
    if "command.txt" in files:
        print(files["command.txt"], end="")
    if "terraform.tfvars.json" in files:
        print(f"next: tofu -chdir=deploy/aws plan -var-file={path / 'terraform.tfvars.json'}")
    return EXIT_OK


def _check(config: DeployConfig, root: Path, out: Path | None, live: bool, timeout: float) -> int:
    path, shown = _out(config, root, out)
    fresh = render(config, shown, repo_env=_repo_env(root))
    problems = [f"stale: {name}" for name in stale_files(fresh, path)]
    if config.target == "compose-cloud" and config.secrets.store == "file":
        names = [
            n
            for n in compose_secret_names(root)
            if config.models.executor == "docker" or n not in EXECUTOR_SECRETS
        ]
        missing = missing_file_secrets(names, _secrets_folder(config, root))
        problems += [f"missing secret: {name}" for name in missing]
        port_problem = dex_port_problem(_secrets_folder(config, root), config.front_door.https_port)
        if port_problem:
            problems.append(port_problem)
    if config.target == "compose-cloud" and config.secrets.store == "keychain":
        keychain = open_keychain(config.secret_namespace)
        problems += [f"missing secret: {name}" for name in _missing_in(keychain, config)]
    problems += data_dir_problems(config)
    for line in model_notes(config):
        print(line)
    for line in problems:
        print(line)
    if problems:
        print(
            "run `peyto-deploy render` (and create the secrets) first; "
            "`peyto-deploy compose` creates missing data dirs"
        )
        return EXIT_FAILED
    print(f"ok: {config.name} ({config.target}) is valid and rendered")
    return _live(config, root, timeout) if live else EXIT_OK


def _missing_in(store: SecretStore, config: DeployConfig) -> list[str]:
    """Stored compose secrets the store lacks (derived-at-use ones are built, not stored).

    Each name is read, not looked up in the store's index, so an item removed from the keychain
    behind the index's back is reported too.
    """
    wanted = (*COMPOSE_SECRETS, *(EXECUTOR_SECRETS if config.models.executor == "docker" else ()))
    stored = [name for name in wanted if name not in DERIVED_AT_USE]
    return sorted(name for name in stored if store.get(name) is None)


def _tls(config: DeployConfig, root: Path) -> ssl.SSLContext | bool:
    if config.target != "compose-cloud":
        return True
    if config.secrets.store == "keychain":  # the CA is never written to a file
        ca_pem = open_keychain(config.secret_namespace).get("ca.crt")
        if ca_pem is None:
            raise StoreError("secret 'ca.crt' is missing from the keychain; run peyto-secrets init")
        return ssl.create_default_context(cadata=ca_pem)
    ca = _secrets_folder(config, root) / "ca.crt"
    return ssl.create_default_context(cafile=str(ca))


def probe_address(config: DeployConfig) -> str:
    """Where the public host name points for live probes: the bind address, else loopback."""
    bind = config.front_door.bind
    return "127.0.0.1" if bind in ALL_INTERFACES else bind


def _live(config: DeployConfig, root: Path, timeout: float) -> int:
    import httpx  # only live probes need the HTTP client (deploy extra)

    if config.target == "aws":  # a public host name with a public certificate
        with httpx.Client(timeout=timeout) as client:
            results = run_probes(probes_for(config), client)
    else:
        with (
            resolve_to_loopback(config.front_door.host, probe_address(config)),
            httpx.Client(verify=_tls(config, root), timeout=timeout) as client,
        ):
            results = run_probes(probes_for(config), client)
    for result in results:
        print(f"{'ok  ' if result.ok else 'FAIL'} {result.probe.name}: {result.detail}")
    return EXIT_OK if all(r.ok for r in results) else EXIT_FAILED


def _compose_version_problem() -> str | None:
    """A message when Compose is too old; ``None`` when it is fine (or cannot be told)."""
    done = subprocess.run(
        ["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False
    )
    match = re.search(r"(\d+)\.(\d+)", done.stdout or "")
    if match is None:
        print(
            "peyto-deploy: could not read the docker compose version; continuing", file=sys.stderr
        )
        return None
    if (int(match[1]), int(match[2])) < MIN_COMPOSE:
        need = ".".join(map(str, MIN_COMPOSE))
        return f"docker compose {match[0]} is too old: the rendered command needs {need} or newer"
    return None


def _subcommand(args: list[str]) -> str | None:
    """The compose subcommand: the first argument that is not an option or an option's value."""
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in OPTIONS_WITH_VALUE:
            skip = True
        elif not arg.startswith("-"):
            return arg
    return None


def _may_start_containers(args: list[str]) -> bool:
    """Everything but the known read-only or stopping commands may mount a bind volume."""
    return _subcommand(args) not in READ_ONLY_COMMANDS


def _compose(config: DeployConfig, root: Path, out: Path | None, args: list[str]) -> int:
    if config.target not in COMPOSE_TARGETS:
        print(f"peyto-deploy: target {config.target!r} does not use compose", file=sys.stderr)
        return EXIT_USAGE
    too_old = _compose_version_problem()
    if too_old:
        print(f"peyto-deploy: {too_old}", file=sys.stderr)
        return EXIT_USAGE
    path, shown = _out(config, root, out)
    repo_env = _repo_env(root)
    if stale_files(render(config, shown, repo_env=repo_env), path):
        print(
            "peyto-deploy: rendered files are missing or stale; run `peyto-deploy render` first",
            file=sys.stderr,
        )
        return EXIT_FAILED
    env = dict(os.environ)
    if config.secrets.store == "keychain":
        store = open_keychain(config.secret_namespace)
        missing = _missing_in(store, config)
        if missing:
            shown_names = ", ".join(missing)
            print(
                f"peyto-deploy: the keychain lacks {shown_names}; run `peyto-secrets init`",
                file=sys.stderr,
            )
            return EXIT_FAILED
        env.update(secret_env(store, https_port=config.front_door.https_port))
    if _may_start_containers(args):
        for created in ensure_data_dirs(config):  # a bind volume fails on a missing directory
            print(f"peyto-deploy: created {created}", file=sys.stderr)
    cmd = ["docker", "compose", *compose_args(config, shown, repo_env=repo_env), *args]
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode


def _parser() -> argparse.ArgumentParser:
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(prog="peyto-deploy", description=summary)
    parser.add_argument("-c", "--config", type=Path, default=Path("peyto.deploy.yaml"))
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "check", "compose"):
        sub.add_parser(name).add_argument("--out", type=Path, default=None)
    sub.choices["check"].add_argument("--live", action="store_true")
    sub.choices["check"].add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    sub.choices["compose"].add_argument("args", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``peyto-deploy``; returns the process exit code."""
    ns = _parser().parse_args(argv)
    try:
        root = ns.root.resolve()
        config = load_config(ns.config if ns.config.is_absolute() else root / ns.config)
        if ns.command == "render":
            return _render(config, root, ns.out)
        if ns.command == "check":
            return _check(config, root, ns.out, ns.live, ns.timeout)
        args = ns.args[1:] if ns.args[:1] == ["--"] else ns.args
        return _compose(config, root, ns.out, args)
    except (ConfigError, RenderError, StoreError, ValueError) as exc:
        print(f"peyto-deploy: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"peyto-deploy: {exc.filename or 'file'}: {exc.strerror}", file=sys.stderr)
        return EXIT_USAGE
    except yaml.YAMLError:
        print("peyto-deploy: compose.cloud.yaml is not valid YAML", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
