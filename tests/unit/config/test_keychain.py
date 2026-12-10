"""PEYTO_SECRETS=keychain, and variables exported by `peyto-secrets exec` are never references."""

from __future__ import annotations

import subprocess
import sys

import pytest

import peyto.config.keychain as kc
from peyto.config.keychain import KeychainProvider
from peyto.config.secrets import SecretError, apply_secrets


class FakeKeyring:
    def __init__(self, items: dict[tuple[str, str], str] | None = None) -> None:
        self.items = dict(items or {})

    def get_password(self, service: str, username: str) -> str | None:
        return self.items.get((service, username))


def test_the_provider_reads_one_item_per_secret_name() -> None:
    provider = KeychainProvider("peyto/dev", FakeKeyring({("peyto/dev", "dsn_api"): "dsn"}))
    assert provider.get("dsn_api") == "dsn"


def test_a_missing_item_names_the_service_and_points_at_init() -> None:
    with pytest.raises(SecretError, match=r"'dsn_api' is not in keychain service 'peyto/dev'"):
        KeychainProvider("peyto/dev", FakeKeyring()).get("dsn_api")


def test_a_keychain_failure_is_reported_by_type_only() -> None:
    class Locked:
        def get_password(self, service: str, username: str) -> str | None:
            raise RuntimeError("prompt cancelled s3cr3t")

    with pytest.raises(SecretError) as err:
        KeychainProvider("peyto/dev", Locked()).get("dsn_api")
    assert "RuntimeError" in str(err.value)
    assert "s3cr3t" not in str(err.value)


def test_secret_references_resolve_through_the_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeKeyring({("peyto/peyto-cloud", "dsn_api"): "dsn"})
    monkeypatch.setattr(kc, "_default_backend", lambda: store)
    env = {
        "PEYTO_SECRETS": "keychain",
        "PEYTO_SECRETS_KEYCHAIN_SERVICE": "peyto/peyto-cloud",
        "PEYTO_API_DSN_SECRET": "dsn_api",
    }
    assert apply_secrets(env)["PEYTO_API_DSN"] == "dsn"


def test_the_default_service_is_peyto_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kc, "_default_backend", lambda: FakeKeyring({("peyto/local", "x"): "v"}))
    assert kc.build_keychain_provider({}).get("x") == "v"


def test_variables_exported_by_peyto_secrets_exec_are_left_alone() -> None:
    env = {
        "PEYTO_SECRET_DEX_CLIENT_SECRET": "a",
        "PEYTO_SECRET_OAUTH2_PROXY_COOKIE_SECRET": "b",
    }
    assert apply_secrets(dict(env)) == env


def test_importing_the_secrets_port_does_not_import_keyring() -> None:
    code = "import sys, peyto.config.secrets; print('keyring' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
