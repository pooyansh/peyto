import json
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from peyto.config.cloud_secrets import (
    AwsSecretsProvider,
    AzureKeyVaultProvider,
    GcpSecretProvider,
    build_cloud_provider,
)
from peyto.config.secrets import SecretError, build_provider


class ResourceNotFoundException(Exception):
    pass


class ResourceNotFoundError(Exception):
    pass


class NotFound(Exception):
    pass


class FakeAws:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values
        self.calls = 0

    def get_secret_value(self, SecretId: str) -> dict[str, str]:
        self.calls += 1
        if SecretId not in self.values:
            raise ResourceNotFoundException(SecretId)
        return {"SecretString": self.values[SecretId]}


class FakeAzure:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get_secret(self, name: str) -> Any:
        if name not in self.values:
            raise ResourceNotFoundError(name)
        return SimpleNamespace(value=self.values[name])


class FakeGcp:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def access_secret_version(self, name: str) -> Any:
        if name not in self.values:
            raise NotFound(name)
        return SimpleNamespace(payload=SimpleNamespace(data=self.values[name].encode()))


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_aws_returns_the_secret_string() -> None:
    assert AwsSecretsProvider(FakeAws({"db": "pw"})).get("db") == "pw"


def test_aws_selects_a_json_key() -> None:
    client = FakeAws({"rds": json.dumps({"username": "u", "password": "p"})})
    assert AwsSecretsProvider(client).get("rds#password") == "p"


def test_json_key_missing_names_the_ref() -> None:
    with pytest.raises(SecretError, match="rds#nope"):
        AwsSecretsProvider(FakeAws({"rds": "{}"})).get("rds#nope")


def test_json_key_on_non_json_is_an_error() -> None:
    with pytest.raises(SecretError, match="not JSON"):
        AwsSecretsProvider(FakeAws({"rds": "plain"})).get("rds#k")


def test_aws_botocore_style_not_found_maps_to_secret_error() -> None:
    class ClientError(Exception):
        response: ClassVar[dict[str, Any]] = {"Error": {"Code": "ResourceNotFoundException"}}

    class Client:
        def get_secret_value(self, SecretId: str) -> None:
            raise ClientError()

    with pytest.raises(SecretError, match="was not found"):
        AwsSecretsProvider(Client()).get("db")


def test_aws_not_found_names_the_ref() -> None:
    with pytest.raises(SecretError, match="missing"):
        AwsSecretsProvider(FakeAws({})).get("missing")


def test_azure_returns_value_and_maps_not_found() -> None:
    provider = AzureKeyVaultProvider(FakeAzure({"db": "pw"}))
    assert provider.get("db") == "pw"
    with pytest.raises(SecretError, match="missing"):
        provider.get("missing")


def test_azure_selects_a_json_key() -> None:
    provider = AzureKeyVaultProvider(FakeAzure({"c": '{"a": "1"}'}))
    assert provider.get("c#a") == "1"


def test_gcp_uses_the_latest_version_path_and_maps_not_found() -> None:
    path = "projects/p1/secrets/db/versions/latest"
    provider = GcpSecretProvider(FakeGcp({path: "pw"}), "p1")
    assert provider.get("db") == "pw"
    with pytest.raises(SecretError, match="other"):
        provider.get("other")


def test_gcp_selects_a_json_key() -> None:
    path = "projects/p1/secrets/c/versions/latest"
    assert GcpSecretProvider(FakeGcp({path: '{"k": "v"}'}), "p1").get("c#k") == "v"


def test_other_failures_do_not_leak_the_message() -> None:
    class Client:
        def get_secret_value(self, SecretId: str) -> None:
            raise RuntimeError("token=hunter2")

    with pytest.raises(SecretError) as err:
        AwsSecretsProvider(Client()).get("db")
    assert "hunter2" not in str(err.value) and "db" in str(err.value)


def test_values_are_cached_until_the_ttl_expires() -> None:
    clock = Clock()
    client = FakeAws({"db": "v1"})
    provider = AwsSecretsProvider(client, ttl=300, clock=clock)
    assert provider.get("db") == "v1"
    client.values["db"] = "v2"
    clock.now = 299
    assert provider.get("db") == "v1" and client.calls == 1
    clock.now = 301
    assert provider.get("db") == "v2" and client.calls == 2


def test_azure_backend_requires_the_vault_url() -> None:
    with pytest.raises(SecretError, match="PEYTO_SECRETS_AZURE_VAULT_URL"):
        build_cloud_provider("azure", {})


def test_gcp_backend_requires_the_project() -> None:
    with pytest.raises(SecretError, match="PEYTO_SECRETS_GCP_PROJECT"):
        build_cloud_provider("gcp", {})


def test_bad_ttl_is_an_error() -> None:
    with pytest.raises(SecretError, match="PEYTO_SECRETS_TTL"):
        build_cloud_provider("aws", {"PEYTO_SECRETS_TTL": "soon"})


def test_missing_sdk_asks_for_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("boto3", "google.cloud", "azure.identity"):
        monkeypatch.setitem(__import__("sys").modules, module, None)  # None blocks the import
    env = {"PEYTO_SECRETS_AZURE_VAULT_URL": "https://v", "PEYTO_SECRETS_GCP_PROJECT": "p"}
    for backend in ("aws", "azure", "gcp"):
        with pytest.raises(SecretError, match=rf"install peyto\[secrets-{backend}\]"):
            build_provider({**env, "PEYTO_SECRETS": backend})
