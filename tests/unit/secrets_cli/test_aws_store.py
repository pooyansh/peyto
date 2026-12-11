"""--store aws: Secrets Manager through an injected client; values only from the SSO session."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from peyto.deploy.config import load_config
from peyto.deploy.render import render
from peyto.secrets_cli import cli
from peyto.secrets_cli.catalog import aws_secret_names, ensure_aws_secrets
from peyto.secrets_cli.stores import AwsStore, StoreError

ROOT = Path(__file__).resolve().parents[3]
AWS_CFG = ROOT / "deploy" / "examples" / "aws.peyto.deploy.yaml"
PREFIX = "peyto/prod/"


class NotFound(Exception):
    response: ClassVar[dict[str, Any]] = {"Error": {"Code": "ResourceNotFoundException"}}


class AccessDenied(Exception):
    """What an expired SSO session looks like; the message must never reach the output."""


class FakeSecretsManager:
    """Secrets exist (created by OpenTofu) but have no value until put."""

    def __init__(self, names: list[str]) -> None:
        self.values: dict[str, str | None] = {n: None for n in names}

    def get_secret_value(self, SecretId: str) -> dict[str, str]:
        value = self.values.get(SecretId)
        if value is None:
            raise NotFound()
        return {"SecretString": value}

    def put_secret_value(self, SecretId: str, SecretString: str) -> dict[str, Any]:
        if SecretId not in self.values:
            raise NotFound()
        self.values[SecretId] = SecretString
        return {}


def _tfvars() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(render(load_config(AWS_CFG))["terraform.tfvars.json"])
    return doc


def _rendered_names() -> list[str]:
    tfvars = _tfvars()
    return [tfvars["secret_prefix"] + n for n in tfvars["secret_names"]]


def _outputs(tmp_path: Path, app: str = "app.db", features: str = "f.db") -> Path:
    path = tmp_path / "outputs.json"
    path.write_text(
        json.dumps(
            {
                "app_db_address": {"value": app, "sensitive": False},
                "features_db_address": {"value": features, "sensitive": False},
            }
        )
    )
    return path


def _serve_disabled(tmp_path: Path) -> Path:
    text = AWS_CFG.read_text().replace("services:\n", "services:\n  serve: {enabled: false}\n", 1)
    path = tmp_path / "noserve.peyto.deploy.yaml"
    path.write_text(text)
    return path


@pytest.mark.parametrize("serve_enabled", [True, False])
def test_the_catalog_names_equal_the_secret_slots_the_renderer_asks_for(
    serve_enabled: bool, tmp_path: Path
) -> None:
    config = AWS_CFG if serve_enabled else _serve_disabled(tmp_path)
    rendered = json.loads(render(load_config(config))["terraform.tfvars.json"])
    assert list(aws_secret_names(serve_enabled=serve_enabled)) == rendered["secret_names"]
    assert ("dsn_serve" in rendered["secret_names"]) is serve_enabled


def test_init_and_list_follow_a_deployment_without_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _serve_disabled(tmp_path)
    rendered = json.loads(render(load_config(config))["terraform.tfvars.json"])
    client = FakeSecretsManager([PREFIX + n for n in rendered["secret_names"]])  # no dsn_serve slot
    monkeypatch.setattr(cli, "aws_client", lambda region: client)
    assert cli.main(["-c", str(config), "init", "--tofu-outputs", str(_outputs(tmp_path))]) == 0
    assert all(v is not None for v in client.values.values())
    capsys.readouterr()
    assert cli.main(["-c", str(config), "list"]) == 0
    listing = capsys.readouterr().out
    assert "dsn_serve" not in listing and "present  dsn_api" in listing


def test_aws_init_fills_exactly_the_slots_the_module_created() -> None:
    client = FakeSecretsManager(_rendered_names())
    store = AwsStore(client, PREFIX)
    ensure_aws_secrets(store, app_host="app.db", features_host="features.db")
    assert all(v is not None for v in client.values.values())
    dsn = client.values["peyto/prod/dsn_api"]
    assert dsn is not None and dsn.startswith("postgresql://api_role:")
    assert "@app.db:5432/forecast_app?sslmode=require" in dsn
    loader = client.values["peyto/prod/dsn_features_loader"]  # the `load` one-shot
    assert loader is not None and loader.startswith("postgresql://feature_loader:")
    assert "@features.db:5432/peyto_features?sslmode=require" in loader
    mlflow = client.values["peyto/prod/dsn_mlflow_backend"]
    assert mlflow is not None and mlflow.startswith("postgresql+psycopg2://mlflow_role:")


def test_the_dsn_password_is_the_stored_role_password() -> None:
    client = FakeSecretsManager(_rendered_names())
    ensure_aws_secrets(AwsStore(client, PREFIX), app_host="a", features_host="f")
    password = client.values["peyto/prod/role_password_api_role"]
    assert password and f"api_role:{password}@a:5432/" in (
        client.values["peyto/prod/dsn_api"] or ""
    )
    assert (client.values["peyto/prod/bootstrap_admin_key"] or "").startswith("pk_")


def test_a_second_run_keeps_every_value() -> None:
    client = FakeSecretsManager(_rendered_names())
    store = AwsStore(client, PREFIX)
    ensure_aws_secrets(store, app_host="a", features_host="f")
    before = dict(client.values)
    assert ensure_aws_secrets(store, app_host="a", features_host="f") == []
    assert client.values == before


def test_force_rotates_the_passwords_and_the_dsns_that_carry_them() -> None:
    client = FakeSecretsManager(_rendered_names())
    store = AwsStore(client, PREFIX)
    ensure_aws_secrets(store, app_host="a", features_host="f")
    before = dict(client.values)
    ensure_aws_secrets(store, app_host="a", features_host="f", force=True)
    assert client.values["peyto/prod/dsn_api"] != before["peyto/prod/dsn_api"]
    assert (
        client.values["peyto/prod/role_password_api_role"]
        != before["peyto/prod/role_password_api_role"]
    )


def test_a_slot_the_module_did_not_create_is_an_error_naming_it() -> None:
    store = AwsStore(FakeSecretsManager([]), PREFIX)
    with pytest.raises(StoreError, match="peyto/prod/") as caught:
        ensure_aws_secrets(store, app_host="a", features_host="f")
    assert "tofu apply" in str(caught.value)


def test_a_failing_session_is_reported_by_type_never_by_message() -> None:
    class Denied:
        def get_secret_value(self, SecretId: str) -> dict[str, str]:
            raise AccessDenied("token pk_deadbeef expired")

    with pytest.raises(StoreError) as caught:
        AwsStore(Denied(), PREFIX).get("dsn_api")
    assert "AccessDenied" in str(caught.value) and "pk_deadbeef" not in str(caught.value)


def test_names_lists_only_the_slots_that_hold_a_value() -> None:
    client = FakeSecretsManager(_rendered_names())
    store = AwsStore(client, PREFIX, known=aws_secret_names())
    assert store.names() == []
    store.put("dsn_api", "x")
    assert store.names() == ["dsn_api"]
    assert store.label == "Secrets Manager peyto/prod/*"


def test_init_reads_hosts_from_tofu_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = FakeSecretsManager(_rendered_names())
    regions: list[str] = []

    def fake_client(region: str) -> FakeSecretsManager:
        regions.append(region)
        return client

    monkeypatch.setattr(cli, "aws_client", fake_client)
    argv = ["-c", str(AWS_CFG), "init", "--tofu-outputs", str(_outputs(tmp_path, "app.db", "f.db"))]
    assert cli.main(argv) == 0
    assert regions == ["ca-central-1"]
    assert "@app.db:5432/mlflow?sslmode=require" in (
        client.values["peyto/prod/dsn_mlflow_backend"] or ""
    )
    assert "@f.db:5432/peyto_features" in (client.values["peyto/prod/dsn_features_loader"] or "")
    assert "postgresql://" not in capsys.readouterr().out


def test_init_without_tofu_outputs_says_what_is_needed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "aws_client", lambda region: FakeSecretsManager([]))
    assert cli.main(["-c", str(AWS_CFG), "init"]) == 2
    assert "--tofu-outputs" in capsys.readouterr().err


def test_a_tofu_output_that_is_missing_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "aws_client", lambda region: FakeSecretsManager([]))
    path = tmp_path / "outputs.json"
    path.write_text(json.dumps({"app_db_address": {"value": "a"}}))
    assert cli.main(["-c", str(AWS_CFG), "init", "--tofu-outputs", str(path)]) == 2
    assert "features_db_address" in capsys.readouterr().err


def test_list_reports_present_and_missing_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = FakeSecretsManager(_rendered_names())
    client.values["peyto/prod/dsn_api"] = "x"
    monkeypatch.setattr(cli, "aws_client", lambda region: client)
    assert cli.main(["-c", str(AWS_CFG), "list"]) == 1
    out = capsys.readouterr().out
    assert "present  dsn_api" in out and "missing  dsn_exp" in out


def test_exec_is_refused_for_aws(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "aws_client", lambda region: FakeSecretsManager([]))
    assert cli.main(["-c", str(AWS_CFG), "exec", "--", "true"]) == 2
    assert "services read Secrets Manager themselves" in capsys.readouterr().err


def test_a_bare_string_tofu_output_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "aws_client", lambda region: FakeSecretsManager([]))
    path = tmp_path / "outputs.json"
    path.write_text(json.dumps({"app_db_address": "app.db", "features_db_address": "f.db"}))
    assert cli.main(["-c", str(AWS_CFG), "init", "--tofu-outputs", str(path)]) == 2
    err = capsys.readouterr().err
    assert "lack a value for app_db_address" in err and "Traceback" not in err


def test_a_binary_secret_is_an_error_naming_the_slot_not_an_empty_one() -> None:
    class Binary:
        def get_secret_value(self, SecretId: str) -> dict[str, bytes]:
            return {"SecretBinary": b"\x00\x01"}

    with pytest.raises(StoreError, match="peyto/prod/dsn_api holds a binary value") as caught:
        AwsStore(Binary(), PREFIX).get("dsn_api")
    assert "SecretString" in str(caught.value)
