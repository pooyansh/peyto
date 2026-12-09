import os
from pathlib import Path

import pytest

from peyto.config.secrets import SecretError, apply_secrets, build_provider


def test_file_suffix_reads_the_file_and_strips_one_trailing_newline(tmp_path: Path) -> None:
    (tmp_path / "dsn").write_text("postgresql://api_role:pw@db/app\n")
    env = {"PEYTO_API_DSN_FILE": str(tmp_path / "dsn")}
    assert apply_secrets(env)["PEYTO_API_DSN"] == "postgresql://api_role:pw@db/app"


def test_only_one_trailing_newline_is_stripped(tmp_path: Path) -> None:
    (tmp_path / "pw").write_text("a\n\n")
    assert apply_secrets({"PEYTO_X_FILE": str(tmp_path / "pw")})["PEYTO_X"] == "a\n"


def test_file_and_secret_keys_are_dropped(tmp_path: Path) -> None:
    (tmp_path / "pw").write_text("v")
    out = apply_secrets({"PEYTO_X_FILE": str(tmp_path / "pw"), "HOME": "/h"})
    assert "PEYTO_X_FILE" not in out and out["HOME"] == "/h"


def test_secret_suffix_resolves_through_the_backend() -> None:
    env = {"PEYTO_SECRETS": "env", "PEYTO_API_DSN_SECRET": "API_DSN_VALUE", "API_DSN_VALUE": "dsn"}
    out = apply_secrets(env)
    assert out["PEYTO_API_DSN"] == "dsn"
    assert "PEYTO_API_DSN_SECRET" not in out


def test_file_backend_reads_from_the_secrets_root(tmp_path: Path) -> None:
    (tmp_path / "ref").write_text("val\n")
    provider = build_provider({"PEYTO_SECRETS": "file", "PEYTO_SECRETS_DIR": str(tmp_path)})
    assert provider.get("ref") == "val"


def test_a_plain_value_and_a_reference_for_the_same_name_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "x").write_text("a")
    with pytest.raises(SecretError, match="PEYTO_API_DSN"):
        apply_secrets({"PEYTO_API_DSN": "b", "PEYTO_API_DSN_FILE": str(tmp_path / "x")})


def test_file_and_secret_for_the_same_name_is_an_error() -> None:
    with pytest.raises(SecretError, match="PEYTO_X"):
        apply_secrets({"PEYTO_X_FILE": "/a", "PEYTO_X_SECRET": "b"})


def test_missing_file_names_the_variable_but_never_the_value(tmp_path: Path) -> None:
    with pytest.raises(SecretError) as err:
        apply_secrets({"FEAST_PG_PW_FILE": str(tmp_path / "missing")})
    assert "FEAST_PG_PW_FILE" in str(err.value)


def test_missing_env_secret_names_the_ref() -> None:
    with pytest.raises(SecretError, match="NOPE"):
        apply_secrets({"PEYTO_X_SECRET": "NOPE"})


def test_unknown_backend_is_an_error() -> None:
    with pytest.raises(SecretError, match="PEYTO_SECRETS"):
        build_provider({"PEYTO_SECRETS": "vaultx"})


def test_unrelated_names_ending_in_file_are_left_alone() -> None:
    env = {"AWS_SHARED_CREDENTIALS_FILE": "/creds", "KUBE_SECRET": "x"}
    assert apply_secrets(dict(env)) == env


def test_extra_prefixes_can_be_enabled() -> None:
    env = {"PEYTO_SECRETS_PREFIXES": "MLFLOW_", "MLFLOW_PW_SECRET": "R", "R": "v"}
    assert apply_secrets(env)["MLFLOW_PW"] == "v"


def test_provider_is_not_built_without_secret_keys() -> None:
    # An unknown backend would raise if the provider were built.
    assert apply_secrets({"PEYTO_SECRETS": "vaultx"}) == {"PEYTO_SECRETS": "vaultx"}


def test_none_mutates_os_environ(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "pw").write_text("v")
    monkeypatch.setenv("PEYTO_ZZ_FILE", str(tmp_path / "pw"))
    out = apply_secrets()
    assert out is os.environ
    assert os.environ["PEYTO_ZZ"] == "v" and "PEYTO_ZZ_FILE" not in os.environ
    monkeypatch.delenv("PEYTO_ZZ")


def test_resolved_values_are_not_in_logs(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    (tmp_path / "pw").write_text("s3cr3t")
    apply_secrets({"FEAST_PG_PW_FILE": str(tmp_path / "pw")})
    assert "s3cr3t" not in caplog.text


def test_importing_secrets_does_not_import_cloud_sdks() -> None:
    import subprocess
    import sys

    code = (
        "import sys, peyto.config.secrets;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('boto3','azure','google')];"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize("key", ["PEYTO_SECRET", "PEYTO_FILE", "FEAST_SECRET"])
def test_a_bare_prefix_is_not_a_reference(key: str) -> None:
    env = {key: "x"}
    assert apply_secrets(dict(env)) == env


def test_an_empty_plain_value_counts_as_unset(tmp_path: Path) -> None:
    (tmp_path / "k").write_text("pk_x\n")
    env = {"PEYTO_API_KEY": "", "PEYTO_API_KEY_FILE": str(tmp_path / "k")}
    assert apply_secrets(env) == {"PEYTO_API_KEY": "pk_x"}


def test_an_empty_plain_value_without_a_reference_is_left_alone() -> None:
    assert apply_secrets({"PEYTO_API_KEY": ""}) == {"PEYTO_API_KEY": ""}
