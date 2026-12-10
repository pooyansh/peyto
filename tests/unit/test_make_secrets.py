"""Unit tests for scripts/make_secrets.py (formats, modes, idempotence, certificates)."""

from __future__ import annotations

import base64
import re
import stat
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import bcrypt
import pytest
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import make_secrets as ms

KEY_RE = re.compile(r"^pk_[0-9a-f]{64}$")
COMPOSE_SERVICES = ("postgres", "feast-db", "marquez-db")


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One generated secrets directory shared by the tests that only read it."""
    target = tmp_path_factory.mktemp("generated") / "secrets"
    ms.make_secrets(target)
    return target


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """A fresh secrets directory for the tests that change it."""
    target = tmp_path / "secrets"
    ms.make_secrets(target)
    return target


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def test_bootstrap_key_matches_api_key_format(generated: Path) -> None:
    assert KEY_RE.match((generated / "bootstrap_admin_key").read_text())


def test_cookie_secret_decodes_to_32_bytes(generated: Path) -> None:
    raw = (generated / "oauth2_proxy_cookie_secret").read_text()
    assert len(base64.urlsafe_b64decode(raw)) == 32


def test_every_role_has_a_password_file(generated: Path) -> None:
    roles = (*ms.APP_ROLES, *ms.FEATURE_ROLES, "marquez_role")
    for role in roles:
        assert (generated / f"role_password_{role}").read_text()
    for name in ("postgres_password", "feast_db_password", "marquez_db_password"):
        assert (generated / name).read_text()


@pytest.mark.parametrize(
    ("name", "user", "host", "database"),
    [
        ("dsn_api", "api_role", "postgres", "forecast_app"),
        ("dsn_exp", "exp_role", "postgres", "forecast_app"),
        ("dsn_serve", "serve_role", "postgres", "forecast_app"),
        ("dsn_console", "console_role", "postgres", "forecast_app"),
        ("dsn_migrate_app", "postgres", "postgres", "forecast_app"),
        ("dsn_migrate_features", "postgres", "feast-db", "peyto_features"),
        ("dsn_features_loader", "feature_loader", "feast-db", "peyto_features"),
    ],
)
def test_dsn_names_user_host_database_and_requires_ssl(
    generated: Path, name: str, user: str, host: str, database: str
) -> None:
    parts = urlsplit((generated / name).read_text())
    assert parts.scheme == "postgresql"
    assert unquote(parts.username or "") == user
    assert parts.hostname == host
    assert parts.path == f"/{database}"
    assert parse_qs(parts.query) == {"sslmode": ["require"]}


def test_dsn_password_is_the_stored_url_encoded_password(out: Path) -> None:
    (out / "role_password_api_role").write_text("p@ss/w:rd#1")
    ms.make_secrets(out)
    parts = urlsplit((out / "dsn_api").read_text())
    assert unquote(parts.password or "") == "p@ss/w:rd#1"
    assert parts.hostname == "postgres"


def test_mlflow_dsn_uses_the_psycopg2_driver(generated: Path) -> None:
    assert (
        (generated / "dsn_mlflow_backend")
        .read_text()
        .startswith("postgresql+psycopg2://mlflow_role:")
    )


def test_minio_aws_credentials_file_holds_the_mlflow_login_not_the_root(generated: Path) -> None:
    text = (generated / "minio_aws_credentials").read_text()
    assert text.startswith("[default]\n")
    assert f"aws_access_key_id = {(generated / 'minio_mlflow_user').read_text()}\n" in text
    assert f"aws_secret_access_key = {(generated / 'minio_mlflow_password').read_text()}\n" in text
    assert (generated / "minio_root_password").read_text() not in text
    assert (generated / "minio_mlflow_user").read_text() != (
        generated / "minio_root_user"
    ).read_text()


@pytest.mark.parametrize("service", COMPOSE_SERVICES)
def test_server_certificate_verifies_against_ca_with_service_sans(
    generated: Path, service: str
) -> None:
    ca = x509.load_pem_x509_certificate((generated / "ca.crt").read_bytes())
    cert = x509.load_pem_x509_certificate((generated / f"{service}.crt").read_bytes())
    cert.verify_directly_issued_by(ca)
    ca_public = ca.public_key()
    assert isinstance(ca_public, ec.EllipticCurvePublicKey)
    sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {service, "localhost"} <= set(sans.get_values_for_type(x509.DNSName))
    assert (generated / f"{service}.key").read_bytes().startswith(b"-----BEGIN PRIVATE KEY-----")


PRIVATE = ("ca.key", "caddy.key", "postgres.key", "feast-db.key", "marquez-db.key")


def test_directory_is_0700_and_mounted_files_are_readable_by_other_container_users(
    generated: Path,
) -> None:
    assert stat.S_IMODE(generated.stat().st_mode) == 0o700
    for path in generated.iterdir():
        private = path.name in PRIVATE or path.name.startswith(("demo_password_", "demo_hash_"))
        wanted = 0o600 if private else 0o644
        assert stat.S_IMODE(path.stat().st_mode) == wanted, path.name


@pytest.mark.parametrize(
    "name",
    [
        "dsn_api",
        "role_password_api_role",
        "bootstrap_admin_key",
        "scheduler_api_key",
        "alert_webhook",
        "postgres_password",
        "minio_aws_credentials",
        "ca.crt",
        "dex_config",
    ],
)
def test_files_the_peyto_services_and_databases_read_are_0644(generated: Path, name: str) -> None:
    assert stat.S_IMODE((generated / name).stat().st_mode) == 0o644


def test_modes_of_an_older_directory_are_brought_in_line_on_the_next_run(out: Path) -> None:
    (out / "dsn_api").chmod(0o600)
    (out / "demo_password_admin").chmod(0o644)
    assert ms.make_secrets(out) == []
    assert stat.S_IMODE((out / "dsn_api").stat().st_mode) == 0o644
    assert stat.S_IMODE((out / "demo_password_admin").stat().st_mode) == 0o600


def _dex(out: Path) -> dict[str, Any]:
    loaded = yaml.safe_load((out / "dex_config").read_text())
    assert isinstance(loaded, dict)
    return loaded


def test_dex_config_has_one_client_and_a_demo_user_per_role(generated: Path) -> None:
    config = _dex(generated)
    assert config["issuer"] == "https://peyto.localhost:8443/dex"
    (client,) = config["staticClients"]
    assert client["secret"] == (generated / "dex_client_secret").read_text()
    assert client["redirectURIs"] == ["https://peyto.localhost:8443/oauth2/callback"]
    users = {u["username"]: u for u in config["staticPasswords"]}
    assert {n: u["groups"] for n, u in users.items()} == {
        "viewer": ["peyto-viewer"],
        "approver": ["peyto-approver"],
        "admin": ["peyto-admin"],
    }
    for name, user in users.items():
        password = (generated / f"demo_password_{name}").read_text().encode()
        assert bcrypt.checkpw(password, user["hash"].encode())
        assert user["email"] == f"{name}@peyto.localhost"


def test_dex_issuer_follows_the_public_port_and_hashes_stay_stable(out: Path) -> None:
    hashes = {u["username"]: u["hash"] for u in _dex(out)["staticPasswords"]}
    report = ms.make_secrets(out, https_port=18443)
    assert report == ["wrote dex_config"]
    config = _dex(out)
    assert config["issuer"] == "https://peyto.localhost:18443/dex"
    assert config["staticClients"][0]["redirectURIs"] == [
        "https://peyto.localhost:18443/oauth2/callback"
    ]
    assert {u["username"]: u["hash"] for u in config["staticPasswords"]} == hashes


@pytest.mark.parametrize("garbage", ["", "not-a-bcrypt-hash", "$2b$10$short"])
def test_a_malformed_demo_hash_is_regenerated_instead_of_crashing(out: Path, garbage: str) -> None:
    (out / "demo_hash_viewer").write_text(garbage)
    report = ms.make_secrets(out)
    assert "wrote demo_hash_viewer" in report
    password = (out / "demo_password_viewer").read_bytes().strip()
    assert bcrypt.checkpw(password, (out / "demo_hash_viewer").read_bytes().strip())


def test_caddy_certificate_names_the_public_host_and_chains_to_the_ca(generated: Path) -> None:
    ca = x509.load_pem_x509_certificate((generated / "ca.crt").read_bytes())
    cert = x509.load_pem_x509_certificate((generated / "caddy.crt").read_bytes())
    cert.verify_directly_issued_by(ca)
    sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "peyto.localhost" in sans.get_values_for_type(x509.DNSName)


def test_second_run_changes_nothing(out: Path) -> None:
    before = _snapshot(out)
    mtimes = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    report = ms.make_secrets(out)
    assert report == []
    assert _snapshot(out) == before
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == mtimes


def test_force_rotates_everything(out: Path) -> None:
    before = _snapshot(out)
    ms.make_secrets(out, force=True)
    after = _snapshot(out)
    assert after.keys() == before.keys()
    for name in ("postgres_password", "bootstrap_admin_key", "dex_client_secret", "ca.crt"):
        assert after[name] != before[name]
    assert after["dsn_api"] != before["dsn_api"]


def test_missing_password_is_filled_in_and_dsn_follows(out: Path) -> None:
    before = _snapshot(out)
    (out / "role_password_serve_role").unlink()
    ms.make_secrets(out)
    after = _snapshot(out)
    assert after["role_password_serve_role"] != b""
    assert after["dsn_serve"] != before["dsn_serve"]
    assert after["dsn_api"] == before["dsn_api"]


def test_missing_server_certificate_is_reissued_under_the_same_ca(out: Path) -> None:
    before = _snapshot(out)
    (out / "feast-db.crt").unlink()
    ms.make_secrets(out)
    after = _snapshot(out)
    assert after["ca.crt"] == before["ca.crt"]
    assert after["postgres.crt"] == before["postgres.crt"]
    ca = x509.load_pem_x509_certificate(after["ca.crt"])
    x509.load_pem_x509_certificate(after["feast-db.crt"]).verify_directly_issued_by(ca)


def test_missing_ca_reissues_every_server_certificate(out: Path) -> None:
    (out / "ca.key").unlink()
    ms.make_secrets(out)
    ca = x509.load_pem_x509_certificate((out / "ca.crt").read_bytes())
    for service in COMPOSE_SERVICES:
        x509.load_pem_x509_certificate(
            (out / f"{service}.crt").read_bytes()
        ).verify_directly_issued_by(ca)


def test_cli_prints_file_names_but_no_secret_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "s"
    assert ms.main(["--out", str(target)]) == 0
    shown = capsys.readouterr().out
    assert "bootstrap_admin_key" in shown
    for path in target.iterdir():
        content = path.read_text().strip()
        if content and path.suffix not in {".crt", ".key"}:
            assert content not in shown


def test_scheduler_key_has_the_api_key_format_and_differs_from_the_admin_key(
    generated: Path,
) -> None:
    scheduler = (generated / "scheduler_api_key").read_text()
    assert KEY_RE.match(scheduler)
    assert scheduler != (generated / "bootstrap_admin_key").read_text()


def test_alert_webhook_starts_empty_and_a_set_url_survives_force(out: Path) -> None:
    hook = out / "alert_webhook"
    assert hook.read_text() == ""
    hook.write_text("https://hooks.example/abc")
    ms.make_secrets(out, force=True)
    assert hook.read_text() == "https://hooks.example/abc"


def _ext(cert: x509.Certificate, kind: type[Any]) -> Any:
    return cert.extensions.get_extension_for_class(kind)


def test_ca_and_leaves_carry_key_identifiers_and_strict_constraints(generated: Path) -> None:
    ca = x509.load_pem_x509_certificate((generated / "ca.crt").read_bytes())
    ca_ski = _ext(ca, x509.SubjectKeyIdentifier).value
    basic = _ext(ca, x509.BasicConstraints)
    assert basic.critical and basic.value.ca and basic.value.path_length == 0
    usage = _ext(ca, x509.KeyUsage)
    assert usage.critical and usage.value.key_cert_sign
    for service in (*COMPOSE_SERVICES, "caddy"):
        leaf = x509.load_pem_x509_certificate((generated / f"{service}.crt").read_bytes())
        assert _ext(leaf, x509.AuthorityKeyIdentifier).value.key_identifier == ca_ski.digest
        assert _ext(leaf, x509.SubjectKeyIdentifier).value != ca_ski
        assert not _ext(leaf, x509.BasicConstraints).value.ca
        leaf_usage = _ext(leaf, x509.KeyUsage)
        assert leaf_usage.critical and leaf_usage.value.digital_signature
        assert not leaf_usage.value.key_cert_sign


def test_a_ca_without_key_identifiers_is_regenerated_with_a_message(out: Path) -> None:
    ca = x509.load_pem_x509_certificate((out / "ca.crt").read_bytes())
    key = ec.generate_private_key(ec.SECP256R1())
    old = (
        x509.CertificateBuilder()
        .subject_name(ca.subject)
        .issuer_name(ca.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(ca.not_valid_before_utc)
        .not_valid_after(ca.not_valid_after_utc)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    (out / "ca.crt").write_bytes(old.public_bytes(serialization.Encoding.PEM))
    before = _snapshot(out)
    report = ms.make_secrets(out)
    assert any("no key identifiers" in line for line in report)
    after = _snapshot(out)
    assert after["ca.crt"] != before["ca.crt"]
    new_ca = x509.load_pem_x509_certificate(after["ca.crt"])
    _ext(new_ca, x509.SubjectKeyIdentifier)
    for service in (*COMPOSE_SERVICES, "caddy"):
        assert after[f"{service}.crt"] != before[f"{service}.crt"]
        x509.load_pem_x509_certificate(after[f"{service}.crt"]).verify_directly_issued_by(new_ca)
    assert after["dsn_api"] == before["dsn_api"]  # passwords are not rotated


def test_force_prints_the_warning_about_database_passwords_and_a_plain_run_does_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "s"
    ms.main(["--out", str(target)])
    assert "--force" not in capsys.readouterr().err
    ms.main(["--out", str(target), "--force"])
    err = capsys.readouterr().err
    assert "empty volume" in err and "down -v" in err and "ALTER ROLE" in err


def test_console_proxy_secret_is_generated_and_survives_a_plain_rerun(out: Path) -> None:
    value = (out / "console_proxy_secret").read_text()
    assert len(value) >= 32 and value == value.strip()  # no newline: Caddy reads the file as is
    ms.make_secrets(out)
    assert (out / "console_proxy_secret").read_text() == value
