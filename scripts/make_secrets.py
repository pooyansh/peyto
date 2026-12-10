"""Generate the local secrets and TLS material for the cloud rehearsal.

Run from the repository root::

    uv run python scripts/make_secrets.py [--out secrets] [--force]

One file per secret is written into the output directory (directory 0700; files 0644 where a
non-root container must read them, 0600 for the rest, see the mode rule in the source):
Postgres superuser and per-role passwords, one DSN per service login (``sslmode=require``), the
bootstrap admin key, the oauth2-proxy cookie secret, the Dex client secret, the shared secret
between Caddy and the console (``console_proxy_secret``), MinIO credentials
(the root login, plus a bucket-scoped login for MLflow in an AWS shared-credentials file), a
local CA and a server certificate per database and for Caddy. For the SSO of the cloud rehearsal
it also writes three demo users (viewer, approver, admin): plaintext passwords in
``demo_password_<user>`` (rehearsal only), their bcrypt hashes, and the complete Dex
configuration ``dex_config``, whose issuer and redirect URL carry the public HTTPS port
(``--https-port`` or ``PEYTO_HTTPS_PORT``, default 8443). Existing files are kept unless
``--force`` is given (which does not change the passwords of a database that already has a
volume, see docs/deploy.md); missing files are filled in and the derived files are rebuilt from the
stored values. Only file names are printed, never values.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import ipaddress
import json
import os
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

import bcrypt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

__all__ = [
    "APP_ROLES",
    "DB_SERVICES",
    "DEMO_USERS",
    "DSN_FILES",
    "FEATURE_ROLES",
    "main",
    "make_secrets",
]

APP_ROLES = (
    "api_role",
    "exp_role",
    "inf_role",
    "monitor_role",
    "serve_role",
    "console_role",
    "mlflow_role",
)
FEATURE_ROLES = ("feature_reader", "feature_loader", "feast", "feast_worker", "feast_serve")
MARQUEZ_ROLES = ("marquez_role",)

APP_DB = "forecast_app"
FEATURES_DB = "peyto_features"
MLFLOW_DB = "mlflow"
MARQUEZ_DB = "marquez"
PG_PORT = 5432

# Database service -> superuser password file.
DB_SERVICES = {
    "postgres": "postgres_password",
    "feast-db": "feast_db_password",
    "marquez-db": "marquez_db_password",
}

# DSN file -> (login, host, password file, database). The migrate DSNs use the superuser login.
DSN_FILES: dict[str, tuple[str, str, str, str]] = {
    "dsn_migrate_app": ("postgres", "postgres", "postgres_password", APP_DB),
    "dsn_migrate_features": ("postgres", "feast-db", "feast_db_password", FEATURES_DB),
    "dsn_api": ("api_role", "postgres", "role_password_api_role", APP_DB),
    "dsn_exp": ("exp_role", "postgres", "role_password_exp_role", APP_DB),
    "dsn_inf": ("inf_role", "postgres", "role_password_inf_role", APP_DB),
    "dsn_monitor": ("monitor_role", "postgres", "role_password_monitor_role", APP_DB),
    "dsn_monitor_api": ("api_role", "postgres", "role_password_api_role", APP_DB),
    "dsn_serve": ("serve_role", "postgres", "role_password_serve_role", APP_DB),
    "dsn_console": ("console_role", "postgres", "role_password_console_role", APP_DB),
    "dsn_features_reader": (
        "feature_reader",
        "feast-db",
        "role_password_feature_reader",
        FEATURES_DB,
    ),
    "dsn_features_loader": (
        "feature_loader",
        "feast-db",
        "role_password_feature_loader",
        FEATURES_DB,
    ),
    "dsn_mlflow_backend": ("mlflow_role", "postgres", "role_password_mlflow_role", MLFLOW_DB),
}
MLFLOW_DSN_SCHEME = "postgresql+psycopg2"  # mlflow's SQLAlchemy driver

CA_NAME = "ca"
SECRET_BYTES = 32
KEY_HEX_BYTES = 32  # 64 hex characters after the "pk_" prefix
CERT_DAYS = 825
CA_DAYS = 3650
DIR_MODE = 0o700
FILE_MODE = 0o600
MINIO_USER = "peyto-minio"
MINIO_MLFLOW_USER = "peyto-mlflow"  # scoped to the mlflow bucket by minio-init

# SSO of the cloud rehearsal: the public name Caddy serves, the Dex client, and the demo users
# (name, identity-provider group). The group names are the defaults of the console's role mapping.
PUBLIC_HOST = "peyto.localhost"
DEFAULT_HTTPS_PORT = 8443
OIDC_CLIENT_ID = "peyto"
DEMO_USERS = (
    ("viewer", "peyto-viewer"),
    ("approver", "peyto-approver"),
    ("admin", "peyto-admin"),
)
DEMO_PASSWORD_BYTES = 16
BCRYPT_ROUNDS = 10
# Modes. Compose bind-mounts a secret with the host file's mode and owner, and the peyto services
# (uid 10001), Dex, oauth2-proxy and the database images run as other users than the host user,
# so on a Linux host the files they read must be world-readable. The secrets directory itself is
# 0700 and owned by the host user, and that is what keeps other host users out. Only files no
# container reads as a non-root user stay 0600: the CA key (never mounted), the demo passwords
# and their hashes (only the finished dex_config is mounted) and the TLS private keys (read by
# root: the Postgres shim copies them, Caddy runs as root).
PRIVATE_PREFIXES = ("demo_password_", "demo_hash_")
PRIVATE_SUFFIXES = (".key",)
SHARED_MODE = 0o644


FORCE_WARNING = (
    "warning: --force rotates the database superuser passwords and marquez_role, which Postgres "
    "only applies when it initialises an empty volume. On a stack that already has data, run "
    "`docker compose ... down -v` (this deletes the data) or ALTER ROLE by hand; see "
    "docs/deploy.md, 'Rotating with --force'."
)


def _write(path: Path, data: bytes | str, mode: int | None = None) -> None:
    """Atomically write ``data`` to ``path`` with ``mode`` (the rule for its name by default)."""
    raw = data.encode() if isinstance(data, str) else data
    mode = _mode_of(path.name) if mode is None else mode
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
    tmp.chmod(mode)
    os.replace(tmp, path)


def _mode_of(name: str) -> int:
    """0600 for the files no non-root container reads, else 0644 (see the comment above)."""
    if name.startswith(PRIVATE_PREFIXES) or name.endswith(PRIVATE_SUFFIXES):
        return FILE_MODE
    return SHARED_MODE


def _apply_modes(out: Path) -> None:
    """Bring every file to its mode, so a directory made by an older version is fixed too."""
    for path in out.iterdir():
        if path.is_file():
            path.chmod(_mode_of(path.name))


class _Generator:
    """Writes the secret files, remembering what it did (names only)."""

    def __init__(self, out: Path, force: bool) -> None:
        self.out = out
        self.force = force
        self.report: list[str] = []

    def path(self, name: str) -> Path:
        return self.out / name

    def secret(self, name: str, value: str) -> None:
        """Write a secret unless it exists (or ``--force`` rotates it)."""
        path = self.path(name)
        if path.exists() and not self.force:
            return
        _write(path, value)
        self.report.append(f"wrote {name}")

    def read(self, name: str) -> str:
        return self.path(name).read_text().strip()

    def derived(self, name: str, content: str) -> None:
        """Write a derived file only when its content differs."""
        path = self.path(name)
        if path.exists() and path.read_text() == content:
            return
        _write(path, content)
        self.report.append(f"wrote {name}")


def _dsn(scheme: str, user: str, password: str, host: str, database: str) -> str:
    return (
        f"{scheme}://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{PG_PORT}/{database}?sslmode=require"
    )


def _new_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _make_ca() -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = _new_key()
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name("peyto local CA"))
        .issuer_name(_name("peyto local CA"))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=CA_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    return key, cert


def _make_server_cert(
    service: str,
    ca_key: ec.EllipticCurvePrivateKey,
    ca_cert: x509.Certificate,
    extra_names: Sequence[str] = (),
) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = _new_key()
    now = dt.datetime.now(dt.UTC)
    ca_ski = ca_cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value
    sans: list[x509.GeneralName] = [
        x509.DNSName(name) for name in dict.fromkeys([service, *extra_names, "localhost"])
    ]
    sans.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name(service))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=CERT_DAYS))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    return key, cert


def _write_tls(gen: _Generator) -> None:
    ca_crt, ca_key_name = f"{CA_NAME}.crt", f"{CA_NAME}.key"
    present = gen.path(ca_crt).exists() and gen.path(ca_key_name).exists()
    stale = False
    if present and not gen.force:
        old = x509.load_pem_x509_certificate(gen.path(ca_crt).read_bytes())
        try:
            old.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)
        except x509.ExtensionNotFound:
            stale = True
            gen.report.append(
                f"regenerating {ca_crt}: the existing CA has no key identifiers (strict "
                "verifiers reject it); every server certificate is reissued under the new CA"
            )
    ca_rebuilt = gen.force or not present or stale
    if ca_rebuilt:
        ca_key, ca_cert = _make_ca()
        _write(gen.path(ca_key_name), _key_pem(ca_key))
        _write(gen.path(ca_crt), ca_cert.public_bytes(serialization.Encoding.PEM))
        gen.report.extend([f"wrote {ca_key_name}", f"wrote {ca_crt}"])
    else:
        ca_cert = x509.load_pem_x509_certificate(gen.path(ca_crt).read_bytes())
        loaded = serialization.load_pem_private_key(gen.path(ca_key_name).read_bytes(), None)
        if not isinstance(loaded, ec.EllipticCurvePrivateKey):
            raise TypeError(f"{ca_key_name} is not an EC private key")
        ca_key = loaded
    # Caddy's certificate for the public name, signed by the same CA (oauth2-proxy trusts ca.crt).
    leaves: dict[str, tuple[str, ...]] = {s: () for s in DB_SERVICES}
    leaves["caddy"] = (PUBLIC_HOST,)
    for service, names in leaves.items():
        crt, key_name = f"{service}.crt", f"{service}.key"
        complete = gen.path(crt).exists() and gen.path(key_name).exists()
        if complete and not ca_rebuilt and not gen.force:
            continue
        key, cert = _make_server_cert(service, ca_key, ca_cert, names)
        _write(gen.path(key_name), _key_pem(key))
        _write(gen.path(crt), cert.public_bytes(serialization.Encoding.PEM))
        gen.report.extend([f"wrote {key_name}", f"wrote {crt}"])


def _hash_matches(password: bytes, stored: bytes) -> bool:
    """True when ``stored`` is a bcrypt hash of ``password``; a malformed hash is stale."""
    try:
        return bcrypt.checkpw(password, stored)
    except ValueError:  # not a bcrypt hash (truncated or hand-edited file)
        return False


def _demo_hash(gen: _Generator, user: str) -> str:
    """The bcrypt hash of a demo user's password; kept while it still matches the password."""
    password = gen.read(f"demo_password_{user}").encode()
    name = f"demo_hash_{user}"
    path = gen.path(name)
    if path.exists() and _hash_matches(password, path.read_bytes().strip()):
        return path.read_text().strip()
    hashed = bcrypt.hashpw(password, bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode()
    _write(path, hashed)
    gen.report.append(f"wrote {name}")
    return hashed


def _dex_config(gen: _Generator, https_port: int) -> str:
    """Static Dex configuration: one OIDC client for oauth2-proxy and the demo users.

    Built as a dict and written with ``json.dumps``: JSON is valid YAML, and it quotes every
    value (bcrypt hashes hold ``$``).
    """
    origin = f"https://{PUBLIC_HOST}:{https_port}"
    config = {
        "issuer": f"{origin}/dex",
        "storage": {"type": "memory"},
        "web": {"http": "0.0.0.0:5556"},
        "telemetry": {"http": "0.0.0.0:5558"},
        "oauth2": {"skipApprovalScreen": True},
        "enablePasswordDB": True,
        "staticClients": [
            {
                "id": OIDC_CLIENT_ID,
                "name": OIDC_CLIENT_ID,
                "secret": gen.read("dex_client_secret"),
                "redirectURIs": [f"{origin}/oauth2/callback"],
            }
        ],
        "staticPasswords": [
            {
                "email": f"{user}@{PUBLIC_HOST}",
                "username": user,
                "userID": f"peyto-demo-{user}",
                "hash": _demo_hash(gen, user),
                "groups": [group],
            }
            for user, group in DEMO_USERS
        ],
    }
    header = (
        "# Generated by scripts/make_secrets.py. Holds the client secret and the password hashes."
    )
    return f"{header}\n{json.dumps(config, indent=2)}\n"


def make_secrets(out: Path, force: bool = False, https_port: int = DEFAULT_HTTPS_PORT) -> list[str]:
    """Create or complete the secrets directory.

    Args:
        out: Target directory (created with mode 0700).
        force: Rotate every secret and certificate instead of keeping existing files.
        https_port: Public HTTPS port of Caddy; part of the Dex issuer and redirect URL.

    Returns:
        Report lines naming the files written (never their contents).
    """
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(DIR_MODE)
    gen = _Generator(out, force)

    for name in DB_SERVICES.values():
        gen.secret(name, secrets.token_urlsafe(SECRET_BYTES))
    for role in (*APP_ROLES, *FEATURE_ROLES, *MARQUEZ_ROLES):
        gen.secret(f"role_password_{role}", secrets.token_urlsafe(SECRET_BYTES))

    gen.secret("bootstrap_admin_key", "pk_" + secrets.token_hex(KEY_HEX_BYTES))
    gen.secret("scheduler_api_key", "pk_" + secrets.token_hex(KEY_HEX_BYTES))
    # Optional alert webhook URL: an empty file keeps alerts "recorded only"; never rotated.
    if not gen.path("alert_webhook").exists():
        _write(gen.path("alert_webhook"), "")
        gen.report.append("wrote alert_webhook")
    gen.secret(
        "oauth2_proxy_cookie_secret",
        base64.urlsafe_b64encode(secrets.token_bytes(SECRET_BYTES)).decode(),
    )
    gen.secret("dex_client_secret", secrets.token_urlsafe(SECRET_BYTES))
    # Shared by Caddy and the console only: proves a console request came through Caddy.
    gen.secret("console_proxy_secret", secrets.token_urlsafe(SECRET_BYTES))
    for user, _ in DEMO_USERS:
        gen.secret(f"demo_password_{user}", secrets.token_urlsafe(DEMO_PASSWORD_BYTES))
    gen.secret("minio_root_user", MINIO_USER)
    gen.secret("minio_root_password", secrets.token_urlsafe(SECRET_BYTES))
    gen.secret("minio_mlflow_user", MINIO_MLFLOW_USER)
    gen.secret("minio_mlflow_password", secrets.token_urlsafe(SECRET_BYTES))

    for name, (user, host, password_file, database) in DSN_FILES.items():
        scheme = MLFLOW_DSN_SCHEME if name == "dsn_mlflow_backend" else "postgresql"
        gen.derived(name, _dsn(scheme, user, gen.read(password_file), host, database))
    gen.derived(
        "minio_aws_credentials",
        "[default]\n"
        f"aws_access_key_id = {gen.read('minio_mlflow_user')}\n"
        f"aws_secret_access_key = {gen.read('minio_mlflow_password')}\n",
    )

    gen.derived("dex_config", _dex_config(gen, https_port))

    _write_tls(gen)
    _apply_modes(out)
    return gen.report


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; prints the names of the files it wrote."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=Path("secrets"), help="output directory")
    parser.add_argument("--force", action="store_true", help="rotate existing secrets")
    parser.add_argument(
        "--https-port",
        type=int,
        default=int(os.environ.get("PEYTO_HTTPS_PORT", DEFAULT_HTTPS_PORT)),
        help="public HTTPS port of Caddy (default: $PEYTO_HTTPS_PORT or 8443)",
    )
    args = parser.parse_args(argv)
    if args.force:
        print(FORCE_WARNING, file=sys.stderr)
    report = make_secrets(args.out, force=args.force, https_port=args.https_port)
    for line in report:
        print(line)
    print(f"{len(report)} file(s) written in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
