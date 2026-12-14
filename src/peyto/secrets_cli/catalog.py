"""What secrets a deployment has and how they are made.

``ensure_local_secrets`` fills any ``SecretStore`` (a folder of files or the OS keychain) with the
secrets of the cloud rehearsal: Postgres superuser and per-role passwords, one DSN per service
login (``sslmode=require``), the bootstrap admin key, the oauth2-proxy cookie secret, the Dex
client secret, the shared secret between Caddy and the console (``console_proxy_secret``), MinIO
credentials (the root login, plus a bucket-scoped login for MLflow in an AWS shared-credentials
file), a local CA and a server certificate per database and for Caddy. For the SSO of the cloud
rehearsal it also stores three demo users (viewer, approver, admin): plaintext passwords in
``demo_password_<user>`` (rehearsal only) and their bcrypt hashes. The complete Dex configuration
``dex_config`` carries the public HTTPS port in its issuer and redirect URL, and holds more than a
Windows Credential Manager item can (see ``WINDOWS_ITEM_CHARS``), so it is derived at use
(``derived_at_use``) and only stored for the file store, where Compose reads it as a file.
Existing values are kept unless ``force`` is given (which does not change the passwords of a
database that already has a volume, see docs/deploy.md); missing values are filled in and the
derived ones are rebuilt from the stored values. Only names are reported, never values.
"""

from __future__ import annotations

import base64
import datetime as dt
import ipaddress
import json
import re
import secrets
from collections.abc import Callable, Sequence
from urllib.parse import quote

import bcrypt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from peyto.secrets_cli.stores import SecretStore

__all__ = [
    "APP_ROLES",
    "COMPOSE_SECRETS",
    "DB_SERVICES",
    "DEFAULT_HTTPS_PORT",
    "DEMO_USERS",
    "DERIVED_AT_USE",
    "DSN_FILES",
    "EXECUTOR_SECRETS",
    "FORCE_WARNING",
    "PUBLIC_HOST",
    "WINDOWS_ITEM_CHARS",
    "aws_secret_names",
    "derived_at_use",
    "dex_config_text",
    "ensure_aws_secrets",
    "ensure_local_secrets",
    "env_var_for",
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

# The AWS target: no superuser logins (the RDS admin password is RDS-managed), no Marquez and no
# features-reader login. A test keeps these names equal to the renderer's `secret_names`.
AWS_DSN_FILES = {
    name: spec
    for name, spec in DSN_FILES.items()
    if name not in ("dsn_migrate_app", "dsn_migrate_features", "dsn_features_reader")
}
AWS_KEY_SECRETS = ("bootstrap_admin_key", "scheduler_api_key")
AWS_SERVE_DSN = "dsn_serve"  # only a deployment that runs serve has this login


def aws_secret_names(*, serve_enabled: bool = True) -> tuple[str, ...]:
    """The secret slots of an AWS deployment, sorted: what the renderer's ``secret_names`` holds.

    Args:
        serve_enabled: The deployment runs peyto-serve (``services.serve.enabled``). Without it
            there is no ``dsn_serve`` slot.
    """
    dsns = [name for name in AWS_DSN_FILES if serve_enabled or name != AWS_SERVE_DSN]
    roles = [f"role_password_{role}" for role in (*APP_ROLES, *FEATURE_ROLES)]
    return tuple(sorted([*dsns, *AWS_KEY_SECRETS, *roles]))


CA_NAME = "ca"
SECRET_BYTES = 32
KEY_HEX_BYTES = 32  # 64 hex characters after the "pk_" prefix
CERT_DAYS = 825
CA_DAYS = 3650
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
# The sorted names compose.cloud.yaml declares (a test keeps this equal to the file).
COMPOSE_SECRETS = (
    "alert_webhook",
    "bootstrap_admin_key",
    "ca.crt",
    "caddy.crt",
    "caddy.key",
    "console_proxy_secret",
    "dex_client_secret",
    "dex_config",
    "dsn_api",
    "dsn_console",
    "dsn_exp",
    "dsn_features_loader",
    "dsn_features_reader",
    "dsn_inf",
    "dsn_migrate_app",
    "dsn_migrate_features",
    "dsn_mlflow_backend",
    "dsn_monitor",
    "dsn_monitor_api",
    "dsn_serve",
    "feast-db.crt",
    "feast-db.key",
    "feast_db_password",
    "marquez-db.crt",
    "marquez-db.key",
    "marquez_db_password",
    "minio_aws_credentials",
    "minio_mlflow_password",
    "minio_mlflow_user",
    "minio_root_password",
    "minio_root_user",
    "oauth2_proxy_cookie_secret",
    "postgres.crt",
    "postgres.key",
    "postgres_password",
    "role_password_api_role",
    "role_password_console_role",
    "role_password_exp_role",
    "role_password_feast",
    "role_password_feast_serve",
    "role_password_feast_worker",
    "role_password_feature_loader",
    "role_password_feature_reader",
    "role_password_inf_role",
    "role_password_marquez_role",
    "role_password_mlflow_role",
    "role_password_monitor_role",
    "role_password_serve_role",
    "scheduler_api_key",
)
# Needed only when the deployment runs model containers (``models.executor: docker``): the
# bearer token between the workers and peyto-launcher. Declared in compose.cloud.yaml like the
# others, but a store without it stays complete for a deployment that does not use it.
EXECUTOR_SECRETS = ("launcher_token",)
# Never stored in a keychain: built from stored values when the environment is assembled.
DERIVED_AT_USE = ("dex_config",)
# A Windows Credential Manager item is 2560 bytes of UTF-16: about 1280 characters.
WINDOWS_ITEM_CHARS = 1280
ENV_PREFIX = "PEYTO_SECRET_"


FORCE_WARNING = (
    "warning: --force rotates the database superuser passwords and marquez_role, which Postgres "
    "only applies when it initialises an empty volume. On a stack that already has data, run "
    "`docker compose ... down -v` (this deletes the data) or ALTER ROLE by hand; see "
    "docs/deploy.md, 'Rotating with --force'."
)


def env_var_for(name: str) -> str:
    """The environment variable ``peyto-secrets exec`` uses for the secret ``name``."""
    return ENV_PREFIX + re.sub(r"[^A-Z0-9]", "_", name.upper())


class _Generator:
    """Writes secrets into a store, remembering what it did (names only)."""

    def __init__(self, store: SecretStore, force: bool) -> None:
        self.store = store
        self.force = force
        self.report: list[str] = []

    def has(self, name: str) -> bool:
        return self.store.get(name) is not None

    def secret(self, name: str, value: str) -> None:
        """Store a secret unless it exists (or ``force`` rotates it)."""
        if self.has(name) and not self.force:
            return
        self.store.put(name, value)
        self.report.append(f"wrote {name}")

    def read(self, name: str) -> str:
        return (self.store.get(name) or "").strip()

    def derived(self, name: str, content: str) -> None:
        """Store a derived value only when it differs."""
        if self.store.get(name) == content:
            return
        self.store.put(name, content)
        self.report.append(f"wrote {name}")


def _dsn(scheme: str, user: str, password: str, host: str, database: str) -> str:
    return (
        f"{scheme}://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{PG_PORT}/{database}?sslmode=require"
    )


def _new_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _key_pem(key: ec.EllipticCurvePrivateKey) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _ca_name_constraints() -> x509.NameConstraints:
    """The CA may only vouch for the names this tool issues, so a leaked CA key cannot be used
    to impersonate any other site to whoever trusted ``ca.crt``."""
    names = ["localhost", PUBLIC_HOST, "caddy", *DB_SERVICES]
    return x509.NameConstraints(
        permitted_subtrees=[
            *(x509.DNSName(name) for name in dict.fromkeys(names)),
            x509.IPAddress(ipaddress.ip_network("127.0.0.1/32")),
        ],
        excluded_subtrees=None,
    )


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
        .add_extension(_ca_name_constraints(), critical=True)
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


def _pem(cert: x509.Certificate) -> str:
    return cert.public_bytes(serialization.Encoding.PEM).decode()


def _load_cert(pem: str | None) -> x509.Certificate:
    return x509.load_pem_x509_certificate((pem or "").encode())


def _load_ca_key(pem: str | None) -> ec.EllipticCurvePrivateKey:
    loaded = serialization.load_pem_private_key((pem or "").encode(), None)
    if not isinstance(loaded, ec.EllipticCurvePrivateKey):
        raise TypeError(f"{CA_NAME}.key is not an EC private key")
    return loaded


def _ca_is_stale(gen: _Generator, ca_crt: str) -> bool:
    """A CA without key identifiers (rejected by strict verifiers) or without name constraints
    (it could vouch for any site) is reissued."""
    old = _load_cert(gen.store.get(ca_crt))
    try:
        old.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)
    except x509.ExtensionNotFound:
        gen.report.append(
            f"regenerating {ca_crt}: the existing CA has no key identifiers (strict "
            "verifiers reject it); every server certificate is reissued under the new CA"
        )
        return True
    try:
        old.extensions.get_extension_for_class(x509.NameConstraints)
    except x509.ExtensionNotFound:
        gen.report.append(
            f"regenerating {ca_crt}: the existing CA has no name constraints (it could vouch "
            "for any site); every server certificate is reissued under the new CA, so trust "
            "the new ca.crt again"
        )
        return True
    return False


def _write_tls(gen: _Generator) -> None:
    ca_crt, ca_key_name = f"{CA_NAME}.crt", f"{CA_NAME}.key"
    present = gen.has(ca_crt) and gen.has(ca_key_name)
    stale = present and not gen.force and _ca_is_stale(gen, ca_crt)
    ca_rebuilt = gen.force or not present or stale
    if ca_rebuilt:
        ca_key, ca_cert = _make_ca()
        gen.store.put(ca_key_name, _key_pem(ca_key))
        gen.store.put(ca_crt, _pem(ca_cert))
        gen.report.extend([f"wrote {ca_key_name}", f"wrote {ca_crt}"])
    else:
        ca_cert = _load_cert(gen.store.get(ca_crt))
        ca_key = _load_ca_key(gen.store.get(ca_key_name))
    # Caddy's certificate for the public name, signed by the same CA (oauth2-proxy trusts ca.crt).
    leaves: dict[str, tuple[str, ...]] = {s: () for s in DB_SERVICES}
    leaves["caddy"] = (PUBLIC_HOST,)
    for service, names in leaves.items():
        crt, key_name = f"{service}.crt", f"{service}.key"
        if gen.has(crt) and gen.has(key_name) and not ca_rebuilt and not gen.force:
            continue
        key, cert = _make_server_cert(service, ca_key, ca_cert, names)
        gen.store.put(key_name, _key_pem(key))
        gen.store.put(crt, _pem(cert))
        gen.report.extend([f"wrote {key_name}", f"wrote {crt}"])


def _hash_matches(password: bytes, stored: bytes) -> bool:
    """True when ``stored`` is a bcrypt hash of ``password``; a malformed hash is stale."""
    try:
        return bcrypt.checkpw(password, stored)
    except ValueError:  # not a bcrypt hash (truncated or hand-edited file)
        return False


def _demo_hash(gen: _Generator, user: str) -> None:
    """Store the bcrypt hash of a demo user's password; kept while it still matches."""
    password = gen.read(f"demo_password_{user}").encode()
    name = f"demo_hash_{user}"
    stored = gen.store.get(name)
    if stored is not None and _hash_matches(password, stored.strip().encode()):
        return
    gen.store.put(name, bcrypt.hashpw(password, bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode())
    gen.report.append(f"wrote {name}")


def dex_config_text(get: Callable[[str], str | None], https_port: int) -> str:
    """Static Dex configuration: one OIDC client for oauth2-proxy and the demo users.

    Built as a dict and written with ``json.dumps``: JSON is valid YAML, and it quotes every
    value (bcrypt hashes hold ``$``). It reads the stored client secret and demo hashes through
    ``get`` and never hashes anything, so it is cheap.

    Raises:
        KeyError: An input is missing; the message names it, never a value.
    """

    def need(name: str) -> str:
        value = get(name)
        if value is None:
            raise KeyError(name)
        return value.strip()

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
                "secret": need("dex_client_secret"),
                "redirectURIs": [f"{origin}/oauth2/callback"],
            }
        ],
        "staticPasswords": [
            {
                "email": f"{user}@{PUBLIC_HOST}",
                "username": user,
                "userID": f"peyto-demo-{user}",
                "hash": need(f"demo_hash_{user}"),
                "groups": [group],
            }
            for user, group in DEMO_USERS
        ],
    }
    header = "# Generated by peyto-secrets. Holds the client secret and the password hashes."
    return f"{header}\n{json.dumps(config, indent=2)}\n"


def derived_at_use(store: SecretStore, *, https_port: int) -> dict[str, str]:
    """The ``DERIVED_AT_USE`` values, built from what ``store`` holds.

    Raises:
        KeyError: An input is missing; the message names it, never a value.
    """
    return {"dex_config": dex_config_text(store.get, https_port)}


def ensure_local_secrets(
    store: SecretStore,
    *,
    force: bool = False,
    https_port: int = DEFAULT_HTTPS_PORT,
    materialize: bool = True,
    launcher_token: bool = False,
) -> list[str]:
    """Create or complete the secrets in ``store``.

    Args:
        store: Where the values go.
        force: Rotate every secret and certificate instead of keeping existing ones.
        https_port: Public HTTPS port of Caddy; part of the Dex issuer and redirect URL.
        launcher_token: Also create ``launcher_token`` (``models.executor: docker``).
        materialize: Also store the ``DERIVED_AT_USE`` items (the file store: Compose reads
            ``dex_config`` as a file). The keychain derives them at use instead.

    Returns:
        Report lines naming what was written (never values).
    """
    gen = _Generator(store, force)

    for name in DB_SERVICES.values():
        gen.secret(name, secrets.token_urlsafe(SECRET_BYTES))
    for role in (*APP_ROLES, *FEATURE_ROLES, *MARQUEZ_ROLES):
        gen.secret(f"role_password_{role}", secrets.token_urlsafe(SECRET_BYTES))

    gen.secret("bootstrap_admin_key", "pk_" + secrets.token_hex(KEY_HEX_BYTES))
    gen.secret("scheduler_api_key", "pk_" + secrets.token_hex(KEY_HEX_BYTES))
    if launcher_token:  # bearer token between the workers and peyto-launcher
        gen.secret("launcher_token", secrets.token_urlsafe(SECRET_BYTES))
    # Optional alert webhook URL: an empty value keeps alerts "recorded only"; never rotated.
    if not gen.has("alert_webhook"):
        store.put("alert_webhook", "")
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

    for user, _ in DEMO_USERS:
        _demo_hash(gen, user)
    if materialize:
        gen.derived("dex_config", derived_at_use(store, https_port=https_port)["dex_config"])

    _write_tls(gen)
    return gen.report


def ensure_aws_secrets(
    store: SecretStore,
    *,
    app_host: str,
    features_host: str,
    force: bool = False,
    serve_enabled: bool = True,
) -> list[str]:
    """Create or complete the secrets of the AWS target in ``store`` (Secrets Manager).

    Role passwords and the two API keys are generated like the local profile's. Each DSN is built
    from its role password and an RDS endpoint (``tofu output``): ``features_host`` for the
    feature store database, ``app_host`` for the rest. Existing values are kept unless ``force``.

    Args:
        store: An ``AwsStore`` (any store whose slots exist).
        app_host: Address of the application RDS instance (``app_db_address``).
        features_host: Address of the feature store RDS instance (``features_db_address``).
        force: Rotate every secret.
        serve_enabled: The deployment runs peyto-serve; without it ``dsn_serve`` is not written.

    Returns:
        Report lines naming what was written (never values).

    Raises:
        StoreError: A slot does not exist (the store names it).
    """
    gen = _Generator(store, force)
    for role in (*APP_ROLES, *FEATURE_ROLES):
        gen.secret(f"role_password_{role}", secrets.token_urlsafe(SECRET_BYTES))
    for name in AWS_KEY_SECRETS:
        gen.secret(name, "pk_" + secrets.token_hex(KEY_HEX_BYTES))
    for name, (user, _, password_file, database) in AWS_DSN_FILES.items():
        if name == AWS_SERVE_DSN and not serve_enabled:
            continue
        scheme = MLFLOW_DSN_SCHEME if name == "dsn_mlflow_backend" else "postgresql"
        host = features_host if database == FEATURES_DB else app_host
        gen.derived(name, _dsn(scheme, user, gen.read(password_file), host, database))
    return gen.report
