"""PEYTO_CONSOLE_AUTH=alb: the ALB-signed x-amzn-oidc-data token becomes the principal."""

from __future__ import annotations

import json
import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi.testclient import TestClient

from peyto.console.alb import AlbVerifier, CognitoAccessVerifier, cognito_verifier_from_env
from peyto.console.app import create_app
from peyto.console.auth import (
    AuthMode,
    AuthRejectedError,
    Role,
    RoleGroups,
    default_role_from_env,
)

ALB = "arn:aws:elasticloadbalancing:eu-central-1:123456789012:loadbalancer/app/prod/abc"
REGION = "eu-central-1"
GROUPS = RoleGroups.from_env({})


@pytest.fixture
def key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _token(
    key: ec.EllipticCurvePrivateKey,
    *,
    signer: str = ALB,
    kid: str = "k-1",
    exp_in: int = 60,
    **claims: Any,
) -> str:
    payload = {"sub": "u-1", "email": "ana@example.com", "exp": int(time.time()) + exp_in, **claims}
    return jwt.encode(payload, key, algorithm="ES256", headers={"kid": kid, "signer": signer})


def _verifier(key: ec.EllipticCurvePrivateKey, fetched: list[str] | None = None) -> AlbVerifier:
    pem = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )

    def fetch(url: str) -> str:
        if fetched is not None:
            fetched.append(url)
        return pem

    return AlbVerifier(alb_arn=ALB, region=REGION, fetch_key=fetch)


def test_a_valid_token_gives_email_and_the_default_role(key: ec.EllipticCurvePrivateKey) -> None:
    who = _verifier(key).principal(_token(key), GROUPS, "cognito:groups", Role.VIEWER)
    assert (who.user, who.email, who.role) == ("u-1", "ana@example.com", Role.VIEWER)


def test_groups_in_the_token_map_to_a_role(key: ec.EllipticCurvePrivateKey) -> None:
    token = _token(key, **{"cognito:groups": ["peyto-admin"]})
    assert _verifier(key).principal(token, GROUPS, "cognito:groups", Role.VIEWER).role == Role.ADMIN


def test_the_key_comes_from_the_regional_endpoint_once(key: ec.EllipticCurvePrivateKey) -> None:
    fetched: list[str] = []
    verifier = _verifier(key, fetched)
    verifier.principal(_token(key), GROUPS, "cognito:groups", Role.VIEWER)
    verifier.principal(_token(key), GROUPS, "cognito:groups", Role.VIEWER)
    assert fetched == [f"https://public-keys.auth.elb.{REGION}.amazonaws.com/k-1"]


def test_alb_base64_padding_is_accepted(key: ec.EllipticCurvePrivateKey) -> None:
    padded = ".".join(p + "=" * (-len(p) % 4) for p in _token(key).split("."))
    assert _verifier(key).principal(padded, GROUPS, "cognito:groups", Role.VIEWER).email


@pytest.mark.parametrize(
    "make",
    [
        lambda key: _token(key, signer="arn:aws:elasticloadbalancing:x:1:loadbalancer/app/other/1"),
        lambda key: _token(key, exp_in=-3600),
        lambda key: _token(key, kid="../../evil"),
        lambda key: _token(ec.generate_private_key(ec.SECP256R1())),
        lambda key: "not-a-token",
    ],
)
def test_bad_tokens_are_401(key: ec.EllipticCurvePrivateKey, make: Any) -> None:
    with pytest.raises(AuthRejectedError) as err:
        _verifier(key).principal(make(key), GROUPS, "cognito:groups", Role.VIEWER)
    assert err.value.status_code == 401


def test_no_role_and_no_default_is_403(key: ec.EllipticCurvePrivateKey) -> None:
    with pytest.raises(AuthRejectedError) as err:
        _verifier(key).principal(_token(key), GROUPS, "cognito:groups", None)
    assert err.value.status_code == 403


def _alb_app(key: ec.EllipticCurvePrivateKey) -> TestClient:
    return TestClient(create_app(None, auth_mode=AuthMode.ALB, alb_verifier=_verifier(key)))


def test_alb_mode_without_the_header_is_401_and_healthz_stays_open(
    key: ec.EllipticCurvePrivateKey,
) -> None:
    client = _alb_app(key)
    assert client.get("/").status_code == 401
    assert client.get("/healthz").status_code == 200


def test_alb_mode_with_a_valid_header_signs_the_user_in(key: ec.EllipticCurvePrivateKey) -> None:
    response = _alb_app(key).get("/", headers={"x-amzn-oidc-data": _token(key)})
    assert response.status_code == 200
    assert "ana@example.com" in response.text


def test_alb_mode_ignores_proxy_style_identity_headers(key: ec.EllipticCurvePrivateKey) -> None:
    forged = {"X-Auth-Request-User": "mallory", "X-Auth-Request-Groups": "peyto-admin"}
    assert _alb_app(key).get("/", headers=forged).status_code == 401


def test_alb_mode_needs_the_arn_and_the_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PEYTO_CONSOLE_ALB_ARN", raising=False)
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_ALB_ARN"):
        create_app(None, auth_mode=AuthMode.ALB)


@pytest.mark.parametrize(
    ("value", "role"),
    [(None, Role.VIEWER), ("approver", Role.APPROVER), ("none", None)],
)
def test_default_role_from_env(value: str | None, role: Role | None) -> None:
    env = {} if value is None else {"PEYTO_CONSOLE_DEFAULT_ROLE": value}
    assert default_role_from_env(env) is role


def test_default_role_rejects_an_unknown_value() -> None:
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_DEFAULT_ROLE"):
        default_role_from_env({"PEYTO_CONSOLE_DEFAULT_ROLE": "root"})


# --- groups from the verified Cognito access token ------------------------------------------

ISSUER = "https://cognito-idp.eu-central-1.amazonaws.com/eu-central-1_AbCdEf123"
CLIENT_ID = "alb-client-id-1"
POOL_KID = "pool-k-1"


@pytest.fixture(scope="module")
def pool_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _jwks(key: rsa.RSAPrivateKey, kid: str = POOL_KID) -> str:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return json.dumps({"keys": [{**jwk, "kid": kid, "alg": "RS256", "use": "sig"}]})


def _access(
    key: rsa.RSAPrivateKey,
    *,
    kid: str = POOL_KID,
    exp_in: int = 60,
    groups: list[str] | None = None,
    **claims: Any,
) -> str:
    payload: dict[str, Any] = {
        "sub": "u-1",
        "iss": ISSUER,
        "client_id": CLIENT_ID,
        "token_use": "access",
        "cognito:groups": ["peyto-admin"] if groups is None else groups,
        "exp": int(time.time()) + exp_in,
        **claims,
    }
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": kid})


def _full_verifier(
    alb_key: ec.EllipticCurvePrivateKey,
    pool_key: rsa.RSAPrivateKey,
    fetched: list[str] | None = None,
) -> AlbVerifier:
    def fetch_jwks(url: str) -> str:
        if fetched is not None:
            fetched.append(url)
        return _jwks(pool_key)

    access = CognitoAccessVerifier(issuer=ISSUER, client_id=CLIENT_ID, fetch_jwks=fetch_jwks)
    pem = (
        alb_key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return AlbVerifier(alb_arn=ALB, region=REGION, fetch_key=lambda _url: pem, access=access)


def _role(
    verifier: AlbVerifier, key: ec.EllipticCurvePrivateKey, access_token: str | None
) -> Role | None:
    who = verifier.principal(
        _token(key), GROUPS, "cognito:groups", Role.VIEWER, access_token=access_token
    )
    return who.role


@pytest.mark.parametrize(
    ("groups", "role"),
    [(["peyto-admin"], Role.ADMIN), (["peyto-approver"], Role.APPROVER), (["x"], Role.VIEWER)],
)
def test_access_token_groups_map_to_the_role(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey, groups: list[str], role: Role
) -> None:
    verifier = _full_verifier(key, pool_key)
    assert _role(verifier, key, _access(pool_key, groups=groups)) is role


def test_the_jwks_comes_from_the_issuer_once(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey
) -> None:
    fetched: list[str] = []
    verifier = _full_verifier(key, pool_key, fetched)
    _role(verifier, key, _access(pool_key))
    _role(verifier, key, _access(pool_key))
    assert fetched == [f"{ISSUER}/.well-known/jwks.json"]


def test_groups_in_the_alb_data_alone_grant_nothing_once_the_access_token_is_required(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey
) -> None:
    verifier = _full_verifier(key, pool_key)
    token = _token(key, **{"cognito:groups": ["peyto-admin"]})
    who = verifier.principal(token, GROUPS, "cognito:groups", Role.VIEWER, access_token=None)
    assert who.role is Role.VIEWER


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda k: None, id="missing"),
        pytest.param(
            lambda k: _access(rsa.generate_private_key(public_exponent=65537, key_size=2048)),
            id="forged-signature",
        ),
        pytest.param(lambda k: _access(k, token_use="id"), id="wrong-token-use"),
        pytest.param(lambda k: _access(k, client_id="other-client"), id="wrong-client"),
        pytest.param(lambda k: _access(k, iss="https://evil.example/pool"), id="wrong-issuer"),
        pytest.param(lambda k: _access(k, exp_in=-3600), id="expired"),
        pytest.param(lambda k: _access(k, sub="someone-else"), id="sub-mismatch"),
        pytest.param(lambda k: _access(k, kid="unknown-kid"), id="unknown-kid"),
        pytest.param(lambda k: "not-a-token", id="garbage"),
    ],
)
def test_a_bad_access_token_falls_back_to_the_default_role(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey, make: Any
) -> None:
    verifier = _full_verifier(key, pool_key)
    assert _role(verifier, key, make(pool_key)) is Role.VIEWER


def test_a_bad_access_token_with_no_default_role_is_403(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey
) -> None:
    verifier = _full_verifier(key, pool_key)
    with pytest.raises(AuthRejectedError) as err:
        verifier.principal(
            _token(key),
            GROUPS,
            "cognito:groups",
            None,
            access_token=_access(pool_key, exp_in=-3600),
        )
    assert err.value.status_code == 403


def test_a_jwks_outage_falls_back_to_the_default_role(key: ec.EllipticCurvePrivateKey) -> None:
    def down(url: str) -> str:
        raise OSError("unreachable")

    pem = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    access = CognitoAccessVerifier(issuer=ISSUER, client_id=CLIENT_ID, fetch_jwks=down)
    verifier = AlbVerifier(alb_arn=ALB, region=REGION, fetch_key=lambda _u: pem, access=access)
    assert _role(verifier, key, "a.b.c") is Role.VIEWER


def test_a_rejected_access_token_is_logged_without_its_contents(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey, caplog: pytest.LogCaptureFixture
) -> None:
    verifier = _full_verifier(key, pool_key)
    bad = _access(pool_key, client_id="other-client", email="leak@example.com")
    with caplog.at_level("DEBUG"):
        _role(verifier, key, bad)
    assert "access token rejected" in caplog.text
    assert bad not in caplog.text and bad.split(".")[1] not in caplog.text
    assert "leak@example.com" not in caplog.text


def test_cognito_settings_come_from_env_and_must_come_together() -> None:
    assert cognito_verifier_from_env({}) is None
    env = {"PEYTO_CONSOLE_COGNITO_ISSUER": ISSUER, "PEYTO_CONSOLE_COGNITO_CLIENT_ID": CLIENT_ID}
    assert cognito_verifier_from_env(env) is not None
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_COGNITO_CLIENT_ID"):
        cognito_verifier_from_env({"PEYTO_CONSOLE_COGNITO_ISSUER": ISSUER})


def test_alb_mode_reads_the_access_token_header(
    key: ec.EllipticCurvePrivateKey, pool_key: rsa.RSAPrivateKey
) -> None:
    client = TestClient(
        create_app(None, auth_mode=AuthMode.ALB, alb_verifier=_full_verifier(key, pool_key))
    )
    headers = {"x-amzn-oidc-data": _token(key), "x-amzn-oidc-accesstoken": _access(pool_key)}
    page = client.get("/", headers=headers).text
    assert "admin" in page
    assert "viewer" in client.get("/", headers={"x-amzn-oidc-data": _token(key)}).text
