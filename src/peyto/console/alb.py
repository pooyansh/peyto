"""Console sign-in behind an AWS ALB with ``authenticate-cognito`` (``PEYTO_CONSOLE_AUTH=alb``).

The ALB signs the user's claims as an ES256 JWT in the ``x-amzn-oidc-data`` header. The console
checks that ``signer`` is our ALB (``PEYTO_CONSOLE_ALB_ARN``), the signature (the region's
public key for the token's ``kid``, ``PEYTO_CONSOLE_ALB_REGION``) and the expiry. The role
comes from the groups claim (``PEYTO_CONSOLE_GROUPS_CLAIM``, default ``cognito:groups``) when the
token has one, else ``PEYTO_CONSOLE_DEFAULT_ROLE`` (default ``viewer``; ``none`` refuses).
Cognito's userinfo, which the ALB signs, usually carries no groups, so with
``PEYTO_CONSOLE_COGNITO_ISSUER`` and ``PEYTO_CONSOLE_COGNITO_CLIENT_ID`` set the groups are read
from the ALB's ``x-amzn-oidc-accesstoken`` header instead, after the checks of
:class:`CognitoAccessVerifier`. A missing or failing access token gives the default role.
Nothing here logs or raises a token's contents.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

import jwt

from peyto.console.auth import AuthRejectedError, Principal, Role, RoleGroups

__all__ = [
    "ACCESS_TOKEN_HEADER",
    "ALB_ARN_ENV",
    "ALB_REGION_ENV",
    "COGNITO_CLIENT_ID_ENV",
    "COGNITO_ISSUER_ENV",
    "DEFAULT_GROUPS_CLAIM",
    "GROUPS_CLAIM_ENV",
    "HEADER",
    "AlbVerifier",
    "CognitoAccessVerifier",
    "cognito_verifier_from_env",
]

_log = logging.getLogger(__name__)

ALB_ARN_ENV = "PEYTO_CONSOLE_ALB_ARN"
ALB_REGION_ENV = "PEYTO_CONSOLE_ALB_REGION"
GROUPS_CLAIM_ENV = "PEYTO_CONSOLE_GROUPS_CLAIM"
DEFAULT_GROUPS_CLAIM = "cognito:groups"
COGNITO_ISSUER_ENV = "PEYTO_CONSOLE_COGNITO_ISSUER"
COGNITO_CLIENT_ID_ENV = "PEYTO_CONSOLE_COGNITO_CLIENT_ID"
HEADER = "x-amzn-oidc-data"
ACCESS_TOKEN_HEADER = "x-amzn-oidc-accesstoken"
JWKS_PATH = "/.well-known/jwks.json"
JWKS_REFETCH_S = 60.0
KEY_URL = "https://public-keys.auth.elb.{region}.amazonaws.com/{kid}"
_KID = re.compile(r"^[A-Za-z0-9-]{1,128}$")
FETCH_TIMEOUT_S = 5.0


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
        text: str = response.read().decode()
        return text


def _reject(message: str) -> AuthRejectedError:
    return AuthRejectedError(401, message)


class _AccessTokenError(Exception):
    """An access token failed a check; the message names the check, never the token."""


class CognitoAccessVerifier:
    """Verifies a Cognito access token and reads its groups.

    The signature is checked against the user pool's JWKS (``<issuer>/.well-known/jwks.json``),
    which is cached; an unknown ``kid`` triggers one refetch per minute at most. The token must
    have ``token_use == "access"``, ``client_id`` equal to the ALB's app client, ``iss`` equal to
    the user pool and a future ``exp``, and its ``sub`` must equal the ``sub`` of the ALB-signed
    identity token.
    """

    def __init__(
        self,
        issuer: str,
        client_id: str,
        fetch_jwks: Callable[[str], str] = _fetch,
        leeway_s: int = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._issuer, self._client_id = issuer.rstrip("/"), client_id
        self._fetch, self._leeway, self._clock = fetch_jwks, leeway_s, clock
        self._keys: dict[str, jwt.PyJWK] = {}
        self._fetched_at: float | None = None

    def _load_keys(self) -> None:
        try:
            document = json.loads(self._fetch(self._issuer + JWKS_PATH))
            keys = jwt.PyJWKSet.from_dict(document).keys
        except (OSError, ValueError, jwt.PyJWTError):
            raise _AccessTokenError("the user pool's keys are unavailable") from None
        self._keys = {k.key_id: k for k in keys if k.key_id}
        self._fetched_at = self._clock()

    def _key_for(self, kid: str) -> jwt.PyJWK:
        stale = self._fetched_at is None or self._clock() - self._fetched_at >= JWKS_REFETCH_S
        if kid not in self._keys and stale:
            self._load_keys()
        if kid not in self._keys:
            raise _AccessTokenError("signing key not in the user pool's keys")
        return self._keys[kid]

    def _verified_claims(self, token: str) -> dict[str, Any]:
        try:
            kid = str(jwt.get_unverified_header(token).get("kid", ""))
            claims: dict[str, Any] = jwt.decode(
                token,
                self._key_for(kid),
                algorithms=["RS256"],
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": ["exp", "iss", "sub"], "verify_aud": False},
            )
        except jwt.InvalidIssuerError:
            raise _AccessTokenError("wrong issuer") from None
        except jwt.ExpiredSignatureError:
            raise _AccessTokenError("expired") from None
        except jwt.PyJWTError:
            raise _AccessTokenError("invalid signature or format") from None
        return claims

    def groups(self, token: str, expected_sub: str) -> list[str]:
        """Return the ``cognito:groups`` of a token that passes every check.

        Raises:
            _AccessTokenError: If any check fails (internal; callers get the default role).
        """
        claims = self._verified_claims(token)
        if claims.get("token_use") != "access":
            raise _AccessTokenError("not an access token")
        if claims.get("client_id") != self._client_id:
            raise _AccessTokenError("wrong client")
        if claims["sub"] != expected_sub:
            raise _AccessTokenError("subject differs from the signed-in user")
        raw = claims.get("cognito:groups", [])
        return [str(g) for g in raw] if isinstance(raw, list) else [str(raw)]


def cognito_verifier_from_env(env: Mapping[str, str]) -> CognitoAccessVerifier | None:
    """Build the access-token verifier from ``PEYTO_CONSOLE_COGNITO_{ISSUER,CLIENT_ID}``.

    Returns:
        The verifier, or None when neither variable is set.

    Raises:
        ValueError: If only one of the two is set.
    """
    issuer = env.get(COGNITO_ISSUER_ENV, "").strip()
    client_id = env.get(COGNITO_CLIENT_ID_ENV, "").strip()
    if not issuer and not client_id:
        return None
    for name, value in ((COGNITO_ISSUER_ENV, issuer), (COGNITO_CLIENT_ID_ENV, client_id)):
        if not value:
            raise ValueError(f"{name} is required when the other Cognito variable is set")
    return CognitoAccessVerifier(issuer=issuer, client_id=client_id)


class AlbVerifier:
    """Verifies ALB tokens; public keys are cached per ``kid`` for the process lifetime."""

    def __init__(
        self,
        alb_arn: str,
        region: str,
        fetch_key: Callable[[str], str] = _fetch,
        leeway_s: int = 60,
        access: CognitoAccessVerifier | None = None,
    ) -> None:
        self._alb_arn, self._region, self._access = alb_arn, region, access
        self._fetch, self._leeway = fetch_key, leeway_s
        self._keys: dict[str, str] = {}

    def claims(self, token: str) -> dict[str, Any]:
        token = ".".join(part.rstrip("=") for part in token.split("."))  # the ALB pads segments
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError:
            raise _reject("invalid sign-in token") from None
        if header.get("signer") != self._alb_arn:
            raise _reject("sign-in token from another load balancer")
        kid = str(header.get("kid", ""))
        if not _KID.fullmatch(kid):
            raise _reject("invalid sign-in token")
        if kid not in self._keys:
            try:
                self._keys[kid] = self._fetch(KEY_URL.format(region=self._region, kid=kid))
            except OSError:
                raise _reject("sign-in key unavailable") from None
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                self._keys[kid],
                algorithms=["ES256"],
                leeway=self._leeway,
                options={"require": ["exp", "sub"]},
            )
        except jwt.PyJWTError:
            raise _reject("invalid or expired sign-in token") from None
        return claims

    def _groups(
        self, claims: dict[str, Any], groups_claim: str, access_token: str | None
    ) -> list[str]:
        if self._access is not None:
            # Groups count only from a verified access token, never from the ALB data.
            if not access_token:
                return []
            try:
                return self._access.groups(access_token, str(claims["sub"]))
            except _AccessTokenError as exc:
                _log.warning("access token rejected (%s); using the default role", exc)
                return []
        raw = claims.get(groups_claim, [])
        return [str(g) for g in raw] if isinstance(raw, list) else [str(raw)]

    def principal(
        self,
        token: str,
        groups: RoleGroups,
        groups_claim: str,
        default_role: Role | None,
        access_token: str | None = None,
    ) -> Principal:
        """Verify the ALB token and map the user's groups to a role.

        Args:
            token: Value of ``x-amzn-oidc-data``.
            groups: Group names that grant each role.
            groups_claim: Claim holding the groups when no access-token verifier is set.
            default_role: Role without a matching group; None refuses such a user.
            access_token: Value of ``x-amzn-oidc-accesstoken``, if any.

        Returns:
            The signed-in user.

        Raises:
            AuthRejectedError: 401 for a bad ALB token, 403 when no role applies.
        """
        claims = self.claims(token)
        names = self._groups(claims, groups_claim, access_token)
        role = groups.role_for(names) or default_role
        if role is None:
            raise AuthRejectedError(403, "no console role for this user")
        email = claims.get("email")
        return Principal(user=str(claims["sub"]), email=str(email) if email else None, role=role)
