"""Console sign-in behind an AWS ALB with ``authenticate-cognito`` (``PEYTO_CONSOLE_AUTH=alb``).

The ALB signs the user's claims as an ES256 JWT in the ``x-amzn-oidc-data`` header. The console
checks that ``signer`` is our ALB (``PEYTO_CONSOLE_ALB_ARN``), the signature (the region's
public key for the token's ``kid``, ``PEYTO_CONSOLE_ALB_REGION``) and the expiry. The role
comes from the groups claim (``PEYTO_CONSOLE_GROUPS_CLAIM``, default ``cognito:groups``) when the
token has one, else ``PEYTO_CONSOLE_DEFAULT_ROLE`` (default ``viewer``; ``none`` refuses).
Cognito's userinfo, which the ALB signs, usually carries no groups: see the plan's open questions.
"""

from __future__ import annotations

import re
import urllib.request
from collections.abc import Callable
from typing import Any

import jwt

from peyto.console.auth import AuthRejectedError, Principal, Role, RoleGroups

__all__ = [
    "ALB_ARN_ENV",
    "ALB_REGION_ENV",
    "DEFAULT_GROUPS_CLAIM",
    "GROUPS_CLAIM_ENV",
    "HEADER",
    "AlbVerifier",
]

ALB_ARN_ENV = "PEYTO_CONSOLE_ALB_ARN"
ALB_REGION_ENV = "PEYTO_CONSOLE_ALB_REGION"
GROUPS_CLAIM_ENV = "PEYTO_CONSOLE_GROUPS_CLAIM"
DEFAULT_GROUPS_CLAIM = "cognito:groups"
HEADER = "x-amzn-oidc-data"
KEY_URL = "https://public-keys.auth.elb.{region}.amazonaws.com/{kid}"
_KID = re.compile(r"^[A-Za-z0-9-]{1,128}$")
FETCH_TIMEOUT_S = 5.0


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
        text: str = response.read().decode()
        return text


def _reject(message: str) -> AuthRejectedError:
    return AuthRejectedError(401, message)


class AlbVerifier:
    """Verifies ALB tokens; public keys are cached per ``kid`` for the process lifetime."""

    def __init__(
        self,
        alb_arn: str,
        region: str,
        fetch_key: Callable[[str], str] = _fetch,
        leeway_s: int = 60,
    ) -> None:
        self._alb_arn, self._region = alb_arn, region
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

    def principal(
        self, token: str, groups: RoleGroups, groups_claim: str, default_role: Role | None
    ) -> Principal:
        claims = self.claims(token)
        raw = claims.get(groups_claim, [])
        names = [str(g) for g in raw] if isinstance(raw, list) else [str(raw)]
        role = groups.role_for(names) or default_role
        if role is None:
            raise AuthRejectedError(403, "no console role for this user")
        email = claims.get("email")
        return Principal(user=str(claims["sub"]), email=str(email) if email else None, role=role)
