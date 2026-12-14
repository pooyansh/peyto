"""Console sign-in through a trusted reverse proxy.

With ``PEYTO_CONSOLE_AUTH=proxy`` the console takes the signed-in user from the headers that
oauth2-proxy sets (``X-Auth-Request-User``, ``-Email`` and ``-Groups``) and maps the groups to a
role. The headers are trusted only in that mode, and only from a request that carries the shared
secret in ``X-Peyto-Proxy-Secret`` (``PEYTO_CONSOLE_PROXY_TOKEN``, normally read from a file):
the proxy sets it, and any other container that can reach the console's port does not know it.
The proxy also overwrites whatever identity headers the client sent (docs/console.md). With the
``none`` the headers are ignored and no one is signed in; that mode serves every page to anyone
who can reach the port, so it must be chosen explicitly (``PEYTO_CONSOLE_AUTH`` has no default).
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum

from starlette.datastructures import Headers

__all__ = [
    "AUTH_ENV",
    "AuthMode",
    "AuthRejectedError",
    "Principal",
    "Role",
    "RoleGroups",
    "auth_mode_from_env",
    "check_proxy_secret",
    "default_role_from_env",
    "principal_from_headers",
]

AUTH_ENV = "PEYTO_CONSOLE_AUTH"
DEFAULT_ROLE_ENV = "PEYTO_CONSOLE_DEFAULT_ROLE"
# Not ..._SECRET: peyto.config.secrets reads NAME_SECRET as a reference to a secret provider.
PROXY_SECRET_ENV = "PEYTO_CONSOLE_PROXY_TOKEN"
PROXY_SECRET_HEADER = "X-Peyto-Proxy-Secret"
USER_HEADER = "X-Auth-Request-User"
EMAIL_HEADER = "X-Auth-Request-Email"
GROUPS_HEADER = "X-Auth-Request-Groups"
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403


class AuthMode(StrEnum):
    """How the console learns who is signed in."""

    NONE = "none"
    PROXY = "proxy"
    ALB = "alb"


class Role(IntEnum):
    """Console roles, ordered so that a higher role includes the lower ones."""

    VIEWER = 1
    APPROVER = 2
    ADMIN = 3

    @property
    def label(self) -> str:
        """Lower-case name shown on the page."""
        return self.name.lower()

    def at_least(self, other: Role) -> bool:
        """True when this role is ``other`` or a higher one."""
        return self >= other


class AuthRejectedError(Exception):
    """The request carries no usable identity (401) or no role (403)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class Principal:
    """The signed-in user as the proxy reported it."""

    user: str
    email: str | None
    role: Role

    @property
    def display_name(self) -> str:
        """What the page shows: the email when known (the user may be an opaque id)."""
        return self.email or self.user


def auth_mode_from_env(env: Mapping[str, str]) -> AuthMode:
    """Read ``PEYTO_CONSOLE_AUTH``, which has no default (the console fails closed).

    ``none`` is accepted but serves everything to anyone who can reach the port: dev only.

    Raises:
        ValueError: If the variable is unset or empty, or is not a known mode.
    """
    raw = env.get(AUTH_ENV, "").strip().lower()
    allowed = ", ".join(m.value for m in AuthMode)
    if not raw:
        raise ValueError(
            f"{AUTH_ENV} is not set; choose one of {allowed} "
            f"('{AuthMode.NONE.value}' serves every page to anyone: local development only)"
        )
    try:
        return AuthMode(raw)
    except ValueError:
        raise ValueError(f"{AUTH_ENV} must be one of {allowed}, got {raw!r}") from None


def default_role_from_env(env: Mapping[str, str]) -> Role | None:
    """Read ``PEYTO_CONSOLE_DEFAULT_ROLE``: the role of a user no group maps to a role for.

    The default is ``none``: such a user is refused (403), as in proxy mode. ``viewer`` is an
    explicit opt-in. A default of ``approver`` or ``admin`` is never allowed.

    Raises:
        ValueError: If the value is not ``viewer`` or ``none``.
    """
    raw = env.get(DEFAULT_ROLE_ENV, "").strip().lower() or "none"
    if raw == "none":
        return None
    if raw == Role.VIEWER.label:
        return Role.VIEWER
    raise ValueError(f"{DEFAULT_ROLE_ENV} must be viewer or none, got {raw!r}")


def _split_groups(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


@dataclass(frozen=True)
class RoleGroups:
    """Which identity-provider groups grant which role."""

    viewer: frozenset[str]
    approver: frozenset[str]
    admin: frozenset[str]

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> RoleGroups:
        """Read ``PEYTO_CONSOLE_{VIEWER,APPROVER,ADMIN}_GROUPS`` (comma separated lists).

        Defaults are ``peyto-viewer``, ``peyto-approver`` and ``peyto-admin``.

        Raises:
            ValueError: If a variable is set but names no group.
        """
        found: dict[str, frozenset[str]] = {}
        for role in Role:
            var = f"PEYTO_CONSOLE_{role.name}_GROUPS"
            names = _split_groups(env.get(var, f"peyto-{role.label}"))
            if not names:
                raise ValueError(f"{var} must name at least one group")
            found[role.label] = frozenset(names)
        return cls(**found)

    def role_for(self, groups: list[str]) -> Role | None:
        """The highest role any of ``groups`` grants, or None."""
        granted = {
            Role.ADMIN: self.admin,
            Role.APPROVER: self.approver,
            Role.VIEWER: self.viewer,
        }
        for role, names in granted.items():
            if names.intersection(groups):
                return role
        return None


def check_proxy_secret(headers: Headers, expected: str) -> None:
    """Require the proxy's shared secret, before any identity header is read.

    Raises:
        AuthRejectedError: 403 when the header is missing or does not match ``expected``.
    """
    supplied = headers.get(PROXY_SECRET_HEADER, "")
    # Compare bytes: compare_digest raises TypeError for a non-ASCII str.
    if not expected or not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise AuthRejectedError(HTTP_FORBIDDEN, "this request did not come through the sign-in")


def _header(headers: Headers, name: str) -> str | None:
    return headers.get(name, "").strip() or None


def principal_from_headers(headers: Headers, mapping: RoleGroups) -> Principal:
    """Build the signed-in principal from the proxy's headers.

    Raises:
        AuthRejectedError: 401 when the user header is missing, 403 when the groups header is
            missing or none of the groups grants a role.
    """
    user = _header(headers, USER_HEADER)
    if user is None:
        raise AuthRejectedError(HTTP_UNAUTHORIZED, "sign-in required")
    role = mapping.role_for(_split_groups(headers.get(GROUPS_HEADER, "")))
    if role is None:
        raise AuthRejectedError(HTTP_FORBIDDEN, "your account has no console role")
    return Principal(user=user, email=_header(headers, EMAIL_HEADER), role=role)
