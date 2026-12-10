"""Console sign-in through a trusted reverse proxy.

With ``PEYTO_CONSOLE_AUTH=proxy`` the console takes the signed-in user from the headers that
oauth2-proxy sets (``X-Auth-Request-User``, ``-Email`` and ``-Groups``) and maps the groups to a
role. The headers are trusted only in that mode, and only because the proxy overwrites whatever
the client sent and the console is unreachable except through the proxy (docs/console.md). With
the default ``none`` the headers are ignored and no one is signed in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum

__all__ = [
    "AUTH_ENV",
    "AuthMode",
    "AuthRejectedError",
    "Principal",
    "Role",
    "RoleGroups",
    "auth_mode_from_env",
    "principal_from_headers",
]

AUTH_ENV = "PEYTO_CONSOLE_AUTH"
USER_HEADER = "X-Auth-Request-User"
EMAIL_HEADER = "X-Auth-Request-Email"
GROUPS_HEADER = "X-Auth-Request-Groups"
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403


class AuthMode(StrEnum):
    """How the console learns who is signed in."""

    NONE = "none"
    PROXY = "proxy"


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
    """Read ``PEYTO_CONSOLE_AUTH`` (``none`` by default).

    Raises:
        ValueError: If the value is neither ``none`` nor ``proxy``.
    """
    raw = env.get(AUTH_ENV, "").strip().lower() or AuthMode.NONE.value
    try:
        return AuthMode(raw)
    except ValueError:
        allowed = ", ".join(m.value for m in AuthMode)
        raise ValueError(f"{AUTH_ENV} must be one of {allowed}, got {raw!r}") from None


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


def _header(headers: Mapping[str, str], name: str) -> str | None:
    # Starlette headers are case-insensitive; a plain dict in tests is not.
    lowered = {k.lower(): v for k, v in headers.items()}
    value = lowered.get(name.lower(), "").strip()
    return value or None


def principal_from_headers(headers: Mapping[str, str], mapping: RoleGroups) -> Principal:
    """Build the signed-in principal from the proxy's headers.

    Raises:
        AuthRejectedError: 401 when the user header is missing, 403 when the groups header is
            missing or none of the groups grants a role.
    """
    user = _header(headers, USER_HEADER)
    raw_groups = _header(headers, GROUPS_HEADER)
    if user is None:
        raise AuthRejectedError(HTTP_UNAUTHORIZED, "sign-in required")
    role = mapping.role_for(_split_groups(raw_groups or ""))
    if role is None:
        raise AuthRejectedError(HTTP_FORBIDDEN, "your account has no console role")
    return Principal(user=user, email=_header(headers, EMAIL_HEADER), role=role)
