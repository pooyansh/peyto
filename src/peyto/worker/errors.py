"""Text that came from a model run, made safe to store and show."""

from __future__ import annotations

import unicodedata

__all__ = ["MAX_ERROR_CHARS", "clean_error"]

MAX_ERROR_CHARS = 2000
_KEEP = frozenset("\n\t")
_UNSAFE = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_ELLIPSIS = "..."


def clean_error(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    """``text`` with control characters (NUL, escapes, bidi marks) replaced, cut to ``limit``.

    Model code controls its error messages, and they end up in the job table and the console.
    Newlines and tabs stay; every other control or format character becomes ``?``, so the text
    cannot carry terminal escapes or a NUL byte (which Postgres refuses).
    """
    cleaned = "".join(
        ch if ch in _KEEP or unicodedata.category(ch) not in _UNSAFE else "?" for ch in text
    )
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - len(_ELLIPSIS)] + _ELLIPSIS
