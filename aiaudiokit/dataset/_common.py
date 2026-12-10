"""Small shared pieces of the dataset layer: caveats, CSV escaping, JSON lines, counters."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..guidance import caveat_text

__all__ = [
    "ESCAPE_MARK",
    "FORMULA_PREFIXES",
    "Caveat",
    "caveat",
    "escape_text",
    "json_line",
    "sorted_counts",
    "unescape_text",
]

#: First characters that make a text cell a formula in common spreadsheet programs.
FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
#: Marker put in front of an escaped text cell.
ESCAPE_MARK = "'"


def escape_text(value: str) -> str:
    """``value`` with a leading apostrophe if it starts like a formula or with ``'``
    (spreadsheet formula injection); ``unescape_text`` reverses it exactly."""
    return ESCAPE_MARK + value if value.startswith((*FORMULA_PREFIXES, ESCAPE_MARK)) else value


def unescape_text(value: str) -> str:
    """Inverse of ``escape_text``."""
    return value[1:] if value.startswith(ESCAPE_MARK) else value


@dataclass(frozen=True)
class Caveat:
    """A plain-language remark about a dataset result as a whole, with a stable code."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


def caveat(code: str, *parts: str, **values: Any) -> Caveat:
    """The caveat ``code`` with its words from ``aiaudiokit.guidance.WORDING``."""
    return Caveat(code, caveat_text(code, *parts, **values))


def sorted_counts(counter: Counter[Any]) -> dict[str, int]:
    return {str(k): counter[k] for k in sorted(counter, key=lambda k: (str(type(k)), k))}


def json_line(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
