"""Build a capability's argument schema from the function itself.

The signature gives names, defaults and which arguments are required; the type hints
(``typing.get_type_hints``) give the JSON types; the docstring gives descriptions (the
library writes them as ``name``: text). A limits or thresholds
dataclass whose fields all map to JSON becomes a nested object schema with the defaults,
so an agent can change one limit without writing Python. A declaration says only what the
code cannot: which arguments are paths, audio files or earlier results, and which stay at their
defaults (and why).

What it does not do: run the function or import anything optional.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import os
import re
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from .types import ParamKind, ParamSpec

__all__ = [
    "STEP_SCHEMA",
    "CapabilityDeclarationError",
    "dataclass_defaults",
    "docstring_params",
    "param_specs",
    "summary_text",
    "type_schema",
]


class CapabilityDeclarationError(RuntimeError):
    """A declaration disagrees with its function (a defect, found when the registry builds)."""


_PATH_SCHEMA: dict[str, Any] = {"type": "string", "minLength": 1}
STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"$step": {"type": "string", "minLength": 1}},
    "required": ["$step"],
    "additionalProperties": False,
}
_SCALARS: dict[Any, dict[str, Any]] = {
    bool: {"type": "boolean"},
    int: {"type": "integer"},
    float: {"type": "number"},
    str: {"type": "string"},
}
_ARRAYS = (list, tuple, set, frozenset, Iterable, Sequence)


def _is_path(tp: Any) -> bool:
    return tp is os.PathLike or typing.get_origin(tp) is os.PathLike


def _json_default(value: Any) -> Any:
    """``value`` as JSON, or a sentinel ``...`` when it has no JSON form."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, enum.Enum):
        return _json_default(value.value)
    if isinstance(value, tuple | list | frozenset | set):
        items = [_json_default(v) for v in value]
        if any(v is ... for v in items):
            return ...
        return sorted(items) if isinstance(value, frozenset | set) else items
    return ...


def dataclass_defaults(cls: type) -> dict[str, Any]:
    """Field -> default (as JSON) of a dataclass, nested dataclasses as dicts."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            value: Any = f.default
        elif f.default_factory is not dataclasses.MISSING:
            value = f.default_factory()
        else:
            continue
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            out[f.name] = dataclass_defaults(type(value))
        else:
            js = _json_default(value)
            if js is not ...:
                out[f.name] = js
    return out


def _dataclass_schema(cls: type) -> dict[str, Any] | None:
    hints = typing.get_type_hints(cls)
    props: dict[str, Any] = {}
    defaults = dataclass_defaults(cls)
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        schema = type_schema(hints[f.name])
        if schema is None:
            return None
        if f.name in defaults and not isinstance(defaults[f.name], dict):
            schema = {**schema, "default": defaults[f.name]}
        props[f.name] = schema
    return {"type": "object", "properties": props, "additionalProperties": False}


def type_schema(tp: Any) -> dict[str, Any] | None:
    """JSON Schema of a type hint, or ``None`` when no JSON value fits it. Members of a
    union that cannot be JSON (sample arrays, bytes, callables) are dropped; ``None``
    is dropped too (leave the argument out to get the default)."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        options = [type_schema(a) for a in typing.get_args(tp) if a is not type(None)]
        usable = [o for o in options if o is not None]
        unique = [o for i, o in enumerate(usable) if o not in usable[:i]]
        if not unique:
            return None
        if len(unique) == 1:
            return unique[0]
        return {"anyOf": unique}
    if origin is typing.Literal:
        return {"enum": list(typing.get_args(tp))}
    if tp in _SCALARS:
        return dict(_SCALARS[tp])
    if _is_path(tp):
        return dict(_PATH_SCHEMA)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return {"enum": [m.value for m in tp]}
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return _dataclass_schema(tp)
    if origin in _ARRAYS:
        args = [a for a in typing.get_args(tp) if a is not Ellipsis]
        if origin is tuple and len(args) > 1 and len(set(args)) == 1:
            item = type_schema(args[0])
            return (
                None
                if item is None
                else {"type": "array", "items": item, "minItems": len(args), "maxItems": len(args)}
            )
        if len(args) != 1:
            return None
        item = type_schema(args[0])
        return None if item is None else {"type": "array", "items": item}
    return None


def summary_text(function: Callable[..., Any]) -> str:
    """The first paragraph of the docstring, on one line."""
    doc = inspect.getdoc(function) or ""
    return " ".join(doc.split("\n\n")[0].split())


def docstring_params(function: Callable[..., Any]) -> dict[str, str]:
    """``name -> text`` for every ``name``: text passage of the
    docstring (up to the next such passage or a blank line)."""
    doc = inspect.getdoc(function) or ""
    out: dict[str, str] = {}
    pattern = re.compile(r"``([a-z_]+)``\s*:\s*(.+?)(?=\n\s*\n|``[a-z_]+``\s*:|\Z)", re.S)
    for name, text in pattern.findall(doc):
        out.setdefault(name, " ".join(text.split()).rstrip(" ."))
    return out


_PATH_KINDS = {
    ParamKind.AUDIO,
    ParamKind.AUDIO_CLIP,
    ParamKind.FOLDER,
    ParamKind.FILE,
    ParamKind.OUT_FILE,
    ParamKind.OUT_FOLDER,
}
_KIND_TEXT = {
    ParamKind.AUDIO: "path to one audio file",
    ParamKind.AUDIO_CLIP: "path to one audio file (loaded safely, then passed as a clip)",
    ParamKind.FOLDER: "path to a folder that is read",
    ParamKind.FILE: "path to a file that is read",
    ParamKind.OUT_FILE: "path of a file that is written",
    ParamKind.OUT_FOLDER: "path of a folder that is written (created if missing)",
    ParamKind.STEP: 'the result of an earlier call: {"$step": "<name>"}',
}


def _dataclass_text(tp: Any) -> str:
    """Description of a limits / thresholds argument, from its dataclass."""
    members = (
        typing.get_args(tp) if typing.get_origin(tp) in (typing.Union, types.UnionType) else (tp,)
    )
    for m in members:
        if isinstance(m, type) and dataclasses.is_dataclass(m):
            return (
                f"{m.__name__} fields to change; fields left out keep their defaults "
                "(listed in the schema)"
            )
    return ""


def param_specs(
    function: Callable[..., Any],
    kinds: Mapping[str, str | tuple[str, str]],
    hidden: Mapping[str, str],
    enums: Mapping[str, Sequence[str]],
    descriptions: Mapping[str, str],
    skip_first: bool = False,
) -> tuple[ParamSpec, ...]:
    """The agent-facing arguments of ``function``.

    ``kinds``: name -> ``ParamKind`` (or ``(ParamKind.STEP, type name)``) for arguments that
    are paths or earlier results; others are values typed from the hints. ``hidden``: name
    -> reason, left at the default. ``enums``: closed sets for arguments typed as plain
    strings (or lists of them). ``skip_first``: drop ``self`` of a method.

    Raises ``CapabilityDeclarationError`` when an argument has no JSON form and is neither
    declared nor hidden, when a required argument is hidden, or when a declaration names
    an argument the function does not have.
    """
    sig = inspect.signature(function)
    params = list(sig.parameters.values())[1 if skip_first else 0 :]
    names = {p.name for p in params}
    unknown = (set(kinds) | set(hidden) | set(enums) | set(descriptions)) - names
    if unknown:
        raise CapabilityDeclarationError(
            f"{function.__qualname__}: declared arguments it does not have: {sorted(unknown)}"
        )
    hints = typing.get_type_hints(function)
    docs = docstring_params(function)
    out: list[ParamSpec] = []
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        required = p.default is inspect.Parameter.empty
        if p.name in hidden:
            if required:
                raise CapabilityDeclarationError(
                    f"{function.__qualname__}: required argument {p.name!r} cannot be hidden"
                )
            continue
        declared = kinds.get(p.name)
        step_type = ""
        if isinstance(declared, tuple):
            kind, step_type = declared
        else:
            kind = declared or ParamKind.VALUE
        if kind == ParamKind.STEP:
            schema: dict[str, Any] | None = dict(STEP_SCHEMA)
        elif kind in _PATH_KINDS:
            schema = dict(_PATH_SCHEMA)
        else:
            schema = type_schema(hints.get(p.name, Any))
        if schema is None:
            raise CapabilityDeclarationError(
                f"{function.__qualname__}: argument {p.name!r} has no JSON form; declare its "
                "kind or hide it with a reason"
            )
        if p.name in enums:
            allowed = list(enums[p.name])
            if schema.get("type") == "array":
                schema = {**schema, "items": {"enum": allowed}}
            else:
                schema = {"enum": allowed}
        if not required and kind == ParamKind.VALUE:
            js = _json_default(p.default)
            if js is not ... and js is not None:
                schema = {**schema, "default": js}
        text = (
            descriptions.get(p.name)
            or docs.get(p.name)
            or _KIND_TEXT.get(kind, "")
            or _dataclass_text(hints.get(p.name))
        )
        if text:
            schema = {**schema, "description": text}
        out.append(ParamSpec(p.name, kind, schema, required, text, step_type))
    return tuple(out)
