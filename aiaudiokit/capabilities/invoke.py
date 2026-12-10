"""Check arguments against a capability's input schema and call it.

``validate_instance`` checks a JSON value against the small JSON Schema subset the
registry generates (``type``, ``enum``, ``properties``, ``required``,
``additionalProperties``, ``items``, ``minItems``, ``maxItems``, ``minLength``,
``anyOf``); no ``jsonschema`` dependency. ``invoke`` turns checked arguments into the
Python call: ``{"$step": name}`` becomes the object in ``results[name]``, an
``audio_clip`` path is loaded with ``load_audio`` (default limits), a limits object becomes its
dataclass, and a list becomes the tuple or set the function expects. A gated capability
raises ``ApprovalRequiredError`` unless ``approve=True``: the caller (a person, or the
program acting for one) decides, never the agent alone.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..errors import ApprovalRequiredError, InvalidParameterError
from ..io.loader import load_audio
from .types import Capability, ParamKind

__all__ = ["invoke", "result_to_json", "validate_instance"]

_TYPES: dict[str, Any] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_instance(schema: Mapping[str, Any], value: Any, where: str = "arguments") -> list[str]:
    """Every way ``value`` violates ``schema`` (the subset above). [] means valid."""
    if "anyOf" in schema:
        if any(not validate_instance(s, value, where) for s in schema["anyOf"]):
            return []
        return [f"{where}: matches none of the allowed forms"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where}: {value!r} is not one of {schema['enum']}"]
    declared = schema.get("type")
    kinds = [declared] if isinstance(declared, str) else list(declared or [])
    if kinds and not any(_TYPES[k](value) for k in kinds):
        return [f"{where}: expected {' or '.join(kinds)}, got {type(value).__name__}"]
    kind = next((k for k in kinds if _TYPES[k](value)), None)
    errors: list[str] = []
    if kind == "string" and len(value) < schema.get("minLength", 0):
        errors.append(f"{where}: shorter than {schema['minLength']}")
    if kind == "array":
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{where}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{where}: more than {schema['maxItems']} items")
        for i, item in enumerate(value):
            errors += validate_instance(schema.get("items", {}), item, f"{where}[{i}]")
    if kind == "object":
        props = schema.get("properties", {})
        errors += [f"{where}: missing {k!r}" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            errors += [f"{where}: unknown key {k!r}" for k in value if k not in props]
        for k, v in value.items():
            if k in props:
                errors += validate_instance(props[k], v, f"{where}.{k}")
    return errors


def _members(tp: Any) -> list[Any]:
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        return [m for a in typing.get_args(tp) for m in _members(a)]
    return [tp]


def _convert(tp: Any, value: Any) -> Any:
    """A checked JSON value as the Python value the hint ``tp`` asks for."""
    for member in _members(tp):
        if (
            isinstance(member, type)
            and dataclasses.is_dataclass(member)
            and isinstance(value, dict)
        ):
            hints = typing.get_type_hints(member)
            return member(**{k: _convert(hints[k], v) for k, v in value.items()})
        origin = typing.get_origin(member)
        if isinstance(value, list) and origin in (tuple, frozenset, set):
            args = [a for a in typing.get_args(member) if a is not Ellipsis]
            item = args[0] if args else Any
            items = [_convert(item, v) for v in value]
            return origin(items)
    return value


def _lookup(results: Mapping[str, Any] | None, ref: Any, name: str) -> Any:
    key = ref["$step"]
    if results is None or key not in results:
        raise InvalidParameterError(f"{name}: no earlier result named {key!r} in results")
    return results[key]


def invoke(
    capability: Capability,
    arguments: Mapping[str, Any],
    *,
    results: Mapping[str, Any] | None = None,
    approve: bool = False,
) -> Any:
    """Call ``capability`` with JSON ``arguments``; returns the Python result object (see
    ``result_to_json`` for its JSON form).

    Raises ``InvalidParameterError`` for arguments that break the input schema or name a
    missing earlier result, ``ApprovalRequiredError`` for a gated capability without
    ``approve=True``, and whatever the function itself raises (``AIAudioKitError``
    subclasses with stable codes).
    """
    errors = validate_instance(capability.input_schema, dict(arguments))
    if errors:
        raise InvalidParameterError(f"{capability.id}: " + "; ".join(errors[:5]))
    if capability.gated and not approve:
        raise ApprovalRequiredError(
            f"{capability.id} needs a person's approval: {capability.gate_reason}; "
            "call again with approve=True once approved"
        )
    fn = capability.call
    if fn is None:
        raise InvalidParameterError(f"{capability.id}: no callable attached")
    hints = typing.get_type_hints(fn)
    kwargs: dict[str, Any] = {}
    target: Any = None
    for spec in capability.params:
        if spec.name not in arguments:
            continue
        value = arguments[spec.name]
        if spec.kind == ParamKind.STEP:
            value = _lookup(results, value, spec.name)
            if type(value).__name__ != spec.step_type:
                raise InvalidParameterError(
                    f"{spec.name}: expected a {spec.step_type}, got {type(value).__name__}"
                )
            if spec.name == capability.bound_to:
                target = value
                continue
        elif spec.kind == ParamKind.AUDIO_CLIP:
            value = load_audio(value)
        elif spec.kind == ParamKind.VALUE:
            value = _convert(hints.get(spec.name, Any), value)
        elif Path in _members(hints.get(spec.name, Any)):
            value = Path(value)
        kwargs[spec.name] = value
    if capability.bound_to:
        return getattr(target, fn.__name__)(**kwargs)
    return fn(**kwargs)


def result_to_json(result: Any) -> Any:
    """The JSON form of a capability result: ``to_dict()`` when it has one, lists element
    by element, plain values as they are."""
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if isinstance(result, list | tuple):
        return [result_to_json(r) for r in result]
    return result
