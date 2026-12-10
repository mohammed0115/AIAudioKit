"""Capabilities as JSON tool definitions for agents.

Three shapes of the same information, all vendor-neutral and the same as the sister
kits' (core data library, image kit):

* ``"json_schema"``: ``{capability id: input JSON Schema}``, the plain form;
* ``"function_parameters"``: a list of
  ``{"type": "function", "function": {"name", "description", "parameters"}}``;
* ``"input_schema"``: a list of ``{"name", "description", "input_schema"}``.

A tool name is the capability id with ``.`` replaced by ``__`` (letters, digits and ``_``
only, as most tool interfaces require); ``capability_id_for_tool`` reverses it.

What it does not do: call a tool (``aiaudiokit.capabilities.invoke`` does).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..errors import InvalidParameterError
from .types import Capability

__all__ = ["DIALECT", "TOOL_FORMATS", "capability_id_for_tool", "tool_definitions", "tool_name"]

DIALECT = "https://json-schema.org/draft/2020-12/schema"
TOOL_FORMATS: tuple[str, ...] = ("json_schema", "function_parameters", "input_schema")


def tool_name(capability_id: str) -> str:
    """``audio.dataset.index`` -> ``audio__dataset__index``."""
    return capability_id.replace(".", "__")


def capability_id_for_tool(name: str) -> str:
    """The capability id of a tool name (the reverse of ``tool_name``)."""
    return name.replace("__", ".")


def description(capability: Capability) -> str:
    """The tool description: summary, gate, extra, side effects, privacy, preconditions."""
    parts = [capability.summary]
    if capability.gated:
        parts.append(f"Needs a person's approval before it runs: {capability.gate_reason}.")
    if capability.extra:
        parts.append(f"Needs the optional '{capability.extra}' packages.")
    if capability.side_effects:
        parts.append("Side effects: " + ", ".join(capability.side_effects) + ".")
    if capability.privacy:
        parts.append("Privacy: " + " ".join(capability.privacy))
    if capability.preconditions:
        parts.append("Preconditions: " + "; ".join(capability.preconditions) + ".")
    if any(p.kind == "step" for p in capability.params):
        parts.append('Pass earlier results as {"$step": "<name>"}.')
    return " ".join(parts)


def _schema(capability: Capability) -> dict[str, Any]:
    return {"$schema": DIALECT, "title": capability.id, **capability.input_schema}


def tool_definitions(capabilities: Iterable[Capability], format: str = "json_schema") -> Any:
    """The capabilities in one of ``TOOL_FORMATS``; ``InvalidParameterError`` otherwise."""
    caps = list(capabilities)
    if format == "json_schema":
        return {c.id: _schema(c) for c in caps}
    if format == "function_parameters":
        return [
            {
                "type": "function",
                "function": {
                    "name": tool_name(c.id),
                    "description": description(c),
                    "parameters": c.input_schema,
                },
            }
            for c in caps
        ]
    if format == "input_schema":
        return [
            {"name": tool_name(c.id), "description": description(c), "input_schema": c.input_schema}
            for c in caps
        ]
    raise InvalidParameterError(f"unknown tool format {format!r}; use one of {list(TOOL_FORMATS)}")
