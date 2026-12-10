"""The capability record: what one public operation offers an agent.

A ``Capability`` is built from the function itself (signature, type hints, docstring, read
by ``aiaudiokit.capabilities.introspect``) plus a short declaration in
``aiaudiokit.capabilities.catalog`` (output schema, limits, codes, side effects, gate,
privacy notes, example). Field names follow the capability records of the sister kits, so an
agent reads every registry the same way.

What it does not do: run anything (``aiaudiokit.capabilities.invoke`` does, on request).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CAPABILITY_JSON_SCHEMA",
    "CAPABILITY_SCHEMA",
    "Capability",
    "ParamKind",
    "ParamSpec",
    "SideEffect",
]

#: Schema id of ``Capability.to_dict()``.
CAPABILITY_SCHEMA = "aiaudiokit.capability/1"


class ParamKind:
    """How an agent supplies one argument. Plain strings, so they serialise as they are."""

    #: A JSON value checked against the generated schema (a limits object becomes the
    #: dataclass, a list becomes the tuple or set the function expects).
    VALUE = "value"
    #: A path to one audio file; the function loads it safely itself.
    AUDIO = "audio"
    #: A path to one audio file that ``invoke`` loads with ``load_audio`` (default limits)
    #: and passes as an ``AudioClip``, for functions that take a clip.
    AUDIO_CLIP = "audio_clip"
    #: A path to an existing folder that is read.
    FOLDER = "folder"
    #: A path to an existing file that is read (a manifest, a records folder or file).
    FILE = "file"
    #: A path to a file that is written.
    OUT_FILE = "out_file"
    #: A path to a folder that is written (created if missing).
    OUT_FOLDER = "out_folder"
    #: ``{"$step": "<name>"}``: the result object of an earlier call.
    STEP = "step"


class SideEffect:
    """What a capability does outside its arguments and result."""

    READS_FILE = "reads_file"
    READS_FOLDER = "reads_folder"
    WRITES_FILES = "writes_files"
    #: Turns speech into text (the content of what people said).
    PROCESSES_SPEECH = "processes_speech"


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """One argument of a capability as an agent supplies it."""

    name: str
    kind: str
    schema: dict[str, Any]
    required: bool
    description: str = ""
    #: For ``STEP`` arguments: the Python type of the result expected (``AudioIndex``).
    step_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "name": self.name,
            "kind": self.kind,
            "required": self.required,
            "description": self.description,
            "step_type": self.step_type or None,
        }


@dataclass(frozen=True, slots=True)
class Capability:
    """One public operation, described for discovery and calling.

    ``id``: stable ``audio.<...>`` identifier. ``engine``: owning subpackage. ``function``:
    dotted path of the callable. ``summary``: first paragraph of its docstring. ``params``:
    arguments an agent may supply, in signature order; ``hidden``: arguments left at their
    defaults, with the reason. ``output_schema`` / ``output_version``: schema id and version
    of the result's ``to_dict()`` (``None`` when the result has no versioned schema of its
    own; ``output_pointer`` then or additionally names the part of a schema it matches).
    ``limits``: the limit classes applied, with their default values. ``codes``: finding,
    caveat or problem code families the result can carry. ``errors``: error codes it may
    raise. ``side_effects``: ``SideEffect`` values. ``gated``: every call needs a person's
    approval (``gate_reason`` says why). ``privacy``: what is and is not read from or
    written about people, places and devices. ``extra``: optional package group always
    needed (``None``: the core install); ``param_extras``: ``{param: {value: extra}}``.
    """

    id: str
    engine: str
    function: str
    summary: str
    params: tuple[ParamSpec, ...]
    hidden: Mapping[str, str]
    output_type: str
    output_schema: str | None
    output_version: str | None
    output_pointer: str
    limits: Mapping[str, Mapping[str, Any]]
    codes: tuple[str, ...]
    errors: tuple[str, ...]
    side_effects: tuple[str, ...]
    gated: bool
    gate_reason: str
    privacy: tuple[str, ...]
    preconditions: tuple[str, ...]
    example: Mapping[str, Any]
    extra: str | None = None
    param_extras: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    #: For a method: the ``STEP`` argument that holds the object it is called on.
    bound_to: str = ""
    certification: str = "NOT_CERTIFIED"
    call: Callable[..., Any] | None = field(default=None, repr=False, compare=False)

    @property
    def input_schema(self) -> dict[str, Any]:
        """JSON Schema (draft 2020-12) of the arguments object."""
        return {
            "type": "object",
            "properties": {p.name: p.schema for p in self.params},
            "required": [p.name for p in self.params if p.required],
            "additionalProperties": False,
        }

    def param(self, name: str) -> ParamSpec | None:
        """The argument called ``name``, if an agent may supply it."""
        for p in self.params:
            if p.name == name:
                return p
        return None

    def to_dict(self, *, available: bool | None = None) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; ``available`` when known."""
        return {
            "schema": CAPABILITY_SCHEMA,
            "id": self.id,
            "engine": self.engine,
            "function": self.function,
            "summary": self.summary,
            "inputs": self.input_schema,
            "parameters": [p.to_dict() for p in self.params],
            "hidden_parameters": dict(self.hidden),
            "outputs": {
                "type": self.output_type,
                "schema": self.output_schema,
                "schema_version": self.output_version,
                "pointer": self.output_pointer or None,
            },
            "limits": {k: dict(v) for k, v in self.limits.items()},
            "codes": list(self.codes),
            "errors": list(self.errors),
            "side_effects": list(self.side_effects),
            "gated": self.gated,
            "gate_reason": self.gate_reason,
            "privacy": list(self.privacy),
            "preconditions": list(self.preconditions),
            "example": dict(self.example),
            "extra": self.extra,
            "param_extras": {k: dict(v) for k, v in self.param_extras.items()},
            "available": available,
            "certification": self.certification,
        }


_TEXT: dict[str, Any] = {"type": "string"}
_TEXTS: dict[str, Any] = {"type": "array", "items": _TEXT}
_NULL_TEXT: dict[str, Any] = {"type": ["string", "null"]}

#: JSON Schema (draft 2020-12) of ``Capability.to_dict()`` (``docs/capability.schema.json``).
CAPABILITY_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": CAPABILITY_SCHEMA,
    "type": "object",
    "required": [
        "schema",
        "id",
        "engine",
        "function",
        "summary",
        "inputs",
        "parameters",
        "hidden_parameters",
        "outputs",
        "limits",
        "codes",
        "errors",
        "side_effects",
        "gated",
        "gate_reason",
        "privacy",
        "preconditions",
        "example",
        "extra",
        "param_extras",
        "available",
        "certification",
    ],
    "properties": {
        "schema": {"const": CAPABILITY_SCHEMA},
        "id": {"type": "string", "pattern": r"^audio(\.[a-z_]+)+$"},
        "engine": _TEXT,
        "function": _TEXT,
        "summary": _TEXT,
        "inputs": {"type": "object", "required": ["type", "properties", "required"]},
        "parameters": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "kind", "required", "description", "step_type"],
                "properties": {
                    "name": _TEXT,
                    "kind": {
                        "enum": [
                            ParamKind.VALUE,
                            ParamKind.AUDIO,
                            ParamKind.AUDIO_CLIP,
                            ParamKind.FOLDER,
                            ParamKind.FILE,
                            ParamKind.OUT_FILE,
                            ParamKind.OUT_FOLDER,
                            ParamKind.STEP,
                        ]
                    },
                    "required": {"type": "boolean"},
                    "description": _TEXT,
                    "step_type": _NULL_TEXT,
                },
            },
        },
        "hidden_parameters": {"type": "object", "additionalProperties": _TEXT},
        "outputs": {
            "type": "object",
            "required": ["type", "schema", "schema_version", "pointer"],
            "properties": {
                "type": _TEXT,
                "schema": _NULL_TEXT,
                "schema_version": _NULL_TEXT,
                "pointer": _NULL_TEXT,
            },
        },
        "limits": {"type": "object", "additionalProperties": {"type": "object"}},
        "codes": _TEXTS,
        "errors": _TEXTS,
        "side_effects": {
            "type": "array",
            "items": {
                "enum": [
                    SideEffect.READS_FILE,
                    SideEffect.READS_FOLDER,
                    SideEffect.WRITES_FILES,
                    SideEffect.PROCESSES_SPEECH,
                ]
            },
        },
        "gated": {"type": "boolean"},
        "gate_reason": _TEXT,
        "privacy": _TEXTS,
        "preconditions": _TEXTS,
        "example": {"type": "object"},
        "extra": _NULL_TEXT,
        "param_extras": {"type": "object"},
        "available": {"type": ["boolean", "null"]},
        "certification": _TEXT,
    },
    "additionalProperties": False,
}
