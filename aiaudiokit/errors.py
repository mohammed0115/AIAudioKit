"""Library exceptions. Every error AIAudioKit raises on purpose derives from ``AIAudioKitError``.

Every class carries a stable class-level ``code`` (``<group>.<condition>``), registered in
``ERROR_CODES``. Limit violations derive from ``ResourceLimitError`` and carry the same four
fields everywhere: ``limit_name``, ``limit_value``, ``observed_value`` (``None`` when it is
not known) and ``unit``. Errors survive a pickle round-trip, fields included. Messages never
contain sample data, tag values or absolute paths.
"""

from __future__ import annotations

from typing import Any, ClassVar

__all__ = [
    "ERROR_CODES",
    "AIAudioKitError",
    "ApprovalRequiredError",
    "AudioLoadError",
    "AudioTooLargeError",
    "CorruptAudioError",
    "DecodeTimeoutError",
    "DecoderMissingError",
    "InvalidAudioError",
    "InvalidParameterError",
    "MissingDependencyError",
    "ModelNotAvailableError",
    "ResourceLimitError",
    "TranscriptionError",
    "UnrecognisedFormatError",
    "UnsupportedFormatError",
]


class AIAudioKitError(Exception):
    """Base class of all library errors."""

    code: ClassVar[str] = "error"

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild from the message, then restore keyword fields (process pools, pickling).
        return (self.__class__, self.args, dict(self.__dict__))


class AudioLoadError(AIAudioKitError):
    """The input could not be read or decoded as audio."""

    code: ClassVar[str] = "load.failed"


class UnrecognisedFormatError(AudioLoadError):
    """The first bytes match no audio format the library knows."""

    code: ClassVar[str] = "load.unrecognised"


class UnsupportedFormatError(AudioLoadError):
    """A recognised format that is not on the allow-list (``LoadLimits.allowed_formats``)."""

    code: ClassVar[str] = "load.unsupported_format"


class CorruptAudioError(AudioLoadError):
    """The container or stream is damaged or truncated (bad header, missing data)."""

    code: ClassVar[str] = "load.corrupt"


class DecoderMissingError(AudioLoadError):
    """The format needs the ffmpeg executable and none was found on PATH."""

    code: ClassVar[str] = "decode.tool_missing"


class ResourceLimitError(AIAudioKitError):
    """A configured resource limit was exceeded."""

    code: ClassVar[str] = "limit.exceeded"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str = "",
        limit_value: int | float | None = None,
        observed_value: int | float | None = None,
        unit: str = "",
    ) -> None:
        super().__init__(message)
        self.limit_name = limit_name
        self.limit_value = limit_value
        self.observed_value = observed_value
        self.unit = unit


class AudioTooLargeError(AudioLoadError, ResourceLimitError):
    """The input breaks a byte, duration, channel, sample-rate or decoded-size limit."""

    code: ClassVar[str] = "limit.audio_too_large"


class DecodeTimeoutError(AudioLoadError, ResourceLimitError):
    """The external decoder did not finish within ``LoadLimits.decode_timeout_s``."""

    code: ClassVar[str] = "limit.decode_timeout"


class InvalidAudioError(AIAudioKitError):
    """An in-memory array is not usable audio (wrong dtype, shape, empty, not finite)."""

    code: ClassVar[str] = "input.invalid_audio"


class InvalidParameterError(AIAudioKitError, ValueError):
    """A parameter is outside its valid range."""

    code: ClassVar[str] = "input.invalid_parameter"


class MissingDependencyError(AIAudioKitError, ImportError):
    """An optional package group is not installed; the message names the install command."""

    code: ClassVar[str] = "dependency.missing"


class ModelNotAvailableError(AIAudioKitError):
    """A model is not in the local cache and downloading was not allowed."""

    code: ClassVar[str] = "model.not_available"


class TranscriptionError(AIAudioKitError):
    """The speech-to-text backend failed on this input."""

    code: ClassVar[str] = "transcribe.failed"


class ApprovalRequiredError(AIAudioKitError):
    """A gated capability was called without a person's approval (``aiaudiokit.capabilities``):
    it reads a whole folder, writes files, or processes speech content."""

    code: ClassVar[str] = "capability.approval_required"


#: code -> exception class, for every error the library defines.
ERROR_CODES: dict[str, type[AIAudioKitError]] = {
    cls.code: cls
    for cls in (
        AIAudioKitError,
        AudioLoadError,
        UnrecognisedFormatError,
        UnsupportedFormatError,
        CorruptAudioError,
        DecoderMissingError,
        ResourceLimitError,
        AudioTooLargeError,
        DecodeTimeoutError,
        InvalidAudioError,
        InvalidParameterError,
        MissingDependencyError,
        ModelNotAvailableError,
        TranscriptionError,
        ApprovalRequiredError,
    )
}
