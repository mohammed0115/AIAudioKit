"""Resource limits for loading untrusted audio (``LoadLimits``).

Every limit is checked as early as possible: the byte size before reading, the header
(sample rate, channels, declared duration) before decoding, and the decoded size while the
decoder runs (decompression guard: decoding stops as soon as the output would pass
``max_decoded_bytes``, so a tiny file that expands to hours of audio never fills memory).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import InvalidParameterError

__all__ = ["FORMATS", "LoadLimits"]

#: Every container format the library recognises from its first bytes, with what it is.
FORMATS: dict[str, str] = {
    "wav": "RIFF/WAVE (RF64/BW64 too); PCM 8/16/24/32-bit and float 32/64 decoded in Python",
    "flac": "native FLAC",
    "ogg": "Ogg (Opus, Vorbis, FLAC, Speex); WhatsApp-style voice notes are Ogg Opus",
    "mp3": "MPEG audio layer III (and I/II), with or without an ID3v2 tag",
    "mp4": "ISO-BMFF/QuickTime (m4a, mp4, 3gp, mov); the first audio stream is used",
    "webm": "Matroska/WebM; the first audio stream is used",
    "aac": "raw AAC in ADTS frames",
    "aiff": "AIFF/AIFF-C",
    "amr": "AMR narrow-band / wide-band (#!AMR)",
    "caf": "Core Audio Format",
}


@dataclass(frozen=True)
class LoadLimits:
    """Caps on one audio input. Breaking one raises ``AudioTooLargeError`` (or
    ``DecodeTimeoutError``), never a silent partial result.

    The defaults fit voice notes and recordings up to 30 minutes on a small machine; raise
    them for long recordings (memory is about ``duration * sample_rate * channels * 4``
    bytes as float32)."""

    #: File size, at most.
    max_bytes: int = 256 * 1024 * 1024
    #: Decoded duration in seconds, at most.
    max_duration_s: float = 1800.0
    #: Channels, at most.
    max_channels: int = 8
    #: Lowest accepted sample rate in Hz.
    min_sample_rate: int = 1000
    #: Highest accepted sample rate in Hz.
    max_sample_rate: int = 384_000
    #: Decoded float32 bytes, at most (the decompression guard).
    max_decoded_bytes: int = 768 * 1024 * 1024
    #: Wall-clock seconds the external decoder (ffmpeg) may run, at most.
    decode_timeout_s: float = 120.0
    #: Container formats accepted (``FORMATS`` keys).
    allowed_formats: frozenset[str] = field(default_factory=lambda: frozenset(FORMATS))

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_channels", "min_sample_rate", "max_sample_rate"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise InvalidParameterError(f"LoadLimits.{name} must be a positive integer")
        if (
            not isinstance(self.max_decoded_bytes, int)
            or isinstance(self.max_decoded_bytes, bool)
            or self.max_decoded_bytes <= 0
        ):
            raise InvalidParameterError("LoadLimits.max_decoded_bytes must be a positive integer")
        for name in ("max_duration_s", "decode_timeout_s"):
            value = getattr(self, name)
            if not isinstance(value, int | float) or isinstance(value, bool) or not value > 0:
                raise InvalidParameterError(f"LoadLimits.{name} must be a positive number")
        if self.min_sample_rate > self.max_sample_rate:
            raise InvalidParameterError("LoadLimits.min_sample_rate > max_sample_rate")
        allowed = frozenset(self.allowed_formats)
        unknown = sorted(allowed - set(FORMATS))
        if unknown:
            raise InvalidParameterError(
                f"LoadLimits.allowed_formats: unknown formats {unknown}; known: {sorted(FORMATS)}"
            )
        object.__setattr__(self, "allowed_formats", allowed)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe mapping (formats sorted)."""
        return {
            "max_bytes": self.max_bytes,
            "max_duration_s": float(self.max_duration_s),
            "max_channels": self.max_channels,
            "min_sample_rate": self.min_sample_rate,
            "max_sample_rate": self.max_sample_rate,
            "max_decoded_bytes": self.max_decoded_bytes,
            "decode_timeout_s": float(self.decode_timeout_s),
            "allowed_formats": sorted(self.allowed_formats),
        }
