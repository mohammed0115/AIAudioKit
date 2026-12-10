"""``load_audio``: read one untrusted audio file into an ``AudioClip``; ``probe_audio``: the
same facts from the headers only.

Order of checks (each failure has a stable error code, ``aiaudiokit.errors``):

1. byte size against ``LoadLimits.max_bytes`` (before reading; empty input is corrupt);
2. container format from the magic bytes (``sniff_format``), never from the extension, then
   the allow-list;
3. header facts (sample rate, channels, declared duration) against the limits, before any
   decoding;
4. decoding: WAV PCM/float in Python; every other format through ffmpeg with a timeout,
   a duration cut and an output cap (decompression guard);
5. the decoded clip against the limits again (sample rate, channels, duration), and every
   sample must be finite.

Tags are reported as kinds in ``metadata_present`` (``id3v2``, ``vorbis_comment``,
``picture``, ``riff_info``, ``mp4_tags``, ``container_tags``...); their values are never read
into the result.
"""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt

from ..errors import (
    AudioLoadError,
    AudioTooLargeError,
    CorruptAudioError,
    InvalidAudioError,
    UnrecognisedFormatError,
    UnsupportedFormatError,
)
from ..limits import LoadLimits
from .ffmpeg import decode_with_ffmpeg, ffprobe, ffprobe_path
from .headers import HeaderFacts, flac_facts, mp3_facts, mp4_tags, ogg_facts
from .sniff import SNIFF_BYTES, Sniffed, sniff_format
from .wav import WavInfo, decode_pcm, read_wav_info

__all__ = ["AudioClip", "AudioProbe", "AudioSource", "load_audio", "probe_audio"]

#: A file path or the file's bytes.
AudioSource = str | os.PathLike[str] | bytes
FloatArray = npt.NDArray[np.float32]

#: Formats whose codec name and tags are asked of ffprobe (not parsed in Python).
_PROBED = frozenset({"mp4", "webm", "aac", "aiff", "amr", "caf"})


@dataclass(frozen=True, eq=False)
class AudioClip:
    """Decoded audio. ``samples``: float32 ``(frames, channels)``, nominally in [-1, 1]
    (lossy decoders can overshoot slightly). ``format``: the container (``FORMATS`` key);
    ``codec``: the codec when known; ``source_bytes``: input size; ``decoder``: ``"builtin"``
    (WAV) , ``"ffmpeg"`` or ``"array"``; ``bits``: stored bit depth when the header says;
    ``metadata_present``: tag kinds found (values never read)."""

    samples: FloatArray = field(repr=False)
    sample_rate: int
    format: str | None = None
    codec: str | None = None
    source_bytes: int | None = None
    decoder: str = "array"
    bits: int | None = None
    metadata_present: tuple[str, ...] = ()

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return self.frames / float(self.sample_rate)

    def mono(self) -> FloatArray:
        """The channels averaged into one float32 signal (a copy when stereo)."""
        if self.channels == 1:
            return self.samples[:, 0]
        out: FloatArray = self.samples.mean(axis=1, dtype=np.float64).astype(np.float32)
        return out

    @classmethod
    def from_array(cls, samples: Any, sample_rate: int) -> AudioClip:
        """A clip from an array: 1-D (mono) or 2-D ``(frames, channels)``. Floats are kept
        as they are; int16/int32/uint8 PCM is scaled to [-1, 1). Raises
        ``InvalidAudioError`` for other shapes or dtypes, empty or non-finite data, and
        ``InvalidParameterError``-like ``InvalidAudioError`` for a bad sample rate."""
        if (
            not isinstance(sample_rate, int)
            or isinstance(sample_rate, bool)
            or not 0 < sample_rate <= 10_000_000
        ):
            raise InvalidAudioError(f"sample_rate must be a positive integer, got {sample_rate!r}")
        arr = np.asarray(samples)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] == 0 or not 0 < arr.shape[1] <= 64:
            raise InvalidAudioError(
                f"samples must be 1-D or (frames, channels) with 1-64 channels, got {arr.shape}"
            )
        if arr.dtype == np.int16:
            out = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            out = (arr.astype(np.float64) / 2147483648.0).astype(np.float32)
        elif arr.dtype == np.uint8:
            out = (arr.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(arr.dtype, np.floating):
            out = arr.astype(np.float32)
        else:
            raise InvalidAudioError(f"unsupported sample dtype {arr.dtype}")
        if not np.isfinite(out).all():
            raise InvalidAudioError("samples hold NaN or infinite values")
        return cls(np.ascontiguousarray(out), sample_rate)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe description (no samples)."""
        return {
            "format": self.format,
            "codec": self.codec,
            "decoder": self.decoder,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 6),
            "bits": self.bits,
            "source_bytes": self.source_bytes,
            "metadata_present": list(self.metadata_present),
        }


@dataclass(frozen=True)
class AudioProbe:
    """Header facts of one file, without decoding it. ``method``: ``"header"`` (parsed in
    Python), ``"ffprobe"`` or ``"none"`` (format known, no facts: ffprobe missing)."""

    format: str
    codec: str | None
    sample_rate: int | None
    channels: int | None
    duration_s: float | None
    bits: int | None
    source_bytes: int
    metadata_present: tuple[str, ...]
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_s": None if self.duration_s is None else round(self.duration_s, 6),
            "bits": self.bits,
            "source_bytes": self.source_bytes,
            "metadata_present": list(self.metadata_present),
            "method": self.method,
        }


# ---- shared steps ---------------------------------------------------------------------------


def _too_large(name: str, limit: float, observed: float, unit: str) -> AudioTooLargeError:
    return AudioTooLargeError(
        f"{name}={limit} exceeded: {observed} {unit}".rstrip(),
        limit_name=name,
        limit_value=limit,
        observed_value=observed,
        unit=unit,
    )


def _check_size(size: int, lim: LoadLimits) -> None:
    if size == 0:
        raise CorruptAudioError("empty input (0 bytes)")
    if size > lim.max_bytes:
        raise _too_large("max_bytes", lim.max_bytes, size, "bytes")


def _check_format(head: bytes, lim: LoadLimits) -> Sniffed:
    sniffed = sniff_format(head)
    if sniffed.format is None:
        raise UnrecognisedFormatError("the first bytes match no known audio format")
    if sniffed.format not in lim.allowed_formats:
        raise UnsupportedFormatError(
            f"format {sniffed.format!r} is not in LoadLimits.allowed_formats"
        )
    return sniffed


def _check_facts(
    rate: int | None, channels: int | None, duration: float | None, lim: LoadLimits
) -> None:
    if channels is not None and channels > lim.max_channels:
        raise _too_large("max_channels", lim.max_channels, channels, "channels")
    if rate is not None and rate > lim.max_sample_rate:
        raise _too_large("max_sample_rate", lim.max_sample_rate, rate, "Hz")
    if rate is not None and rate < lim.min_sample_rate:
        raise AudioTooLargeError(
            f"sample rate {rate} Hz is below min_sample_rate={lim.min_sample_rate}",
            limit_name="min_sample_rate",
            limit_value=lim.min_sample_rate,
            observed_value=rate,
            unit="Hz",
        )
    if duration is not None and duration > lim.max_duration_s:
        raise _too_large("max_duration_s", lim.max_duration_s, round(duration, 3), "s")
    if rate and channels and duration is not None:
        decoded = duration * rate * channels * 4
        if decoded > lim.max_decoded_bytes:
            raise _too_large("max_decoded_bytes", lim.max_decoded_bytes, int(decoded), "bytes")


@contextmanager
def _as_file(source: AudioSource) -> Iterator[tuple[str | None, BinaryIO, int]]:
    """``(path or None, open binary handle, size)``."""
    if isinstance(source, bytes | bytearray | memoryview):
        data = bytes(source)
        yield None, io.BytesIO(data), len(data)
        return
    path = os.fspath(source)
    try:
        st = os.stat(path)
    except OSError as exc:
        raise AudioLoadError(f"cannot read {os.path.basename(path)!r}: {exc.strerror}") from exc
    if not os.path.isfile(path):
        raise AudioLoadError(f"not a regular file: {os.path.basename(path)!r}")
    try:
        with open(path, "rb") as fh:
            yield path, fh, st.st_size
    except OSError as exc:
        raise AudioLoadError(f"cannot read {os.path.basename(path)!r}: {exc.strerror}") from exc


@contextmanager
def _path_for(path: str | None, fh: BinaryIO, suffix: str) -> Iterator[str]:
    """A path ffmpeg can open: the file itself, or bytes copied to a private temp file."""
    if path is not None:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="aiaudiokit-") as tmp:
        target = os.path.join(tmp, "input" + suffix)
        fh.seek(0)
        with open(target, "wb") as out:
            out.write(fh.read())
        yield target


def _header_facts(fh: BinaryIO, size: int, sniffed: Sniffed) -> HeaderFacts | WavInfo | None:
    fmt = sniffed.format
    if fmt == "wav" and not sniffed.variant:
        return read_wav_info(fh, size)
    if fmt == "flac":
        facts = flac_facts(fh, size)
        if facts is None:
            raise CorruptAudioError("bad FLAC metadata blocks")
        return facts
    if fmt == "ogg":
        return ogg_facts(fh, size)
    if fmt == "mp3":
        facts = mp3_facts(fh, size)
        return HeaderFacts(codec=facts.codec or sniffed.codec, metadata=facts.metadata)
    if fmt == "mp4":
        return HeaderFacts(metadata=mp4_tags(fh, size))
    return HeaderFacts(codec=sniffed.codec)


def _facts_tuple(
    facts: HeaderFacts | WavInfo | None,
) -> tuple[str | None, int | None, int | None, float | None, int | None, tuple[str, ...]]:
    if facts is None:
        return None, None, None, None, None, ()
    if isinstance(facts, WavInfo):
        return (
            facts.codec,
            facts.sample_rate,
            facts.channels,
            facts.frames / facts.sample_rate,
            facts.bits,
            facts.metadata,
        )
    return (
        facts.codec,
        facts.sample_rate,
        facts.channels,
        facts.duration_s,
        facts.bits,
        facts.metadata,
    )


# ---- entry points -------------------------------------------------------------------------


def probe_audio(source: AudioSource, *, limits: LoadLimits | None = None) -> AudioProbe:
    """Header facts of one file (format, codec, sample rate, channels, duration, tag kinds)
    without decoding the audio. WAV, FLAC and Ogg headers are parsed in Python; other
    formats ask ffprobe when it is installed (``method`` says which).

    Raises the same errors as ``load_audio`` for size, format, header and limits."""
    lim = limits or LoadLimits()
    with _as_file(source) as (path, fh, size):
        _check_size(size, lim)
        sniffed = _check_format(fh.read(SNIFF_BYTES), lim)
        fmt = sniffed.format or ""
        codec, rate, channels, duration, bits, kinds = _facts_tuple(
            _header_facts(fh, size, sniffed)
        )
        method = "header" if rate is not None else "none"
        if rate is None or codec is None or fmt in _PROBED:
            with _path_for(path, fh, "." + fmt) as p:
                pr = ffprobe(p, fmt, float(lim.decode_timeout_s))
            if pr is not None:
                codec = codec or pr.codec
                rate, channels = rate or pr.sample_rate, channels or pr.channels
                duration = duration if duration is not None else pr.duration_s
                bits = bits or pr.bits
                if pr.has_tags and not kinds:
                    kinds = ("container_tags",)
                method = "ffprobe" if method == "none" else method
            elif rate is None and ffprobe_path() is not None:
                raise CorruptAudioError(f"ffprobe could not read the {fmt} header")
        _check_facts(rate, channels, duration, lim)
        return AudioProbe(fmt, codec, rate, channels, duration, bits, size, kinds, method)


def load_audio(source: AudioSource, *, limits: LoadLimits | None = None) -> AudioClip:
    """Load one audio file (a path or its bytes) safely into an ``AudioClip``.

    ``limits``: ``LoadLimits`` (bytes, duration, channels, sample rate, decoded size,
    decoder timeout, allowed formats). WAV PCM/float is decoded in Python; every other
    format needs ffmpeg on PATH.

    Raises ``CorruptAudioError`` (empty, truncated, malformed), ``UnrecognisedFormatError``,
    ``UnsupportedFormatError``, ``AudioTooLargeError``, ``DecodeTimeoutError``,
    ``DecoderMissingError`` (ffmpeg needed and missing) and ``AudioLoadError`` (unreadable),
    each with a stable ``code``."""
    lim = limits or LoadLimits()
    with _as_file(source) as (path, fh, size):
        _check_size(size, lim)
        sniffed = _check_format(fh.read(SNIFF_BYTES), lim)
        fmt = sniffed.format or ""
        facts = _header_facts(fh, size, sniffed)
        codec, rate, channels, duration, bits, kinds = _facts_tuple(facts)
        _check_facts(rate, channels, duration, lim)
        if isinstance(facts, WavInfo) and facts.builtin:
            fh.seek(facts.data_offset)
            samples = decode_pcm(fh.read(facts.data_size), facts)
            rate_out, decoder = facts.sample_rate, "builtin"
            if samples.shape[0] == 0:
                raise CorruptAudioError("the WAV data chunk holds no complete frame")
        else:
            with _path_for(path, fh, "." + fmt) as p:
                if fmt in _PROBED:
                    pr = ffprobe(p, fmt, float(lim.decode_timeout_s))
                    if pr is not None:
                        codec, bits = codec or pr.codec, bits or pr.bits
                        if pr.has_tags and not kinds:
                            kinds = ("container_tags",)
                samples, rate_out = decode_with_ffmpeg(p, fmt, lim)
            decoder = "ffmpeg"
    clip_duration = samples.shape[0] / rate_out
    _check_facts(rate_out, samples.shape[1], clip_duration, lim)
    if not np.isfinite(samples).all():
        raise CorruptAudioError("the decoded samples hold NaN or infinite values")
    return AudioClip(
        samples=samples,
        sample_rate=int(rate_out),
        format=fmt,
        codec=codec,
        source_bytes=size,
        decoder=decoder,
        bits=bits,
        metadata_present=tuple(sorted(set(kinds))),
    )
