"""Decode and probe through the ``ffmpeg`` / ``ffprobe`` executables, safely.

* The executables are looked up on ``PATH`` (``shutil.which``); none is bundled. Missing
  ffmpeg raises ``DecoderMissingError`` naming the install route; missing ffprobe only
  makes the index report fewer header facts.
* They run as a subprocess with an argument list (never a shell), stdin closed, a
  wall-clock timeout (``LoadLimits.decode_timeout_s``) and an output cap: decoding stops
  and the process is killed as soon as the output would pass ``LoadLimits.max_decoded_bytes``
  (the decompression guard). ffmpeg is also told to stop after ``max_duration_s``.
* The input demuxer is forced to the format sniffed from the magic bytes (``-f``) and
  only the ``file`` protocol is allowed, so a hostile file cannot make ffmpeg open
  playlists, other files or the network. The path is passed as ``file:<absolute path>``,
  so a name starting with ``-`` is never read as an option.
* Output is 32-bit float WAV on stdout at the source's own rate and channel count, read by
  the library's WAV reader; tags are dropped (``-map_metadata -1``).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import (
    AudioLoadError,
    AudioTooLargeError,
    CorruptAudioError,
    DecoderMissingError,
    DecodeTimeoutError,
)
from ..limits import LoadLimits
from .wav import decode_pcm, read_wav_info

__all__ = [
    "DEMUXERS",
    "INSTALL_HINT",
    "FFprobeFacts",
    "decode_with_ffmpeg",
    "ffmpeg_path",
    "ffprobe",
    "ffprobe_path",
]

#: Sniffed format -> ffmpeg demuxer name passed with ``-f``.
DEMUXERS: dict[str, str] = {
    "wav": "wav",
    "flac": "flac",
    "ogg": "ogg",
    "mp3": "mp3",
    "mp4": "mov",
    "webm": "matroska",
    "aac": "aac",
    "aiff": "aiff",
    "amr": "amr",
    "caf": "caf",
}
INSTALL_HINT = (
    "install ffmpeg and put it on PATH (Debian/Ubuntu: apt install ffmpeg; macOS: brew "
    "install ffmpeg; Windows: choco install ffmpeg or winget install ffmpeg)"
)
_ERR_KEEP = 2000
_PROBE_CAP = 1 << 20


def ffmpeg_path() -> str | None:
    """The ffmpeg executable on PATH (the ``AIAUDIOKIT_FFMPEG`` variable overrides), or
    ``None``."""
    return os.environ.get("AIAUDIOKIT_FFMPEG") or shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    """The ffprobe executable on PATH (``AIAUDIOKIT_FFPROBE`` overrides), or ``None``."""
    return os.environ.get("AIAUDIOKIT_FFPROBE") or shutil.which("ffprobe")


@dataclass
class _Run:
    out: bytes
    err: str
    returncode: int
    timed_out: bool
    over_cap: bool


def _run(args: list[str], max_out: int, timeout: float) -> _Run:
    """Run ``args`` with stdout capped at ``max_out`` bytes and a wall-clock ``timeout``."""
    try:
        proc = subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except OSError as exc:
        raise DecoderMissingError(f"cannot start {os.path.basename(args[0])}: {exc}") from exc
    out = bytearray()
    err = bytearray()
    over = threading.Event()
    assert proc.stdout is not None
    assert proc.stderr is not None
    stdout, stderr = proc.stdout, proc.stderr

    def read_out() -> None:
        while True:
            chunk = stdout.read(1 << 16)
            if not chunk:
                return
            if len(out) + len(chunk) > max_out:
                over.set()
                proc.kill()
                return
            out.extend(chunk)

    def read_err() -> None:
        while True:
            chunk = stderr.read(4096)
            if not chunk:
                return
            err.extend(chunk)
            if len(err) > 2 * _ERR_KEEP:
                del err[: len(err) - _ERR_KEEP]

    threads = [threading.Thread(target=read_out), threading.Thread(target=read_err)]
    for t in threads:
        t.daemon = True
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait()
    for t in threads:
        t.join(timeout=5)
    stdout.close()
    stderr.close()
    text = err.decode("utf-8", "replace")[-_ERR_KEEP:]
    return _Run(bytes(out), text, proc.returncode, timed_out, over.is_set())


def _short(err: str) -> str:
    """The last error line of ffmpeg, without the absolute path of the input."""
    lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
    text = lines[-1] if lines else "no message"
    if "file:" in text:
        text = text.split("file:", 1)[0] + "<input>" + text.rsplit(":", 1)[-1]
    return text[:200]


def decode_with_ffmpeg(
    path: str, fmt: str, limits: LoadLimits
) -> tuple[npt.NDArray[np.float32], int]:
    """``(samples (frames, channels) float32, sample_rate)`` of the first audio stream.

    Raises ``DecoderMissingError`` (no ffmpeg), ``DecodeTimeoutError``,
    ``AudioTooLargeError`` (decoded size or duration over the limits),
    ``CorruptAudioError`` (ffmpeg failed or produced no audio)."""
    exe = ffmpeg_path()
    if exe is None:
        raise DecoderMissingError(f"decoding {fmt} needs ffmpeg: {INSTALL_HINT}")
    args = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        DEMUXERS[fmt],
        "-i",
        "file:" + os.path.abspath(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-t",
        repr(float(limits.max_duration_s) + 1.0),
        "-c:a",
        "pcm_f32le",
        "-f",
        "wav",
        "pipe:1",
    ]
    run = _run(args, limits.max_decoded_bytes + 4096, float(limits.decode_timeout_s))
    if run.over_cap:
        raise AudioTooLargeError(
            f"decoded audio passes max_decoded_bytes={limits.max_decoded_bytes}",
            limit_name="max_decoded_bytes",
            limit_value=limits.max_decoded_bytes,
            unit="bytes",
        )
    if run.timed_out:
        raise DecodeTimeoutError(
            f"ffmpeg did not finish within decode_timeout_s={limits.decode_timeout_s}",
            limit_name="decode_timeout_s",
            limit_value=limits.decode_timeout_s,
            unit="s",
        )
    if run.returncode != 0 or len(run.out) < 44:
        raise CorruptAudioError(f"ffmpeg could not decode the {fmt} input: {_short(run.err)}")
    fh = io.BytesIO(run.out)
    try:
        info = read_wav_info(fh, len(run.out), streamed=True)
    except CorruptAudioError as exc:
        raise AudioLoadError(f"unexpected ffmpeg output: {exc}") from exc
    data = run.out[info.data_offset : info.data_offset + info.data_size]
    samples = decode_pcm(data, info)
    if samples.shape[0] == 0:
        raise CorruptAudioError(f"ffmpeg decoded no audio from the {fmt} input")
    return samples, info.sample_rate


def decode_span(
    path: str, fmt: str, start_s: float, duration_s: float, *, timeout_s: float
) -> npt.NDArray[np.float32]:
    """One span as mono float32 at 16 kHz. ffmpeg seeks; the rest of the file stays on disk.

    ``start_s`` and ``duration_s`` are seconds. The decoded array is only this span, so a
    long recording is never loaded whole."""
    exe = ffmpeg_path()
    if exe is None:
        raise DecoderMissingError(f"decoding {fmt} needs ffmpeg: {INSTALL_HINT}")
    if duration_s <= 0 or start_s < 0:
        raise CorruptAudioError("a decode span needs a positive length and a non-negative start")
    cap = int((duration_s + 1.0) * 16000 * 4) + 65536
    args = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        DEMUXERS[fmt],
        "-ss",
        repr(float(start_s)),
        "-t",
        repr(float(duration_s)),
        "-i",
        "file:" + os.path.abspath(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_f32le",
        "-f",
        "wav",
        "pipe:1",
    ]
    run = _run(args, cap, float(timeout_s))
    if run.over_cap:
        raise AudioTooLargeError(
            "one chunk decoded to more than its span allows",
            limit_name="max_decoded_bytes",
            limit_value=cap,
            unit="bytes",
        )
    if run.timed_out:
        raise DecodeTimeoutError(
            f"ffmpeg did not finish a chunk within {timeout_s} s",
            limit_name="decode_timeout_s",
            limit_value=timeout_s,
            unit="s",
        )
    if run.returncode != 0 or len(run.out) < 44:
        raise CorruptAudioError(
            f"ffmpeg could not decode a span of the {fmt} input: {_short(run.err)}"
        )
    fh = io.BytesIO(run.out)
    try:
        info = read_wav_info(fh, len(run.out), streamed=True)
    except CorruptAudioError as exc:
        raise AudioLoadError(f"unexpected ffmpeg output: {exc}") from exc
    data = run.out[info.data_offset : info.data_offset + info.data_size]
    samples = decode_pcm(data, info)
    if samples.shape[0] == 0:
        raise CorruptAudioError("ffmpeg decoded no samples for this span")
    mono = samples[:, 0] if samples.ndim == 2 else samples
    return np.ascontiguousarray(mono, dtype=np.float32)


@dataclass(frozen=True)
class FFprobeFacts:
    """Header facts from ffprobe (``None`` where it did not say)."""

    codec: str | None
    sample_rate: int | None
    channels: int | None
    bits: int | None
    duration_s: float | None
    bit_rate: int | None
    has_tags: bool


def _num(value: Any, kind: type[int] | type[float]) -> Any:
    try:
        out = kind(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


#: Container tags that only describe the encoding (not people, places or devices).
_TECHNICAL_TAGS = frozenset(
    {
        "encoder",
        "major_brand",
        "minor_version",
        "compatible_brands",
        "duration",
        "language",
        "handler_name",
        "vendor_id",
    }
)


def ffprobe(path: str, fmt: str, timeout: float) -> FFprobeFacts | None:
    """Facts of the first audio stream, or ``None`` (no ffprobe, failure, timeout). Tag
    values are never kept: only whether a non-technical tag key exists."""
    exe = ffprobe_path()
    if exe is None:
        return None
    args = [
        exe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        DEMUXERS[fmt],
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,bits_per_raw_sample,bits_per_sample,duration"
        ":format=duration,bit_rate:format_tags:stream_tags",
        "-of",
        "json",
        "file:" + os.path.abspath(path),
    ]
    try:
        run = _run(args, _PROBE_CAP, timeout)
    except DecoderMissingError:
        return None
    if run.timed_out or run.over_cap or run.returncode != 0:
        return None
    try:
        data = json.loads(run.out.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return None
    streams = data.get("streams") or []
    if not streams:
        return None
    st, fm = streams[0], data.get("format") or {}
    tags = {str(k).lower() for k in (fm.get("tags") or {})} | {
        str(k).lower() for k in (st.get("tags") or {})
    }
    tags -= _TECHNICAL_TAGS
    bits = _num(st.get("bits_per_raw_sample"), int) or _num(st.get("bits_per_sample"), int)
    return FFprobeFacts(
        codec=str(st["codec_name"]) if st.get("codec_name") else None,
        sample_rate=_num(st.get("sample_rate"), int),
        channels=_num(st.get("channels"), int),
        bits=bits,
        duration_s=_num(st.get("duration"), float) or _num(fm.get("duration"), float),
        bit_rate=_num(fm.get("bit_rate"), int),
        has_tags=bool(tags),
    )
