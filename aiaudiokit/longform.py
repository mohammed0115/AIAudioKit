"""Transcribe a long recording in chunks, without loading it all into memory.

``transcribe`` stops at 30 minutes (``LoadLimits.max_duration_s``). A longer file is
decoded with ffmpeg one span at a time, transcribed, and stitched back with real
timestamps. The two seconds where chunks meet are merged so the same words are not
written twice. Each finished chunk is stored as JSONL, and a rerun with the same file
and the same parameters skips it.

The default ceiling is 6 hours. A ``CancelSignal`` stops the run between chunks and
keeps what was already written. A short remainder (30 seconds, or a quarter of the
chunk, whichever is less) stays on the previous chunk.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .dialect import normalize_arabic
from .errors import AudioTooLargeError, CorruptAudioError, InvalidParameterError
from .guidance import Guidance, build_guidance, caveat_text, next_step_text, summary_text
from .io.ffmpeg import decode_span
from .io.loader import probe_audio
from .io.sniff import SNIFF_BYTES, sniff_format
from .limits import LoadLimits
from .transcribe import (
    DEFAULT_MODEL,
    SPEEDS,
    Segment,
    Transcript,
    _batch_size,
    _check_language,
    _resolve_speed,
    _transcribe_samples,
)

__all__ = [
    "DEFAULT_CHUNK_S",
    "DEFAULT_MAX_DURATION_S",
    "DEFAULT_OVERLAP_S",
    "DEFAULT_SPEED",
    "SPEEDS",
    "CancelSignal",
    "LongProgress",
    "LongTranscript",
    "chunk_windows",
    "merge_overlap",
    "transcribe_long",
]

DEFAULT_CHUNK_S = 1200.0
DEFAULT_OVERLAP_S = 2.0
DEFAULT_MAX_DURATION_S = 6 * 3600.0
#: Long-path default. The 40-minute measurement chose this (A-019).
DEFAULT_SPEED = "balanced"
#: A tail shorter than this is kept on the previous chunk instead of starting a new one.
_FOLD_S = 30.0
_SIMILAR = 0.72
#: The long path streams, so it does not use the 256 MB voice-note byte cap. 16 GB is
#: only a refusal before probing; the file itself is never read into memory.
_MAX_SOURCE_BYTES = 16 * 1024**3


class CancelSignal:
    """A stop flag checked between chunks. ``cancel`` can be called from another thread."""

    def __init__(self) -> None:
        self._flag = threading.Event()

    def cancel(self) -> None:
        """Ask the run to stop before the next chunk."""
        self._flag.set()

    def cancelled(self) -> bool:
        """Whether ``cancel`` has been called."""
        return self._flag.is_set()


@dataclass(frozen=True)
class LongProgress:
    """How far a long run has got, after a chunk finishes or is skipped.

    ``finished`` counts from 1. ``elapsed_s`` is 0 when the chunk was already stored.
    """

    finished: int
    total: int
    start_s: float
    elapsed_s: float


@dataclass(frozen=True)
class LongTranscript:
    """A stitched transcript plus the numbers that describe the long run."""

    transcript: Transcript
    chunks: int
    duration_s: float
    speech_ratio: float
    low_confidence_share: float
    slowest_chunk_s: float
    cancelled: bool
    resumed_chunks: int
    output_dir: str

    def guidance(self) -> Guidance:
        """Duration, chunk count, speech ratio, low-confidence share, and the slowest chunk."""
        caveats = list(self.transcript.caveats())
        steps = [next_step_text(code) for code in self.transcript.caveat_codes()]
        if self.cancelled:
            caveats.append(caveat_text("transcribe.cancelled"))
            steps.append(next_step_text("transcribe.cancelled"))
        if self.resumed_chunks:
            caveats.append(caveat_text("transcribe.resumed", count=self.resumed_chunks))
            steps.append(next_step_text("transcribe.resumed"))
        return build_guidance(
            summary_text(
                "transcribe_long",
                duration=self.duration_s,
                chunks=self.chunks,
                speech=self.speech_ratio,
                low=self.low_confidence_share,
                slowest=self.slowest_chunk_s,
            ),
            caveats,
            steps,
        )

    def to_dict(self) -> dict[str, Any]:
        body = self.transcript.to_dict()
        codes = list(body["caveat_codes"])
        if self.cancelled:
            codes.append("transcribe.cancelled")
        if self.resumed_chunks:
            codes.append("transcribe.resumed")
        body["caveat_codes"] = codes
        body["long"] = {
            "chunks": self.chunks,
            "duration_s": round(self.duration_s, 3),
            "speech_ratio": round(self.speech_ratio, 4),
            "low_confidence_share": round(self.low_confidence_share, 4),
            "slowest_chunk_s": round(self.slowest_chunk_s, 3),
            "cancelled": self.cancelled,
            "resumed_chunks": self.resumed_chunks,
        }
        body["guidance"] = self.guidance().to_dict()
        return body


def chunk_windows(
    duration_s: float, chunk_s: float = DEFAULT_CHUNK_S, overlap_s: float = DEFAULT_OVERLAP_S
) -> tuple[tuple[float, float], ...]:
    """``(start, end)`` windows of about ``chunk_s`` seconds that share ``overlap_s``.

    The last window absorbs a tail shorter than 30 seconds. A file that fits in one
    chunk (plus that tail) is one window."""
    _check_chunks(chunk_s, overlap_s)
    if duration_s <= 0:
        return ()
    # A few leftover seconds stay on the previous chunk. The cap scales down with the
    # chunk so a short test chunk still splits a short file.
    fold = min(_FOLD_S, chunk_s * 0.25)
    if duration_s <= chunk_s + fold:
        return ((0.0, duration_s),)
    step = chunk_s - overlap_s
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s - 1e-6:
        end = min(duration_s, start + chunk_s)
        if duration_s - end <= fold:
            end = duration_s
        windows.append((start, end))
        if end >= duration_s - 1e-6:
            break
        start += step
    return tuple(windows)


def merge_overlap(
    groups: list[list[Segment]],
    windows: tuple[tuple[float, float], ...],
    overlap_s: float,
) -> tuple[Segment, ...]:
    """Drop a later segment that repeats an earlier one inside the overlap window."""
    kept: list[Segment] = []
    for index, segments in enumerate(groups):
        if index == 0:
            kept.extend(segments)
            continue
        start = windows[index][0]
        lo, hi = start, start + overlap_s
        for segment in segments:
            inside = segment.end > lo and segment.start < hi
            if not inside or not _repeats(segment, kept, lo, hi):
                kept.append(segment)
    kept.sort(key=lambda item: (item.start, item.end))
    return tuple(kept)


def transcribe_long(
    source: str,
    *,
    chunk_s: float = DEFAULT_CHUNK_S,
    overlap_s: float = DEFAULT_OVERLAP_S,
    model: str = DEFAULT_MODEL,
    language: str | None = "ar",
    allow_download: bool = False,
    model_dir: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    speed: str = DEFAULT_SPEED,
    output_dir: str | None = None,
    progress: Callable[[LongProgress], None] | None = None,
    cancel: CancelSignal | None = None,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    postprocess: Callable[[str], str] | None = None,
) -> LongTranscript:
    """Transcribe ``source`` in chunks. See the module docstring for the rules.

    ``speed``: ``accurate`` (beam 5), ``balanced`` (beam 1 and a silence filter) or
    ``fast`` (batched beam 1 and a silence filter). ``output_dir`` keeps the JSONL so a
    rerun skips finished chunks; without it a finished run deletes its temporary folder.
    A stopped run keeps that folder so the same path can continue. ``postprocess`` is
    the same hook as ``transcribe``: it is not part of the file hash, only whether a
    hook was passed, so a rerun applies the hook only to chunks that still need doing.
    """
    _check_chunks(chunk_s, overlap_s)
    _check_language(language)
    if speed not in SPEEDS:
        raise InvalidParameterError("speed must be 'accurate', 'balanced' or 'fast'")
    if (
        not isinstance(max_duration_s, int | float)
        or isinstance(max_duration_s, bool)
        or max_duration_s <= 0
    ):
        raise InvalidParameterError("max_duration_s must be a positive number of seconds")
    path = Path(source)
    duration = _duration(path, float(max_duration_s))
    windows = chunk_windows(duration, chunk_s, overlap_s)
    params = {
        "chunk_s": chunk_s,
        "overlap_s": overlap_s,
        "model": model,
        "language": language,
        "speed": speed,
        "device": device,
        "compute_type": compute_type,
        "postprocess": postprocess is not None,
    }
    fingerprint = _fingerprint(path, params)
    if output_dir is None:
        folder = Path(tempfile.mkdtemp(prefix="aak-long-"))
        temporary = True
    else:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        temporary = False
    cancelled = False
    try:
        done, wall = _load_done(folder, fingerprint)
        resumed = len(done)
        beam, vad, batched = _resolve_speed(speed)
        for index, (start, end) in enumerate(windows):
            if cancel is not None and cancel.cancelled():
                cancelled = True
                break
            if index in done:
                if progress is not None:
                    progress(LongProgress(index + 1, len(windows), start, 0.0))
                continue
            begun = time.perf_counter()
            samples = decode_span(
                str(path),
                _format(path),
                start,
                end - start,
                timeout_s=max(120.0, end - start),
            )
            piece = _transcribe_samples(
                samples,
                duration_s=end - start,
                model=model,
                language=language,
                allow_download=allow_download,
                model_dir=model_dir,
                device=device,
                compute_type=compute_type,
                beam_size=beam,
                vad_filter=vad,
                condition_on_previous_text=False,
                quality_issues=(),
                postprocess=postprocess,
                batched=batched,
                batch_size=_batch_size() if batched else None,
                time_offset=start,
            )
            del samples
            done[index] = list(piece.segments)
            wall[index] = time.perf_counter() - begun
            _store(folder, fingerprint, params, duration, done, wall)
            if progress is not None:
                progress(LongProgress(index + 1, len(windows), start, wall[index]))
        groups = [done.get(index, []) for index in range(len(windows))]
        merged = merge_overlap(groups, windows, overlap_s)
        transcript = _stitched(merged, model, language, duration)
        slowest = max(wall.values()) if wall else 0.0
        result = LongTranscript(
            transcript=transcript,
            chunks=len(windows),
            duration_s=duration,
            speech_ratio=_speech_ratio(merged, duration),
            low_confidence_share=_low_share(merged),
            slowest_chunk_s=slowest,
            cancelled=cancelled,
            resumed_chunks=resumed,
            output_dir=str(folder),
        )
        return result
    finally:
        if temporary and not cancelled:
            shutil.rmtree(folder, ignore_errors=True)


def _check_chunks(chunk_s: float, overlap_s: float) -> None:
    if not isinstance(chunk_s, int | float) or isinstance(chunk_s, bool) or chunk_s <= 0:
        raise InvalidParameterError("chunk_s must be a positive number of seconds")
    if not isinstance(overlap_s, int | float) or isinstance(overlap_s, bool) or overlap_s < 0:
        raise InvalidParameterError("overlap_s must be a non-negative number of seconds")
    if overlap_s >= chunk_s:
        raise InvalidParameterError("overlap_s must be shorter than chunk_s")


def _format(path: Path) -> str:
    with path.open("rb") as handle:
        sniffed = sniff_format(handle.read(SNIFF_BYTES))
    if sniffed.format is None:
        raise CorruptAudioError("the file is not a recognised audio format")
    return sniffed.format


def _duration(path: Path, ceiling: float) -> float:
    limits = LoadLimits(max_duration_s=ceiling, max_bytes=_MAX_SOURCE_BYTES, decode_timeout_s=120.0)
    probe = probe_audio(str(path), limits=limits)
    if probe.duration_s is None:
        raise CorruptAudioError("the file has no duration, so it cannot be split into chunks")
    if probe.duration_s > ceiling:
        raise AudioTooLargeError(
            f"the recording is longer than max_duration_s={ceiling}",
            limit_name="max_duration_s",
            limit_value=ceiling,
            observed_value=probe.duration_s,
            unit="s",
        )
    return float(probe.duration_s)


def _fingerprint(path: Path, params: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    digest.update(json.dumps(params, sort_keys=True, ensure_ascii=False).encode())
    return digest.hexdigest()


def _load_done(folder: Path, fingerprint: str) -> tuple[dict[int, list[Segment]], dict[int, float]]:
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        return {}, {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != fingerprint:
        raise InvalidParameterError(
            "this output directory belongs to a different file or different parameters"
        )
    completed = {int(item) for item in manifest.get("completed", [])}
    wall = {int(key): float(value) for key, value in (manifest.get("wall_s") or {}).items()}
    groups: dict[int, list[Segment]] = {item: [] for item in completed}
    lines = folder / "segments.jsonl"
    if not lines.is_file():
        return groups, wall
    for line in lines.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        index = int(row["chunk"])
        if index not in completed:
            continue
        groups[index].append(
            Segment(
                start=float(row["start"]),
                end=float(row["end"]),
                text=str(row["text"]),
                raw_text=str(row.get("raw_text") or row["text"]),
                avg_logprob=float(row["avg_logprob"]),
                no_speech_prob=float(row["no_speech_prob"]),
                compression_ratio=float(row["compression_ratio"]),
            )
        )
    return groups, wall


def _store(
    folder: Path,
    fingerprint: str,
    params: dict[str, Any],
    duration: float,
    done: dict[int, list[Segment]],
    wall: dict[int, float],
) -> None:
    lines = []
    for index in sorted(done):
        for segment in done[index]:
            lines.append(
                json.dumps(
                    {
                        "chunk": index,
                        "start": round(segment.start, 3),
                        "end": round(segment.end, 3),
                        "text": segment.text,
                        "raw_text": segment.raw_text,
                        "avg_logprob": round(segment.avg_logprob, 4),
                        "no_speech_prob": round(segment.no_speech_prob, 4),
                        "compression_ratio": round(segment.compression_ratio, 4),
                    },
                    ensure_ascii=False,
                )
            )
    _replace(folder / "segments.jsonl", ("\n".join(lines) + "\n") if lines else "")
    _replace(
        folder / "manifest.json",
        json.dumps(
            {
                "fingerprint": fingerprint,
                "params": params,
                "duration_s": duration,
                "completed": sorted(done),
                "wall_s": {str(key): round(value, 3) for key, value in sorted(wall.items())},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )


def _replace(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _repeats(segment: Segment, kept: list[Segment], lo: float, hi: float) -> bool:
    left = normalize_arabic(segment.raw_text)
    if len(left) < 2:
        return False
    for other in kept:
        if other.end <= lo or other.start >= hi:
            continue
        right = normalize_arabic(other.raw_text)
        if len(right) < 2:
            continue
        if left == right or SequenceMatcher(None, left, right).ratio() >= _SIMILAR:
            return True
    return False


def _stitched(
    segments: tuple[Segment, ...], model: str, language: str | None, duration: float
) -> Transcript:
    text = " ".join(item.text for item in segments if item.text).strip()
    raw = " ".join(item.raw_text for item in segments if item.raw_text).strip()
    return Transcript(
        text=text,
        raw_text=raw,
        segments=segments,
        language=language,
        language_probability=None,
        language_given=language is not None,
        model=model,
        duration_s=duration,
    )


def _speech_ratio(segments: tuple[Segment, ...], duration: float) -> float:
    if duration <= 0:
        return 0.0
    spoken = sum(max(0.0, item.end - item.start) for item in segments)
    return min(1.0, spoken / duration)


def _low_share(segments: tuple[Segment, ...]) -> float:
    if not segments:
        return 0.0
    return sum(item.low_confidence for item in segments) / len(segments)
