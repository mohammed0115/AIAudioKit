"""Speech-to-text as an OPTIONAL extra (``pip install "aiaudiokit[transcribe]"``), with the
faster-whisper backend (CTranslate2 Whisper models, CPU by default).

Rules (A-008, A-009):

* the backend is imported only when ``transcribe`` runs; without it,
  ``MissingDependencyError`` names the install command;
* **no download by default**: ``allow_download=False`` loads the model from the local cache
  only (``local_files_only``) and raises ``ModelNotAvailableError`` when it is not there.
  Pass ``allow_download=True`` only after the person agreed to fetch the weights;
* the audio is mixed to mono and resampled to 16 kHz in numpy (the backend's own file
  decoder is not used), so every container ``load_audio`` reads works the same way;
* the result never claims accuracy: every ``Transcript`` carries the
  ``transcribe.unverified`` caveat, Arabic adds ``transcribe.dialect``, and segments with
  low average log-probability, high no-speech probability or repetitive text are counted
  in caveats (thresholds: the backend's own fallback defaults, ``LOW_LOGPROB``,
  ``NO_SPEECH``, ``REPETITION``).

Field experience (``docs/limitations.md``): on Sudanese Arabic voice notes the ``small``
model produced unusable text; ``large-v3-turbo`` was usable but rough. Treat every
transcript as a draft for a person to correct.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._jsonschema import validate_json
from ._version import __version__
from .dsp import resample
from .errors import (
    InvalidParameterError,
    MissingDependencyError,
    ModelNotAvailableError,
    TranscriptionError,
)
from .guidance import (
    GUIDANCE_JSON_SCHEMA,
    Guidance,
    build_guidance,
    caveat_text,
    next_step_text,
    summary_text,
)
from .io.loader import AudioClip, AudioSource, load_audio
from .limits import LoadLimits
from .quality.report import assess_quality

__all__ = [
    "DEFAULT_MODEL",
    "INSTALL_HINT",
    "LOW_LOGPROB",
    "NO_SPEECH",
    "REPETITION",
    "TRANSCRIPT_JSON_SCHEMA",
    "TRANSCRIPT_SCHEMA_ID",
    "TRANSCRIPT_SCHEMA_VERSION",
    "Segment",
    "Transcript",
    "clear_model_cache",
    "model_cached",
    "transcribe",
    "transcription_available",
    "validate_transcript",
]

TRANSCRIPT_SCHEMA_ID = "aiaudiokit.transcript"
TRANSCRIPT_SCHEMA_VERSION = "1.1.0"
DEFAULT_MODEL = "large-v3-turbo"
INSTALL_HINT = 'pip install "aiaudiokit[transcribe]"'
#: Segment average log-probability below this counts as low confidence.
LOW_LOGPROB = -1.0
#: Segment no-speech probability above this counts as probably no speech.
NO_SPEECH = 0.6
#: Segment gzip compression ratio above this counts as repetitive text.
REPETITION = 2.4
_RATE = 16000
_LOCK = threading.Lock()
_CACHE: dict[tuple[Any, ...], Any] = {}


@dataclass(frozen=True)
class Segment:
    """One stretch of speech: times in seconds, text, and the backend's own scores."""

    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    #: The model text before ``postprocess``. Equal to ``text`` when no hook ran.
    raw_text: str = ""

    def __post_init__(self) -> None:
        if not self.raw_text:
            object.__setattr__(self, "raw_text", self.text)

    @property
    def low_confidence(self) -> bool:
        return self.avg_logprob < LOW_LOGPROB

    @property
    def no_speech(self) -> bool:
        return self.no_speech_prob > NO_SPEECH

    @property
    def repetitive(self) -> bool:
        return self.compression_ratio > REPETITION

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "avg_logprob": round(self.avg_logprob, 4),
            "no_speech_prob": round(self.no_speech_prob, 4),
            "compression_ratio": round(self.compression_ratio, 4),
            "raw_text": self.raw_text,
            "low_confidence": self.low_confidence,
            "no_speech": self.no_speech,
            "repetitive": self.repetitive,
        }


@dataclass(frozen=True)
class Transcript:
    """The text of one clip with its segments, the language and the caveats that apply."""

    text: str
    segments: tuple[Segment, ...]
    language: str | None
    language_probability: float | None
    language_given: bool
    model: str
    duration_s: float
    quality_issues: tuple[str, ...] = ()
    #: Joined model text before ``postprocess``. Equal to ``text`` when no hook ran.
    raw_text: str = ""

    def __post_init__(self) -> None:
        if not self.raw_text:
            object.__setattr__(self, "raw_text", self.text)

    def caveat_codes(self) -> tuple[str, ...]:
        codes = ["transcribe.unverified"]
        if not self.text.strip():
            codes.append("transcribe.empty")
        if (self.language or "").startswith("ar"):
            codes.append("transcribe.dialect")
        if not self.language_given:
            codes.append("transcribe.language_detected")
        if any(s.low_confidence for s in self.segments):
            codes.append("transcribe.low_confidence")
        if any(s.no_speech for s in self.segments):
            codes.append("transcribe.no_speech")
        if any(s.repetitive for s in self.segments):
            codes.append("transcribe.repetition")
        if self.quality_issues:
            codes.append("transcribe.quality_issues")
        return tuple(codes)

    def caveats(self) -> tuple[str, ...]:
        values: dict[str, Any] = {
            "count": 0,
            "total": len(self.segments),
            "language": self.language,
            "probability": self.language_probability or 0.0,
            "codes": ", ".join(self.quality_issues),
        }
        out = []
        for code in self.caveat_codes():
            if code == "transcribe.low_confidence":
                values.update(count=sum(s.low_confidence for s in self.segments), limit=LOW_LOGPROB)
            elif code == "transcribe.no_speech":
                values.update(count=sum(s.no_speech for s in self.segments), limit=NO_SPEECH)
            elif code == "transcribe.repetition":
                values.update(count=sum(s.repetitive for s in self.segments), limit=REPETITION)
            out.append(caveat_text(code, **values))
        return tuple(out)

    def guidance(self) -> Guidance:
        logprobs = [s.avg_logprob for s in self.segments]
        return build_guidance(
            summary_text(
                "transcribe",
                segments=len(self.segments),
                duration=self.duration_s,
                model=self.model,
                language=self.language or "unknown",
                logprob=f"{float(np.mean(logprobs)):.2f}" if logprobs else "n/a",
            ),
            self.caveats(),
            [next_step_text(c) for c in self.caveat_codes()],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRANSCRIPT_SCHEMA_ID,
            "schema_version": TRANSCRIPT_SCHEMA_VERSION,
            "library_version": __version__,
            "text": self.text,
            "raw_text": self.raw_text,
            "language": self.language,
            "language_probability": None
            if self.language_probability is None
            else round(self.language_probability, 4),
            "language_given": self.language_given,
            "model": self.model,
            "duration_s": round(self.duration_s, 3),
            "segments": [s.to_dict() for s in self.segments],
            "quality_issues": list(self.quality_issues),
            "caveat_codes": list(self.caveat_codes()),
            "guidance": self.guidance().to_dict(),
        }

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )


def _backend() -> Any:
    try:
        return importlib.import_module("faster_whisper")
    except ImportError:
        raise MissingDependencyError(
            f"transcription needs the optional 'transcribe' extra: {INSTALL_HINT}"
        ) from None


def transcription_available() -> bool:
    """Whether the backend package is installed (asked without importing it)."""
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def model_cached(model: str = DEFAULT_MODEL, *, model_dir: str | None = None) -> bool:
    """Whether ``model`` (a name or a local folder) can be loaded without a download."""
    if os.path.isdir(model):
        return True
    if not transcription_available():
        return False
    utils = importlib.import_module("faster_whisper.utils")
    try:
        utils.download_model(model, local_files_only=True, cache_dir=model_dir)
    except Exception:
        return False
    return True


def clear_model_cache() -> None:
    """Forget loaded models (frees their memory once nothing else holds them)."""
    with _LOCK:
        _CACHE.clear()


def _model(
    name: str,
    device: str,
    compute_type: str,
    model_dir: str | None,
    allow: bool,
    cpu_threads: int,
) -> Any:
    key = (name, device, compute_type, model_dir, cpu_threads)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        fw = _backend()
        try:
            loaded = fw.WhisperModel(
                name,
                device=device,
                compute_type=compute_type,
                download_root=model_dir,
                local_files_only=not allow,
                cpu_threads=cpu_threads,
            )
        except Exception as exc:
            if not allow:
                raise ModelNotAvailableError(
                    f"model {name!r} is not in the local cache and allow_download=False: put "
                    "it in the cache (or pass a local model folder), or call again with "
                    "allow_download=True once the person agreed to download it"
                ) from exc
            raise TranscriptionError(f"cannot load model {name!r}: {type(exc).__name__}") from exc
        _CACHE.clear()  # keep one model in memory
        _CACHE[key] = loaded
        return loaded


def transcribe(
    audio: AudioClip | AudioSource,
    *,
    model: str = DEFAULT_MODEL,
    language: str | None = "ar",
    allow_download: bool = False,
    model_dir: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = False,
    condition_on_previous_text: bool = False,
    check_quality: bool = True,
    limits: LoadLimits | None = None,
    postprocess: Callable[[str], str] | None = None,
    speed: str | None = None,
) -> Transcript:
    """Transcribe the speech of one clip (or audio file) into text with segment timestamps.

    ``model``: a model name the backend knows (default ``large-v3-turbo``) or a local
    model folder. ``language``: language code (default ``"ar"``); ``None`` lets the model
    detect it. ``allow_download``: fetch the model weights when they are not cached (off by
    default: nothing is downloaded unless the person agreed). ``model_dir``: model cache
    folder (default: the backend's). ``device`` / ``compute_type``: backend settings (CPU,
    int8 by default). ``beam_size``: beam search width. ``vad_filter``: let the backend
    drop non-speech first. ``condition_on_previous_text``: feed earlier text as context
    (off by default: it makes repetition loops more likely on dialect speech).
    ``check_quality``: add the clip's audio quality problems to the caveats.
    ``postprocess``: optional ``text -> text`` hook applied to each segment. The model
    text is kept on ``raw_text``. The hook is how a caller normalises words; this kit
    does not import another kit to do it. ``speed``: ``accurate`` (beam 5, no silence
    filter: today's behaviour), ``balanced`` (beam 1 and a silence filter) or ``fast``
    (batched beam 1 and a silence filter). When set, ``speed`` overrides ``beam_size``
    and ``vad_filter``.

    Raises ``MissingDependencyError`` (extra missing), ``ModelNotAvailableError`` (not
    cached and no download allowed), ``TranscriptionError`` (backend failure), and the
    errors of ``load_audio`` for a path or bytes."""
    _check_language(language)
    _check_beam(beam_size)
    batched = False
    if speed is not None:
        beam_size, vad_filter, batched = _resolve_speed(speed)
    clip = audio if isinstance(audio, AudioClip) else load_audio(audio, limits=limits)
    issues: tuple[str, ...] = ()
    if check_quality:
        q = assess_quality(clip)
        issues = tuple(f.code for f in q.findings if f.severity != "info")
    samples = resample(clip.mono(), clip.sample_rate, _RATE)
    return _transcribe_samples(
        samples,
        duration_s=clip.duration_s,
        model=model,
        language=language,
        allow_download=allow_download,
        model_dir=model_dir,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        condition_on_previous_text=condition_on_previous_text,
        quality_issues=issues,
        postprocess=postprocess,
        batched=batched,
        batch_size=_batch_size() if batched else None,
    )


def _check_beam(beam_size: int) -> None:
    if not isinstance(beam_size, int) or isinstance(beam_size, bool) or not 1 <= beam_size <= 16:
        raise InvalidParameterError("beam_size must be an integer in [1, 16]")


def _check_language(language: str | None) -> None:
    if language is not None and (not isinstance(language, str) or not 2 <= len(language) <= 8):
        raise InvalidParameterError("language must be a short language code such as 'ar'")


#: ``(beam_size, vad_filter, batched)`` for each speed preset (A-018).
SPEEDS: tuple[str, ...] = ("accurate", "balanced", "fast")
#: Activations for ``fast`` stay inside about 300 MB. 64 MB is the budget of one window.
_BATCH_BUDGET = 300 * 1024 * 1024
_BATCH_ITEM = 64 * 1024 * 1024
#: Left free for the model when ``fast`` sizes its batch before the model is loaded.
_BATCH_RESERVE = (1024 + 300) * 1024 * 1024


def _resolve_speed(speed: str) -> tuple[int, bool, bool]:
    """``(beam_size, vad_filter, batched)`` for a preset name."""
    if speed == "accurate":
        return 5, False, False
    if speed == "balanced":
        return 1, True, False
    if speed == "fast":
        return 1, True, True
    raise InvalidParameterError("speed must be 'accurate', 'balanced' or 'fast'")


def _available_ram() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        return 0
    return 0


def _batch_size(available_bytes: int | None = None) -> int:
    """How many windows ``fast`` decodes at once (1 to 8), from free RAM.

    The activation budget is 300 MB. A further 1 GB is left for the model when this is
    called before the model is loaded. Each window is budgeted at 64 MB."""
    avail = _available_ram() if available_bytes is None else available_bytes
    room = min(_BATCH_BUDGET, max(0, avail - _BATCH_RESERVE))
    if room < _BATCH_ITEM:
        return 1
    count = room // _BATCH_ITEM
    return int(max(1, min(8, count)))


def _transcribe_samples(
    samples: np.ndarray[Any, Any],
    *,
    duration_s: float,
    model: str,
    language: str | None,
    allow_download: bool,
    model_dir: str | None,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    condition_on_previous_text: bool,
    quality_issues: tuple[str, ...],
    postprocess: Callable[[str], str] | None,
    batched: bool = False,
    batch_size: int | None = None,
    cpu_threads: int = 0,
    time_offset: float = 0.0,
) -> Transcript:
    """Run the backend on samples that are already mono float32 at 16 kHz."""
    threads = cpu_threads if cpu_threads > 0 else max(1, os.cpu_count() or 1)
    fw_model = _model(model, device, compute_type, model_dir, allow_download, threads)
    try:
        if batched:
            pipe = _backend().BatchedInferencePipeline(model=fw_model)
            segments_iter, info = pipe.transcribe(
                samples,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                condition_on_previous_text=condition_on_previous_text,
                without_timestamps=False,
                batch_size=batch_size if batch_size is not None else _batch_size(),
            )
        else:
            segments_iter, info = fw_model.transcribe(
                samples,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                condition_on_previous_text=condition_on_previous_text,
            )
        segments = tuple(_segment(s, postprocess, time_offset) for s in segments_iter)
    except InvalidParameterError:
        raise
    except Exception as exc:
        raise TranscriptionError(f"the backend failed: {type(exc).__name__}: {exc}") from exc
    text = " ".join(s.text for s in segments if s.text).strip()
    raw = " ".join(s.raw_text for s in segments if s.raw_text).strip()
    return Transcript(
        text=text,
        raw_text=raw,
        segments=segments,
        language=getattr(info, "language", None) or language,
        language_probability=getattr(info, "language_probability", None),
        language_given=language is not None,
        model=os.path.basename(model.rstrip("/\\")) if os.path.isdir(model) else model,
        duration_s=duration_s,
        quality_issues=quality_issues,
    )


def _segment(raw: Any, postprocess: Callable[[str], str] | None, offset: float) -> Segment:
    original = str(raw.text).strip()
    text = original
    if postprocess is not None:
        text = postprocess(original)
        if not isinstance(text, str):
            raise InvalidParameterError("postprocess must return a string")
        text = text.strip()
    return Segment(
        start=float(raw.start) + offset,
        end=float(raw.end) + offset,
        text=text,
        raw_text=original,
        avg_logprob=float(raw.avg_logprob),
        no_speech_prob=float(raw.no_speech_prob),
        compression_ratio=float(raw.compression_ratio),
    )


_NUM: dict[str, Any] = {"type": "number"}

#: JSON Schema (draft 2020-12) of ``Transcript.to_dict()`` (``docs/transcript.schema.json``).
TRANSCRIPT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{TRANSCRIPT_SCHEMA_ID}/{TRANSCRIPT_SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "text",
        "raw_text",
        "language",
        "language_probability",
        "language_given",
        "model",
        "duration_s",
        "segments",
        "quality_issues",
        "caveat_codes",
        "guidance",
    ],
    "properties": {
        "schema": {"const": TRANSCRIPT_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "text": {"type": "string"},
        "raw_text": {"type": "string"},
        "language": {"type": ["string", "null"]},
        "language_probability": {"type": ["number", "null"]},
        "language_given": {"type": "boolean"},
        "model": {"type": "string"},
        "duration_s": _NUM,
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "start",
                    "end",
                    "text",
                    "raw_text",
                    "avg_logprob",
                    "no_speech_prob",
                    "compression_ratio",
                    "low_confidence",
                    "no_speech",
                    "repetitive",
                ],
                "properties": {
                    "start": _NUM,
                    "end": _NUM,
                    "text": {"type": "string"},
                    "raw_text": {"type": "string"},
                    "avg_logprob": _NUM,
                    "no_speech_prob": _NUM,
                    "compression_ratio": _NUM,
                    "low_confidence": {"type": "boolean"},
                    "no_speech": {"type": "boolean"},
                    "repetitive": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
        },
        "quality_issues": {"type": "array", "items": {"type": "string"}},
        "caveat_codes": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "pattern": r"^transcribe\.[a-z_]+$"},
        },
        "guidance": GUIDANCE_JSON_SCHEMA,
        "long": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "chunks",
                "duration_s",
                "speech_ratio",
                "low_confidence_share",
                "slowest_chunk_s",
                "cancelled",
                "resumed_chunks",
            ],
            "properties": {
                "chunks": {"type": "integer"},
                "duration_s": _NUM,
                "speech_ratio": _NUM,
                "low_confidence_share": _NUM,
                "slowest_chunk_s": _NUM,
                "cancelled": {"type": "boolean"},
                "resumed_chunks": {"type": "integer"},
            },
        },
    },
}


def validate_transcript(data: Any) -> list[str]:
    """Structural check of a ``Transcript.to_dict()`` payload. [] means valid."""
    return validate_json(TRANSCRIPT_JSON_SCHEMA, data)
