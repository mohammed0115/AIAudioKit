"""The capability registry: one entry per public operation.

Each entry is a *declaration*: the callable itself and only what the code cannot say (which
arguments are paths, audio files or earlier results; which stay at their defaults and why;
the output schema; limits; code families; side effects; the gate; privacy notes;
preconditions; an example). Names, defaults, required arguments, JSON types and
descriptions are read from the function (``introspect``), so the registry cannot drift from
the code: an argument with no JSON form that is neither declared nor hidden stops the
registry from building.

``PUBLIC_MODULES`` lists the modules whose public functions must each have an entry or a
reason in ``NOT_CAPABILITIES`` (a test fails otherwise).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..analyze import REPORT_SCHEMA_ID, REPORT_SCHEMA_VERSION, analyze_audio
from ..dataset import (
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    SCHEMA_ID,
    SCHEMA_VERSION,
    AudioRecords,
    IndexLimits,
    QALimits,
    build_records,
    check_audio,
    index_audio,
    read_records,
)
from ..dialect import evaluate_transcript
from ..errors import ERROR_CODES
from ..features import FEATURE_FAMILIES, extract_features
from ..io import load_audio, probe_audio
from ..limits import LoadLimits
from ..longform import transcribe_long
from ..quality import QualityThresholds, assess_quality
from ..transcribe import TRANSCRIPT_SCHEMA_ID, TRANSCRIPT_SCHEMA_VERSION, transcribe
from .introspect import (
    STEP_SCHEMA,
    CapabilityDeclarationError,
    dataclass_defaults,
    param_specs,
    summary_text,
)
from .types import Capability, ParamKind, ParamSpec, SideEffect

__all__ = ["NOT_CAPABILITIES", "PUBLIC_MODULES", "build_capabilities"]

K, S = ParamKind, SideEffect

#: Modules whose every public function needs an entry here or in ``NOT_CAPABILITIES``.
PUBLIC_MODULES: tuple[str, ...] = (
    "aiaudiokit",
    "aiaudiokit.dataset",
    "aiaudiokit.dialect",
    "aiaudiokit.features",
    "aiaudiokit.longform",
    "aiaudiokit.transcribe",
)

#: Public functions that are not capabilities, with the reason.
NOT_CAPABILITIES: dict[str, str] = {
    "aiaudiokit.sniff_format": "a bytes helper used by audio.load and audio.probe",
    "aiaudiokit.ffmpeg_path": "an environment lookup; reported under 'tools' in the listing",
    "aiaudiokit.ffprobe_path": "an environment lookup; reported under 'tools' in the listing",
    "aiaudiokit.validate_report": "a validator readers use on a stored result",
    "aiaudiokit.dataset.fingerprint": "a clip-level helper used by audio.dataset.check",
    "aiaudiokit.dataset.fingerprint_distance": "a helper of the near-duplicate search",
    "aiaudiokit.dataset.index_fingerprint": "a hash helper that ties a check to its index",
    "aiaudiokit.dataset.validate_index": "a validator readers use on a stored result",
    "aiaudiokit.dataset.validate_qa": "a validator readers use on a stored result",
    "aiaudiokit.dataset.validate_records_schema": "a validator readers use on a stored result",
    "aiaudiokit.features.check_families": "an argument validator",
    "aiaudiokit.features.feature_names": "the column names of a family set (no audio involved)",
    "aiaudiokit.features.feature_vector": "the array form of audio.features",
    "aiaudiokit.transcribe.clear_model_cache": "frees memory; no input or result",
    "aiaudiokit.transcribe.model_cached": "an environment lookup (is a model in the cache)",
    "aiaudiokit.transcribe.transcription_available": "an environment lookup (extra installed)",
    "aiaudiokit.transcribe.validate_transcript": "a validator readers use on a stored result",
    "aiaudiokit.dialect.normalize_arabic": "a text helper used by audio.evaluate_transcript",
    "aiaudiokit.longform.chunk_windows": "the chunk geometry used by audio.transcribe_long",
    "aiaudiokit.longform.merge_overlap": "the overlap dedupe used by audio.transcribe_long",
}

_PRIVATE_FOLDER = "reads every audio file of a whole folder, which may hold private recordings"
_WRITES = "writes files"
_TAGS = (
    "Tags (ID3, Vorbis comments, MP4 user data, RIFF INFO) are reported as kinds only; their "
    "values are never read into the result."
)
_NO_PATHS = "Results hold paths relative to the root only; no absolute paths, times or user names."
_NO_SPEAKER = "No speaker identification or voice biometrics of any kind."
_LOAD_ERRORS = (
    "load.failed",
    "load.unrecognised",
    "load.unsupported_format",
    "load.corrupt",
    "decode.tool_missing",
    "limit.audio_too_large",
    "limit.decode_timeout",
)
_FFMPEG = "formats other than WAV need ffmpeg on PATH (see 'tools' in the listing)"


def _limits(*classes: type) -> dict[str, dict[str, Any]]:
    return {c.__name__: dataclass_defaults(c) for c in classes}


@dataclass(frozen=True)
class _Decl:
    id: str
    function: Callable[..., Any]
    output_type: str
    output_schema: str | None = None
    output_version: str | None = None
    output_pointer: str = ""
    kinds: Mapping[str, str | tuple[str, str]] = field(default_factory=dict)
    hidden: Mapping[str, str] = field(default_factory=dict)
    enums: Mapping[str, Sequence[str]] = field(default_factory=dict)
    descriptions: Mapping[str, str] = field(default_factory=dict)
    limits: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    codes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()
    gate: str = ""
    privacy: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    example: Mapping[str, Any] = field(default_factory=dict)
    extra: str | None = None
    bound: tuple[str, str] | None = None


def _declarations() -> list[_Decl]:
    families = tuple(FEATURE_FAMILIES)
    return [
        _Decl(
            "audio.load",
            load_audio,
            "AudioClip",
            output_pointer=f"{REPORT_SCHEMA_ID}#/clip",
            kinds={"source": K.AUDIO},
            limits=_limits(LoadLimits),
            errors=_LOAD_ERRORS,
            side_effects=(S.READS_FILE,),
            privacy=(_TAGS,),
            preconditions=(_FFMPEG,),
            example={"source": "note.ogg"},
        ),
        _Decl(
            "audio.probe",
            probe_audio,
            "AudioProbe",
            kinds={"source": K.AUDIO},
            limits=_limits(LoadLimits),
            errors=_LOAD_ERRORS,
            side_effects=(S.READS_FILE,),
            privacy=(_TAGS, "Headers only; the audio is not decoded."),
            example={"source": "note.ogg"},
        ),
        _Decl(
            "audio.analyze",
            analyze_audio,
            "AudioReport",
            REPORT_SCHEMA_ID,
            REPORT_SCHEMA_VERSION,
            kinds={"source": K.AUDIO},
            limits=_limits(LoadLimits, QualityThresholds),
            codes=("quality.*", "input.*"),
            errors=(*_LOAD_ERRORS, "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=(_TAGS, "Signal measurements only; nothing about what is said.", _NO_SPEAKER),
            preconditions=(_FFMPEG,),
            example={"source": "note.ogg"},
        ),
        _Decl(
            "audio.quality",
            assess_quality,
            "AudioQuality",
            output_pointer=f"{REPORT_SCHEMA_ID}#/quality",
            kinds={"clip": K.AUDIO_CLIP},
            limits=_limits(LoadLimits, QualityThresholds),
            codes=("quality.*", "input.*"),
            errors=(*_LOAD_ERRORS, "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=("Signal measurements only; nothing about what is said.", _NO_SPEAKER),
            preconditions=(_FFMPEG,),
            example={"clip": "note.ogg"},
        ),
        _Decl(
            "audio.features",
            extract_features,
            "dict[str, float]",
            kinds={"clip": K.AUDIO_CLIP},
            enums={"families": families},
            limits=_limits(LoadLimits),
            errors=(*_LOAD_ERRORS, "input.invalid_parameter"),
            side_effects=(S.READS_FILE,),
            privacy=("Signal statistics only.", _NO_SPEAKER),
            preconditions=(
                "classical features (MFCC, spectral shape, zero crossings, level) are a "
                "baseline, not learned embeddings",
                _FFMPEG,
            ),
            example={"clip": "note.ogg", "families": ["mfcc", "rms"]},
        ),
        _Decl(
            "audio.transcribe",
            transcribe,
            "Transcript",
            TRANSCRIPT_SCHEMA_ID,
            TRANSCRIPT_SCHEMA_VERSION,
            kinds={"audio": K.AUDIO},
            hidden={
                "allow_download": "downloading model weights needs a person's explicit consent; "
                "use the Python API with allow_download=True after they agreed",
                "model_dir": "the default model cache is used",
                "postprocess": "a Python callable supplied by the host program; tool callers "
                "cannot pass code, and this kit does not import another kit to normalise text",
            },
            enums={
                "device": ("cpu", "cuda", "auto"),
                "compute_type": ("int8", "int8_float32", "float32", "int8_float16", "float16"),
                "speed": ("accurate", "balanced", "fast"),
            },
            descriptions={
                "audio": "path to one audio file (any format load_audio reads)",
                "model": "model name in the local cache (default large-v3-turbo) or a local "
                "model folder; never downloaded through the registry",
                "language": "language code of the speech (default 'ar'); automatic detection "
                "is available through the Python API (language=None)",
            },
            limits=_limits(LoadLimits),
            codes=("transcribe.*",),
            errors=(
                *_LOAD_ERRORS,
                "input.invalid_parameter",
                "dependency.missing",
                "model.not_available",
                "transcribe.failed",
            ),
            side_effects=(S.READS_FILE, S.PROCESSES_SPEECH),
            gate="turns what people said into text (speech content is personal data)",
            privacy=(
                "Runs locally; no network, no upload; the model must already be in the cache.",
                "The text is unverified machine output; dialect speech is often transcribed "
                "roughly.",
                _NO_SPEAKER,
            ),
            preconditions=(
                "the optional 'transcribe' extra is installed and the model is cached",
                _FFMPEG,
            ),
            example={"audio": "note.ogg", "language": "ar"},
            extra="transcribe",
        ),
        _Decl(
            "audio.transcribe_long",
            transcribe_long,
            "LongTranscript",
            kinds={"source": K.AUDIO, "output_dir": K.OUT_FOLDER},
            hidden={
                "allow_download": "downloading model weights needs a person's explicit consent; "
                "use the Python API with allow_download=True after they agreed",
                "model_dir": "the default model cache is used",
                "postprocess": "a Python callable supplied by the host program; tool callers "
                "cannot pass code, and this kit does not import another kit to normalise text",
                "progress": "a Python callable; not available to tool callers",
                "cancel": "a CancelSignal object; not available to tool callers",
            },
            enums={
                "device": ("cpu", "cuda", "auto"),
                "compute_type": ("int8", "int8_float32", "float32", "int8_float16", "float16"),
                "speed": ("accurate", "balanced", "fast"),
            },
            descriptions={
                "source": "path to one audio file longer than a single clip",
                "output_dir": "folder where finished chunks are written so a rerun can skip them",
                "speed": "accurate is beam 5; balanced is beam 1 with a silence filter; "
                "fast is batched beam 1 with a silence filter",
            },
            codes=("transcribe.*", "transcribe_long.*"),
            errors=(
                *_LOAD_ERRORS,
                "input.invalid_parameter",
                "dependency.missing",
                "model.not_available",
                "transcribe.failed",
            ),
            side_effects=(S.READS_FILE, S.PROCESSES_SPEECH, S.WRITES_FILES),
            gate="turns what people said into text (speech content is personal data)",
            privacy=(
                "Runs locally; no network, no upload; the model must already be in the cache.",
                "The text is unverified machine output.",
                "The output directory holds the transcript; treat it as personal data.",
                _NO_SPEAKER,
            ),
            preconditions=(
                "the optional 'transcribe' extra is installed and the model is cached",
                _FFMPEG,
            ),
            example={"source": "meeting.wav", "language": "ar", "speed": "balanced"},
            extra="transcribe",
        ),
        _Decl(
            "audio.evaluate_transcript",
            evaluate_transcript,
            "TranscriptScores",
            descriptions={
                "reference": "the text a person wrote, used as the reference",
                "hypothesis": "the machine transcript to score",
            },
            codes=("evaluate.*",),
            privacy=(
                "Compares two texts. It does not read audio and does not identify a speaker.",
            ),
            example={"reference": "مرحبا بكم", "hypothesis": "مرحبا بكم"},
        ),
        _Decl(
            "audio.dataset.index",
            index_audio,
            "AudioIndex",
            SCHEMA_ID,
            SCHEMA_VERSION,
            kinds={"root": K.FOLDER, "manifest": K.FILE},
            descriptions={
                "follow_symlinks": "follow symbolic links that stay inside the root",
                "extensions": "file extensions to index (default: the supported audio ones)",
            },
            limits=_limits(IndexLimits, LoadLimits),
            codes=("dataset.*", "file.*", "walk.*", "manifest.*"),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=_PRIVATE_FOLDER,
            privacy=(_NO_PATHS, _TAGS, "Headers only; the audio is not decoded."),
            example={"root": "clips"},
        ),
        _Decl(
            "audio.dataset.check",
            check_audio,
            "AudioQA",
            QA_SCHEMA_ID,
            QA_SCHEMA_VERSION,
            kinds={"index": (K.STEP, "AudioIndex"), "root": K.FOLDER},
            hidden={"on_decoded": "a callback is code, not data"},
            descriptions={
                "quality": "also measure audio quality (level, clipping, silence, SNR estimate)",
            },
            limits=_limits(QALimits, LoadLimits, QualityThresholds),
            codes=("qa.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=f"decodes every audio file of the folder; {_PRIVATE_FOLDER}",
            privacy=(
                _NO_PATHS,
                "Signal measurements only; nothing about what is said.",
                _NO_SPEAKER,
            ),
            preconditions=("'root' is the folder the index was built from", _FFMPEG),
            example={"index": {"$step": "index"}, "root": "clips"},
        ),
        _Decl(
            "audio.dataset.records.build",
            build_records,
            "AudioRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={
                "index": (K.STEP, "AudioIndex"),
                "qa": (K.STEP, "AudioQA"),
                "root": K.FOLDER,
            },
            hidden={
                "transcripts": "speech content: add it through the Python API or "
                "tools/build_records.py --transcribe after a person approved transcription",
            },
            enums={"features": families},
            descriptions={
                "features": "feature families to compute (the Python API also takes the "
                "FeatureCollector passed to check_audio, which avoids a second decode)",
                "root": "the folder the index was built from; needed here to compute the "
                "features (each clip is decoded again and its SHA-256 re-checked)",
            },
            limits=_limits(LoadLimits),
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FOLDER,),
            gate=f"decodes every usable audio file of the folder again; {_PRIVATE_FOLDER}",
            privacy=(_NO_PATHS, _NO_SPEAKER),
            preconditions=(
                "'qa' was built on 'index' (same index_fingerprint)",
                "'root' is given (or a FeatureCollector through the Python API)",
                "train on the columns with role 'feature' only; use 'group_id' as the group column",
            ),
            example={
                "index": {"$step": "index"},
                "qa": {"$step": "qa"},
                "root": "clips",
                "features": ["mfcc", "spectral", "zcr", "rms"],
            },
        ),
        _Decl(
            "audio.dataset.records.read",
            read_records,
            "AudioRecords",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"path": K.FILE},
            descriptions={"path": "the records folder, its schema.json or its records.csv"},
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.READS_FILE,),
            privacy=("Reads a feature table and its sidecar; no audio is opened.",),
            example={"path": "records"},
        ),
        _Decl(
            "audio.dataset.records.write",
            AudioRecords.write,
            "None",
            RECORDS_SCHEMA_ID,
            RECORDS_SCHEMA_VERSION,
            kinds={"folder": K.OUT_FOLDER},
            codes=("records.*",),
            errors=("input.invalid_parameter",),
            side_effects=(S.WRITES_FILES,),
            gate=f"{_WRITES} (records.csv and schema.json)",
            privacy=(_NO_PATHS,),
            example={"records": {"$step": "records"}, "folder": "records"},
            bound=("records", "AudioRecords"),
        ),
    ]


def _build(decl: _Decl) -> Capability:
    fn = decl.function
    params = param_specs(
        fn,
        decl.kinds,
        decl.hidden,
        decl.enums,
        decl.descriptions,
        skip_first=decl.bound is not None,
    )
    if decl.bound is not None:
        name, type_name = decl.bound
        text = f'the {type_name} to call this on, from an earlier call: {{"$step": "<name>"}}'
        self_param = ParamSpec(
            name, ParamKind.STEP, {**STEP_SCHEMA, "description": text}, True, text, type_name
        )
        params = (self_param, *params)
    unknown = [e for e in decl.errors if e not in ERROR_CODES]
    if unknown:
        raise CapabilityDeclarationError(f"{decl.id}: unknown error codes {unknown}")
    if not summary_text(fn):
        raise CapabilityDeclarationError(f"{decl.id}: the function has no docstring summary")
    if not decl.example:
        raise CapabilityDeclarationError(f"{decl.id}: needs an example")
    return Capability(
        id=decl.id,
        engine=decl.id.split(".")[1],
        function=f"{fn.__module__}.{fn.__qualname__}",
        summary=summary_text(fn),
        params=params,
        hidden=dict(decl.hidden),
        output_type=decl.output_type,
        output_schema=decl.output_schema,
        output_version=decl.output_version,
        output_pointer=decl.output_pointer,
        limits={k: dict(v) for k, v in decl.limits.items()},
        codes=decl.codes,
        errors=decl.errors,
        side_effects=decl.side_effects,
        gated=bool(decl.gate),
        gate_reason=decl.gate,
        privacy=decl.privacy,
        preconditions=decl.preconditions,
        example=dict(decl.example),
        extra=decl.extra,
        bound_to=decl.bound[0] if decl.bound else "",
        call=fn,
    )


@lru_cache(maxsize=1)
def build_capabilities() -> tuple[Capability, ...]:
    """Every capability, sorted by id. ``CapabilityDeclarationError`` on a defect."""
    caps = sorted((_build(d) for d in _declarations()), key=lambda c: c.id)
    ids = [c.id for c in caps]
    if len(set(ids)) != len(ids):
        raise CapabilityDeclarationError("duplicate capability ids")
    return tuple(caps)
