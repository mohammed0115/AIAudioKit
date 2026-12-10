"""AIAudioKit: general-purpose audio intelligence.

Safe loading of untrusted audio, audio quality with plain-language findings, classical
features, a dataset layer (index, QA, records with column roles), optional transcription
(``aiaudiokit.transcribe``, extra ``[transcribe]``) and a capability registry for agents
(``aiaudiokit.capabilities``).

    import aiaudiokit as aak

    report = aak.analyze_audio("note.ogg")
    print(report.to_dict()["guidance"])
"""

from ._version import __version__
from .analyze import (
    REPORT_SCHEMA_ID,
    REPORT_SCHEMA_VERSION,
    AudioReport,
    analyze_audio,
    validate_report,
)
from .errors import (
    ERROR_CODES,
    AIAudioKitError,
    ApprovalRequiredError,
    AudioLoadError,
    AudioTooLargeError,
    CorruptAudioError,
    DecoderMissingError,
    DecodeTimeoutError,
    InvalidAudioError,
    InvalidParameterError,
    MissingDependencyError,
    ModelNotAvailableError,
    ResourceLimitError,
    TranscriptionError,
    UnrecognisedFormatError,
    UnsupportedFormatError,
)
from .features import DEFAULT_FAMILIES, FEATURE_FAMILIES, extract_features
from .guidance import Guidance
from .io import (
    AudioClip,
    AudioProbe,
    ffmpeg_path,
    ffprobe_path,
    load_audio,
    probe_audio,
    sniff_format,
)
from .limits import FORMATS, LoadLimits
from .quality import AudioQuality, Finding, QualityThresholds, assess_quality

__all__ = [
    "DEFAULT_FAMILIES",
    "ERROR_CODES",
    "FEATURE_FAMILIES",
    "FORMATS",
    "REPORT_SCHEMA_ID",
    "REPORT_SCHEMA_VERSION",
    "AIAudioKitError",
    "ApprovalRequiredError",
    "AudioClip",
    "AudioLoadError",
    "AudioProbe",
    "AudioQuality",
    "AudioReport",
    "AudioTooLargeError",
    "CorruptAudioError",
    "DecodeTimeoutError",
    "DecoderMissingError",
    "Finding",
    "Guidance",
    "InvalidAudioError",
    "InvalidParameterError",
    "LoadLimits",
    "MissingDependencyError",
    "ModelNotAvailableError",
    "QualityThresholds",
    "ResourceLimitError",
    "TranscriptionError",
    "UnrecognisedFormatError",
    "UnsupportedFormatError",
    "__version__",
    "analyze_audio",
    "assess_quality",
    "extract_features",
    "ffmpeg_path",
    "ffprobe_path",
    "load_audio",
    "probe_audio",
    "sniff_format",
    "validate_report",
]
