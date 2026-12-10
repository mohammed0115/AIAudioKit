"""``analyze_audio``: load one file safely and report its facts and quality as one result
(schema ``aiaudiokit.audio_report``), with findings and the guidance block."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ._jsonschema import validate_json
from ._version import __version__
from .guidance import GUIDANCE_JSON_SCHEMA, Guidance, build_guidance, next_step_text, summary_text
from .io.loader import AudioClip, AudioSource, load_audio
from .limits import LoadLimits
from .quality.report import (
    CHECKS,
    SEVERITIES,
    VERDICTS,
    AudioQuality,
    QualityThresholds,
    assess_quality,
)

__all__ = [
    "REPORT_JSON_SCHEMA",
    "REPORT_SCHEMA_ID",
    "REPORT_SCHEMA_VERSION",
    "AudioReport",
    "analyze_audio",
    "validate_report",
]

REPORT_SCHEMA_ID = "aiaudiokit.audio_report"
REPORT_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class AudioReport:
    """Facts of one clip (``clip``, without samples) and its ``quality``."""

    clip: AudioClip
    quality: AudioQuality

    @property
    def verdict(self) -> str:
        return self.quality.verdict

    def guidance(self) -> Guidance:
        f = self.quality.findings
        return build_guidance(
            summary_text(
                "report",
                format=self.clip.format or "array",
                codec=self.clip.codec or "",
                rate=self.clip.sample_rate,
                channels=self.clip.channels,
                duration=self.clip.duration_s,
                verdict=self.verdict,
                warnings=sum(1 for x in f if x.severity == "warning"),
                errors=sum(1 for x in f if x.severity == "error"),
            ),
            (x.message for x in f),
            [next_step_text(x.code) for x in f],
        )

    def to_dict(self) -> dict[str, Any]:
        quality = self.quality.to_dict()
        quality.pop("guidance")
        findings = quality.pop("findings")
        return {
            "schema": REPORT_SCHEMA_ID,
            "schema_version": REPORT_SCHEMA_VERSION,
            "library_version": __version__,
            "clip": self.clip.to_dict(),
            "quality": quality,
            "verdict": self.verdict,
            "findings": findings,
            "guidance": self.guidance().to_dict(),
        }

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )


def analyze_audio(
    source: AudioSource,
    *,
    limits: LoadLimits | None = None,
    thresholds: QualityThresholds | None = None,
) -> AudioReport:
    """Load one audio file (a path or its bytes) safely and measure its quality.

    ``limits``: ``LoadLimits`` fields to change. ``thresholds``: ``QualityThresholds``
    fields to change. Raises the errors of ``load_audio``."""
    clip = load_audio(source, limits=limits)
    return AudioReport(clip, assess_quality(clip, thresholds=thresholds))


_NUM_OR_NULL: dict[str, Any] = {"type": ["number", "null"]}

#: JSON Schema (draft 2020-12) of ``AudioReport.to_dict()`` (``docs/audio_report.schema.json``).
REPORT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{REPORT_SCHEMA_ID}/{REPORT_SCHEMA_VERSION}",
    "type": "object",
    "required": ["schema", "schema_version", "clip", "quality", "verdict", "findings", "guidance"],
    "properties": {
        "schema": {"const": REPORT_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "clip": {
            "type": "object",
            "required": [
                "format",
                "codec",
                "decoder",
                "sample_rate",
                "channels",
                "frames",
                "duration_s",
                "bits",
                "source_bytes",
                "metadata_present",
            ],
            "properties": {
                "decoder": {"enum": ["builtin", "ffmpeg", "array"]},
                "sample_rate": {"type": "integer", "minimum": 1},
                "channels": {"type": "integer", "minimum": 1},
                "frames": {"type": "integer", "minimum": 1},
                "duration_s": {"type": "number"},
                "metadata_present": {"type": "array", "items": {"type": "string"}},
            },
        },
        "quality": {
            "type": "object",
            "required": ["checks", "verdict", "thresholds", "snr_db", "rms_dbfs", "peak_dbfs"],
            "properties": {
                "checks": {
                    "type": "object",
                    "required": list(CHECKS),
                    "additionalProperties": {"enum": list(VERDICTS)},
                },
                "verdict": {"enum": ["pass", "fail"]},
                "snr_db": _NUM_OR_NULL,
                "loudness_lufs_approx": _NUM_OR_NULL,
                "active_rms_dbfs": _NUM_OR_NULL,
            },
        },
        "verdict": {"enum": ["pass", "fail"]},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "severity", "message"],
                "properties": {
                    "code": {"type": "string", "pattern": r"^(quality|input)\.[a-z_]+$"},
                    "severity": {"enum": list(SEVERITIES)},
                    "message": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "guidance": GUIDANCE_JSON_SCHEMA,
    },
}


def validate_report(data: Any) -> list[str]:
    """Structural check of an ``AudioReport.to_dict()`` payload. [] means valid."""
    return validate_json(REPORT_JSON_SCHEMA, data)
