"""The ``AudioQA`` result of ``check_audio`` (schema ``aiaudiokit.audio_qa``).

Plain data, like ``AudioIndex``: one ``QAClip`` per distinct ``audio_id`` (however many
files carry it), no absolute paths, times or user names; sorted keys and fixed orders make
the output byte-identical for the same index and files.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .._jsonschema import validate_json
from .._version import __version__
from ..errors import InvalidParameterError
from ..guidance import GUIDANCE_JSON_SCHEMA, Guidance, build_guidance, next_step_text, summary_text
from ._common import Caveat, caveat, json_line, sorted_counts
from .model import FEW_CLIPS_PER_LABEL, IMBALANCE_RATIO

__all__ = [
    "LINKS",
    "QA_CLIP_FIELDS",
    "QA_JSON_SCHEMA",
    "QA_NUMBERS",
    "QA_SCHEMA_ID",
    "QA_SCHEMA_VERSION",
    "QA_STATUSES",
    "AudioQA",
    "ClassStats",
    "LabelConflict",
    "LeakGroup",
    "QAClip",
    "validate_qa",
]

QA_SCHEMA_ID = "aiaudiokit.audio_qa"
QA_SCHEMA_VERSION = "1.0.0"

#: Status of one distinct clip after decoding. ``changed``: the bytes no longer have the
#: index's SHA-256; ``decoder_missing``: the format needs ffmpeg and none is on PATH;
#: ``not_checked``: ``QALimits.max_clips`` was reached first.
QA_STATUSES: tuple[str, ...] = (
    "ok",
    "decode_failed",
    "too_large",
    "unsupported_format",
    "unreadable",
    "changed",
    "outside_root",
    "decoder_missing",
    "not_checked",
)
#: Quality numbers of a clip (``None`` when not measured or ``quality=False``).
QA_NUMBERS: tuple[str, ...] = (
    "rms_dbfs",
    "active_rms_dbfs",
    "peak_dbfs",
    "loudness_lufs_approx",
    "clipping_ratio",
    "dc_offset",
    "silence_share",
    "snr_db",
)
#: Field order of ``QAClip.to_dict``.
QA_CLIP_FIELDS: tuple[str, ...] = (
    "audio_id",
    "relpath",
    "n_files",
    "status",
    "detail",
    "format",
    "codec",
    "sample_rate",
    "channels",
    "duration_s",
    "low_detail",
    "cluster_id",
    "group_id",
    *QA_NUMBERS,
    "quality_verdict",
    "failed_checks",
    "findings",
)
#: Kinds of link that join clips into one group.
LINKS: tuple[str, ...] = ("declared", "exact", "near")
#: Caveats whose next steps come first.
_FIRST = frozenset(
    {
        "qa.index_truncated",
        "qa.max_clips",
        "qa.max_pair_checks",
        "qa.no_clips",
        "qa.decode_problems",
    }
)
#: Per-label median durations differing by this factor or more are named in the caveats.
DURATION_RATIO = 2.0
#: A quality check whose failure share differs by this much between labels is named.
QUALITY_SHARE_GAP = 0.25


@dataclass(frozen=True)
class QAClip:
    """One distinct clip (one ``audio_id``). ``relpath`` is the first of its files (the one
    decoded); ``cluster_id``: smallest ``audio_id`` of its near-duplicate cluster;
    ``group_id``: smallest ``audio_id`` of its group (clusters joined by a declared group)."""

    audio_id: str
    relpath: str
    n_files: int
    status: str
    detail: str = ""
    format: str | None = None
    codec: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    duration_s: float | None = None
    low_detail: bool | None = None
    cluster_id: str | None = None
    group_id: str | None = None
    rms_dbfs: float | None = None
    active_rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    loudness_lufs_approx: float | None = None
    clipping_ratio: float | None = None
    dc_offset: float | None = None
    silence_share: float | None = None
    snr_db: float | None = None
    quality_verdict: str | None = None
    failed_checks: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in QA_CLIP_FIELDS}
        out["failed_checks"] = list(self.failed_checks)
        out["findings"] = list(self.findings)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAClip:
        kw: dict[str, Any] = {k: data.get(k) for k in QA_CLIP_FIELDS}
        kw["failed_checks"] = tuple(data.get("failed_checks") or ())
        kw["findings"] = tuple(data.get("findings") or ())
        kw["detail"] = str(data.get("detail") or "")
        return cls(**kw)


@dataclass(frozen=True)
class LeakGroup:
    """A group with files in more than one split. ``links``: how its clips are joined."""

    group_id: str
    links: tuple[str, ...]
    n_files: int
    n_clips: int
    by_split: dict[str, int]
    examples: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "links": list(self.links),
            "n_files": self.n_files,
            "n_clips": self.n_clips,
            "by_split": dict(self.by_split),
            "examples": list(self.examples),
        }


@dataclass(frozen=True)
class LabelConflict:
    """A cluster of identical or near-identical clips carrying more than one label."""

    cluster_id: str
    links: tuple[str, ...]
    n_files: int
    n_clips: int
    by_label: dict[str, int]
    examples: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "links": list(self.links),
            "n_files": self.n_files,
            "n_clips": self.n_clips,
            "by_label": dict(self.by_label),
            "examples": list(self.examples),
        }


@dataclass(frozen=True)
class ClassStats:
    """Numbers of one label (``None``: files without a label)."""

    label: str | None
    counts: dict[str, int]
    by_split: dict[str, int]
    duration: dict[str, float | None]
    sample_rates: dict[str, int]
    channels: dict[str, int]
    formats: dict[str, int]
    quality: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "counts": dict(self.counts),
            "by_split": dict(self.by_split),
            "duration": dict(self.duration),
            "sample_rates": dict(self.sample_rates),
            "channels": dict(self.channels),
            "formats": dict(self.formats),
            "quality": {k: dict(v) for k, v in self.quality.items()},
        }

    def fail_share(self, check: str) -> float | None:
        q = self.quality.get(check) or {}
        measured = int(q.get("measured") or 0)
        return None if not measured else int(q.get("failed") or 0) / measured


def _label_text(label: str | None) -> str:
    return "(no label)" if label is None else repr(label)


@dataclass(frozen=True)
class AudioQA:
    """The result of ``check_audio``: per-clip status, quality and clusters; leaks between
    splits; label conflicts; per-label numbers; caveats and next steps."""

    clips: tuple[QAClip, ...]
    classes: tuple[ClassStats, ...]
    leaks: tuple[LeakGroup, ...]
    label_conflicts: tuple[LabelConflict, ...]
    index_fingerprint: str
    index_files: int
    index_not_usable: int
    index_truncated: bool
    ber_threshold: float
    near_duplicates_complete: bool
    pair_checks: int
    leaks_total: int
    label_conflicts_total: int
    limits_reached: tuple[str, ...]
    labelled: bool
    split: bool
    quality: bool
    settings: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    schema_version: str = QA_SCHEMA_VERSION

    # ---- views ---------------------------------------------------------------------------

    @property
    def truncated(self) -> bool:
        return self.index_truncated or bool(self.limits_reached)

    @property
    def usable_clips(self) -> tuple[QAClip, ...]:
        return tuple(c for c in self.clips if c.usable)

    def clip(self, audio_id: str) -> QAClip | None:
        return next((c for c in self.clips if c.audio_id == audio_id), None)

    def counts_by_status(self) -> dict[str, int]:
        return sorted_counts(Counter(c.status for c in self.clips))

    def clusters(self) -> dict[str, tuple[str, ...]]:
        """cluster_id -> audio_ids, for clusters of two or more distinct clips."""
        acc: dict[str, list[str]] = {}
        for c in self.usable_clips:
            acc.setdefault(c.cluster_id or c.audio_id, []).append(c.audio_id)
        return {k: tuple(sorted(v)) for k, v in sorted(acc.items()) if len(v) > 1}

    def groups(self) -> dict[str, tuple[str, ...]]:
        """group_id -> audio_ids, for groups of two or more distinct clips."""
        acc: dict[str, list[str]] = {}
        for c in self.usable_clips:
            acc.setdefault(c.group_id or c.audio_id, []).append(c.audio_id)
        return {k: tuple(sorted(v)) for k, v in sorted(acc.items()) if len(v) > 1}

    def balance(self) -> dict[str, Any]:
        counts = {c.label: c.counts.get("decoded", 0) for c in self.classes if c.label is not None}
        if not counts:
            return {"labels": 0, "ratio": None}
        hi, lo = max(counts.values()), min(counts.values())
        return {"labels": len(counts), "ratio": None if lo == 0 else round(hi / lo, 4)}

    # ---- plain language ------------------------------------------------------------------

    def caveats(self) -> tuple[Caveat, ...]:
        out: list[Caveat] = []
        if self.index_truncated:
            out.append(caveat("qa.index_truncated"))
        for code in self.limits_reached:
            out.append(caveat(f"qa.{code}"))
        usable = self.usable_clips
        if not usable:
            out.append(caveat("qa.no_clips"))
        statuses = {
            k: v for k, v in self.counts_by_status().items() if k not in ("ok", "not_checked")
        }
        if statuses.get("decoder_missing"):
            out.append(caveat("qa.decoder_missing", count=statuses["decoder_missing"]))
        bad = sum(v for k, v in statuses.items() if k != "decoder_missing")
        if bad:
            listed = ", ".join(f"{k} {v}" for k, v in statuses.items() if k != "decoder_missing")
            out.append(caveat("qa.decode_problems", count=bad, listed=listed))
        exact = sum(c.n_files - 1 for c in usable if c.n_files > 1)
        if exact:
            out.append(caveat("qa.exact_duplicates", count=exact))
        clusters = self.clusters()
        if clusters:
            out.append(
                caveat(
                    "qa.near_duplicates",
                    clusters=len(clusters),
                    clips=sum(len(v) for v in clusters.values()),
                )
            )
        low = sum(1 for c in usable if c.low_detail)
        if low:
            out.append(caveat("qa.low_detail", count=low))
        if self.leaks_total:
            out.append(caveat("qa.leak", count=self.leaks_total))
        if self.label_conflicts_total:
            out.append(caveat("qa.label_conflict", count=self.label_conflicts_total))
        silent = sum(1 for c in usable if "quality.silent" in c.findings)
        if silent:
            out.append(caveat("qa.silent_clips", count=silent))
        labelled = [c for c in self.classes if c.label is not None]
        if labelled:
            decoded = {c.label: c.counts.get("decoded", 0) for c in labelled}
            few = [f"{k} ({v})" for k, v in decoded.items() if v < FEW_CLIPS_PER_LABEL]
            if few:
                out.append(
                    caveat(
                        "qa.few_clips_per_label", limit=FEW_CLIPS_PER_LABEL, listed=", ".join(few)
                    )
                )
            ratio = self.balance()["ratio"]
            if ratio is not None and ratio >= IMBALANCE_RATIO:
                out.append(caveat("qa.label_imbalance", ratio=ratio))
            medians = {c.label: c.duration["median"] for c in labelled if c.duration.get("median")}
            if len(medians) > 1:
                hi_l = max(medians, key=lambda k: (medians[k] or 0, k or ""))
                lo_l = min(medians, key=lambda k: (medians[k] or 0, k or ""))
                hi, lo = medians[hi_l] or 0.0, medians[lo_l] or 0.0
                if lo > 0 and hi / lo >= DURATION_RATIO:
                    out.append(
                        caveat(
                            "qa.duration_differs",
                            high_label=_label_text(hi_l),
                            high=hi,
                            low_label=_label_text(lo_l),
                            low=lo,
                        )
                    )
            rates = {
                c.label: max(c.sample_rates, key=lambda r: (c.sample_rates[r], r))
                for c in labelled
                if c.sample_rates
            }
            if len(set(rates.values())) > 1:
                listed = ", ".join(f"{_label_text(k)} {v} Hz" for k, v in rates.items())
                out.append(caveat("qa.sample_rate_differs", listed=listed))
            if self.quality:
                for check in ("level", "clipping", "silence", "snr", "sample_rate"):
                    shares = {
                        c.label: s for c in labelled if (s := c.fail_share(check)) is not None
                    }
                    if len(shares) < 2:
                        continue
                    hi_l = max(shares, key=lambda k: (shares[k], k or ""))
                    lo_l = min(shares, key=lambda k: (shares[k], k or ""))
                    if shares[hi_l] - shares[lo_l] >= QUALITY_SHARE_GAP:
                        out.append(
                            caveat(
                                "qa.quality_differs",
                                check=check,
                                high_label=_label_text(hi_l),
                                high_share=shares[hi_l],
                                low_label=_label_text(lo_l),
                                low_share=shares[lo_l],
                            )
                        )
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        codes = [c.code for c in self.caveats()]
        steps = [next_step_text(c) for c in codes if c in _FIRST]
        if self.usable_clips:
            steps.append(next_step_text("qa.advice.group_id"))
        steps += [next_step_text(c) for c in codes if c not in _FIRST]
        if self.usable_clips:
            steps.append(next_step_text("qa.advice.records"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def guidance(self) -> Guidance:
        caveats = self.caveats()
        return build_guidance(
            summary_text(
                "qa",
                clips=len(self.clips),
                usable=len(self.usable_clips),
                clusters=len(self.clusters()),
                leaks=self.leaks_total,
                caveats=len(caveats),
            ),
            (c.message for c in caveats),
            self.next_steps(),
        )

    def summary(self) -> str:
        lines = [
            f"Audio QA ({QA_SCHEMA_ID} {self.schema_version})",
            f"Clips: {len(self.clips)} distinct, {len(self.usable_clips)} decoded; statuses: "
            + ", ".join(f"{k} {v}" for k, v in self.counts_by_status().items()),
            f"Near-duplicate clusters: {len(self.clusters())} (bit error rate <= "
            f"{self.ber_threshold}); groups: {len(self.groups())}",
            f"Leaks between splits: {self.leaks_total}; label conflicts: "
            f"{self.label_conflicts_total}",
        ]
        for c in self.classes:
            d = c.duration
            lines.append(
                f"  {_label_text(c.label)}: {c.counts.get('decoded', 0)} clip(s), median "
                f"{d.get('median')} s, rates "
                + ", ".join(f"{k} Hz x{v}" for k, v in c.sample_rates.items())
            )
        g = self.guidance()
        if g.caveats:
            lines.append("Caveats:")
            lines += [f"  - {t}" for t in g.caveats]
        if g.next_steps:
            lines.append("Next steps:")
            lines += [f"  - {t}" for t in g.next_steps]
        return "\n".join(lines)

    # ---- serialisation -------------------------------------------------------------------

    def _header(self) -> dict[str, Any]:
        return {
            "schema": QA_SCHEMA_ID,
            "schema_version": self.schema_version,
            "library_version": __version__,
            "index_fingerprint": self.index_fingerprint,
            "index_files": self.index_files,
            "index_not_usable": self.index_not_usable,
            "index_truncated": self.index_truncated,
            "ber_threshold": self.ber_threshold,
            "near_duplicates_complete": self.near_duplicates_complete,
            "pair_checks": self.pair_checks,
            "leaks_total": self.leaks_total,
            "label_conflicts_total": self.label_conflicts_total,
            "limits_reached": list(self.limits_reached),
            "labelled": self.labelled,
            "split": self.split,
            "quality": self.quality,
            "settings": self.settings,
            "counts": {
                "clips": len(self.clips),
                "usable": len(self.usable_clips),
                "by_status": self.counts_by_status(),
                "clusters": len(self.clusters()),
                "groups": len(self.groups()),
            },
            "balance": self.balance(),
            "classes": [c.to_dict() for c in self.classes],
            "leaks": [g.to_dict() for g in self.leaks],
            "label_conflicts": [c.to_dict() for c in self.label_conflicts],
            "caveats": [c.to_dict() for c in self.caveats()],
            "guidance": self.guidance().to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        out = self._header()
        out["clips"] = [c.to_dict() for c in self.clips]
        return out

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    def to_jsonl(self, path: str | os.PathLike[str]) -> None:
        """A header line (``"type": "header"``), then one ``"type": "clip"`` line per clip."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json_line({"type": "header", **self._header()}))
            for c in self.clips:
                fh.write(json_line({"type": "clip", **c.to_dict()}))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioQA:
        """Rebuild from ``to_dict()`` output (``InvalidParameterError`` if invalid)."""
        errors = validate_qa(data)
        if errors:
            raise InvalidParameterError("not a valid audio QA: " + "; ".join(errors[:5]))
        return cls(
            clips=tuple(QAClip.from_dict(c) for c in data["clips"]),
            classes=tuple(
                ClassStats(**{**c, "label": c.get("label")}) for c in data.get("classes", [])
            ),
            leaks=tuple(
                LeakGroup(**{**g, "links": tuple(g["links"]), "examples": tuple(g["examples"])})
                for g in data.get("leaks", [])
            ),
            label_conflicts=tuple(
                LabelConflict(**{**g, "links": tuple(g["links"]), "examples": tuple(g["examples"])})
                for g in data.get("label_conflicts", [])
            ),
            index_fingerprint=data["index_fingerprint"],
            index_files=int(data["index_files"]),
            index_not_usable=int(data["index_not_usable"]),
            index_truncated=bool(data["index_truncated"]),
            ber_threshold=float(data["ber_threshold"]),
            near_duplicates_complete=bool(data["near_duplicates_complete"]),
            pair_checks=int(data["pair_checks"]),
            leaks_total=int(data["leaks_total"]),
            label_conflicts_total=int(data["label_conflicts_total"]),
            limits_reached=tuple(data["limits_reached"]),
            labelled=bool(data["labelled"]),
            split=bool(data["split"]),
            quality=bool(data["quality"]),
            settings=dict(data.get("settings") or {}),
            schema_version=data["schema_version"],
        )


_NUM_OR_NULL: dict[str, Any] = {"type": ["number", "null"]}
_STR_OR_NULL: dict[str, Any] = {"type": ["string", "null"]}
_TEXTS: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
_COUNTS: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer"}}
_CLIP_PROPERTIES: dict[str, Any] = {
    "audio_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "relpath": {"type": "string", "minLength": 1},
    "n_files": {"type": "integer", "minimum": 1},
    "status": {"enum": list(QA_STATUSES)},
    "detail": {"type": "string"},
    "format": _STR_OR_NULL,
    "codec": _STR_OR_NULL,
    "sample_rate": {"type": ["integer", "null"]},
    "channels": {"type": ["integer", "null"]},
    "duration_s": _NUM_OR_NULL,
    "low_detail": {"type": ["boolean", "null"]},
    "cluster_id": _STR_OR_NULL,
    "group_id": _STR_OR_NULL,
    **{name: _NUM_OR_NULL for name in QA_NUMBERS},
    "quality_verdict": {"enum": ["pass", "fail", None]},
    "failed_checks": _TEXTS,
    "findings": _TEXTS,
}
assert tuple(_CLIP_PROPERTIES) == QA_CLIP_FIELDS
_GROUP_ITEM: dict[str, Any] = {
    "type": "object",
    "required": ["links", "n_files", "n_clips", "examples"],
    "properties": {
        "links": {"type": "array", "items": {"enum": list(LINKS)}},
        "n_files": {"type": "integer"},
        "n_clips": {"type": "integer"},
        "examples": _TEXTS,
    },
}

#: JSON Schema (draft 2020-12) of ``AudioQA.to_dict()`` (``docs/audio_qa.schema.json``).
QA_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{QA_SCHEMA_ID}/{QA_SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "index_fingerprint",
        "index_files",
        "index_not_usable",
        "index_truncated",
        "ber_threshold",
        "near_duplicates_complete",
        "pair_checks",
        "leaks_total",
        "label_conflicts_total",
        "limits_reached",
        "labelled",
        "split",
        "quality",
        "clips",
    ],
    "properties": {
        "schema": {"const": QA_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "index_fingerprint": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "index_files": {"type": "integer", "minimum": 0},
        "index_not_usable": {"type": "integer", "minimum": 0},
        "index_truncated": {"type": "boolean"},
        "ber_threshold": {"type": "number"},
        "near_duplicates_complete": {"type": "boolean"},
        "pair_checks": {"type": "integer", "minimum": 0},
        "leaks_total": {"type": "integer", "minimum": 0},
        "label_conflicts_total": {"type": "integer", "minimum": 0},
        "limits_reached": {
            "type": "array",
            "items": {"enum": ["max_clips", "max_pair_checks", "max_listed"]},
        },
        "labelled": {"type": "boolean"},
        "split": {"type": "boolean"},
        "quality": {"type": "boolean"},
        "settings": {"type": "object"},
        "counts": {
            "type": "object",
            "properties": {
                "clips": {"type": "integer"},
                "usable": {"type": "integer"},
                "by_status": _COUNTS,
                "clusters": {"type": "integer"},
                "groups": {"type": "integer"},
            },
        },
        "balance": {"type": "object"},
        "classes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["label", "counts", "by_split", "duration", "sample_rates", "quality"],
                "properties": {"label": _STR_OR_NULL, "counts": _COUNTS, "by_split": _COUNTS},
            },
        },
        "leaks": {
            "type": "array",
            "items": {
                **_GROUP_ITEM,
                "required": [*_GROUP_ITEM["required"], "group_id", "by_split"],
            },
        },
        "label_conflicts": {
            "type": "array",
            "items": {
                **_GROUP_ITEM,
                "required": [*_GROUP_ITEM["required"], "cluster_id", "by_label"],
            },
        },
        "caveats": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "message"],
                "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
            },
        },
        "guidance": GUIDANCE_JSON_SCHEMA,
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "required": list(QA_CLIP_FIELDS),
                "properties": _CLIP_PROPERTIES,
                "additionalProperties": False,
            },
        },
    },
}


def validate_qa(data: Any) -> list[str]:
    """Structural check of an ``AudioQA.to_dict()`` payload. [] means valid."""
    return validate_json(QA_JSON_SCHEMA, data)
