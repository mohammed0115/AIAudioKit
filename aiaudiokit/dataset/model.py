"""Records, problems and the ``AudioIndex`` result (schema ``aiaudiokit.audio_index``).

Plain data: no file is opened except by the explicit ``to_*`` / ``from_jsonl`` calls.
Output is deterministic: records sorted by ``relpath``, problems by ``(relpath, code,
detail)``, JSON keys sorted, and nothing machine-specific (absolute paths, times, user
names) is stored.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .._jsonschema import validate_json
from .._version import __version__
from ..errors import InvalidParameterError
from ..guidance import GUIDANCE_JSON_SCHEMA, Guidance, build_guidance, next_step_text, summary_text
from ._common import Caveat, caveat, escape_text, json_line, sorted_counts

__all__ = [
    "FEW_CLIPS_PER_LABEL",
    "IMBALANCE_RATIO",
    "INDEX_JSON_SCHEMA",
    "LAYOUTS",
    "PROBLEM_CODES",
    "RECORD_FIELDS",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "STATUSES",
    "AudioIndex",
    "AudioRecord",
    "IndexProblem",
    "WalkStats",
    "validate_index",
]

SCHEMA_ID = "aiaudiokit.audio_index"
SCHEMA_VERSION = "1.0.0"

#: Status of one record: ``ok`` means an allowed audio format whose header was read within
#: the load limits (the audio itself is not decoded at this stage).
STATUSES: tuple[str, ...] = (
    "ok",
    "empty",
    "unreadable",
    "unrecognised",
    "unsupported_format",
    "too_large",
    "bad_header",
)

#: Problem code -> (severity, meaning). Codes are stable; new codes are a MINOR schema bump.
PROBLEM_CODES: dict[str, tuple[str, str]] = {
    "file.empty": ("error", "the file has 0 bytes"),
    "file.unreadable": ("error", "the file could not be read (permissions, I/O error)"),
    "file.unrecognised": ("error", "the bytes are not an audio format the library recognises"),
    "file.unsupported_format": ("error", "a recognised format that is not allowed"),
    "file.too_large": ("error", "bytes, duration, channels or sample rate exceed the limits"),
    "file.bad_header": ("error", "the audio header cannot be parsed"),
    "file.extension_mismatch": ("warning", "the file extension does not match its content"),
    "file.unlabelled": ("warning", "a clip without a label in a labelled layout"),
    "file.not_probed": ("info", "header facts unknown (the format needs ffprobe, not found)"),
    "walk.symlink_skipped": ("info", "a symbolic link was not followed (follow_symlinks=False)"),
    "walk.symlink_outside_root": ("warning", "a symbolic link points outside the root"),
    "walk.symlink_loop": ("info", "a linked folder was already visited"),
    "walk.too_deep": ("warning", "a folder deeper than IndexLimits.max_depth was not entered"),
    "walk.unreadable_dir": ("warning", "a folder could not be listed"),
    "walk.max_files": ("error", "IndexLimits.max_files reached: the walk stopped"),
    "walk.max_entries": ("error", "IndexLimits.max_entries reached: the walk stopped"),
    "manifest.bad_row": ("error", "a manifest row without a usable path"),
    "manifest.missing_file": ("error", "a manifest row points to a file that does not exist"),
    "manifest.outside_root": ("error", "a manifest row points outside the root"),
    "manifest.symlink_skipped": ("warning", "a manifest path goes through a symbolic link"),
    "manifest.duplicate_path": ("warning", "the same path is listed more than once"),
    "manifest.unknown_split": ("warning", "a split value that is not train/val/test or an alias"),
    "manifest.max_rows": ("error", "IndexLimits.max_manifest_rows reached: rows ignored"),
    "manifest.unlisted_file": ("info", "an audio file under the root that the manifest omits"),
}
SEVERITIES: tuple[str, ...] = ("error", "warning", "info")
LAYOUTS: tuple[str, ...] = (
    "flat",
    "class_folders",
    "split_folders",
    "split_class_folders",
    "manifest",
)
SOURCES: tuple[str, ...] = ("folders", "manifest", "none")

#: Column order of ``to_records`` / ``to_csv``.
RECORD_FIELDS: tuple[str, ...] = (
    "audio_id",
    "relpath",
    "label",
    "split",
    "group",
    "status",
    "format",
    "codec",
    "extension",
    "bytes",
    "sample_rate",
    "channels",
    "duration_s",
    "bits",
    "metadata_present",
    "probe",
)

#: A label with fewer usable clips than this is named in the caveats.
FEW_CLIPS_PER_LABEL = 10
#: Largest / smallest label count at or above this is named in the caveats.
IMBALANCE_RATIO = 10.0


@dataclass(frozen=True)
class AudioRecord:
    """One audio file. ``audio_id`` is the SHA-256 (hex) of the file bytes (``None`` when not
    hashed: empty, unreadable, over ``LoadLimits.max_bytes``). Header facts are ``None``
    when unknown; ``probe`` says where they came from (``header``, ``ffprobe``, ``none``)."""

    relpath: str
    status: str
    audio_id: str | None = None
    bytes: int | None = None
    format: str | None = None
    codec: str | None = None
    extension: str = ""
    sample_rate: int | None = None
    channels: int | None = None
    duration_s: float | None = None
    bits: int | None = None
    metadata_present: tuple[str, ...] = ()
    probe: str = "none"
    label: str | None = None
    split: str | None = None
    group: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in RECORD_FIELDS}
        out["metadata_present"] = list(self.metadata_present)
        if self.duration_s is not None:
            out["duration_s"] = round(self.duration_s, 6)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioRecord:
        def text(name: str) -> str | None:
            v = data.get(name)
            return None if v is None else str(v)

        def number(name: str) -> int | None:
            v = data.get(name)
            return None if v is None else int(v)

        dur = data.get("duration_s")
        return cls(
            relpath=str(data["relpath"]),
            status=str(data["status"]),
            audio_id=text("audio_id"),
            bytes=number("bytes"),
            format=text("format"),
            codec=text("codec"),
            extension=str(data.get("extension") or ""),
            sample_rate=number("sample_rate"),
            channels=number("channels"),
            duration_s=None if dur is None else float(dur),
            bits=number("bits"),
            metadata_present=tuple(str(k) for k in data.get("metadata_present") or ()),
            probe=str(data.get("probe") or "none"),
            label=text("label"),
            split=text("split"),
            group=text("group"),
        )


@dataclass(frozen=True)
class IndexProblem:
    """Something the walk could not use or wants you to know (``PROBLEM_CODES``)."""

    code: str
    relpath: str = ""
    detail: str = ""

    @property
    def severity(self) -> str:
        return PROBLEM_CODES[self.code][0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "relpath": self.relpath,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexProblem:
        return cls(str(data["code"]), str(data.get("relpath", "")), str(data.get("detail", "")))


@dataclass(frozen=True)
class WalkStats:
    """What the walk saw besides the indexed files."""

    dirs: int = 0
    hidden_skipped: int = 0
    other_files: int = 0
    symlinks_skipped: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "dirs": self.dirs,
            "hidden_skipped": self.hidden_skipped,
            "other_files": self.other_files,
            "symlinks_skipped": self.symlinks_skipped,
        }


@dataclass(frozen=True)
class AudioIndex:
    """The result of ``index_audio``: one record per audio file plus how it was read.

    ``layout`` is one of ``LAYOUTS``; ``layout_reasons`` says in words why. ``settings``
    records the arguments and limits used (no absolute paths)."""

    records: tuple[AudioRecord, ...]
    layout: str
    layout_reasons: tuple[str, ...] = ()
    label_source: str = "none"
    split_source: str = "none"
    problems: tuple[IndexProblem, ...] = ()
    truncated: bool = False
    walk: WalkStats = field(default_factory=WalkStats)
    settings: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    schema_version: str = SCHEMA_VERSION

    # ---- views ---------------------------------------------------------------------------

    @property
    def ok_records(self) -> tuple[AudioRecord, ...]:
        return tuple(r for r in self.records if r.ok)

    def counts_by_status(self) -> dict[str, int]:
        return sorted_counts(Counter(r.status for r in self.records))

    def counts_by_label(self) -> dict[str, int]:
        return sorted_counts(Counter(r.label for r in self.ok_records if r.label is not None))

    def counts_by_split(self) -> dict[str, int]:
        return sorted_counts(Counter(r.split for r in self.ok_records if r.split is not None))

    def counts_by_format(self) -> dict[str, int]:
        return sorted_counts(Counter(r.format for r in self.ok_records if r.format))

    def counts_by_sample_rate(self) -> dict[str, int]:
        return sorted_counts(Counter(r.sample_rate for r in self.ok_records if r.sample_rate))

    def counts_by_channels(self) -> dict[str, int]:
        return sorted_counts(Counter(r.channels for r in self.ok_records if r.channels))

    def counts_by_problem(self) -> dict[str, int]:
        return sorted_counts(Counter(p.code for p in self.problems))

    def total_duration_s(self) -> float:
        return round(sum(r.duration_s or 0.0 for r in self.ok_records), 3)

    def duplicates(self) -> dict[str, tuple[str, ...]]:
        """audio_id -> relpaths, for every audio_id carried by more than one file."""
        groups: dict[str, list[str]] = defaultdict(list)
        for r in self.records:
            if r.audio_id is not None:
                groups[r.audio_id].append(r.relpath)
        return {k: tuple(sorted(v)) for k, v in sorted(groups.items()) if len(v) > 1}

    # ---- plain language ------------------------------------------------------------------

    def caveats(self) -> tuple[Caveat, ...]:
        """Remarks about the dataset as a whole, most important first."""
        out: list[Caveat] = []
        ok = self.ok_records
        if not self.records:
            out.append(caveat("dataset.empty"))
        if self.truncated:
            out.append(caveat("dataset.truncated"))
        bad = len(self.records) - len(ok)
        if bad:
            listed = ", ".join(f"{k} {v}" for k, v in self.counts_by_status().items() if k != "ok")
            out.append(caveat("dataset.problem_files", count=bad, listed=listed))
        dups = self.duplicates()
        if dups:
            out.append(
                caveat(
                    "dataset.duplicate_files",
                    ids=len(dups),
                    files=sum(len(v) for v in dups.values()),
                )
            )
            by_id: dict[str, list[AudioRecord]] = defaultdict(list)
            for r in self.records:
                if r.audio_id in dups:
                    by_id[r.audio_id].append(r)
            cross_split = sum(
                1 for rs in by_id.values() if len({r.split for r in rs if r.split}) > 1
            )
            if cross_split:
                out.append(caveat("dataset.duplicates_across_splits", count=cross_split))
            cross_label = sum(
                1 for rs in by_id.values() if len({r.label for r in rs if r.label}) > 1
            )
            if cross_label:
                out.append(caveat("dataset.duplicates_across_labels", count=cross_label))
        labels = self.counts_by_label()
        if self.label_source != "none":
            unlabelled = sum(1 for r in ok if r.label is None)
            if unlabelled:
                out.append(caveat("dataset.unlabelled", count=unlabelled))
            if len(labels) == 1:
                out.append(caveat("dataset.single_label", label=next(iter(labels))))
            few = [f"{k} ({v})" for k, v in labels.items() if v < FEW_CLIPS_PER_LABEL]
            if few:
                out.append(
                    caveat(
                        "dataset.few_clips_per_label",
                        limit=FEW_CLIPS_PER_LABEL,
                        listed=", ".join(few),
                    )
                )
            if len(labels) > 1:
                hi, lo = max(labels.values()), min(labels.values())
                if hi / lo >= IMBALANCE_RATIO:
                    out.append(caveat("dataset.label_imbalance", ratio=hi / lo, high=hi, low=lo))
            folded: dict[str, list[str]] = defaultdict(list)
            for k in labels:
                folded[" ".join(k.casefold().split())].append(k)
            similar = [v for v in folded.values() if len(v) > 1]
            if similar:
                pairs = "; ".join(" / ".join(repr(x) for x in v) for v in similar)
                out.append(caveat("dataset.similar_labels", pairs=pairs))
        for code, counts in (
            ("dataset.mixed_formats", self.counts_by_format()),
            ("dataset.mixed_sample_rates", self.counts_by_sample_rate()),
            ("dataset.mixed_channels", self.counts_by_channels()),
        ):
            if len(counts) > 1:
                out.append(caveat(code, listed=", ".join(f"{k} {v}" for k, v in counts.items())))
        tagged = sum(1 for r in ok if r.metadata_present)
        if tagged:
            out.append(caveat("dataset.metadata_present", count=tagged))
        unprobed = sum(1 for r in ok if r.probe == "none")
        if unprobed:
            out.append(caveat("dataset.not_probed", count=unprobed))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        steps = [next_step_text(c.code) for c in self.caveats()]
        if self.records and self.split_source == "none":
            steps.append(next_step_text("dataset.advice.no_split"))
        if self.records:
            steps.append(next_step_text("dataset.advice.check"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def guidance(self) -> Guidance:
        caveats = self.caveats()
        return build_guidance(
            summary_text(
                "dataset",
                files=len(self.records),
                layout=self.layout,
                usable=len(self.ok_records),
                labels=len(self.counts_by_label()),
                hours=self.total_duration_s() / 3600.0,
                caveats=len(caveats),
            ),
            (c.message for c in caveats),
            self.next_steps(),
        )

    def summary(self) -> str:
        """A few plain-language lines: what was found, caveats, next steps."""
        ok = self.ok_records
        lines = [f"Audio index ({SCHEMA_ID} {self.schema_version})", f"Layout: {self.layout}"]
        lines += [f"  why: {r}" for r in self.layout_reasons]
        lines.append(
            f"Files: {len(self.records)} audio file(s) indexed, {len(ok)} usable, "
            f"{len(self.records) - len(ok)} not usable; {self.total_duration_s():.1f} s in all."
        )
        labels = self.counts_by_label()
        lines.append(
            f"Labels ({len(labels)}): " + ", ".join(f"{k} {v}" for k, v in labels.items())
            if labels
            else f"Labels: none (source: {self.label_source})"
        )
        splits = self.counts_by_split()
        lines.append("Splits: " + (", ".join(f"{k} {v}" for k, v in splits.items()) or "none"))
        for name, counts in (
            ("Formats", self.counts_by_format()),
            ("Sample rates", self.counts_by_sample_rate()),
            ("Channels", self.counts_by_channels()),
        ):
            if counts:
                lines.append(f"{name}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        if self.problems:
            sev = Counter(p.severity for p in self.problems)
            by_code = ", ".join(f"{k} {v}" for k, v in self.counts_by_problem().items())
            lines.append(
                f"Problems: {len(self.problems)} ({sev['error']} error, {sev['warning']} "
                f"warning, {sev['info']} info): {by_code}"
            )
        g = self.guidance()
        if g.caveats:
            lines.append("Caveats:")
            lines += [f"  - {c}" for c in g.caveats]
        if g.next_steps:
            lines.append("Next steps:")
            lines += [f"  - {s}" for s in g.next_steps]
        return "\n".join(lines)

    # ---- serialisation -------------------------------------------------------------------

    def _header(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "schema_version": self.schema_version,
            "library_version": __version__,
            "layout": self.layout,
            "layout_reasons": list(self.layout_reasons),
            "label_source": self.label_source,
            "split_source": self.split_source,
            "truncated": self.truncated,
            "walk": self.walk.to_dict(),
            "settings": self.settings,
            "counts": {
                "records": len(self.records),
                "ok": len(self.ok_records),
                "total_duration_s": self.total_duration_s(),
                "by_status": self.counts_by_status(),
                "by_label": self.counts_by_label(),
                "by_split": self.counts_by_split(),
                "by_format": self.counts_by_format(),
                "by_sample_rate": self.counts_by_sample_rate(),
                "by_channels": self.counts_by_channels(),
                "by_problem": self.counts_by_problem(),
            },
            "caveats": [c.to_dict() for c in self.caveats()],
            "guidance": self.guidance().to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        """The whole index as one JSON-safe dict (schema ``aiaudiokit.audio_index``)."""
        out = self._header()
        out["records"] = self.to_records()
        out["problems"] = [p.to_dict() for p in self.problems]
        return out

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False
        )

    def to_records(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.records]

    def to_jsonl(self, path: str | os.PathLike[str]) -> None:
        """A header line (``"type": "header"``), then one line per record and per problem."""
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json_line({"type": "header", **self._header()}))
            for r in self.records:
                fh.write(json_line({"type": "record", **r.to_dict()}))
            for p in self.problems:
                fh.write(json_line({"type": "problem", **p.to_dict()}))

    def to_csv(self, path: str | os.PathLike[str]) -> None:
        """Records only, columns ``RECORD_FIELDS``; ``metadata_present`` joined with ``;``.
        Text cells that start like a spreadsheet formula get a leading apostrophe."""
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(RECORD_FIELDS)
            for r in self.records:
                row = r.to_dict()
                row["metadata_present"] = ";".join(row["metadata_present"])
                writer.writerow(
                    [
                        "" if v is None else escape_text(v) if isinstance(v, str) else v
                        for v in row.values()
                    ]
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioIndex:
        """Rebuild from ``to_dict()`` output (``InvalidParameterError`` if invalid); counts
        and caveats are recomputed, not read."""
        errors = validate_index(data)
        if errors:
            raise InvalidParameterError("not a valid audio index: " + "; ".join(errors[:5]))
        walk = data.get("walk") or {}
        return cls(
            records=tuple(AudioRecord.from_dict(r) for r in data["records"]),
            layout=data["layout"],
            layout_reasons=tuple(data.get("layout_reasons", ())),
            label_source=data["label_source"],
            split_source=data["split_source"],
            problems=tuple(IndexProblem.from_dict(p) for p in data["problems"]),
            truncated=bool(data["truncated"]),
            walk=WalkStats(**{k: int(walk.get(k, 0)) for k in WalkStats().to_dict()}),
            settings=dict(data.get("settings") or {}),
            schema_version=data["schema_version"],
        )

    @classmethod
    def from_jsonl(cls, path: str | os.PathLike[str]) -> AudioIndex:
        """Read a file written by ``to_jsonl``."""
        header: dict[str, Any] | None = None
        records: list[dict[str, Any]] = []
        problems: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise InvalidParameterError(f"line {no}: not JSON ({exc.msg})") from exc
                kind = obj.pop("type", None) if isinstance(obj, dict) else None
                if header is None and kind != "header":
                    raise InvalidParameterError("the first line must be the header")
                if kind == "header" and header is None:
                    header = obj
                elif kind == "record":
                    records.append(obj)
                elif kind == "problem":
                    problems.append(obj)
                else:
                    raise InvalidParameterError(f"line {no}: unexpected line type {kind!r}")
        if header is None:
            raise InvalidParameterError("empty file: no header line")
        return cls.from_dict({**header, "records": records, "problems": problems})


_STR_OR_NULL: dict[str, Any] = {"type": ["string", "null"]}
_INT_OR_NULL: dict[str, Any] = {"type": ["integer", "null"], "minimum": 0}
_COUNTS: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "integer"}}
_CAVEATS: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["code", "message"],
        "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
    },
}
_RECORD_PROPERTIES: dict[str, Any] = {
    "audio_id": {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"},
    "relpath": {"type": "string", "minLength": 1},
    "label": _STR_OR_NULL,
    "split": _STR_OR_NULL,
    "group": _STR_OR_NULL,
    "status": {"enum": list(STATUSES)},
    "format": _STR_OR_NULL,
    "codec": _STR_OR_NULL,
    "extension": {"type": "string"},
    "bytes": _INT_OR_NULL,
    "sample_rate": _INT_OR_NULL,
    "channels": _INT_OR_NULL,
    "duration_s": {"type": ["number", "null"], "minimum": 0},
    "bits": _INT_OR_NULL,
    "metadata_present": {"type": "array", "items": {"type": "string"}},
    "probe": {"enum": ["header", "ffprobe", "none"]},
}
assert tuple(_RECORD_PROPERTIES) == RECORD_FIELDS

#: JSON Schema (draft 2020-12) of ``AudioIndex.to_dict()`` (``docs/audio_index.schema.json``).
#: A ``to_jsonl`` file holds the same objects split over lines, each with a ``"type"`` key.
INDEX_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{SCHEMA_ID}/{SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "layout",
        "label_source",
        "split_source",
        "truncated",
        "records",
        "problems",
    ],
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "library_version": {"type": "string"},
        "layout": {"enum": list(LAYOUTS)},
        "layout_reasons": {"type": "array", "items": {"type": "string"}},
        "label_source": {"enum": list(SOURCES)},
        "split_source": {"enum": list(SOURCES)},
        "truncated": {"type": "boolean"},
        "walk": {"type": "object", "additionalProperties": {"type": "integer"}},
        "settings": {"type": "object"},
        "counts": {
            "type": "object",
            "properties": {
                "records": {"type": "integer"},
                "ok": {"type": "integer"},
                "total_duration_s": {"type": "number"},
                "by_status": _COUNTS,
                "by_label": _COUNTS,
                "by_split": _COUNTS,
                "by_format": _COUNTS,
                "by_sample_rate": _COUNTS,
                "by_channels": _COUNTS,
                "by_problem": _COUNTS,
            },
        },
        "caveats": _CAVEATS,
        "guidance": GUIDANCE_JSON_SCHEMA,
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "required": list(RECORD_FIELDS),
                "properties": _RECORD_PROPERTIES,
                "additionalProperties": False,
            },
        },
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "severity", "relpath", "detail"],
                "properties": {
                    "code": {"enum": sorted(PROBLEM_CODES)},
                    "severity": {"enum": list(SEVERITIES)},
                    "relpath": {"type": "string"},
                    "detail": {"type": "string"},
                },
            },
        },
    },
}


def validate_index(data: Any) -> list[str]:
    """Structural check of an ``AudioIndex.to_dict()`` payload. [] means valid; a schema
    version with another MAJOR is refused."""
    errors = validate_json(INDEX_JSON_SCHEMA, data)
    if not errors and data["schema_version"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        errors.append(f"unsupported schema_version {data['schema_version']!r}")
    return errors
