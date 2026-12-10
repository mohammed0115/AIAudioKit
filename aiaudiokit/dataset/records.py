"""``build_records``: one row per usable clip, audio features as columns (schema
``aiaudiokit.records``).

The records join an ``AudioIndex`` and its ``AudioQA`` on ``audio_id`` and add classical
features (``aiaudiokit.features``). Every column has a *role* from a closed set, written to a
sidecar ``schema.json`` next to the CSV, so a downstream tabular library knows what it may
train on (``feature``), what to predict (``target``), how to group folds (``group``) and
what it must never use as an input (``id``, ``path``, ``qa``, ``meta``, ``split``). The role
set and sidecar layout are the same as the sister image kit's records (no shared code).

An optional ``transcript`` column (role ``meta``) holds text from ``aiaudiokit.transcribe``
when the caller passes it; it is speech content, never a feature.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._jsonschema import validate_json
from .._version import __version__
from ..dsp import FloatArray
from ..errors import InvalidParameterError
from ..features import (
    DEFAULT_FAMILIES,
    FEATURE_FAMILIES,
    check_families,
    feature_names,
    feature_vector,
)
from ..guidance import GUIDANCE_JSON_SCHEMA, Guidance, build_guidance, next_step_text, summary_text
from ..io.loader import AudioClip
from ..limits import LoadLimits
from ._common import ESCAPE_MARK, FORMULA_PREFIXES, Caveat, caveat, escape_text, unescape_text
from .model import AudioIndex, AudioRecord
from .qa import index_fingerprint, read_and_decode
from .qa_model import QA_NUMBERS, AudioQA, QAClip

__all__ = [
    "CSV_DIALECT",
    "DTYPES",
    "RECORDS_SCHEMA_ID",
    "RECORDS_SCHEMA_VERSION",
    "RECORDS_SIDECAR_SCHEMA",
    "ROLES",
    "AudioRecords",
    "FeatureCollector",
    "RecordColumn",
    "build_records",
    "read_records",
    "validate_records_schema",
]

RECORDS_SCHEMA_ID = "aiaudiokit.records"
RECORDS_SCHEMA_VERSION = "1.0.0"

#: Closed set of column roles (the same set as the sister kits). Only ``feature`` columns
#: are model inputs.
ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split", "feature", "qa", "meta")
#: Column value types.
DTYPES: tuple[str, ...] = ("string", "float64", "int64", "bool")
#: Roles at most one column may carry (``id``: exactly one).
SINGLE_ROLES: tuple[str, ...] = ("id", "path", "target", "group", "split")
CSV_NAME = "records.csv"
SIDECAR_NAME = "schema.json"
#: How the CSV is written (also in the sidecar, key ``csv``).
CSV_DIALECT: dict[str, Any] = {
    "encoding": "utf-8",
    "delimiter": ",",
    "quotechar": '"',
    "line_terminator": "\n",
    "header": True,
    "null": "",
    "true": "true",
    "false": "false",
    "list_separator": ";",
    "text_escape": {
        "applies_to": "string columns",
        "prefixes": list(FORMULA_PREFIXES),
        "mark": ESCAPE_MARK,
        "rule": "a string cell starting with one of prefixes or with mark is written with "
        "mark in front; readers remove one leading mark",
    },
}
#: A group count below this is named in the caveats (too few for 5 grouped folds).
MIN_GROUPS = 5


@dataclass(frozen=True)
class RecordColumn:
    """One column: name, role (``ROLES``), dtype (``DTYPES``), whether it can be empty, and
    for ``feature`` columns its family and normalisation."""

    name: str
    role: str
    dtype: str
    nullable: bool
    description: str
    family: str | None = None
    normalisation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "description": self.description,
            "family": self.family,
            "normalisation": self.normalisation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordColumn:
        return cls(
            str(data["name"]),
            str(data["role"]),
            str(data["dtype"]),
            bool(data["nullable"]),
            str(data["description"]),
            None if data.get("family") is None else str(data["family"]),
            None if data.get("normalisation") is None else str(data["normalisation"]),
        )


def _c(name: str, role: str, dtype: str, nullable: bool, description: str) -> RecordColumn:
    return RecordColumn(name, role, dtype, nullable, description)


KEY_COLUMNS: tuple[RecordColumn, ...] = (
    _c("audio_id", "id", "string", False, "SHA-256 of the file bytes (the index audio_id)"),
    _c("relpath", "path", "string", False, "first file carrying the clip, relative to root"),
    _c("label", "target", "string", True, "label of that file (empty: unlabelled)"),
    _c("split", "split", "string", True, "split of that file (train, val, test; empty: none)"),
    _c("group_id", "group", "string", False, "near-duplicate and declared group (check_audio)"),
)
_QA_NUMBER_TEXT = {
    "rms_dbfs": "level over all samples, dBFS",
    "active_rms_dbfs": "level over active (non-silent) frames, dBFS",
    "peak_dbfs": "peak level, dBFS",
    "loudness_lufs_approx": "approximate BS.1770-style integrated loudness, LUFS",
    "clipping_ratio": "share of clipped samples",
    "dc_offset": "largest absolute channel mean",
    "silence_share": "share of inactive frames (energy VAD)",
    "snr_db": "estimated SNR (heuristic), dB",
}
QA_COLUMNS: tuple[RecordColumn, ...] = (
    _c("status", "qa", "string", False, "QA status (always ok: other clips are excluded)"),
    _c("n_files", "meta", "int64", False, "index files with these bytes"),
    _c("format", "meta", "string", True, "container format"),
    _c("codec", "meta", "string", True, "codec"),
    _c("sample_rate", "meta", "int64", False, "decoded sample rate in Hz"),
    _c("channels", "meta", "int64", False, "decoded channels"),
    _c("duration_s", "meta", "float64", False, "decoded duration in seconds"),
    _c("low_detail", "qa", "bool", False, "too little non-silent audio to fingerprint"),
    _c("cluster_id", "qa", "string", False, "identical or near-identical clips"),
    _c("leak", "qa", "bool", False, "the group has files in more than one split"),
    _c("label_conflict", "qa", "bool", False, "the cluster has files with more than one label"),
    _c("quality_verdict", "qa", "string", True, "pass or fail (empty: quality not checked)"),
    _c("failed_checks", "qa", "string", True, "failed quality checks, ';'-separated (empty: none)"),
    *(_c(n, "qa", "float64", True, _QA_NUMBER_TEXT[n]) for n in QA_NUMBERS),
)
TRANSCRIPT_COLUMN = _c(
    "transcript",
    "meta",
    "string",
    True,
    "speech-to-text output (unverified; speech content, never a feature)",
)


def feature_columns(families: Iterable[str] = DEFAULT_FAMILIES) -> tuple[RecordColumn, ...]:
    """The feature columns ``build_records`` writes for these families."""
    return tuple(
        RecordColumn(
            name, "feature", "float64", False, fam.description, fam.name, fam.normalisation
        )
        for fam in (FEATURE_FAMILIES[f] for f in check_families(families))
        for name in fam.columns
    )


class FeatureCollector:
    """Computes the features of every clip ``check_audio`` decodes, in the same pass.

    collector = FeatureCollector()
    qa = check_audio(index, root, on_decoded=collector)
    records = build_records(index, qa, features=collector)
    """

    def __init__(self, families: Iterable[str] = DEFAULT_FAMILIES) -> None:
        self.families: tuple[str, ...] = check_families(families)
        self._vectors: dict[str, FloatArray] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return feature_names(self.families)

    def __call__(self, audio_id: str, clip: AudioClip) -> None:
        if audio_id not in self._vectors:
            self._vectors[audio_id] = feature_vector(clip, self.families)

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, audio_id: object) -> bool:
        return audio_id in self._vectors

    def vector(self, audio_id: str) -> FloatArray | None:
        return self._vectors.get(audio_id)


def _cell(value: Any, dtype: str) -> str:
    if value is None:
        return ""
    if dtype == "bool":
        return "true" if value else "false"
    if dtype == "float64":
        return repr(float(value))
    if dtype == "int64":
        return str(int(value))
    return escape_text(str(value))


def _parse(text: str, col: RecordColumn, line: int) -> Any:
    if text == "":
        if not col.nullable:
            raise InvalidParameterError(f"line {line}: {col.name} must not be empty")
        return None
    try:
        if col.dtype == "float64":
            value = float(text)
            if not np.isfinite(value):
                raise ValueError(text)
            return value
        if col.dtype == "int64":
            return int(text)
    except ValueError as exc:
        raise InvalidParameterError(f"line {line}: {col.name}: not a {col.dtype}") from exc
    if col.dtype == "bool":
        if text not in ("true", "false"):
            raise InvalidParameterError(f"line {line}: {col.name}: not true/false")
        return text == "true"
    return unescape_text(text)


@dataclass(frozen=True)
class AudioRecords:
    """The result of ``build_records``: ``columns`` (with roles) and one row per usable clip
    (tuples in column order), sorted by relpath. ``excluded`` counts clips left out by
    status. Write it with ``write(folder)``; read it back with ``read_records``."""

    columns: tuple[RecordColumn, ...]
    rows: tuple[tuple[Any, ...], ...]
    index_fingerprint: str
    families: tuple[str, ...]
    transcripts: bool = False
    excluded: dict[str, int] = field(default_factory=dict, hash=False)
    index_truncated: bool = False
    qa_truncated: bool = False
    producer_version: str = __version__
    schema_version: str = RECORDS_SCHEMA_VERSION

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def columns_with_role(self, role: str) -> tuple[str, ...]:
        if role not in ROLES:
            raise InvalidParameterError(f"unknown role {role!r}; roles: {list(ROLES)}")
        return tuple(c.name for c in self.columns if c.role == role)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """The model inputs: columns with role ``feature``."""
        return self.columns_with_role("feature")

    def column(self, name: str) -> tuple[Any, ...]:
        try:
            k = self.column_names.index(name)
        except ValueError:
            raise InvalidParameterError(f"no column {name!r}") from None
        return tuple(r[k] for r in self.rows)

    def feature_matrix(self) -> FloatArray:
        """Rows x feature columns as float64."""
        ks = [k for k, c in enumerate(self.columns) if c.role == "feature"]
        out: FloatArray = np.array(
            [[np.nan if r[k] is None else r[k] for k in ks] for r in self.rows], dtype=np.float64
        ).reshape(len(self.rows), len(ks))
        return out

    def to_rows(self) -> list[dict[str, Any]]:
        names = self.column_names
        return [dict(zip(names, r, strict=True)) for r in self.rows]

    # ---- plain language ------------------------------------------------------------------

    def _count(self, name: str, predicate: Any) -> int:
        return sum(1 for v in self.column(name) if predicate(v))

    def caveats(self) -> tuple[Caveat, ...]:
        out: list[Caveat] = []
        n = len(self.rows)
        if not n:
            out.append(caveat("records.empty"))
        if self.index_truncated or self.qa_truncated:
            out.append(caveat("records.incomplete"))
        if self.excluded:
            listed = ", ".join(f"{k} {v}" for k, v in self.excluded.items())
            out.append(caveat("records.excluded", count=sum(self.excluded.values()), listed=listed))
        if not n:
            return tuple(out)
        leaks = self._count("leak", bool)
        if leaks:
            out.append(caveat("records.leak", count=leaks))
        conflicts = self._count("label_conflict", bool)
        if conflicts:
            out.append(caveat("records.label_conflict", count=conflicts))
        unlabelled = self._count("label", lambda v: v is None)
        if unlabelled:
            out.append(caveat("records.unlabelled", count=unlabelled))
        if len({v for v in self.column("label") if v is not None}) == 1:
            out.append(caveat("records.single_label"))
        groups = len(set(self.column("group_id")))
        if groups < MIN_GROUPS:
            out.append(caveat("records.few_groups", count=groups))
        if not self.feature_columns:
            out.append(caveat("records.no_features"))
        if "duration" in self.families:
            out.append(caveat("records.duration_features"))
        if self.transcripts:
            out.append(caveat("records.transcripts"))
        return tuple(out)

    def next_steps(self) -> tuple[str, ...]:
        codes = [c.code for c in self.caveats()]
        steps: list[str | None] = []
        if "records.excluded" in codes:
            steps.append(next_step_text("records.excluded"))
        if self.rows:
            steps.append(next_step_text("records.advice.feature_role"))
            steps.append(next_step_text("records.advice.target_group"))
        steps += [next_step_text(c) for c in codes if c != "records.excluded"]
        if self.rows:
            steps.append(next_step_text("records.advice.qa_filter"))
            steps.append(next_step_text("records.advice.baseline"))
        return tuple(dict.fromkeys(s for s in steps if s))

    def guidance(self) -> Guidance:
        caveats = self.caveats()
        return build_guidance(
            summary_text(
                "records",
                rows=len(self.rows),
                features=len(self.feature_columns),
                groups=len(set(self.column("group_id"))),
                excluded=sum(self.excluded.values()),
                caveats=len(caveats),
            ),
            (c.message for c in caveats),
            self.next_steps(),
        )

    def summary(self) -> str:
        roles = Counter(c.role for c in self.columns)
        lines = [
            f"Audio records ({RECORDS_SCHEMA_ID} {self.schema_version})",
            f"Rows: {len(self.rows)} usable clip(s); excluded: "
            + (", ".join(f"{k} {v}" for k, v in self.excluded.items()) or "none"),
            "Columns: " + ", ".join(f"{r} {roles[r]}" for r in ROLES if roles[r]),
            f"Features: {len(self.feature_columns)} ({', '.join(self.families) or 'none'})",
        ]
        labels = Counter(v for v in self.column("label") if v is not None)
        if labels:
            lines.append("Labels: " + ", ".join(f"{k} {labels[k]}" for k in sorted(labels)))
        lines.append(f"Groups: {len(set(self.column('group_id')))}")
        g = self.guidance()
        if g.caveats:
            lines.append("Caveats:")
            lines += [f"  - {t}" for t in g.caveats]
        if g.next_steps:
            lines.append("Next steps:")
            lines += [f"  - {t}" for t in g.next_steps]
        return "\n".join(lines)

    # ---- serialisation -------------------------------------------------------------------

    def to_csv_bytes(self) -> bytes:
        """The CSV file (UTF-8, no BOM, ``\\n`` line ends, header row, ``CSV_DIALECT``)."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self.column_names)
        dtypes = [c.dtype for c in self.columns]
        for r in self.rows:
            writer.writerow([_cell(v, t) for v, t in zip(r, dtypes, strict=True)])
        return buf.getvalue().encode("utf-8")

    def sidecar(self) -> dict[str, Any]:
        """The ``schema.json`` content (validated by ``validate_records_schema``)."""
        data = self.to_csv_bytes()
        families = [
            {
                "name": name,
                "dims": len(FEATURE_FAMILIES[name].columns),
                "description": FEATURE_FAMILIES[name].description,
                "normalisation": FEATURE_FAMILIES[name].normalisation,
            }
            for name in self.families
        ]
        return {
            "schema": RECORDS_SCHEMA_ID,
            "schema_version": self.schema_version,
            "producer": {"name": "aiaudiokit", "version": self.producer_version},
            "index_fingerprint": self.index_fingerprint,
            "rows": len(self.rows),
            "files": {
                "csv": {
                    "name": CSV_NAME,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
            },
            "csv": CSV_DIALECT,
            "columns": [c.to_dict() for c in self.columns],
            "feature_families": families,
            "settings": {"features": list(self.families), "transcripts": self.transcripts},
            "excluded": dict(self.excluded),
            "index_truncated": self.index_truncated,
            "qa_truncated": self.qa_truncated,
            "caveats": [c.to_dict() for c in self.caveats()],
            "next_steps": list(self.next_steps()),
            "guidance": self.guidance().to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        """The description of the table (the ``schema.json`` content)."""
        return self.sidecar()

    def write(self, folder: str | os.PathLike[str]) -> None:
        """Write ``records.csv`` and ``schema.json`` into ``folder`` (created if missing).
        The same records give the same bytes."""
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, CSV_NAME), "wb") as fh:
            fh.write(self.to_csv_bytes())
        text = json.dumps(
            self.sidecar(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        with open(os.path.join(folder, SIDECAR_NAME), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")


# ---- building ---------------------------------------------------------------------------------


def build_records(
    index: AudioIndex,
    qa: AudioQA,
    *,
    features: Iterable[str] | FeatureCollector = DEFAULT_FAMILIES,
    root: str | os.PathLike[str] | None = None,
    load_limits: LoadLimits | None = None,
    transcripts: Mapping[str, str] | None = None,
) -> AudioRecords:
    """One row per distinct usable clip (QA status ``ok``) of ``index``, joined with ``qa``
    on ``audio_id``.

    ``features``: the feature families to compute (``aiaudiokit.features.FEATURE_FAMILIES``;
    default mfcc, spectral, zcr, rms; ``duration`` is opt-in) or the ``FeatureCollector``
    passed to ``check_audio(on_decoded=...)``, which already holds them. Clips it does not
    hold are decoded again from ``root`` if given (SHA-256 re-checked; a failure excludes the
    clip); otherwise that is an error. ``transcripts``: optional ``{audio_id: text}`` from
    ``aiaudiokit.transcribe``; adds a ``transcript`` column with role ``meta``.

    Raises ``InvalidParameterError`` when ``qa`` was not built on ``index`` (different
    ``index_fingerprint``), for unknown families, or when features are missing.
    """
    if not isinstance(index, AudioIndex):
        raise InvalidParameterError("index must be an AudioIndex (see index_audio)")
    if not isinstance(qa, AudioQA):
        raise InvalidParameterError("qa must be an AudioQA (see check_audio)")
    if qa.index_fingerprint != index_fingerprint(index):
        raise InvalidParameterError(
            "the QA was not built on this index (index_fingerprint differs): run check_audio "
            "on this index"
        )
    collector: FeatureCollector | None = None
    if isinstance(features, FeatureCollector):
        collector, families = features, features.families
    else:
        families = check_families(features)
    llim = load_limits or LoadLimits()
    root_real = None if root is None else os.path.realpath(os.fspath(root))

    files_of: dict[str, list[AudioRecord]] = defaultdict(list)
    for r in index.records:
        if r.ok and r.audio_id is not None:
            files_of[r.audio_id].append(r)
    usable: list[QAClip] = [c for c in qa.clips if c.usable]
    group_splits: dict[str, set[str]] = defaultdict(set)
    cluster_labels: dict[str, set[str]] = defaultdict(set)
    for c in usable:
        for r in files_of[c.audio_id]:
            if r.split is not None:
                group_splits[c.group_id or ""].add(r.split)
            if r.label is not None:
                cluster_labels[c.cluster_id or ""].add(r.label)

    excluded = Counter(c.status for c in qa.clips if not c.usable)
    n_feat = len(feature_names(families))
    rows: list[tuple[Any, ...]] = []
    missing = 0
    for c in usable:
        vec: FloatArray = np.zeros(0)
        if n_feat:
            got = collector.vector(c.audio_id) if collector is not None else None
            if got is None and root_real is not None:
                status, _, clip = read_and_decode(root_real, c.relpath, c.audio_id, llim)
                if clip is None:
                    excluded[f"recheck_{status}"] += 1
                    continue
                got = feature_vector(clip, families)
            if got is None:
                missing += 1
                continue
            vec = got
        first = next(r for r in files_of[c.audio_id] if r.relpath == c.relpath)
        row: tuple[Any, ...] = (
            c.audio_id,
            c.relpath,
            first.label,
            first.split,
            c.group_id,
            *(float(v) for v in vec),
            c.status,
            c.n_files,
            c.format,
            c.codec,
            c.sample_rate,
            c.channels,
            c.duration_s,
            bool(c.low_detail),
            c.cluster_id,
            len(group_splits[c.group_id or ""]) > 1,
            len(cluster_labels[c.cluster_id or ""]) > 1,
            c.quality_verdict,
            ";".join(c.failed_checks) or None,
            *(getattr(c, n) for n in QA_NUMBERS),
        )
        if transcripts is not None:
            text = transcripts.get(c.audio_id)
            row = (*row, None if text is None else str(text))
        rows.append(row)
    if missing:
        raise InvalidParameterError(
            f"features of {missing} clip(s) are missing: pass the FeatureCollector given to "
            "check_audio(on_decoded=...), or root= to decode the clips again"
        )
    columns = (*KEY_COLUMNS, *feature_columns(families), *QA_COLUMNS)
    if transcripts is not None:
        columns = (*columns, TRANSCRIPT_COLUMN)
    return AudioRecords(
        columns=columns,
        rows=tuple(rows),
        index_fingerprint=qa.index_fingerprint,
        families=families,
        transcripts=transcripts is not None,
        excluded={k: excluded[k] for k in sorted(excluded)},
        index_truncated=index.truncated,
        qa_truncated=qa.truncated,
    )


# ---- reading ----------------------------------------------------------------------------------


def _sidecar_path(path: str | os.PathLike[str]) -> str:
    p = os.fspath(path)
    if os.path.isdir(p):
        return os.path.join(p, SIDECAR_NAME)
    if os.path.basename(p) == CSV_NAME:
        return os.path.join(os.path.dirname(p), SIDECAR_NAME)
    return p


def read_records(path: str | os.PathLike[str]) -> AudioRecords:
    """Read records written by ``AudioRecords.write``: ``path`` is the folder, its
    ``schema.json`` or its ``records.csv``. The sidecar is validated, the CSV must have the
    SHA-256 the sidecar names and the columns it lists; values get their dtypes back and
    escaped text is unescaped, so ``read_records(folder) == records``."""
    side = _sidecar_path(path)
    try:
        with open(side, encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidParameterError(f"cannot read {SIDECAR_NAME}: {exc}") from exc
    errors = validate_records_schema(meta)
    if errors:
        raise InvalidParameterError("not a valid records schema: " + "; ".join(errors[:5]))
    csv_meta = meta["files"]["csv"]
    with open(os.path.join(os.path.dirname(side), csv_meta["name"]), "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != csv_meta["sha256"]:
        raise InvalidParameterError("the CSV does not match its schema.json (SHA-256 differs)")
    columns = tuple(RecordColumn.from_dict(c) for c in meta["columns"])
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    if next(reader, None) != [c.name for c in columns]:
        raise InvalidParameterError("the CSV header does not match the schema columns")
    rows = []
    for line, cells in enumerate(reader, 2):
        if len(cells) != len(columns):
            raise InvalidParameterError(f"line {line}: {len(cells)} cells, expected {len(columns)}")
        rows.append(tuple(_parse(t, c, line) for t, c in zip(cells, columns, strict=True)))
    if len(rows) != meta["rows"]:
        raise InvalidParameterError(
            f"the CSV has {len(rows)} rows, {SIDECAR_NAME} says {meta['rows']}"
        )
    settings = meta["settings"]
    return AudioRecords(
        columns=columns,
        rows=tuple(rows),
        index_fingerprint=meta["index_fingerprint"],
        families=tuple(settings["features"]),
        transcripts=bool(settings["transcripts"]),
        excluded={str(k): int(v) for k, v in meta["excluded"].items()},
        index_truncated=bool(meta["index_truncated"]),
        qa_truncated=bool(meta["qa_truncated"]),
        producer_version=meta["producer"]["version"],
        schema_version=meta["schema_version"],
    )


_TEXT: dict[str, Any] = {"type": "string"}
_NULL_TEXT: dict[str, Any] = {"type": ["string", "null"]}

#: JSON Schema (draft 2020-12) of the ``schema.json`` sidecar (``docs/records.schema.json``).
RECORDS_SIDECAR_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"{RECORDS_SCHEMA_ID}/{RECORDS_SCHEMA_VERSION}",
    "type": "object",
    "required": [
        "schema",
        "schema_version",
        "producer",
        "index_fingerprint",
        "rows",
        "files",
        "csv",
        "columns",
        "feature_families",
        "settings",
        "excluded",
        "index_truncated",
        "qa_truncated",
        "caveats",
        "next_steps",
        "guidance",
    ],
    "properties": {
        "schema": {"const": RECORDS_SCHEMA_ID},
        "schema_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"},
        "producer": {
            "type": "object",
            "required": ["name", "version"],
            "properties": {"name": {"const": "aiaudiokit"}, "version": _TEXT},
        },
        "index_fingerprint": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "rows": {"type": "integer", "minimum": 0},
        "files": {
            "type": "object",
            "required": ["csv"],
            "properties": {
                "csv": {
                    "type": "object",
                    "required": ["name", "sha256", "bytes"],
                    "properties": {
                        "name": {"const": CSV_NAME},
                        "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "bytes": {"type": "integer", "minimum": 0},
                    },
                }
            },
        },
        "csv": {"type": "object"},
        "columns": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": [
                    "name",
                    "role",
                    "dtype",
                    "nullable",
                    "description",
                    "family",
                    "normalisation",
                ],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "role": {"enum": list(ROLES)},
                    "dtype": {"enum": list(DTYPES)},
                    "nullable": {"type": "boolean"},
                    "description": _TEXT,
                    "family": _NULL_TEXT,
                    "normalisation": _NULL_TEXT,
                },
                "additionalProperties": False,
            },
        },
        "feature_families": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "dims", "description", "normalisation"],
                "properties": {
                    "name": {"enum": list(FEATURE_FAMILIES)},
                    "dims": {"type": "integer", "minimum": 1},
                },
            },
        },
        "settings": {
            "type": "object",
            "required": ["features", "transcripts"],
            "properties": {
                "features": {"type": "array", "items": {"enum": list(FEATURE_FAMILIES)}},
                "transcripts": {"type": "boolean"},
            },
        },
        "excluded": {"type": "object", "additionalProperties": {"type": "integer"}},
        "index_truncated": {"type": "boolean"},
        "qa_truncated": {"type": "boolean"},
        "caveats": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["code", "message"],
                "properties": {"code": _TEXT, "message": _TEXT},
            },
        },
        "next_steps": {"type": "array", "items": _TEXT},
        "guidance": GUIDANCE_JSON_SCHEMA,
    },
}


def validate_records_schema(data: Any) -> list[str]:
    """Structural check of a ``schema.json`` sidecar, plus the role rules: exactly one
    ``id`` column, at most one of each of ``path``, ``target``, ``group``, ``split``, unique
    column names, and ``feature`` columns of dtype float64. [] means valid."""
    errors = validate_json(RECORDS_SIDECAR_SCHEMA, data)
    if errors:
        return errors
    cols = data["columns"]
    names = [c["name"] for c in cols]
    if len(set(names)) != len(names):
        errors.append("columns: duplicate names")
    roles = Counter(c["role"] for c in cols)
    if roles["id"] != 1:
        errors.append("columns: exactly one column must have role 'id'")
    errors += [f"columns: more than one '{r}' column" for r in SINGLE_ROLES if roles[r] > 1]
    errors += [
        f"columns: feature {c['name']!r} is not float64"
        for c in cols
        if c["role"] == "feature" and c["dtype"] != "float64"
    ]
    return errors
