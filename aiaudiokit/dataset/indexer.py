"""``index_audio``: walk a folder of audio files (or read a manifest) into an ``AudioIndex``.

Safety rules, in walk order:

- the root is resolved once; nothing outside it is opened. Symbolic links are skipped by
  default; when followed, a link leaving the root is refused and a folder reached twice is
  not entered again;
- hidden entries (name starting with ``.``) and ``__MACOSX`` folders are skipped;
- counts are capped by ``IndexLimits``; a cap stops the walk and marks the index truncated;
- each file is hashed by streaming (never more than ``LoadLimits.max_bytes``), its format
  sniffed from magic bytes and checked against the allow-list, then its header read
  (``probe_audio``: WAV, FLAC and Ogg in Python, other formats through ffprobe when it is
  installed) under the same limits as ``load_audio``. The audio is not decoded.

No problem with one file stops the walk: it becomes a record status and an ``IndexProblem``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .._version import __version__
from ..errors import (
    AudioTooLargeError,
    CorruptAudioError,
    InvalidParameterError,
    UnrecognisedFormatError,
    UnsupportedFormatError,
)
from ..io.loader import probe_audio
from ..io.sniff import SNIFF_BYTES, sniff_format
from ..limits import LoadLimits
from .model import AudioIndex, AudioRecord, IndexProblem, WalkStats

__all__ = [
    "DEFAULT_EXTENSIONS",
    "EXTENSION_FORMATS",
    "SPLIT_ALIASES",
    "IndexLimits",
    "index_audio",
]

LabelMode = Literal["auto", "folders", "manifest", "none"]
SplitMode = Literal["auto", "folders", "none"]

#: Extension -> the container its content should have (for ``file.extension_mismatch``).
EXTENSION_FORMATS: dict[str, str] = {
    ".wav": "wav",
    ".wave": "wav",
    ".flac": "flac",
    ".ogg": "ogg",
    ".oga": "ogg",
    ".opus": "ogg",
    ".mp3": "mp3",
    ".m4a": "mp4",
    ".mp4": "mp4",
    ".3gp": "mp4",
    ".webm": "webm",
    ".mka": "webm",
    ".aac": "aac",
    ".aif": "aiff",
    ".aiff": "aiff",
    ".aifc": "aiff",
    ".amr": "amr",
    ".caf": "caf",
}
#: Extensions indexed by default.
DEFAULT_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_FORMATS)
#: Folder or manifest split name (lower-cased) -> canonical split.
SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
_SKIPPED_DIRS = frozenset({"__MACOSX"})
_MANIFEST_SUFFIXES = (".csv", ".jsonl", ".ndjson")
_CHUNK = 1 << 20
_MAX_DETAIL = 300


@dataclass(frozen=True)
class IndexLimits:
    """Caps on the walk. Reaching ``max_files``, ``max_entries`` or ``max_manifest_rows``
    stops reading and marks the index ``truncated`` (never a silent partial result)."""

    #: Audio files indexed (by extension), at most.
    max_files: int = 200_000
    #: Directory entries looked at (any kind, hidden ones included), at most.
    max_entries: int = 1_000_000
    #: Folder depth below the root, at most.
    max_depth: int = 32
    #: Manifest file size in bytes, at most.
    max_manifest_bytes: int = 256 * 1024 * 1024
    #: Manifest data rows, at most.
    max_manifest_rows: int = 200_000

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise InvalidParameterError(f"IndexLimits.{name} must be a positive integer")


# ---- path helpers ------------------------------------------------------------------------


def inside(path: str, root: str) -> bool:
    """``path`` equals ``root`` or lies below it (both absolute, normalised)."""
    a, b = os.path.normcase(path), os.path.normcase(root)
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:  # different drives on Windows
        return False


def _relpath(path: str, root: str) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def clip_text(text: str, limit: int = _MAX_DETAIL) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# ---- the walk ----------------------------------------------------------------------------


@dataclass
class _Walk:
    files: list[tuple[tuple[str, ...], str]] = field(default_factory=list)
    problems: list[IndexProblem] = field(default_factory=list)
    dirs: int = 0
    hidden: int = 0
    other: int = 0
    links: int = 0
    entries: int = 0
    truncated: bool = False


def _walk(root: str, extensions: frozenset[str], follow: bool, lim: IndexLimits) -> _Walk:
    """Audio files under ``root`` as (relative parts, absolute path), sorted by name."""
    w = _Walk()
    visited = {os.path.normcase(root)}

    def visit(directory: str, parts: tuple[str, ...]) -> bool:
        w.dirs += 1
        try:
            with os.scandir(directory) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            rel = "/".join(parts) or "."
            w.problems.append(
                IndexProblem("walk.unreadable_dir", rel, clip_text(str(exc.strerror)))
            )
            return True
        for entry in entries:
            w.entries += 1
            if w.entries > lim.max_entries:
                w.problems.append(
                    IndexProblem(
                        "walk.max_entries", "/".join(parts), f"max_entries={lim.max_entries}"
                    )
                )
                w.truncated = True
                return False
            name = entry.name
            rel_parts = (*parts, name)
            rel = "/".join(rel_parts)
            if name.startswith(".") or name in _SKIPPED_DIRS:
                w.hidden += 1
                continue
            try:
                if entry.is_symlink():
                    if not follow:
                        w.links += 1
                        w.problems.append(IndexProblem("walk.symlink_skipped", rel))
                        continue
                    if not inside(os.path.realpath(entry.path), root):
                        w.links += 1
                        w.problems.append(IndexProblem("walk.symlink_outside_root", rel))
                        continue
                is_dir = entry.is_dir(follow_symlinks=follow)
                is_file = not is_dir and entry.is_file(follow_symlinks=follow)
            except OSError as exc:
                w.problems.append(IndexProblem("walk.unreadable_dir", rel, clip_text(str(exc))))
                continue
            if is_dir:
                if len(rel_parts) > lim.max_depth:
                    w.problems.append(
                        IndexProblem("walk.too_deep", rel, f"max_depth={lim.max_depth}")
                    )
                    continue
                key = os.path.normcase(os.path.realpath(entry.path))
                if key in visited:
                    w.problems.append(IndexProblem("walk.symlink_loop", rel))
                    continue
                visited.add(key)
                if not visit(entry.path, rel_parts):
                    return False
            elif is_file and os.path.splitext(name)[1].lower() in extensions:
                if len(w.files) >= lim.max_files:
                    w.problems.append(
                        IndexProblem("walk.max_files", rel, f"max_files={lim.max_files}")
                    )
                    w.truncated = True
                    return False
                w.files.append((rel_parts, entry.path))
            else:
                w.other += 1
        return True

    visit(root, ())
    return w


# ---- one file ----------------------------------------------------------------------------


def sha256_file(path: str, max_bytes: int) -> tuple[str | None, int]:
    """``(hex digest, size)`` streamed; ``(None, size)`` when over ``max_bytes``."""
    size = os.path.getsize(path)
    if size > max_bytes:
        return None, size
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest(), size


def _probe(
    path: str, ext: str, lim: LoadLimits, read_headers: bool
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Record fields and ``(problem code, detail)`` pairs of one file."""
    problems: list[tuple[str, str]] = []
    try:
        audio_id, size = sha256_file(path, lim.max_bytes)
    except OSError as exc:
        return {"status": "unreadable"}, [("file.unreadable", clip_text(str(exc.strerror)))]
    fields: dict[str, Any] = {"bytes": size, "audio_id": audio_id}
    if size == 0:
        return {**fields, "status": "empty"}, [("file.empty", "")]
    if audio_id is None:
        return {**fields, "status": "too_large"}, [("file.too_large", f"max_bytes={lim.max_bytes}")]
    try:
        with open(path, "rb") as fh:
            sniffed = sniff_format(fh.read(SNIFF_BYTES))
    except OSError as exc:
        return {**fields, "status": "unreadable"}, [
            ("file.unreadable", clip_text(str(exc.strerror)))
        ]
    if sniffed.format is not None:
        fields["format"] = sniffed.format
        fields["codec"] = sniffed.codec
        expected = EXTENSION_FORMATS.get(ext)
        if expected is not None and expected != sniffed.format:
            problems.append(("file.extension_mismatch", f"{ext} holds {sniffed.format}"))
    if not read_headers:
        if sniffed.format is None:
            return {**fields, "status": "unrecognised"}, [*problems, ("file.unrecognised", "")]
        if sniffed.format not in lim.allowed_formats:
            return {**fields, "status": "unsupported_format"}, [
                *problems,
                ("file.unsupported_format", sniffed.format),
            ]
        return {**fields, "status": "ok"}, problems
    try:
        p = probe_audio(path, limits=lim)
    except UnrecognisedFormatError:
        return {**fields, "status": "unrecognised"}, [*problems, ("file.unrecognised", "")]
    except UnsupportedFormatError:
        return {**fields, "status": "unsupported_format"}, [
            *problems,
            ("file.unsupported_format", str(sniffed.format)),
        ]
    except AudioTooLargeError as exc:
        return {**fields, "status": "too_large"}, [
            *problems,
            ("file.too_large", clip_text(str(exc))),
        ]
    except CorruptAudioError as exc:
        return {**fields, "status": "bad_header"}, [
            *problems,
            ("file.bad_header", clip_text(str(exc))),
        ]
    except Exception as exc:  # a probe must never stop the walk
        return {**fields, "status": "unreadable"}, [
            *problems,
            ("file.unreadable", clip_text(str(exc))),
        ]
    fields.update(
        format=p.format,
        codec=p.codec,
        sample_rate=p.sample_rate,
        channels=p.channels,
        duration_s=p.duration_s,
        bits=p.bits,
        metadata_present=p.metadata_present,
        probe=p.method,
        status="ok",
    )
    if p.method == "none" or p.duration_s is None:
        problems.append(("file.not_probed", "install ffprobe for duration and sample rate"))
    return fields, problems


# ---- manifest ----------------------------------------------------------------------------


@dataclass
class _Manifest:
    rows: list[tuple[int, dict[str, str | None]]] = field(default_factory=list)
    columns: tuple[str, ...] = ()
    problems: list[IndexProblem] = field(default_factory=list)
    truncated: bool = False


def _cell(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float | str):
        text = str(value).strip()
        return text or None
    raise ValueError(f"unsupported value type {type(value).__name__}")


def _manifest_rows(path: Path) -> Iterator[tuple[int, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise InvalidParameterError(f"manifest {path.name}: no header row")
            try:
                for row in reader:
                    yield reader.line_num, row
            except csv.Error as exc:
                yield reader.line_num, f"CSV error: {exc}"
        else:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield no, f"not JSON: {exc.msg}"
                    continue
                yield no, obj if isinstance(obj, dict) else "line is not a JSON object"


def _read_manifest(path: Path, lim: IndexLimits) -> _Manifest:
    if path.suffix.lower() not in _MANIFEST_SUFFIXES:
        raise InvalidParameterError(f"manifest {path.name}: use a .csv, .jsonl or .ndjson file")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InvalidParameterError(f"manifest {path.name}: {exc.strerror}") from exc
    if size > lim.max_manifest_bytes:
        raise InvalidParameterError(
            f"manifest {path.name} is {size} bytes > max_manifest_bytes={lim.max_manifest_bytes}"
        )
    m = _Manifest()
    columns: set[str] = set()
    try:
        for no, raw in _manifest_rows(path):
            if len(m.rows) >= lim.max_manifest_rows:
                m.problems.append(IndexProblem("manifest.max_rows", "", f"line {no}"))
                m.truncated = True
                break
            if isinstance(raw, str):
                m.problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: {raw}"))
                continue
            try:
                row = {str(k).strip().lower(): _cell(v) for k, v in raw.items() if k is not None}
            except ValueError as exc:
                m.problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: {exc}"))
                continue
            columns |= set(row)
            m.rows.append((no, row))
    except UnicodeDecodeError as exc:
        raise InvalidParameterError(f"manifest {path.name} is not UTF-8 text") from exc
    except OSError as exc:
        raise InvalidParameterError(f"manifest {path.name}: {exc.strerror}") from exc
    if m.rows and "path" not in columns:
        raise InvalidParameterError(f"manifest {path.name} has no 'path' column")
    m.columns = tuple(sorted(columns))
    return m


def _resolve_manifest_path(raw: str, root: str, follow: bool) -> tuple[str | None, str | None, str]:
    text = raw.replace("\\", "/")
    lexical = os.path.normpath(text if os.path.isabs(text) else os.path.join(root, text))
    if not inside(lexical, root) or lexical == root:
        return None, None, "manifest.outside_root"
    real = os.path.realpath(lexical)
    if not inside(real, root):
        return None, None, "manifest.outside_root"
    if os.path.normcase(real) != os.path.normcase(lexical) and not follow:
        return None, None, "manifest.symlink_skipped"
    if not os.path.isfile(real):
        return None, None, "manifest.missing_file"
    return _relpath(lexical, root), real, ""


# ---- layout ------------------------------------------------------------------------------


@dataclass
class _Plan:
    layout: str
    label_source: str
    split_source: str
    reasons: list[str]
    use_splits: bool
    label_depth: int | None


def _names(items: Iterable[str]) -> str:
    return ", ".join(repr(x) for x in sorted(items))


def _plan_folders(files: list[tuple[tuple[str, ...], str]], labels: str, splits: str) -> _Plan:
    reasons: list[str] = []
    top_dirs = {parts[0] for parts, _ in files if len(parts) > 1}
    split_dirs = {d for d in top_dirs if d.lower() in SPLIT_ALIASES}
    use_splits = False
    if splits == "folders":
        if not split_dirs:
            raise InvalidParameterError(
                "splits='folders' but no top-level folder is named train, val or test "
                f"(or an alias: {', '.join(sorted(SPLIT_ALIASES))})"
            )
        use_splits = True
        reasons.append(f"splits='folders': split folders {_names(split_dirs)}")
    elif splits == "auto" and split_dirs:
        if split_dirs == top_dirs:
            use_splits = True
            reasons.append(
                f"every top-level folder holding audio is a split name ({_names(split_dirs)}): "
                "splits from folders"
            )
        else:
            reasons.append(
                f"top-level folders mix split names ({_names(split_dirs)}) and other names "
                f"({_names(top_dirs - split_dirs)}): split folders not used"
            )
    elif splits == "none":
        reasons.append("splits='none': split folders not read")
    depth = 1 if use_splits else 0
    label_depth: int | None
    if labels == "none":
        reasons.append("labels='none': labels not read")
        label_depth = None
    else:
        sub = {
            parts[depth]
            for parts, _ in files
            if len(parts) > depth + 1 and (not use_splits or parts[0] in split_dirs)
        }
        where = "below the split folders" if use_splits else "at the top level"
        if sub or labels == "folders":
            label_depth = depth
            reasons.append(
                f"{len(sub)} folder name(s) {where} hold audio: labels from folder names"
                if labels == "auto"
                else f"labels='folders': labels from the folder names {where}"
            )
        else:
            label_depth = None
            reasons.append(f"no folder {where} holds audio: no labels")
    if use_splits:
        layout = "split_class_folders" if label_depth is not None else "split_folders"
    else:
        layout = "class_folders" if label_depth is not None else "flat"
    return _Plan(
        layout,
        "folders" if label_depth is not None else "none",
        "folders" if use_splits else "none",
        reasons,
        use_splits,
        label_depth,
    )


# ---- entry point -------------------------------------------------------------------------


def index_audio(
    root: str | os.PathLike[str],
    *,
    labels: LabelMode = "auto",
    manifest: str | os.PathLike[str] | None = None,
    splits: SplitMode = "auto",
    follow_symlinks: bool = False,
    extensions: Iterable[str] | None = None,
    read_headers: bool = True,
    limits: IndexLimits | None = None,
    load_limits: LoadLimits | None = None,
) -> AudioIndex:
    """Index every audio file under ``root`` into an ``AudioIndex``.

    ``labels``: ``"auto"`` (manifest if given, else class folders when sub-folders hold
    audio, else none), ``"folders"``, ``"manifest"`` (needs ``manifest``) or ``"none"``.
    ``manifest``: a ``.csv`` (header row) or ``.jsonl`` file with a ``path`` column relative
    to ``root`` and optional ``label``, ``split`` and ``group`` columns.
    ``splits``: ``"auto"`` (split folders train/val/test and aliases when every top-level
    folder is one; the manifest ``split`` column), ``"folders"`` or ``"none"``.
    ``read_headers``: read each header for format, codec, sample rate, channels and
    duration (no audio decode); false only hashes and sniffs.

    Bad arguments, a missing root and an unusable manifest raise ``InvalidParameterError``;
    everything wrong with individual files or rows is reported, never raised.
    """
    if labels not in ("auto", "folders", "manifest", "none"):
        raise InvalidParameterError(f"labels must be auto, folders, manifest or none: {labels!r}")
    if splits not in ("auto", "folders", "none"):
        raise InvalidParameterError(f"splits must be auto, folders or none: {splits!r}")
    if labels == "manifest" and manifest is None:
        raise InvalidParameterError("labels='manifest' needs manifest=<path to .csv/.jsonl>")
    if manifest is not None and labels not in ("auto", "manifest"):
        raise InvalidParameterError("with a manifest, labels must be auto or manifest")
    if manifest is not None and splits == "folders":
        raise InvalidParameterError("with a manifest, splits come from its 'split' column")
    ilim = limits or IndexLimits()
    llim = load_limits or LoadLimits()
    exts = frozenset(
        e.lower() if e.startswith(".") else "." + e.lower()
        for e in (DEFAULT_EXTENSIONS if extensions is None else extensions)
    )
    if not exts:
        raise InvalidParameterError("extensions must not be empty")
    root_real = os.path.realpath(os.fspath(root))
    if not os.path.isdir(root_real):
        raise InvalidParameterError(f"root is not a folder: {Path(root).name!r}")

    walk = _walk(root_real, exts, follow_symlinks, ilim)
    problems: list[IndexProblem] = list(walk.problems)
    truncated = walk.truncated
    entries: list[tuple[str, str, str | None, str | None, str | None]] = []

    if manifest is not None:
        mpath = Path(manifest)
        m = _read_manifest(mpath, ilim)
        problems += m.problems
        truncated = truncated or m.truncated
        has_label = "label" in m.columns
        use_split = "split" in m.columns and splits != "none"
        reasons = [f"manifest {mpath.name!r} given: {len(m.rows)} row(s)"]
        reasons.append(
            "labels from its 'label' column" if has_label else "no 'label' column: no labels"
        )
        if "split" in m.columns:
            reasons.append("splits from its 'split' column" if use_split else "splits='none'")
        if "group" in m.columns:
            reasons.append("groups from its 'group' column")
        layout, label_source = "manifest", ("manifest" if has_label else "none")
        split_source = "manifest" if use_split else "none"
        seen: set[str] = set()
        unknown_splits: Counter[str] = Counter()
        for no, row in m.rows:
            raw = row.get("path")
            if not raw:
                problems.append(IndexProblem("manifest.bad_row", "", f"line {no}: empty path"))
                continue
            rel, abs_path, code = _resolve_manifest_path(raw, root_real, follow_symlinks)
            if rel is None or abs_path is None:
                problems.append(IndexProblem(code, clip_text(raw), f"line {no}"))
                continue
            if rel in seen:
                problems.append(IndexProblem("manifest.duplicate_path", rel, f"line {no}"))
                continue
            seen.add(rel)
            split = row.get("split") if use_split else None
            if split is not None:
                canon = SPLIT_ALIASES.get(split.lower())
                if canon is None:
                    unknown_splits[split] += 1
                else:
                    split = canon
            label, group = row.get("label"), row.get("group")
            entries.append(
                (
                    rel,
                    abs_path,
                    _nfc(label) if label else None,
                    split,
                    _nfc(group) if group else None,
                )
            )
        for value, n in sorted(unknown_splits.items()):
            problems.append(
                IndexProblem("manifest.unknown_split", "", f"split {value!r} on {n} row(s), kept")
            )
        for parts, _abs in walk.files:
            rel = "/".join(parts)
            if rel not in seen:
                problems.append(IndexProblem("manifest.unlisted_file", rel))
    else:
        plan = _plan_folders(walk.files, labels, splits)
        reasons = plan.reasons
        layout, label_source, split_source = plan.layout, plan.label_source, plan.split_source
        for parts, abs_path in walk.files:
            split = None
            if plan.use_splits and len(parts) > 1 and parts[0].lower() in SPLIT_ALIASES:
                split = SPLIT_ALIASES[parts[0].lower()]
            label = None
            d = plan.label_depth
            if d is not None and len(parts) > d + 1 and (d == 0 or split is not None):
                label = _nfc(parts[d])
            entries.append(("/".join(parts), abs_path, label, split, None))
        loose = sum(1 for e in entries if plan.label_depth is not None and e[2] is None)
        if loose:
            reasons.append(f"{loose} file(s) sit outside any label folder: no label")
        try:
            top = os.listdir(root_real)
        except OSError:
            top = []
        stray = sorted(n for n in top if n.lower().endswith(_MANIFEST_SUFFIXES) and n[:1] != ".")
        if stray:
            reasons.append(f"{_names(stray)} sit(s) in the root: pass manifest=... to use it")

    records: list[AudioRecord] = []
    for rel, abs_path, label, split, group in entries:
        ext = os.path.splitext(rel)[1].lower()
        fields, found = _probe(abs_path, ext, llim, read_headers)
        problems += [IndexProblem(code, rel, detail) for code, detail in found]
        if label_source != "none" and label is None:
            problems.append(IndexProblem("file.unlabelled", rel))
        records.append(
            AudioRecord(relpath=rel, extension=ext, label=label, split=split, group=group, **fields)
        )
    records.sort(key=lambda r: r.relpath)
    problems.sort(key=lambda q: (q.relpath, q.code, q.detail))
    settings: dict[str, Any] = {
        "labels": labels,
        "splits": splits,
        "manifest": Path(manifest).name if manifest is not None else None,
        "follow_symlinks": follow_symlinks,
        "read_headers": read_headers,
        "extensions": sorted(exts),
        "limits": asdict(ilim),
        "load_limits": llim.to_dict(),
        "created_by": f"aiaudiokit {__version__}",
    }
    return AudioIndex(
        records=tuple(records),
        layout=layout,
        layout_reasons=tuple(reasons),
        label_source=label_source,
        split_source=split_source,
        problems=tuple(problems),
        truncated=truncated,
        walk=WalkStats(walk.dirs, walk.hidden, walk.other, walk.links),
        settings=settings,
    )
