"""``check_audio``: decode every usable clip of an ``AudioIndex`` and check the dataset.

Built on the index (the folder is not walked again): each distinct ``audio_id`` whose record
is ``ok`` is read once (its first file by relpath), its bytes are checked against the
index's SHA-256, decoded by ``load_audio`` under ``LoadLimits``, fingerprinted
(``aiaudiokit.dataset.fingerprint``) and, by default, measured by ``assess_quality``. Then
clips are clustered by fingerprint distance, groups are formed, and leaks between splits,
label conflicts and per-label numbers are computed. Nothing about one file raises: it
becomes a ``QAClip.status``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from typing import Any

from .._version import __version__
from ..errors import (
    AIAudioKitError,
    AudioTooLargeError,
    DecoderMissingError,
    InvalidParameterError,
    UnsupportedFormatError,
)
from ..io.loader import AudioClip, load_audio
from ..limits import LoadLimits
from ..quality.report import QualityThresholds, assess_quality
from .fingerprint import (
    DEFAULT_BER_THRESHOLD,
    MAX_BER_THRESHOLD,
    Fingerprint,
    fingerprint,
    fingerprint_distance,
)
from .indexer import clip_text, inside
from .model import AudioIndex, AudioRecord
from .qa_model import AudioQA, ClassStats, LabelConflict, LeakGroup, QAClip

__all__ = ["DecodedHook", "QALimits", "check_audio", "index_fingerprint", "read_and_decode"]

#: ``check_audio(on_decoded=)``: called as ``hook(audio_id, clip)`` once per decoded clip.
DecodedHook = Callable[[str, AudioClip], None]
#: Near-duplicate candidates must have durations within this share (plus 0.5 s).
DURATION_TOLERANCE = 0.05


@dataclass(frozen=True)
class QALimits:
    """Caps on ``check_audio``. Reaching one is reported in ``AudioQA.limits_reached``
    (never a silent partial result)."""

    #: Distinct clips decoded, at most; the rest get status ``not_checked``.
    max_clips: int = 100_000
    #: Fingerprint comparisons in the near-duplicate search, at most.
    max_pair_checks: int = 20_000_000
    #: Example relpaths kept per leak or label conflict.
    max_examples: int = 5
    #: Leaks and label conflicts listed, at most each (the totals stay exact).
    max_listed: int = 10_000

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise InvalidParameterError(f"QALimits.{name} must be a positive integer")


def index_fingerprint(index: AudioIndex) -> str:
    """SHA-256 (hex) of the index records in canonical JSON: the same records give the same
    fingerprint (ties a QA and records to their index)."""
    payload = json.dumps(
        index.to_records(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve(root: str, relpath: str) -> str | None:
    if not relpath or os.path.isabs(relpath) or relpath.startswith(("/", "\\")):
        return None
    if os.path.splitdrive(relpath)[0]:
        return None
    path = os.path.realpath(os.path.join(root, *relpath.split("/")))
    return path if inside(path, root) and path != root else None


def read_and_decode(
    root: str, relpath: str, audio_id: str, limits: LoadLimits
) -> tuple[str, str, AudioClip | None]:
    """``(status, detail, clip)`` of one file: path kept inside ``root``, bytes re-hashed
    against ``audio_id``, then ``load_audio`` under ``limits``."""
    path = _resolve(root, relpath)
    if path is None:
        return "outside_root", "", None
    try:
        with open(path, "rb") as fh:
            data = fh.read(limits.max_bytes + 1)
    except OSError as exc:
        return "unreadable", clip_text(str(exc.strerror), 200), None
    if len(data) > limits.max_bytes:
        return "too_large", f"max_bytes={limits.max_bytes}", None
    if hashlib.sha256(data).hexdigest() != audio_id:
        return "changed", "the bytes differ from the index (SHA-256)", None
    try:
        clip = load_audio(path, limits=limits)
    except DecoderMissingError as exc:
        return "decoder_missing", clip_text(str(exc), 200), None
    except AudioTooLargeError as exc:
        return "too_large", clip_text(str(exc), 200), None
    except UnsupportedFormatError as exc:
        return "unsupported_format", clip_text(str(exc), 200), None
    except AIAudioKitError as exc:
        return "decode_failed", clip_text(f"{exc.code}: {exc}", 200), None
    return "ok", "", clip


def _r(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _check_one(
    audio_id: str,
    relpath: str,
    n_files: int,
    root: str,
    llim: LoadLimits,
    qthr: QualityThresholds | None,
    hook: DecodedHook | None,
) -> tuple[QAClip, Fingerprint | None]:
    status, detail, clip = read_and_decode(root, relpath, audio_id, llim)
    if clip is None:
        return QAClip(audio_id, relpath, n_files, status, detail), None
    fp = fingerprint(clip)
    fields: dict[str, Any] = {
        "format": clip.format,
        "codec": clip.codec,
        "sample_rate": clip.sample_rate,
        "channels": clip.channels,
        "duration_s": _r(clip.duration_s, 6),
        "low_detail": fp.low_detail,
    }
    if qthr is not None:
        q = assess_quality(clip, thresholds=qthr)
        nums = q.numbers()
        fields.update(
            {
                k: nums[k]
                for k in (
                    "rms_dbfs",
                    "active_rms_dbfs",
                    "peak_dbfs",
                    "loudness_lufs_approx",
                    "clipping_ratio",
                    "dc_offset",
                    "silence_share",
                    "snr_db",
                )
            }
        )
        fields["quality_verdict"] = q.verdict
        fields["failed_checks"] = tuple(c for c, v in q.checks.items() if v == "fail")
        fields["findings"] = tuple(f.code for f in q.findings)
    if hook is not None:
        hook(audio_id, clip)
    return QAClip(audio_id, relpath, n_files, "ok", "", **fields), fp


class _Union:
    """Union-find over strings; the root of a set is its smallest member."""

    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo


def _near_pairs(
    prints: dict[str, Fingerprint], threshold: float, max_checks: int
) -> tuple[list[tuple[str, str]], int, bool]:
    """Pairs within ``threshold``, comparing only clips of similar duration (sorted sweep)."""
    order = sorted(
        (i for i, fp in prints.items() if not fp.low_detail),
        key=lambda i: (prints[i].duration_s, i),
    )
    pairs: list[tuple[str, str]] = []
    checks = 0
    for k, a in enumerate(order):
        da = prints[a].duration_s
        limit = da * (1 + DURATION_TOLERANCE) + 0.5
        for b in order[k + 1 :]:
            if prints[b].duration_s > limit:
                break
            if checks >= max_checks:
                return pairs, checks, False
            checks += 1
            if fingerprint_distance(prints[a], prints[b]) <= threshold:
                pairs.append((a, b))
    return pairs, checks, True


def _spread(sets: list[set[str]]) -> bool:
    carrying = [s for s in sets if s]
    return len(carrying) >= 2 and len(set().union(*carrying)) >= 2


def _examples(files: list[AudioRecord], key: str, k: int) -> tuple[str, ...]:
    firsts: dict[str, str] = {}
    for r in sorted(files, key=lambda r: r.relpath):
        v = getattr(r, key)
        if v is not None and v not in firsts:
            firsts[v] = r.relpath
    chosen = [firsts[v] for v in sorted(firsts)]
    rest = sorted(r.relpath for r in files if r.relpath not in chosen)
    return tuple((chosen + rest)[:k])


def _class_stats(
    label: str | None, files: list[AudioRecord], clips: dict[str, QAClip]
) -> ClassStats:
    decoded_files = [r for r in files if clips[r.audio_id or ""].usable]
    dec = list({r.audio_id: clips[r.audio_id or ""] for r in decoded_files}.values())
    statuses = Counter(clips[r.audio_id or ""].status for r in files)
    counts = {
        "files": len(files),
        "decoded": len(decoded_files),
        "failed": sum(v for k, v in statuses.items() if k not in ("ok", "not_checked")),
        "not_checked": statuses.get("not_checked", 0),
        "unique_clips": len({r.audio_id for r in files}),
        "clusters": len({c.cluster_id for c in dec}),
        "no_split": sum(1 for r in files if r.split is None),
    }
    by_split = Counter(r.split for r in files if r.split is not None)
    durs = [c.duration_s for c in dec if c.duration_s is not None]
    duration: dict[str, float | None] = {
        "min": _r(min(durs), 3) if durs else None,
        "median": _r(statistics.median(durs), 3) if durs else None,
        "max": _r(max(durs), 3) if durs else None,
        "total": _r(sum(durs), 3) if durs else None,
    }
    quality: dict[str, dict[str, Any]] = {}
    measured_q = [c for c in dec if c.quality_verdict is not None]
    for check in ("duration", "level", "clipping", "dc_offset", "silence", "snr", "sample_rate"):
        if check == "snr":
            pool = [c for c in measured_q if c.snr_db is not None]
        elif check == "level":
            pool = [c for c in measured_q if c.active_rms_dbfs is not None]
        else:
            pool = measured_q
        quality[check] = {
            "measured": len(pool),
            "failed": sum(1 for c in pool if check in c.failed_checks),
        }
    for number in ("active_rms_dbfs", "snr_db", "silence_share"):
        values = [v for c in dec if (v := getattr(c, number)) is not None]
        quality[number] = {"median": _r(statistics.median(values), 4) if values else None}

    def counted(attr: str) -> dict[str, int]:
        cnt = Counter(getattr(c, attr) for c in dec if getattr(c, attr) is not None)
        return {str(k): cnt[k] for k in sorted(cnt)}

    return ClassStats(
        label=label,
        counts=counts,
        by_split={k: by_split[k] for k in sorted(by_split)},
        duration=duration,
        sample_rates=counted("sample_rate"),
        channels=counted("channels"),
        formats=counted("format"),
        quality=quality,
    )


def check_audio(
    index: AudioIndex,
    root: str | os.PathLike[str],
    *,
    ber_threshold: float = DEFAULT_BER_THRESHOLD,
    quality: bool = True,
    quality_thresholds: QualityThresholds | None = None,
    limits: QALimits | None = None,
    load_limits: LoadLimits | None = None,
    on_decoded: DecodedHook | None = None,
) -> AudioQA:
    """Check the clips of ``index`` (files under ``root``, the folder it was built from).

    ``ber_threshold``: two clips whose fingerprints differ in at most this share of bits
    (bit error rate, 0-0.4, default 0.30) are near-duplicates. ``quality=False`` skips
    ``assess_quality``. ``load_limits``: pass the same ``LoadLimits`` as to ``index_audio``.
    ``on_decoded``: an optional ``hook(audio_id, clip)`` called once per decoded clip, so
    more can be computed from the same decode pass (for example a ``FeatureCollector`` for
    ``build_records``). An exception it raises propagates.

    Bad arguments and a missing root raise ``InvalidParameterError``; everything wrong with
    one clip is reported in its status.
    """
    if not isinstance(index, AudioIndex):
        raise InvalidParameterError("index must be an AudioIndex (see index_audio)")
    if (
        not isinstance(ber_threshold, int | float)
        or isinstance(ber_threshold, bool)
        or not math.isfinite(ber_threshold)
        or not 0 <= ber_threshold <= MAX_BER_THRESHOLD
    ):
        raise InvalidParameterError(
            f"ber_threshold must be a number in [0, {MAX_BER_THRESHOLD}], got {ber_threshold!r}"
        )
    qlim = limits or QALimits()
    llim = load_limits or LoadLimits()
    qthr = (quality_thresholds or QualityThresholds()) if quality else None
    root_real = os.path.realpath(os.fspath(root))
    if not os.path.isdir(root_real):
        raise InvalidParameterError(f"root is not a folder: {os.path.basename(root_real)!r}")

    usable = [r for r in index.records if r.ok and r.audio_id is not None]
    files_by_id: dict[str, list[AudioRecord]] = defaultdict(list)
    for r in usable:
        files_by_id[r.audio_id or ""].append(r)

    clips: dict[str, QAClip] = {}
    prints: dict[str, Fingerprint] = {}
    for n, (audio_id, files) in enumerate(files_by_id.items()):
        if n >= qlim.max_clips:
            clips[audio_id] = QAClip(
                audio_id, files[0].relpath, len(files), "not_checked", "QALimits.max_clips"
            )
            continue
        qa_clip, fp = _check_one(
            audio_id, files[0].relpath, len(files), root_real, llim, qthr, on_decoded
        )
        clips[audio_id] = qa_clip
        if fp is not None:
            prints[audio_id] = fp

    ok_ids = sorted(i for i, c in clips.items() if c.usable)
    pairs, pair_checks, complete = _near_pairs(prints, float(ber_threshold), qlim.max_pair_checks)
    clusters = _Union(ok_ids)
    for a, b in pairs:
        clusters.union(a, b)
    cluster_of = {i: clusters.find(i) for i in ok_ids}
    groups = _Union(ok_ids)
    for i in ok_ids:
        groups.union(i, cluster_of[i])
    declared_first: dict[str, str] = {}
    for r in usable:
        if r.group is not None and (r.audio_id or "") in cluster_of:
            first = declared_first.setdefault(r.group, r.audio_id or "")
            groups.union(first, r.audio_id or "")
    group_of = {i: groups.find(i) for i in ok_ids}
    for i in ok_ids:
        clips[i] = replace(clips[i], cluster_id=cluster_of[i], group_id=group_of[i])

    ok_files = [r for r in usable if (r.audio_id or "") in group_of]
    files_of_group: dict[str, list[AudioRecord]] = defaultdict(list)
    files_of_cluster: dict[str, list[AudioRecord]] = defaultdict(list)
    for r in ok_files:
        files_of_group[group_of[r.audio_id or ""]].append(r)
        files_of_cluster[cluster_of[r.audio_id or ""]].append(r)

    def values_by(files: list[AudioRecord], key: str, attr: str) -> list[set[str]]:
        acc: dict[str, set[str]] = defaultdict(set)
        for r in files:
            v = getattr(r, attr)
            k = cluster_of[r.audio_id or ""] if key == "cluster" else getattr(r, key)
            acc[k].update(() if v is None else (v,))
        return list(acc.values())

    leaks: list[LeakGroup] = []
    for gid, files in files_of_group.items():
        by_split = Counter(r.split for r in files if r.split is not None)
        if len(by_split) < 2:
            continue
        links = []
        if _spread(values_by(files, "cluster", "split")):
            links.append("declared")
        if any(len(s) > 1 for s in values_by(files, "audio_id", "split")):
            links.append("exact")
        by_cluster: dict[str, list[AudioRecord]] = defaultdict(list)
        for r in files:
            by_cluster[cluster_of[r.audio_id or ""]].append(r)
        if any(_spread(values_by(m, "audio_id", "split")) for m in by_cluster.values()):
            links.append("near")
        leaks.append(
            LeakGroup(
                gid,
                tuple(sorted(links)),
                len(files),
                len({r.audio_id for r in files}),
                {k: by_split[k] for k in sorted(by_split)},
                _examples(files, "split", qlim.max_examples),
            )
        )
    conflicts: list[LabelConflict] = []
    for cid, files in files_of_cluster.items():
        by_label = Counter(r.label for r in files if r.label is not None)
        if len(by_label) < 2:
            continue
        links = []
        if any(len(s) > 1 for s in values_by(files, "audio_id", "label")):
            links.append("exact")
        if _spread(values_by(files, "audio_id", "label")):
            links.append("near")
        conflicts.append(
            LabelConflict(
                cid,
                tuple(sorted(links)),
                len(files),
                len({r.audio_id for r in files}),
                {k: by_label[k] for k in sorted(by_label)},
                _examples(files, "label", qlim.max_examples),
            )
        )
    leaks.sort(key=lambda g: (-g.n_files, g.group_id))
    conflicts.sort(key=lambda c: (-c.n_files, c.cluster_id))

    files_of_label: dict[str | None, list[AudioRecord]] = defaultdict(list)
    for r in usable:
        files_of_label[r.label].append(r)
    order = sorted(files_of_label, key=lambda k: (k is None, k or ""))
    classes = tuple(_class_stats(k, files_of_label[k], clips) for k in order)

    reached = []
    if any(c.status == "not_checked" for c in clips.values()):
        reached.append("max_clips")
    if not complete:
        reached.append("max_pair_checks")
    if len(leaks) > qlim.max_listed or len(conflicts) > qlim.max_listed:
        reached.append("max_listed")
    settings: dict[str, Any] = {
        "ber_threshold": float(ber_threshold),
        "quality": quality,
        "quality_thresholds": asdict(qthr) if qthr is not None else None,
        "limits": asdict(qlim),
        "load_limits": llim.to_dict(),
        "created_by": f"aiaudiokit {__version__}",
    }
    return AudioQA(
        clips=tuple(sorted(clips.values(), key=lambda c: (c.relpath, c.audio_id))),
        classes=classes,
        leaks=tuple(leaks[: qlim.max_listed]),
        label_conflicts=tuple(conflicts[: qlim.max_listed]),
        index_fingerprint=index_fingerprint(index),
        index_files=len(index.records),
        index_not_usable=len(index.records) - len(usable),
        index_truncated=index.truncated,
        ber_threshold=float(ber_threshold),
        near_duplicates_complete=complete,
        pair_checks=pair_checks,
        leaks_total=len(leaks),
        label_conflicts_total=len(conflicts),
        limits_reached=tuple(reached),
        labelled=index.label_source != "none" and any(r.label for r in usable),
        split=any(r.split for r in usable),
        quality=quality,
        settings=settings,
    )
