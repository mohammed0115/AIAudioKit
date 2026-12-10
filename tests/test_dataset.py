"""Dataset index and QA: layouts, manifests, safety, near-duplicates, leakage, conflicts."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from aiaudiokit import AudioClip, InvalidParameterError, LoadLimits
from aiaudiokit.dataset import (
    AudioIndex,
    AudioQA,
    IndexLimits,
    QALimits,
    check_audio,
    fingerprint,
    fingerprint_distance,
    index_audio,
    validate_index,
    validate_qa,
)

from .conftest import needs_ffmpeg
from .synth import encode, sine, speechlike, write_wav


def make_tree(root: Path, layout: dict[str, int], seconds: float = 2.0) -> None:
    """``{"train/a": 3, ...}``: that many distinct speech-like WAV clips per folder."""
    seed = 100
    for folder, n in layout.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            seed += 1
            write_wav(root / folder / f"c{i}.wav", speechlike(seconds, seed=seed), 16000)


# ---- index --------------------------------------------------------------------------------


def test_split_class_layout(tmp_path: Path) -> None:
    make_tree(tmp_path, {"train/a": 2, "train/b": 2, "test/a": 1, "test/b": 1})
    idx = index_audio(tmp_path)
    assert idx.layout == "split_class_folders"
    assert idx.counts_by_label() == {"a": 3, "b": 3}
    assert idx.counts_by_split() == {"test": 2, "train": 4}
    r = idx.records[0]
    assert (r.format, r.codec, r.sample_rate, r.channels, r.probe) == (
        "wav",
        "pcm_s16le",
        16000,
        1,
        "header",
    )
    assert r.duration_s == pytest.approx(2.0)
    assert r.audio_id is not None
    assert len(r.audio_id) == 64
    assert validate_index(idx.to_dict()) == []
    assert AudioIndex.from_dict(json.loads(idx.to_json())) == idx
    assert idx.guidance().summary.startswith("6 audio file(s)")


def test_flat_and_class_layouts(tmp_path: Path) -> None:
    make_tree(tmp_path / "flat", {".": 2})
    assert index_audio(tmp_path / "flat").layout == "flat"
    make_tree(tmp_path / "cls", {"x": 1, "y": 1})
    idx = index_audio(tmp_path / "cls")
    assert idx.layout == "class_folders"
    assert idx.label_source == "folders"
    assert index_audio(tmp_path / "cls", labels="none").layout == "flat"


def test_manifest_csv_and_jsonl(tmp_path: Path) -> None:
    make_tree(tmp_path, {"clips": 3})
    (tmp_path / "m.csv").write_text(
        "path,label,split,group\n"
        "clips/c0.wav,yes,training,s1\n"
        "clips/c1.wav,no,odd,s1\n"
        "clips/c1.wav,no,test,\n"
        "../outside.wav,no,test,\n"
        "clips/missing.wav,no,test,\n",
        encoding="utf-8",
    )
    idx = index_audio(tmp_path, manifest=tmp_path / "m.csv")
    assert idx.layout == "manifest"
    assert [r.split for r in idx.records] == ["train", "odd"]
    assert [r.group for r in idx.records] == ["s1", "s1"]
    codes = idx.counts_by_problem()
    for code in (
        "manifest.duplicate_path",
        "manifest.outside_root",
        "manifest.missing_file",
        "manifest.unknown_split",
        "manifest.unlisted_file",
    ):
        assert codes.get(code) == 1, code
    (tmp_path / "m.jsonl").write_text(json.dumps({"path": "clips/c2.wav", "label": "x"}) + "\n")
    assert index_audio(tmp_path, manifest=tmp_path / "m.jsonl").counts_by_label() == {"x": 1}
    with pytest.raises(InvalidParameterError):
        index_audio(tmp_path, manifest=tmp_path / "m.txt")


def test_problem_files_and_extension_mismatch(tmp_path: Path) -> None:
    make_tree(tmp_path, {"a": 1})
    (tmp_path / "a" / "empty.wav").write_bytes(b"")
    (tmp_path / "a" / "text.mp3").write_bytes(b"hello, not audio at all")
    (tmp_path / "a" / "bad.wav").write_bytes(b"RIFF\x10\0\0\0WAVEjunk")
    shutil.copy(tmp_path / "a" / "c0.wav", tmp_path / "a" / "renamed.flac")
    (tmp_path / "a" / ".hidden.wav").write_bytes(b"x")
    (tmp_path / "a" / "notes.txt").write_text("x")
    idx = index_audio(tmp_path)
    by = {r.relpath: r.status for r in idx.records}
    assert by == {
        "a/bad.wav": "bad_header",
        "a/c0.wav": "ok",
        "a/empty.wav": "empty",
        "a/renamed.flac": "ok",
        "a/text.mp3": "unrecognised",
    }
    assert idx.counts_by_problem()["file.extension_mismatch"] == 1
    assert idx.walk.hidden_skipped == 1
    assert idx.walk.other_files == 1
    caveat_codes = [c.code for c in idx.caveats()]
    assert "dataset.problem_files" in caveat_codes
    assert "dataset.duplicate_files" in caveat_codes


def test_too_large_and_limits(tmp_path: Path) -> None:
    make_tree(tmp_path, {"a": 3})
    idx = index_audio(tmp_path, load_limits=LoadLimits(max_duration_s=1.0))
    assert {r.status for r in idx.records} == {"too_large"}
    trunc = index_audio(tmp_path, limits=IndexLimits(max_files=2))
    assert trunc.truncated
    assert "dataset.truncated" in [c.code for c in trunc.caveats()]
    with pytest.raises(InvalidParameterError):
        IndexLimits(max_files=0)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlinks_are_not_followed_by_default(tmp_path: Path) -> None:
    root = tmp_path / "root"
    make_tree(root, {"a": 1})
    outside = tmp_path / "outside"
    make_tree(outside, {".": 1})
    os.symlink(outside, root / "link")
    idx = index_audio(root)
    assert [r.relpath for r in idx.records] == ["a/c0.wav"]
    assert idx.counts_by_problem() == {"walk.symlink_skipped": 1}
    followed = index_audio(root, follow_symlinks=True)
    assert followed.counts_by_problem() == {"walk.symlink_outside_root": 1}


def test_index_is_deterministic(tmp_path: Path) -> None:
    make_tree(tmp_path, {"a": 2, "b": 2})
    a, b = index_audio(tmp_path), index_audio(tmp_path)
    assert a.to_json() == b.to_json()
    a.to_jsonl(tmp_path / "i.jsonl")
    assert AudioIndex.from_jsonl(tmp_path / "i.jsonl") == a
    a.to_csv(tmp_path / "i.csv")
    assert (tmp_path / "i.csv").read_text(encoding="utf-8").startswith("audio_id,relpath,label")
    assert str(tmp_path) not in a.to_json()


# ---- fingerprint --------------------------------------------------------------------------


def test_fingerprint_low_detail_cases() -> None:
    assert fingerprint(AudioClip.from_array(np.zeros(32000), 16000)).low_detail
    assert fingerprint(AudioClip.from_array(speechlike(0.3, seed=1), 16000)).low_detail
    assert fingerprint(AudioClip.from_array(sine(300, 2.0), 4000)).low_detail  # below 6.4 kHz


def test_fingerprint_gain_invariance_and_separation() -> None:
    x = speechlike(6.0, seed=11)
    a = fingerprint(AudioClip.from_array(x, 16000))
    assert fingerprint_distance(a, fingerprint(AudioClip.from_array(x * 0.2, 16000))) < 0.05
    other = fingerprint(AudioClip.from_array(speechlike(6.0, seed=12), 16000))
    assert fingerprint_distance(a, other) > 0.4
    np.testing.assert_array_equal(a.bits, fingerprint(AudioClip.from_array(x, 16000)).bits)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("suffix", "args"),
    [
        (".ogg", ("-c:a", "libopus", "-b:a", "16k")),
        (".mp3", ("-c:a", "libmp3lame", "-b:a", "48k")),
        (".m4a", ("-c:a", "aac", "-b:a", "32k")),
        ("_8k.wav", ("-ar", "8000")),
        ("_44k.flac", ("-ar", "44100")),
        ("_quiet.wav", ("-af", "volume=-12dB")),
    ],
)
def test_reencoded_copies_stay_close(tmp_path: Path, suffix: str, args: tuple[str, ...]) -> None:
    src = write_wav(tmp_path / "a.wav", speechlike(6.0, seed=21), 16000)
    from aiaudiokit import load_audio

    a = fingerprint(load_audio(src))
    b = fingerprint(load_audio(encode(src, tmp_path / f"copy{suffix}", *args)))
    assert fingerprint_distance(a, b) < 0.2


# ---- QA -----------------------------------------------------------------------------------


@needs_ffmpeg
def test_qa_near_duplicates_leaks_and_conflicts(tmp_path: Path) -> None:
    make_tree(tmp_path, {"train/a": 3, "train/b": 3, "test/a": 2, "test/b": 2})
    # a re-encoded, quieter copy of a training clip, in the test split (near-duplicate leak)
    encode(
        tmp_path / "train/a/c0.wav",
        tmp_path / "test/a/copy.ogg",
        "-c:a",
        "libopus",
        "-af",
        "volume=-6dB",
    )
    # a byte-identical copy with another label (exact conflict, same split)
    shutil.copy(tmp_path / "train/b/c0.wav", tmp_path / "train/a/dup.wav")
    idx = index_audio(tmp_path)
    qa = check_audio(idx, tmp_path)
    assert qa.counts_by_status() == {"ok": 11}
    clusters = qa.clusters()
    assert len(clusters) == 1
    (members,) = clusters.values()
    rel = {c.audio_id: c.relpath for c in qa.clips}
    assert sorted(rel[m] for m in members) == ["test/a/copy.ogg", "train/a/c0.wav"]
    assert qa.leaks_total == 1
    assert qa.leaks[0].links == ("near",)
    assert qa.label_conflicts_total == 1
    assert qa.label_conflicts[0].links == ("exact",)
    codes = [c.code for c in qa.caveats()]
    for code in ("qa.exact_duplicates", "qa.near_duplicates", "qa.leak", "qa.label_conflict"):
        assert code in codes
    assert all(c.group_id == min(members) for c in qa.clips if c.audio_id in members)
    assert validate_qa(qa.to_dict()) == []
    assert AudioQA.from_dict(json.loads(qa.to_json())) == qa


def test_qa_different_signals_not_joined_and_deterministic(tmp_path: Path) -> None:
    make_tree(tmp_path, {"a": 4, "b": 4})
    idx = index_audio(tmp_path)
    q1, q2 = check_audio(idx, tmp_path), check_audio(idx, tmp_path)
    assert q1.clusters() == {}
    assert q1.to_json() == q2.to_json()
    assert q1.classes[0].duration["median"] == pytest.approx(2.0)
    assert q1.classes[0].sample_rates == {"16000": 4}


def test_qa_declared_groups_changed_files_and_limits(tmp_path: Path) -> None:
    make_tree(tmp_path, {"clips": 3})
    (tmp_path / "m.csv").write_text(
        "path,label,split,group\nclips/c0.wav,a,train,spk\nclips/c1.wav,a,test,spk\nclips/c2.wav,b,test,\n"
    )
    idx = index_audio(tmp_path, manifest=tmp_path / "m.csv")
    qa = check_audio(idx, tmp_path, quality=False)
    assert qa.leaks_total == 1
    assert qa.leaks[0].links == ("declared",)
    assert all(c.quality_verdict is None for c in qa.clips)
    write_wav(tmp_path / "clips/c2.wav", speechlike(2.0, seed=999), 16000)  # changed after indexing
    qa2 = check_audio(idx, tmp_path, limits=QALimits(max_clips=2))
    assert qa2.counts_by_status() == {"not_checked": 1, "ok": 2}
    assert "max_clips" in qa2.limits_reached
    qa3 = check_audio(idx, tmp_path)
    assert qa3.counts_by_status() == {"changed": 1, "ok": 2}
    with pytest.raises(InvalidParameterError):
        check_audio(idx, tmp_path, ber_threshold=0.9)


def test_qa_shortcut_caveats(tmp_path: Path) -> None:
    for i in range(3):
        (tmp_path / "long").mkdir(exist_ok=True)
        (tmp_path / "short").mkdir(exist_ok=True)
        write_wav(tmp_path / "long" / f"{i}.wav", speechlike(6.0, seed=40 + i), 16000)
        write_wav(tmp_path / "short" / f"{i}.wav", speechlike(2.0, 8000, seed=50 + i), 8000)
    qa = check_audio(index_audio(tmp_path), tmp_path)
    codes = {c.code for c in qa.caveats()}
    assert {"qa.duration_differs", "qa.sample_rate_differs", "qa.quality_differs"} <= codes


def test_qa_decoder_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flac = tmp_path / "a.flac"
    flac.write_bytes(
        b"fLaC"
        + bytes([0x80, 0, 0, 34])
        + b"\0" * 10
        + bytes([0x03, 0xE8, 0x00, 0x00])
        + b"\0" * 20
    )
    monkeypatch.setenv("AIAUDIOKIT_FFMPEG", str(tmp_path / "none"))
    monkeypatch.setenv("AIAUDIOKIT_FFPROBE", str(tmp_path / "none"))
    idx = index_audio(tmp_path)
    qa = check_audio(idx, tmp_path)
    assert qa.counts_by_status() == {"decoder_missing": 1}
    assert "qa.decoder_missing" in [c.code for c in qa.caveats()]
