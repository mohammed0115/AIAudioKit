"""Long transcription: chunk geometry, overlap, resume, cancel, and a 40-minute file.

The 40-minute file is a generated tone. The backend is fake, so the test checks chunk
count, timestamps and that one call never sees the whole file. The real model stays
behind ``AIAUDIOKIT_TRANSCRIBE_TEST``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest

from aiaudiokit.errors import AudioTooLargeError, InvalidParameterError
from aiaudiokit.longform import (
    CancelSignal,
    LongProgress,
    chunk_windows,
    merge_overlap,
    transcribe_long,
)
from aiaudiokit.transcribe import Segment, clear_model_cache, validate_transcript

from .conftest import needs_ffmpeg
from .synth import speechlike, write_wav


def _seg(start: float, end: float, text: str) -> Segment:
    return Segment(start, end, text, -0.2, 0.05, 1.1, raw_text=text)


class _Model:
    calls: ClassVar[list[dict[str, Any]]] = []
    plan: ClassVar[list[list[tuple[float, float, str]]]] = []

    def __init__(self, name: str, **kw: Any) -> None:
        _Model.calls.append({"event": "load", "name": name, **kw})

    def transcribe(self, samples: Any, **kw: Any) -> tuple[Any, Any]:
        _Model.calls.append({"event": "run", "n": int(samples.shape[0]), **kw})
        rows = _Model.plan.pop(0) if _Model.plan else [(0.0, 0.5, f"span-{len(_Model.calls)}")]
        seg = types.SimpleNamespace
        segs = [
            seg(
                start=start,
                end=end,
                text=text,
                avg_logprob=-0.2,
                no_speech_prob=0.05,
                compression_ratio=1.1,
            )
            for start, end, text in rows
        ]
        return iter(segs), types.SimpleNamespace(language="ar", language_probability=0.8)


class _Pipe:
    def __init__(self, model: _Model | None = None, **kw: Any) -> None:
        self.model = model if model is not None else _Model("unused")

    def transcribe(self, samples: Any, **kw: Any) -> tuple[Any, Any]:
        assert self.model is not None
        return self.model.transcribe(samples, batched=True, **kw)


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> type[_Model]:
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = _Model  # type: ignore[attr-defined]
    mod.BatchedInferencePipeline = _Pipe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    _Model.calls = []
    _Model.plan = []
    clear_model_cache()
    yield _Model
    clear_model_cache()


def _runs() -> list[dict[str, Any]]:
    return [item for item in _Model.calls if item.get("event") == "run"]


def _wav(path: Path, seconds: float) -> Path:
    return write_wav(path, speechlike(seconds, seed=3), 16000)


def test_windows_fold_a_short_tail() -> None:
    assert chunk_windows(0) == ()
    assert chunk_windows(10, chunk_s=8, overlap_s=1) == ((0.0, 10.0),)
    assert chunk_windows(2400, chunk_s=1200, overlap_s=2) == ((0.0, 1200.0), (1198.0, 2400.0))
    with pytest.raises(InvalidParameterError):
        chunk_windows(10, chunk_s=4, overlap_s=4)


def test_overlap_drops_a_repeat_and_keeps_new_words() -> None:
    windows = ((0.0, 3.0), (2.0, 5.0))
    groups = [
        [_seg(2.1, 2.9, "نفس الكلام")],
        [_seg(2.1, 2.9, "نفس الكلام"), _seg(3.4, 4.2, "كلام جديد")],
    ]
    merged = merge_overlap(groups, windows, 1.0)
    assert [item.text for item in merged] == ["نفس الكلام", "كلام جديد"]
    folded = merge_overlap(
        [[_seg(2.1, 2.9, "مدرسة")], [_seg(2.1, 2.9, "مدرسه")]],
        windows,
        1.0,
    )
    assert [item.text for item in folded] == ["مدرسة"]


@needs_ffmpeg
def test_timestamps_resume_cancel_and_presets(fake_backend: type[_Model], tmp_path: Path) -> None:
    path = _wav(tmp_path / "note.wav", 6.0)
    out = tmp_path / "out"
    seen: list[LongProgress] = []
    result = transcribe_long(
        str(path),
        chunk_s=3,
        overlap_s=1,
        output_dir=str(out),
        speed="accurate",
        progress=seen.append,
        postprocess=lambda text: text + "!",
    )
    windows = chunk_windows(result.duration_s, 3, 1)
    assert result.chunks == len(windows) == 3
    assert [item.start for item in result.transcript.segments] == [w[0] for w in windows]
    assert result.transcript.segments[0].text.endswith("!")
    assert not result.transcript.segments[0].raw_text.endswith("!")
    assert result.resumed_chunks == 0
    assert [item.finished for item in seen] == [1, 2, 3]
    load, run = fake_backend.calls[0], _runs()[0]
    assert load["cpu_threads"] == (os.cpu_count() or 1)
    assert run["beam_size"] == 5
    assert run["vad_filter"] is False
    assert "batched" not in run
    assert validate_transcript(result.to_dict()) == []
    before = len(_runs())
    again = transcribe_long(
        str(path),
        chunk_s=3,
        overlap_s=1,
        output_dir=str(out),
        speed="accurate",
        postprocess=lambda text: text + "?",
    )
    assert len(_runs()) == before
    assert again.resumed_chunks == 3
    assert again.transcript.segments[0].text.endswith("!")
    assert "transcribe.resumed" in again.to_dict()["caveat_codes"]
    with pytest.raises(InvalidParameterError):
        transcribe_long(str(path), chunk_s=3, overlap_s=1, output_dir=str(out), speed="balanced")
    stop = CancelSignal()
    stop.cancel()
    held = tmp_path / "held"
    stopped = transcribe_long(
        str(path), chunk_s=3, overlap_s=1, output_dir=str(held), cancel=stop, speed="accurate"
    )
    assert stopped.cancelled is True
    assert stopped.transcript.text == ""
    assert (held / "manifest.json").is_file() is False
    signal = CancelSignal()

    def _stop(progress: LongProgress) -> None:
        if progress.finished >= 1:
            signal.cancel()

    partial = transcribe_long(
        str(path),
        chunk_s=3,
        overlap_s=1,
        output_dir=str(tmp_path / "partial"),
        cancel=signal,
        progress=_stop,
        speed="balanced",
    )
    assert partial.cancelled is True
    assert partial.transcript.segments
    assert _runs()[-1]["beam_size"] == 1
    assert _runs()[-1]["vad_filter"] is True
    fast = transcribe_long(
        str(path), chunk_s=3, overlap_s=1, output_dir=str(tmp_path / "fast"), speed="fast"
    )
    assert fast.chunks == 3
    assert _runs()[-1]["batched"] is True
    assert _runs()[-1]["without_timestamps"] is False
    assert _runs()[-1]["beam_size"] == 1
    with pytest.raises(AudioTooLargeError):
        transcribe_long(str(path), max_duration_s=1)
    gone = transcribe_long(str(path), chunk_s=3, overlap_s=1, speed="accurate")
    assert not Path(gone.output_dir).exists()


@needs_ffmpeg
def test_forty_minutes_is_chunked_without_loading_the_file(
    fake_backend: type[_Model], tmp_path: Path
) -> None:
    """A generated 40-minute tone. Peak samples handed to the model are one chunk."""
    path = tmp_path / "tone.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=16000:duration=2400",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    result = transcribe_long(
        str(path), output_dir=str(tmp_path / "chunks"), speed="accurate", model="small"
    )
    windows = chunk_windows(result.duration_s)
    assert abs(result.duration_s - 2400) < 1
    assert result.chunks == len(windows) == 2
    assert [item.start for item in result.transcript.segments] == [w[0] for w in windows]
    sizes = [item["n"] for item in _runs()]
    assert len(sizes) == 2
    assert max(sizes) < 1600 * 16000
    assert max(sizes) > 1000 * 16000
    assert sum(sizes) < int(result.duration_s * 16000) + 5 * 16000


@pytest.mark.transcribe
@pytest.mark.skipif(
    os.environ.get("AIAUDIOKIT_TRANSCRIBE_TEST") != "1", reason="set AIAUDIOKIT_TRANSCRIBE_TEST=1"
)
@needs_ffmpeg
def test_real_small_model_on_a_long_tone(tmp_path: Path) -> None:
    """Opt-in. Checks that a cached ``small`` model accepts one long file and stays bounded."""
    from aiaudiokit import transcribe as tr

    if not tr.transcription_available():
        pytest.skip("the transcribe extra is not installed")
    model = os.environ.get("AIAUDIOKIT_TRANSCRIBE_MODEL", "small")
    if not tr.model_cached(model):
        pytest.skip(f"model {model!r} is not in the local cache")
    path = tmp_path / "tone.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=16000:duration=2400",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    import resource

    warm = tmp_path / "warm.wav"
    write_wav(warm, speechlike(1.0, 16000, seed=1), 16000)
    tr.transcribe(str(warm), model=model, beam_size=1, language="en")
    baseline_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = transcribe_long(
        str(path), model=model, speed="fast", output_dir=str(tmp_path / "real"), language="en"
    )
    assert result.chunks == 2
    if result.transcript.segments:
        assert max(segment.end for segment in result.transcript.segments) <= result.duration_s + 1
    assert validate_transcript(result.transcript.to_dict()) == []
    growth_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - baseline_kb
    # Target is the model plus about 300 MB. 400 MB leaves a little for the allocator.
    assert growth_kb < 400 * 1024
    shutil.rmtree(tmp_path / "real", ignore_errors=True)
