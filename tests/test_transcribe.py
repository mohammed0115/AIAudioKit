"""Optional transcription: missing extra, no silent downloads, caveats, and (opt-in) one
real run on a synthetic signal to check the plumbing (not the accuracy)."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from aiaudiokit import AudioClip, InvalidParameterError
from aiaudiokit import transcribe as tr
from aiaudiokit.errors import MissingDependencyError, ModelNotAvailableError, TranscriptionError

from .synth import speechlike


@pytest.fixture(autouse=True)
def _fresh_cache() -> Any:
    tr.clear_model_cache()
    yield
    tr.clear_model_cache()


def clip() -> AudioClip:
    return AudioClip.from_array(speechlike(2.0, 16000, seed=1), 16000)


class FakeModel:
    """Stands in for the backend's model class; records how it was called."""

    calls: ClassVar[list[dict[str, Any]]] = []
    fail_load = False
    fail_run = False

    def __init__(self, name: str, **kw: Any) -> None:
        if FakeModel.fail_load:
            raise OSError("not cached")
        FakeModel.calls.append({"name": name, **kw})

    def transcribe(self, samples: np.ndarray, **kw: Any) -> tuple[Any, Any]:
        if FakeModel.fail_run:
            raise RuntimeError("boom")
        FakeModel.calls.append({"samples": samples, **kw})
        seg = types.SimpleNamespace
        segs = [
            seg(
                start=0.0,
                end=1.0,
                text=" مرحبا ",
                avg_logprob=-0.3,
                no_speech_prob=0.1,
                compression_ratio=1.2,
            ),
            seg(
                start=1.0,
                end=2.0,
                text="بكم",
                avg_logprob=-1.5,
                no_speech_prob=0.7,
                compression_ratio=3.0,
            ),
        ]
        return iter(segs), types.SimpleNamespace(language="ar", language_probability=0.9)


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> type[FakeModel]:
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    FakeModel.calls = []
    FakeModel.fail_load = False
    FakeModel.fail_run = False
    return FakeModel


def test_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import raises ImportError
    with pytest.raises(MissingDependencyError, match=r"aiaudiokit\[transcribe\]") as e:
        tr.transcribe(clip())
    assert e.value.code == "dependency.missing"
    assert isinstance(e.value, ImportError)


def test_no_download_by_default(fake_backend: type[FakeModel]) -> None:
    fake_backend.fail_load = True
    with pytest.raises(ModelNotAvailableError) as e:
        tr.transcribe(clip())
    assert e.value.code == "model.not_available"
    with pytest.raises(TranscriptionError):
        tr.transcribe(clip(), allow_download=True)


def test_plumbing_and_caveats(fake_backend: type[FakeModel]) -> None:
    x = AudioClip.from_array(speechlike(2.0, 48000, seed=1), 48000)
    t = tr.transcribe(x)
    load, run = fake_backend.calls
    assert load["local_files_only"] is True
    assert load["compute_type"] == "int8"
    assert run["samples"].dtype == np.float32
    assert run["samples"].shape == (32000,)  # resampled to 16 kHz mono
    assert run["language"] == "ar"
    assert run["condition_on_previous_text"] is False
    assert t.text == "مرحبا بكم"
    codes = t.caveat_codes()
    for code in ("transcribe.unverified", "transcribe.dialect", "transcribe.low_confidence"):
        assert code in codes
    d = t.to_dict()
    assert tr.validate_transcript(d) == []
    assert d["segments"][1]["repetitive"] is True
    tr.transcribe(x)  # the loaded model is reused
    assert sum("name" in c for c in fake_backend.calls) == 1


def test_backend_failure_and_parameters(fake_backend: type[FakeModel]) -> None:
    fake_backend.fail_run = True
    with pytest.raises(TranscriptionError):
        tr.transcribe(clip())
    with pytest.raises(InvalidParameterError):
        tr.transcribe(clip(), beam_size=0)
    with pytest.raises(InvalidParameterError):
        tr.transcribe(clip(), language="a")
    with pytest.raises(InvalidParameterError):
        tr.transcribe(clip(), speed="slow")


def test_postprocess_keeps_the_model_text(fake_backend: type[FakeModel]) -> None:
    t = tr.transcribe(clip(), postprocess=lambda text: text + "!")
    assert t.segments[0].raw_text == "مرحبا"
    assert t.segments[0].text == "مرحبا!"
    assert t.raw_text == "مرحبا بكم"
    assert t.text == "مرحبا! بكم!"
    assert tr.validate_transcript(t.to_dict()) == []
    with pytest.raises(InvalidParameterError):
        tr.transcribe(clip(), postprocess=lambda text: None)  # type: ignore[arg-type, return-value]


def test_batch_size_stays_inside_the_activation_budget() -> None:
    """``fast`` sizes its batch from free RAM, with 300 MB for activations."""
    mebibyte = 1024 * 1024
    reserve = (1024 + 300) * mebibyte
    assert tr._batch_size(0) == 1
    assert tr._batch_size(reserve) == 1
    assert tr._batch_size(reserve + 64 * mebibyte) == 1
    assert tr._batch_size(reserve + 200 * mebibyte) == 3
    assert tr._batch_size(8 * 1024 * mebibyte) == 4


@pytest.mark.transcribe
@pytest.mark.skipif(
    os.environ.get("AIAUDIOKIT_TRANSCRIBE_TEST") != "1", reason="set AIAUDIOKIT_TRANSCRIBE_TEST=1"
)
def test_real_backend_on_synthetic_signal(tmp_path: Path) -> None:
    """Opt-in: runs the real backend with a cached model on a synthetic signal. It checks
    that audio goes in and a valid Transcript comes out, not what the text says."""
    if not tr.transcription_available():
        pytest.skip("the transcribe extra is not installed")
    model = os.environ.get("AIAUDIOKIT_TRANSCRIBE_MODEL", "small")
    if not tr.model_cached(model):
        pytest.skip(f"model {model!r} is not in the local cache")
    t = tr.transcribe(clip(), model=model, beam_size=1)
    assert tr.validate_transcript(t.to_dict()) == []
    assert "transcribe.unverified" in t.caveat_codes()
