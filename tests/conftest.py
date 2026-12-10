"""Shared fixtures. Every signal is generated here or in ``synth``; no recordings."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from .synth import speechlike, write_wav

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
needs_ffprobe = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not on PATH")


@pytest.fixture
def speech_wav(tmp_path: Path) -> Path:
    """Four seconds of speech-like synthetic audio, 16 kHz mono 16-bit."""
    return write_wav(tmp_path / "speech.wav", speechlike(4.0, 16000, seed=7), 16000)
