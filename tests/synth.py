"""Synthetic test signals (generated, never recorded) and file writers.

Nothing here is a recording of a person: "speech-like" clips are sums of harmonics with
random pitch and loudness envelopes, separated by pauses, from a seeded generator.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt

F = npt.NDArray[np.float64]


def sine(freq: float, seconds: float, sr: int = 16000, amp: float = 0.5) -> F:
    t = np.arange(round(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def chirp(f0: float, f1: float, seconds: float, sr: int = 16000, amp: float = 0.5) -> F:
    t = np.arange(round(seconds * sr)) / sr
    k = (f1 - f0) / seconds
    return amp * np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t))


def noise(seconds: float, sr: int = 16000, amp: float = 0.1, seed: int = 0) -> F:
    return amp * np.random.default_rng(seed).standard_normal(round(seconds * sr))


def speechlike(
    seconds: float,
    sr: int = 16000,
    *,
    seed: int = 0,
    f0: tuple[float, float] = (100.0, 250.0),
    level: float = 0.3,
    pause: tuple[float, float] = (0.05, 0.3),
    fricatives: float = 0.0,
    noise_amp: float = 0.0,
) -> F:
    """Voiced 'syllables' (harmonics of a random f0 under a Hann envelope) and optional
    noise bursts, separated by pauses; ``noise_amp`` adds steady white noise."""
    rng = np.random.default_rng(seed)
    n = round(seconds * sr)
    out = np.zeros(n)
    pos = int(0.1 * sr)
    while pos < n:
        dur = int(rng.uniform(0.08, 0.25) * sr)
        end = min(n, pos + dur)
        t = np.arange(end - pos) / sr
        env = np.hanning(end - pos + 2)[1:-1] * rng.uniform(0.4, 1.0)
        if rng.random() < fricatives:
            seg = np.diff(rng.standard_normal(end - pos + 1)) * 0.5
        else:
            base = rng.uniform(*f0)
            glide = rng.uniform(-0.3, 0.3)
            phase = 2 * np.pi * base * (t + 0.5 * glide * t * t / max(t[-1], 1e-3))
            seg = np.zeros(end - pos)
            for k in range(1, 16):
                if base * k > min(3800.0, sr / 2 - 100):
                    break
                seg += rng.uniform(0.2, 1.0) / k * np.sin(k * phase + rng.uniform(0, 6.28))
        out[pos:end] = seg / (np.max(np.abs(seg)) + 1e-9) * env
        pos = end + int(rng.uniform(*pause) * sr)
    out *= level
    if noise_amp:
        out += noise_amp * rng.standard_normal(n)
    return out


def write_wav(
    path: Path, x: npt.ArrayLike, sr: int, *, bits: int = 16, extra_chunks: bytes = b""
) -> Path:
    """A RIFF/WAVE file: PCM 8/16/24/32 or float (bits=-32/-64); 1-D or (frames, channels)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    ch = a.shape[1]
    if bits < 0:
        tag, width = 3, -bits // 8
        data = a.astype("<f4" if bits == -32 else "<f8").tobytes()
    else:
        tag, width = 1, bits // 8
        c = np.clip(a, -1.0, 1.0 - 1.0 / (1 << (bits - 1)))
        if bits == 8:
            data = (np.round(c * 128) + 128).astype(np.uint8).tobytes()
        elif bits == 16:
            data = np.round(c * 32768).astype("<i2").tobytes()
        elif bits == 24:
            v = np.round(c * (1 << 23)).astype("<i4").reshape(-1)
            data = b"".join(int(s & 0xFFFFFF).to_bytes(3, "little") for s in v)
        else:
            data = np.round(c * 2147483648.0).astype("<i4").tobytes()
    fmt = struct.pack("<HHIIHH", tag, ch, sr, sr * ch * width, ch * width, abs(bits))
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + extra_chunks
    body += b"data" + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def encode(src: Path, dst: Path, *args: str) -> Path:
    """Encode ``src`` with ffmpeg into ``dst`` (format from the suffix); extra ``args``
    go before the output (codec, bitrate, sample rate, gain)."""
    done = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            *args,
            str(dst),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        err = done.stderr.lower()
        if "unknown encoder" in err or "encoder not found" in err:
            import pytest

            pytest.skip(
                "this ffmpeg build lacks an encoder: "
                + " | ".join(done.stderr.strip().splitlines()[-2:])
            )
        raise RuntimeError(f"ffmpeg failed: {done.stderr.strip()[-500:]}")
    return dst
