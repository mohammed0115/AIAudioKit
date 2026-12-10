"""Signal-processing building blocks in numpy only (no SciPy): framing, energy, power
spectra, the mel filterbank and DCT, frequency weighting for loudness, and resampling.

Conventions (``docs/USER_GUIDE.md``, "Formulas"):

* samples are float32/float64 in nominal full scale [-1, 1]; levels are dBFS where a
  full-scale *square* wave reads 0 dBFS (``20 log10(rms)``), so a full-scale sine reads
  -3.01 dBFS RMS;
* frames are cut every ``hop`` samples, each ``n`` long; a clip shorter than one frame is
  zero-padded to one frame;
* a power spectrum is a one-sided power spectral density in 1/Hz:
  ``|rfft(w * x)|^2 / (sample_rate * sum(w^2))`` with a Hann window ``w``, so band sums
  times the bin width ``sample_rate / nfft`` approximate band power independently of the
  sample rate and FFT size.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "LEVEL_FLOOR_DB",
    "FloatArray",
    "db",
    "dct_matrix",
    "frame_view",
    "frames_rms",
    "k_weighting_power",
    "loudness_lufs_approx",
    "mel_filterbank",
    "next_pow2",
    "power_spectra",
    "resample",
    "vad_threshold",
]

FloatArray = npt.NDArray[np.float64]
#: Level reported for digital silence (instead of minus infinity), in dB.
LEVEL_FLOOR_DB = -120.0
_TINY = 1e-12


def db(power: npt.ArrayLike) -> FloatArray:
    """``10 log10(power)`` floored at ``LEVEL_FLOOR_DB``."""
    p = np.asarray(power, dtype=np.float64)
    out: FloatArray = 10.0 * np.log10(np.maximum(p, 10.0 ** (LEVEL_FLOOR_DB / 10.0)))
    return out


def next_pow2(n: int) -> int:
    return 1 << max(0, math.ceil(math.log2(max(1, n))))


def frame_view(x: npt.NDArray[np.floating[Any]], n: int, hop: int) -> npt.NDArray[np.floating[Any]]:
    """A read-only ``(frames, n)`` view of ``x`` (zero-padded to one frame if shorter)."""
    if x.shape[0] < n:
        x = np.concatenate([x, np.zeros(n - x.shape[0], dtype=x.dtype)])
    view = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    return view


def frames_rms(x: npt.NDArray[np.floating[Any]], n: int, hop: int) -> FloatArray:
    """Mean-square (power) of every frame, float64."""
    frames = frame_view(x, n, hop)
    out = np.empty(frames.shape[0], dtype=np.float64)
    step = 4096
    for i in range(0, frames.shape[0], step):
        block = frames[i : i + step].astype(np.float64)
        out[i : i + step] = np.mean(block * block, axis=1)
    return out


def power_spectra(
    x: npt.NDArray[np.floating[Any]],
    sample_rate: int,
    n: int,
    hop: int,
    *,
    max_hz: float | None = None,
    batch: int = 512,
) -> Iterator[tuple[FloatArray, FloatArray]]:
    """Batches of ``(frames_rms_power, psd)``: per-frame mean-square of the raw frame and the
    one-sided PSD rows (bins up to ``max_hz``), Hann window, ``nfft = next_pow2(n)``. The
    frequencies are ``rfftfreq(nfft, 1/sample_rate)`` cut at the same bin."""
    frames = frame_view(x, n, hop)
    nfft = next_pow2(n)
    window = np.hanning(n + 2)[1:-1]  # strictly positive (periodic-like) Hann
    scale = 1.0 / (sample_rate * float(np.sum(window * window)))
    bins = nfft // 2 + 1
    if max_hz is not None:
        bins = min(bins, math.floor(max_hz * nfft / sample_rate) + 1)
    for i in range(0, frames.shape[0], batch):
        block = frames[i : i + batch].astype(np.float64)
        spec = np.fft.rfft(block * window, n=nfft, axis=1)[:, :bins]
        psd = (spec.real**2 + spec.imag**2) * scale
        psd[:, 1:] *= 2.0  # one-sided (DC and Nyquist doubled too: negligible for bands)
        yield np.mean(block * block, axis=1), psd


def spectrum_freqs(sample_rate: int, n: int, max_hz: float | None = None) -> FloatArray:
    """Bin frequencies matching ``power_spectra``."""
    nfft = next_pow2(n)
    freqs: FloatArray = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    if max_hz is not None:
        freqs = freqs[: math.floor(max_hz * nfft / sample_rate) + 1]
    return freqs


def hz_to_mel(f: npt.ArrayLike) -> FloatArray:
    """HTK mel scale: ``2595 log10(1 + f / 700)``."""
    out: FloatArray = 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)
    return out


def mel_to_hz(m: npt.ArrayLike) -> FloatArray:
    out: FloatArray = 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)
    return out


def mel_filterbank(n_mels: int, fmin: float, fmax: float, freqs: FloatArray) -> FloatArray:
    """``(n_mels, len(freqs))`` triangular filters, equally spaced on the HTK mel scale
    between ``fmin`` and ``fmax``, peak 1 (no area normalisation)."""
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, freqs.shape[0]), dtype=np.float64)
    for m in range(n_mels):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - lo) / max(mid - lo, _TINY)
        down = (hi - freqs) / max(hi - mid, _TINY)
        fb[m] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


def dct_matrix(n_out: int, n_in: int) -> FloatArray:
    """Orthonormal DCT-II matrix ``(n_out, n_in)``:
    ``c_k = s_k sum_j x_j cos(pi k (2j + 1) / (2 n_in))``, ``s_0 = sqrt(1/n_in)``,
    ``s_k = sqrt(2/n_in)``."""
    k = np.arange(n_out)[:, None]
    j = np.arange(n_in)[None, :]
    out: FloatArray = np.cos(np.pi * k * (2 * j + 1) / (2 * n_in)) * math.sqrt(2.0 / n_in)
    out[0] *= 1.0 / math.sqrt(2.0)
    return out


# ---- energy VAD ---------------------------------------------------------------------------

#: Default VAD floor (dBFS), range below the loud frames (dB), and noise margin (dB).
VAD_FLOOR_DBFS = -55.0
VAD_RANGE_DB = 35.0
VAD_NOISE_MARGIN_DB = 6.0
#: The noise margin applies only when loud and quiet frames differ by at least this (dB).
VAD_MIN_SPREAD_DB = 10.0


def vad_threshold(
    level_db: FloatArray, floor_db: float = VAD_FLOOR_DBFS, range_db: float = VAD_RANGE_DB
) -> float:
    """Frame level (dB) above which a frame is *active*:
    ``max(floor_db, p95 - range_db)``, raised to ``p10 + 6 dB`` when ``p95 - p10 >= 10 dB``
    (so steady background noise in the pauses does not count as activity); ``p95`` / ``p10``
    are percentiles of the frame levels."""
    if level_db.size == 0:
        return floor_db
    p95 = float(np.percentile(level_db, 95))
    p10 = float(np.percentile(level_db, 10))
    threshold = max(floor_db, p95 - range_db)
    if p95 - p10 >= VAD_MIN_SPREAD_DB:
        threshold = max(threshold, p10 + VAD_NOISE_MARGIN_DB)
    return threshold


# ---- loudness (approximate ITU-R BS.1770) -------------------------------------------------


def _biquad_power(
    b: tuple[float, float, float], a: tuple[float, float, float], w: FloatArray
) -> FloatArray:
    z1, z2 = np.exp(-1j * w), np.exp(-2j * w)
    h = (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)
    out: FloatArray = np.abs(h) ** 2
    return out


def k_weighting_power(freqs: FloatArray, sample_rate: int) -> FloatArray:
    """``|H(f)|^2`` of the K-weighting (high shelf +4 dB at 1500 Hz, Q 1/sqrt(2); high pass
    38 Hz, Q 0.5), as two biquads from the Audio EQ Cookbook formulas evaluated at
    ``freqs``."""
    w = 2.0 * np.pi * freqs / sample_rate
    gain_a = 10.0 ** (4.0 / 40.0)
    w0 = 2.0 * math.pi * 1500.0 / sample_rate
    alpha = math.sin(w0) / (2.0 * (1.0 / math.sqrt(2.0)))
    cw, sa = math.cos(w0), 2.0 * math.sqrt(gain_a) * alpha
    shelf_b = (
        gain_a * ((gain_a + 1) + (gain_a - 1) * cw + sa),
        -2 * gain_a * ((gain_a - 1) + (gain_a + 1) * cw),
        gain_a * ((gain_a + 1) + (gain_a - 1) * cw - sa),
    )
    shelf_a = (
        (gain_a + 1) - (gain_a - 1) * cw + sa,
        2 * ((gain_a - 1) - (gain_a + 1) * cw),
        (gain_a + 1) - (gain_a - 1) * cw - sa,
    )
    w1 = 2.0 * math.pi * 38.0 / sample_rate
    alpha1 = math.sin(w1) / (2.0 * 0.5)
    c1 = math.cos(w1)
    hp_b = ((1 + c1) / 2, -(1 + c1), (1 + c1) / 2)
    hp_a = (1 + alpha1, -2 * c1, 1 - alpha1)
    return _biquad_power(shelf_b, shelf_a, w) * _biquad_power(hp_b, hp_a, w)


def loudness_lufs_approx(samples: npt.NDArray[np.floating[Any]], sample_rate: int) -> float | None:
    """Integrated loudness in LUFS, *approximately* as ITU-R BS.1770-4: K-weighting applied
    to the power spectrum of each 400 ms block (75 % overlap; rectangular block, so the
    filter acts circularly within a block), channel powers summed with weight 1 (surround
    weights not applied), absolute gate -70 LUFS, relative gate -10 LU. ``None`` for
    clips shorter than one block or entirely below the absolute gate."""
    n = round(0.4 * sample_rate)
    hop = max(1, n // 4)
    if samples.shape[0] < n:
        return None
    nfft = n
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    weight = k_weighting_power(freqs, sample_rate)
    weight[1 : (nfft + 1) // 2] *= 2.0  # one-sided spectrum: interior bins count twice
    total = None
    for ch in range(samples.shape[1]):
        frames = frame_view(samples[:, ch], n, hop)
        z = np.empty(frames.shape[0], dtype=np.float64)
        for i in range(0, frames.shape[0], 256):
            block = frames[i : i + 256].astype(np.float64)
            spec = np.fft.rfft(block, n=nfft, axis=1)
            z[i : i + 256] = ((spec.real**2 + spec.imag**2) @ weight) / (nfft * nfft)
        total = z if total is None else total + z
    assert total is not None
    block_l = -0.691 + db(total)
    gated = total[block_l > -70.0]
    if gated.size == 0:
        return None
    rel = -0.691 + float(db(np.mean(gated))) - 10.0
    final = total[(block_l > -70.0) & (block_l > rel)]
    if final.size == 0:
        return None
    return float(-0.691 + db(np.mean(final)))


# ---- resampling ----------------------------------------------------------------------------


def resample(x: npt.NDArray[np.floating[Any]], sr_in: int, sr_out: int) -> npt.NDArray[np.float32]:
    """Band-limited resampling of a 1-D signal by FFT (the spectrum is cut or zero-padded,
    as in Fourier-domain resampling); float32 out. Memory is a few times the signal size;
    used on single clips (transcription), not on whole datasets."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    n_in = x.shape[0]
    n_out = max(1, round(n_in * sr_out / sr_in))
    spec = np.fft.rfft(np.asarray(x, dtype=np.float32))
    keep = min(spec.shape[0], n_out // 2 + 1)
    out_spec = np.zeros(n_out // 2 + 1, dtype=spec.dtype)
    out_spec[:keep] = spec[:keep]
    if n_out % 2 == 0 and keep == n_out // 2 + 1 and n_out < n_in:
        out_spec[-1] = out_spec[-1].real  # Nyquist bin of the shorter signal is real
    y = np.fft.irfft(out_spec, n=n_out) * (n_out / n_in)
    return np.asarray(y, dtype=np.float32)
