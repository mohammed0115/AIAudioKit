"""Classical audio features of one clip, as named numbers (``feat.<family>.<name>``).

All families work on the mono mix at the clip's own sample rate, in 25 ms Hann frames every
10 ms, over the band 0 Hz to ``min(4000 Hz, Nyquist)`` (``ANALYSIS_MAX_HZ``) so clips
recorded at 8, 16, 44.1 or 48 kHz give comparable numbers (A-007). Statistics are taken over
*active* frames (the energy VAD of ``aiaudiokit.dsp.vad_threshold``, as in the quality
checks), so leading and trailing silence do not dilute them; a clip
with fewer than 3 active frames uses every frame.

* ``mfcc``: 40 triangular HTK-mel filters on the PSD, ``log(band power + 1e-10)``,
  orthonormal DCT-II, coefficients 0-12; mean and standard deviation of each.
* ``spectral``: per frame, with ``P`` the PSD and ``f`` the bin frequencies in the band:
  centroid ``sum(f P) / sum(P)``; bandwidth ``sqrt(sum((f - centroid)^2 P) / sum(P))``;
  rolloff, the lowest ``f`` below which 85 % of ``sum(P)`` lies; flatness
  ``exp(mean(log P)) / mean(P)`` (0 tonal - 1 noise-like). Mean and standard deviation;
  frequencies in Hz.
* ``zcr``: zero crossings per second of each frame (full band, as decoded: it grows with
  the recording bandwidth); mean and standard deviation.
* ``rms``: frame level in dBFS over *all* frames (floor -120): mean, standard deviation,
  maximum.
* ``duration`` (opt-in): clip length and active length in seconds. Off by default: when
  durations differ by label for reasons other than the content, a model learns them.

What it does not do: learned embeddings (a separate, future extra), speaker features.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .dsp import (
    FloatArray,
    db,
    dct_matrix,
    frame_view,
    mel_filterbank,
    power_spectra,
    spectrum_freqs,
    vad_threshold,
)
from .errors import InvalidParameterError
from .io.loader import AudioClip

__all__ = [
    "ANALYSIS_MAX_HZ",
    "DEFAULT_FAMILIES",
    "FEATURE_FAMILIES",
    "FeatureFamily",
    "check_families",
    "extract_features",
    "feature_names",
    "feature_vector",
]

#: Upper edge of the analysis band in Hz (the clip's Nyquist frequency when lower).
ANALYSIS_MAX_HZ = 4000.0
N_MELS = 40
N_MFCC = 13
FRAME_S = 0.025
HOP_S = 0.010
ROLLOFF = 0.85
_MIN_ACTIVE = 3


@dataclass(frozen=True)
class FeatureFamily:
    """One family: its column names, what it describes and how its values are scaled."""

    name: str
    columns: tuple[str, ...]
    description: str
    normalisation: str


def _cols(family: str, names: Iterable[str]) -> tuple[str, ...]:
    return tuple(f"feat.{family}.{n}" for n in names)


FEATURE_FAMILIES: dict[str, FeatureFamily] = {
    f.name: f
    for f in (
        FeatureFamily(
            "mfcc",
            _cols(
                "mfcc",
                [f"mean_{k:02d}" for k in range(N_MFCC)] + [f"std_{k:02d}" for k in range(N_MFCC)],
            ),
            "MFCC 0-12 (40 HTK-mel bands, 0-4 kHz, 25 ms / 10 ms): mean and standard deviation "
            "over active frames",
            "natural-log band power (PSD in 1/Hz) through an orthonormal DCT-II; unscaled",
        ),
        FeatureFamily(
            "spectral",
            _cols(
                "spectral",
                [
                    f"{k}_{s}"
                    for k in ("centroid", "bandwidth", "rolloff", "flatness")
                    for s in ("mean", "std")
                ],
            ),
            "spectral centroid, bandwidth, 85 % rolloff (Hz) and flatness (0-1) over 0-4 kHz: "
            "mean and standard deviation over active frames",
            "Hz for centroid, bandwidth and rolloff; flatness 0-1",
        ),
        FeatureFamily(
            "zcr",
            _cols("zcr", ("mean", "std")),
            "zero crossings per second (full band, as decoded): mean and standard deviation "
            "over active frames",
            "crossings per second",
        ),
        FeatureFamily(
            "rms",
            _cols("rms", ("mean_db", "std_db", "max_db")),
            "frame level over all frames: mean, standard deviation and maximum",
            "dBFS (20 log10 rms), floor -120",
        ),
        FeatureFamily(
            "duration",
            _cols("duration", ("seconds", "active_seconds")),
            "clip length and active (non-silent) length",
            "seconds",
        ),
    )
}
#: Families computed when none are named (``duration`` is opt-in).
DEFAULT_FAMILIES: tuple[str, ...] = ("mfcc", "spectral", "zcr", "rms")


def check_families(families: Iterable[str]) -> tuple[str, ...]:
    """The families in ``FEATURE_FAMILIES`` order; ``InvalidParameterError`` for unknown or
    a plain string."""
    if isinstance(families, str):
        raise InvalidParameterError("families must be a list of names, not one string")
    wanted = list(families)
    unknown = sorted(set(wanted) - set(FEATURE_FAMILIES))
    if unknown:
        raise InvalidParameterError(
            f"unknown feature families {unknown}; known: {list(FEATURE_FAMILIES)}"
        )
    return tuple(f for f in FEATURE_FAMILIES if f in wanted)


def feature_names(families: Iterable[str] = DEFAULT_FAMILIES) -> tuple[str, ...]:
    """Column names of these families, in order."""
    return tuple(c for f in check_families(families) for c in FEATURE_FAMILIES[f].columns)


def _mean_std(values: FloatArray) -> list[float]:
    if values.size == 0:
        return [0.0, 0.0]
    return [float(np.mean(values)), float(np.std(values))]


def _frame_zcr(x: npt.NDArray[np.floating[Any]], n: int, hop: int, sr: int) -> FloatArray:
    frames = frame_view(x, n, hop)
    out = np.empty(frames.shape[0], dtype=np.float64)
    for i in range(0, frames.shape[0], 4096):
        block = frames[i : i + 4096]
        signs = np.signbit(block)
        out[i : i + 4096] = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1)
    out *= sr / n
    return out


def feature_vector(clip: AudioClip, families: Iterable[str] = DEFAULT_FAMILIES) -> FloatArray:
    """The features of ``families`` as a float64 vector in ``feature_names`` order."""
    fams = check_families(families)
    if not fams:
        return np.zeros(0)
    x = clip.mono()
    sr = clip.sample_rate
    n = max(2, round(FRAME_S * sr))
    hop = max(1, round(HOP_S * sr))
    max_hz = min(ANALYSIS_MAX_HZ, sr / 2.0)
    freqs = spectrum_freqs(sr, n, max_hz)
    fb = mel_filterbank(N_MELS, 0.0, max_hz, freqs)
    dct = dct_matrix(N_MFCC, N_MELS)
    df = float(freqs[1] - freqs[0]) if freqs.shape[0] > 1 else float(sr)
    power_l, mfcc_l, cen_l, bw_l, ro_l, fl_l = [], [], [], [], [], []
    for power, psd in power_spectra(x, sr, n, hop, max_hz=max_hz):
        power_l.append(power)
        band = psd @ fb.T * df
        mfcc_l.append(np.log(band + 1e-10) @ dct.T)
        total = psd.sum(axis=1)
        safe = np.where(total > 1e-20, total, 1.0)
        centroid = (psd @ freqs) / safe
        spread = (psd * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / safe
        cum = np.cumsum(psd, axis=1)
        roll_idx = np.argmax(cum >= ROLLOFF * total[:, None], axis=1)
        logp = np.log(psd + 1e-20)
        flat = np.exp(logp.mean(axis=1)) / np.maximum(psd.mean(axis=1), 1e-20)
        quiet = total <= 1e-20
        cen_l.append(np.where(quiet, 0.0, centroid))
        bw_l.append(np.where(quiet, 0.0, np.sqrt(spread)))
        ro_l.append(np.where(quiet, 0.0, freqs[roll_idx]))
        fl_l.append(np.where(quiet, 0.0, np.clip(flat, 0.0, 1.0)))
    power = np.concatenate(power_l)
    level = db(power)
    active = level > vad_threshold(level)
    use = active if int(active.sum()) >= _MIN_ACTIVE else np.ones_like(active)
    out: list[float] = []
    for fam in fams:
        if fam == "mfcc":
            m = np.concatenate(mfcc_l)[use]
            out += [float(v) for v in m.mean(axis=0)] + [float(v) for v in m.std(axis=0)]
        elif fam == "spectral":
            for series in (cen_l, bw_l, ro_l, fl_l):
                out += _mean_std(np.concatenate(series)[use])
        elif fam == "zcr":
            zcr = _frame_zcr(x, n, hop, sr)[: use.shape[0]]
            out += _mean_std(zcr[use[: zcr.shape[0]]])
        elif fam == "rms":
            out += [float(np.mean(level)), float(np.std(level)), float(np.max(level))]
        elif fam == "duration":
            out += [clip.duration_s, float(active.sum()) * hop / sr]
    vec = np.array(out, dtype=np.float64)
    if not np.isfinite(vec).all():  # defensive: every formula above is floored
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_features(
    clip: AudioClip, families: Iterable[str] = DEFAULT_FAMILIES
) -> dict[str, float]:
    """Classical features of one clip as ``{"feat.<family>.<name>": value}``.

    ``families``: feature families to compute (``FEATURE_FAMILIES``; default mfcc,
    spectral, zcr, rms; ``duration`` is opt-in)."""
    fams = check_families(families)
    return dict(
        zip(feature_names(fams), (float(v) for v in feature_vector(clip, fams)), strict=True)
    )
