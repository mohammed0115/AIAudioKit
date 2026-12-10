"""A robust audio fingerprint for near-duplicate search (deterministic, numpy only).

Method (after Haitsma & Kalker, "A Highly Robust Audio Fingerprinting System", ISMIR 2002;
written from the paper's description, A-010):

1. mono mix, at most the first ``MAX_SECONDS`` seconds;
2. frames of 256 ms every 16 ms (Hann), power spectral density as in ``aiaudiokit.dsp``;
3. energy in 33 bands logarithmically spaced from 300 to 3000 Hz (inside the telephone
   band, so 8 kHz recordings take part);
4. 32 bits per frame: bit ``m`` of frame ``n`` is 1 when
   ``(E[n,m] - E[n,m+1]) - (E[n-1,m] - E[n-1,m+1]) > 0``.

The sign of an energy difference does not change with gain, and the bands sit far below
the Nyquist frequency of any sample rate >= 8 kHz, so a copy that was re-encoded (MP3,
Opus, AAC), resampled or made louder or quieter keeps most bits. Frames quieter than
``SILENT_RANGE_DB`` below the loudest frame (or under -70 dBFS) are masked out.

Distance: the bit error rate (BER, 0-1) over frames active in both clips, minimised over
time offsets of up to ``MAX_SHIFT_FRAMES`` frames (128 ms: encoder delays). Unrelated
audio gives about 0.5; the default near-duplicate threshold is ``DEFAULT_BER_THRESHOLD``.
Clips with fewer than ``MIN_FRAMES`` active frames (silence, very short or steady sounds
such as pure tones, whose bits are noise) are marked ``low_detail`` and never joined.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..dsp import db, power_spectra, spectrum_freqs
from ..io.loader import AudioClip

__all__ = [
    "DEFAULT_BER_THRESHOLD",
    "MAX_BER_THRESHOLD",
    "MAX_SECONDS",
    "MIN_FRAMES",
    "Fingerprint",
    "fingerprint",
    "fingerprint_distance",
]

MAX_SECONDS = 180.0
FRAME_S = 0.256
HOP_S = 0.016
N_BANDS = 33
FMIN, FMAX = 300.0, 3000.0
SILENT_RANGE_DB = 45.0
SILENT_FLOOR_DBFS = -70.0
MIN_FRAMES = 30
MAX_SHIFT_FRAMES = 8
#: Default near-duplicate threshold on the bit error rate (A-010).
DEFAULT_BER_THRESHOLD = 0.30
#: Largest threshold accepted (unrelated audio is near 0.5).
MAX_BER_THRESHOLD = 0.40
#: Lowest sample rate fingerprinted (the top band edge must be below Nyquist).
MIN_RATE = 6400


@dataclass(frozen=True, eq=False)
class Fingerprint:
    """32-bit sub-fingerprints per frame, a mask of active frames and the clip duration."""

    bits: npt.NDArray[np.uint32]
    active: npt.NDArray[np.bool_]
    duration_s: float

    @property
    def low_detail(self) -> bool:
        return int(self.active.sum()) < MIN_FRAMES


def fingerprint(clip: AudioClip) -> Fingerprint:
    """The fingerprint of a clip (``low_detail`` when it cannot be compared)."""
    sr = clip.sample_rate
    if sr < MIN_RATE:
        return Fingerprint(np.zeros(0, np.uint32), np.zeros(0, bool), clip.duration_s)
    x = clip.mono()[: int(MAX_SECONDS * sr)]
    n = round(FRAME_S * sr)
    hop = round(HOP_S * sr)
    freqs = spectrum_freqs(sr, n, FMAX)
    edges = np.geomspace(FMIN, FMAX, N_BANDS + 1)
    band_of = np.searchsorted(edges, freqs, side="right") - 1
    inside = (band_of >= 0) & (band_of < N_BANDS)
    member = np.zeros((freqs.shape[0], N_BANDS))
    member[np.flatnonzero(inside), band_of[inside]] = 1.0
    energies, powers = [], []
    for power, psd in power_spectra(x, sr, n, hop, max_hz=FMAX, batch=128):
        energies.append(psd @ member)
        powers.append(power)
    energy = np.concatenate(energies)
    level = db(np.concatenate(powers))
    loud = float(np.max(level)) if level.size else -120.0
    active = level > max(SILENT_FLOOR_DBFS, loud - SILENT_RANGE_DB)
    if energy.shape[0] < 2:
        return Fingerprint(np.zeros(0, np.uint32), np.zeros(0, bool), clip.duration_s)
    diff = energy[:, :-1] - energy[:, 1:]
    bits = (diff[1:] - diff[:-1]) > 0
    weights = (1 << np.arange(N_BANDS - 1, dtype=np.uint64)).astype(np.uint64)
    packed = (bits.astype(np.uint64) @ weights).astype(np.uint32)
    act = active[1:] & active[:-1]
    return Fingerprint(packed, act, clip.duration_s)


def fingerprint_distance(a: Fingerprint, b: Fingerprint) -> float:
    """The lowest bit error rate over offsets of +/- ``MAX_SHIFT_FRAMES`` frames, counting
    frames active in both; 1.0 when fewer than ``MIN_FRAMES`` frames overlap."""
    if a.low_detail or b.low_detail:
        return 1.0
    best = 1.0
    na, nb = a.bits.shape[0], b.bits.shape[0]
    for shift in range(-MAX_SHIFT_FRAMES, MAX_SHIFT_FRAMES + 1):
        lo_a, lo_b = max(0, shift), max(0, -shift)
        length = min(na - lo_a, nb - lo_b)
        if length < MIN_FRAMES:
            continue
        both = a.active[lo_a : lo_a + length] & b.active[lo_b : lo_b + length]
        count = int(both.sum())
        if count < MIN_FRAMES:
            continue
        x = a.bits[lo_a : lo_a + length][both] ^ b.bits[lo_b : lo_b + length][both]
        ber = float(np.bitwise_count(x).sum()) / (32.0 * count)
        best = min(best, ber)
    return best
