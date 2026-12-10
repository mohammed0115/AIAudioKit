"""Features and DSP building blocks against analytic oracles."""

from __future__ import annotations

import numpy as np
import pytest

import aiaudiokit as aak
from aiaudiokit.dsp import dct_matrix, hz_to_mel, mel_filterbank, mel_to_hz, resample
from aiaudiokit.features import check_families, feature_names, feature_vector

from .synth import chirp, noise, sine, speechlike


def clip(x: np.ndarray, sr: int = 16000) -> aak.AudioClip:
    return aak.AudioClip.from_array(x, sr)


def test_dct_is_orthonormal() -> None:
    d = dct_matrix(40, 40)
    np.testing.assert_allclose(d @ d.T, np.eye(40), atol=1e-12)


def test_mel_scale_round_trip_and_filters() -> None:
    f = np.array([0.0, 700.0, 1000.0, 4000.0])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(f)), f, atol=1e-9)
    assert hz_to_mel(1000.0) == pytest.approx(999.99, abs=0.1)
    freqs = np.linspace(0, 4000, 513)
    fb = mel_filterbank(40, 0, 4000, freqs)
    assert fb.shape == (40, 513)
    assert float(np.max(fb)) <= 1.0
    assert (fb.sum(axis=1) > 0).all()


def test_resample_keeps_frequency_and_length() -> None:
    x = sine(440, 1.0, 48000)
    y = resample(x, 48000, 16000)
    assert y.shape == (16000,)
    spec = np.abs(np.fft.rfft(y))
    assert np.argmax(spec) == pytest.approx(440, abs=1)
    np.testing.assert_allclose(y, sine(440, 1.0, 16000), atol=0.02)


def test_feature_names_and_families() -> None:
    names = feature_names()
    assert len(names) == 26 + 8 + 2 + 3
    assert all(n.startswith("feat.") for n in names)
    assert "feat.duration.seconds" not in names
    assert check_families(["rms", "mfcc"]) == ("mfcc", "rms")
    with pytest.raises(aak.InvalidParameterError):
        check_families(["pitch"])
    with pytest.raises(aak.InvalidParameterError):
        check_families("mfcc")


def test_spectral_oracles_on_a_tone() -> None:
    f = aak.extract_features(clip(sine(1000, 2.0)), ["spectral", "zcr"])
    assert f["feat.spectral.centroid_mean"] == pytest.approx(1000, abs=20)
    assert f["feat.spectral.rolloff_mean"] == pytest.approx(1000, abs=40)
    assert f["feat.spectral.flatness_mean"] < 0.05
    assert f["feat.zcr.mean"] == pytest.approx(2000, rel=0.05)  # two crossings per period


def test_flatness_noise_vs_tone_and_rate_independence() -> None:
    n = aak.extract_features(clip(noise(2.0, amp=0.2)), ["spectral"])
    assert n["feat.spectral.flatness_mean"] > 0.3
    assert n["feat.spectral.centroid_mean"] == pytest.approx(2000, rel=0.1)  # flat 0-4 kHz
    x16 = speechlike(3.0, 16000, seed=9)
    x48 = resample(x16, 16000, 48000)
    a = aak.extract_features(clip(x16), ["mfcc", "spectral"])
    b = aak.extract_features(clip(x48, 48000), ["mfcc", "spectral"])
    assert abs(a["feat.spectral.centroid_mean"] - b["feat.spectral.centroid_mean"]) < 40
    assert abs(a["feat.mfcc.mean_01"] - b["feat.mfcc.mean_01"]) < 1.5


def test_features_are_finite_on_silence_and_deterministic() -> None:
    v = feature_vector(clip(np.zeros(8000)), ["mfcc", "spectral", "zcr", "rms", "duration"])
    assert np.isfinite(v).all()
    x = clip(chirp(200, 3000, 2.0))
    np.testing.assert_array_equal(feature_vector(x), feature_vector(x))


def test_duration_family() -> None:
    sr = 16000
    x = np.concatenate([np.zeros(sr), speechlike(2.0, sr, seed=1, pause=(0.01, 0.02))])
    f = aak.extract_features(clip(x), ["duration"])
    assert f["feat.duration.seconds"] == pytest.approx(3.0)
    assert 1.0 < f["feat.duration.active_seconds"] < 2.2
