"""Audio quality: levels, loudness, clipping, DC, silence/VAD, SNR heuristic, verdicts."""

from __future__ import annotations

import numpy as np
import pytest

import aiaudiokit as aak
from aiaudiokit.analyze import validate_report
from aiaudiokit.dsp import loudness_lufs_approx

from .synth import noise, sine, speechlike


def clip(x: np.ndarray, sr: int = 16000) -> aak.AudioClip:
    return aak.AudioClip.from_array(x, sr)


def codes(q: aak.AudioQuality) -> set[str]:
    return {f.code for f in q.findings}


def test_full_scale_sine_levels() -> None:
    q = aak.assess_quality(clip(sine(1000, 2.0, 48000, amp=1.0), 48000))
    assert q.rms_dbfs == pytest.approx(-3.0103, abs=0.01)
    assert q.peak_dbfs == pytest.approx(0.0, abs=0.01)
    assert q.crest_db == pytest.approx(3.0103, abs=0.02)


@pytest.mark.parametrize("sr", [48000, 44100, 32000])
def test_loudness_matches_bs1770_reference_sine(sr: int) -> None:
    """BS.1770: a full-scale 997 Hz sine on one channel reads -3.01 LKFS."""
    x = np.sin(2 * np.pi * 997 * np.arange(sr * 5) / sr)[:, None]
    assert loudness_lufs_approx(x, sr) == pytest.approx(-3.01, abs=0.1)


def test_loudness_scales_with_gain_and_gates_silence() -> None:
    sr = 48000
    x = sine(997, 3.0, sr, amp=1.0)
    quiet = loudness_lufs_approx((x * 0.1)[:, None], sr)
    assert quiet == pytest.approx(-23.01, abs=0.1)
    padded = np.concatenate([np.zeros(sr * 3), x * 0.1])[:, None]
    assert loudness_lufs_approx(padded, sr) == pytest.approx(quiet, abs=0.4)  # gated
    assert loudness_lufs_approx(np.zeros((sr, 1)), sr) is None
    assert loudness_lufs_approx(np.zeros((100, 1)), sr) is None


def test_clean_speechlike_passes() -> None:
    q = aak.assess_quality(clip(speechlike(5.0, seed=1)))
    assert q.verdict == "pass", q.checks
    assert q.snr_db is not None
    assert q.snr_db > 40
    assert 0.1 < q.silence_share < 0.8
    assert q.active_rms_dbfs is not None
    assert q.active_rms_dbfs > q.rms_dbfs


def test_silence() -> None:
    q = aak.assess_quality(clip(np.zeros(16000 * 2)))
    assert "quality.silent" in codes(q)
    assert q.silent
    assert q.checks["silence"] == "fail"
    assert q.checks["level"] == "not_measured"
    assert q.checks["snr"] == "not_measured"
    assert q.silence_share == 1.0
    assert q.peak_dbfs == -120.0


def test_clipping() -> None:
    x = np.clip(sine(200, 2.0, amp=3.0), -1.0, 1.0)
    q = aak.assess_quality(clip(x))
    assert q.clipping_ratio > 0.5
    assert q.checks["clipping"] == "fail"
    assert "quality.clipping" in codes(q)
    assert aak.assess_quality(clip(sine(200, 2.0, amp=0.9))).checks["clipping"] == "pass"


def test_dc_offset() -> None:
    q = aak.assess_quality(clip(speechlike(3.0, seed=2) + 0.05))
    assert q.dc_offset == pytest.approx(0.05, abs=0.005)
    assert "quality.dc_offset" in codes(q)


def test_short_quiet_and_low_rate() -> None:
    q = aak.assess_quality(clip(speechlike(0.5, 8000, seed=3, level=0.005), 8000))
    assert {"quality.too_short", "quality.too_quiet", "quality.low_sample_rate"} <= codes(q)
    assert q.checks["sample_rate"] == "fail"


def test_mostly_silent_and_edges() -> None:
    sr = 16000
    x = np.concatenate([np.zeros(sr * 5), speechlike(1.0, sr, seed=4), np.zeros(sr * 5)])
    q = aak.assess_quality(clip(x))
    assert {
        "quality.mostly_silent",
        "quality.leading_silence",
        "quality.trailing_silence",
    } <= codes(q)
    assert q.leading_silence_s == pytest.approx(5.1, abs=0.15)
    assert q.trailing_silence_s > 4.5


def test_snr_estimate_falls_with_noise() -> None:
    values = []
    for amp in (0.0003, 0.003, 0.03):
        q = aak.assess_quality(clip(speechlike(6.0, seed=5, noise_amp=amp)))
        assert q.snr_db is not None
        values.append(q.snr_db)
    assert values[0] > values[1] > values[2]
    noisy = aak.assess_quality(clip(speechlike(6.0, seed=5, noise_amp=0.03)))
    assert "quality.low_snr" in codes(noisy)


def test_snr_not_measured_without_pauses() -> None:
    q = aak.assess_quality(clip(noise(3.0, amp=0.1)))
    assert q.snr_db is None
    assert q.checks["snr"] == "not_measured"


def test_stereo_and_thresholds() -> None:
    x = np.stack([speechlike(2.0, seed=6), speechlike(2.0, seed=6)], axis=1)
    q = aak.assess_quality(clip(x))
    assert "quality.multichannel" in codes(q)
    strict = aak.assess_quality(clip(x), thresholds=aak.QualityThresholds(min_duration_s=10))
    assert strict.checks["duration"] == "fail"
    with pytest.raises(aak.InvalidParameterError):
        aak.QualityThresholds(clip_level=0)
    with pytest.raises(aak.InvalidParameterError):
        aak.QualityThresholds(min_snr_db=float("nan"))


def test_report_is_deterministic_and_valid(speech_wav: object) -> None:
    a = aak.analyze_audio(speech_wav)  # type: ignore[arg-type]
    b = aak.analyze_audio(speech_wav)  # type: ignore[arg-type]
    assert a.to_json() == b.to_json()
    d = a.to_dict()
    assert validate_report(d) == []
    assert set(d["guidance"]) == {"summary", "caveats", "next_steps"}
    assert "16000 Hz" in d["guidance"]["summary"]
