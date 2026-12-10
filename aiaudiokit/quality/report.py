"""Audio quality of one clip (numpy only): level, peak, loudness, clipping, DC offset,
silence, estimated SNR, sample rate and channel facts, with verdicts and stable finding
codes.

Formulas (``docs/USER_GUIDE.md``, "Quality formulas"; thresholds in ``QualityThresholds``):

* ``rms_dbfs`` = ``10 log10(mean(x^2))`` over every sample of every channel; ``peak_dbfs`` =
  ``20 log10(max |x|)``; ``crest_db`` = ``peak_dbfs - rms_dbfs``.
* Energy VAD: frames of 20 ms every 10 ms on the mono mix; a frame is *active* when its
  power in dB is above ``max(vad_floor_dbfs, p95 - vad_range_db)``, raised to ``p10 + 6 dB``
  when ``p95 - p10 >= 10 dB`` (``p95`` / ``p10``: percentiles of the frame levels;
  ``aiaudiokit.dsp.vad_threshold``), so steady noise in the pauses is not activity.
  ``silence_share`` = inactive frames / frames;
  ``leading_silence_s`` / ``trailing_silence_s`` = time before the first / after the last
  active frame; ``active_rms_dbfs`` = level over active frames only.
* ``loudness_lufs_approx``: BS.1770-style gated loudness, *approximate*
  (``aiaudiokit.dsp.loudness_lufs_approx``).
* ``clipping_ratio`` = share of samples with ``|x| >= clip_level``.
* ``dc_offset`` = largest absolute per-channel mean.
* ``snr_db`` (heuristic, not a measurement of the true SNR): noise power ``N`` = mean power
  of the frames at or below the 10th percentile of frame power; signal power ``S`` = mean
  power of the frames more than 6 dB above ``N``; ``snr_db = 10 log10((S - N) / N)``,
  capped at 100 dB (digital silence in the pauses). Not measured when fewer than 5 % of the
  frames stand 6 dB above the noise floor (steady sound: nothing to tell signal from noise)
  or the clip is silent. Speech without pauses reads lower than its true SNR.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..dsp import db, frames_rms, loudness_lufs_approx, vad_threshold
from ..errors import InvalidParameterError
from ..guidance import Guidance, build_guidance, caveat_text, next_step_text, summary_text
from ..io.loader import AudioClip

__all__ = [
    "CHECKS",
    "SEVERITIES",
    "VERDICTS",
    "AudioQuality",
    "Finding",
    "QualityThresholds",
    "assess_quality",
]

#: Verdict of one check.
VERDICTS: tuple[str, ...] = ("pass", "fail", "not_measured")
#: Severity of a finding.
SEVERITIES: tuple[str, ...] = ("error", "warning", "info")
#: The checks of ``AudioQuality.checks``, in order.
CHECKS: tuple[str, ...] = (
    "duration",
    "level",
    "clipping",
    "dc_offset",
    "silence",
    "snr",
    "sample_rate",
)
_SNR_CAP_DB = 100.0
_MIN_LOUD_SHARE = 0.05
_SNR_MARGIN = 10.0 ** (6.0 / 10.0)


@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds of the quality verdicts. Provisional engineering defaults for speech
    recordings (``docs/DECISION_LOG.md`` A-006), not standards."""

    #: Clips shorter than this (seconds) fail ``duration``.
    min_duration_s: float = 1.0
    #: Active-frame level below this (dBFS) fails ``level`` (too quiet).
    min_active_dbfs: float = -40.0
    #: A clip whose peak is below this (dBFS) or with no active frame is silent.
    silent_peak_dbfs: float = -60.0
    #: Samples at or above this absolute value count as clipped.
    clip_level: float = 0.999
    #: Clipped-sample share above this fails ``clipping``.
    max_clipping_ratio: float = 0.001
    #: Absolute channel mean above this fails ``dc_offset``.
    max_dc_offset: float = 0.01
    #: Silence share above this fails ``silence``.
    max_silence_share: float = 0.8
    #: Leading or trailing silence longer than this (seconds) is reported (info).
    max_edge_silence_s: float = 3.0
    #: Estimated SNR below this (dB) fails ``snr``.
    min_snr_db: float = 15.0
    #: Sample rates below this (Hz) fail ``sample_rate`` (speech models expect 16 kHz).
    min_speech_sample_rate: int = 16000
    #: VAD: absolute floor of the activity threshold (dBFS).
    vad_floor_dbfs: float = -55.0
    #: VAD: activity threshold below the 95th-percentile frame level (dB).
    vad_range_db: float = 35.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise InvalidParameterError(f"QualityThresholds.{name} must be a number")
            if not math.isfinite(value):
                raise InvalidParameterError(f"QualityThresholds.{name} must be finite")
        if not 0 < self.clip_level <= 1.5:
            raise InvalidParameterError("QualityThresholds.clip_level must be in (0, 1.5]")


@dataclass(frozen=True)
class Finding:
    """One remark about the clip: stable ``code``, ``severity`` and plain-language text."""

    code: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


def _finding(code: str, severity: str, **values: Any) -> Finding:
    return Finding(code, severity, caveat_text(code, **values))


@dataclass(frozen=True)
class AudioQuality:
    """The quality numbers of one clip, a verdict per check (``CHECKS``), findings and the
    overall ``verdict`` (``fail`` when any check fails; ``pass`` otherwise)."""

    duration_s: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    active_rms_dbfs: float | None
    peak_dbfs: float
    crest_db: float
    loudness_lufs_approx: float | None
    clipping_ratio: float
    dc_offset: float
    silence_share: float
    leading_silence_s: float
    trailing_silence_s: float
    active_s: float
    snr_db: float | None
    checks: dict[str, str] = field(hash=False)
    findings: tuple[Finding, ...] = ()
    thresholds: QualityThresholds = field(default_factory=QualityThresholds)

    @property
    def verdict(self) -> str:
        return "fail" if "fail" in self.checks.values() else "pass"

    @property
    def silent(self) -> bool:
        return any(f.code == "quality.silent" for f in self.findings)

    def numbers(self) -> dict[str, float | int | None]:
        """The measured numbers (rounded for stable output)."""

        def r(v: float | None, k: int = 4) -> float | None:
            return None if v is None else round(float(v), k)

        return {
            "duration_s": r(self.duration_s, 6),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "rms_dbfs": r(self.rms_dbfs, 3),
            "active_rms_dbfs": r(self.active_rms_dbfs, 3),
            "peak_dbfs": r(self.peak_dbfs, 3),
            "crest_db": r(self.crest_db, 3),
            "loudness_lufs_approx": r(self.loudness_lufs_approx, 3),
            "clipping_ratio": r(self.clipping_ratio, 6),
            "dc_offset": r(self.dc_offset, 6),
            "silence_share": r(self.silence_share, 4),
            "leading_silence_s": r(self.leading_silence_s, 3),
            "trailing_silence_s": r(self.trailing_silence_s, 3),
            "active_s": r(self.active_s, 3),
            "snr_db": r(self.snr_db, 2),
        }

    def guidance(self) -> Guidance:
        failed = [c for c, v in self.checks.items() if v == "fail"]
        return build_guidance(
            summary_text(
                "quality",
                duration=self.duration_s,
                verdict=self.verdict,
                failed=", ".join(failed) or "none",
            ),
            (f.message for f in self.findings if f.severity != "info"),
            [next_step_text(f.code) for f in self.findings],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.numbers(),
            "checks": dict(self.checks),
            "verdict": self.verdict,
            "findings": [f.to_dict() for f in self.findings],
            "thresholds": asdict(self.thresholds),
            "guidance": self.guidance().to_dict(),
        }


def _verdict(measured: bool, ok: bool) -> str:
    if not measured:
        return "not_measured"
    return "pass" if ok else "fail"


def vad(
    mono: np.ndarray[Any, np.dtype[np.floating[Any]]],
    sample_rate: int,
    thresholds: QualityThresholds,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.bool_]], float]:
    """``(frame power, active mask, hop seconds)`` of the energy VAD (20 ms / 10 ms)."""
    n = max(1, round(0.020 * sample_rate))
    hop = max(1, round(0.010 * sample_rate))
    power = frames_rms(mono, n, hop)
    level = db(power)
    threshold = vad_threshold(level, thresholds.vad_floor_dbfs, thresholds.vad_range_db)
    return power, level > threshold, hop / sample_rate


def assess_quality(clip: AudioClip, *, thresholds: QualityThresholds | None = None) -> AudioQuality:
    """Measure the quality of one clip (formulas in the module docstring).

    ``thresholds``: ``QualityThresholds`` fields to change (provisional speech defaults).
    Returns numbers, a verdict per check (``pass``/``fail``/``not_measured``) and findings
    with stable codes (``quality.*``)."""
    thr = thresholds or QualityThresholds()
    if not isinstance(clip, AudioClip):
        raise InvalidParameterError("clip must be an AudioClip (see load_audio)")
    x = clip.samples
    sr = clip.sample_rate
    x64 = x.astype(np.float64)
    ms = float(np.mean(x64 * x64))
    rms_dbfs = float(db(ms))
    peak = float(np.max(np.abs(x64)))
    peak_dbfs = float(db(peak * peak))
    clipping = float(np.mean(np.abs(x64) >= thr.clip_level))
    dc = float(np.max(np.abs(np.mean(x64, axis=0))))
    mono = clip.mono()
    power, active, hop_s = vad(mono, sr, thr)
    frames = power.shape[0]
    n_active = int(active.sum())
    silent = n_active == 0 or peak_dbfs < thr.silent_peak_dbfs
    if silent:
        active = np.zeros_like(active)
        n_active = 0
    silence_share = 1.0 - n_active / frames if frames else 1.0
    if n_active:
        idx = np.flatnonzero(active)
        leading = float(idx[0] * hop_s)
        trailing = float(max(0.0, clip.duration_s - (idx[-1] * hop_s + 0.020)))
        active_rms: float | None = float(db(np.mean(power[active])))
    else:
        leading = trailing = clip.duration_s
        active_rms = None
    snr: float | None = None
    if not silent and frames:
        p10 = float(np.percentile(power, 10))
        noise = float(np.mean(power[power <= p10]))
        loud = power > noise * _SNR_MARGIN
        if loud.sum() >= _MIN_LOUD_SHARE * frames:
            signal = float(np.mean(power[loud]))
            if noise <= 1e-15:
                snr = _SNR_CAP_DB
            else:
                snr = min(_SNR_CAP_DB, float(db(max(signal - noise, 1e-15) / noise)))
    loudness = loudness_lufs_approx(x, sr)

    checks = {
        "duration": _verdict(True, clip.duration_s >= thr.min_duration_s),
        "level": _verdict(
            active_rms is not None, active_rms is not None and active_rms >= thr.min_active_dbfs
        ),
        "clipping": _verdict(True, clipping <= thr.max_clipping_ratio),
        "dc_offset": _verdict(True, dc <= thr.max_dc_offset),
        "silence": _verdict(True, not silent and silence_share <= thr.max_silence_share),
        "snr": _verdict(snr is not None, snr is not None and snr >= thr.min_snr_db),
        "sample_rate": _verdict(True, sr >= thr.min_speech_sample_rate),
    }
    findings: list[Finding] = []
    if silent:
        findings.append(_finding("quality.silent", "error", peak=peak_dbfs))
    if checks["duration"] == "fail":
        findings.append(
            _finding(
                "quality.too_short", "warning", duration=clip.duration_s, limit=thr.min_duration_s
            )
        )
    if checks["level"] == "fail":
        findings.append(
            _finding("quality.too_quiet", "warning", level=active_rms, limit=thr.min_active_dbfs)
        )
    if checks["clipping"] == "fail":
        findings.append(_finding("quality.clipping", "warning", share=clipping * 100))
    if checks["dc_offset"] == "fail":
        findings.append(_finding("quality.dc_offset", "warning", offset=dc))
    if not silent and checks["silence"] == "fail":
        findings.append(_finding("quality.mostly_silent", "warning", share=silence_share * 100))
    if not silent and leading > thr.max_edge_silence_s:
        findings.append(_finding("quality.leading_silence", "info", seconds=leading))
    if not silent and trailing > thr.max_edge_silence_s:
        findings.append(_finding("quality.trailing_silence", "info", seconds=trailing))
    if checks["snr"] == "fail":
        findings.append(_finding("quality.low_snr", "warning", snr=snr, limit=thr.min_snr_db))
    if checks["sample_rate"] == "fail":
        findings.append(_finding("quality.low_sample_rate", "warning", rate=sr))
    if clip.channels > 1:
        findings.append(_finding("quality.multichannel", "info", channels=clip.channels))
    if clip.metadata_present:
        findings.append(
            _finding("input.metadata_present", "info", kinds=", ".join(clip.metadata_present))
        )
    return AudioQuality(
        duration_s=clip.duration_s,
        sample_rate=sr,
        channels=clip.channels,
        rms_dbfs=rms_dbfs,
        active_rms_dbfs=active_rms,
        peak_dbfs=peak_dbfs,
        crest_db=peak_dbfs - rms_dbfs,
        loudness_lufs_approx=loudness,
        clipping_ratio=clipping,
        dc_offset=dc,
        silence_share=silence_share,
        leading_silence_s=leading,
        trailing_silence_s=trailing,
        active_s=n_active * hop_s,
        snr_db=snr,
        checks=checks,
        findings=tuple(findings),
        thresholds=thr,
    )
