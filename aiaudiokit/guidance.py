"""The plain-language guidance block of every top-level result, and its one wording table.

Every result a caller gets back as a whole (``AudioReport``, ``AudioQuality``,
``Transcript``, ``AudioIndex``, ``AudioQA``, ``AudioRecords``) carries a
``Guidance(summary, caveats, next_steps)`` block: what the result says, what to watch for,
and what to do next. The shape is the same as the guidance block of the sister kits, so an
agent reads all of them the same way; this module imports none of them.

All the words come from ``WORDING``, one table keyed by the stable codes the library emits:

* ``finding``: findings about one clip (``quality.*``, ``input.*``);
* ``caveat``: result-level caveats (``dataset.*``, ``qa.*``, ``records.*``, ``transcribe.*``);
* ``advice``: next steps that belong to no single caveat (``<family>.advice.*``);
* ``summary``: the one-line summary of each result (``<family>.summary``).

Texts are ``str.format`` templates filled with the numbers of the emitting code. A code
missing from the table raises ``KeyError`` (a test fails on any emitted code without
wording). What it does not do: compute anything, read data or decide anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GUIDANCE_JSON_SCHEMA",
    "KINDS",
    "WORDING",
    "Guidance",
    "Wording",
    "build_guidance",
    "caveat_text",
    "codes_of_kind",
    "meaning",
    "next_step_text",
    "summary_text",
    "validate_guidance",
]

#: Kinds of entry in ``WORDING``.
KINDS: tuple[str, ...] = ("finding", "caveat", "advice", "summary")


@dataclass(frozen=True, slots=True)
class Guidance:
    """What a result means, what to watch for, and what to do next.

    ``summary``: one or two plain sentences with the measured numbers. ``caveats``: risks
    and assumptions that apply to this result; empty when none of the known risky cases was
    detected, which is not a guarantee that the result is sound. ``next_steps``: concrete
    actions, most important first."""

    summary: str
    caveats: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "caveats": list(self.caveats),
            "next_steps": list(self.next_steps),
        }


def build_guidance(
    summary: str, caveats: Iterable[str | None] = (), next_steps: Iterable[str | None] = ()
) -> Guidance:
    """A ``Guidance`` without empty entries and without repeats (first-seen order kept)."""
    return Guidance(
        summary=summary,
        caveats=tuple(dict.fromkeys(t for t in caveats if t)),
        next_steps=tuple(dict.fromkeys(t for t in next_steps if t)),
    )


@dataclass(frozen=True, slots=True)
class Wording:
    """The words of one code: fixed ``meaning``; ``text`` template shown in a result
    (``None`` for advice); ``next_step`` template or ``None``; optional ``parts``."""

    kind: str
    meaning: str
    text: str | None = None
    next_step: str | None = None
    parts: Mapping[str, str] = field(default_factory=dict)


def _f(meaning: str, text: str, next_step: str | None = None) -> Wording:
    return Wording("finding", meaning, text, next_step)


def _c(meaning: str, text: str, next_step: str | None = None) -> Wording:
    return Wording("caveat", meaning, text, next_step)


def _a(meaning: str, next_step: str) -> Wording:
    return Wording("advice", meaning, None, next_step)


def _s(meaning: str, text: str) -> Wording:
    return Wording("summary", meaning, text)


_RERECORD = "Record again closer to the speaker, in a quieter place, with the phone not covered."
_LIMIT = "Raise the limit that was reached (IndexLimits / QALimits) and run again."
_SHORTCUT = (
    "Make the labels alike apart from their content: same devices and settings, convert to "
    "one sample rate, trim silence the same way, and check that quality does not depend on "
    "the label."
)
_BALANCE = (
    "Split with stratification by label, report per-label metrics, and collect more clips "
    "for the smallest labels (or weight them)."
)
_STRIP_TAGS = (
    "Before sharing the files, re-encode them without tags (for example ffmpeg with "
    "-map_metadata -1)."
)

#: Every code the library emits (and its advice and summaries), with its words.
WORDING: dict[str, Wording] = {
    # ---- single clip (AudioQuality / AudioReport) ---------------------------------------
    "quality.silent": _f(
        "the clip holds no audible signal (peak below the silent limit or no active frame)",
        "The clip is silent or nearly so (peak {peak:.1f} dBFS): nothing can be measured or "
        "transcribed.",
        "Check the recording: the microphone may have been muted, blocked or disconnected.",
    ),
    "quality.too_short": _f(
        "the clip is shorter than the minimum duration",
        "The clip is very short ({duration:.2f} s, minimum {limit:.2f} s): measurements and "
        "transcription are unreliable on it.",
        "Use longer recordings, or drop clips this short from a dataset.",
    ),
    "quality.too_quiet": _f(
        "the level of the active (non-silent) part is below the limit",
        "The speech level is low ({level:.1f} dBFS over the active part, limit {limit:.1f}): "
        "quiet speech is harder to transcribe and noise weighs more.",
        _RERECORD,
    ),
    "quality.clipping": _f(
        "too many samples sit at full scale (clipping, distortion)",
        "Clipping: {share:.2f} % of the samples are at full scale; the waveform is "
        "distorted and cannot be repaired.",
        "Record again with a lower input gain or further from the microphone.",
    ),
    "quality.dc_offset": _f(
        "the signal has a constant offset (DC) above the limit",
        "DC offset {offset:.4f} of full scale: a recording or hardware fault; it wastes "
        "headroom and biases level numbers.",
        "Remove the offset (high-pass filter) before analysis, or fix the recording chain.",
    ),
    "quality.mostly_silent": _f(
        "most of the clip is silence",
        "{share:.0f} % of the clip is silence; the useful audio is short.",
        "Trim the silence (or check that the right part was recorded).",
    ),
    "quality.leading_silence": _f(
        "long silence at the start",
        "The clip starts with {seconds:.1f} s of silence.",
        "Trim leading silence if clips are compared by duration.",
    ),
    "quality.trailing_silence": _f(
        "long silence at the end",
        "The clip ends with {seconds:.1f} s of silence.",
        "Trim trailing silence if clips are compared by duration.",
    ),
    "quality.low_snr": _f(
        "the estimated signal-to-noise ratio is below the limit (heuristic estimate)",
        "Background noise is high: estimated SNR {snr:.1f} dB (limit {limit:.0f} dB; a "
        "heuristic from the quiet frames, not a measurement).",
        _RERECORD,
    ),
    "quality.low_sample_rate": _f(
        "the sample rate is below 16 kHz (telephone band)",
        "Sample rate {rate} Hz is below 16 kHz: high speech frequencies (s, f, sh) are "
        "missing, which lowers transcription quality; speech models resample to 16 kHz but "
        "cannot restore them.",
        "Record or export at 16 kHz or more when the source allows it.",
    ),
    "quality.multichannel": _f(
        "the clip has more than one channel",
        "{channels} channels: analysis and transcription use the average of the channels.",
        None,
    ),
    "input.metadata_present": _f(
        "the file carries tags that can identify a person, place or device; only the kinds "
        "are reported, never the values",
        "Privacy: the file carries tags ({kinds}); their values were not read.",
        _STRIP_TAGS,
    ),
    "quality.summary": _s(
        "one line about the quality of one clip",
        "{duration:.2f} s clip, quality verdict {verdict} (failed checks: {failed}).",
    ),
    "report.summary": _s(
        "one line about a single-clip report",
        "{format} {codec}, {rate} Hz, {channels} channel(s), {duration:.2f} s; quality "
        "verdict {verdict} with {warnings} warning and {errors} error finding(s).",
    ),
    # ---- transcription (Transcript) -----------------------------------------------------
    "transcribe.unverified": _c(
        "machine transcription is never verified by the library",
        "This is an automatic transcription: it can contain wrong, missing or invented "
        "words, and no accuracy is claimed.",
        "Have a person listen and correct the text before relying on it.",
    ),
    "transcribe.dialect": _c(
        "Arabic dialect speech (for example Sudanese) is often transcribed roughly",
        "Arabic dialect speech is often transcribed roughly: dialect words may come out "
        "wrong or pushed towards Modern Standard Arabic, and names and numbers are "
        "especially unreliable.",
        "Listen to the clip for anything that matters (names, numbers, amounts, dates).",
    ),
    "transcribe.low_confidence": _c(
        "segments with a low average log-probability",
        "{count} of {total} segment(s) have low model confidence (average log-probability "
        "below {limit}): treat their text as a guess.",
        "Check the low-confidence segments by listening (their times are in the segments).",
    ),
    "transcribe.no_speech": _c(
        "segments the model itself thinks hold no speech",
        "{count} segment(s) probably hold no speech (no-speech probability above {limit}); "
        "text there may be invented.",
        "Ignore text in segments marked no_speech, or trim the silence and run again.",
    ),
    "transcribe.repetition": _c(
        "segments whose text repeats itself (a known failure mode of speech models)",
        "{count} segment(s) repeat themselves (compression ratio above {limit}): a common "
        "sign of invented text.",
        "Drop or re-check the repeating segments.",
    ),
    "transcribe.empty": _c(
        "no text was produced",
        "No text was produced: the clip may be silent, too short, or not speech.",
        "Check the quality report of the clip (silence, level, noise).",
    ),
    "transcribe.language_detected": _c(
        "the language was detected by the model, not given",
        "The language was detected automatically ({language}, probability {probability:.2f}).",
        "Pass language='ar' (or the right code) when the language is known.",
    ),
    "transcribe.quality_issues": _c(
        "the clip has audio quality problems that lower transcription quality",
        "The audio has quality problems ({codes}) that make the transcription less reliable.",
        _RERECORD,
    ),
    "transcribe.cancelled": _c(
        "the long run was stopped before every chunk was transcribed",
        "The run was stopped before every chunk was transcribed. Finished chunks are saved.",
        "Run the same command again with the same output directory to continue.",
    ),
    "transcribe.resumed": _c(
        "some chunks were read from an earlier run in the same output directory",
        "{count} chunk(s) were already stored and were not transcribed again.",
        "Pass a new output directory if this file or these settings are not that earlier run.",
    ),
    "transcribe.summary": _s(
        "one line about a transcription",
        "{segments} segment(s) over {duration:.1f} s transcribed by {model} (language "
        "{language}); mean segment log-probability {logprob}.",
    ),
    "transcribe_long.summary": _s(
        "one line about a long transcription",
        "{duration:.0f} s in {chunks} chunk(s); speech ratio {speech:.2f}; "
        "low-confidence share {low:.2f}; slowest chunk {slowest:.1f} s.",
    ),
    "evaluate.summary": _s(
        "one line about a transcript comparison",
        "WER {wer:.3f} (normalised {wer_n:.3f}); CER {cer:.3f} (normalised {cer_n:.3f}).",
    ),
    # ---- dataset index (AudioIndex) -----------------------------------------------------
    "dataset.empty": _c("no audio file was found under the root", "No audio files were found."),
    "dataset.truncated": _c(
        "a walk or manifest limit stopped the index: it is incomplete",
        "A limit stopped the walk: the index is INCOMPLETE (see the walk.max_* / "
        "manifest.max_rows problems).",
        "Raise the limit in IndexLimits or index a smaller folder.",
    ),
    "dataset.problem_files": _c(
        "some indexed files cannot be used",
        "{count} file(s) cannot be used ({listed}).",
        "Fix or remove the files listed under problems with status not 'ok'.",
    ),
    "dataset.duplicate_files": _c(
        "byte-identical files",
        "{ids} recording(s) exist as {files} byte-identical files.",
        "Keep one file per recording, or keep them in one split and one label.",
    ),
    "dataset.duplicates_across_splits": _c(
        "byte-identical files in more than one split",
        "{count} recording(s) sit in more than one split: evaluation scores will be optimistic.",
        "Re-split by group_id after check_audio (identical and near-identical clips together).",
    ),
    "dataset.duplicates_across_labels": _c(
        "byte-identical files with different labels",
        "{count} recording(s) carry more than one label.",
        "Decide the right label of each and fix the others.",
    ),
    "dataset.unlabelled": _c(
        "files without a label in a labelled layout",
        "{count} usable file(s) have no label.",
        "Move them into a label folder (or give them a label in the manifest) or drop them.",
    ),
    "dataset.single_label": _c(
        "only one label", "Only one label ({label!r}): nothing to classify."
    ),
    "dataset.few_clips_per_label": _c(
        "labels with fewer than 10 usable clips",
        "Few clips (< {limit}) for: {listed}.",
        _BALANCE,
    ),
    "dataset.label_imbalance": _c(
        "the largest label has 10 times the clips of the smallest or more",
        "Labels are imbalanced ({ratio:.1f}:1, {high} vs {low} clips).",
        _BALANCE,
    ),
    "dataset.similar_labels": _c(
        "label names that differ only by case or spaces",
        "Labels that look the same: {pairs}.",
        "Merge labels that mean the same thing.",
    ),
    "dataset.mixed_formats": _c(
        "more than one container format",
        "Mixed formats ({listed}): if formats differ by label, a model can learn the format.",
        _SHORTCUT,
    ),
    "dataset.mixed_sample_rates": _c(
        "more than one sample rate",
        "Mixed sample rates ({listed}): if rates differ by label, a model can learn the "
        "recording device instead of the content.",
        _SHORTCUT,
    ),
    "dataset.mixed_channels": _c(
        "more than one channel count",
        "Mixed channel counts ({listed}).",
        "Analysis uses the channel average; convert to mono if channel count differs by label.",
    ),
    "dataset.metadata_present": _c(
        "files carry tags that can identify people, places or devices",
        "Privacy: {count} file(s) carry tags (kinds only were read).",
        _STRIP_TAGS,
    ),
    "dataset.not_probed": _c(
        "header facts unknown for some files (ffprobe not installed)",
        "Duration and sample rate are unknown for {count} file(s): their format needs ffprobe, "
        "which was not found.",
        "Install ffmpeg (it includes ffprobe) and index again; check_audio still decodes them "
        "if ffmpeg is present.",
    ),
    "dataset.advice.no_split": _a(
        "the dataset has no split",
        "No split was found: split by group_id after check_audio, never by file, so "
        "near-identical clips stay together.",
    ),
    "dataset.advice.check": _a(
        "the index has records",
        "Run check_audio on this index to decode every clip, find near-duplicates and leaks, "
        "and measure quality.",
    ),
    "dataset.summary": _s(
        "one line about an audio index",
        "{files} audio file(s) in layout {layout}: {usable} usable, {labels} label(s), "
        "{hours:.2f} h; {caveats} caveat(s).",
    ),
    # ---- dataset check (AudioQA) -----------------------------------------------------------
    "qa.index_truncated": _c(
        "the index the QA was built on is incomplete",
        "The index is incomplete, so this check is too.",
        _LIMIT,
    ),
    "qa.max_clips": _c(
        "QALimits.max_clips reached: some clips were not checked",
        "Some clips were not checked (QALimits.max_clips).",
        _LIMIT,
    ),
    "qa.max_pair_checks": _c(
        "QALimits.max_pair_checks reached: the near-duplicate search stopped early",
        "The near-duplicate search stopped early (QALimits.max_pair_checks): clusters may be "
        "missing.",
        _LIMIT,
    ),
    "qa.max_listed": _c(
        "more leaks or label conflicts than QALimits.max_listed; the totals stay exact",
        "Only the first leaks and label conflicts are listed (QALimits.max_listed).",
        _LIMIT,
    ),
    "qa.no_clips": _c(
        "no clip could be decoded",
        "No clip could be decoded.",
        "Look at the clip statuses: decode_failed, decoder_missing, too_large ...",
    ),
    "qa.decoder_missing": _c(
        "clips that need ffmpeg, which is not installed",
        "{count} clip(s) need ffmpeg to decode, and it was not found on PATH.",
        "Install ffmpeg (apt install ffmpeg / brew install ffmpeg / choco install ffmpeg) and "
        "run again.",
    ),
    "qa.decode_problems": _c(
        "clips that could not be decoded or changed since indexing",
        "{count} clip(s) could not be used ({listed}).",
        "Fix or remove those files (their details are in the clip entries), then run again.",
    ),
    "qa.exact_duplicates": _c(
        "extra byte-identical files of a clip",
        "{count} extra file(s) are byte-identical copies of other clips.",
        "Keep one copy per recording, or keep copies in one split and label.",
    ),
    "qa.near_duplicates": _c(
        "clusters of near-identical clips (re-encoded, resampled or louder/quieter copies)",
        "{clusters} cluster(s) of near-identical clips ({clips} clips): re-encoded, "
        "resampled or gain-changed copies of one recording; candidates, not proof.",
        "Listen to a few clusters (AudioQA.clusters()); keep one clip per cluster if the "
        "copies add nothing.",
    ),
    "qa.low_detail": _c(
        "clips the fingerprint cannot compare (silence, very short or steady sounds)",
        "{count} clip(s) have too little non-silent, changing audio to fingerprint; they "
        "are never joined as near-duplicates.",
        None,
    ),
    "qa.leak": _c(
        "groups of identical or near-identical clips spread over more than one split",
        "{count} group(s) have clips in more than one split: the split leaks and evaluation "
        "scores will be optimistic.",
        "Split (or cross-validate) by group_id so a group stays in one fold.",
    ),
    "qa.label_conflict": _c(
        "identical or near-identical clips with different labels",
        "{count} cluster(s) of identical or near-identical clips carry more than one label.",
        "Review the label conflicts (examples are listed) and fix the labels.",
    ),
    "qa.silent_clips": _c(
        "silent clips",
        "{count} clip(s) are silent.",
        "Drop silent clips before training (filter on the quality columns).",
    ),
    "qa.few_clips_per_label": _c(
        "labels with fewer than 10 decoded clips",
        "Few decoded clips (< {limit}) for: {listed}.",
        _BALANCE,
    ),
    "qa.label_imbalance": _c(
        "decoded clips per label are imbalanced 10:1 or more",
        "Decoded clips per label are imbalanced ({ratio:.1f}:1).",
        _BALANCE,
    ),
    "qa.duration_differs": _c(
        "median clip duration differs by label by a factor of 2 or more",
        "Median duration differs by label ({high_label} {high:.1f} s, {low_label} {low:.1f} s): "
        "duration can become a shortcut a model learns.",
        _SHORTCUT,
    ),
    "qa.sample_rate_differs": _c(
        "the usual sample rate differs by label",
        "The usual sample rate differs by label ({listed}): a model can learn the recording "
        "device instead of the content.",
        _SHORTCUT,
    ),
    "qa.quality_differs": _c(
        "the share of clips failing a quality check differs by label by 25 points or more",
        "The {check} check fails for {high_share:.0%} of {high_label} but {low_share:.0%} of "
        "{low_label}: recording quality can become a shortcut a model learns.",
        _SHORTCUT,
    ),
    "qa.advice.group_id": _a(
        "the QA has usable clips",
        "Use group_id (not the file) as the unit of every split and fold.",
    ),
    "qa.advice.records": _a(
        "the QA has usable clips",
        "Build records (build_records) for a feature table with column roles.",
    ),
    "qa.summary": _s(
        "one line about an audio QA",
        "{clips} distinct clip(s), {usable} decoded; {clusters} near-duplicate cluster(s), "
        "{leaks} leak(s); {caveats} caveat(s).",
    ),
    # ---- records (AudioRecords) -------------------------------------------------------------
    "records.empty": _c("no row", "No rows: no usable clip.", None),
    "records.incomplete": _c(
        "the index or QA behind the records is incomplete",
        "The index or the QA stopped at a limit: the records are incomplete.",
        _LIMIT,
    ),
    "records.excluded": _c(
        "clips left out (not decoded, or failed a re-check)",
        "{count} clip(s) are left out ({listed}).",
        "Fix or remove the clips that were left out (see the QA), then run again.",
    ),
    "records.leak": _c(
        "rows of a group that has files in more than one split",
        "{count} row(s) belong to a group with files in more than one split: the split "
        "column leaks; split or cross-validate by group_id instead.",
        "Do not use the split column as it is: re-split by group_id.",
    ),
    "records.label_conflict": _c(
        "rows identical or near-identical to clips with another label",
        "{count} row(s) are identical or near-identical to clips with another label.",
        "Review the rows with label_conflict = true and fix their labels.",
    ),
    "records.unlabelled": _c(
        "rows without a label",
        "{count} row(s) have no label (empty target).",
        "Drop the rows without a label before training a classifier.",
    ),
    "records.single_label": _c("only one label", "Only one label: nothing to classify."),
    "records.few_groups": _c(
        "fewer than 5 groups",
        "Only {count} group(s): grouped cross-validation needs at least as many groups as folds.",
    ),
    "records.no_features": _c("no feature column", "No feature columns were requested."),
    "records.duration_features": _c(
        "the duration features are included",
        "Duration features are included: when durations differ by label for reasons other "
        "than the content, a model learns them.",
    ),
    "records.transcripts": _c(
        "a transcript column is included",
        "The records hold machine transcripts (speech content, unverified): personal data; "
        "never a model input here.",
        "Share the records only where the speakers' consent allows; drop the transcript "
        "column otherwise.",
    ),
    "records.advice.feature_role": _a(
        "the records have rows",
        "Train on the columns whose role is 'feature' (schema.json) and nothing else: "
        "audio_id, relpath, split and the qa/meta columns identify or describe files and must "
        "never be model inputs.",
    ),
    "records.advice.target_group": _a(
        "the records have rows",
        "Use label as the target and group_id as the group column (for example GroupKFold), "
        "so identical and near-identical clips never straddle folds.",
    ),
    "records.advice.qa_filter": _a(
        "the records have rows",
        "Filter rows on the qa columns (for example quality_verdict, low_detail) if you want; "
        "do not train on them.",
    ),
    "records.advice.baseline": _a(
        "the records have rows",
        "These classical features (MFCC, spectral shape, zero crossings, level) are a "
        "baseline; learned audio embeddings are usually more accurate and are not in this "
        "version.",
    ),
    "records.summary": _s(
        "one line about audio records",
        "{rows} row(s), {features} feature column(s), {groups} group(s), {excluded} clip(s) "
        "excluded; {caveats} caveat(s).",
    ),
}


def _entry(code: str) -> Wording:
    try:
        return WORDING[code]
    except KeyError:
        raise KeyError(f"no wording for code {code!r}: add it to aiaudiokit.guidance") from None


def meaning(code: str) -> str:
    """The fixed meaning of ``code``."""
    return _entry(code).meaning


def caveat_text(code: str, *parts: str, **values: Any) -> str:
    """The caveat (or finding) text of ``code`` filled with ``values``, followed by the
    named optional ``parts``."""
    entry = _entry(code)
    if entry.kind not in ("caveat", "finding") or entry.text is None:
        raise KeyError(f"{code!r} is a {entry.kind} entry, not a caveat")
    text = entry.text.format(**values)
    for name in parts:
        text += entry.parts[name].format(**values)
    return text


def next_step_text(code: str, **values: Any) -> str | None:
    """The next step of ``code`` filled with ``values``; ``None`` when it has none."""
    step = _entry(code).next_step
    return None if step is None else step.format(**values)


def summary_text(family: str, **values: Any) -> str:
    """The one-line summary of a result family filled with ``values``."""
    entry = _entry(f"{family}.summary")
    assert entry.text is not None
    return entry.text.format(**values)


def codes_of_kind(kind: str, prefix: str = "") -> tuple[str, ...]:
    """The codes of one kind (``KINDS``), optionally starting with ``prefix``, sorted."""
    return tuple(sorted(c for c, w in WORDING.items() if w.kind == kind and c.startswith(prefix)))


_TEXTS: dict[str, Any] = {"type": "array", "items": {"type": "string"}}

#: JSON Schema of ``Guidance.to_dict()``, shared by every result schema.
GUIDANCE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["summary", "caveats", "next_steps"],
    "properties": {"summary": {"type": "string"}, "caveats": _TEXTS, "next_steps": _TEXTS},
    "additionalProperties": False,
}


def validate_guidance(data: Any, where: str = "guidance") -> list[str]:
    """Structural check of a ``Guidance.to_dict()`` payload. [] means valid."""
    if not isinstance(data, dict):
        return [f"{where}: not an object"]
    errors = [f"{where}: missing {k}" for k in GUIDANCE_JSON_SCHEMA["required"] if k not in data]
    errors += [
        f"{where}: unknown key {k!r}" for k in data if k not in GUIDANCE_JSON_SCHEMA["required"]
    ]
    if errors:
        return errors
    if not isinstance(data["summary"], str):
        errors.append(f"{where}.summary: not a string")
    for key in ("caveats", "next_steps"):
        if not isinstance(data[key], list) or not all(isinstance(t, str) for t in data[key]):
            errors.append(f"{where}.{key}: not a list of strings")
    return errors
