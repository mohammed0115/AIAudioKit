# Limitations (0.1.0a1)

Read this before trusting a number.

## Transcription

- **Dialect speech.** Transcription is rough on dialect speech, Sudanese Arabic voice notes
  in particular. In local trials by the maintainer on private voice notes (never committed):
  - the multilingual `small` model produced mostly unusable text;
  - `large-v3-turbo` (the default) was usable as a rough draft, with wrong words, merged
    or split words, and Modern Standard Arabic spellings of dialect words.
  - No word error rate was measured. There is no public Sudanese test set in this repository,
    and none was built.
- **Hallucination.** On non-speech (noise, tones, synthetic signals) the model can emit
  repeated filler words. A synthetic test signal produced `"هم هم هم هم"` flagged
  `no_speech`. The `no_speech`, `low_confidence` and `repetitive` flags help but do not
  catch every case.
- **Unverified output.** Every transcript carries `transcribe.unverified`: treat it as a
  draft that a person checks by listening.
- **Resources.** Running large models on CPU is slow and needs several GB of RAM. The kit
  keeps one model in memory.

## Quality numbers

- **`snr_db` is a heuristic** from the quietest frames, not a measurement.
  - It reads high when pauses are clean.
  - It reads low when the speaker never pauses.
  - It is not measured on steady sound.
  - On synthetic tests it overestimates the true SNR by about 3–7 dB.
- **Loudness is approximate** BS.1770 (frequency-domain K-weighting, about 0.05–0.2 LU off
  on the reference sine). It is not suitable for broadcast compliance.
- **Thresholds are provisional** (A-006) and were chosen from synthetic signals and common
  practice. They are not tuned on real voice notes.
- **The VAD is energy based.** Loud non-speech (music, traffic) counts as activity.

## Near-duplicates

- **Weak cases.** The fingerprint is designed for re-encoded, resampled and gain-changed
  copies of one recording. It does not detect:
  - copies that were trimmed by more than about 5 % of their length;
  - copies sped up or pitch-shifted;
  - a recording mixed into another.
  It can join two different recordings of the same steady sound.
- **Proof.** Clusters are candidates, not proof; listen before deleting.
- **Scale.** Pair checks are quadratic within similar durations. `QALimits.max_pair_checks`
  stops the search and says so.

## Features

Classical features (MFCC, spectral shape, zero crossings, level) are a baseline. Learned
audio embeddings are usually more accurate and are not in v0.

## Out of scope, deliberately

- **Speaker identification, verification or diarisation** (who is speaking) is out of scope
  **for privacy**. A voice is biometric data. The kit does not compute voice prints or
  compare speakers, and its fingerprint describes a recording, not a person.
- **Emotion, age, gender or health inference from voice.** Same reason.
- **No network.** No cloud APIs, no telemetry, and no model downloads unless
  `allow_download=True` is passed by the caller.
