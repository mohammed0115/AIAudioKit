# Decision log

Status: `ACCEPTED` unless noted. New decisions get the next number; an old decision is
superseded by a new one, never edited away.

## A-001 Scope of v0
ACCEPTED. v0 delivers:
- safe loading;
- quality;
- a dataset layer (index → QA → records with column roles);
- guidance;
- a capability registry;
- optional transcription.

Arabic speech, and dialect voice notes (Ogg/Opus) in particular, is the first target. The kit
is general purpose: no consumer names, data or logic.

## A-002 numpy is the only runtime dependency
WAV is parsed in pure Python, so the core works with nothing but numpy. `soundfile` /
libsndfile was rejected for two reasons:
- it reads neither Opus-in-Ogg nor M4A on every platform, so ffmpeg is needed anyway;
- a second native decoder is a second attack surface.

## A-003 ffmpeg as a sandboxed subprocess for every non-WAV format
The ffmpeg executable is found on `PATH`, or via `AIAUDIOKIT_FFMPEG` / `AIAUDIOKIT_FFPROBE`,
and is never bundled. It is called:
- with an argument list, never a shell;
- with `-protocol_whitelist file`, a forced demuxer chosen by magic bytes, and a
  `file:<absolute path>` input (no URL or protocol tricks);
- on the first audio stream only, with metadata dropped and `-fflags +bitexact`;
- with output capped in bytes (decompression guard) and in time (timeout + kill).

Python bindings (PyAV) were rejected: version coupling, and a decoder in-process. A local
trial confirmed the problem: the faster-whisper decoder failed with the installed PyAV.

## A-004 Magic bytes, never extensions
The format comes from the content, and the extension is only compared
(`file.extension_mismatch`). Header facts (rate, channels, duration) are checked against
limits before decoding.

## A-005 Tags are reported as kinds, never values
Titles, artists, comments, locations and cover art can identify people. Results say only
which kind of tag exists (`id3v2`, `vorbis_comment`, `mp4_tags`, `riff_info`, `picture`,
...). Tags that only name the encoder are ignored so every ffmpeg output is not flagged.

## A-006 Quality thresholds are provisional
The defaults in `QualityThresholds` come from synthetic signals and common speech practice.
They will be revisited with consented real recordings that stay outside git.
`snr_db` is a heuristic and is named and documented as one.

## A-007 Features are measured in a 0–4 kHz band
MFCC and spectral features use 0 to min(4 kHz, Nyquist). Voice notes arrive at 8, 16 and
48 kHz, and a full-band centroid would mostly encode the device's sample rate, which is a
shortcut. 4 kHz keeps the main speech formants.

## A-008 Transcription is an optional extra; CI never installs it
The `[transcribe]` extra uses faster-whisper (CTranslate2, MIT), run locally. It is optional
because it pulls large native wheels and needs GBs of model weights. CI runs the plumbing
tests with a fake backend. A real-model test is opt-in via `AIAUDIOKIT_TRANSCRIBE_TEST=1`.

## A-009 No silent downloads; Arabic and large-v3-turbo by default
- **No silent downloads.** `allow_download=False` by default, and the capability registry
  hides `allow_download` and `model_dir` from tool callers.
- **Defaults.** The default model is `large-v3-turbo` and the default language is `ar`.
  Local trials on dialect voice notes found `small` unusable and turbo a usable rough draft.
- **Decoding settings.** `condition_on_previous_text=False` and `vad_filter=False` by
  default, to reduce repetition loops and dropped quiet speech.
- **Audio path.** Audio is decoded by this kit and passed as 16 kHz float32, so the backend's
  decoder is never used.

## A-010 Near-duplicate fingerprint written from the published method
A Haitsma–Kalker style fingerprint (ISMIR 2002), written from the paper's description:
- 33 log bands from 300 to 3000 Hz, 32 sign bits per 16 ms;
- BER minimised over ±128 ms shifts;
- threshold 0.30 by default, 0.40 at most.

Measured on synthetic speech: re-encoded, resampled and gain-changed copies 0.02–0.17;
different signals about 0.5. Chromaprint was rejected as an extra native dependency.

## A-011 Capability registry adapted from the sister image kit
The registry code (`introspect`, `invoke`, `tools`, `types`) was adapted from AIImageKit, a
kit by the same owner under the same Apache-2.0 licence. This keeps the agent-facing
contract identical across kits. It is copied rather than imported, because kits never import
each other.

The changes are:
- audio parameter kinds;
- a `processes_speech` side effect;
- schema id `aiaudiokit.capability/1`;
- the gate rule extended to speech content.

## A-012 Guidance from one wording table
Every code that a result can emit has exactly one `Wording` entry, and a test scans the
source for codes without wording. Results carry codes (stable) and sentences (may improve).

## A-013 Records contract mirrors the family convention
`records.csv` + `schema.json`, with:
- roles `id`, `path`, `target`, `group`, `split`, `feature`, `qa` and `meta`;
- `feat.*` names for features;
- a SHA-256 of the CSV in the sidecar;
- formula-escaped text.

`group_id` merges exact copies, near-duplicates and declared groups by union-find (smallest
member id). The optional `transcript` column has role `meta`, so it never becomes a feature
by accident.

## A-014 Speaker identification is out of scope (privacy)
There is no speaker identification, verification, diarisation, or voice-based inference of
emotion, age, gender or health. A voice is biometric data. Revisiting this needs an
explicit owner decision and a privacy review.

## A-015 Loudness is approximate
The BS.1770 K-weighting is applied as a magnitude response on block spectra rather than as
time-domain IIR filters. This keeps the code short and numpy only. It is within about
0.2 LU on the reference sine at 8–48 kHz and is labelled `loudness_lufs_approx`.

## A-016 Noise-adaptive VAD threshold
The energy VAD threshold `max(-55 dBFS, p95 - 35 dB)` is raised to `p10 + 6 dB` when the
frame levels spread by at least 10 dB. Without this, steady background noise in pauses was
counted as speech and the SNR estimate was not measured on noisy clips.
