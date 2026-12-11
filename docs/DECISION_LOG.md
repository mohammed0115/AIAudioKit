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

## A-017 Long recordings are transcribed one span at a time
`transcribe` stays capped at 30 minutes. Loading a whole recording is about
`duration × 16 kHz × 4` bytes, plus the model. `transcribe_long` asks ffmpeg for one span
(`-ss` and `-t` before `-i`, mono float32 at 16 kHz on stdout) and drops those samples
before the next span.

Chunks default to 20 minutes and share 2 seconds. A tail shorter than 30 seconds, or a
quarter of the chunk when that is less, stays on the previous chunk so a few leftover
seconds do not become their own chunk. Timestamps are shifted by the span start. A later
segment that sits in the overlap and matches an earlier segment in that window (equal
after Arabic normalisation, or a sequence ratio of at least 0.72, and at least two
characters) is dropped.

Each finished chunk is written as JSONL next to a manifest. The fingerprint is the
SHA-256 of the file plus chunk length, overlap, model, language, speed, device, compute
type, and whether a post-process hook was passed. A rerun with the same fingerprint skips
finished chunks and keeps their wall times, so the slowest-chunk figure still means
something. A different file or different parameters in that directory is refused. The hook
function is not part of the hash: a rerun applies it only to chunks that still need
doing, and the model text stays on `raw_text`.

A `CancelSignal` stops the run between chunks and returns what was already written, with
caveat `transcribe.cancelled`. A finished run that was not given an output directory
deletes its temporary folder; a stopped run keeps that folder so the same path can
continue. The default ceiling is 6 hours.

## A-018 Three speed presets, sized for a CPU
On a small machine, beam 5 over a long recording is too slow to be the only setting.
`speed` selects the backend:

- `accurate`: beam 5, no silence filter. This is the previous default.
- `balanced`: beam 1, with the backend's silence filter.
- `fast`: the backend's batched pipeline, beam 1, silence filter, `without_timestamps`
  left off so segment times survive. The batch width is 1 to 4 from free RAM: 300 MB for
  activations, and about 1 GB held back for the model when the width is chosen before the
  model is loaded. Each window is budgeted at 64 MB.

The long path and the short path both pass `cpu_threads` equal to the core count (at
least 1). `fast` calls `BatchedInferencePipeline`, which this tree has in
faster-whisper 1.2.1, so the `transcribe` extra now requires `faster-whisper>=1.2.1,<2`.
Which preset is the default is A-019, after the same synthetic file is timed under all
three.

## A-019 The long path defaults to balanced
Measured on one synthetic 40-minute file (speech-like syllables, 16 kHz mono), model
`small`, int8, CPU, language `ar`, two chunks of 20 minutes with 2 seconds of overlap.
`fast` and `balanced` each ran in a fresh process that resumed nothing. Baseline RSS is
`ru_maxrss` after loading `small` on a 1-second warmup (about 618 MB). Growth is the
peak after both chunks minus that baseline. `accurate` was not repeated: its wall time
is the sum of the two chunk times stored with the first pass, and its peak RSS was not
recorded.

| speed | wall_s | RTF | baseline_kb | peak_kb | growth_kb | chunks | slowest_s | segments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fast | 37.21 | 0.0155 | 633288 | 1024624 | 391336 | 2 | 18.95 | 2 |
| balanced | 36.21 | 0.0151 | 633492 | 1033848 | 400356 | 2 | 18.09 | 1 |
| accurate | 7832.68 | 3.2636 |  |  |  | 2 | 3951.37 | 4 |

`balanced` is the long-path default. It was the shortest of the two fresh runs, and
`fast` matched its character error on a separate Arabic TTS clip. Both peak near 1.0 GB,
about 380–390 MB over the loaded model: a bit over the "about 300 MB" aim, and small on
a 7 GB machine. Memory does not separate them. `accurate` took about 2 hours 11 minutes
(RTF 3.26), which is the reason it is not the default.

The silence filter dropped almost all of this synthetic file (`balanced` kept one
segment, `fast` kept two, `accurate` kept four), so the `balanced` and `fast` times are
not a beam-search measurement on real speech. A resume of folders that were already
finished reported sub-second wall times and was not used.

A separate Arabic TTS clip (espeak voice `ar`, same `small` model) scored word error 1.0
on every preset. `accurate` returned no text (character error 1.0). `balanced` and
`fast` returned the same text, character error 0.5714 and normalised character error
0.5524. No Sudanese reference was measured. The short path is unchanged: leaving `speed`
unset keeps beam 5 and no silence filter.
