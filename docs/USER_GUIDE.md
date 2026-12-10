# AIAudioKit user guide (0.1.0a1)

Everything here is deterministic: the same input and settings give the same bytes of
output. Every result object has `to_dict()` / `to_json()`, a `guidance()` block
(`summary`, `caveats`, `next_steps`, worded from one table in `aiaudiokit/guidance.py`) and,
for the contracts, a JSON Schema in `docs/`.

## 1. Loading (`aiaudiokit.io`)

`load_audio(source, *, limits=None) -> AudioClip`, where `source` is a path or the file's
bytes. `AudioClip.samples` is float32 `(frames, channels)` in [-1, 1].

Steps, in order. Each can refuse the file with a typed error that has a stable `.code`
(`aiaudiokit.errors.ERROR_CODES`):

1. **Size.** The file is refused above `max_bytes` (256 MiB) with
   `AudioTooLargeError` (`limit.audio_too_large`).
2. **Magic bytes.** The format comes from the first bytes, never from the extension. RIFF/RF64
   WAVE, fLaC, OggS (Opus/Vorbis/FLAC/Speex), ID3/MPEG frames, ADTS AAC, ISO-BMFF `ftyp`
   (audio brands only; HEIF images are refused), EBML (WebM/Matroska), FORM/AIFF, `#!AMR`
   and `caff` are recognised. Anything else raises `UnrecognisedFormatError`. A format not
   in `allowed_formats` raises `UnsupportedFormatError`.
3. **Header facts.** WAV, FLAC STREAMINFO, Ogg (OpusHead / Vorbis id header, last-page
   granule, pre-skip) and MP3 (ID3v2, first frame) are parsed in Python, with bounded reads.
   Other formats go through `ffprobe` when it is installed. The declared sample rate, channels
   and duration are checked against the limits **before** anything is decoded (header
   bombs).
4. **Decode.**
   - WAV PCM (u8/s16/s24/s32/f32/f64) is decoded in Python.
   - Everything else, including RF64, goes to `ffmpeg`:
     - it is called with an argument list, never a shell;
     - `-protocol_whitelist file` and a forced demuxer (`-f`) from the sniff;
     - input given as `file:<absolute path>`;
     - first audio stream only, metadata dropped, `-t max_duration_s + 1`;
     - output is float32 WAV on a pipe.
   - The decoded byte count is capped (`max_decoded_bytes`, 768 MiB: the decompression guard)
     and ffmpeg is killed after `decode_timeout_s` (120 s).
   - Without ffmpeg, a non-WAV file raises `DecoderMissingError` (`decode.tool_missing`).
5. **Final checks.** Channels ≤ `max_channels` (8); rate within `min/max_sample_rate`
   (1 kHz to 384 kHz); duration ≤ `max_duration_s` (1800 s); every sample finite.

**Tags.** Tags (title, artist, location, comments, cover art) are reported only as
*kinds* in `metadata_present`, for example `("id3v2",)`, `("vorbis_comment",)`,
`("mp4_tags",)`, `("riff_info",)`. Their values are never read into results. Tags that only
name the encoder are ignored.

`probe_audio(source)` gives the header facts without decoding.
`AudioClip.from_array(x, sample_rate)` wraps samples you already have.

## 2. Quality (`assess_quality(clip, *, thresholds=None)`)

All levels are measured on the mono mix.

- `rms_dbfs = 20·log10(rms)`, `peak_dbfs = 20·log10(max|x|)`, `crest_db = peak − rms`.
  A full-scale sine reads −3.01 / 0 / 3.01 dB.
- **Energy VAD.** Frames are 20 ms long, every 10 ms. A frame is active when its level is
  above `max(−55 dBFS, p95 − 35 dB)`. That threshold is raised to `p10 + 6 dB` when
  `p95 − p10 ≥ 10 dB`, so steady noise in the pauses is not counted as speech.
  - `silence_share` is the share of inactive frames.
  - `leading_silence_s` / `trailing_silence_s` are the time before the first active frame
    and after the last one.
  - `active_rms_dbfs` is the level over active frames only.
- **`snr_db` (heuristic).**
  - Noise `N` is the mean power of the frames at or below the 10th percentile.
  - Signal `S` is the mean power of the frames more than 6 dB above `N`.
  - `snr_db = 10·log10((S − N)/N)`, capped at 100 dB.
  - It is not measured when fewer than 5 % of the frames stand above the noise.
  - It is an estimate from pauses, not a measurement. On synthetic speech with white noise
    it reads 3–7 dB above the true SNR for SNR between 10 and 40 dB.
- **`loudness_lufs_approx`.** K-weighting follows the ITU-R BS.1770 shelf and high-pass,
  designed with Audio EQ Cookbook biquads and applied to the block power spectrum.
  - Blocks are 400 ms with 75 % overlap.
  - Gates are an absolute −70 LUFS and a relative −10 LU.
  - A full-scale 997 Hz sine reads −3.05 LUFS at 48 kHz and −3.19 at 8 kHz (reference
    −3.01).
  - It is approximate and not certified.
- **Clipping.** The share of samples with `|x| ≥ 0.999`.
  **DC offset.** The mean of the mono mix.

Checks and default thresholds (`QualityThresholds`, provisional, A-006):

| check | fails / warns when |
|---|---|
| duration | < 1.0 s |
| level | active level < −40 dBFS (`quality.too_quiet`); silent if peak < −60 dBFS |
| clipping | ratio > 0.001 |
| dc_offset | \|mean\| > 0.01 |
| silence | silent clip; silence share > 0.8; leading or trailing silence > 3 s |
| snr | estimate < 15 dB |
| sample_rate | < 16 kHz (speech models usually want 16 kHz) |

`verdict` is `fail` if any finding is an error, `warn` if any is a warning, and `pass`
otherwise. Multichannel audio and present tags are `info` findings.
`analyze_audio(source)` = `load_audio` + `assess_quality` in one report
(`aiaudiokit.audio_report`).

## 3. Features (`extract_features(clip, families=None)`)

Columns are named `feat.<family>.<name>`.

- **Analysis setup.** Mono mix; Hann frames of 25 ms every 10 ms; PSD per Hz.
  - The analysis band is 0 to min(4 kHz, Nyquist), so 8 kHz and 48 kHz recordings of the
    same sound give close values (A-007).
  - Statistics are taken over VAD-active frames.

| family | columns |
|---|---|
| `mfcc` (26) | 40 HTK mel bands, log, orthonormal DCT-II, 13 coefficients: mean and std of each |
| `spectral` (8) | centroid, bandwidth, 85 % roll-off, flatness: mean and std |
| `zcr` (2) | zero crossings per second: mean and std |
| `rms` (3) | frame level in dB: mean, std, max |
| `duration` (2, opt-in) | seconds, active seconds |

Defaults are `mfcc`, `spectral`, `zcr` and `rms`. Duration is opt-in because it is often a
shortcut between classes.

## 4. Dataset (`aiaudiokit.dataset`)

### `index_audio(root, ...)` → `AudioIndex` (`aiaudiokit.audio_index`)

- **What it reads.** It walks `root` without following symlinks (by default) and skips
  hidden files. Each file is hashed (`audio_id` = SHA-256) and probed.
- **Labels and splits.** They come from a manifest (CSV/JSONL with `path,label,split,group`)
  or from the layout: `flat`, `class_folders` or `split_class_folders`. Split names are
  normalised (`training`→`train`, `valid`/`validation`/`dev`→`val`, `testing`→`test`).
- **Problems are recorded, never raised.** A file can be unreadable, empty, unrecognised,
  have a bad header, be too large, be outside the root, have a mismatched extension, be a
  manifest duplicate, or be missing.
- **Limits.** `IndexLimits` caps files, entries, depth and manifest size.
- **Privacy.** No absolute paths appear in the output.

### `check_audio(index, root, ...)` → `AudioQA` (`aiaudiokit.audio_qa`)

- **Decoding.** Each distinct file is decoded once. A file that changed since indexing is
  reported as `changed`.
- **Fingerprint** (Haitsma–Kalker style, A-010):
  - frames of 256 ms every 16 ms;
  - 33 log bands from 300 to 3000 Hz, giving 32 bits per frame from the signs of band-energy
    differences over time;
  - silent frames are masked;
  - the first 180 s are used.
- **Distance.** The bit error rate, minimised over ±8 frame shifts.
  - Clips of similar duration (±5 % + 0.5 s) are compared.
  - They are joined when BER ≤ 0.30 (`ber_threshold`, at most 0.40).
  - Measured on synthetic speech:
    - Opus 16k, MP3 48k, AAC 32k, 8 kHz, 44.1 kHz and −12 dB copies: 0.02–0.17;
    - different signals: about 0.5.
  - Fewer than 30 active frames → `low_detail`, never joined.
- **Groups.** Union-find over exact duplicates, near duplicates and declared groups.
  `cluster_id` / `group_id` is the smallest member `audio_id`.
- **Leaks and conflicts.** Groups spanning splits are **leaks**. Groups with more than one
  label are **label conflicts**. Each lists its links: `exact`, `near` or `declared`.
- **Per label.** Count, duration quantiles, sample rates, formats and quality verdicts.
- **Shortcut caveats** when duration, sample rate, format or quality differ by label.
- **Limits.** `QALimits` caps the clips and the pair checks.
- **Optional hook.** `on_decoded` receives each decoded clip (`FeatureCollector`
  computes features without a second decode).

### `build_records(index, qa, *, features, root=None, transcripts=None)` → `AudioRecords`

There is one row per distinct usable clip. Columns have roles:

| role | columns |
|---|---|
| `id` | `audio_id` |
| `path` | `relpath` |
| `target` | `label` |
| `group` | `group_id` |
| `split` | `split` |
| `feature` | `feat.*` (float64) — the only model inputs |
| `qa` | quality numbers, verdict, failed checks, `low_detail`, `leak`, `label_conflict`, ... |
| `meta` | format, codec, sample rate, channels, duration, optional `transcript` |

- `write(folder)` writes `records.csv` and `schema.json` (`aiaudiokit.records`). The sidecar
  holds the column roles and dtypes, the settings, the guidance and the SHA-256 of the CSV.
- Text cells that start with `= + - @` (or a tab or CR) get a leading `'`, so spreadsheets
  do not run them as formulas. `read_records` undoes this, verifies the SHA-256 and
  restores dtypes: `read_records(folder) == records`.

## 5. Transcription (extra `transcribe`)

```python
transcribe(audio, *, model="large-v3-turbo", language="ar", allow_download=False,
           model_dir=None, device="cpu", compute_type="int8", beam_size=5,
           vad_filter=False, condition_on_previous_text=False, check_quality=True)
```

- **Backend and input.** The backend is faster-whisper (CTranslate2), run locally. Audio is
  mixed to mono and resampled to 16 kHz in numpy, so the backend's own decoder is never
  used.
- **Errors.** Without the extra the call raises `MissingDependencyError` with the install
  hint. Without a cached model it raises `ModelNotAvailableError`, unless
  `allow_download=True`.
- **Model cache.** One model is kept in memory under a lock; `clear_model_cache()` frees it.
- **Segments.** Each segment carries `avg_logprob`, `no_speech_prob` and
  `compression_ratio`, with flags:
  - `low_confidence` when `avg_logprob < −1.0`;
  - `no_speech` when `no_speech_prob > 0.6`;
  - `repetitive` when `compression_ratio > 2.4`.
- **`caveat_codes`** always includes `transcribe.unverified`. It adds `transcribe.dialect`
  for Arabic, and `language_detected`, `low_confidence`, `no_speech`, `repetition`, `empty`
  and `quality_issues` when they apply.

## 6. Tools

- `python tools/build_records.py ROOT --out DIR [--manifest M] [--features ...] [--transcribe]`
- `python tools/transcribe.py FILE... [--json] [--model M] [--language ar|auto] [--allow-download]`
- `python tools/capabilities.py [--available] [--tools json_schema|function_parameters|input_schema]`
- `python tools/export_schemas.py` rewrites `docs/*.schema.json`.
