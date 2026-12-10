# Changelog

## Unreleased (`kits/a2-long-audio`)

- **Long recordings.** `transcribe_long` decodes one span at a time (default 20 minutes,
  2 seconds of overlap, ceiling 6 hours), offsets timestamps, drops repeated words in the
  overlap, and can resume from an output directory or stop between chunks.
- **Speed.** `accurate` (beam 5), `balanced` (beam 1 and a silence filter), `fast`
  (batched beam 1). CPU threads follow the core count. The `transcribe` extra now
  requires faster-whisper 1.2.1 or newer. The default speed is set from measurement
  (A-019).
- **Post-process hook.** `transcribe` and `transcribe_long` take an optional
  `postprocess`. The model text stays on `raw_text`. Transcript schema `1.1.0`.
- **Dialect scores.** `evaluate_transcript` reports raw and Arabic-normalised WER and CER.
  `tools/dialect_eval.py` scores a local folder of audio files and sibling `.txt` files.

## 0.1.0a1 (unreleased, branch `kits/a1-v0`)

First version.

- **Loading.** `load_audio` / `probe_audio`:
  - magic-byte sniffing for WAV, RF64, FLAC, Ogg (Opus/Vorbis/FLAC), MP3, MP4/M4A, WebM,
    AAC, AIFF, AMR and CAF;
  - pure-Python WAV;
  - a sandboxed ffmpeg subprocess for the rest;
  - limits on bytes, duration, channels, rate, decoded bytes and time;
  - tag kinds only.
- **Quality.** `assess_quality` / `analyze_audio`: levels, approximate loudness, clipping,
  DC offset, silence and edges, a heuristic SNR, a sample rate check and verdicts.
- **Features.** `extract_features`: the mfcc, spectral, zcr, rms and duration families.
- **Dataset.**
  - `index_audio`: layouts, manifests and safe walking;
  - `check_audio`: exact and near duplicates, leakage, label conflicts, balance and
    shortcut caveats;
  - `build_records` / `read_records`: column roles, a checked sidecar and an optional
    transcript column.
- **Transcription.** `transcribe` (extra `[transcribe]`): local, no downloads by default,
  Arabic default, caveats on every transcript.
- **Guidance.** One wording table; a guidance block in every result.
- **Capabilities.** A registry with gates, three tool export formats and `$step` chaining.
- **Tools.** `build_records.py`, `transcribe.py`, `capabilities.py`, `export_schemas.py`.
- **JSON Schemas** in `docs/`, kept equal to the code by tests.
