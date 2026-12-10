# Changelog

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
