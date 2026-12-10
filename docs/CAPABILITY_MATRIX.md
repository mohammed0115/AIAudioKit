# Capability matrix (0.1.0a1)

Generated from `aiaudiokit.capabilities` (run `python tools/capabilities.py` for the full
entries). `gated`: the call needs `approve=True`.

| id | function | gated | extra | side effects |
|---|---|---|---|---|
| `audio.analyze` | `analyze.analyze_audio` | no | - | reads_file |
| `audio.dataset.check` | `dataset.qa.check_audio` | yes | - | reads_folder |
| `audio.dataset.index` | `dataset.indexer.index_audio` | yes | - | reads_folder |
| `audio.dataset.records.build` | `dataset.records.build_records` | yes | - | reads_folder |
| `audio.dataset.records.read` | `dataset.records.read_records` | no | - | reads_file |
| `audio.dataset.records.write` | `AudioRecords.write` | yes | - | writes_files |
| `audio.evaluate_transcript` | `dialect.evaluate_transcript` | no | - | - |
| `audio.features` | `features.extract_features` | no | - | reads_file |
| `audio.load` | `io.loader.load_audio` | no | - | reads_file |
| `audio.probe` | `io.loader.probe_audio` | no | - | reads_file |
| `audio.quality` | `quality.report.assess_quality` | no | - | reads_file |
| `audio.transcribe` | `transcribe.transcribe` | yes | transcribe | reads_file, processes_speech |
| `audio.transcribe_long` | `longform.transcribe_long` | yes | transcribe | reads_file, processes_speech, writes_files |

The gate rule, checked by a test, is that a capability is gated exactly when it reads a
folder, writes files or processes speech content.

Public functions that are deliberately not capabilities are listed with a reason in
`NOT_CAPABILITIES`. Examples are `model_cached`, `clear_model_cache`, `fingerprint` and the
`validate_*` helpers.

## Format support

| format | detected by | decoded by | header facts |
|---|---|---|---|
| WAV PCM / float | magic bytes | Python | Python |
| WAV RF64/BW64 | magic bytes | ffmpeg | ffprobe |
| FLAC | magic bytes | ffmpeg | Python (STREAMINFO, tags) |
| Ogg Opus / Vorbis / FLAC | magic bytes + first packet | ffmpeg | Python (rate, channels, duration, tags) |
| MP3 | ID3 / frame sync | ffmpeg | Python (tags, layer) + ffprobe (duration) |
| M4A/MP4 AAC | `ftyp` audio brands | ffmpeg | Python (tags) + ffprobe |
| WebM/Matroska | EBML | ffmpeg | ffprobe |
| ADTS AAC, AIFF, AMR, CAF | magic bytes | ffmpeg | ffprobe |
