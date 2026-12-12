# AIAudioKit

General-purpose audio tools for Python: safe loading, audio quality, dataset QA
(duplicates, near-duplicates, leakage, label conflicts, balance), classical features in a
records table with column roles, optional local transcription, and plain-language guidance
in every result. Arabic speech, including dialect voice notes (Ogg/Opus), is a first-class
target.

Status: `0.1.0a1`, alpha. Licence: Apache-2.0. Not on PyPI: install from git.

```bash
pip install "aiaudiokit @ git+https://github.com/mohammed0115/AIAudioKit@main"
pip install "aiaudiokit[transcribe] @ git+https://github.com/mohammed0115/AIAudioKit@main"  # optional
```

The core needs only **numpy**. WAV is read in pure Python. Ogg/Opus, MP3, M4A/AAC, FLAC,
WebM, AIFF, AMR and CAF are decoded by an **ffmpeg** executable on `PATH` (installed
separately: `apt install ffmpeg`, `brew install ffmpeg`, `choco install ffmpeg`), run as a
sandboxed subprocess with size, duration and time limits.

## One file

```python
import aiaudiokit as aak

report = aak.analyze_audio("voice_note.ogg")  # a path or the file's bytes
print(report.guidance().summary)
```

Real output (a synthetic speech-like clip encoded to Opus 16 kbit/s with ffmpeg):

```text
{"format": "ogg", "codec": "opus", "decoder": "ffmpeg", "sample_rate": 48000, "channels": 1,
 "frames": 120000, "duration_s": 2.5, "bits": null, "source_bytes": 3138, "metadata_present": []}
{"summary": "ogg opus, 48000 Hz, 1 channel(s), 2.50 s; quality verdict pass with 0 warning
 and 0 error finding(s).", "caveats": [], "next_steps": []}
```

## A folder of clips -> a training table

```bash
python tools/build_records.py clips/ --out records/
```

Real run on a synthetic folder (`clips/{train,test}/{yes,no}/`): one Opus re-encode of a
training clip planted in `test/`, one byte-identical copy under another label, and one
broken file. Output is shortened:

```text
Audio index (aiaudiokit.audio_index 1.0.0)
Layout: split_class_folders
Files: 15 audio file(s) indexed, 14 usable, 1 not usable; 35.0 s in all.
Labels (2): no 6, yes 8
Problems: 1 (1 error, 0 warning, 0 info): file.bad_header 1
Caveats:
  - 1 recording(s) exist as 2 byte-identical files.
  - 1 recording(s) carry more than one label.
  - Mixed sample rates (16000 13, 48000 1): if rates differ by label, a model can learn the
    recording device instead of the content.

Audio QA (aiaudiokit.audio_qa 1.0.0)
Clips: 13 distinct, 13 decoded; statuses: ok 13
Near-duplicate clusters: 1 (bit error rate <= 0.3); groups: 1
Leaks between splits: 1; label conflicts: 1
Next steps:
  - Use group_id (not the file) as the unit of every split and fold.

Audio records (aiaudiokit.records 1.0.0)
Rows: 13 usable clip(s); excluded: none
Columns: id 1, path 1, target 1, group 1, split 1, feature 39, qa 15, meta 6
Next steps:
  - Train on the columns whose role is 'feature' (schema.json) and nothing else ...
  - Use label as the target and group_id as the group column (for example GroupKFold) ...

wrote records/records.csv and schema.json
```

The same in Python:

```python
from aiaudiokit.dataset import FeatureCollector, build_records, check_audio, index_audio

index = index_audio("clips")
features = FeatureCollector()  # computed while QA decodes
qa = check_audio(index, "clips", on_decoded=features)
records = build_records(index, qa, features=features)
records.write("records")  # records.csv + schema.json
X, groups = records.feature_matrix(), records.column("group_id")
```

## Transcription (optional)

```python
from aiaudiokit.transcribe import transcribe

t = transcribe("voice_note.ogg")  # Arabic by default, model large-v3-turbo
print(t.text, t.caveat_codes())  # always includes transcribe.unverified
```

Nothing is downloaded unless you pass `allow_download=True`. The text is unverified
machine output; on dialect speech it is rough (see [limitations](docs/limitations.md)).
A recording longer than 30 minutes goes through `transcribe_long` (one span at a time):

```python
from aiaudiokit.longform import transcribe_long
from aiaudiokit.dialect import evaluate_transcript

long = transcribe_long("talk.mp3", model="small", speed="balanced", output_dir="out/")
print(long.transcript.text[:200])
score = evaluate_transcript(reference_text, long.transcript.text)  # wer, cer, *_normalized
```
To score a transcript against a reference you type yourself, see
[a ten-minute reference](docs/dialect.md).

## Documents

- [User guide](docs/USER_GUIDE.md): every function, formula and threshold.
- [A ten-minute reference](docs/dialect.md): how to score a model on speech you transcribe yourself.
- [Integration](docs/INTEGRATION.md): calling the kit from an agent (capabilities, tools, gates).
- [Capability matrix](docs/CAPABILITY_MATRIX.md), [limitations](docs/limitations.md),
  [decision log](docs/DECISION_LOG.md), [changelog](CHANGELOG.md).
- JSON Schemas: `docs/*.schema.json` (kept equal to the code by a test).

## Development

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

Tests use synthetic signals only; ffmpeg-dependent tests skip without ffmpeg. The real
transcription test is opt-in: `AIAUDIOKIT_TRANSCRIBE_TEST=1` (needs the extra and a cached
model; `AIAUDIOKIT_TRANSCRIBE_MODEL`, default `small`).
