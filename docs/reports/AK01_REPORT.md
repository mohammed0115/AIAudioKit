# AK01 report

Branch `kits/a2-long-audio`, from `kits/a1-v0` at `7d5baa0`. Implementation commits
`aad995b`, `e7c8ff4` and `f489970`. The long-path default is recorded in the commit that
adds this report (decision A-019). Not pushed.

## What landed

- `transcribe_long` decodes one ffmpeg span at a time (default 20 minutes, 2 seconds of
  overlap, ceiling 6 hours). Timestamps are offset by the span start. Overlap text is
  dropped when it matches the previous window after Arabic normalisation, or at a
  sequence ratio of at least 0.72. A progress callback and `CancelSignal` stop between
  chunks. A rerun skips finished chunks when the source SHA-256 and the parameters match.
  Guidance reports duration, chunk count, speech ratio, low-confidence share and the
  slowest chunk. `load_audio` still refuses files over 30 minutes.
- `evaluate_transcript` reports raw and Arabic-normalised WER and CER (alef forms, ة/ه,
  ى/ي, tatweel, diacritics). `tools/dialect_eval.py` and `docs/dialect.md` describe how to
  score a hand transcript that stays outside the repo.
- `transcribe` and `transcribe_long` take an optional `postprocess` callable. Model text
  stays on `raw_text`. Transcript schema `1.1.0`. Kits do not import each other.
- Speed presets: `accurate` (beam 5, no silence filter), `balanced` (beam 1 and a silence
  filter), `fast` (batched beam 1, silence filter, batch width capped by a 300 MB
  activation budget). `cpu_threads` follows the core count. The `transcribe` extra
  requires faster-whisper 1.2.1 or newer. The short path with `speed` unset is still
  beam 5 and no silence filter.

## 40-minute measurement

One synthetic file, speech-like syllables, 16 kHz mono, 2400 seconds, 76800044 bytes.
Model `small`, int8, CPU, language `ar`. Two chunks (0–1200 s and 1198–2400 s). The run
held `~/.cache/heavy-test.lock`. Baseline RSS is `ru_maxrss` after loading `small` on a
1-second warmup (1010424 KB, about 987 MB). Growth is peak RSS minus that baseline.
The file is not in the repo.

| speed | wall_s | RTF | peak_kb | growth_kb | chunks | slowest_s | segments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fast | 36.26 | 0.0151 | 1023804 | 13380 | 2 | 18.16 | 2 |
| balanced | 29.93 | 0.0125 | 1031812 | 21388 | 2 | 14.97 | 1 |
| accurate | 7833.05 | 3.2638 | 2127832 | 1117408 | 2 | 3951.37 | 4 |

`balanced` and `fast` stay inside the "model plus about 300 MB" target (about 21 MB and
13 MB over the model). `accurate` does not: about 1.1 GB over the model, and about 2
hours 10 minutes of wall time.

The silence filter removed almost all of this synthetic audio, so the `balanced` and
`fast` times are not a measure of beam search on real speech. `accurate` decoded both
spans (four segments). Per-chunk times stored with the run are 17.805 s and 18.161 s
(`fast`), 14.650 s and 14.974 s (`balanced`), 3951.372 s and 3881.312 s (`accurate`).
The process wall times above are those pairs plus about 0.3 s.

## TTS word error

Arabic TTS, espeak voice `ar`, same `small` model, language `ar`. Reference, with no
person named:

> مرحبا بكم. هذا اختبار قصير لصوت آلي. الطقس في المدينة اليوم دافئ. نقرأ الأرقام من واحد إلى خمسة ثم نتوقف.

| speed | WER | WER normalised | CER | CER normalised | hypothesis |
| --- | ---: | ---: | ---: | ---: | --- |
| accurate | 1.0 | 1.0 | 1.0 | 1.0 | (empty) |
| balanced | 1.0 | 1.0 | 0.5714 | 0.5524 | باباكم ها اتباكسي سوتالي اتباكسي امديا يامبافي اتباكسي واخد يامبس ثمانطوغ |
| fast | 1.0 | 1.0 | 0.5714 | 0.5524 | باباكم ها اتباكسي سوتالي اتباكسي امديا يامبافي اتباكسي واخد يامبس ثمانطوغ |

Every preset has word error 1.0. `balanced` and `fast` tie on character error.
`accurate` returned no text. This is espeak Arabic with the `small` model. No Sudanese
reference was put in the repo. Score a hand transcript locally with
`tools/dialect_eval.py`, as `docs/dialect.md` describes.

## Default

The long path defaults to `balanced`: shortest wall time on this file, the same
character error as `fast`, and memory growth inside the budget. `fast` was not chosen
from a guess about real speech; on this file it was slower. `accurate` missed both the
time and the memory target. The short path default is unchanged.

## Gates

On the implementation commits, `ruff check`, `ruff format --check`, `mypy` and `pytest`
passed (142 passed, 3 skipped). The skipped tests are the opt-in real-model runs
(`AIAUDIOKIT_TRANSCRIBE_TEST` is unset). A fake-backend 40-minute test checks chunk
count, timestamp offsets, and that the decoder never sees the whole file. The real
`small` model test is opt-in and allows an empty transcript when the silence filter
drops a tone.
