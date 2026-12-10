#!/usr/bin/env python3
"""Transcribe audio files locally (needs the optional extra: pip install "aiaudiokit[transcribe]").

python tools/transcribe.py note.ogg                      # Arabic, large-v3-turbo, text out
python tools/transcribe.py note.ogg --json               # the full Transcript as JSON
python tools/transcribe.py a.ogg b.m4a --language en --model small
python tools/transcribe.py note.ogg --allow-download     # only after the person agreed
python tools/transcribe.py talk.m4a --long --out talk-long --speed balanced

Nothing is downloaded unless --allow-download is given; the model must otherwise already be
in the local cache. Output is unverified machine text: check it by listening.
``--long`` transcribes past 30 minutes in chunks and can be run again with the same
``--out`` directory to skip chunks that already finished.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aiaudiokit import AIAudioKitError
from aiaudiokit.longform import DEFAULT_SPEED, LongProgress, transcribe_long
from aiaudiokit.transcribe import DEFAULT_MODEL, transcribe


def _progress(notice: LongProgress) -> None:
    print(
        f"chunk {notice.finished}/{notice.total} at {notice.start_s:.0f}s "
        f"({notice.elapsed_s:.1f}s)",
        file=sys.stderr,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--language", default="ar", help="language code; 'auto' to detect")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--vad", action="store_true", help="let the backend drop non-speech first")
    ap.add_argument("--json", action="store_true", help="print the Transcript JSON")
    ap.add_argument("--long", action="store_true", help="chunk a recording longer than 30 minutes")
    ap.add_argument("--speed", choices=("accurate", "balanced", "fast"), default=None)
    ap.add_argument("--out", default=None, help="directory for a --long run; rerun to resume")
    ap.add_argument("--chunk-s", type=float, default=1200.0)
    ap.add_argument("--overlap-s", type=float, default=2.0)
    ap.add_argument("--max-hours", type=float, default=6.0)
    a = ap.parse_args()
    status = 0
    for path in a.files:
        try:
            if a.long:
                folder = a.out
                if folder is not None and len(a.files) > 1:
                    folder = str(Path(folder) / Path(path).stem)
                shown = transcribe_long(
                    path,
                    model=a.model,
                    language=None if a.language == "auto" else a.language,
                    allow_download=a.allow_download,
                    model_dir=a.model_dir,
                    device=a.device,
                    compute_type=a.compute_type,
                    speed=a.speed or DEFAULT_SPEED,
                    output_dir=folder,
                    chunk_s=a.chunk_s,
                    overlap_s=a.overlap_s,
                    max_duration_s=a.max_hours * 3600.0,
                    progress=_progress,
                )
                t = shown.transcript
                guide = shown.guidance()
            else:
                shown = transcribe(
                    path,
                    model=a.model,
                    language=None if a.language == "auto" else a.language,
                    allow_download=a.allow_download,
                    model_dir=a.model_dir,
                    device=a.device,
                    compute_type=a.compute_type,
                    vad_filter=a.vad,
                    speed=a.speed,
                )
                t = shown
                guide = t.guidance()
        except AIAudioKitError as exc:
            print(f"{path}: {exc.code}: {exc}", file=sys.stderr)
            status = 1
            continue
        if a.json:
            print(json.dumps(shown.to_dict(), indent=2, ensure_ascii=False, sort_keys=True))
        else:
            print(f"== {path}")
            for s in t.segments:
                flags = [n for n in ("low_confidence", "no_speech", "repetitive") if getattr(s, n)]
                mark = f"  [{', '.join(flags)}]" if flags else ""
                print(f"[{s.start:7.2f} - {s.end:7.2f}] {s.text}{mark}")
            print(f"  {guide.summary}")
            for c in guide.caveats:
                print(f"  ! {c}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
