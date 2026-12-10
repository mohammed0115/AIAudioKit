#!/usr/bin/env python3
"""Transcribe audio files locally (needs the optional extra: pip install "aiaudiokit[transcribe]").

python tools/transcribe.py note.ogg                      # Arabic, large-v3-turbo, text out
python tools/transcribe.py note.ogg --json               # the full Transcript as JSON
python tools/transcribe.py a.ogg b.m4a --language en --model small
python tools/transcribe.py note.ogg --allow-download     # only after the person agreed

Nothing is downloaded unless --allow-download is given; the model must otherwise already be
in the local cache. Output is unverified machine text: check it by listening.
"""

from __future__ import annotations

import argparse
import json
import sys

from aiaudiokit import AIAudioKitError
from aiaudiokit.transcribe import DEFAULT_MODEL, transcribe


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
    a = ap.parse_args()
    status = 0
    for path in a.files:
        try:
            t = transcribe(
                path,
                model=a.model,
                language=None if a.language == "auto" else a.language,
                allow_download=a.allow_download,
                model_dir=a.model_dir,
                device=a.device,
                compute_type=a.compute_type,
                vad_filter=a.vad,
            )
        except AIAudioKitError as exc:
            print(f"{path}: {exc.code}: {exc}", file=sys.stderr)
            status = 1
            continue
        if a.json:
            print(json.dumps(t.to_dict(), indent=2, ensure_ascii=False, sort_keys=True))
        else:
            print(f"== {path}")
            for s in t.segments:
                flags = [n for n in ("low_confidence", "no_speech", "repetitive") if getattr(s, n)]
                mark = f"  [{', '.join(flags)}]" if flags else ""
                print(f"[{s.start:7.2f} - {s.end:7.2f}] {s.text}{mark}")
            for c in t.guidance().caveats:
                print(f"  ! {c}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
