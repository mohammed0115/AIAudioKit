#!/usr/bin/env python3
"""Index a folder of audio files, check it, and write records (records.csv + schema.json).

python tools/build_records.py clips/ --out records/
python tools/build_records.py clips/ --out records/ --manifest clips/manifest.csv
python tools/build_records.py clips/ --out records/ --features mfcc spectral zcr rms duration
python tools/build_records.py clips/ --out records/ --transcribe --language ar

--transcribe adds a 'transcript' column (role meta, never a feature); it needs the optional
extra and a cached model, and processes speech content: run it only when the people
recorded agreed. --index-json / --qa-json also write the index and the QA as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aiaudiokit import AIAudioKitError, load_audio
from aiaudiokit.dataset import FeatureCollector, build_records, check_audio, index_audio
from aiaudiokit.features import DEFAULT_FAMILIES, FEATURE_FAMILIES


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument(
        "--features", nargs="*", default=list(DEFAULT_FAMILIES), choices=list(FEATURE_FAMILIES)
    )
    ap.add_argument("--no-quality", action="store_true", help="skip the quality measurements")
    ap.add_argument("--index-json", default=None)
    ap.add_argument("--qa-json", default=None)
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--language", default="ar")
    a = ap.parse_args()

    index = index_audio(a.root, manifest=a.manifest)
    print(index.summary(), end="\n\n")
    collector = FeatureCollector(a.features)
    qa = check_audio(index, a.root, quality=not a.no_quality, on_decoded=collector)
    print(qa.summary(), end="\n\n")
    transcripts = None
    if a.transcribe:
        from aiaudiokit.transcribe import DEFAULT_MODEL, transcribe

        transcripts = {}
        for clip in qa.usable_clips:
            try:
                t = transcribe(
                    load_audio(Path(a.root) / clip.relpath),
                    model=a.model or DEFAULT_MODEL,
                    language=None if a.language == "auto" else a.language,
                )
            except AIAudioKitError as exc:
                print(f"{clip.relpath}: {exc.code}: {exc}", file=sys.stderr)
                if exc.code in ("dependency.missing", "model.not_available"):
                    return 2
                continue
            transcripts[clip.audio_id] = t.text
    records = build_records(index, qa, features=collector, transcripts=transcripts)
    records.write(a.out)
    print(records.summary())
    for path, obj in ((a.index_json, index), (a.qa_json, qa)):
        if path:
            Path(path).write_text(obj.to_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {Path(a.out) / 'records.csv'} and schema.json")
    print(json.dumps(records.guidance().to_dict()["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
