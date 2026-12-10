#!/usr/bin/env python3
"""Score cached models against reference texts you keep outside this repository.

Put each recording next to a UTF-8 ``.txt`` of the same name (``clip.wav`` and
``clip.txt``) in one folder. About ten minutes, written down while you listen, is
enough to compare models. This tool prints word and character error rates, raw and
after Arabic normalisation. It does not copy the recordings or the text.

    python tools/dialect_eval.py /path/to/pairs
    python tools/dialect_eval.py /path/to/pairs --model small --model large-v3-turbo

Write the reference yourself: play the clip, type the words you hear, save the text
beside the audio, and leave that folder out of git.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aiaudiokit import AIAudioKitError
from aiaudiokit.dialect import evaluate_transcript
from aiaudiokit.longform import DEFAULT_SPEED, transcribe_long
from aiaudiokit.transcribe import DEFAULT_MODEL

_AUDIO = {".wav", ".ogg", ".opus", ".mp3", ".m4a", ".flac", ".webm", ".aac"}


def pairs_in(folder: Path) -> list[tuple[Path, Path]]:
    """Audio files that have a sibling ``.txt`` reference, in name order."""
    found: list[tuple[Path, Path]] = []
    if not folder.is_dir():
        return found
    for audio in sorted(folder.iterdir()):
        if not audio.is_file() or audio.suffix.lower() not in _AUDIO:
            continue
        reference = audio.with_suffix(".txt")
        if reference.is_file():
            found.append((audio, reference))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", help="folder of audio files and matching .txt references")
    ap.add_argument("--model", action="append", default=[], help="repeat to compare models")
    ap.add_argument("--language", default="ar", help="language code, or 'auto'")
    ap.add_argument("--speed", choices=("accurate", "balanced", "fast"), default=DEFAULT_SPEED)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--allow-download", action="store_true")
    a = ap.parse_args()
    pairs = pairs_in(Path(a.folder))
    if not pairs:
        print(f"no audio+.txt pairs in {a.folder}", file=sys.stderr)
        return 2
    models = a.model or [DEFAULT_MODEL]
    language = None if a.language == "auto" else a.language
    status = 0
    for model in models:
        wers: list[float] = []
        wers_n: list[float] = []
        print(f"== {model}")
        for audio, reference in pairs:
            try:
                transcript = transcribe_long(
                    str(audio),
                    model=model,
                    language=language,
                    speed=a.speed,
                    device=a.device,
                    compute_type=a.compute_type,
                    allow_download=a.allow_download,
                ).transcript
            except AIAudioKitError as exc:
                print(f"  {audio.name}: {exc.code}: {exc}", file=sys.stderr)
                status = 1
                continue
            scores = evaluate_transcript(reference.read_text(encoding="utf-8"), transcript.text)
            wers.append(scores.wer)
            wers_n.append(scores.wer_normalized)
            print(
                f"  {audio.name}: WER {scores.wer:.3f} ({scores.wer_normalized:.3f} normalised)"
                f"  CER {scores.cer:.3f} ({scores.cer_normalized:.3f} normalised)"
            )
        if wers:
            mean = sum(wers) / len(wers)
            mean_n = sum(wers_n) / len(wers_n)
            print(f"  mean WER {mean:.3f} ({mean_n:.3f} normalised) over {len(wers)} file(s)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
