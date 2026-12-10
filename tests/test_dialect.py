"""Arabic normalisation and word/character error rates. No audio, no model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from aiaudiokit.dialect import evaluate_transcript, normalize_arabic

ROOT = Path(__file__).resolve().parent.parent


def test_arabic_fold_keeps_other_letters() -> None:
    assert normalize_arabic("أإآٱ") == "اااا"
    assert normalize_arabic("مدرسة") == "مدرسه"
    assert normalize_arabic("إلى") == "الي"
    assert normalize_arabic("مـرحبا") == "مرحبا"
    assert normalize_arabic("مَرْحَبًا") == "مرحبا"
    assert normalize_arabic("  مرحبا   بكم ") == "مرحبا بكم"
    assert normalize_arabic("مرحبا.") == "مرحبا."


def test_error_rates_raw_and_normalised() -> None:
    same = evaluate_transcript("مرحبا بكم", "مرحبا بكم")
    assert (same.wer, same.cer, same.wer_normalized) == (0.0, 0.0, 0.0)
    one = evaluate_transcript("واحد اثنان", "واحد ثلاثة")
    assert one.wer == 0.5
    assert one.reference_words == 2
    assert one.hypothesis_words == 2
    folded = evaluate_transcript("مدرسة", "مدرسه")
    assert folded.wer == 1.0
    assert folded.wer_normalized == 0.0
    assert folded.cer_normalized == 0.0
    empty = evaluate_transcript("", "")
    assert empty.wer == 0.0
    assert evaluate_transcript("", "كلمة").wer == 1.0
    assert evaluate_transcript("كلمة", "").wer == 1.0
    text = folded.guidance().summary
    assert "WER" in text
    assert folded.to_dict()["wer_normalized"] == 0.0


def test_dialect_tool_refuses_an_empty_folder(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "dialect_eval.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2
    assert "pairs" in done.stderr
