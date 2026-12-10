"""Word and character error rates, with an Arabic normalisation pass.

The raw scores use the text as it is. The normalised scores fold alef forms, taa
marbuta, alef maqsura, tatweel and diacritics first, so a spelling difference that is
only orthography is not counted as an error. This module does not import another kit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .guidance import Guidance, build_guidance, summary_text

__all__ = ["TranscriptScores", "evaluate_transcript", "normalize_arabic"]

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")
_SPACES = re.compile(r"\s+")


def _squash(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def normalize_arabic(text: str) -> str:
    """Fold the Arabic letters that dialects and models spell in more than one way.

    Alef forms become a plain alef, ``ة`` becomes ``ه``, ``ى`` becomes ``ي``, and
    tatweel and diacritics are removed."""
    folded = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ـ", "")
    )
    return _SPACES.sub(" ", _DIACRITICS.sub("", folded)).strip()


@dataclass(frozen=True)
class TranscriptScores:
    """Raw and normalised word and character error rates of one hypothesis."""

    wer: float
    cer: float
    wer_normalized: float
    cer_normalized: float
    reference_words: int
    hypothesis_words: int

    def guidance(self) -> Guidance:
        return build_guidance(
            summary_text(
                "evaluate",
                wer=self.wer,
                cer=self.cer,
                wer_n=self.wer_normalized,
                cer_n=self.cer_normalized,
            )
        )

    def to_dict(self) -> dict[str, float | int | dict[str, object]]:
        return {
            "wer": self.wer,
            "cer": self.cer,
            "wer_normalized": self.wer_normalized,
            "cer_normalized": self.cer_normalized,
            "reference_words": self.reference_words,
            "hypothesis_words": self.hypothesis_words,
            "guidance": self.guidance().to_dict(),
        }


def evaluate_transcript(reference: str, hypothesis: str) -> TranscriptScores:
    """WER and CER of ``hypothesis`` against ``reference``, raw and Arabic-normalised.

    An empty reference scores 0 when the hypothesis is also empty, and 1 otherwise.
    """
    raw_ref, raw_hyp = _squash(reference), _squash(hypothesis)
    norm_ref, norm_hyp = normalize_arabic(reference), normalize_arabic(hypothesis)
    return TranscriptScores(
        wer=_rate(raw_ref.split(), raw_hyp.split()),
        cer=_rate(list(raw_ref), list(raw_hyp)),
        wer_normalized=_rate(norm_ref.split(), norm_hyp.split()),
        cer_normalized=_rate(list(norm_ref), list(norm_hyp)),
        reference_words=len(raw_ref.split()),
        hypothesis_words=len(raw_hyp.split()),
    )


def _rate(reference: list[str], hypothesis: list[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _edits(reference, hypothesis) / len(reference)


def _edits(reference: list[str], hypothesis: list[str]) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(hypothesis, start=1):
            cost = 0 if left == right else 1
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]
