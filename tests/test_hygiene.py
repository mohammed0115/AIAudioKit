"""Repository hygiene: no recordings in git, no assistant or vendor names, no tags."""

from __future__ import annotations

import codecs
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "dist",
    "build",
}
# stored rot13 so this file does not match itself
_WORDS = [
    codecs.decode(w, "rot13")
    for w in ("pynhqr", "nauebcvp", "bcranv", "pb-nhguberq-ol", "pbcvybg", "trzvav")
]
_AUDIO = {
    ".wav",
    ".ogg",
    ".opus",
    ".mp3",
    ".m4a",
    ".flac",
    ".webm",
    ".aac",
    ".amr",
    ".aiff",
    ".caf",
}


def _files() -> list[Path]:
    return [
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and not (_SKIP_DIRS & set(p.relative_to(ROOT).parts))
        and not p.name.endswith(".egg-info")
    ]


def test_no_audio_files_in_the_tree() -> None:
    assert [p for p in _files() if p.suffix.lower() in _AUDIO] == []


def test_no_assistant_or_vendor_names() -> None:
    pattern = re.compile("|".join(_WORDS), re.IGNORECASE)
    hits = []
    for p in _files():
        if "egg-info" in str(p):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if pattern.search(text):
            hits.append(str(p.relative_to(ROOT)))
    assert hits == []
