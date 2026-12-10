"""Which optional package groups and external tools are available right now, without
importing or running them.

Packages are looked up with ``importlib.util.find_spec`` (located, not executed) and tools
with ``shutil.which``, so listing capabilities never loads an optional backend. Answers are
not cached: something installed while a session runs is seen on the next call.
"""

from __future__ import annotations

import importlib.util

from ..io.ffmpeg import ffmpeg_path, ffprobe_path

__all__ = ["EXTRA_PACKAGES", "extra_installed", "installed_extras", "tools_found"]

#: Optional group name -> import names of the packages it needs (all must be found). The
#: core install (numpy) needs no group.
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "transcribe": ("faster_whisper",),
}


def _found(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def extra_installed(extra: str | None) -> bool:
    """Whether every package of ``extra`` can be imported (``None`` is always true)."""
    if extra is None:
        return True
    packages = EXTRA_PACKAGES.get(extra)
    if packages is None:
        return False
    return all(_found(p) for p in packages)


def installed_extras() -> dict[str, bool]:
    """``{extra: installed}`` for every group in ``EXTRA_PACKAGES``."""
    return {extra: extra_installed(extra) for extra in sorted(EXTRA_PACKAGES)}


def tools_found() -> dict[str, bool]:
    """``{"ffmpeg": found, "ffprobe": found}``: ffmpeg decodes every format but WAV; ffprobe
    gives header facts of MP3/MP4/WebM files to the index."""
    return {"ffmpeg": ffmpeg_path() is not None, "ffprobe": ffprobe_path() is not None}
