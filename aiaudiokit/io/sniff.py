"""Container format from the first bytes (magic numbers), before any decoder runs.

The file extension is never trusted: a decoder only ever sees bytes whose format was
recognised here and is on the allow-list, and ffmpeg is told that exact demuxer (it never
guesses, so playlists, concat lists and other indirections are never opened).
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["SNIFF_BYTES", "Sniffed", "sniff_format"]

#: Bytes needed by ``sniff_format`` (an Ogg first page with its codec id fits).
SNIFF_BYTES = 64

#: ISO-BMFF brands of still images (HEIF/AVIF), which are not audio.
_IMAGE_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"avif", b"avis")


class Sniffed(NamedTuple):
    """``format`` is ``None`` when unrecognised; ``codec`` when the first bytes name it."""

    format: str | None
    codec: str | None = None
    variant: str = ""


def _s(fmt: str | None, codec: str | None = None, variant: str = "") -> Sniffed:
    return Sniffed(fmt, codec, variant)


def mpeg_frame(head: bytes) -> Sniffed | None:
    """An MPEG audio (layer I-III) or ADTS AAC frame header at offset 0."""
    if len(head) < 4 or head[0] != 0xFF or (head[1] & 0xE0) != 0xE0:
        return None
    version = (head[1] >> 3) & 0x03
    layer = (head[1] >> 1) & 0x03
    if layer == 0:  # ADTS: sync 0xFFF, layer always 00
        if (head[1] & 0xF0) != 0xF0:
            return None
        rate_index = (head[2] >> 2) & 0x0F
        return _s("aac", "aac") if rate_index < 13 else None
    bitrate_index = (head[2] >> 4) & 0x0F
    rate_index = (head[2] >> 2) & 0x03
    if version == 1 or bitrate_index in (0, 15) or rate_index == 3:
        return None
    codec = {1: "mp3", 2: "mp2", 3: "mp1"}[layer]
    return _s("mp3", codec)


def sniff_format(head: bytes) -> Sniffed:
    """Recognise the container (``aiaudiokit.limits.FORMATS``) from the first bytes.

    Returns ``(format, codec_hint, variant)``: ``codec_hint`` when the first bytes name it
    (Ogg's first packet, MPEG layer); ``variant`` ``"rf64"`` for RF64/BW64 WAV files."""
    if len(head) < 4:
        return _s(None)
    if head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:12] == b"WAVE":
        return _s("wav", None, "" if head[:4] == b"RIFF" else "rf64")
    if head[:4] == b"fLaC":
        return _s("flac", "flac")
    if head[:4] == b"OggS":
        packet = head[28:]
        if packet.startswith(b"OpusHead"):
            return _s("ogg", "opus")
        if packet.startswith(b"\x01vorbis"):
            return _s("ogg", "vorbis")
        if packet.startswith(b"\x7fFLAC"):
            return _s("ogg", "flac")
        if packet.startswith(b"Speex   "):
            return _s("ogg", "speex")
        return _s("ogg")
    if head[:3] == b"ID3":
        return _s("mp3")
    if head[4:8] == b"ftyp":
        if head[8:12] in _IMAGE_BRANDS:
            return _s(None)
        return _s("mp4")
    if head[:4] == b"\x1aE\xdf\xa3":
        return _s("webm")
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return _s("aiff")
    if head.startswith(b"#!AMR"):
        return _s("amr", "amr_wb" if head.startswith(b"#!AMR-WB") else "amr_nb")
    if head[:4] == b"caff":
        return _s("caf")
    frame = mpeg_frame(head)
    return frame if frame is not None else _s(None)
