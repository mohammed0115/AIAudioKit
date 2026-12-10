"""Header facts without decoding: FLAC STREAMINFO, the Ogg identification packet and last
granule position, and tag presence for FLAC, Ogg, MP3 and MP4.

Every read is bounded (``MAX_HEADER_BYTES`` at the start, ``TAIL_BYTES`` at the end, at
most ``MAX_BLOCKS`` blocks or pages). Tags are reported as *kinds* (``vorbis_comment``,
``picture``, ``id3v2``, ``id3v1``, ``ape``, ``mp4_tags``); their values are never decoded or
returned. What it does not do: decode audio, or read durations of MP3/MP4/WebM (that is
``ffprobe``'s job, when it is installed).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO

from .sniff import mpeg_frame

__all__ = ["TECHNICAL_KEYS", "HeaderFacts", "flac_facts", "mp3_facts", "mp4_tags", "ogg_facts"]

#: Bytes read from the start of a file for its headers, at most.
MAX_HEADER_BYTES = 1 << 20
#: Bytes read from the end of a file (last Ogg page, ID3v1/APE tags), at most.
TAIL_BYTES = 1 << 16
#: FLAC metadata blocks or Ogg pages walked, at most.
MAX_BLOCKS = 1024
#: Bytes of an MP4 ``moov`` box searched for tag boxes, at most.
MAX_MOOV_BYTES = 16 << 20


@dataclass(frozen=True)
class HeaderFacts:
    """What the headers say; ``None`` where they do not say it."""

    codec: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    bits: int | None = None
    duration_s: float | None = None
    metadata: tuple[str, ...] = ()


def _read(fh: BinaryIO, offset: int, n: int) -> bytes:
    fh.seek(offset)
    return fh.read(n)


def flac_facts(fh: BinaryIO, size: int) -> HeaderFacts | None:
    """STREAMINFO and tag blocks of a native FLAC file; ``None`` when malformed."""
    pos = 4
    info: HeaderFacts | None = None
    kinds: set[str] = set()
    for _ in range(MAX_BLOCKS):
        hdr = _read(fh, pos, 4)
        if len(hdr) < 4:
            return None
        last, btype = hdr[0] & 0x80, hdr[0] & 0x7F
        length = int.from_bytes(hdr[1:4], "big")
        if pos + 4 + length > size:
            return None
        if btype == 0:
            body = fh.read(34)
            if length < 34 or len(body) < 34:
                return None
            bits64 = int.from_bytes(body[10:18], "big")
            rate = bits64 >> 44
            channels = ((bits64 >> 41) & 0x7) + 1
            bps = ((bits64 >> 36) & 0x1F) + 1
            total = bits64 & ((1 << 36) - 1)
            info = HeaderFacts(
                codec="flac",
                sample_rate=rate or None,
                channels=channels,
                bits=bps,
                duration_s=(total / rate) if (rate and total) else None,
            )
        elif btype == 4:
            if _tagged(_comment_keys(fh.read(min(length, 1 << 16)), 0)):
                kinds.add("vorbis_comment")
        elif btype == 6:
            kinds.add("picture")
        pos += 4 + length
        if last:
            break
    if info is None:
        return None
    return HeaderFacts(
        info.codec,
        info.sample_rate,
        info.channels,
        info.bits,
        info.duration_s,
        tuple(sorted(kinds)),
    )


def _ogg_pages(data: bytes) -> list[tuple[int, int, int, list[bytes], bool]]:
    """``(serial, header_type, granule, segments, complete)`` of the pages in ``data``."""
    pages: list[tuple[int, int, int, list[bytes], bool]] = []
    pos = 0
    while len(pages) < MAX_BLOCKS:
        pos = data.find(b"OggS", pos)
        if pos < 0 or pos + 27 > len(data):
            break
        htype = data[pos + 5]
        granule = struct.unpack("<q", data[pos + 6 : pos + 14])[0]
        serial = struct.unpack("<I", data[pos + 14 : pos + 18])[0]
        nseg = data[pos + 26]
        table = data[pos + 27 : pos + 27 + nseg]
        body = pos + 27 + nseg
        segs, off = [], body
        for lace in table:
            segs.append(data[off : off + lace])
            off += lace
        complete = len(table) == nseg and off <= len(data)
        pages.append((serial, htype, granule, segs, complete))
        pos = max(off, pos + 4)
    return pages


def _packets(pages: list[tuple[int, int, int, list[bytes], bool]], serial: int) -> list[bytes]:
    """The first packets of one logical stream (lacing values of 255 continue a packet)."""
    out: list[bytes] = []
    cur = b""
    for s, _h, _g, segs, _c in pages:
        if s != serial:
            continue
        for body in segs:
            cur += body
            if len(body) < 255:
                out.append(cur)
                cur = b""
            if len(out) >= 2:
                return out
    if cur:
        out.append(cur)
    return out


#: Tag keys that only name the encoding software (not people, places or devices).
TECHNICAL_KEYS = frozenset({"encoder", "tsse"})


def _comment_keys(packet: bytes, prefix: int) -> set[str]:
    """Lower-cased keys (text before ``=``) of a Vorbis comment block; values are skipped."""
    keys: set[str] = set()
    if len(packet) < prefix + 4:
        return keys
    vlen = struct.unpack("<I", packet[prefix : prefix + 4])[0]
    at = prefix + 4 + vlen
    if at + 4 > len(packet):
        return keys
    count = struct.unpack("<I", packet[at : at + 4])[0]
    at += 4
    for _ in range(min(count, 256)):
        if at + 4 > len(packet):
            keys.add("?")  # comments run past what was read: assume a real tag
            break
        n = struct.unpack("<I", packet[at : at + 4])[0]
        head = packet[at + 4 : at + 4 + min(n, 64)]
        keys.add(head.split(b"=", 1)[0].decode("ascii", "replace").lower())
        at += 4 + n
    return keys


def _tagged(keys: set[str]) -> bool:
    return bool(keys - TECHNICAL_KEYS)


def ogg_facts(fh: BinaryIO, size: int) -> HeaderFacts | None:
    """Codec, rate, channels and duration of the first logical stream of an Ogg file (Opus
    decodes at 48 kHz, which is the rate reported); ``None`` when malformed."""
    head = _read(fh, 0, min(size, MAX_HEADER_BYTES))
    pages = _ogg_pages(head)
    if not pages:
        return None
    serial = pages[0][0]
    packets = _packets(pages, serial)
    if not packets:
        return None
    first = packets[0]
    kinds: set[str] = set()
    pre_skip = 0
    if first.startswith(b"OpusHead") and len(first) >= 19:
        codec, channels, rate = "opus", first[9], 48000
        pre_skip = struct.unpack("<H", first[10:12])[0]
        tags = packets[1] if len(packets) > 1 else b""
        if tags.startswith(b"OpusTags") and _tagged(_comment_keys(tags, 8)):
            kinds.add("vorbis_comment")
    elif first.startswith(b"\x01vorbis") and len(first) >= 16:
        codec, channels = "vorbis", first[11]
        rate = struct.unpack("<I", first[12:16])[0]
        tags = packets[1] if len(packets) > 1 else b""
        if tags.startswith(b"\x03vorbis") and _tagged(_comment_keys(tags, 7)):
            kinds.add("vorbis_comment")
    elif first.startswith(b"\x7fFLAC") and len(first) >= 13 + 18:
        bits64 = int.from_bytes(first[13 + 10 : 13 + 18], "big")
        codec, rate, channels = "flac", bits64 >> 44, ((bits64 >> 41) & 0x7) + 1
        for block in packets[1:]:  # FLAC-in-Ogg: one metadata block per header packet
            if len(block) < 4:
                break
            block_type = block[0] & 0x7F
            if block_type == 4 and _tagged(_comment_keys(block, 4)):
                kinds.add("vorbis_comment")
            elif block_type == 6:
                kinds.add("picture")
            if block[0] & 0x80:  # last metadata block
                break
    else:
        return HeaderFacts(codec=None)
    tail = _read(fh, max(0, size - TAIL_BYTES), TAIL_BYTES)
    last = [g for s, _h, g, _sg, _c in _ogg_pages(tail) if s == serial and g >= 0]
    duration = None
    if last and rate:
        samples = last[-1] - pre_skip
        duration = samples / rate if samples > 0 else None
    return HeaderFacts(
        codec=codec,
        sample_rate=int(rate) or None,
        channels=int(channels) or None,
        duration_s=duration,
        metadata=tuple(sorted(kinds)),
    )


def _syncsafe(b: bytes) -> int:
    return (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]


def mp3_facts(fh: BinaryIO, size: int) -> HeaderFacts:
    """Tag kinds of an MPEG audio file (``id3v2`` at the start unless it only names the
    encoder, ``picture`` for an attached picture, ``id3v1`` and ``ape`` at the end) and the
    layer of the first frame after the ID3v2 tag."""
    kinds: set[str] = set()
    head = _read(fh, 0, 10)
    first = 0
    if len(head) == 10 and head[:3] == b"ID3":
        version, tag_size = head[3], _syncsafe(head[6:10])
        first = 10 + tag_size
        body = _read(fh, 10, min(tag_size, MAX_HEADER_BYTES))
        at, frames = 0, 0
        while at + 10 <= len(body) and frames < MAX_BLOCKS:
            fid = body[at : at + 4]
            if not fid.strip(b"\0"):
                break
            raw = body[at + 4 : at + 8]
            n = _syncsafe(raw) if version >= 4 else struct.unpack(">I", raw)[0]
            name = fid.decode("ascii", "replace").lower()
            if name == "apic":
                kinds.add("picture")
            elif name not in TECHNICAL_KEYS:
                kinds.add("id3v2")
            at += 10 + n
            frames += 1
    frame = mpeg_frame(_read(fh, first, 4))
    tail = _read(fh, max(0, size - 4096), 4096)
    if len(tail) >= 128 and tail[-128:-125] == b"TAG":
        kinds.add("id3v1")
    if b"APETAGEX" in tail:
        kinds.add("ape")
    return HeaderFacts(codec=frame.codec if frame else None, metadata=tuple(sorted(kinds)))


#: MP4 boxes inside ``udta`` that are structure or only name the encoding tool.
_MP4_PLAIN = frozenset({b"meta", b"hdlr", b"ilst", b"free", b"skip", b"\xa9too"})
_MP4_CONTAINERS = frozenset({b"moov", b"trak", b"mdia", b"minf", b"udta", b"meta", b"ilst"})


def _mp4_leaves(data: bytes, inside_udta: bool, depth: int, out: set[bytes]) -> None:
    """Box types found below a ``udta`` box (bounded depth and count)."""
    pos = 0
    count = 0
    while pos + 8 <= len(data) and depth < 8 and count < MAX_BLOCKS:
        size, kind = struct.unpack(">I", data[pos : pos + 4])[0], data[pos + 4 : pos + 8]
        header = 8
        if size == 1 and pos + 16 <= len(data):
            size, header = struct.unpack(">Q", data[pos + 8 : pos + 16])[0], 16
        elif size == 0:
            size = len(data) - pos
        if size < header:
            return
        body = data[pos + header : pos + size]
        if inside_udta:
            out.add(kind)
        if kind in _MP4_CONTAINERS:
            if kind == b"meta":
                body = body[4:]  # full box: version and flags
            _mp4_leaves(body, inside_udta or kind == b"udta", depth + 1, out)
        pos += size
        count += 1


def mp4_tags(fh: BinaryIO, size: int) -> tuple[str, ...]:
    """``("mp4_tags",)`` when the ``moov`` box holds user data (``udta``: iTunes-style tags,
    recorder location, titles) beyond the encoding tool's name; ``()`` otherwise."""
    pos = 0
    for _ in range(MAX_BLOCKS):
        hdr = _read(fh, pos, 16)
        if len(hdr) < 8:
            return ()
        box_size, box_type = struct.unpack(">I", hdr[:4])[0], hdr[4:8]
        header = 8
        if box_size == 1 and len(hdr) >= 16:
            box_size, header = struct.unpack(">Q", hdr[8:16])[0], 16
        elif box_size == 0:
            box_size = size - pos
        if box_size < header:
            return ()
        if box_type == b"moov":
            body = _read(fh, pos + header, min(box_size - header, MAX_MOOV_BYTES))
            found: set[bytes] = set()
            _mp4_leaves(body, False, 0, found)
            return ("mp4_tags",) if found - _MP4_PLAIN else ()
        pos += box_size
        if pos >= size:
            return ()
    return ()
