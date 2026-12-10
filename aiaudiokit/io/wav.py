"""A strict, bounded RIFF/WAVE reader in pure Python and numpy.

Reads the chunk list (at most ``MAX_CHUNKS`` chunks, every size checked against the file
size), the ``fmt `` chunk (PCM, IEEE float, WAVE_FORMAT_EXTENSIBLE) and the position of the
``data`` chunk; decodes PCM 8 (unsigned), 16, 24, 32-bit and float 32/64 to float32 in
[-1, 1) (float data as stored). Other codecs inside WAV (A-law, mu-law, ADPCM, GSM, MP3)
are reported by name and decoded by ffmpeg instead. Tag chunks are reported by kind only;
their contents are never read.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

from ..errors import CorruptAudioError

__all__ = ["MAX_CHUNKS", "WavInfo", "decode_pcm", "read_wav_info"]

#: Chunks walked, at most (a hostile file cannot make the walk long).
MAX_CHUNKS = 4096
_FMT_PCM = 0x0001
_FMT_FLOAT = 0x0003
_FMT_EXTENSIBLE = 0xFFFE
_CODEC_NAMES = {
    0x0002: "adpcm_ms",
    0x0006: "pcm_alaw",
    0x0007: "pcm_mulaw",
    0x0011: "adpcm_ima_wav",
    0x0031: "gsm_ms",
    0x0055: "mp3",
}
#: Chunk id -> metadata kind reported (presence only).
_TAG_CHUNKS = {
    b"LIST": "riff_info",
    b"id3 ": "id3v2",
    b"ID3 ": "id3v2",
    b"bext": "broadcast_extension",
    b"iXML": "ixml",
    b"_PMX": "xmp",
}


@dataclass(frozen=True)
class WavInfo:
    """What the header says. ``frames`` is ``data_size // block_align``."""

    format_tag: int
    channels: int
    sample_rate: int
    bits: int
    block_align: int
    data_offset: int
    data_size: int
    codec: str
    metadata: tuple[str, ...]

    @property
    def frames(self) -> int:
        return self.data_size // self.block_align if self.block_align else 0

    @property
    def builtin(self) -> bool:
        """Whether ``decode_pcm`` can decode this stream (else ffmpeg is needed)."""
        if self.format_tag == _FMT_PCM:
            return self.bits in (8, 16, 24, 32)
        return self.format_tag == _FMT_FLOAT and self.bits in (32, 64)


def _codec(tag: int, bits: int) -> str:
    if tag == _FMT_PCM:
        return "pcm_u8" if bits == 8 else f"pcm_s{bits}le"
    if tag == _FMT_FLOAT:
        return f"pcm_f{bits}le"
    return _CODEC_NAMES.get(tag, f"wav_tag_0x{tag:04x}")


def read_wav_info(fh: BinaryIO, size: int, *, streamed: bool = False) -> WavInfo:
    """Walk the chunks of a RIFF/WAVE file of ``size`` bytes open in ``fh``.

    ``streamed``: the file was written to a pipe, so the RIFF and ``data`` sizes may be 0 or
    0xFFFFFFFF; the data then runs to the end. Raises ``CorruptAudioError`` for anything
    malformed (truncated data, missing ``fmt `` or ``data``, impossible sizes)."""
    fh.seek(0)
    head = fh.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise CorruptAudioError("not a RIFF/WAVE header")
    fmt: tuple[int, int, int, int, int] | None = None
    data_offset = data_size = -1
    kinds: list[str] = []
    pos = 12
    for _ in range(MAX_CHUNKS):
        if pos + 8 > size:
            break
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            break
        cid, csize = hdr[:4], struct.unpack("<I", hdr[4:])[0]
        body = pos + 8
        if cid == b"data":
            remaining = size - body
            if streamed and (csize in (0, 0xFFFFFFFF) or csize > remaining):
                csize = remaining
            if csize > remaining:
                raise CorruptAudioError(
                    f"truncated: the data chunk declares {csize} bytes, {remaining} are present"
                )
            data_offset, data_size = body, csize
        elif cid == b"fmt ":
            if csize < 16 or body + csize > size:
                raise CorruptAudioError("bad fmt chunk")
            raw = fh.read(min(csize, 40))
            tag, channels, rate, _byte_rate, align, bits = struct.unpack("<HHIIHH", raw[:16])
            if tag == _FMT_EXTENSIBLE:
                if len(raw) < 40:
                    raise CorruptAudioError("bad WAVE_FORMAT_EXTENSIBLE fmt chunk")
                tag = struct.unpack("<H", raw[24:26])[0]
            fmt = (tag, channels, rate, align, bits)
        elif cid in _TAG_CHUNKS:
            kinds.append(_TAG_CHUNKS[cid])
        if body + csize > size and cid != b"data":
            if data_offset >= 0:
                break  # a damaged trailing chunk after the audio: ignore it
            raise CorruptAudioError(f"chunk {cid!r} runs past the end of the file")
        pos = body + csize + (csize & 1)
    if fmt is None:
        raise CorruptAudioError("no fmt chunk")
    if data_offset < 0:
        raise CorruptAudioError("no data chunk")
    tag, channels, rate, align, bits = fmt
    if channels <= 0 or rate <= 0 or align <= 0:
        raise CorruptAudioError("fmt chunk with zero channels, sample rate or block size")
    if tag in (_FMT_PCM, _FMT_FLOAT) and align != channels * ((bits + 7) // 8):
        raise CorruptAudioError("fmt chunk: block size does not match channels and bit depth")
    return WavInfo(
        format_tag=tag,
        channels=channels,
        sample_rate=rate,
        bits=bits,
        block_align=align,
        data_offset=data_offset,
        data_size=data_size,
        codec=_codec(tag, bits),
        metadata=tuple(sorted(set(kinds))),
    )


def decode_pcm(data: bytes, info: WavInfo) -> npt.NDArray[np.float32]:
    """The ``data`` chunk bytes as float32 ``(frames, channels)``; a partial last frame is
    dropped. Integer PCM is scaled to [-1, 1); float data is kept as stored."""
    n = (len(data) // info.block_align) * info.block_align
    raw = memoryview(data)[:n]
    bits = info.bits
    out: npt.NDArray[np.float32]
    if info.format_tag == _FMT_FLOAT:
        dtype = "<f4" if bits == 32 else "<f8"
        out = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    elif bits == 8:
        out = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif bits == 16:
        out = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        out = v.astype(np.float32) / float(1 << 23)
    elif bits == 32:
        out = (np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    else:  # guarded by WavInfo.builtin
        raise CorruptAudioError(f"unsupported PCM bit depth {bits}")
    return out.reshape(-1, info.channels)
