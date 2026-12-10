"""Safe loading: sniffing, WAV decoding, limits, corrupt input, ffmpeg path, tags."""

from __future__ import annotations

import os
import pickle
import stat
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

import aiaudiokit as aak
from aiaudiokit.errors import ERROR_CODES

from .conftest import needs_ffmpeg, needs_ffprobe
from .synth import encode, sine, speechlike, write_wav

# ---- WAV in Python ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "tol"), [(8, 1 / 128), (16, 1 / 32768), (24, 2**-23), (32, 2**-31)]
)
def test_pcm_bit_depths_decode_exactly(tmp_path: Path, bits: int, tol: float) -> None:
    x = sine(440, 0.2, 8000, amp=0.7)
    clip = aak.load_audio(write_wav(tmp_path / "a.wav", x, 8000, bits=bits))
    assert clip.decoder == "builtin"
    assert clip.codec == ("pcm_u8" if bits == 8 else f"pcm_s{bits}le")
    assert clip.bits == bits
    assert clip.samples.dtype == np.float32
    assert clip.samples.shape == (1600, 1)
    assert np.max(np.abs(clip.samples[:, 0] - x)) <= tol + 1e-6


@pytest.mark.parametrize("bits", [-32, -64])
def test_float_wav_kept_as_stored(tmp_path: Path, bits: int) -> None:
    x = np.stack([sine(300, 0.1, 16000), -sine(300, 0.1, 16000) * 0.5], axis=1)
    clip = aak.load_audio(write_wav(tmp_path / "f.wav", x, 16000, bits=bits))
    assert clip.codec == f"pcm_f{-bits}le"
    assert clip.channels == 2
    np.testing.assert_allclose(clip.samples, x.astype(np.float32), atol=1e-7)


def test_bytes_input_and_clip_fields(speech_wav: Path) -> None:
    data = speech_wav.read_bytes()
    clip = aak.load_audio(data)
    assert clip.source_bytes == len(data)
    assert clip.format == "wav"
    assert clip.duration_s == pytest.approx(4.0)
    d = clip.to_dict()
    assert "samples" not in d
    assert d["frames"] == 64000


def test_wav_with_odd_chunks_and_info_tag(tmp_path: Path) -> None:
    junk = b"junk" + struct.pack("<I", 3) + b"abc\0"
    info = b"LIST" + struct.pack("<I", 12) + b"INFOINAM\0\0\0\0"
    clip = aak.load_audio(
        write_wav(tmp_path / "t.wav", sine(200, 0.1), 16000, extra_chunks=junk + info)
    )
    assert clip.metadata_present == ("riff_info",)


# ---- sniffing and refusals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "fmt", "codec"),
    [
        (b"RIFF\0\0\0\0WAVEfmt ", "wav", None),
        (b"RF64\xff\xff\xff\xffWAVEds64", "wav", None),
        (b"fLaC\0\0\0\x22", "flac", "flac"),
        (b"OggS" + b"\0" * 24 + b"OpusHead\x01\x01", "ogg", "opus"),
        (b"OggS" + b"\0" * 24 + b"\x01vorbis\0\0", "ogg", "vorbis"),
        (b"ID3\x04\0\0\0\0\0\0", "mp3", None),
        (b"\xff\xfb\x90\x64", "mp3", "mp3"),
        (b"\xff\xf1\x50\x80", "aac", "aac"),
        (b"\0\0\0\x20ftypM4A \0\0\0\0", "mp4", None),
        (b"\x1aE\xdf\xa3\x01\0\0\0", "webm", None),
        (b"FORM\0\0\0\0AIFF", "aiff", None),
        (b"#!AMR\n", "amr", "amr_nb"),
        (b"caff\0\x01\0\0", "caf", None),
    ],
)
def test_sniff_table(head: bytes, fmt: str, codec: str | None) -> None:
    s = aak.sniff_format(head)
    assert s.format == fmt
    assert s.codec == codec


@pytest.mark.parametrize(
    "head",
    [
        b"",
        b"abc",
        b"\x89PNG\r\n\x1a\n",
        b"RIFF\0\0\0\0AVI ",
        b"\0\0\0\x18ftypheic",
        b"%PDF-1.7",
        b"\xff\xff\xff\xff",
    ],
)
def test_sniff_refuses_non_audio(head: bytes) -> None:
    assert aak.sniff_format(head).format is None


def test_extension_is_not_trusted(tmp_path: Path) -> None:
    p = tmp_path / "x.wav"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 100)
    with pytest.raises(aak.UnrecognisedFormatError) as e:
        aak.load_audio(p)
    assert e.value.code == "load.unrecognised"


def test_allow_list(speech_wav: Path) -> None:
    lim = aak.LoadLimits(allowed_formats=frozenset({"flac"}))
    with pytest.raises(aak.UnsupportedFormatError):
        aak.load_audio(speech_wav, limits=lim)


def test_bad_limits_are_refused() -> None:
    with pytest.raises(aak.InvalidParameterError):
        aak.LoadLimits(max_bytes=0)
    with pytest.raises(aak.InvalidParameterError):
        aak.LoadLimits(allowed_formats=frozenset({"midi"}))
    with pytest.raises(aak.InvalidParameterError):
        aak.LoadLimits(min_sample_rate=50_000, max_sample_rate=40_000)


# ---- corrupt and truncated ----------------------------------------------------------------


def test_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "e.wav"
    p.write_bytes(b"")
    with pytest.raises(aak.CorruptAudioError):
        aak.load_audio(p)


def test_truncated_wav_is_refused(speech_wav: Path, tmp_path: Path) -> None:
    data = speech_wav.read_bytes()
    p = tmp_path / "half.wav"
    p.write_bytes(data[: len(data) // 2])
    with pytest.raises(aak.CorruptAudioError, match="truncated"):
        aak.load_audio(p)


@pytest.mark.parametrize(
    "body",
    [
        b"WAVE",  # no chunks at all
        b"WAVEdata" + struct.pack("<I", 4) + b"\0\0\0\0",  # data without fmt
        b"WAVEfmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16),
        b"WAVEfmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 0, 8000, 0, 0, 16),
        b"WAVEfmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 2, 8000, 16000, 3, 16),
        b"WAVEfmt " + struct.pack("<I", 999) + b"\0" * 16,
    ],
)
def test_malformed_wav_headers(tmp_path: Path, body: bytes) -> None:
    p = tmp_path / "m.wav"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    with pytest.raises(aak.CorruptAudioError):
        aak.load_audio(p)


def test_nan_in_float_wav_is_refused(tmp_path: Path) -> None:
    x = sine(100, 0.05)
    x[10] = np.nan
    with pytest.raises(aak.CorruptAudioError):
        aak.load_audio(write_wav(tmp_path / "n.wav", x, 16000, bits=-32))


def test_not_a_file(tmp_path: Path) -> None:
    with pytest.raises(aak.AudioLoadError):
        aak.load_audio(tmp_path)
    with pytest.raises(aak.AudioLoadError):
        aak.load_audio(tmp_path / "missing.wav")


# ---- limits -------------------------------------------------------------------------------


def test_limits_bytes_duration_channels_rate(speech_wav: Path, tmp_path: Path) -> None:
    size = speech_wav.stat().st_size
    aak.load_audio(speech_wav, limits=aak.LoadLimits(max_bytes=size))
    with pytest.raises(aak.AudioTooLargeError) as e:
        aak.load_audio(speech_wav, limits=aak.LoadLimits(max_bytes=size - 1))
    assert (e.value.limit_name, e.value.limit_value, e.value.observed_value) == (
        "max_bytes",
        size - 1,
        size,
    )
    aak.load_audio(speech_wav, limits=aak.LoadLimits(max_duration_s=4.0))
    with pytest.raises(aak.AudioTooLargeError, match="max_duration_s"):
        aak.load_audio(speech_wav, limits=aak.LoadLimits(max_duration_s=3.99))
    with pytest.raises(aak.AudioTooLargeError, match="max_sample_rate"):
        aak.load_audio(speech_wav, limits=aak.LoadLimits(max_sample_rate=15999))
    with pytest.raises(aak.AudioTooLargeError, match="min_sample_rate"):
        aak.load_audio(speech_wav, limits=aak.LoadLimits(min_sample_rate=16001))
    stereo = write_wav(tmp_path / "s.wav", np.zeros((100, 3)), 16000)
    with pytest.raises(aak.AudioTooLargeError, match="max_channels"):
        aak.load_audio(stereo, limits=aak.LoadLimits(max_channels=2))
    with pytest.raises(aak.AudioTooLargeError, match="max_decoded_bytes"):
        aak.load_audio(speech_wav, limits=aak.LoadLimits(max_decoded_bytes=64000 * 4 - 1))


def test_header_bomb_is_refused_before_decoding(tmp_path: Path) -> None:
    """A tiny file whose header declares an absurd sample rate / channel count."""
    fmt = struct.pack("<HHIIHH", 1, 1, 4_000_000_000, 8, 2, 16)
    body = b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 2) + b"\0\0"
    p = tmp_path / "bomb.wav"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    with pytest.raises(aak.AudioTooLargeError):
        aak.load_audio(p)


# ---- errors -------------------------------------------------------------------------------


def test_error_codes_unique_and_pickle() -> None:
    assert len(ERROR_CODES) == len(set(ERROR_CODES))
    err = aak.AudioTooLargeError(
        "x", limit_name="max_bytes", limit_value=1, observed_value=2, unit="bytes"
    )
    back = pickle.loads(pickle.dumps(err))
    assert (back.code, back.limit_name, back.observed_value) == (
        "limit.audio_too_large",
        "max_bytes",
        2,
    )
    assert isinstance(back, aak.AudioLoadError)


def test_from_array_validation() -> None:
    clip = aak.AudioClip.from_array(np.zeros(10, dtype=np.int16), 8000)
    assert clip.samples.dtype == np.float32
    assert clip.channels == 1
    for bad in (np.zeros((0, 1)), np.zeros((2, 2, 2)), np.array(["a"]), np.array([np.inf])):
        with pytest.raises(aak.InvalidAudioError):
            aak.AudioClip.from_array(bad, 8000)
    with pytest.raises(aak.InvalidAudioError):
        aak.AudioClip.from_array(np.zeros(4), 0)


# ---- ffmpeg formats -----------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("suffix", "args", "fmt", "codec", "rate"),
    [
        (".ogg", ("-c:a", "libopus", "-b:a", "24k"), "ogg", "opus", 48000),
        (".ogg", ("-c:a", "libvorbis"), "ogg", "vorbis", 16000),
        (".mp3", ("-c:a", "libmp3lame", "-b:a", "64k"), "mp3", "mp3", 16000),
        (".m4a", ("-c:a", "aac", "-b:a", "48k"), "mp4", "aac", 16000),
        (".flac", (), "flac", "flac", 16000),
        (".webm", ("-c:a", "libopus"), "webm", "opus", 48000),
    ],
)
def test_ffmpeg_formats(
    speech_wav: Path,
    tmp_path: Path,
    suffix: str,
    args: tuple[str, ...],
    fmt: str,
    codec: str,
    rate: int,
) -> None:
    src = encode(speech_wav, tmp_path / f"c{suffix}", *args, "-map_metadata", "-1")
    clip = aak.load_audio(src)
    assert (clip.format, clip.decoder, clip.sample_rate) == (fmt, "ffmpeg", rate)
    if fmt not in ("mp4", "webm") or os.environ.get("AIAUDIOKIT_FFPROBE") != "":
        assert clip.codec in (codec, None)
    assert clip.duration_s == pytest.approx(4.0, abs=0.08)
    assert clip.metadata_present == ()
    from_bytes = aak.load_audio(src.read_bytes())
    assert from_bytes.frames == clip.frames


@needs_ffmpeg
@pytest.mark.parametrize(
    ("suffix", "codec", "kind"),
    [
        (".ogg", "libopus", "vorbis_comment"),
        (".oga", "flac", "vorbis_comment"),
        (".mp3", "libmp3lame", "id3v2"),
        (".flac", "flac", "vorbis_comment"),
    ],
)
def test_tags_reported_as_kinds_only(
    speech_wav: Path, tmp_path: Path, suffix: str, codec: str, kind: str
) -> None:
    marker = "PrivateMarker1234"
    out = tmp_path / f"t{suffix}"
    src = encode(speech_wav, out, "-c:a", codec, "-metadata", f"title={marker}")
    clip = aak.load_audio(src)
    assert kind in clip.metadata_present
    report = aak.analyze_audio(src)
    assert marker not in report.to_json()
    assert any(f.code == "input.metadata_present" for f in report.quality.findings)


@needs_ffmpeg
def test_encoder_only_tag_is_not_reported(speech_wav: Path, tmp_path: Path) -> None:
    src = encode(speech_wav, tmp_path / "plain.ogg", "-c:a", "libopus")  # ffmpeg writes ENCODER=
    assert aak.load_audio(src).metadata_present == ()


@needs_ffmpeg
def test_truncated_and_garbage_compressed_files(speech_wav: Path, tmp_path: Path) -> None:
    src = encode(speech_wav, tmp_path / "c.mp3", "-c:a", "libmp3lame")
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"ID3\x03\0\0\0\0\0\0" + os.urandom(64))
    with pytest.raises(aak.AudioLoadError):
        aak.load_audio(bad)
    ogg = encode(speech_wav, tmp_path / "c.ogg", "-c:a", "libopus")
    cut = tmp_path / "cut.ogg"
    cut.write_bytes(ogg.read_bytes()[:200])
    with pytest.raises(aak.AudioLoadError):
        aak.load_audio(cut)
    assert aak.load_audio(src).frames > 0


@needs_ffmpeg
def test_decompression_guard_stops_ffmpeg(speech_wav: Path, tmp_path: Path) -> None:
    src = encode(speech_wav, tmp_path / "c.flac")
    with pytest.raises(aak.AudioTooLargeError) as e:
        aak.load_audio(src, limits=aak.LoadLimits(max_decoded_bytes=100_000))
    assert e.value.limit_name == "max_decoded_bytes"


@needs_ffmpeg
def test_duration_limit_on_ffmpeg_path(speech_wav: Path, tmp_path: Path) -> None:
    src = encode(speech_wav, tmp_path / "c.mp3")
    with pytest.raises(aak.AudioTooLargeError, match="max_duration_s"):
        aak.load_audio(src, limits=aak.LoadLimits(max_duration_s=2.0))


def test_missing_ffmpeg_is_reported(
    speech_wav: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flac = tmp_path / "x.flac"
    flac.write_bytes(
        b"fLaC"
        + bytes([0x80, 0, 0, 34])
        + b"\0" * 10
        + bytes([0x03, 0xE8, 0x00, 0x00])
        + b"\0" * 20
    )
    monkeypatch.setenv("AIAUDIOKIT_FFMPEG", str(tmp_path / "no-such-ffmpeg"))
    with pytest.raises(aak.DecoderMissingError) as e:
        aak.load_audio(flac)
    assert e.value.code == "decode.tool_missing"
    assert aak.load_audio(speech_wav).decoder == "builtin"  # WAV needs no tool


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell script as fake decoder")
def test_decoder_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "slow-ffmpeg"
    fake.write_text("#!/bin/sh\nsleep 5\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    ogg = tmp_path / "x.ogg"
    ogg.write_bytes(b"OggS" + b"\0" * 24 + b"OpusHead" + b"\0" * 40)
    monkeypatch.setenv("AIAUDIOKIT_FFMPEG", str(fake))
    monkeypatch.setenv("AIAUDIOKIT_FFPROBE", str(tmp_path / "none"))
    with pytest.raises(aak.DecodeTimeoutError) as e:
        aak.load_audio(ogg, limits=aak.LoadLimits(decode_timeout_s=0.5))
    assert e.value.code == "limit.decode_timeout"


# ---- probe --------------------------------------------------------------------------------


def test_probe_wav_header_only(speech_wav: Path) -> None:
    p = aak.probe_audio(speech_wav)
    assert (p.format, p.codec, p.sample_rate, p.channels, p.method) == (
        "wav",
        "pcm_s16le",
        16000,
        1,
        "header",
    )
    assert p.duration_s == pytest.approx(4.0)


@needs_ffmpeg
def test_probe_flac_and_ogg_in_python(
    speech_wav: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flac = encode(speech_wav, tmp_path / "c.flac")
    ogg = encode(speech_wav, tmp_path / "c.ogg", "-c:a", "libopus")
    monkeypatch.setenv("AIAUDIOKIT_FFPROBE", str(tmp_path / "none"))  # Python headers only
    pf = aak.probe_audio(flac)
    assert (pf.codec, pf.sample_rate, pf.channels, pf.method) == ("flac", 16000, 1, "header")
    assert pf.duration_s == pytest.approx(4.0, abs=0.01)
    po = aak.probe_audio(ogg)
    assert (po.codec, po.sample_rate, po.method) == ("opus", 48000, "header")
    assert po.duration_s == pytest.approx(4.0, abs=0.03)


@needs_ffmpeg
@needs_ffprobe
def test_probe_mp3_with_ffprobe(speech_wav: Path, tmp_path: Path) -> None:
    p = aak.probe_audio(encode(speech_wav, tmp_path / "c.mp3"))
    assert (p.format, p.sample_rate, p.method) == ("mp3", 16000, "ffprobe")
    assert p.duration_s == pytest.approx(4.0, abs=0.1)


def test_speechlike_generator_is_deterministic() -> None:
    np.testing.assert_array_equal(speechlike(1.0, seed=3), speechlike(1.0, seed=3))
