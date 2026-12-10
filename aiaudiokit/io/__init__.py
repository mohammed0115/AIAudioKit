"""Safe loading: format sniffing, bounded header parsing, WAV in Python, ffmpeg for the rest."""

from .ffmpeg import INSTALL_HINT, ffmpeg_path, ffprobe_path
from .loader import AudioClip, AudioProbe, AudioSource, load_audio, probe_audio
from .sniff import SNIFF_BYTES, Sniffed, sniff_format

__all__ = [
    "INSTALL_HINT",
    "SNIFF_BYTES",
    "AudioClip",
    "AudioProbe",
    "AudioSource",
    "Sniffed",
    "ffmpeg_path",
    "ffprobe_path",
    "load_audio",
    "probe_audio",
    "sniff_format",
]
