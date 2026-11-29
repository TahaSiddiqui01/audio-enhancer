"""ffprobe / ffmpeg wrappers: probe, extract audio, mux back with video."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

AUDIO_ONLY_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}


class FFmpegNotFoundError(RuntimeError):
    pass


class MediaError(RuntimeError):
    pass


def check_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise FFmpegNotFoundError(
            f"Required tool(s) not found on PATH: {', '.join(missing)}. "
            "Install FFmpeg (e.g. the Gyan.dev full build on Windows) and ensure "
            "ffmpeg/ffprobe are on PATH."
        )


@dataclass
class StreamInfo:
    index: int
    codec_name: str
    sample_rate: int | None
    channels: int | None


@dataclass
class ProbeResult:
    duration: float
    audio_streams: list[StreamInfo]
    has_video: bool

    @property
    def has_audio(self) -> bool:
        return len(self.audio_streams) > 0


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(path: Path) -> ProbeResult:
    check_ffmpeg()
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise MediaError(f"ffprobe failed on {path}:\n{result.stderr.strip()}")

    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0.0))

    audio_streams: list[StreamInfo] = []
    has_video = False
    for s in data.get("streams", []):
        if s.get("codec_type") == "audio":
            audio_streams.append(
                StreamInfo(
                    index=s["index"],
                    codec_name=s.get("codec_name", ""),
                    sample_rate=int(s["sample_rate"]) if "sample_rate" in s else None,
                    channels=s.get("channels"),
                )
            )
        elif s.get("codec_type") == "video":
            # Video streams in audio containers (e.g. an embedded cover image) don't
            # count; real video has more than one frame. Treat any video stream as
            # "has video" for container purposes; the mux step still copies it as-is.
            has_video = True

    return ProbeResult(duration=duration, audio_streams=audio_streams, has_video=has_video)


def extract_audio(
    input_path: Path,
    output_wav: Path,
    audio_stream_index: int,
    sample_rate: int = 48000,
) -> None:
    """Extract one audio stream to mono WAV, float32, at `sample_rate`."""
    check_ffmpeg()
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-map", f"0:{audio_stream_index}",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_f32le",
        "-vn", "-sn",
        str(output_wav),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg audio extraction failed:\n{result.stderr.strip()}")


def mux_video(
    input_path: Path,
    enhanced_wav: Path,
    output_path: Path,
    audio_bitrate: str = "192k",
) -> None:
    """Copy the original video stream bit-identically, encode the enhanced audio, keep metadata."""
    check_ffmpeg()
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-i", str(enhanced_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", audio_bitrate,
        "-map_metadata", "0",
        str(output_path),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg mux failed:\n{result.stderr.strip()}")


def encode_audio_output(enhanced_wav: Path, output_path: Path) -> None:
    """Write the enhanced audio as the final output for an audio-only input."""
    check_ffmpeg()
    suffix = output_path.suffix.lower()
    cmd = ["ffmpeg", "-y", "-i", str(enhanced_wav)]
    if suffix in {".wav"}:
        cmd += ["-c:a", "pcm_s24le"]
    elif suffix in {".m4a", ".aac"}:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    elif suffix == ".mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
    elif suffix == ".flac":
        cmd += ["-c:a", "flac"]
    else:
        raise MediaError(f"Unsupported output audio extension: {suffix}")
    cmd += [str(output_path)]
    result = _run(cmd)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg audio encode failed:\n{result.stderr.strip()}")
