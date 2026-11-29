import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from dotenv import load_dotenv

load_dotenv()


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{result.stderr}")


@pytest.fixture
def make_tone_wav(tmp_path: Path):
    """Write a synthetic sine-tone WAV; no ffmpeg needed. Returns a factory."""

    def _make(
        name: str = "tone.wav",
        freq: float = 440.0,
        duration: float = 2.0,
        sample_rate: int = 48000,
        amplitude: float = 0.5,
        channels: int = 1,
    ) -> Path:
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        tone = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        samples = np.tile(tone[:, None], (1, channels))
        path = tmp_path / name
        sf.write(path, samples, sample_rate, subtype="FLOAT")
        return path

    return _make


@pytest.fixture
def make_test_video(tmp_path: Path):
    """Build a synthetic MP4 (lavfi test pattern + a given audio file) via ffmpeg."""

    def _make(audio_wav: Path, name: str = "video.mp4", size: str = "320x240", fps: int = 15) -> Path:
        info = sf.info(audio_wav)
        path = tmp_path / name
        _run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={info.duration}",
                "-i", str(audio_wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(path),
            ]
        )
        return path

    return _make


@pytest.fixture
def make_silent_video(tmp_path: Path):
    """Build a synthetic MP4 with a video stream and no audio stream at all."""

    def _make(name: str = "silent.mp4", duration: float = 2.0) -> Path:
        path = tmp_path / name
        _run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=15:duration={duration}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(path),
            ]
        )
        return path

    return _make


DENOISE_ENV_PYTHON = (
    Path(__file__).resolve().parents[1] / "envs" / "denoise" / ".venv" / "Scripts" / "python.exe"
)

requires_denoise_env = pytest.mark.skipif(
    not DENOISE_ENV_PYTHON.exists(),
    reason="envs/denoise/.venv not set up; see envs/denoise/requirements.txt",
)

SPEAKER_ENV_PYTHON = (
    Path(__file__).resolve().parents[1] / "envs" / "speaker" / ".venv" / "Scripts" / "python.exe"
)

requires_speaker_env = pytest.mark.skipif(
    not SPEAKER_ENV_PYTHON.exists(),
    reason="envs/speaker/.venv not set up; see envs/speaker/requirements.txt",
)

requires_hf_token = pytest.mark.skipif(
    os.environ.get("HF_TOKEN") is None,
    reason="HF_TOKEN not set; needed for the gated diarization model",
)
