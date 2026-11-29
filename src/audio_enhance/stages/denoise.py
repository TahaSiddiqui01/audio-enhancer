"""Denoise stage. Runs DeepFilterNet3 as a subprocess in its own pinned
environment (see envs/denoise/), keeping this project's main environment on
current PyTorch. See envs/denoise/requirements.txt for why."""

from __future__ import annotations

import subprocess
from pathlib import Path

import soundfile as sf

from audio_enhance.stages.base import AudioBuffer, Context

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DENOISE_ENV_DIR = PROJECT_ROOT / "envs" / "denoise"
DENOISE_WORKER = DENOISE_ENV_DIR / "worker.py"


class DenoiseEnvironmentError(RuntimeError):
    pass


def _denoise_python() -> Path:
    venv = DENOISE_ENV_DIR / ".venv"
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.exists():
            return candidate
    raise DenoiseEnvironmentError(
        f"Denoise environment not found at {venv}. Set it up per "
        f"{DENOISE_ENV_DIR / 'requirements.txt'}."
    )


class DenoiseStage:
    name = "denoise"

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
        in_wav = ctx.work_dir / "denoise_in.wav"
        out_wav = ctx.work_dir / "denoise_out.wav"
        sf.write(in_wav, audio.samples.T, audio.sample_rate, subtype="FLOAT")

        cmd = [
            str(_denoise_python()),
            str(DENOISE_WORKER),
            str(in_wav),
            str(out_wav),
            "--strength", str(ctx.config.denoise_strength),
            "--device", ctx.config.device,
        ]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(f"Denoise stage failed:\n{result.stderr.strip()}")

        samples, sr = sf.read(out_wav, dtype="float32", always_2d=True)
        if sr != audio.sample_rate:
            raise RuntimeError(f"Denoise stage returned sample rate {sr}, expected {audio.sample_rate}")

        enhanced = AudioBuffer(samples.T, sr)
        if enhanced.num_frames != audio.num_frames:
            raise RuntimeError(
                f"Denoise stage changed frame count: {audio.num_frames} -> {enhanced.num_frames}"
            )

        in_wav.unlink(missing_ok=True)
        out_wav.unlink(missing_ok=True)
        return enhanced
