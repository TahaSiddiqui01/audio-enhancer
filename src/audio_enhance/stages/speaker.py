"""Speaker stage. Diarizes the audio and attenuates every speaker other
than the main one, with smooth fades (never a hard mute). Runs as a
subprocess in its own environment (see envs/speaker/) since pyannote.audio
and speechbrain pull a large dependency tree that would otherwise bloat the
main environment.

Without --speaker-sample, the speaker with the most total speech time is
treated as main. When a sample is given but no diarized speaker matches it
confidently, the audio is left untouched rather than guessing (PLAN.md
Phase 2: "When the match is uncertain, keep the audio").
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from audio_enhance.config import DIARIZATION_MODEL, get_hf_token
from audio_enhance.stages.base import AudioBuffer, Context

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPEAKER_ENV_DIR = PROJECT_ROOT / "envs" / "speaker"
SPEAKER_WORKER = SPEAKER_ENV_DIR / "worker.py"


class SpeakerEnvironmentError(RuntimeError):
    pass


def _speaker_python() -> Path:
    venv = SPEAKER_ENV_DIR / ".venv"
    for candidate in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if candidate.exists():
            return candidate
    raise SpeakerEnvironmentError(
        f"Speaker environment not found at {venv}. Set it up per "
        f"{SPEAKER_ENV_DIR / 'requirements.txt'}."
    )


def is_speaker_env_ready() -> bool:
    try:
        _speaker_python()
        return True
    except SpeakerEnvironmentError:
        return False


def estimate_speaker_count(wav_path: Path) -> int | None:
    """Best-effort speaker count via diarization, for the `analyze` command.
    Returns None rather than raising when the prerequisites aren't met or the
    attempt fails -- `analyze` is meant to be a quick, always-available look,
    and a missing HF_TOKEN or unaccepted gated model shouldn't break it."""
    if get_hf_token() is None or not is_speaker_env_ready():
        return None

    with tempfile.TemporaryDirectory(prefix="audio-enhance-speaker-count-") as tmp:
        out_wav = Path(tmp) / "out.wav"
        segments_json = Path(tmp) / "segments.json"
        cmd = [
            str(_speaker_python()),
            str(SPEAKER_WORKER),
            str(wav_path),
            str(out_wav),
            str(segments_json),
            "--device", "auto",
            "--model", DIARIZATION_MODEL,
        ]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 or not segments_json.exists():
            return None
        return json.loads(segments_json.read_text(encoding="utf-8"))["num_speakers_detected"]


class SpeakerStage:
    name = "speaker"

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
        in_wav = ctx.work_dir / "speaker_in.wav"
        out_wav = ctx.work_dir / "speaker_out.wav"
        segments_json = ctx.work_dir / "speaker_segments.json"
        sf.write(in_wav, audio.samples.T, audio.sample_rate, subtype="FLOAT")

        cmd = [
            str(_speaker_python()),
            str(SPEAKER_WORKER),
            str(in_wav),
            str(out_wav),
            str(segments_json),
            "--attenuation-db", str(ctx.config.other_speaker_attenuation_db),
            "--device", ctx.config.device,
            "--model", DIARIZATION_MODEL,
        ]
        if ctx.config.speaker_sample is not None:
            cmd += ["--speaker-sample", str(ctx.config.speaker_sample)]

        result = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(f"Speaker stage failed:\n{result.stderr.strip()}")

        samples, sr = sf.read(out_wav, dtype="float32", always_2d=True)
        if sr != audio.sample_rate:
            raise RuntimeError(f"Speaker stage returned sample rate {sr}, expected {audio.sample_rate}")

        enhanced = AudioBuffer(samples.T, sr)
        if enhanced.num_frames != audio.num_frames:
            raise RuntimeError(
                f"Speaker stage changed frame count: {audio.num_frames} -> {enhanced.num_frames}"
            )

        ctx.speaker_report = json.loads(segments_json.read_text(encoding="utf-8"))

        in_wav.unlink(missing_ok=True)
        out_wav.unlink(missing_ok=True)
        segments_json.unlink(missing_ok=True)
        return enhanced
