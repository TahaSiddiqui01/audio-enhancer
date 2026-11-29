"""Polish stage: high-pass, gentle EQ, de-esser, compressor, two-pass loudness
normalization, true-peak limiter. Runs as one ffmpeg filter graph via subprocess,
since ffmpeg already implements EBU R128 loudness and a lookahead limiter correctly.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_enhance.stages.base import AudioBuffer, Context

# -1 dBTP as a linear amplitude limit for alimiter.
TRUE_PEAK_LIMIT_LINEAR = 10 ** (-1.0 / 20)

_PRE_LOUDNORM_CHAIN = (
    "highpass=f=80,"
    "equalizer=f=300:width_type=o:w=1:g=-2,"
    "equalizer=f=3500:width_type=o:w=1:g=1.5,"
    "deesser=i=0.3:m=0.5:f=0.5,"
    "acompressor=threshold=0.1:ratio=2:attack=5:release=60:makeup=1"
)

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _measure_loudnorm(in_wav: Path, target_lufs: float) -> dict[str, str]:
    filt = f"{_PRE_LOUDNORM_CHAIN},loudnorm=I={target_lufs}:TP=-1.0:LRA=11:print_format=json"
    cmd = ["ffmpeg", "-y", "-i", str(in_wav), "-af", filt, "-f", "null", "-"]
    result = _run(cmd)
    match = _LOUDNORM_JSON_RE.search(result.stderr)
    if match is None:
        raise MediaError(f"Could not parse loudnorm measurement from ffmpeg output:\n{result.stderr[-2000:]}")
    return json.loads(match.group(0))


def _apply(in_wav: Path, out_wav: Path, target_lufs: float, stats: dict[str, str], sample_rate: int) -> None:
    filt = (
        f"{_PRE_LOUDNORM_CHAIN},"
        f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true,"
        f"alimiter=limit={TRUE_PEAK_LIMIT_LINEAR:.6f}:level=false:attack=5:release=50"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(in_wav),
        "-af", filt,
        "-ar", str(sample_rate),
        "-c:a", "pcm_f32le",
        str(out_wav),
    ]
    result = _run(cmd)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg polish stage failed:\n{result.stderr.strip()}")


class PolishStage:
    name = "polish"

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
        in_wav = ctx.work_dir / "polish_in.wav"
        out_wav = ctx.work_dir / "polish_out.wav"
        sf.write(in_wav, audio.samples.T, audio.sample_rate, subtype="FLOAT")

        target_lufs = ctx.config.target_lufs
        stats = _measure_loudnorm(in_wav, target_lufs)
        _apply(in_wav, out_wav, target_lufs, stats, audio.sample_rate)

        samples, sr = sf.read(out_wav, dtype="float32", always_2d=True)
        enhanced = AudioBuffer(samples.T, sr)
        if enhanced.num_frames != audio.num_frames:
            diff = enhanced.num_frames - audio.num_frames
            if abs(diff) <= int(0.05 * audio.sample_rate):
                # ffmpeg's filter chain can shift length by a few ms; pad or trim
                # to keep the pipeline's "same duration" contract exact.
                if diff > 0:
                    enhanced = AudioBuffer(enhanced.samples[:, : audio.num_frames], sr)
                else:
                    pad = np.zeros((enhanced.num_channels, -diff), dtype="float32")
                    enhanced = AudioBuffer(np.concatenate([enhanced.samples, pad], axis=1), sr)
            else:
                raise MediaError(
                    f"Polish stage changed frame count beyond tolerance: "
                    f"{audio.num_frames} -> {enhanced.num_frames}"
                )

        in_wav.unlink(missing_ok=True)
        out_wav.unlink(missing_ok=True)
        return enhanced
