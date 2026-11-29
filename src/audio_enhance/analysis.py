"""Basic before/after metrics: integrated loudness and true peak, via ffmpeg's
ebur128 filter (accurate EBU R128 + true-peak measurement, no extra dependency).

Noise floor, SNR, clipping and reverb below are cheap DSP heuristics, not
measurements from a calibrated instrument or a trained model. They are
useful for a quick read and for the `auto` dereverb/speaker decisions, not
as ground truth -- PLAN.md Phase 2 explicitly asks for them to be labeled as
estimates, and every public name here ends in _estimate for that reason.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

_INTEGRATED_RE = re.compile(r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+|-inf)\s*LUFS", re.MULTILINE)
_TRUE_PEAK_RE = re.compile(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+)\s*dBFS", re.MULTILINE)

_EPS = 1e-10


class AnalysisError(RuntimeError):
    pass


@dataclass
class LoudnessStats:
    integrated_lufs: float
    true_peak_dbfs: float


@dataclass
class QualityEstimate:
    noise_floor_dbfs_estimate: float
    snr_db_estimate: float
    clipped_sample_ratio_estimate: float
    is_clipped_estimate: bool
    reverb_ms_estimate: float | None


def measure_loudness(wav_path: Path) -> LoudnessStats:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(wav_path),
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = result.stderr

    i_match = _INTEGRATED_RE.search(stderr)
    tp_match = _TRUE_PEAK_RE.search(stderr)
    if i_match is None or tp_match is None:
        raise AnalysisError(f"Could not parse ebur128 output:\n{stderr[-2000:]}")

    i_raw = i_match.group(1)
    integrated = float("-inf") if i_raw == "-inf" else float(i_raw)
    true_peak = float(tp_match.group(1))
    return LoudnessStats(integrated_lufs=integrated, true_peak_dbfs=true_peak)


def _frame_rms_dbfs(mono: np.ndarray, sr: int, frame_ms: float = 20.0, hop_ms: float = 10.0) -> np.ndarray:
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if len(mono) < frame:
        return np.array([20 * np.log10(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + _EPS)])

    windows = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop].astype(np.float32)
    rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1) + _EPS)
    return 20 * np.log10(rms + _EPS)


def estimate_noise_floor_and_snr(mono: np.ndarray, sr: int) -> tuple[float, float]:
    """Noise floor: a low percentile of short-term frame energy (assumes at
    least ~10% of the clip is quieter background). SNR: the gap between that
    and a high percentile, as a rough stand-in for "speech level". Both are
    heuristics, not a true noise/speech separation -- see module docstring."""
    frame_db = _frame_rms_dbfs(mono, sr)
    noise_floor = float(np.percentile(frame_db, 10))
    speech_level = float(np.percentile(frame_db, 95))
    snr = max(0.0, speech_level - noise_floor)
    return noise_floor, snr


def estimate_clipping(mono: np.ndarray, threshold: float = 0.999) -> tuple[float, bool]:
    ratio = float(np.mean(np.abs(mono) >= threshold))
    return ratio, ratio > 1e-4  # > ~0.01% of samples at/near full scale


def estimate_reverb_ms(mono: np.ndarray, sr: int) -> float | None:
    """Rough RT60-like estimate from how fast the envelope decays after loud
    transients (syllable onsets). This conflates speech's own amplitude decay
    with any real room decay, so treat it as a coarse heuristic, not a
    measurement -- returns None when too few usable transients are found to
    say anything. PLAN.md Phase 2: dereverb `auto` is gated on this estimate
    crossing a tested threshold."""
    hop_ms = 10.0
    frame_db = _frame_rms_dbfs(mono, sr, frame_ms=20.0, hop_ms=hop_ms)
    if len(frame_db) < 30:
        return None

    min_distance = max(1, int(200 / hop_ms))  # >=200ms apart
    peaks, _ = find_peaks(frame_db, prominence=15.0, distance=min_distance)

    decay_rates_db_per_s: list[float] = []
    tail_frames = int(250 / hop_ms)
    for peak in peaks:
        tail = frame_db[peak : peak + tail_frames]
        if len(tail) < tail_frames:
            continue
        t = np.arange(len(tail)) * (hop_ms / 1000)
        slope, _intercept = np.polyfit(t, tail, 1)
        if -400.0 <= slope <= -5.0:
            decay_rates_db_per_s.append(slope)

    if len(decay_rates_db_per_s) < 5:
        return None

    median_slope = float(np.median(decay_rates_db_per_s))
    rt60_ms = (60.0 / abs(median_slope)) * 1000
    return float(np.clip(rt60_ms, 0.0, 3000.0))


def estimate_quality(wav_path: Path) -> QualityEstimate:
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)

    noise_floor, snr = estimate_noise_floor_and_snr(mono, sr)
    clipped_ratio, is_clipped = estimate_clipping(mono)
    reverb_ms = estimate_reverb_ms(mono, sr)

    return QualityEstimate(
        noise_floor_dbfs_estimate=noise_floor,
        snr_db_estimate=snr,
        clipped_sample_ratio_estimate=clipped_ratio,
        is_clipped_estimate=is_clipped,
        reverb_ms_estimate=reverb_ms,
    )
