from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_enhance.analysis import (
    estimate_clipping,
    estimate_noise_floor_and_snr,
    estimate_quality,
)


def test_bursty_tone_with_gaps_has_low_noise_floor_and_high_snr(make_tone_wav):
    # A continuous tone has no quiet frames at all, so the noise-floor
    # heuristic (a low percentile of frame energy) correctly reports the
    # tone's own level then, not silence -- it needs actual gaps to have
    # anything resembling a noise floor to find.
    burst = make_tone_wav(name="burst.wav", duration=1.0, amplitude=0.5)
    samples, sr = sf.read(burst, dtype="float32", always_2d=True)
    tone = samples.mean(axis=1)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    bursty = np.concatenate([tone, silence, tone, silence, tone])

    noise_floor, snr = estimate_noise_floor_and_snr(bursty, sr)

    assert noise_floor < -40.0
    assert snr > 20.0


def test_added_noise_raises_noise_floor(make_tone_wav, tmp_path: Path):
    clean_wav = make_tone_wav(name="clean.wav", duration=3.0, amplitude=0.5)
    samples, sr = sf.read(clean_wav, dtype="float32", always_2d=True)
    clean = samples.mean(axis=1)

    rng = np.random.default_rng(0)
    noisy = clean + 0.05 * rng.standard_normal(len(clean)).astype(np.float32)

    clean_floor, _ = estimate_noise_floor_and_snr(clean, sr)
    noisy_floor, _ = estimate_noise_floor_and_snr(noisy, sr)

    assert noisy_floor > clean_floor


def test_clipping_detected_on_hard_clipped_signal(make_tone_wav):
    wav = make_tone_wav(duration=1.0, amplitude=0.9)
    samples, _sr = sf.read(wav, dtype="float32", always_2d=True)
    mono = np.clip(samples.mean(axis=1) * 3.0, -1.0, 1.0)  # force heavy clipping

    ratio, is_clipped = estimate_clipping(mono)

    assert ratio > 0.1
    assert is_clipped is True


def test_clean_signal_not_flagged_as_clipped(make_tone_wav):
    wav = make_tone_wav(duration=1.0, amplitude=0.5)
    samples, _sr = sf.read(wav, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)

    ratio, is_clipped = estimate_clipping(mono)

    assert ratio == pytest.approx(0.0, abs=1e-6)
    assert is_clipped is False


def test_estimate_quality_runs_end_to_end_on_a_wav_file(make_tone_wav):
    wav = make_tone_wav(duration=2.0, amplitude=0.5)
    q = estimate_quality(wav)

    assert np.isfinite(q.noise_floor_dbfs_estimate)
    assert q.snr_db_estimate >= 0.0
    assert 0.0 <= q.clipped_sample_ratio_estimate <= 1.0
    assert isinstance(q.is_clipped_estimate, bool)
    # too short/too uniform a signal for the reverb heuristic to say anything
    assert q.reverb_ms_estimate is None or q.reverb_ms_estimate >= 0.0
