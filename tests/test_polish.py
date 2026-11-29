from pathlib import Path

import pytest
import soundfile as sf

from audio_enhance.analysis import measure_loudness
from audio_enhance.config import ProcessConfig
from audio_enhance.stages.base import AudioBuffer, Context
from audio_enhance.stages.polish import PolishStage


def _load(path: Path) -> AudioBuffer:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return AudioBuffer(samples.T, sr)


def test_polish_reaches_target_loudness_and_peak_ceiling(make_tone_wav, tmp_path: Path):
    wav = make_tone_wav(duration=3.0, amplitude=0.1)  # quiet input, needs boosting
    audio = _load(wav)

    config = ProcessConfig(
        input_path=wav, output_path=tmp_path / "out.wav", target_lufs=-16.0
    )
    ctx = Context(config=config, work_dir=tmp_path)

    enhanced = PolishStage().process(audio, ctx)

    assert enhanced.num_frames == audio.num_frames
    assert enhanced.sample_rate == audio.sample_rate

    out_wav = tmp_path / "check.wav"
    sf.write(out_wav, enhanced.samples.T, enhanced.sample_rate, subtype="FLOAT")
    stats = measure_loudness(out_wav)

    assert stats.integrated_lufs == pytest.approx(-16.0, abs=1.0)
    assert stats.true_peak_dbfs <= -1.0 + 0.2


def test_polish_preserves_duration_for_odd_length_input(make_tone_wav, tmp_path: Path):
    wav = make_tone_wav(duration=1.0001, amplitude=0.3)
    audio = _load(wav)
    config = ProcessConfig(input_path=wav, output_path=tmp_path / "out.wav")
    ctx = Context(config=config, work_dir=tmp_path)

    enhanced = PolishStage().process(audio, ctx)
    assert enhanced.num_frames == audio.num_frames
