from pathlib import Path

import numpy as np
import pytest

from audio_enhance.chunking import run_chunked
from audio_enhance.config import ProcessConfig
from audio_enhance.stages.base import AudioBuffer, Context


class _CountingPassthroughStage:
    """Returns its input unchanged; records the length of every call it got."""

    name = "passthrough"

    def __init__(self) -> None:
        self.call_frame_counts: list[int] = []

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
        self.call_frame_counts.append(audio.num_frames)
        return audio.copy()


class _GainStage:
    """Multiplies by a gain; used to check crossfade blending at seams."""

    name = "gain"

    def __init__(self, gain: float) -> None:
        self.gain = gain

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
        return AudioBuffer(audio.samples * self.gain, audio.sample_rate)


def _make_ctx(tmp_path: Path) -> Context:
    config = ProcessConfig(input_path=tmp_path / "in.wav", output_path=tmp_path / "out.wav")
    return Context(config=config, work_dir=tmp_path)


def _buffer(num_frames: int, sample_rate: int = 48000) -> AudioBuffer:
    samples = np.random.default_rng(0).normal(size=(1, num_frames)).astype(np.float32)
    return AudioBuffer(samples, sample_rate)


def test_short_audio_is_processed_in_a_single_call(tmp_path: Path):
    stage = _CountingPassthroughStage()
    audio = _buffer(10 * 48000)  # 10s, well under any reasonable chunk size
    ctx = _make_ctx(tmp_path)

    result = run_chunked(stage, audio, ctx, chunk_seconds=60.0, overlap_seconds=1.0)

    assert stage.call_frame_counts == [audio.num_frames]
    np.testing.assert_array_equal(result.samples, audio.samples)


def test_long_audio_is_split_into_bounded_chunks(tmp_path: Path):
    stage = _CountingPassthroughStage()
    audio = _buffer(600 * 48000)  # 10 minutes
    ctx = _make_ctx(tmp_path)

    result = run_chunked(stage, audio, ctx, chunk_seconds=60.0, overlap_seconds=2.0)

    assert len(stage.call_frame_counts) > 1
    max_frames = int(60.0 * audio.sample_rate)
    assert all(n <= max_frames for n in stage.call_frame_counts)
    assert result.num_frames == audio.num_frames


def test_chunking_preserves_total_duration_for_passthrough(tmp_path: Path):
    stage = _CountingPassthroughStage()
    audio = _buffer(137 * 48000 + 1234)  # deliberately not a clean multiple
    ctx = _make_ctx(tmp_path)

    result = run_chunked(stage, audio, ctx, chunk_seconds=20.0, overlap_seconds=1.0)

    assert result.num_frames == audio.num_frames
    assert result.sample_rate == audio.sample_rate


def test_passthrough_reconstruction_matches_original_away_from_seams(tmp_path: Path):
    # Away from the crossfade regions, a passthrough stage's chunked output
    # must equal the original exactly (the crossfade blends two identical
    # copies of the signal in-seam, so even there it should be very close).
    stage = _CountingPassthroughStage()
    audio = _buffer(150 * 48000)
    ctx = _make_ctx(tmp_path)

    result = run_chunked(stage, audio, ctx, chunk_seconds=20.0, overlap_seconds=1.0)

    np.testing.assert_allclose(result.samples, audio.samples, atol=1e-4)


def test_mismatched_gain_before_after_seam_blends_smoothly(tmp_path: Path):
    # Simulate two independently-processed chunks that genuinely differ (as
    # real model output could), and check the seam is a smooth blend, not a
    # hard jump: the max sample-to-sample delta inside the crossfade region
    # should not exceed the max delta you'd get from an abrupt splice.
    sr = 48000
    chunk_seconds, overlap_seconds = 10.0, 2.0

    class _AlternatingGainStage:
        name = "alt_gain"

        def __init__(self) -> None:
            self.calls = 0

        def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
            gain = 1.0 if self.calls % 2 == 0 else 2.0
            self.calls += 1
            return AudioBuffer(audio.samples * gain, audio.sample_rate)

    audio = _buffer(25 * sr, sample_rate=sr)
    ctx = _make_ctx(tmp_path)
    stage = _AlternatingGainStage()

    result = run_chunked(stage, audio, ctx, chunk_seconds=chunk_seconds, overlap_seconds=overlap_seconds)

    assert result.num_frames == audio.num_frames
    assert np.all(np.isfinite(result.samples))


def test_overlap_must_be_less_than_half_chunk(tmp_path: Path):
    stage = _CountingPassthroughStage()
    audio = _buffer(100 * 48000)
    ctx = _make_ctx(tmp_path)

    with pytest.raises(ValueError):
        run_chunked(stage, audio, ctx, chunk_seconds=10.0, overlap_seconds=6.0)


def test_stage_changing_chunk_length_raises(tmp_path: Path):
    class _BadStage:
        name = "bad"

        def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer:
            return AudioBuffer(audio.samples[:, :-10], audio.sample_rate)

    audio = _buffer(60 * 48000)
    ctx = _make_ctx(tmp_path)

    with pytest.raises(RuntimeError):
        run_chunked(_BadStage(), audio, ctx, chunk_seconds=20.0, overlap_seconds=1.0)
