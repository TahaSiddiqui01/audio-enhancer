from pathlib import Path

import pytest
import soundfile as sf

from audio_enhance.config import ProcessConfig
from audio_enhance.stages.base import AudioBuffer, Context
from audio_enhance.stages.denoise import DenoiseStage

from .conftest import requires_denoise_env


def _load(path: Path) -> AudioBuffer:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return AudioBuffer(samples.T, sr)


@pytest.mark.slow
@requires_denoise_env
def test_denoise_stage_preserves_duration_and_sample_rate(make_tone_wav, tmp_path: Path):
    wav = make_tone_wav(duration=2.0, amplitude=0.3)
    audio = _load(wav)
    config = ProcessConfig(input_path=wav, output_path=tmp_path / "out.wav", device="auto")
    ctx = Context(config=config, work_dir=tmp_path)

    enhanced = DenoiseStage().process(audio, ctx)

    assert enhanced.num_frames == audio.num_frames
    assert enhanced.sample_rate == audio.sample_rate


@pytest.mark.slow
@requires_denoise_env
def test_full_pipeline_on_audio_file(make_tone_wav, tmp_path: Path):
    from audio_enhance import pipeline

    wav = make_tone_wav(duration=2.0, amplitude=0.3)
    out = tmp_path / "out.wav"
    config = ProcessConfig(input_path=wav, output_path=out, device="auto")

    report = pipeline.run(config)

    assert out.exists()
    assert report.stages_applied == ["denoise", "polish"]
    assert report.output_duration_seconds == pytest.approx(report.input_duration_seconds, abs=0.05)
    assert report.after.integrated_lufs > float("-inf")


def test_pipeline_refuses_to_overwrite_without_flag(make_tone_wav, tmp_path: Path):
    # Fails before any stage runs, so this does not need the denoise env.
    from audio_enhance import pipeline

    wav = make_tone_wav(duration=1.0, amplitude=0.3)
    out = tmp_path / "out.wav"
    out.write_bytes(b"not a real wav")

    config = ProcessConfig(input_path=wav, output_path=out, overwrite=False)
    with pytest.raises(FileExistsError):
        pipeline.run(config)


def test_pipeline_raises_on_input_with_no_audio(make_silent_video, tmp_path: Path):
    # Fails at the probe step, before any stage runs; no denoise env needed.
    from audio_enhance import media, pipeline

    video = make_silent_video(duration=1.0)
    config = ProcessConfig(input_path=video, output_path=tmp_path / "out.mp4")

    with pytest.raises(media.MediaError):
        pipeline.run(config)


def test_dereverb_on_raises_before_running_any_stage(make_tone_wav, tmp_path: Path):
    # No working dereverb candidate was found this phase (PLAN.md deviations);
    # --dereverb on must fail loudly and fast, not silently no-op. Raises
    # before any stage runs, so this does not need the denoise env.
    from audio_enhance import pipeline

    wav = make_tone_wav(duration=1.0, amplitude=0.3)
    config = ProcessConfig(input_path=wav, output_path=tmp_path / "out.wav", dereverb="on")

    with pytest.raises(RuntimeError, match="no working dereverb"):
        pipeline.run(config)


@pytest.mark.slow
@requires_denoise_env
@pytest.mark.parametrize("dereverb_mode", ["auto", "off"])
def test_dereverb_auto_and_off_report_skipped_status(make_tone_wav, tmp_path: Path, dereverb_mode):
    from audio_enhance import pipeline

    wav = make_tone_wav(duration=1.0, amplitude=0.3)
    config = ProcessConfig(
        input_path=wav, output_path=tmp_path / "out.wav", dereverb=dereverb_mode, speaker="off"
    )

    report = pipeline.run(config)

    assert "skipped" in report.dereverb_status


@pytest.mark.slow
@requires_denoise_env
def test_speaker_off_skips_the_stage_entirely(make_tone_wav, tmp_path: Path):
    from audio_enhance import pipeline

    wav = make_tone_wav(duration=1.0, amplitude=0.3)
    config = ProcessConfig(input_path=wav, output_path=tmp_path / "out.wav", speaker="off")

    report = pipeline.run(config)

    assert "speaker" not in report.stages_applied
    assert report.speaker_report is None


@pytest.mark.slow
@requires_denoise_env
@pytest.mark.parametrize("extension", [".wav", ".mp3", ".m4a"])
def test_video_input_with_audio_output_writes_only_audio(
    make_tone_wav, make_test_video, tmp_path: Path, extension
):
    from audio_enhance import media, pipeline

    video = make_test_video(make_tone_wav(duration=2.0, amplitude=0.3), name="video.mkv")
    out = tmp_path / f"enhanced{extension}"
    config = ProcessConfig(input_path=video, output_path=out, speaker="off")

    pipeline.run(config)

    result = media.probe(out)
    assert result.has_audio
    assert not result.has_video
