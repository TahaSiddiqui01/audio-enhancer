import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from audio_enhance import media


def test_check_ffmpeg_does_not_raise():
    media.check_ffmpeg()


def test_probe_audio_only_wav(make_tone_wav):
    wav = make_tone_wav(duration=1.5)
    result = media.probe(wav)
    assert result.has_audio
    assert not result.has_video
    assert len(result.audio_streams) == 1
    assert result.duration == pytest.approx(1.5, abs=0.02)


def test_probe_video_with_audio(make_tone_wav, make_test_video):
    wav = make_tone_wav(duration=1.0)
    video = make_test_video(wav)
    result = media.probe(video)
    assert result.has_audio
    assert result.has_video


def test_probe_video_without_audio(make_silent_video):
    video = make_silent_video(duration=1.0)
    result = media.probe(video)
    assert not result.has_audio
    assert result.has_video


def test_extract_audio_mono_float32_at_sample_rate(make_tone_wav, tmp_path: Path):
    wav = make_tone_wav(duration=2.0, sample_rate=44100, channels=2)
    out = tmp_path / "extracted.wav"
    media.extract_audio(wav, out, audio_stream_index=0, sample_rate=48000)

    info = sf.info(out)
    assert info.samplerate == 48000
    assert info.channels == 1
    assert info.duration == pytest.approx(2.0, abs=0.02)


def test_mux_video_is_bit_identical_and_keeps_duration(make_tone_wav, make_test_video, tmp_path: Path):
    wav = make_tone_wav(duration=1.0)
    video = make_test_video(wav)

    enhanced_wav = tmp_path / "enhanced.wav"
    sf.write(enhanced_wav, sf.read(wav)[0], 48000, subtype="FLOAT")

    out = tmp_path / "muxed.mp4"
    media.mux_video(video, enhanced_wav, out)

    def video_md5(path: Path) -> str:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"],
            check=False, capture_output=True, text=True,
        )
        return result.stdout.strip()

    assert video_md5(video) == video_md5(out)
    assert media.probe(out).duration == pytest.approx(media.probe(video).duration, abs=0.05)


@pytest.mark.parametrize("suffix", [".wav", ".mp3", ".m4a", ".flac"])
def test_encode_audio_output_formats(make_tone_wav, tmp_path: Path, suffix):
    wav = make_tone_wav(duration=1.0)
    out = tmp_path / f"out{suffix}"
    media.encode_audio_output(wav, out)
    assert out.exists()
    assert media.probe(out).duration == pytest.approx(1.0, abs=0.1)


def test_encode_audio_output_rejects_unsupported_extension(make_tone_wav, tmp_path: Path):
    wav = make_tone_wav(duration=1.0)
    out = tmp_path / "out.xyz"
    with pytest.raises(media.MediaError):
        media.encode_audio_output(wav, out)
