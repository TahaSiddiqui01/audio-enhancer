import pytest

from audio_enhance.analysis import measure_loudness


def test_measure_loudness_true_peak_matches_known_amplitude(make_tone_wav):
    # amplitude 0.5 -> sample peak -6.02 dBFS; a 2s 440Hz sine's true peak
    # measurement should land close to its sample peak.
    wav = make_tone_wav(duration=2.0, amplitude=0.5)
    stats = measure_loudness(wav)
    assert stats.true_peak_dbfs == pytest.approx(-6.0, abs=0.5)


def test_measure_loudness_integrated_is_finite_and_negative(make_tone_wav):
    wav = make_tone_wav(duration=2.0, amplitude=0.5)
    stats = measure_loudness(wav)
    assert stats.integrated_lufs < 0.0
    assert stats.integrated_lufs > -70.0


def test_measure_loudness_louder_tone_has_higher_integrated_loudness(make_tone_wav):
    quiet = make_tone_wav(name="quiet.wav", duration=2.0, amplitude=0.1)
    loud = make_tone_wav(name="loud.wav", duration=2.0, amplitude=0.8)
    assert measure_loudness(loud).integrated_lufs > measure_loudness(quiet).integrated_lufs
