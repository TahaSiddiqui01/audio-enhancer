from pathlib import Path

import pytest

from audio_enhance.config import PRESET_DEFAULTS, ProcessConfig


def test_presets_define_denoise_strength_and_target_lufs():
    for preset_values in PRESET_DEFAULTS.values():
        assert 0.0 <= preset_values["denoise_strength"] <= 1.0
        assert preset_values["target_lufs"] < 0.0


@pytest.mark.parametrize("bad_strength", [-0.1, 1.1])
def test_process_config_rejects_out_of_range_denoise_strength(bad_strength):
    with pytest.raises(ValueError):
        ProcessConfig(input_path=Path("in.wav"), output_path=Path("out.wav"), denoise_strength=bad_strength)


def test_process_config_accepts_boundary_strengths():
    for strength in (0.0, 1.0):
        ProcessConfig(input_path=Path("in.wav"), output_path=Path("out.wav"), denoise_strength=strength)
