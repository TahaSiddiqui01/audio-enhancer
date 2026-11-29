"""Settings and presets for a processing run."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Loaded once on import, from .env in the current working directory (or any
# parent). Never commit or log HF_TOKEN; see LICENSES.md and PLAN.md section 4.
load_dotenv()

Device = Literal["auto", "cuda", "cpu"]
Preset = Literal["natural", "strong"]
DereverbMode = Literal["auto", "on", "off"]
SpeakerMode = Literal["auto", "on", "off"]

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

PRESET_DEFAULTS: dict[Preset, dict[str, float]] = {
    "natural": {"denoise_strength": 0.7, "target_lufs": -16.0},
    "strong": {"denoise_strength": 0.95, "target_lufs": -14.0},
}

DEFAULT_OTHER_SPEAKER_ATTENUATION_DB = 25.0


def get_hf_token() -> str | None:
    return os.environ.get("HF_TOKEN")


@dataclass
class ProcessConfig:
    input_path: Path
    output_path: Path
    denoise_strength: float = 0.8
    target_lufs: float = -14.0
    preset: Preset = "natural"
    device: Device = "auto"
    dereverb: DereverbMode = "auto"
    speaker: SpeakerMode = "auto"
    speaker_sample: Path | None = None
    other_speaker_attenuation_db: float = DEFAULT_OTHER_SPEAKER_ATTENUATION_DB
    keep_intermediates: bool = False
    report_path: Path | None = None
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.denoise_strength <= 1.0):
            raise ValueError(f"denoise_strength must be in [0, 1], got {self.denoise_strength}")
        if self.other_speaker_attenuation_db < 0.0:
            raise ValueError(
                f"other_speaker_attenuation_db must be >= 0, got {self.other_speaker_attenuation_db}"
            )
