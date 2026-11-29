"""Builds and writes the before/after JSON report."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from audio_enhance.analysis import LoudnessStats


@dataclass
class Report:
    input_path: str
    output_path: str
    stages_applied: list[str]
    warnings: list[str]
    input_duration_seconds: float
    output_duration_seconds: float
    before: LoudnessStats
    after: LoudnessStats
    target_lufs: float
    processing_time_seconds: float
    dereverb_status: str = "skipped"
    speaker_report: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
