"""Core stage interface. Every stage returns audio with the same duration
and alignment as its input; a stage that resamples internally must return
audio back at the context's sample rate."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from audio_enhance.config import ProcessConfig


@dataclass
class AudioBuffer:
    samples: np.ndarray  # float32, shape (channels, frames)
    sample_rate: int

    def __post_init__(self) -> None:
        if self.samples.ndim != 2:
            raise ValueError(f"samples must be 2D (channels, frames), got shape {self.samples.shape}")
        if self.samples.dtype != np.float32:
            self.samples = self.samples.astype(np.float32)

    @property
    def num_channels(self) -> int:
        return self.samples.shape[0]

    @property
    def num_frames(self) -> int:
        return self.samples.shape[1]

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.sample_rate

    def copy(self) -> AudioBuffer:
        return AudioBuffer(self.samples.copy(), self.sample_rate)


@dataclass
class Context:
    config: ProcessConfig
    work_dir: Path
    stages_applied: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    speaker_report: dict | None = None


@runtime_checkable
class Stage(Protocol):
    name: str

    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer: ...
