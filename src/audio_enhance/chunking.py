"""Runs a Stage over long audio in bounded, overlapping chunks with an
equal-power crossfade at each seam, so a stage's memory use does not grow
with input duration (PLAN.md section 6).

Measured need: DeepFilterNet3's peak GPU memory for one `enhance()` call
scales roughly linearly with input duration (~700 MB/minute on this RTX 2060
Super, measured 2026-11-29: 1 min -> 712 MB, 5 min -> 3484 MB, 10 min ->
6948 MB). A 30-minute file crashed outright (cuDNN execution failure from
the ~20 GB it tried to allocate) on this 8 GB card. Chunking keeps every
`stage.process()` call's input short enough to stay well under VRAM, however
long the whole file is.
"""

from __future__ import annotations

import numpy as np

from audio_enhance.stages.base import AudioBuffer, Context, Stage


def _chunk_bounds(num_frames: int, chunk_frames: int, overlap_frames: int) -> list[tuple[int, int]]:
    if num_frames <= chunk_frames:
        return [(0, num_frames)]

    hop = chunk_frames - overlap_frames
    bounds: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + chunk_frames, num_frames)
        # Don't leave a final sliver shorter than the overlap region;
        # fold it into this (the last) chunk instead.
        if num_frames - end < overlap_frames:
            end = num_frames
        bounds.append((start, end))
        if end >= num_frames:
            break
        start += hop
    return bounds


def _equal_power_crossfade(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    n = tail.shape[-1]
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    fade_out = np.cos(t) ** 2
    fade_in = np.sin(t) ** 2
    return tail * fade_out + head * fade_in


def run_chunked(
    stage: Stage,
    audio: AudioBuffer,
    ctx: Context,
    chunk_seconds: float,
    overlap_seconds: float,
) -> AudioBuffer:
    """Equivalent to stage.process(audio, ctx), but calls the stage once per
    chunk instead of once over the whole file. Chunk boundaries are blended
    with an equal-power crossfade so there's no audible seam. A file shorter
    than chunk_seconds is processed in one call, unchanged from before."""
    if overlap_seconds * 2 >= chunk_seconds:
        raise ValueError("overlap_seconds must be less than half of chunk_seconds")

    chunk_frames = int(chunk_seconds * audio.sample_rate)
    overlap_frames = int(overlap_seconds * audio.sample_rate)

    bounds = _chunk_bounds(audio.num_frames, chunk_frames, overlap_frames)
    if len(bounds) == 1:
        return stage.process(audio, ctx)

    out = np.zeros_like(audio.samples)
    finalized_end = 0
    for start, end in bounds:
        chunk = AudioBuffer(audio.samples[:, start:end].copy(), audio.sample_rate)
        processed = stage.process(chunk, ctx)
        if processed.samples.shape != chunk.samples.shape:
            raise RuntimeError(
                f"{stage.name} changed chunk shape: {chunk.samples.shape} -> {processed.samples.shape}"
            )

        if start == 0:
            out[:, :end] = processed.samples
        else:
            fade_frames = finalized_end - start  # == overlap_frames, by construction
            tail = out[:, start:finalized_end]
            head = processed.samples[:, :fade_frames]
            out[:, start:finalized_end] = _equal_power_crossfade(tail, head)
            out[:, finalized_end:end] = processed.samples[:, fade_frames:]
        finalized_end = end

    return AudioBuffer(out, audio.sample_rate)
