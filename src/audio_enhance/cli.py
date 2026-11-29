from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import typer

from audio_enhance import media, pipeline
from audio_enhance.analysis import estimate_quality, measure_loudness
from audio_enhance.config import (
    PRESET_DEFAULTS,
    DereverbMode,
    Device,
    Preset,
    ProcessConfig,
    SpeakerMode,
)
from audio_enhance.stages.speaker import estimate_speaker_count

# Windows consoles often default to a legacy codepage (e.g. cp1252) that cannot
# encode arbitrary Unicode file paths; fall back to replacement instead of
# crashing on an otherwise-successful run.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

app = typer.Typer(add_completion=False)


@app.command()
def process(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input audio or video file"),
    output: Path = typer.Option(..., "-o", "--output", help="Output file path"),
    denoise_strength: float | None = typer.Option(
        None, "--denoise-strength", min=0.0, max=1.0, help="0..1, limits attenuation [default: preset]"
    ),
    target_lufs: float | None = typer.Option(
        None, "--target-lufs", help="Integrated loudness of the output [default: preset]"
    ),
    preset: Preset = typer.Option("natural", "--preset", help="Bundled settings"),
    device: Device = typer.Option("auto", "--device", help="Device for ML stages"),
    dereverb: DereverbMode = typer.Option(
        "auto", "--dereverb", help="No working implementation yet; 'on' raises, 'auto'/'off' skip"
    ),
    speaker: SpeakerMode = typer.Option(
        "auto", "--speaker", help="Diarize and attenuate non-main speakers"
    ),
    speaker_sample: Path | None = typer.Option(
        None, "--speaker-sample", exists=True, readable=True,
        help="Clean 10-30s recording of the main speaker",
    ),
    other_speaker_attenuation_db: float = typer.Option(
        25.0, "--other-speaker-attenuation-db", min=0.0, help="Attenuation applied to non-main speakers"
    ),
    keep_intermediates: bool = typer.Option(False, "--keep-intermediates"),
    report: Path | None = typer.Option(None, "--report", help="Write before/after metrics as JSON"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Required to replace an existing output"),
) -> None:
    """Enhance speech in an audio or video file."""
    defaults = PRESET_DEFAULTS[preset]
    config = ProcessConfig(
        input_path=input,
        output_path=output,
        denoise_strength=denoise_strength if denoise_strength is not None else defaults["denoise_strength"],
        target_lufs=target_lufs if target_lufs is not None else defaults["target_lufs"],
        preset=preset,
        device=device,
        dereverb=dereverb,
        speaker=speaker,
        speaker_sample=speaker_sample,
        other_speaker_attenuation_db=other_speaker_attenuation_db,
        keep_intermediates=keep_intermediates,
        report_path=report,
        overwrite=overwrite,
    )

    try:
        result = pipeline.run(config)
    except (media.FFmpegNotFoundError, media.MediaError, FileExistsError, RuntimeError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    for warning in result.warnings:
        typer.secho(f"Warning: {warning}", fg=typer.colors.YELLOW, err=True)

    typer.echo(f"Stages applied: {', '.join(result.stages_applied)}")
    typer.echo(f"Dereverb: {result.dereverb_status}")
    if result.speaker_report is not None:
        sr = result.speaker_report
        typer.echo(
            f"Speaker: {sr['num_speakers_detected']} speaker(s) detected, "
            f"main={sr['main_speaker']!r} (method: {sr['method']})"
        )
    typer.echo(
        f"Loudness: {result.before.integrated_lufs:.1f} -> {result.after.integrated_lufs:.1f} LUFS "
        f"(target {result.target_lufs:.1f})"
    )
    typer.echo(f"True peak: {result.before.true_peak_dbfs:.1f} -> {result.after.true_peak_dbfs:.1f} dBTP")
    typer.echo(
        f"Duration: {result.input_duration_seconds:.3f}s -> {result.output_duration_seconds:.3f}s"
    )
    typer.echo(f"Processing time: {result.processing_time_seconds:.1f}s")
    typer.echo(f"Wrote {output}")


@app.command()
def analyze(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input audio or video file"),
) -> None:
    """Report basic metrics for an audio or video file (loudness, true peak, duration)."""
    try:
        probe_result = media.probe(input)
    except (media.FFmpegNotFoundError, media.MediaError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    if not probe_result.has_audio:
        typer.secho(f"{input} has no audio stream.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    with tempfile.TemporaryDirectory(prefix="audio-enhance-analyze-") as tmp:
        extracted = Path(tmp) / "extracted.wav"
        media.extract_audio(input, extracted, probe_result.audio_streams[0].index, 48000)
        stats = measure_loudness(extracted)
        quality = estimate_quality(extracted)
        speaker_count = estimate_speaker_count(extracted)

    result = {
        "duration_seconds": probe_result.duration,
        "audio_streams": len(probe_result.audio_streams),
        "has_video": probe_result.has_video,
        "integrated_lufs": stats.integrated_lufs,
        "true_peak_dbfs": stats.true_peak_dbfs,
        "noise_floor_dbfs_estimate": quality.noise_floor_dbfs_estimate,
        "snr_db_estimate": quality.snr_db_estimate,
        "clipped_sample_ratio_estimate": quality.clipped_sample_ratio_estimate,
        "is_clipped_estimate": quality.is_clipped_estimate,
        "reverb_ms_estimate": quality.reverb_ms_estimate,
        "speaker_count_estimate": speaker_count,
    }
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
