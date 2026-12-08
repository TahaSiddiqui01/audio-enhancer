"""Runs stages in order: probe, extract, analyze (before), denoise, polish,
analyze (after) + report, mux back with the original video."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import soundfile as sf

from audio_enhance import media
from audio_enhance.analysis import measure_loudness
from audio_enhance.chunking import run_chunked
from audio_enhance.config import ProcessConfig, get_hf_token
from audio_enhance.report import Report
from audio_enhance.stages.base import AudioBuffer, Context
from audio_enhance.stages.denoise import DenoiseStage
from audio_enhance.stages.polish import PolishStage
from audio_enhance.stages.speaker import SpeakerStage, is_speaker_env_ready

SAMPLE_RATE = 48000

# DeepFilterNet3's peak GPU memory scales ~linearly with input duration
# (measured ~700 MB/minute on an 8 GB card; a 30-minute file crashed outright
# running it in one call). Chunking keeps each call short regardless of file
# length. Polish is never chunked: its two-pass loudnorm needs to measure and
# normalize the whole signal at once, or levels would jump between chunks.
DENOISE_CHUNK_SECONDS = 240.0
DENOISE_CHUNK_OVERLAP_SECONDS = 2.0


def _load_audio(path: Path) -> AudioBuffer:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return AudioBuffer(samples.T, sr)


def _save_audio(audio: AudioBuffer, path: Path) -> None:
    sf.write(path, audio.samples.T, audio.sample_rate, subtype="FLOAT")


def _resolve_speaker_stage(config: ProcessConfig, ctx: Context) -> SpeakerStage | None:
    if config.speaker == "off":
        return None
    if config.speaker == "on":
        if get_hf_token() is None:
            raise RuntimeError(
                "--speaker on requires HF_TOKEN (for the gated diarization model); see README.md."
            )
        return SpeakerStage()
    # auto: skip quietly if an obvious prerequisite is missing; a real failure
    # once attempted (e.g. gated access not yet granted) still raises.
    if get_hf_token() is None:
        ctx.warnings.append("Speaker stage skipped: HF_TOKEN is not set. See README.md.")
        return None
    if not is_speaker_env_ready():
        ctx.warnings.append("Speaker stage skipped: envs/speaker/.venv is not set up. See README.md.")
        return None
    return SpeakerStage()


def _dereverb_status(config: ProcessConfig) -> str:
    if config.dereverb == "on":
        raise RuntimeError(
            "--dereverb on: no working dereverb implementation is available yet. "
            "nara_wpe (single-channel), Resemble Enhance, and LavaSR were all tried or "
            "researched and rejected -- see PLAN.md deviations / LICENSES.md. "
            "Use --dereverb auto or --dereverb off."
        )
    return "skipped: no working single-channel dereverb candidate found this phase"


def run(config: ProcessConfig) -> Report:
    start_time = time.time()

    if config.output_path.exists() and not config.overwrite:
        raise FileExistsError(f"{config.output_path} already exists. Pass --overwrite to replace it.")
    config.output_path.parent.mkdir(parents=True, exist_ok=True)

    probe_result = media.probe(config.input_path)
    if not probe_result.has_audio:
        raise media.MediaError(f"{config.input_path} has no audio stream to process.")

    with tempfile.TemporaryDirectory(prefix="audio-enhance-") as tmp:
        work_dir = Path(tmp)
        ctx = Context(config=config, work_dir=work_dir)

        audio_stream = probe_result.audio_streams[0]
        if len(probe_result.audio_streams) > 1:
            ctx.warnings.append(
                f"Input has {len(probe_result.audio_streams)} audio streams; "
                f"using stream index {audio_stream.index} and ignoring the rest."
            )

        extracted_wav = work_dir / "extracted.wav"
        media.extract_audio(config.input_path, extracted_wav, audio_stream.index, SAMPLE_RATE)

        before_stats = measure_loudness(extracted_wav)
        audio = _load_audio(extracted_wav)
        input_duration = audio.duration_seconds

        intermediate_dir = None
        if config.keep_intermediates:
            intermediate_dir = config.output_path.parent / f"{config.output_path.stem}_intermediates"
            intermediate_dir.mkdir(parents=True, exist_ok=True)
            _save_audio(audio, intermediate_dir / "00_extracted.wav")

        dereverb_status = _dereverb_status(config)  # raises if --dereverb on

        stage_plan: list[tuple[object, float | None, float | None]] = [
            (DenoiseStage(), DENOISE_CHUNK_SECONDS, DENOISE_CHUNK_OVERLAP_SECONDS),
        ]

        def _run_stage(i: int, stage, chunk_seconds, overlap_seconds, audio: AudioBuffer) -> AudioBuffer:
            if chunk_seconds is not None:
                audio = run_chunked(stage, audio, ctx, chunk_seconds, overlap_seconds)
            else:
                audio = stage.process(audio, ctx)
            ctx.stages_applied.append(stage.name)
            if intermediate_dir is not None:
                _save_audio(audio, intermediate_dir / f"{i:02d}_{stage.name}.wav")
            return audio

        for i, (stage, chunk_seconds, overlap_seconds) in enumerate(stage_plan, start=1):
            audio = _run_stage(i, stage, chunk_seconds, overlap_seconds, audio)

        speaker_stage = _resolve_speaker_stage(config, ctx)
        if speaker_stage is not None:
            try:
                audio = _run_stage(len(stage_plan) + 1, speaker_stage, None, None, audio)
            except Exception as exc:
                if config.speaker == "on":
                    raise
                # auto: an optional enhancement failing (e.g. gated access not
                # yet granted) must not break an otherwise-working run. Keep
                # the warning to the exception's last line; --speaker on
                # surfaces the full traceback instead, for diagnosis.
                last_line = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                ctx.warnings.append(f"Speaker stage skipped after failing: {last_line}")

        audio = _run_stage(len(stage_plan) + 2, PolishStage(), None, None, audio)

        enhanced_wav = work_dir / "enhanced.wav"
        _save_audio(audio, enhanced_wav)
        after_stats = measure_loudness(enhanced_wav)

        # An audio output extension asks for just the audio, even from a video input.
        wants_audio_only = config.output_path.suffix.lower() in media.AUDIO_ONLY_EXTENSIONS
        if probe_result.has_video and not wants_audio_only:
            media.mux_video(config.input_path, enhanced_wav, config.output_path)
        else:
            media.encode_audio_output(enhanced_wav, config.output_path)

        output_probe = media.probe(config.output_path)

    report = Report(
        input_path=str(config.input_path),
        output_path=str(config.output_path),
        stages_applied=ctx.stages_applied,
        warnings=ctx.warnings,
        input_duration_seconds=input_duration,
        output_duration_seconds=output_probe.duration,
        before=before_stats,
        after=after_stats,
        target_lufs=config.target_lufs,
        processing_time_seconds=time.time() - start_time,
        dereverb_status=dereverb_status,
        speaker_report=ctx.speaker_report,
    )
    if config.report_path is not None:
        config.report_path.parent.mkdir(parents=True, exist_ok=True)
        report.write(config.report_path)
    return report
