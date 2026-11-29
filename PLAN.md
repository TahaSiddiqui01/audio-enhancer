# Audio Enhance: Implementation Plan

## 0. Instructions for Claude Code

- Build **one phase at a time**. Stop at the end of each phase, show how to verify it, and wait for approval.
- Before pinning any dependency or model, check its current official docs, supported Python and PyTorch versions, and license. Library notes here are starting points, not verified facts.
- If a library will not install or run, report the error and propose an alternative. Do not silently swap it or stub it out.
- Ask before downloading models or packages larger than 1 GB.
- Write tests with each stage. A stage is done only when its acceptance criteria pass.
- Never modify or overwrite the input file.

## 1. Goal

A Python tool that takes an audio or video file and produces clear, production-quality speech.

| Problem | Required behaviour |
|---|---|
| Background noise (TV, children, park, chatter) | Detect and remove |
| Room echo / reverb | Detect and reduce |
| Voice too quiet or uneven | Detect, raise and level the **loudness**. Do not change pitch |
| Other people's voices | Identify the main speaker and suppress others |

Output: for video input, the original picture with the enhanced audio. For audio input, an enhanced audio file.

**Not in scope for now:** live/real-time processing, web or desktop UI, Rust, cloud deployment, pitch shifting, separating voices that overlap the main speaker (Phase 3).

The tool starts as personal use but may become a product, so prefer licenses that allow commercial use.

## 2. Target machine

- Windows 11, Intel i5-12400F, 32 GB RAM
- NVIDIA RTX 2060 Super, 8 GB VRAM
- Installed: FFmpeg (Gyan full build), `uv`, Git, Python 3.14. Rust is not installed
- About 31 GB free disk space

Use `uv` with a project-local **Python 3.11** environment (confirm this suits the chosen libraries). Install CUDA builds of PyTorch. Everything must also run on CPU, more slowly. Run models one at a time and release GPU memory between stages.

## 3. Pipeline

```
input
 -> probe (streams, duration, sample rate, channels)
 -> extract audio: WAV, 48 kHz, float32
 -> analyze (before)
 -> denoise
 -> dereverb              (Phase 2)
 -> main-speaker gating   (Phase 2)
 -> polish: EQ, de-ess, compression, loudness, limiter
 -> analyze (after) + report
 -> mux with the original video
```

Order matters: clean first, boost loudness last.

## 4. Technology choices

| Purpose | First choice | Fallback | License to verify |
|---|---|---|---|
| Probe, extract, mux | FFmpeg/ffprobe via `subprocess` | | Ship an LGPL build in a product |
| CLI | `typer` | `argparse` | MIT |
| Audio I/O | `soundfile`, `numpy` | | BSD |
| Denoise | DeepFilterNet3 | ClearerVoice `MossFormer2_SE_48K` | MIT/Apache-2.0; Apache-2.0 |
| Voice activity | Silero VAD | | MIT |
| Dereverb | `nara_wpe` | Resemble Enhance, LavaSR | MIT or Apache-2.0 |
| Diarization | pyannote `speaker-diarization-community-1` | VAD + speaker matching only | CC-BY-4.0, gated on Hugging Face |
| Speaker matching | SpeechBrain ECAPA-TDNN | pyannote embeddings | Check model and training data terms |
| Loudness measurement | `pyloudnorm` | FFmpeg `ebur128` | MIT |
| Polish | FFmpeg filters | `scipy` | Avoid `pedalboard` (GPL) |
| Tests, lint | `pytest`, `ruff` | | MIT |

Known risk: DeepFilterNet may require older Python, NumPy and torchaudio versions. Verify installation on Windows before building around it. If its dependencies conflict with later models, isolate it (separate environment or its standalone binary).

Read the Hugging Face token from the `HF_TOKEN` environment variable. Never commit or log it.

## 5. Project structure

```
audio-enhance/
  pyproject.toml
  README.md
  src/audio_enhance/
    cli.py
    config.py          # settings and presets
    pipeline.py        # runs stages in order
    media.py           # ffprobe, extract, mux
    analysis.py        # metrics and detection
    report.py
    stages/
      base.py
      denoise.py
      dereverb.py
      speaker.py
      polish.py
  tests/
  samples/             # local test media, git-ignored
```

## 6. Core design

```python
@dataclass
class AudioBuffer:
    samples: np.ndarray   # float32, shape (channels, frames)
    sample_rate: int

class Stage(Protocol):
    name: str
    def process(self, audio: AudioBuffer, ctx: Context) -> AudioBuffer: ...
```

- Every stage returns audio with the **same duration and alignment** as its input. Compensate for model delay.
- A stage that needs another sample rate resamples internally and returns 48 kHz.
- Models sit behind the stage interface so they can be swapped and compared.
- Process long files in overlapping chunks with crossfades. Memory use must not grow without limit.
- Process speech as mono by default. Document the downmix.
- `--keep-intermediates` saves the audio after every stage.

## 7. Command line

```
audio-enhance process INPUT -o OUTPUT [options]
audio-enhance analyze INPUT
```

| Option | Default | Meaning |
|---|---|---|
| `--denoise-strength 0..1` | 0.8 | Limits attenuation / blends with the original |
| `--dereverb auto\|on\|off` | auto | Phase 2 |
| `--speaker-sample FILE` | none | Clean 10-30 s recording of the main speaker (Phase 2) |
| `--target-lufs` | -14 | Integrated loudness of the output |
| `--preset natural\|strong` | natural | Bundled settings |
| `--device auto\|cuda\|cpu` | auto | |
| `--keep-intermediates` | off | |
| `--report FILE.json` | none | Before/after metrics and stages applied |
| `--overwrite` | off | Required to replace an existing output |

## 8. Phases

### Phase 1: Working MVP

1. Project setup, dependency check, clear error if FFmpeg is missing.
2. `media.py`: probe, extract, mux. Copy the video stream (`-c:v copy`), encode audio as AAC 192 kb/s or higher for MP4, keep metadata and rotation. Handle: no audio stream, multiple audio tracks, paths with spaces and non-English characters.
3. Denoise stage.
4. Polish stage: high-pass around 80 Hz, gentle EQ, de-esser, compressor, two-pass loudness normalization, true-peak limit of -1 dBTP.
5. `process` command and basic report.

Accept when:
- Video and audio inputs both work (MP4, MOV, MKV, WAV, MP3, M4A).
- The video stream is bit-identical to the source.
- Output duration is within 50 ms of the input and lip sync holds at start and end.
- Loudness is within 1 LU of the target and true peak is at or below -1 dBTP, measured on the final file.
- A 10-minute file completes without running out of memory. Record the processing time.

### Phase 2: Echo and main speaker

1. `analyze`: noise floor, estimated SNR, loudness, clipping, a reverb estimate, speaker count. Label heuristic values as estimates.
2. Dereverb stage, applied in `auto` only when the reverb estimate crosses a tested threshold. Compare candidates on real samples first.
3. Speaker stage:
   - Diarize, then match each segment to `--speaker-sample`.
   - Without a sample, treat the speaker with the most speech as main and say so in the report.
   - Attenuate other speakers (about -25 dB, configurable) with smooth fades. Do not hard-mute.
   - When the match is uncertain, keep the audio.
   - Report each segment: start, end, speaker, score, action.
   - Document that voices overlapping the main speaker remain.

Accept when:
- On a labelled test clip, at least 95% of main-speaker speech is kept and at least 80% of non-overlapping other speech is attenuated.
- No word beginnings or endings are audibly cut.
- Each stage can be turned off independently.

### Phase 3: Product quality (plan in detail only after Phase 2)

- Target speaker extraction for overlapping voices.
- Automatic selection of stages and strength from the analysis.
- Batch processing.
- API and web or desktop UI.
- Packaging and a full license audit of code, model weights and bundled FFmpeg.
- Consider Rust or ONNX Runtime only if measurements show a need.

## 9. Testing

- **Unit tests:** generated tones and short synthetic clips. Tests must not need large downloads; mark model tests as `slow`.
- **Synthetic mixes:** clean speech plus noise and room impulse responses at known levels. Measure SI-SDR and STOI before and after. Use only data whose license permits this.
- **Real samples:** TV in the background, children in a park, people talking, an echoing room, a quiet voice, and one already-clean recording that must not get worse.
- **Listening check:** compare before and after for robotic sound, missing words, changed words, pumping and breath noise boosted too much.
- **Regression:** save metrics per sample and compare after any model or setting change.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Voice sounds robotic | Strength control, wet/dry blend, `natural` preset |
| Generative enhancer alters words | Off by default; check transcripts and listen |
| Background speech survives denoising | Speaker stage; extraction in Phase 3 |
| Main speaker wrongly suppressed | Speaker sample, conservative threshold, attenuation not muting |
| Dependency conflicts | Pin versions, lock file, isolate stages |
| Loudness boost raises leftover noise | Denoise first; limit gain in silent parts |
| License blocks commercial use | Record every license in `LICENSES.md` from Phase 1 |

## 11. First task

Start Phase 1. First, verify that FFmpeg and a Python 3.11 environment with CUDA PyTorch and DeepFilterNet work on this machine using a short clip. Report the result before writing the rest of the code.
