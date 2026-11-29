# audio-enhance

Takes an audio or video file and produces clear, production-quality speech:
removes background noise, levels loudness, limits true peak, diarizes and
attenuates speakers other than the main one. See `PLAN.md` for the full
design and phases, and `LICENSES.md` for license tracking. Dereverb has no
working implementation yet (see `LICENSES.md` deviations).

## Setup

Requires [FFmpeg](https://ffmpeg.org/download.html) (`ffmpeg`/`ffprobe`) on
PATH, and [`uv`](https://docs.astral.sh/uv/).

This project uses **three** Python environments:

1. The main environment (`.venv`), for the CLI, media I/O, and the polish
   stage. Set up with:

   ```
   uv sync --extra dev
   ```

2. An isolated environment for the denoise stage (`envs/denoise/.venv`),
   pinned to an older torch/torchaudio that DeepFilterNet 0.5.6 still needs
   (see `envs/denoise/requirements.txt` for why). Set up with:

   ```
   uv venv --python 3.11 envs/denoise/.venv
   uv pip install --python envs/denoise/.venv torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
   uv pip install --python envs/denoise/.venv -r envs/denoise/requirements.txt
   ```

3. An isolated environment for the speaker stage (`envs/speaker/.venv`),
   diarization + speaker matching. Set up with:

   ```
   uv venv --python 3.11 envs/speaker/.venv
   uv pip install --python envs/speaker/.venv torch torchaudio --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python envs/speaker/.venv -r envs/speaker/requirements.txt
   ```

   CPU-only machines: use `--index-url https://download.pytorch.org/whl/cpu`
   for either environment above instead of the CUDA index shown.

### Speaker stage: Hugging Face access (one-time)

The diarization model (`pyannote/speaker-diarization-community-1`) is
**gated**. A token alone is not enough -- your Hugging Face *account* must
accept the model's terms:

1. Create a token at <https://hf.co/settings/tokens>.
2. Put it in a `.env` file at the project root: `HF_TOKEN=hf_...` (this file
   is gitignored; never commit it).
3. While logged into the account that issued that token, visit
   <https://huggingface.co/pyannote/speaker-diarization-community-1> and
   accept its conditions. This is usually instant, no manual review.

Without this, `--speaker auto` (the default) silently skips the speaker
stage with a warning explaining why; `--speaker on` raises instead.

## Usage

```
uv run audio-enhance process INPUT -o OUTPUT [options]
uv run audio-enhance analyze INPUT
```

Run `uv run audio-enhance process --help` for all options (denoise strength,
target loudness, preset, device, dereverb, speaker, speaker-sample,
other-speaker-attenuation-db, intermediates, report).

`analyze INPUT` reports loudness, true peak, and heuristic estimates (noise
floor, SNR, clipping, reverb, speaker count) -- all labeled `_estimate`
because they're cheap DSP heuristics, not calibrated measurements.

## Tests

```
uv run pytest
```

Tests marked `slow` exercise the denoise and/or speaker stages and need
their environments set up (`envs/denoise/.venv`, `envs/speaker/.venv`);
they're skipped automatically otherwise. A few speaker-stage tests also need
`HF_TOKEN` set.
