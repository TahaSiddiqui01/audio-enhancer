# Licenses

Tracked from Phase 1 onward per PLAN.md section 4/10. Licenses below were checked
against each project's own PyPI/GitHub page on 2026-11-29; re-verify before any
commercial release, especially FFmpeg's build configuration.

## Deviations from the plan's technology table

- **Loudness measurement**: the plan's first choice was `pyloudnorm`, with FFmpeg's
  `ebur128` filter as fallback. We use the fallback instead: `pyloudnorm` has no
  true-peak (oversampled) measurement, and the Phase 1 acceptance criteria require
  true peak in dBTP, not just integrated loudness. `ebur128` with `peak=true`
  gives both from one accurate, already-required dependency (FFmpeg), so
  `pyloudnorm` was dropped rather than kept unused.
- **Denoise environment isolation**: DeepFilterNet 0.5.6 (PyPI, last released
  2023-08-31) imports `torchaudio.backend.common`, which current PyTorch/torchaudio
  removed. It runs in its own pinned environment (`envs/denoise/`, torch/torchaudio
  2.1.2+cu121) invoked as a subprocess, so the main project can stay on current
  PyTorch. See `envs/denoise/requirements.txt`.
- **Dereverb dropped for Phase 2**: all three of the plan's candidates were tried
  or researched and rejected. `nara_wpe` is a multi-channel (microphone-array)
  algorithm and was empirically worse than doing nothing on single-channel audio
  (SI-SDR dropped from 4.42 dB baseline to a best of 3.50 dB across 7 parameter
  configurations on a synthetic reverberant test with a known-dry reference --
  every configuration hurt). It is also effectively unmaintained (alpha status,
  last real commit ~20 months before this was checked). Resemble Enhance doesn't
  do dereverberation at all (denoise + bandwidth restoration) and pulls in
  inference-inappropriate deps (`deepspeed`, `gradio`). LavaSR also doesn't do
  dereverberation (bandwidth extension + denoise); it appears to have been
  mislabeled in the plan. `--dereverb on` raises a clear error rather than
  silently no-op'ing; `auto`/`off` skip quietly. Revisit if a real single-channel
  candidate turns up.
- **Speaker environment isolation**: pyannote.audio 4.x and speechbrain pull a
  large dependency tree (pytorch-lightning, optuna, scikit-learn, pandas,
  matplotlib, ...) that would otherwise bloat the lightweight main environment.
  They run in their own environment (`envs/speaker/`, current PyTorch -- both
  are compatible with it, unlike DeepFilterNet). See `envs/speaker/requirements.txt`.
- **torchaudio.load() avoided everywhere**: torchaudio's torchcodec-based audio
  I/O backend fails to load its DLLs against this machine's FFmpeg build
  (`OSError: Could not load ... libtorchcodec_core*.dll`). All audio is loaded
  via `soundfile` instead, including inside the speaker worker; pyannote's
  `Pipeline` is called with a pre-loaded `{"waveform", "sample_rate"}` dict for
  the same reason, never a file path.
- **speechbrain from PyPI, not git+dev**: the `speechbrain/spkrec-ecapa-voxceleb`
  model card's install instructions point at `git+https://github.com/speechbrain/speechbrain.git@develop`.
  A stable PyPI release (`speechbrain==1.1.2` at the time of writing) works fine
  and is used instead, for a reproducible pin.

## Runtime tools and libraries

| Component | License | Notes |
|---|---|---|
| FFmpeg (Gyan.dev full build, this dev machine) | **GPL v3** (the full build links GPL-only components such as libx264, libvidstab) | Fine for personal/dev use. **Not safe to bundle in a commercial product as-is** — the plan's own table flags this ("Ship an LGPL build in a product"). Before Phase 3 packaging, switch to an LGPL-only FFmpeg build (e.g. Gyan's "shared" LGPL build) or verify GPL compliance (source-availability obligations) for the chosen distribution model. |
| typer | MIT | CLI framework |
| soundfile (PySoundFile) | BSD-3-Clause | wraps libsndfile (LGPL-2.1) |
| numpy | BSD-3-Clause | |
| scipy | BSD-3-Clause | reverb-estimate heuristic (`analysis.py`) |
| python-dotenv | BSD-3-Clause | loads `HF_TOKEN` from `.env`; never commit that file |
| pytest | MIT | dev only |
| ruff | MIT | dev only |

## Denoise stage (`envs/denoise/`, isolated environment)

| Component | License | Notes |
|---|---|---|
| DeepFilterNet / `deepfilternet` (PyPI) | MIT (PyPI classifier) | GitHub repo is dual-licensed MIT **or** Apache-2.0, at the user's option |
| `deepfilterlib` (DeepFilterNet's compiled backend) | Same as DeepFilterNet | installs as a prebuilt wheel on Windows; no Rust toolchain required for the pip install path |
| PyTorch / torchaudio (2.1.2+cu121, pinned for DeepFilterNet compatibility) | BSD-3-Clause | |

## Speaker stage (`envs/speaker/`, isolated environment)

| Component | License | Notes |
|---|---|---|
| pyannote.audio | MIT (code) | the diarization **model weights** (below) are separately licensed and gated |
| speechbrain | Apache-2.0 | |
| PyTorch / torchaudio (current, no special pin needed) | BSD-3-Clause | |

## Models

| Model | License | Notes |
|---|---|---|
| DeepFilterNet3 pretrained weights | Same as DeepFilterNet (MIT / Apache-2.0) | downloaded automatically on first run to `%LOCALAPPDATA%\DeepFilterNet\DeepFilterNet\Cache` |
| `pyannote/speaker-diarization-community-1` weights | **CC-BY-4.0**, and **gated** | requires a Hugging Face account to accept the model's terms (not just a token -- see README.md) before `HF_TOKEN` can download it. CC-BY-4.0 requires attribution; check this before any commercial release. |
| `speechbrain/spkrec-ecapa-voxceleb` weights | **Apache-2.0** | trained on VoxCeleb1+2. VoxCeleb's own dataset terms are commonly described as research/non-commercial; this was not independently re-verified here -- check the VoxCeleb license before commercial use, even though the model repo itself is Apache-2.0. |
