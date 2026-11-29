"""Denoise worker. Runs inside envs/denoise/.venv (pinned torch/torchaudio).

Invoked as a subprocess by the main pipeline so the rest of the project can use
current PyTorch while DeepFilterNet stays on the older pin it needs. Takes a WAV
file in, writes an enhanced WAV file out, same duration and sample rate.
"""

import argparse
import os
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepFilterNet3 denoise worker")
    parser.add_argument("input_wav")
    parser.add_argument("output_wav")
    parser.add_argument("--strength", type=float, default=0.8, help="0..1, limits attenuation")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if not (0.0 <= args.strength <= 1.0):
        parser.error("--strength must be between 0 and 1")
    return args


def strength_to_atten_lim_db(strength: float) -> float | None:
    if strength >= 0.995:
        return None
    return max(strength * 100.0, 1e-3)


def main() -> int:
    args = parse_args()

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import soundfile as sf
    import torch
    from df.enhance import enhance, init_df, load_audio

    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 1

    model, df_state, _ = init_df(log_file=None)

    audio, meta = load_audio(args.input_wav, sr=df_state.sr(), verbose=False)
    atten_lim_db = strength_to_atten_lim_db(args.strength)
    enhanced = enhance(model, df_state, audio, atten_lim_db=atten_lim_db)

    enhanced_np = enhanced.cpu().numpy().T.astype(np.float32)
    sf.write(args.output_wav, enhanced_np, df_state.sr(), subtype="FLOAT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
