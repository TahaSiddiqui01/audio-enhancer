"""Speaker stage worker. Runs inside envs/speaker/.venv.

Diarizes the input, identifies the main speaker (by matching --speaker-sample,
or by total speech duration if no sample is given), and attenuates every
other speaker's segments with smooth fades (never a hard mute). Writes the
processed audio plus a JSON report of every diarized segment.

Audio is always loaded via soundfile, never torchaudio.load(): torchaudio's
torchcodec-based backend fails to load its DLLs against this machine's
FFmpeg build. pyannote's Pipeline accepts a pre-loaded {"waveform",
"sample_rate"} dict for the same reason.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass

MAIN_SPEAKER_SIMILARITY_THRESHOLD = 0.5  # below this, a sample match is "uncertain"
FADE_SECONDS = 0.03  # smooths each attenuation step over ~30ms, not a hard edge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Speaker diarization + matching worker")
    parser.add_argument("input_wav")
    parser.add_argument("output_wav")
    parser.add_argument("segments_json")
    parser.add_argument("--speaker-sample", default=None)
    parser.add_argument("--attenuation-db", type=float, default=25.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--model", default="pyannote/speaker-diarization-community-1",
        help="HF model id for the diarization pipeline",
    )
    args = parser.parse_args()
    if args.attenuation_db < 0:
        parser.error("--attenuation-db must be >= 0")
    return args


@dataclass
class SegmentReport:
    start: float
    end: float
    speaker: str
    is_main: bool
    score: float | None
    action: str  # "kept" | "attenuated" | "kept-uncertain"


def load_mono(path: str):
    import numpy as np
    import soundfile as sf

    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return samples.mean(axis=1).astype(np.float32), sr


def resample_for_model(mono, sr: int, target_sr: int = 16000):
    import torch
    import torchaudio.functional as taf

    sig = torch.from_numpy(mono).unsqueeze(0)
    if sr != target_sr:
        sig = taf.resample(sig, sr, target_sr)
    return sig


def build_classifier(device: str):
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device}
    )


def embed(classifier, mono, sr: int):
    import torch

    sig = resample_for_model(mono, sr)
    with torch.no_grad():
        emb = classifier.encode_batch(sig).squeeze()
    return emb


def cosine_similarity(a, b) -> float:
    import torch.nn.functional as nf

    return nf.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def diarize(pipeline, mono, sr: int):
    """Returns a list of (start_seconds, end_seconds, speaker_label), sorted by start."""
    import torch

    waveform = torch.from_numpy(mono).unsqueeze(0)
    output = pipeline({"waveform": waveform, "sample_rate": sr})
    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in output.speaker_diarization.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t[0])
    return turns


def pick_main_speaker(turns, classifier, mono, sr: int, speaker_sample_path: str | None):
    """Returns (main_label_or_None, method, per_label_score_or_None)."""
    labels = sorted({label for _, _, label in turns})
    if not labels:
        return None, "no-speech-detected", {}

    if speaker_sample_path is None:
        duration_by_label: dict[str, float] = {label: 0.0 for label in labels}
        for start, end, label in turns:
            duration_by_label[label] += end - start
        main = max(duration_by_label, key=duration_by_label.get)
        return main, "most-speech-fallback", {}

    sample_mono, sample_sr = load_mono(speaker_sample_path)
    sample_emb = embed(classifier, sample_mono, sample_sr)

    frame_count = mono.shape[0]
    scores: dict[str, float] = {}
    for label in labels:
        mask = _mask_for_label(turns, label, frame_count, sr)
        if mask.sum() == 0:
            scores[label] = -1.0
            continue
        label_emb = embed(classifier, mono[mask], sr)
        scores[label] = cosine_similarity(sample_emb, label_emb)

    best_label = max(scores, key=scores.get)
    if scores[best_label] < MAIN_SPEAKER_SIMILARITY_THRESHOLD:
        return None, "uncertain", scores
    return best_label, "sample-matched", scores


def _mask_for_label(turns, label: str, frame_count: int, sr: int):
    import numpy as np

    mask = np.zeros(frame_count, dtype=bool)
    for start, end, turn_label in turns:
        if turn_label != label:
            continue
        s = max(0, int(start * sr))
        e = min(frame_count, int(end * sr))
        mask[s:e] = True
    return mask


def build_gain_envelope(turns, main_label: str | None, frame_count: int, sr: int, attenuation_db: float):
    import numpy as np

    gain = np.ones(frame_count, dtype=np.float32)
    if main_label is None:
        return gain  # uncertain / no speech: keep everything, per the plan

    target = 10 ** (-attenuation_db / 20)
    for start, end, label in turns:
        if label == main_label:
            continue
        s = max(0, int(start * sr))
        e = min(frame_count, int(end * sr))
        gain[s:e] = target

    fade_samples = max(1, int(FADE_SECONDS * sr))
    if fade_samples % 2 == 0:
        fade_samples += 1
    window = np.hanning(fade_samples)
    window /= window.sum()
    smoothed = np.convolve(gain, window, mode="same")
    return smoothed.astype(np.float32)


def main() -> int:
    args = parse_args()

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    device = "cuda:0" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    if args.device == "cuda" and device == "cpu":
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 1

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("error: HF_TOKEN is not set (required for the gated diarization model)", file=sys.stderr)
        return 1

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(args.model, token=hf_token)
    pipeline.to(torch.device(device))

    mono, sr = load_mono(args.input_wav)
    turns = diarize(pipeline, mono, sr)

    classifier = build_classifier(device)
    main_label, method, scores = pick_main_speaker(turns, classifier, mono, sr, args.speaker_sample)

    gain = build_gain_envelope(turns, main_label, mono.shape[0], sr, args.attenuation_db)
    enhanced = mono * gain

    import soundfile as sf

    sf.write(args.output_wav, enhanced, sr, subtype="FLOAT")

    segment_reports = [
        SegmentReport(
            start=start,
            end=end,
            speaker=label,
            is_main=(label == main_label),
            score=scores.get(label),
            action=(
                "kept-uncertain" if main_label is None
                else "kept" if label == main_label
                else "attenuated"
            ),
        )
        for start, end, label in turns
    ]
    report = {
        "method": method,
        "main_speaker": main_label,
        "num_speakers_detected": len({label for _, _, label in turns}),
        "attenuation_db": args.attenuation_db,
        "segments": [asdict(s) for s in segment_reports],
    }
    with open(args.segments_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
