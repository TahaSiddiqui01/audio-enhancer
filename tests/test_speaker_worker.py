"""Tests for envs/speaker/worker.py's pure logic (gain envelope, matching),
run inside the speaker venv via subprocess so they exercise the actual
deployed code, not a copy. Skipped if that env isn't set up. These do not
need network access or the gated diarization model -- turns are supplied
directly as known ground truth, exactly as a real diarization call would
return them.
"""

import subprocess
from pathlib import Path

import pytest

from .conftest import SPEAKER_ENV_PYTHON, requires_speaker_env

SPEAKER_WORKER = Path(__file__).resolve().parents[1] / "envs" / "speaker" / "worker.py"


def _run_in_speaker_env(script: str) -> str:
    result = subprocess.run(
        [str(SPEAKER_ENV_PYTHON), "-c", script],
        check=False, capture_output=True, text=True, cwd=str(SPEAKER_WORKER.parent),
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@requires_speaker_env
def test_gain_envelope_keeps_main_speaker_at_full_gain():
    script = """
import sys; sys.path.insert(0, '.')
from worker import build_gain_envelope
import numpy as np

turns = [(0.0, 2.0, 'SPEAKER_00'), (2.0, 4.0, 'SPEAKER_01'), (4.0, 6.0, 'SPEAKER_00')]
sr = 16000
gain = build_gain_envelope(turns, 'SPEAKER_00', frame_count=6*sr, sr=sr, attenuation_db=25.0)
print(gain[int(1.0*sr)])
print(gain[int(5.0*sr)])
"""
    out = _run_in_speaker_env(script).strip().splitlines()
    assert float(out[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(out[1]) == pytest.approx(1.0, abs=1e-6)


@requires_speaker_env
def test_gain_envelope_attenuates_other_speaker_by_requested_db():
    script = """
import sys; sys.path.insert(0, '.')
from worker import build_gain_envelope

turns = [(0.0, 2.0, 'SPEAKER_00'), (2.0, 4.0, 'SPEAKER_01')]
sr = 16000
gain = build_gain_envelope(turns, 'SPEAKER_00', frame_count=4*sr, sr=sr, attenuation_db=25.0)
print(gain[int(3.0*sr)])
"""
    out = _run_in_speaker_env(script).strip()
    expected = 10 ** (-25.0 / 20)
    assert float(out) == pytest.approx(expected, rel=1e-3)


@requires_speaker_env
def test_gain_envelope_uncertain_main_speaker_keeps_everything():
    script = """
import sys; sys.path.insert(0, '.')
from worker import build_gain_envelope

turns = [(0.0, 2.0, 'SPEAKER_00'), (2.0, 4.0, 'SPEAKER_01')]
sr = 16000
gain = build_gain_envelope(turns, None, frame_count=4*sr, sr=sr, attenuation_db=25.0)
print(gain.min(), gain.max())
"""
    out = _run_in_speaker_env(script).strip().split()
    assert float(out[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(out[1]) == pytest.approx(1.0, abs=1e-6)


@requires_speaker_env
def test_gain_envelope_transition_is_smooth_not_a_hard_step():
    script = """
import sys; sys.path.insert(0, '.')
from worker import build_gain_envelope
import numpy as np

turns = [(0.0, 5.0, 'SPEAKER_00'), (5.0, 10.0, 'SPEAKER_01')]
sr = 16000
gain = build_gain_envelope(turns, 'SPEAKER_00', frame_count=10*sr, sr=sr, attenuation_db=25.0)
seam = int(5.0*sr)
window = gain[seam-400:seam+400]
print(np.abs(np.diff(window)).max())
"""
    out = _run_in_speaker_env(script).strip()
    max_delta = float(out)
    assert 0 < max_delta < 0.01  # smooth ramp, not a one-sample jump to ~0.94 gain delta


@requires_speaker_env
def test_pick_main_speaker_without_sample_uses_most_speech():
    script = """
import sys; sys.path.insert(0, '.')
from worker import pick_main_speaker
import numpy as np

turns = [(0.0, 1.0, 'A'), (1.0, 2.0, 'B'), (2.0, 7.0, 'A')]
mono = np.zeros(8*16000, dtype=np.float32)
main, method, scores = pick_main_speaker(turns, classifier=None, mono=mono, sr=16000, speaker_sample_path=None)
print(main, method)
"""
    out = _run_in_speaker_env(script).strip()
    assert out == "A most-speech-fallback"


@requires_speaker_env
def test_pick_main_speaker_no_speech_detected():
    script = """
import sys; sys.path.insert(0, '.')
from worker import pick_main_speaker
import numpy as np

main, method, scores = pick_main_speaker([], classifier=None, mono=np.zeros(1000, dtype=np.float32), sr=16000, speaker_sample_path=None)
print(main, method)
"""
    out = _run_in_speaker_env(script).strip()
    assert out == "None no-speech-detected"
