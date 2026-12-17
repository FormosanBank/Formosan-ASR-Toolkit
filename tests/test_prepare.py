import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from formosan_asr.prepare import load_16k, segment_bounds


def test_clip_that_matches_its_offsets_is_used_whole():
    assert segment_bounds(9.4, 2.147, 11.529) == (0.0, 9.4)
    assert segment_bounds(4.77, 0.0, 4.77) == (0.0, 4.77)


def test_offsets_inside_a_long_recording_select_a_segment():
    assert segment_bounds(120.0, 10.0, 14.5) == (10.0, 14.5)


def test_missing_offsets_use_the_whole_file_and_bad_offsets_fail():
    assert segment_bounds(3.0, None, None) == (0.0, 3.0)
    assert segment_bounds(3.0, 10.0, 20.0) is None


def test_formats_soundfile_cannot_read_are_decoded_with_ffmpeg(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    wav, webm = tmp_path / "a.wav", tmp_path / "a.webm"
    sf.write(wav, np.sin(np.linspace(0, 2000, 48000)).astype(np.float32) * 0.5, 48000)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-c:a", "libopus", str(webm)], check=True)
    audio = load_16k(str(webm), 0.25, 0.75)
    assert abs(len(audio) - 8000) <= 1
    assert np.abs(audio).max() > 0.1
