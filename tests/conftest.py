"""Shared fixtures: synthetic audio + a fake Piper voice metadata file."""
from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def sine_wav(tmp_path):
    """1.0 s of a 440 Hz sine (amplitude 0.5) at 22050 Hz."""
    sr = 22050
    t = np.arange(sr) / sr
    y = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    p = tmp_path / "sine.wav"
    sf.write(str(p), y, sr)
    return p


@pytest.fixture
def fake_voice_json(tmp_path):
    """A tiny stand-in for en_US-libritts-high.onnx.json (3 speakers)."""
    meta = {
        "audio": {"sample_rate": 22050, "quality": "high"},
        "num_speakers": 3,
        "speaker_id_map": {"p100": 2, "p200": 0, "p300": 1},
    }
    p = tmp_path / "fake.onnx.json"
    p.write_text(json.dumps(meta))
    return p
