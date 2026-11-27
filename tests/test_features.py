"""Tests for libritts_voice_scorer.features (deterministic audio features)."""
from __future__ import annotations

import numpy as np
import soundfile as sf

from libritts_voice_scorer import features

EXPECTED_KEYS = {
    "pitch_mean_hz",
    "pitch_std_hz",
    "speech_rate_wps",
    "loudness_rms_db",
    "spectral_centroid_hz",
}


def test_feature_keys(sine_wav):
    f = features.compute_features(sine_wav, sample_rate=22050, num_words=10)
    assert set(f) == EXPECTED_KEYS


def test_pitch_of_440hz_sine(sine_wav):
    f = features.compute_features(sine_wav, sample_rate=22050, num_words=10)
    assert f["pitch_mean_hz"] is not None
    assert abs(f["pitch_mean_hz"] - 440.0) < 25.0
    # a pure sine has (nearly) no F0 variation
    assert f["pitch_std_hz"] < 25.0


def test_speech_rate(sine_wav):
    # 1.0 s clip with 10 "words" => 10 wps
    f = features.compute_features(sine_wav, sample_rate=22050, num_words=10)
    assert abs(f["speech_rate_wps"] - 10.0) < 0.1


def test_loudness_of_half_amplitude_sine(sine_wav):
    # RMS of a 0.5-amplitude sine is 0.5/sqrt(2) => about -9.0 dBFS
    f = features.compute_features(sine_wav, sample_rate=22050, num_words=10)
    assert -10.0 < f["loudness_rms_db"] < -8.0


def test_spectral_centroid_positive(sine_wav):
    f = features.compute_features(sine_wav, sample_rate=22050, num_words=10)
    assert 400.0 < f["spectral_centroid_hz"] < 600.0


def test_silence_has_no_pitch(tmp_path):
    sr = 22050
    p = tmp_path / "sil.wav"
    sf.write(str(p), np.zeros(sr, dtype=np.float32), sr)
    f = features.compute_features(p, sample_rate=sr, num_words=5)
    assert f["pitch_mean_hz"] is None
    assert f["pitch_std_hz"] is None
    assert f["loudness_rms_db"] <= -100.0
    assert f["speech_rate_wps"] == 5.0
