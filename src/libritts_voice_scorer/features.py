"""Deterministic audio features (librosa; no learned models involved).

Every property here is a plain signal measurement of the rendered sample:
pitch level/variability, speech rate, loudness, and spectral brightness.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def compute_features(
    wav_path: Path | str, sample_rate: int, num_words: int
) -> dict[str, float | None]:
    """Measure the five signal features of one wav.

    ``sample_rate`` is the rate the wav was written at (the voice's rate);
    ``num_words`` is the word count of the text that was spoken, used for
    the speech-rate property.
    """
    y, sr = sf.read(str(wav_path), dtype="float32")
    duration = len(y) / sr if sr else 0.0

    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if len(y) else 0.0
    loudness = float(20.0 * np.log10(rms)) if rms > 0.0 else -120.0

    pitch_mean, pitch_std = _pitch_stats(y, sr)
    centroid = float(_spectral_centroid(y, sr))
    rate = (num_words / duration) if duration > 0 else None

    return {
        "pitch_mean_hz": pitch_mean,
        "pitch_std_hz": pitch_std,
        "speech_rate_wps": round(rate, 3) if rate is not None else None,
        "loudness_rms_db": round(loudness, 2),
        "spectral_centroid_hz": round(centroid, 1),
    }


def _pitch_stats(y: np.ndarray, sr: int) -> tuple[float | None, float | None]:
    """Mean/std of voiced fundamental frequency (librosa yin F0).

    Uses ``yin`` rather than ``pyin``: same F0 output, but ~10-50× faster
    because it skips the Viterbi pass. ``yin`` has no voiced/unvoiced flag,
    so low-energy frames are masked out via per-frame RMS (approximating
    what ``pyin`` gave for free). For clean TTS audio the mean/std values
    are comparable.
    """
    if len(y) < sr // 2:  # under 0.5 s: not enough to track F0
        return None, None
    import librosa

    frame_length = 2048
    hop_length = 512
    f0 = librosa.yin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(
        y=y, frame_length=frame_length, hop_length=hop_length
    )[0]
    peak = float(rms.max()) if rms.size else 0.0
    voiced = rms > 0.1 * peak if peak > 0 else np.zeros(rms.shape, dtype=bool)
    f0 = f0[voiced]
    f0 = f0[~np.isnan(f0)]
    if f0.size == 0:
        return None, None
    return round(float(np.mean(f0)), 2), round(float(np.std(f0)), 2)


def _spectral_centroid(y: np.ndarray, sr: int) -> float:
    import librosa

    if y.size == 0:
        return 0.0
    c = librosa.feature.spectral_centroid(y=y, sr=sr)
    return float(np.mean(c))


def word_count(text: str) -> int:
    """Naive whitespace word count of a text (for speech-rate math)."""
    return len(text.split())
