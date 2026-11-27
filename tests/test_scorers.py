"""Tests for libritts_voice_scorer.scorers (HF model wrappers, dry-run)."""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

from libritts_voice_scorer import scorers


def test_wer_perfect_match():
    assert scorers.wer("the quick brown fox", "the quick brown fox") == 0.0


def test_wer_one_substitution():
    # 1 substitution out of 5 words
    assert abs(scorers.wer("a b c d e", "a x c d e") - 1 / 5) < 1e-9


def test_wer_empty_hypothesis_is_total_error():
    assert scorers.wer("a b c", "") == 1.0


def test_wer_empty_reference_is_zero():
    assert scorers.wer("", "a b c") == 0.0


def test_wer_is_case_and_punctuation_insensitive():
    assert scorers.wer("Hello, world!", "hello world") == 0.0


def test_model_props_cover_all_hf_scorers():
    assert set(scorers.MODEL_PROPS) == {
        "age_gender",
        "emotion",
        "naturalness",
        "clarity",
    }
    assert scorers.MODEL_PROPS["emotion"] == ["arousal", "dominance", "valence"]
    assert scorers.MODEL_PROPS["clarity"] == ["clarity_wer"]


def test_dry_run_scorer_placeholders():
    s = scorers.DryRunScorer("naturalness", scorers.MODEL_PROPS["naturalness"])
    out = s.score("whatever.wav")
    assert out["dry_run"] is True
    assert out["naturalness_mos"] is None


def test_build_scorers_dry_run_loads_nothing(monkeypatch):
    """dry-run must not import torch/transformers/piper at all."""
    for mod in list(sys.modules):
        if mod == "torch" or mod.startswith("torch.") or mod == "transformers":
            monkeypatch.delitem(sys.modules, mod, raising=False)

    config = {
        "scoring": {"device": "auto"},
        "models": {
            "age_gender": "x/y",
            "emotion": "x/y",
            "naturalness": "x/y",
            "clarity": "x/y",
        },
    }
    built = scorers.build_scorers(
        config, dry_run=True, sample_rate=22050, num_words=32, reference_text="a b c"
    )
    names = [s.name for s in built]
    assert names[0] == "features"  # features are computed even in dry-run
    assert set(names) == {"features", *scorers.MODEL_PROPS}
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


def test_feature_scorer_delegates_to_features(tmp_path, sine_wav):
    s = scorers.FeatureScorer(sample_rate=22050, num_words=10)
    out = s.score(str(sine_wav))
    assert out["pitch_mean_hz"] is not None
    assert "dry_run" not in out


def test_resolve_device_cpu_explicit():
    assert scorers.resolve_device("cpu") == "cpu"
    assert scorers.resolve_device("cuda") == "cuda"


def test_load_16k_resamples_22050_to_16000(sine_wav):
    """Piper wavs are 22050 Hz; the HF processors only accept 16000."""
    y = scorers._load_16k(sine_wav)
    assert len(y) == 16000  # 1.0 s at 16 kHz
    assert y.dtype == np.float32
    assert np.max(np.abs(y)) > 0.1  # the signal survived resampling


def test_load_16k_passthrough_for_native_16k(tmp_path):
    sr = 16000
    y = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    p = tmp_path / "k16.wav"
    sf.write(str(p), y, sr)
    out = scorers._load_16k(p)
    assert len(out) == sr
