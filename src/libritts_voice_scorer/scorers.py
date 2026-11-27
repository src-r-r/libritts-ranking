"""Scorers: deterministic features + HuggingFace model wrappers.

Every scorer exposes ``name`` and ``score(wav_path) -> dict``. Model
scorers load lazily on first ``score()`` and can be ``free()``-ed, so the
orchestrator keeps at most one HF model in VRAM at a time, and
``--dry-run`` never imports torch/transformers/piper.
"""
from __future__ import annotations

import re
import string

from . import features

#: property names produced by each model-based scorer
MODEL_PROPS = {
    "age_gender": ["age_years", "gender"],
    "emotion": ["arousal", "dominance", "valence"],
    "naturalness": ["naturalness_mos"],
    "clarity": ["clarity_wer"],
}


def _tokens(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]+", " ", text)
    return text.split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate (word-level Levenshtein), 0.0–1.0, lower = clearer.

    Case- and punctuation-insensitive. Empty reference → 0.0; empty
    hypothesis → 1.0.
    """
    ref = _tokens(reference)
    hyp = _tokens(hypothesis)
    if not ref:
        return 0.0
    if not hyp:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


class FeatureScorer:
    """The deterministic signal features (see :mod:`features`)."""

    name = "features"

    def __init__(self, sample_rate: int, num_words: int):
        self.sample_rate = sample_rate
        self.num_words = num_words

    def score(self, wav_path):
        return features.compute_features(wav_path, self.sample_rate, self.num_words)


class DryRunScorer:
    """Placeholder for --dry-run: real scorer name, null properties."""

    def __init__(self, name: str, props: list[str]):
        self.name = name
        self._props = list(props)

    def score(self, wav_path):
        return {"dry_run": True, **{p: None for p in self._props}}


def resolve_device(requested: str) -> str:
    """``auto`` → cuda if torch sees one, else cpu; anything else passthrough."""
    if requested == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


class _ModelScorer:
    """Base for lazy-loading HF scorers: load on first use, free-able."""

    name = "model"

    def __init__(self, model_id: str, device: str):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None

    def _load(self):
        raise NotImplementedError

    def _score_loaded(self, wav_path):
        raise NotImplementedError

    def score(self, wav_path):
        if self._model is None:
            self._load()
        return self._score_loaded(wav_path)

    def free(self):
        """Drop the model so its VRAM can be reclaimed."""
        self._model = None
        self._processor = None
        if self._torch is not None and self.device == "cuda":
            self._torch.cuda.empty_cache()


def _wav_signal(wav_path):
    """Mono float32 numpy signal + its sample rate."""
    import soundfile as sf

    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def _load_16k(wav_path):
    """Mono float32 signal at 16 kHz — what the HF processors require.

    Piper wavs are 22050 Hz; the wav2vec2/whisper feature extractors only
    accept their trained rate, so resample here instead of per-call.
    """
    import librosa

    y, sr = _wav_signal(wav_path)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    return y.astype("float32", copy=False)


def _age_gender_classes():
    """Custom classes the audeering age/gender checkpoint requires.

    Defined at call time (not import time) so the module stays importable
    without torch installed; code follows the model card verbatim.
    """
    import torch
    import torch.nn as nn
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class ModelHead(nn.Module):
        def __init__(self, config, num_labels):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, num_labels)

        def forward(self, x, **kwargs):
            x = self.dropout(x)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            return self.out_proj(x)

    class AgeGenderModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = ModelHead(config, 1)
            self.gender = ModelHead(config, 3)
            self.init_weights()

        def forward(self, input_values):
            hidden_states = self.wav2vec2(input_values)[0]
            hidden_states = torch.mean(hidden_states, dim=1)
            age = self.age(hidden_states)
            gender = torch.softmax(self.gender(hidden_states), dim=1)
            return hidden_states, age, gender

    return AgeGenderModel


def _emotion_classes():
    """Custom classes the audeering emotion checkpoint requires (model card)."""
    import torch
    import torch.nn as nn
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x, **kwargs):
            x = self.dropout(x)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            return self.out_proj(x)

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.init_weights()

        def forward(self, input_values):
            hidden_states = self.wav2vec2(input_values)[0]
            hidden_states = torch.mean(hidden_states, dim=1)
            logits = self.classifier(hidden_states)
            return hidden_states, logits

    return EmotionModel


class AgeGenderScorer(_ModelScorer):
    name = "age_gender"

    def _load(self):
        import torch
        from transformers import Wav2Vec2Processor

        self._torch = torch
        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self._model = _age_gender_classes().from_pretrained(self.model_id)
        self._model = self._model.to(self.device).eval()

    def _score_loaded(self, wav_path):
        torch = self._torch
        y = _load_16k(wav_path)
        x = self._processor(y, sampling_rate=16000)["input_values"][0]
        x = torch.from_numpy(x).reshape(1, -1).to(self.device)
        with torch.no_grad():
            _, age, gender = self._model(x)
        g = gender[0].tolist()
        return {
            "age_years": round(float(age[0][0]) * 100.0, 1),
            "gender": {
                "female": round(g[0], 4),
                "male": round(g[1], 4),
                "child": round(g[2], 4),
            },
        }


class EmotionScorer(_ModelScorer):
    name = "emotion"

    def _load(self):
        import torch
        from transformers import Wav2Vec2Processor

        self._torch = torch
        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self._model = _emotion_classes().from_pretrained(self.model_id)
        self._model = self._model.to(self.device).eval()

    def _score_loaded(self, wav_path):
        torch = self._torch
        y = _load_16k(wav_path)
        x = self._processor(y, sampling_rate=16000)["input_values"][0]
        x = torch.from_numpy(x).reshape(1, -1).to(self.device)
        with torch.no_grad():
            _, logits = self._model(x)
        values = logits[0].tolist()
        return {dim: round(float(v), 4) for dim, v in zip(MODEL_PROPS["emotion"], values)}


class NaturalnessScorer(_ModelScorer):
    """MOS-style naturalness via the CALMOS XLS-R checkpoint (1-5)."""

    name = "naturalness"

    def _load(self):
        import torch
        from transformers import AutoModel

        self._torch = torch
        self._model = AutoModel.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self._model = self._model.to(self.device).eval()

    def _score_loaded(self, wav_path):
        out = self._model.predict(str(wav_path))
        if isinstance(out, (list, tuple)):
            out = out[0]
        return {"naturalness_mos": round(float(out), 3)}


class ClarityScorer(_ModelScorer):
    """Transcribe with Whisper and measure WER against the reference text."""

    name = "clarity"

    def __init__(self, model_id: str, device: str, reference_text: str):
        super().__init__(model_id, device)
        self.reference_text = reference_text

    def _load(self):
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(self.model_id)
        self._model = self._model.to(self.device).eval()

    def _score_loaded(self, wav_path):
        torch = self._torch
        y = _load_16k(wav_path)
        inputs = self._processor(
            y, sampling_rate=16000, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            ids = self._model.generate(**inputs)
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]
        return {"clarity_wer": round(wer(self.reference_text, text), 4)}


def build_scorers(
    config: dict,
    dry_run: bool = False,
    sample_rate: int = 22050,
    num_words: int = 32,
    reference_text: str = "",
) -> list:
    """FeatureScorer first, then one scorer per model property.

    In dry-run the model scorers are placeholders and no device is
    resolved; otherwise the device is resolved once and every model
    scorer is handed it.
    """
    out = [FeatureScorer(sample_rate, num_words)]
    if dry_run:
        for name, props in MODEL_PROPS.items():
            out.append(DryRunScorer(name, props))
        return out

    device = resolve_device(config["scoring"]["device"])
    models = config["models"]
    out.append(AgeGenderScorer(models["age_gender"], device))
    out.append(EmotionScorer(models["emotion"], device))
    out.append(NaturalnessScorer(models["naturalness"], device))
    out.append(ClarityScorer(models["clarity"], device, reference_text))
    return out
