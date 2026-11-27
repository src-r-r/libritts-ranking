# TODO — LibriTTS Voice Scorer

Project: analyze & categorize the 904 speakers in the Piper
`en_US-libritts-high` (LibriTTS, "onyx") TTS model so the right voice can be
picked for personal-chat.

## Requirements checklist

- [x] R1: Copy the onyx voices (onnx + json) from personal-chat into this repo
- [x] R2: Pick a set of quality "properties" to score every voice on
- [x] R3: Find concrete HuggingFace models for each model-based property
- [x] R4: Script to generate one TTS sample per voice (904 wavs)
- [x] R5: Script that runs each sample through the models and scores each property
- [x] R6: Record all scores in a JSON file (single, human-inspectable output)
- [x] R7: Dry-run mode that exercises the whole pipeline without loading any models
- [x] R8: Keep it small: no frontend, analysis only

## Property set (R2)

Signal features (deterministic, no model):
- `pitch_mean_hz` / `pitch_std_hz` — fundamental frequency level & variability (librosa pyin)
- `speech_rate_wps` — words per second
- `loudness_rms_db` — RMS loudness in dBFS
- `spectral_centroid_hz` — brightness

Model scores (HuggingFace):
- `gender` (female/male/child probs) + `age_years` — `audeering/wav2vec2-large-robust-24-ft-age-gender`
- `valence` / `arousal` / `dominance` — `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
- `naturalness_mos` (1–5) — `alefiury/CALMOS-XLS-R-300m-BRSpeech`
- `clarity_wer` (0–1, lower = clearer) — `openai/whisper-tiny` WER vs. known sample text

## Tasks

- [x] T1: Project scaffold (docs, git, pyproject, config)
- [x] T2: `voices.py` — enumerate speakers from the onnx.json metadata
- [x] T3: `features.py` — deterministic audio features
- [x] T4: `samples.py` — Piper TTS generation (one wav per speaker, resumable)
- [x] T5: `scorers.py` — HF model wrappers (one-at-a-time loading, low VRAM)
- [x] T6: `scoring.py` — orchestration + JSON output
- [x] T7: `cli.py` — `generate` / `score` / `run` subcommands, `--dry-run`, `--limit`
- [x] T8: Unit tests (TDD) for pure logic
- [x] T9: Dry-run validation (no model loading)
- [ ] T10: User runs the real thing: `voice-scorer run`
