# AGENTS.md — LibriTTS Voice Scorer

Project: score the 904 speakers in Piper's `en_US-libritts-high` (LibriTTS
"onyx") TTS model on quality properties, so a good voice can be picked for
the personal-chat app. Analysis only — no frontend.

## Commands

```sh
pip install -e .            # installs console script: voice-scorer
pytest                      # unit tests (no torch needed)
voice-scorer run --dry-run --limit 5   # full pipeline, no HF models loaded
voice-scorer run            # the real thing (downloads + loads 4 HF models)
voice-scorer generate       # only: synthesize one wav per speaker
voice-scorer score          # only: score existing wavs
```

## Layout

- `src/libritts_voice_scorer/` — the package
  - `voices.py` — speaker enumeration from the onnx.json metadata
  - `features.py` — deterministic audio features (librosa, no models)
  - `samples.py` — Piper TTS generation (one wav per speaker, resumable)
  - `scorers.py` — HF model wrappers; each model loads **one at a time**
  - `scoring.py` — orchestration, resume-merge, JSON output
  - `cli.py` — argparse subcommands
- `tests/` — pytest, pure logic only (no torch, no piper at import time)
- `voices/` — onnx + json (gitignored, copied from personal-chat)
- `data/samples/` — generated wavs (gitignored), `data/scores/scores.json`
- `config.yaml` — sample text, model IDs, device

## Conventions

- TDD: tests first for pure logic; commit often; work on feature branches,
  never commit directly to `main`.
- Lazy imports: `torch`/`transformers`/`piper` are imported inside functions,
  never at module top level, so `--dry-run` and the test suite work without
  them installed.
- One HF model in VRAM at a time (RTX 3090 is shared with other jobs):
  load → score all → free, in that order, per scorer.
- Scores are merged into `data/scores/scores.json` per speaker, so re-runs
  are resumable and idempotent; the write is atomic (tmp file + rename).
- Resume is visible: generation reports `N/M already exist` up front (and
  skips loading Piper when nothing is missing); scoring skips
  (speaker, scorer) pairs already in scores.json, reports
  `N already scored, M to do` per scorer, and `--force` re-scores anyway.
- Keep it small: stdlib + numpy/librosa/piper + transformers/torch. No web
  framework, no database (JSON is the DB).
