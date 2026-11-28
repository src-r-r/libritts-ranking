# libritts-classy

Score and categorize the **904 speakers** in Piper's
`en_US-libritts-high` (LibriTTS, "onyx") text-to-speech model, one quality
property at a time, so the right voice can be picked for a personal chat app.

There is both a backend and frontend component to this.

`src` contains the scripts to sample and score the various libritts voices.

`web` contains the web page that filters the scored voices.

## Properties

Signal features (deterministic, librosa — no model involved):

| property             | meaning                                |
|----------------------|----------------------------------------|
| `pitch_mean_hz`      | average fundamental frequency (F0)     |
| `pitch_std_hz`       | F0 variability                         |
| `speech_rate_wps`    | words per second                       |
| `loudness_rms_db`    | RMS loudness in dBFS                   |
| `spectral_centroid_hz` | brightness                             |

Model scores (HuggingFace, loaded one at a time to keep VRAM low):

| property               | model | notes |
|------------------------|-------|-------|
| `gender` + `age_years` | `audeering/wav2vec2-large-robust-24-ft-age-gender` | female/male/child probs; age in years |
| `valence`/`arousal`/`dominance` | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | 0–1 regression |
| `naturalness_mos`      | `alefiury/CALMOS-XLS-R-300m-BRSpeech` | 1–5 |
| `clarity_wer`          | `openai/whisper-tiny` | WER vs. the known sample text; lower = clearer |

## Setup

Python 3.10+. The voices are already in `voices/` (copied from
personal-chat; gitignored).

```sh
pip install -e .     # pulls piper-tts, librosa, transformers, torch, ...
pytest               # unit tests (run without torch installed)
```

## Usage

```sh
voice-scorer run --dry-run --limit 5   # validate pipeline, no HF models
voice-scorer generate                  # synthesize 904 wavs (resumable)
voice-scorer score                     # score existing wavs (resumable)
voice-scorer run                       # everything, end to end
```

Options: `--config PATH` (default `config.yaml`), `--limit N`,
`--speakers p3922,p8699` (only some speakers), `--dry-run`.

Each model loads once, scores every sample, then is freed before the next
model loads (the RTX 3090 here is shared, so peak VRAM matters). Re-running
merges into the existing `scores.json`, so it's safe to interrupt.

The sample text (same for every speaker, ~10 s) is in `config.yaml`; it is
the reference transcript for the WER clarity score.

## Publishing (GitHub Pages)

The site is published at [libritts-ranking.github.io](https://libritts-ranking.github.io),
served from the `gh-pages` branch. That branch is **generated** — never edit
it by hand. After any change to `web/` or `data/`:

```sh
scripts/build-gh-pages.sh     # rebuilds the branch and pushes it
```

The build copies `web/*` to the branch root (the site is served at `/`),
adds `data/` as-is, and writes a `CNAME` with the domain. `web/app.js`
probes for the data directory at startup, so the same page works in a repo
checkout (`web/../data/`) and on Pages (`/data/`).

One-time GitHub setup (Settings → Pages): deploy from branch `gh-pages`,
`/ (root)`; custom domain `libritts-ranking.github.io`; then turn on
"Enforce HTTPS". Until the domain verifies, the site is also reachable at
`https://src-r-r.github.io/libritts-ranking/`.
