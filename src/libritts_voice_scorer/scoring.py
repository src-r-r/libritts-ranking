"""Orchestration: config, generation + scoring pipelines, resume-merge, JSON.

``scores.json`` is the single source of truth: re-runs merge per speaker
(new values win, old subscores are kept) and the write is atomic.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from . import features, samples, scorers
from .voices import list_speakers, resolve_voice_files, sample_rate_for


def load_config(path: Path | str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def merge_scores(existing: dict, new: dict) -> dict:
    """Per-speaker shallow merge: new values win, old keys are preserved."""
    merged = {name: dict(props) for name, props in existing.items()}
    for name, props in new.items():
        merged.setdefault(name, {}).update(props)
    return merged


def load_scores(path: Path | str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def write_scores(path: Path | str, data: dict) -> None:
    """Atomic write (tmp file + rename); creates parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)


def select_speakers(speakers, limit: int | None = None, names: list[str] | None = None):
    """Filter by name (order preserved) and/or take the first ``limit``."""
    if names:
        wanted = set(names)
        speakers = [s for s in speakers if s.name in wanted]
    if limit is not None:
        speakers = speakers[:limit]
    return speakers


def score_wav(scorers, wav_path: Path | str) -> dict:
    """One wav through every scorer: ``{scorer_name: props}``."""
    return {s.name: s.score(wav_path) for s in scorers}


def is_scored(props) -> bool:
    """True when ``props`` holds a real result for a scorer.

    Dry-run placeholders (``dry_run: True`` with null properties) and
    missing/empty entries are not scored, so they get re-scored on a real
    run.
    """
    if not props or props.get("dry_run"):
        return False
    return any(v is not None for v in props.values())


def run_scoring(
    scorers, wav_files, progress=None, existing=None, force=False, summary=None
) -> dict:
    """Score every wav with every scorer → ``{speaker: {scorer: props}}``.

    Scorers run one at a time (load → score all → free) so at most one HF
    model sits in VRAM. With ``existing`` (the loaded scores.json),
    ``(speaker, scorer)`` pairs that are already scored are skipped unless
    ``force`` — a scorer with nothing to do is never loaded.

    ``progress(scorer_name, i, n, name)`` per scored wav; ``summary(scorer,
    cached, todo)`` once per scorer, up front.
    """
    existing = existing or {}
    results: dict = {}
    for scorer in scorers:
        todo = [
            (name, path)
            for name, path in wav_files
            if force or not is_scored(existing.get(name, {}).get(scorer.name))
        ]
        if summary:
            summary(scorer.name, len(wav_files) - len(todo), len(todo))
        for i, (name, path) in enumerate(todo, 1):
            results.setdefault(name, {})[scorer.name] = scorer.score(path)
            if progress:
                progress(scorer.name, i, len(todo), name)
        if hasattr(scorer, "free"):
            scorer.free()
    return results


def _build_scorers_for(config: dict, dry_run: bool):
    onnx_path, json_path = resolve_voice_files(config["model"])
    sr = sample_rate_for(json_path)
    text = config["sample"]["text"]
    return scorers.build_scorers(config, dry_run, sr, features.word_count(text), text)


def run_generation(config: dict, speakers, progress, gen_summary=None):
    """Generate missing samples for ``speakers`` → ``[(speaker, path)]``."""
    onnx_path, json_path = resolve_voice_files(config["model"])
    out_dir = Path(config["sample"]["out_dir"])
    return samples.generate_samples(
        onnx_path,
        json_path,
        speakers,
        config["sample"]["text"],
        out_dir,
        progress,
        summary=gen_summary,
    )


def run_pipeline(
    config: dict, speakers, dry_run: bool, progress,
    existing=None, force=False, gen_summary=None, score_summary=None,
):
    """generate → score → return new per-speaker scores (not yet merged).

    ``existing`` (loaded scores.json) + ``force`` make scoring resumable;
    the two ``*_summary`` callbacks report what was skipped vs. done.
    """
    wavs = run_generation(config, speakers, progress, gen_summary=gen_summary)
    scorers = _build_scorers_for(config, dry_run)
    return run_scoring(
        scorers,
        [(sp.name, p) for sp, p in wavs],
        progress,
        existing=existing,
        force=force,
        summary=score_summary,
    )


def score_existing(
    config: dict, speakers, dry_run: bool, progress,
    existing=None, force=False, summary=None,
):
    """Score samples that already exist on disk (no generation)."""
    out_dir = Path(config["sample"]["out_dir"])
    plan = samples.plan_generation(speakers, out_dir)
    wavs = [(sp.name, p) for sp, p, needed in plan if not needed]
    if not wavs:
        return {}
    scorers = _build_scorers_for(config, dry_run)
    return run_scoring(
        scorers, wavs, progress, existing=existing, force=force, summary=summary
    )
