"""Piper TTS generation: one wav per speaker, resumable.

The voice (onnx) is loaded exactly once; speakers whose sample already
exists (non-empty) are skipped, so an interrupted run can resume.
"""
from __future__ import annotations

import wave
from pathlib import Path

from .voices import Speaker


def sample_filename(index: int, name: str) -> str:
    """``NNNN_<name>.wav`` — the speaker's position, zero-padded to 4 digits."""
    return f"{index:04d}_{name}.wav"


def plan_generation(
    speakers: list[Speaker], out_dir: Path | str
) -> list[tuple[Speaker, Path, bool]]:
    """Return ``(speaker, path, needed)`` for every speaker.

    Creates ``out_dir`` if missing. ``needed`` is False only when a sample
    already exists and is non-empty (zero-byte files get regenerated).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan: list[tuple[Speaker, Path, bool]] = []
    for i, sp in enumerate(speakers):
        p = out_dir / sample_filename(i, sp.name)
        needed = not (p.exists() and p.stat().st_size > 0)
        plan.append((sp, p, needed))
    return plan


def load_piper_voice(onnx_path: Path | str, json_path: Path | str):
    """Load a PiperVoice. Module-level so tests can monkeypatch it."""
    import piper  # type: ignore

    return piper.PiperVoice.load(str(onnx_path), str(json_path))


def synthesize_one(piper_mod, voice, speaker: Speaker, out_path: Path | str, text: str):
    """Render ``text`` with ``speaker``'s speaker_id into ``out_path``."""
    with wave.open(str(out_path), "wb") as wav_file:
        voice.synthesize_wav(
            text, wav_file, piper_mod.SynthesisConfig(speaker_id=speaker.speaker_id)
        )


def generate_samples(
    onnx_path: Path | str,
    json_path: Path | str,
    speakers: list[Speaker],
    text: str,
    out_dir: Path | str,
    progress,
    summary=None,
) -> list[tuple[Speaker, Path]]:
    """Generate every missing sample; return ``[(speaker, path)]`` in order.

    ``progress(i, n, name, action)`` is called once per speaker with
    ``action`` in ``{"skipped", "generated"}``. ``summary(total, existing,
    todo)`` is called once, up front, before anything is synthesized, so a
    fully-resumed run reports its skip counts without loading the voice.
    """
    plan = plan_generation(speakers, out_dir)
    n = len(plan)
    todo = sum(1 for _, _, needed in plan if needed)
    if summary:
        summary(n, n - todo, todo)
    if todo == 0:
        return [(sp, p) for sp, p, _ in plan]

    import piper  # type: ignore

    voice = load_piper_voice(onnx_path, json_path)
    results: list[tuple[Speaker, Path]] = []
    for i, (sp, p, needed) in enumerate(plan, 1):
        if needed:
            synthesize_one(piper, voice, sp, p, text)
            action = "generated"
        else:
            action = "skipped"
        progress(i, n, sp.name, action)
        results.append((sp, p))
    return results
