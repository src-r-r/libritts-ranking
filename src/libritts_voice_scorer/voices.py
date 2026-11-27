"""Enumerate speakers from a Piper voice's onnx.json metadata.

A multi-speaker Piper voice (like en_US-libritts-high) ships a sidecar
``<name>.onnx.json`` whose ``speaker_id_map`` maps speaker keys (e.g.
``p3922``) to the integer ``speaker_id`` that Piper's ``SynthesisConfig``
expects. This module only reads that file; it never loads the model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Speaker:
    """One voice in a multi-speaker model."""

    name: str
    speaker_id: int


def load_speaker_map(json_path: Path) -> dict[str, int]:
    """Return ``{speaker_name: speaker_id}`` from a voice's onnx.json.

    Raises ``ValueError`` if the file has no ``speaker_id_map``.
    """
    with open(json_path) as f:
        meta = json.load(f)
    raw = meta.get("speaker_id_map")
    if not raw:
        raise ValueError(f"no speaker_id_map in {json_path}")
    return {str(k): int(v) for k, v in raw.items()}


def list_speakers(json_path: Path) -> list[Speaker]:
    """All speakers in the voice, sorted by ``speaker_id`` ascending."""
    smap = load_speaker_map(json_path)
    ordered = sorted(smap.items(), key=lambda kv: kv[1])
    return [Speaker(name=n, speaker_id=i) for n, i in ordered]


def sample_rate_for(json_path: Path) -> int:
    """The voice's sample rate (``audio.sample_rate``), defaulting to 22050."""
    with open(json_path) as f:
        meta = json.load(f)
    audio = meta.get("audio") or {}
    return int(audio.get("sample_rate", 22050))


def resolve_voice_files(voice_cfg: dict) -> tuple[Path, Path]:
    """Return ``(onnx_path, json_path)`` for a ``model`` config block.

    ``voice_cfg`` needs ``voice`` (name without ``.onnx``) and ``voices_dir``.
    """
    voices_dir = Path(voice_cfg["voices_dir"])
    name = voice_cfg["voice"]
    onnx_path = voices_dir / f"{name}.onnx"
    json_path = voices_dir / f"{name}.onnx.json"
    if not onnx_path.exists():
        raise FileNotFoundError(f"voice model not found: {onnx_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"voice metadata not found: {json_path}")
    return onnx_path, json_path
