"""Tests for libritts_voice_scorer.voices (speaker enumeration)."""
from __future__ import annotations

from pathlib import Path

import pytest

from libritts_voice_scorer import voices

REAL_JSON = Path(__file__).resolve().parent.parent / "voices" / "en_US-libritts-high.onnx.json"


def test_load_speaker_map(fake_voice_json):
    m = voices.load_speaker_map(fake_voice_json)
    assert m == {"p100": 2, "p200": 0, "p300": 1}
    assert all(isinstance(v, int) for v in m.values())


def test_load_speaker_map_requires_map(tmp_path):
    p = tmp_path / "nope.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="speaker_id_map"):
        voices.load_speaker_map(p)


def test_list_speakers_sorted_by_id(fake_voice_json):
    sp = voices.list_speakers(fake_voice_json)
    assert [s.speaker_id for s in sp] == [0, 1, 2]
    assert [s.name for s in sp] == ["p200", "p300", "p100"]


def test_real_voice_json_has_904_unique_speakers():
    if not REAL_JSON.exists():
        pytest.skip("real onyx json not present")
    m = voices.load_speaker_map(REAL_JSON)
    assert len(m) == 904
    assert set(m.values()) == set(range(904))


def test_sample_rate_for(fake_voice_json):
    assert voices.sample_rate_for(fake_voice_json) == 22050


def test_resolve_voice_files(fake_voice_json, tmp_path):
    onnx = fake_voice_json.parent / "fake.onnx"
    onnx.write_bytes(b"dummy")
    onnx_path, json_path = voices.resolve_voice_files(
        {"voice": "fake", "voices_dir": str(fake_voice_json.parent)}
    )
    assert onnx_path == onnx
    assert json_path == fake_voice_json


def test_resolve_voice_files_missing_onnx(fake_voice_json):
    with pytest.raises(FileNotFoundError, match="fake.onnx"):
        voices.resolve_voice_files(
            {"voice": "fake", "voices_dir": str(fake_voice_json.parent)}
        )
