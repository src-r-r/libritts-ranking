"""Tests for libritts_voice_scorer.scoring (orchestration + JSON output)."""
from __future__ import annotations

import json

from libritts_voice_scorer import scoring


def test_merge_scores_adds_new_speaker():
    assert scoring.merge_scores({}, {"p1": {"a": 1}}) == {"p1": {"a": 1}}


def test_merge_scores_keeps_old_subscores():
    existing = {"p1": {"speaker_id": 0, "features": {"a": 1}, "age_gender": {"x": 2}}}
    new = {"p1": {"speaker_id": 0, "emotion": {"v": 3}}}
    merged = scoring.merge_scores(existing, new)
    assert merged["p1"]["emotion"] == {"v": 3}
    assert merged["p1"]["features"] == {"a": 1}
    assert merged["p1"]["age_gender"] == {"x": 2}


def test_merge_scores_new_wins_on_conflict():
    existing = {"p1": {"features": {"a": 1}}}
    new = {"p1": {"features": {"a": 9}}}
    assert scoring.merge_scores(existing, new)["p1"]["features"] == {"a": 9}


def test_load_scores_missing_file(tmp_path):
    assert scoring.load_scores(tmp_path / "nope.json") == {}


def test_write_and_load_roundtrip(tmp_path):
    p = tmp_path / "scores.json"
    scoring.write_scores(p, {"p1": {"a": 1}})
    assert scoring.load_scores(p) == {"p1": {"a": 1}}
    # stable, human-inspectable JSON
    raw = json.loads(p.read_text())
    assert raw == {"p1": {"a": 1}}


def test_write_scores_creates_parent_dirs(tmp_path):
    p = tmp_path / "deep" / "nested" / "scores.json"
    scoring.write_scores(p, {})
    assert p.exists()


def test_write_scores_leaves_no_tmp_files(tmp_path):
    p = tmp_path / "scores.json"
    scoring.write_scores(p, {"p1": {}})
    assert [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []
