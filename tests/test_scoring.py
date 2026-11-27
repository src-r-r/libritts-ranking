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


class _FakeScorer:
    """Records every wav it is asked to score."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def score(self, wav_path):
        self.calls.append(wav_path)
        return {"v": 1}

    def free(self):
        pass


def test_run_scoring_scores_all_when_no_existing(sine_wav):
    s = _FakeScorer("m")
    results = scoring.run_scoring([s], [("p1", sine_wav)])
    assert results == {"p1": {"m": {"v": 1}}}
    assert len(s.calls) == 1


def test_run_scoring_skips_already_scored(sine_wav):
    """Resumability: (speaker, scorer) pairs present in ``existing`` are
    not re-scored."""
    s = _FakeScorer("m")
    existing = {"p1": {"m": {"v": 9}}}
    results = scoring.run_scoring(
        [s], [("p1", sine_wav), ("p2", sine_wav)], existing=existing
    )
    assert results == {"p2": {"m": {"v": 1}}}  # p1 kept via merge, not re-run
    assert len(s.calls) == 1


def test_run_scoring_rescores_dry_run_placeholders(sine_wav):
    s = _FakeScorer("m")
    existing = {"p1": {"m": {"dry_run": True, "v": None}}}
    results = scoring.run_scoring([s], [("p1", sine_wav)], existing=existing)
    assert results["p1"]["m"] == {"v": 1}
    assert len(s.calls) == 1


def test_run_scoring_force_rescores_everything(sine_wav):
    s = _FakeScorer("m")
    existing = {"p1": {"m": {"v": 9}}, "p2": {"m": {"v": 8}}}
    results = scoring.run_scoring(
        [s], [("p1", sine_wav), ("p2", sine_wav)], existing=existing, force=True
    )
    assert set(results) == {"p1", "p2"}
    assert len(s.calls) == 2


def test_run_scoring_reports_cached_split(sine_wav):
    s = _FakeScorer("m")
    summaries = []
    existing = {"p1": {"m": {"v": 9}}}
    scoring.run_scoring(
        [s], [("p1", sine_wav), ("p2", sine_wav)], existing=existing,
        summary=lambda name, cached, todo: summaries.append((name, cached, todo)),
    )
    assert summaries == [("m", 1, 1)]


def test_is_scored():
    assert scoring.is_scored({"v": 1}) is True
    assert scoring.is_scored({"dry_run": True, "v": None}) is False
    assert scoring.is_scored(None) is False
    assert scoring.is_scored({}) is False
