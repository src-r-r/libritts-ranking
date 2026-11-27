"""Tests for libritts_voice_scorer.cli (parser + end-to-end dry-run)."""
from __future__ import annotations

import json

from libritts_voice_scorer import cli


def test_parser_run_defaults():
    args = cli.build_parser().parse_args(["run"])
    assert args.command == "run"
    assert args.config == "config.yaml"
    assert args.dry_run is False
    assert args.limit is None
    assert args.speakers is None


def test_parser_all_subcommands_share_flags():
    for cmd in ("run", "score", "generate"):
        args = cli.build_parser().parse_args(
            [cmd, "--dry-run", "--limit", "5", "--speakers", "p1", "p2"]
        )
        assert args.command == cmd
        assert args.dry_run is True
        assert args.limit == 5
        assert args.speakers == ["p1", "p2"]


def test_parser_explicit_config_path():
    args = cli.build_parser().parse_args(["--config", "other.yaml", "run"])
    assert args.config == "other.yaml"


def test_parser_requires_subcommand():
    import pytest

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def _fake_piper_module():
    """A stand-in ``piper`` module: PiperVoice.load → a voice whose
    synthesize_wav writes a 0.75 s 300 Hz sine as 16-bit PCM."""
    import sys

    import numpy as np
    import types

    mod = types.ModuleType("piper")

    class SynthesisConfig:
        def __init__(self, speaker_id=None, **kwargs):
            self.speaker_id = speaker_id

    class _Voice:
        def synthesize_wav(self, text, wav_file, config):
            sr = 22050
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sr)
            t = np.arange(int(sr * 0.75)) / sr
            frames = (0.5 * np.sin(2 * np.pi * 300 * t) * 32767).astype("<i2")
            wav_file.writeframes(frames.tobytes())

    class PiperVoice:
        @staticmethod
        def load(onnx_path, json_path):
            return _Voice()

    mod.PiperVoice = PiperVoice
    mod.SynthesisConfig = SynthesisConfig
    return mod


def _write_dry_env(tmp_path, monkeypatch) -> str:
    """Fake voices + config + piper stand-in; returns the config path."""
    import sys

    import yaml

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "en_US-libritts-high.onnx").write_bytes(b"fake-onnx")
    meta = {
        "audio": {"sample_rate": 22050, "quality": "high"},
        "num_speakers": 3,
        "speaker_id_map": {"p1": 0, "p2": 1, "p3": 2},
    }
    (voices_dir / "en_US-libritts-high.onnx.json").write_text(json.dumps(meta))

    cfg = {
        "model": {"voice": "en_US-libritts-high", "voices_dir": str(voices_dir)},
        "sample": {
            "text": "hello world this is a test",
            "out_dir": str(tmp_path / "samples"),
        },
        "scoring": {"out_file": str(tmp_path / "scores.json"), "device": "auto"},
        "models": {
            "age_gender": "x/y",
            "emotion": "x/y",
            "naturalness": "x/y",
            "clarity": "x/y",
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    monkeypatch.setitem(sys.modules, "piper", _fake_piper_module())
    return str(cfg_path)


def test_parser_force_flag():
    args = cli.build_parser().parse_args(["score", "--force"])
    assert args.force is True
    args = cli.build_parser().parse_args(["run"])
    assert args.force is False


def test_run_dry_run_end_to_end(tmp_path, monkeypatch):
    """Full ``run --dry-run``: piper-faked generation + placeholder scoring."""
    import sys

    cfg_path = _write_dry_env(tmp_path, monkeypatch)

    rc = cli.main(["run", "--config", cfg_path, "--dry-run", "--limit", "2"])
    assert rc == 0

    # only the limited speaker set got wavs, in index order
    wavs = sorted(p.name for p in (tmp_path / "samples").iterdir())
    assert wavs == ["0000_p1.wav", "0001_p2.wav"]

    scores = json.loads((tmp_path / "scores.json").read_text())
    assert set(scores) == {"p1", "p2"}
    for props in scores.values():
        assert props["features"]["pitch_mean_hz"] is not None
        for scorer in ("age_gender", "emotion", "naturalness", "clarity"):
            assert props[scorer]["dry_run"] is True
        assert props["naturalness"]["naturalness_mos"] is None
        assert props["clarity"]["clarity_wer"] is None

    # the dry run never imported torch
    assert "torch" not in sys.modules


def test_second_run_is_resumable(tmp_path, monkeypatch, capsys):
    """A re-run reports how many wavs already exist and how many scores
    are already in (dry-run) scores.json instead of silently skipping."""
    cfg_path = _write_dry_env(tmp_path, monkeypatch)

    assert cli.main(["run", "--config", cfg_path, "--dry-run", "--limit", "2"]) == 0
    capsys.readouterr()
    assert cli.main(["run", "--config", cfg_path, "--dry-run", "--limit", "2"]) == 0
    out = capsys.readouterr().out

    assert "2/2 already exist" in out  # generation resume
    assert "score features: 2 already scored" in out  # real scores kept
    # dry-run placeholders are NOT treated as real: they get re-scored
    assert "score age_gender: 0 already scored, 2 to do" in out


def test_force_rescores_everything(tmp_path, monkeypatch, capsys):
    cfg_path = _write_dry_env(tmp_path, monkeypatch)

    assert cli.main(["run", "--config", cfg_path, "--dry-run", "--limit", "2"]) == 0
    capsys.readouterr()
    assert (
        cli.main(
            ["run", "--config", cfg_path, "--dry-run", "--limit", "2", "--force"]
        )
        == 0
    )
    out = capsys.readouterr().out

    assert "score features: 0 already scored, 2 to do" in out
