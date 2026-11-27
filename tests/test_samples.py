"""Tests for libritts_voice_scorer.samples (Piper TTS generation)."""
from __future__ import annotations

import numpy as np
import soundfile as sf

from libritts_voice_scorer import samples
from libritts_voice_scorer.voices import Speaker


def _sp():
    return [Speaker(name="p200", speaker_id=0), Speaker(name="p100", speaker_id=1)]


def test_sample_filename_zero_padded():
    assert samples.sample_filename(0, "p3922") == "0000_p3922.wav"
    assert samples.sample_filename(903, "p12345") == "0903_p12345.wav"


def test_plan_generation_creates_dir_and_marks_all_needed(tmp_path):
    out = tmp_path / "out"
    plan = samples.plan_generation(_sp(), out)
    assert out.is_dir()
    assert all(needed for _, _, needed in plan)
    assert [p.name for _, p, _ in plan] == ["0000_p200.wav", "0001_p100.wav"]


def test_plan_generation_skips_existing(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "0000_p200.wav").write_bytes(b"existing")
    plan = samples.plan_generation(_sp(), out)
    needed = {sp.name: n for sp, _, n in plan}
    assert needed == {"p200": False, "p100": True}


def test_plan_generation_regenerates_zero_byte_files(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "0000_p200.wav").write_bytes(b"")
    plan = samples.plan_generation(_sp(), out)
    needed = {sp.name: n for sp, _, n in plan}
    assert needed == {"p200": True, "p100": True}


def test_generate_samples_calls_synth_only_for_missing(tmp_path, monkeypatch):
    """generate_samples must load the voice once, synthesize only missing
    wavs, and report every speaker in order."""
    out = tmp_path / "out"
    (out).mkdir()
    (out / "0000_p200.wav").write_bytes(b"existing")

    loads = []
    synthesized = []

    def fake_load(voice_path, json_path):
        loads.append((str(voice_path), str(json_path)))
        return object()

    def fake_synth(piper, voice, speaker, out_path, text):
        synthesized.append(speaker.name)
        # write a valid tiny wav so downstream feature code works
        sr = 22050
        y = (0.2 * np.sin(2 * np.pi * 300 * np.arange(sr // 2) / (sr / 2))).astype(np.float32)
        sf.write(str(out_path), y, sr)

    monkeypatch.setattr(samples, "load_piper_voice", fake_load)
    monkeypatch.setattr(samples, "synthesize_one", fake_synth)

    progress = []
    results = samples.generate_samples(
        tmp_path / "fake.onnx", tmp_path / "fake.onnx.json",
        _sp(), "hello there", out,
        progress=lambda i, n, name, action: progress.append((i, n, name, action)),
    )

    assert loads == [(str(tmp_path / "fake.onnx"), str(tmp_path / "fake.onnx.json"))]
    assert synthesized == ["p100"]  # only the missing one
    assert [(sp.name, p.name) for sp, p in results] == [
        ("p200", "0000_p200.wav"),
        ("p100", "0001_p100.wav"),
    ]
    assert progress == [
        (1, 2, "p200", "skipped"),
        (2, 2, "p100", "generated"),
    ]


def test_generate_samples_reports_existing_before_synthesizing(tmp_path, monkeypatch):
    """``summary(total, existing, todo)`` is called once, up front, so the
    user sees how many samples were already generated."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "0000_p200.wav").write_bytes(b"existing")

    monkeypatch.setattr(samples, "load_piper_voice", lambda a, b: object())
    monkeypatch.setattr(samples, "synthesize_one", lambda *a: None)

    summaries = []
    samples.generate_samples(
        tmp_path / "f.onnx", tmp_path / "f.onnx.json",
        _sp(), "hello", out,
        progress=lambda *a: None,
        summary=lambda total, existing, todo: summaries.append(
            (total, existing, todo)
        ),
    )
    assert summaries == [(2, 1, 1)]
