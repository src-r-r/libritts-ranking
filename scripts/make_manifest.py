#!/usr/bin/env python3
"""Build ``data/samples/manifest.json``: a speaker-name -> wav-filename index.

The scored voices are keyed by speaker name (e.g. ``p100``) in
``data/scores/scores.json``; the sample audio files are named
``NNNN_<name>.wav`` (the speaker's zero-padded enumeration index). The
single-page browser (``web/``) needs a way to go from a speaker name to its
wav file without re-deriving the index, so this script scans the samples
directory and writes the mapping. Re-run it whenever samples are (re)generated.

Usage:
    python scripts/make_manifest.py            # uses the default paths
    python scripts/make_manifest.py --samples DIR --out FILE
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_SAMPLES = "data/samples"
DEFAULT_OUT = "data/samples/manifest.json"
# NNNN_<name>.wav  ->  <name>
_WAV = re.compile(r"^\d+_(?P<name>[^.]+)\.wav$")


def build_manifest(samples_dir: Path) -> dict[str, str]:
    """Return ``{speaker_name: wav_filename}`` for every sample in ``samples_dir``."""
    manifest: dict[str, str] = {}
    for entry in sorted(samples_dir.iterdir()):
        m = _WAV.match(entry.name)
        if m and entry.is_file():
            manifest[m.group("name")] = entry.name
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", default=DEFAULT_SAMPLES, help="samples directory")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output manifest path")
    args = ap.parse_args(argv)

    samples_dir = Path(args.samples)
    if not samples_dir.is_dir():
        print(f"error: samples directory not found: {samples_dir}", file=sys.stderr)
        return 1

    manifest = build_manifest(samples_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"wrote {len(manifest)} entries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
