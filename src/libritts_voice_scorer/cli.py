"""argparse CLI: ``run`` (generate + score), ``generate``, ``score``.

``run`` is the full pipeline; the other two let you resume a half-finished
job. ``--dry-run`` scores with placeholder model scorers (no torch import)
but still synthesizes through Piper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import scoring, voices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-scorer",
        description="Score every LibriTTS speaker in the Piper onyx voice.",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="path to the YAML config (default: config.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        # Subparser-level --config with a suppressed default: overrides the
        # main parser's value only when actually given after the subcommand.
        p.add_argument(
            "--config", default=argparse.SUPPRESS,
            help="path to the YAML config (default: config.yaml)",
        )
        p.add_argument(
            "--dry-run", action="store_true",
            help="exercise the pipeline without loading any HF models",
        )
        p.add_argument(
            "--limit", type=int, default=None,
            help="only process the first N speakers",
        )
        p.add_argument(
            "--speakers", nargs="+", default=None,
            help="process only these speaker names (e.g. p3922 p3923)",
        )
        p.add_argument(
            "--force", action="store_true",
            help="re-score even when scores.json already has a value",
        )

    for name, helptext in (
        ("run", "generate missing samples, then score"),
        ("generate", "synthesize one wav per speaker"),
        ("score", "score samples that exist on disk"),
    ):
        p = sub.add_parser(name, help=helptext)
        add_common(p)
    return parser


def _print_generation(i: int, n: int, name: str, action: str) -> None:
    print(f"generate [{i}/{n}] {name}: {action}", flush=True)


def _print_scoring(scorer: str, i: int, n: int, name: str) -> None:
    print(f"score {scorer} [{i}/{n}] {name}", flush=True)


def _print_run(a, b, c, d) -> None:
    """One 4-arg callback usable by both generation and scoring."""
    if d in ("generated", "skipped"):
        print(f"generate [{a}/{b}] {c}: {d}", flush=True)
    else:
        print(f"score {a} [{b}/{c}] {d}", flush=True)


def _print_gen_summary(total: int, existing: int, todo: int) -> None:
    """Up-front generation status: what's already on disk vs. what's next."""
    if existing:
        print(f"generate: {existing}/{total} already exist", flush=True)
    if todo:
        print(f"generate: {todo} to generate", flush=True)
    if not existing and not todo:
        print("generate: nothing to do", flush=True)


def _print_score_summary(name: str, cached: int, todo: int) -> None:
    """Up-front per-scorer status: cached vs. to do for this run."""
    if todo:
        print(f"score {name}: {cached} already scored, {todo} to do", flush=True)
    else:
        print(f"score {name}: {cached} already scored", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = scoring.load_config(args.config)
    _onnx, json_path = voices.resolve_voice_files(config["model"])
    speakers = voices.list_speakers(json_path)
    speakers = scoring.select_speakers(speakers, args.limit, args.speakers)
    if not speakers:
        print("no speakers selected; nothing to do")
        return 1

    if args.command == "generate":
        scoring.run_generation(
            config, speakers, _print_generation, gen_summary=_print_gen_summary
        )
        print(f"done: {len(speakers)} sample(s) in {config['sample']['out_dir']}")
        return 0

    out_file = Path(config["scoring"]["out_file"])
    existing = scoring.load_scores(out_file)
    if args.command == "score":
        new = scoring.score_existing(
            config, speakers, args.dry_run, _print_scoring,
            existing=existing, force=args.force, summary=_print_score_summary,
        )
    else:
        new = scoring.run_pipeline(
            config, speakers, args.dry_run, _print_run,
            existing=existing, force=args.force,
            gen_summary=_print_gen_summary, score_summary=_print_score_summary,
        )

    merged = scoring.merge_scores(existing, new)
    scoring.write_scores(out_file, merged)
    print(f"wrote {len(new)} speaker score(s) to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
