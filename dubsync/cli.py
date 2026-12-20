"""CLI entrypoint for DubSync Studio (`dubsync clip.mp4 --src en --tgt es`)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dubsync.config import Settings
from dubsync.pipeline import run_dubbing_pipeline
from dubsync.types import DubOptions

DEFAULT_ACCENTS: dict[str, str] = {
    "es": "Spain (Castilian Madrid)",
    "en": "American (Natural US)",
    "fr": "France (Parisian Metropolitan)",
    "de": "Germany (Standard German)",
    "pt": "Brazil (Standard Brazilian)",
    "it": "Italy (Standard Italian)",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dubsync",
        description="Dub and lip-sync a video on a single local RTX 5090 GPU (in-process or local Docker worker).",
    )
    parser.add_argument("input", type=Path, help="Input MP4 file")
    parser.add_argument("--src", default="en", help="Source ISO-639-1 language (default: en)")
    parser.add_argument("--tgt", default="es", help="Target ISO-639-1 language (default: es)")
    parser.add_argument("--accent", default="", help="Target accent preset (defaults by --tgt)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<stem>_<tgt>)")
    parser.add_argument("--worker-url", default="", help="Optional local HTTP worker URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--worker-token", default="", help="Bearer token for --worker-url")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn target subtitles into video frames")
    parser.add_argument("--no-subtitles", action="store_true", help="Skip SRT/VTT subtitle generation")
    args = parser.parse_args(argv)

    src_mp4 = args.input.expanduser().resolve()
    if not src_mp4.exists():
        print(f"Error: input file not found: {src_mp4}", file=sys.stderr)
        return 1

    if args.worker_url:
        os.environ["DUBSYNC_WORKER_URL"] = args.worker_url
    if args.worker_token:
        os.environ["DUBSYNC_WORKER_TOKEN"] = args.worker_token

    settings = Settings.from_env()
    accent = args.accent.strip() or DEFAULT_ACCENTS.get(args.tgt.lower(), args.tgt)
    out_dir = (args.out or (Path("outputs") / f"{src_mp4.stem}_{args.tgt}")).expanduser().resolve()

    options = DubOptions(
        source_lang=args.src,
        target_lang=args.tgt,
        accent=accent,
        enable_subtitles=not args.no_subtitles,
        burn_subtitles=args.burn_subtitles,
    )

    res = run_dubbing_pipeline(src_mp4, out_dir, options, settings)
    print(
        f"\nDone: {res.final_dubbed_mp4 or out_dir}\n"
        f"Wall: {res.metrics['timings'].get('total_wall_s')}s | "
        f"Est. cost: ${res.metrics['costs_usd'].get('total', 0.0):.4f} "
        f"(${res.metrics.get('usd_per_min', 0.0):.3f}/min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
