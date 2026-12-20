"""CLI entrypoint for DubSync Studio (`dubsync clip.mp4 --src en --tgt es`)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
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


def _cleanup_vast_instance(instance_id: str, *, destroy: bool) -> None:
    vast_bin = shutil.which("vastai")
    if not vast_bin:
        print(f"[vast] Warning: `vastai` CLI not found in PATH; manually clean up instance {instance_id}.", flush=True)
        return
    verb = "destroy" if destroy else "stop"
    print(f"[vast] Running `{verb} instance {instance_id}`...", flush=True)
    proc = subprocess.run(
        [vast_bin, verb, "instance", str(instance_id)],
        input="y\n" if destroy else None,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        print(f"[vast] Instance {instance_id} {verb} OK.", flush=True)
    else:
        print(f"[vast] Warning: {verb} returned {proc.returncode}: {proc.stderr.strip()}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dubsync",
        description="Dub and lip-sync a video on a single RTX 5090 (RunPod Serverless, Vast.ai, or local Docker).",
    )
    parser.add_argument("input", type=Path, help="Input MP4 file")
    parser.add_argument("--src", default="en", help="Source ISO-639-1 language (default: en)")
    parser.add_argument("--tgt", default="es", help="Target ISO-639-1 language (default: es)")
    parser.add_argument("--accent", default="", help="Target accent preset (defaults by --tgt)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<stem>_<tgt>)")
    parser.add_argument("--worker-url", default="", help="Direct RTX 5090 HTTP worker URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--worker-token", default="", help="Bearer token for --worker-url")
    parser.add_argument("--video-url", default="", help="Presigned GET URL for RunPod Serverless (>7.5 MB videos)")
    parser.add_argument("--output-put-url", default="", help="Presigned PUT URL for RunPod Serverless output MP4")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn target subtitles into video frames")
    parser.add_argument("--no-subtitles", action="store_true", help="Skip SRT/VTT subtitle generation")
    parser.add_argument("--stop-vast", default="", help="Stop Vast.ai instance ID when finished")
    parser.add_argument("--destroy-vast", default="", help="Destroy Vast.ai instance ID when finished")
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
        video_url=args.video_url,
        output_put_url=args.output_put_url,
    )

    try:
        res = run_dubbing_pipeline(src_mp4, out_dir, options, settings)
        print(
            f"\nDone: {res.final_dubbed_mp4 or out_dir}\n"
            f"Wall: {res.metrics['timings'].get('total_wall_s')}s | "
            f"All-in: ${res.metrics['costs_usd'].get('total', 0.0):.4f} "
            f"(${res.metrics.get('usd_per_min', 0.0):.3f}/min)",
            flush=True,
        )
        return 0
    finally:
        if args.destroy_vast:
            _cleanup_vast_instance(args.destroy_vast, destroy=True)
        elif args.stop_vast:
            _cleanup_vast_instance(args.stop_vast, destroy=False)


if __name__ == "__main__":
    raise SystemExit(main())
