"""CLI entrypoint for LibreDub (`libredub clip.mp4 --src en --tgt es`, or `prepare` / `voice` / `render` / `guide`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from libredub.config import Settings
from libredub.guide import AGENT_GUIDE
from libredub.pipeline import run_dubbing_pipeline
from libredub.stages import run_prepare_stage, run_render_stage, run_voice_stage
from libredub.types import DubOptions

DEFAULT_ACCENTS: dict[str, str] = {
    "es": "Spain (Castilian Madrid)",
    "en": "American (Natural US)",
    "fr": "France (Parisian Metropolitan)",
    "de": "Germany (Standard German)",
    "pt": "Brazil (Standard Brazilian)",
    "it": "Italy (Standard Italian)",
}

_SUBCOMMANDS = ("prepare", "voice", "render", "guide")


def _apply_worker_args(args: argparse.Namespace) -> None:
    if getattr(args, "worker_url", ""):
        os.environ["LIBREDUB_WORKER_URL"] = args.worker_url
    if getattr(args, "worker_token", ""):
        os.environ["LIBREDUB_WORKER_TOKEN"] = args.worker_token


def _run_subcommand(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="libredub",
        description="Composable LibreDub CLI stages (`prepare`, `voice`, `render`, `guide`).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("guide", help="Print the agent workflow guide (same as repo-root AGENTS.md)")

    p_prep = sub.add_parser("prepare", help="Stage 1: stems, face tracks, proxy MP4, and optional Whisper ASR")
    p_prep.add_argument("input", type=Path, help="Input video file")
    p_prep.add_argument("--out", type=Path, required=True, help="Working directory for staged outputs")
    p_prep.add_argument("--src", default="", help="Optional source ISO-639-1 language hint for Whisper")
    p_prep.add_argument(
        "--with-whisper",
        action="store_true",
        help="Run local Whisper large-v3-turbo ASR + vocal-tail detection (for agents without native audio input)",
    )
    p_prep.add_argument("--worker-url", default="", help="Optional HTTP GPU worker URL (e.g. http://127.0.0.1:8080)")
    p_prep.add_argument("--worker-token", default="", help="Bearer token for --worker-url")

    p_voice = sub.add_parser("voice", help="Stage 3: voice cloning & Drama 3 synthesis from an authored dub_script.vtt")
    p_voice.add_argument("input", type=Path, help="Input video file")
    p_voice.add_argument("--script", type=Path, required=True, help="Authored WebVTT dubbing script (`dub_script.vtt`)")
    p_voice.add_argument("--out", type=Path, required=True, help="Working directory created by `libredub prepare`")
    p_voice.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Skip external LLM duration rewrites and write `voice/timing_report.json` for the calling agent",
    )
    p_voice.add_argument("--worker-url", default="", help="Optional HTTP GPU worker URL")
    p_voice.add_argument("--worker-token", default="", help="Bearer token for --worker-url")

    p_ren = sub.add_parser("render", help="Stage 4: TBDub lip-sync, remux, subtitles, and optional NLE bundle")
    p_ren.add_argument("input", type=Path, help="Input video file")
    p_ren.add_argument("--out", type=Path, required=True, help="Working directory populated by `prepare` and `voice`")
    p_ren.add_argument(
        "--face-overrides",
        type=Path,
        default=None,
        help="Optional JSON overrides for ambiguous shots (defaults to `<out>/face_overrides.json` if present)",
    )
    p_ren.add_argument("--nle-bundle", action="store_true", help="Export DaVinci Resolve & Premiere Pro timeline bundle")
    p_ren.add_argument("--burn-subtitles", action="store_true", help="Burn target subtitles into video frames")
    p_ren.add_argument("--no-subtitles", action="store_true", help="Skip SRT/VTT subtitle generation")
    p_ren.add_argument("--worker-url", default="", help="Optional HTTP GPU worker URL")
    p_ren.add_argument("--worker-token", default="", help="Bearer token for --worker-url")

    args = parser.parse_args(argv)
    if args.cmd == "guide":
        print(AGENT_GUIDE, end="", flush=True)
        return 0
    src_mp4 = args.input.expanduser().resolve()
    if not src_mp4.exists():
        print(f"Error: input file not found: {src_mp4}", file=sys.stderr)
        return 1
    _apply_worker_args(args)
    settings = Settings.from_env()
    out_dir = args.out.expanduser().resolve()

    if args.cmd == "prepare":
        res = run_prepare_stage(
            src_mp4, out_dir, settings, source_lang=args.src, with_whisper=bool(args.with_whisper)
        )
    elif args.cmd == "voice":
        script_vtt = args.script.expanduser().resolve()
        if not script_vtt.exists():
            print(f"Error: script VTT not found: {script_vtt}", file=sys.stderr)
            return 1
        res = run_voice_stage(src_mp4, script_vtt, out_dir, settings, no_rewrite=bool(args.no_rewrite))
    else:
        ov = args.face_overrides.expanduser().resolve() if args.face_overrides else None
        if ov is not None and not ov.exists():
            print(f"Error: face overrides file not found: {ov}", file=sys.stderr)
            return 1
        res = run_render_stage(
            src_mp4,
            out_dir,
            settings,
            face_overrides_path=ov,
            nle_bundle=bool(args.nle_bundle),
            enable_subtitles=not args.no_subtitles,
            burn_subtitles=bool(args.burn_subtitles),
        )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in _SUBCOMMANDS:
        return _run_subcommand(raw_argv)

    parser = argparse.ArgumentParser(
        prog="libredub",
        description="Dub and lip-sync a video on a single local 16 GB+ NVIDIA GPU (in-process or local Docker worker). "
        "Also supports composable subcommands: `libredub prepare|voice|render|guide`.",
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
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Stop after Stage 2 and write an editable standard WebVTT script (`dub_script.vtt`) with speaker clone refs and cues",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Resume from an edited WebVTT dubbing script (skips Stage 2 and re-renders only edited lines when cached)",
    )
    parser.add_argument(
        "--nle-bundle",
        action="store_true",
        help="Export DaVinci Resolve & Adobe Premiere Pro delivery bundle (48 kHz 24-bit WAV stems, ProRes 4444 alpha overlays, timeline.otio + timeline_fcp7.xml)",
    )
    args = parser.parse_args(argv)

    src_mp4 = args.input.expanduser().resolve()
    if not src_mp4.exists():
        print(f"Error: input file not found: {src_mp4}", file=sys.stderr)
        return 1

    script_vtt = args.script.expanduser().resolve() if args.script else None
    if script_vtt is not None and not script_vtt.exists():
        print(f"Error: script VTT not found: {script_vtt}", file=sys.stderr)
        return 1

    if args.worker_url:
        os.environ["LIBREDUB_WORKER_URL"] = args.worker_url
    if args.worker_token:
        os.environ["LIBREDUB_WORKER_TOKEN"] = args.worker_token

    settings = Settings.from_env()
    accent = args.accent.strip() or DEFAULT_ACCENTS.get(args.tgt.lower(), args.tgt)
    out_dir = (args.out or (Path("outputs") / f"{src_mp4.stem}_{args.tgt}")).expanduser().resolve()

    options = DubOptions(
        source_lang=args.src,
        target_lang=args.tgt,
        accent=accent,
        enable_subtitles=not args.no_subtitles,
        burn_subtitles=args.burn_subtitles,
        plan_only=bool(args.plan_only),
        script_vtt=script_vtt,
        nle_bundle=bool(args.nle_bundle),
    )

    res = run_dubbing_pipeline(src_mp4, out_dir, options, settings)
    primary_out = (
        res.script_vtt
        if options.plan_only
        else (res.final_dubbed_mp4 or out_dir)
    )
    extra = f" | NLE bundle: {res.nle_bundle_dir}" if res.nle_bundle_dir else ""
    print(
        f"\nDone: {primary_out}{extra}\n"
        f"Wall: {res.metrics['timings'].get('total_wall_s')}s | "
        f"Est. cost: ${res.metrics['costs_usd'].get('total', 0.0):.4f} "
        f"(${res.metrics.get('usd_per_min', 0.0):.3f}/min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
