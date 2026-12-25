"""CLI entrypoint for LibreDub (`libredub prepare` / `voice` / `render` / `guide`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

from libredub.config import Settings
from libredub.guide import AGENT_GUIDE
from libredub.stages import run_prepare_stage, run_render_stage, run_voice_stage


def _apply_worker_args(args: argparse.Namespace) -> None:
    if args.worker_url:
        os.environ["LIBREDUB_WORKER_URL"] = args.worker_url
    if args.worker_token:
        os.environ["LIBREDUB_WORKER_TOKEN"] = args.worker_token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="libredub",
        description="Agent-driven single-GPU video dubbing and lip-sync CLI (`prepare`, `voice`, `render`, `guide`).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("guide", help="Print the agent workflow guide (same as repo-root AGENTS.md)")

    p_prep = sub.add_parser("prepare", help="Stage 1: stems, face tracks, proxy MP4, and optional Whisper ASR")
    p_prep.add_argument("--out", type=Path, required=True, help="Working directory for staged outputs")
    p_prep.add_argument("--src", default="", help="Optional source ISO-639-1 language hint for Whisper")
    p_prep.add_argument(
        "--with-whisper",
        action="store_true",
        help="Run local Whisper large-v3-turbo ASR + vocal-tail detection (for agents without native audio input)",
    )

    p_voice = sub.add_parser("voice", help="Stage 3: voice cloning & Drama 3 synthesis from an authored dub_script.vtt")
    p_voice.add_argument("--script", type=Path, required=True, help="Authored WebVTT dubbing script (`dub_script.vtt`)")
    p_voice.add_argument("--out", type=Path, required=True, help="Working directory created by `libredub prepare`")

    p_ren = sub.add_parser("render", help="Stage 4: TBDub lip-sync, remux, subtitles, and optional NLE bundle")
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

    for p in (p_prep, p_voice, p_ren):
        p.add_argument("input", type=Path, help="Input video file")
        p.add_argument("--worker-url", default="", help="Optional HTTP GPU worker URL (e.g. http://127.0.0.1:8080)")
        p.add_argument("--worker-token", default="", help="Bearer token for --worker-url")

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

    try:
        # The stages and an in-process GPU worker print progress; stdout is only for the JSON result.
        with contextlib.redirect_stdout(sys.stderr):
            if args.cmd == "prepare":
                res = run_prepare_stage(
                    src_mp4, out_dir, settings, source_lang=args.src, with_whisper=bool(args.with_whisper)
                )
            elif args.cmd == "voice":
                script_vtt = args.script.expanduser().resolve()
                if not script_vtt.exists():
                    print(f"Error: script VTT not found: {script_vtt}", file=sys.stderr)
                    return 1
                res = run_voice_stage(src_mp4, script_vtt, out_dir, settings)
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
    except (FileNotFoundError, ValueError) as exc:  # a missing earlier stage, or a mistake in an input file
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
