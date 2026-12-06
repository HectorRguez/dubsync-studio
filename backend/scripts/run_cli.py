#!/usr/bin/env python3
"""Headless CLI runner for DubSync Studio's single commercial-safe 5-stage pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.pipeline.runner import run_dubbing_pipeline
from app.schemas import PipelineOptions, SegmentOverride, StageName, StageStatus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DubSync Studio CLI — 100% Commercial-Safe 5-Stage Video Dubbing & 512x512 Lip-Sync",
    )
    parser.add_argument("--input", "-i", required=True, type=Path, help="Input video file (.mp4/.mov/.mkv)")
    parser.add_argument("--output-dir", "-o", required=True, type=Path, help="Output job directory")
    parser.add_argument("--source-lang", default="en", help="Source ISO-639-1 language code (default: en)")
    parser.add_argument("--target-lang", default="es", help="Target ISO-639-1 language code (default: es)")
    parser.add_argument(
        "--accent",
        default="Spain (Castilian Madrid)",
        help="Target regional accent preset for Gemma 4 direction & VoiceDesign bootstrap",
    )
    parser.add_argument(
        "--accent-style-prompt",
        default="",
        help="Optional free-form voice, dialect, idiom, and delivery guidance",
    )
    parser.add_argument(
        "--dialect-anchor",
        type=Path,
        default=None,
        help="Optional path to a ~5s native human dialect anchor WAV clip",
    )
    parser.add_argument(
        "--multi-speaker",
        action="store_true",
        help="Enable Multi-Speaker Podcast Mode (WavLM-SV + MediaPipe + Gemma 4 + 2-pass LatentSync)",
    )
    parser.add_argument("--pause-threshold", type=float, default=0.35, help="Pause split gap in seconds")
    parser.add_argument("--inference-steps", type=int, default=20, help="LatentSync diffusion steps")
    parser.add_argument("--guidance-scale", type=float, default=1.5, help="LatentSync guidance scale")
    parser.add_argument("--no-room-tone", action="store_true", help="Disable BS-RoFormer Music+SFX/room-tone mix")
    parser.add_argument("--target-lufs", type=float, default=-16.0, help="Target vocal mastering loudness (LUFS)")
    parser.add_argument("--gender-hint", choices=["auto", "male", "female"], default="auto")
    parser.add_argument("--no-subtitles", action="store_true", help="Disable zero-cost SRT/VTT subtitle generation")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn styled target subtitles into video frames")
    parser.add_argument(
        "--segments-override-json",
        type=Path,
        default=None,
        help="Optional JSON file containing human-edited [{start, end, text, source_text?, speaker_id?, speaker_slot?}, ...]",
    )
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU mock pipeline")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        print(f"Error: input file does not exist: {args.input}", file=sys.stderr)
        return 1

    settings = get_settings()
    if args.mock:
        settings = settings.model_copy(update={"mock_pipeline": True})

    overrides = None
    if args.segments_override_json:
        raw = json.loads(args.segments_override_json.read_text(encoding="utf-8"))
        overrides = [SegmentOverride.model_validate(item) for item in raw]

    options = PipelineOptions(
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        accent=args.accent,
        accent_style_prompt=args.accent_style_prompt,
        dialect_anchor_path=str(args.dialect_anchor.resolve()) if args.dialect_anchor else None,
        multi_speaker=args.multi_speaker,
        pause_threshold_s=args.pause_threshold,
        inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
        mix_room_tone=not args.no_room_tone,
        target_lufs=args.target_lufs,
        speaker_gender_hint=args.gender_hint,
        enable_subtitles=not args.no_subtitles,
        burn_subtitles=args.burn_subtitles,
        segments_override=overrides,
    )

    job_dir = args.output_dir.resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    source_copy = job_dir / "source.mp4"
    if args.input.resolve() != source_copy:
        shutil.copy2(args.input, source_copy)

    def on_stage(stage: StageName, status: StageStatus, progress: float, msg: str) -> None:
        print(f"[{stage.value.upper():9s}] {status.value.upper():9s} ({progress:5.1f}%) — {msg}", flush=True)

    def on_log(line: str) -> None:
        print(f"  | {line}", flush=True)

    artifacts = run_dubbing_pipeline(
        source_copy,
        job_dir,
        options,
        settings,
        stage_cb=on_stage,
        log_cb=on_log,
    )

    print("\nPipeline complete!")
    print(f"  Final video : {artifacts.final_dubbed_mp4}")
    print(f"  Dubbed WAV  : {artifacts.dubbed_audio_wav}")
    print(f"  Dry vocals  : {artifacts.dubbed_vocals_dry_wav}")
    print(f"  Vocals stem : {artifacts.vocals_stem_wav}")
    print(f"  BG stem     : {artifacts.bg_stem_wav}")
    for slot_key, track_path in sorted(artifacts.speaker_dry_tracks.items()):
        print(f"  Speaker {slot_key:<5s}: {track_path}")
    if artifacts.subtitles_target_srt:
        print(f"  Target SRT  : {artifacts.subtitles_target_srt}")
        print(f"  Target VTT  : {artifacts.subtitles_target_vtt}")
        print(f"  Source SRT  : {artifacts.subtitles_source_srt}")
        print(f"  Source VTT  : {artifacts.subtitles_source_vtt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
