#!/usr/bin/env python3
"""Headless CLI runner for the DubSync Studio 5-stage dubbing pipeline."""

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
        description="DubSync Studio CLI — 100% Apache 2.0 / MIT AI Video Dubbing & Lip-Sync",
    )
    parser.add_argument("--input", "-i", required=True, type=Path, help="Input video file (.mp4/.mov/.mkv)")
    parser.add_argument("--output-dir", "-o", required=True, type=Path, help="Output job directory")
    parser.add_argument("--source-lang", default="en", help="Source ISO language code (default: en)")
    parser.add_argument("--target-lang", default="es", help="Target ISO language code (default: es)")
    parser.add_argument(
        "--accent",
        default="Castilian Spanish (Spain)",
        help="Target regional accent style for VoiceDesign bootstrap",
    )
    parser.add_argument(
        "--stem-model",
        choices=["mel_band_roformer_ep3005", "bs_roformer_ep317"],
        default="mel_band_roformer_ep3005",
    )
    parser.add_argument(
        "--asr-engine",
        choices=["parakeet_qwen3_aligned", "parakeet_onnx", "qwen3_asr_aligned"],
        default="parakeet_qwen3_aligned",
    )
    parser.add_argument("--pause-threshold", type=float, default=0.35, help="Pause split gap in seconds")
    parser.add_argument(
        "--translator",
        choices=[
            "local_qwen3_1_7b",
            "local_qwen3_4b",
            "local_hy_mt_1_8b",
            "openai_compatible",
            "segments_override",
        ],
        default="local_qwen3_1_7b",
        help="Translation preset (default: local_qwen3_1_7b -> Qwen/Qwen3-1.7B)",
    )
    parser.add_argument(
        "--segments-override-json",
        type=Path,
        default=None,
        help="Optional JSON file containing [{start, end, text, source_text?}, ...]",
    )
    parser.add_argument(
        "--voice-strategy",
        choices=["bootstrap_seedvc_qwen3_icl", "native_chatterboxvc", "qwen3_direct_icl"],
        default="bootstrap_seedvc_qwen3_icl",
    )
    parser.add_argument(
        "--lipsync-engine",
        choices=["latentsync_v16", "musetalk_v15", "none"],
        default="latentsync_v16",
    )
    parser.add_argument("--inference-steps", type=int, default=20, help="LatentSync diffusion steps")
    parser.add_argument("--guidance-scale", type=float, default=1.5, help="LatentSync guidance scale")
    parser.add_argument("--face-sr", choices=["none", "codeformer", "gpen"], default="none")
    parser.add_argument("--no-room-tone", action="store_true", help="Disable Mel-Band RoFormer BG mix")
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--gender-hint", choices=["auto", "male", "female"], default="auto")
    parser.add_argument("--no-subtitles", action="store_true", help="Disable zero-cost SRT/VTT subtitle generation")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn styled target subtitles into video frames")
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
        stem_model=args.stem_model,
        asr_engine=args.asr_engine,
        pause_threshold_s=args.pause_threshold,
        translator=args.translator,
        voice_strategy=args.voice_strategy,
        lipsync_engine=args.lipsync_engine,
        inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
        face_sr=args.face_sr,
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
    print(f"  Vocals stem : {artifacts.vocals_stem_wav}")
    print(f"  Room tone   : {artifacts.bg_stem_wav}")
    if artifacts.subtitles_target_srt:
        print(f"  Target SRT  : {artifacts.subtitles_target_srt}")
        print(f"  Target VTT  : {artifacts.subtitles_target_vtt}")
        print(f"  Source SRT  : {artifacts.subtitles_source_srt}")
        print(f"  Source VTT  : {artifacts.subtitles_source_vtt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
