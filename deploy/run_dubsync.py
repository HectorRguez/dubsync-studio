#!/usr/bin/env python3
"""DubSync Studio — Unified CLI Runner (RunPod Serverless RTX 5090 prod / Vast.ai RTX 5090 dev).

Usage:
  # Production (RunPod Serverless RTX 5090 scale-to-zero)
  RUNPOD_ENDPOINT_ID=<endpoint-id> GOOGLE_CLOUD_PROJECT=<gcp-project> \\
  backend/.venv/bin/python deploy/run_dubsync.py \\
    --input /path/to/clip.mp4 --src es --tgt en --accent "American (Natural US)" --multi

  # Development (Vast.ai RTX 5090 HTTP worker on :8080)
  DUBSYNC_WORKER_URL=http://127.0.0.1:8080 GOOGLE_CLOUD_PROJECT=<gcp-project> \\
  backend/.venv/bin/python deploy/run_dubsync.py \\
    --input /path/to/clip.mp4 --src en --tgt es --accent "Spain (Castilian)" --multi --stop-vast <instance-id>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.pipeline.runner import run_dubbing_pipeline  # noqa: E402
from app.schemas import PipelineOptions  # noqa: E402

DEFAULT_OUT_ROOT = REPO_ROOT / "outputs"


def _ffprobe_video_stats(video_path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,color_space,color_transfer,color_primaries",
            "-show_entries", "format=duration",
            "-of", "json", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(proc.stdout)
    st = info["streams"][0]
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": st.get("r_frame_rate"),
        "frames": int(st.get("nb_read_frames") or 0),
        "duration_s": round(float(info["format"]["duration"]), 3),
        "color_space": st.get("color_space"),
        "color_primaries": st.get("color_primaries"),
        "color_transfer": st.get("color_transfer"),
    }


def _measure_lufs(video_path: Path) -> float | None:
    import re

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(video_path),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True,
    )
    m = re.search(r'"input_i"\s*:\s*"([-0-9.]+)"', proc.stderr or "")
    return round(float(m.group(1)), 2) if m else None


def _cleanup_vast_instance(instance_id: str, *, destroy: bool = False) -> None:
    """Stop or destroy a Vast.ai dev RTX 5090 instance immediately when done."""
    iid = instance_id.strip()
    if not iid:
        return
    verb = "destroy" if destroy else "stop"
    try:
        vast_bin = str(Path(sys.executable).parent / "vastai")
        if not Path(vast_bin).exists():
            vast_bin = "vastai"
        subprocess.run([vast_bin, verb, "instance", iid], check=True, timeout=30)
        print(f"[CLEANUP] Vast.ai {verb} instance {iid} complete (0s idle burn).", flush=True)
    except Exception as exc:
        print(f"[CLEANUP] Warning running vastai {verb} instance {iid}: {exc}", flush=True)


def run_clip(
    input_path: Path,
    *,
    clip_id: str | None = None,
    source_lang: str = "en",
    target_lang: str = "es",
    accent: str = "Spain (Castilian)",
    multi_speaker: bool = True,
    out_root: Path = DEFAULT_OUT_ROOT,
    keep_temp: bool = False,
) -> dict:
    src_mp4 = input_path.resolve()
    if not src_mp4.exists():
        raise FileNotFoundError(f"Input clip not found: {src_mp4}")

    cid = clip_id or src_mp4.stem
    out_dir = out_root / cid
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings()

    options = PipelineOptions(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        multi_speaker=multi_speaker,
        mix_room_tone=True,
        enable_subtitles=True,
        burn_subtitles=False,
    )

    def _log(msg: str) -> None:
        print(f"[{cid}] {msg}", flush=True)

    result = run_dubbing_pipeline(
        src_mp4,
        out_dir,
        options,
        settings,
        log_cb=_log,
    )
    assert result.final_dubbed_mp4 is not None and result.final_dubbed_mp4.exists()

    v_probe = _ffprobe_video_stats(result.final_dubbed_mp4)
    out_lufs = _measure_lufs(result.final_dubbed_mp4)
    expected_frames = int((result.metrics.get("prepare_stats") or {}).get("total_frames") or 0)

    summary = {
        "clip_id": cid,
        "source_mp4": str(src_mp4),
        "output_mp4": str(result.final_dubbed_mp4),
        "output_size_mb": round(result.final_dubbed_mp4.stat().st_size / (1024 * 1024), 2),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "accent": accent,
        "speakers": sorted({s.speaker_id for s in result.segments}),
        "speaker_visuals": result.speaker_visuals,
        "num_segments": len(result.segments),
        "ffprobe": v_probe,
        "expected_frames": expected_frames,
        "frame_exact": (v_probe["frames"] == expected_frames) if expected_frames else True,
        "integrated_lufs": out_lufs,
        **result.metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "final_segments.json").write_text(
        json.dumps([s.model_dump() for s in result.segments], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not keep_temp:
        for tmp_sub in ("director", "voice"):
            shutil.rmtree(out_dir / tmp_sub, ignore_errors=True)
        (out_dir / "raw_tracks.pkl").unlink(missing_ok=True)

    t = summary.get("timings", {})
    c = summary.get("costs_usd", {})
    _log(
        f"=== DONE {cid} === WALL={t.get('total_wall_s', 0):.1f}s ({summary.get('rt_multiple', 0):.2f}x RT) | "
        f"COST=${c.get('total', 0):.4f} (${summary.get('usd_per_min', 0):.4f}/min) | "
        f"frames={v_probe['frames']}/{expected_frames} | lufs={out_lufs}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync Studio CLI — RunPod Serverless / Vast.ai RTX 5090 Pipeline")
    parser.add_argument("--input", type=Path, required=True, help="Local MP4 video path to dub")
    parser.add_argument("--clip-id", default=None, help="Output subfolder name (defaults to input filename stem)")
    parser.add_argument("--src", default="en", help="Source language code (e.g. en, es, fr)")
    parser.add_argument("--tgt", default="es", help="Target language code (e.g. es, en, fr)")
    parser.add_argument("--accent", default="Spain (Castilian)", help="Target accent label")
    parser.add_argument("--multi", dest="multi", action="store_true", default=True)
    parser.add_argument("--solo", dest="multi", action="store_false")
    parser.add_argument("--endpoint-id", default=None, help="Production RunPod Serverless RTX 5090 endpoint ID")
    parser.add_argument("--worker-url", default=None, help="Dev Vast.ai / local HTTP GPU worker URL (overrides serverless)")
    parser.add_argument("--stop-vast", default=None, help="Stop this Vast.ai dev instance ID immediately when done")
    parser.add_argument("--destroy-vast", default=None, help="Destroy this Vast.ai dev instance ID immediately when done")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    if args.endpoint_id:
        os.environ["RUNPOD_ENDPOINT_ID"] = args.endpoint_id
    if args.worker_url:
        os.environ["DUBSYNC_WORKER_URL"] = args.worker_url

    try:
        summary = run_clip(
            args.input,
            clip_id=args.clip_id,
            source_lang=args.src,
            target_lang=args.tgt,
            accent=args.accent,
            multi_speaker=args.multi,
            out_root=args.out_dir,
            keep_temp=args.keep_temp,
        )
    finally:
        if args.destroy_vast:
            _cleanup_vast_instance(args.destroy_vast, destroy=True)
        elif args.stop_vast:
            _cleanup_vast_instance(args.stop_vast, destroy=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = args.out_dir / "summary.json"
    sum_path.write_text(json.dumps({"runs": [summary]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
