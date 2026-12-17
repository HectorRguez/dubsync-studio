#!/usr/bin/env python3
"""DubSync Studio — Thin Unified CLI Runner (delegates 100% to `app.pipeline.runner`).

Usage:
  python deploy/run_dubsync.py 01_tears_of_steel_en2es_28s --stop-after
  python deploy/run_dubsync.py --input /path/to/clip.mp4 --src en --tgt es --accent "Spain (Castilian)" --multi --stop-after
  python deploy/run_dubsync.py 01_tears_of_steel_en2es_28s --colab-url https://xxx.trycloudflare.com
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

LEGACY_CLIPS_DIR = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/342660df-b25e-460b-a4fa-7ee1cee0f78a/scratch/clips"
)
PD_CLIPS_DIR = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/pd_samples/ready_30s"
)
DEFAULT_OUT_ROOT = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/outputs_v51"
)
MODAL_APP_NAME = "dubsync-modal-engine"

CLIP_SPECS: dict[str, dict] = {
    "01_tears_of_steel_en2es_28s": {
        "path": PD_CLIPS_DIR / "01_tears_of_steel_en2es_28s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "02_nasa_mars_report_en2es_34s": {
        "path": PD_CLIPS_DIR / "02_nasa_mars_report_en2es_34s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "03_nasa_europa_clipper_en2es_30s": {
        "path": PD_CLIPS_DIR / "03_nasa_europa_clipper_en2es_30s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "04_nasa_iss_chat_es2en_36s": {
        "path": PD_CLIPS_DIR / "04_nasa_iss_chat_es2en_36s.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
    "05_nasa_ksc_interview_en2es_32s": {
        "path": PD_CLIPS_DIR / "05_nasa_ksc_interview_en2es_32s.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "01_lemonade_stand_en2es": {
        "path": LEGACY_CLIPS_DIR / "01_lemonade_stand_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "02_spicy4tuna_es2en": {
        "path": LEGACY_CLIPS_DIR / "02_spicy4tuna_es2en.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
    "03_huberman_lab_en2es": {
        "path": LEGACY_CLIPS_DIR / "03_huberman_lab_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": False,
    },
    "04_diary_of_a_ceo_en2es": {
        "path": LEGACY_CLIPS_DIR / "04_diary_of_a_ceo_en2es.mp4",
        "source_lang": "en",
        "target_lang": "es",
        "accent": "Spain (Castilian)",
        "multi_speaker": True,
    },
    "05_wild_project_es2en": {
        "path": LEGACY_CLIPS_DIR / "05_wild_project_es2en.mp4",
        "source_lang": "es",
        "target_lang": "en",
        "accent": "American (Natural US)",
        "multi_speaker": True,
    },
}


def _ffprobe_video_stats(video_path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height,r_frame_rate,color_space,color_primaries,color_transfer,duration",
            "-of", "json", str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)["streams"][0]
    return {
        "frames": int(info.get("nb_read_frames") or 0),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "fps": info.get("r_frame_rate"),
        "color_space": info.get("color_space"),
        "color_primaries": info.get("color_primaries"),
        "color_transfer": info.get("color_transfer"),
        "duration_s": round(float(info.get("duration") or 0.0), 3),
    }


def _measure_lufs(media_path: Path) -> float | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media_path), "-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in reversed(proc.stderr.splitlines()):
        if "I:" in line and "LUFS" in line:
            try:
                return round(float(line.split("I:", 1)[1].strip().split()[0]), 2)
            except Exception:
                pass
    return None


def _stop_dubsync_modal_containers() -> int:
    """Stop ONLY containers belonging to `dubsync-modal-engine` (never touches other Modal apps!)."""
    modal_bin = str(Path(sys.executable).parent / "modal")
    if not Path(modal_bin).exists():
        modal_bin = "modal"
    try:
        raw = subprocess.check_output([modal_bin, "container", "list", "--json"], text=True, timeout=15)
        cids = [
            c["container_id"]
            for c in json.loads(raw)
            if c.get("container_id") and c.get("app_name") == MODAL_APP_NAME
        ]
    except Exception:
        return 0
    for cid in cids:
        subprocess.run([modal_bin, "container", "stop", "-y", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    print(f"[CLEANUP] Stopped {len(cids)} idle {MODAL_APP_NAME} container(s) (0s idle burn).", flush=True)
    return len(cids)


def run_clip(
    clip_id: str,
    *,
    input_path: Path | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    accent: str | None = None,
    multi_speaker: bool | None = None,
    out_root: Path = DEFAULT_OUT_ROOT,
    keep_temp: bool = False,
    lipsync_preset: str = "quality",
) -> dict:
    spec = CLIP_SPECS.get(clip_id, {})
    src_mp4 = Path(input_path) if input_path else Path(spec["path"])
    if not src_mp4.exists():
        raise FileNotFoundError(f"Input clip not found: {src_mp4}")

    src_lang = source_lang or spec.get("source_lang", "en")
    tgt_lang = target_lang or spec.get("target_lang", "es")
    tgt_accent = accent or spec.get("accent", "Spain (Castilian)")
    is_multi = spec.get("multi_speaker", True) if multi_speaker is None else bool(multi_speaker)

    out_dir = out_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        GOOGLE_CLOUD_PROJECT=os.environ.get("GOOGLE_CLOUD_PROJECT", "hectorr-lab"),
        VERTEX_LOCATION="global",
        DUBSYNC_MOCK_PIPELINE=False,
        DUBSYNC_MODAL_APP_NAME=MODAL_APP_NAME,
    )
    options = PipelineOptions(
        source_lang=src_lang,
        target_lang=tgt_lang,
        accent=tgt_accent,
        multi_speaker=is_multi,
        mix_room_tone=True,
        enable_subtitles=True,
        burn_subtitles=False,
        lipsync_preset=lipsync_preset,
    )

    def _log(msg: str) -> None:
        print(f"[{clip_id}] {msg}", flush=True)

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
        "clip_id": clip_id,
        "source_mp4": str(src_mp4),
        "output_mp4": str(result.final_dubbed_mp4),
        "output_size_mb": round(result.final_dubbed_mp4.stat().st_size / (1024 * 1024), 2),
        "source_lang": src_lang,
        "target_lang": tgt_lang,
        "accent": tgt_accent,
        "speakers": sorted({s.speaker_id for s in result.segments}),
        "speaker_visuals": result.speaker_visuals,
        "num_segments": len(result.segments),
        "ffprobe": v_probe,
        "expected_frames": expected_frames,
        "frame_exact": (v_probe["frames"] == expected_frames) if expected_frames else True,
        "integrated_lufs": out_lufs,
        **result.metrics,
    }
    (out_dir / "metrics_v5.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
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
        f"=== DONE {clip_id} === WALL={t.get('total_wall_s', 0):.1f}s ({summary.get('rt_multiple', 0):.2f}x RT) | "
        f"COST=${c.get('total', 0):.4f} (${summary.get('usd_per_min', 0):.4f}/min) | "
        f"frames={v_probe['frames']}/{expected_frames} | lufs={out_lufs}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync Studio Single Universal Pipeline CLI")
    parser.add_argument("clip_ids", nargs="*", help="Named clip IDs (see CLIP_SPECS)")
    parser.add_argument("--input", type=Path, default=None, help="Arbitrary local MP4 path to dub")
    parser.add_argument("--src", default=None, help="Source language code (e.g. en, es)")
    parser.add_argument("--tgt", default=None, help="Target language code (e.g. es, en)")
    parser.add_argument("--accent", default=None, help="Target accent label")
    parser.add_argument("--multi", dest="multi", action="store_true", default=None)
    parser.add_argument("--solo", dest="multi", action="store_false")
    parser.add_argument("--stop-after", action="store_true", help="Stop DubSync Modal containers immediately when done")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument(
        "--lipsync-preset",
        choices=("quality", "balanced", "fast_crisp", "fast", "turbo"),
        default="quality",
        help="Stage 5 TBDub speed/quality preset (default: quality).",
    )
    args = parser.parse_args()

    if not args.input and not args.clip_ids:
        parser.error("Provide one or more clip_ids or pass --input /path/to/video.mp4.")

    results = []
    try:
        if args.input:
            cid = args.clip_ids[0] if args.clip_ids else args.input.stem
            results.append(
                run_clip(
                    cid,
                    input_path=args.input,
                    source_lang=args.src,
                    target_lang=args.tgt,
                    accent=args.accent,
                    multi_speaker=args.multi,
                    out_root=args.out_dir,
                    keep_temp=args.keep_temp,
                    lipsync_preset=args.lipsync_preset,
                )
            )
        else:
            for cid in args.clip_ids:
                results.append(
                    run_clip(
                        cid,
                        source_lang=args.src,
                        target_lang=args.tgt,
                        accent=args.accent,
                        multi_speaker=args.multi,
                        out_root=args.out_dir,
                        keep_temp=args.keep_temp,
                        lipsync_preset=args.lipsync_preset,
                    )
                )
    finally:
        if args.stop_after:
            _stop_dubsync_modal_containers()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = args.out_dir / "v51_summary.json"
    sum_path.write_text(json.dumps({"runs": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
