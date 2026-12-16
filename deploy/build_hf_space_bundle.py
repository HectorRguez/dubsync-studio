#!/usr/bin/env python3
"""Package verified Setup B showcase clips into `hf_space/videos/` for Hugging Face Static Spaces.

Normalizes every original clip to exact 25fps BT.709 matching its dubbed MP4s so live switching
between Original / Spanish / French (or Original ES / English / French) in `hf_space/index.html`
has zero framerate or color shift and instant `-movflags +faststart` web streaming.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_SPACE_DIR = REPO_ROOT / "hf_space"
DEFAULT_DEMOS_ROOT = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/78462af6-1421-4e4f-a09b-9d4d23758191/scratch/demos_setup_b_v2"
)

BUNDLE_SPECS = [
    ("01_tears_of_steel", "en_original", ["es", "fr"]),
    ("05_wh_press_briefing", "en_original", ["es", "fr"]),
    ("06_artemis2_briefing", "en_original", ["es", "fr"]),
    ("02_nasa_mars_report", "en_original", ["es", "fr"]),
    ("04_nasa_iss_chat", "es_original", ["en", "fr"]),
]


def _probe(mp4: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration",
            "-of",
            "json",
            str(mp4),
        ],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": st.get("r_frame_rate"),
        "duration_s": round(float(st.get("duration") or 0.0), 2),
    }


def _encode_web_mp4(src: Path, dst: Path, *, width: int, height: int, crf: int = 23) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            f"fps=25,scale={width}:{height},scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-g",
            "25",
            "-keyint_min",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )


def build_bundle(
    *,
    demos_root: Path = DEFAULT_DEMOS_ROOT,
    hf_space_dir: Path = DEFAULT_HF_SPACE_DIR,
    crf: int = 23,
) -> list[dict]:
    videos_dir = hf_space_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for clip_id, orig_tag, langs in BUNDLE_SPECS:
        clip_dir = demos_root / clip_id
        if not clip_dir.exists():
            print(f"[SKIP] Missing clip dir: {clip_dir}", flush=True)
            continue

        ref_dub = next((clip_dir / f"{clip_id}_{lg}.mp4" for lg in langs if (clip_dir / f"{clip_id}_{lg}.mp4").exists()), None)
        if ref_dub is None:
            print(f"[SKIP] No dubbed MP4s yet for {clip_id}", flush=True)
            continue

        info = _probe(ref_dub)
        w, h = info["width"], info["height"]
        # Cap at 720p for crisp, instant-loading web streaming on HF Spaces
        if h > 720:
            w = int(round(w * 720 / h)) // 2 * 2
            h = 720

        all_tags = [orig_tag, *langs]
        entry = {"clip_id": clip_id, "width": w, "height": h, "duration_s": info["duration_s"], "files": {}}
        for tag in all_tags:
            src_mp4 = clip_dir / f"{clip_id}_{tag}.mp4"
            if not src_mp4.exists():
                print(f"[WARN] Missing {src_mp4}", flush=True)
                continue
            dst_mp4 = videos_dir / f"{clip_id}_{tag}.mp4"
            _encode_web_mp4(src_mp4, dst_mp4, width=w, height=h, crf=crf)
            size_mb = round(dst_mp4.stat().st_size / (1024 * 1024), 2)
            entry["files"][tag] = {"file": dst_mp4.name, "size_mb": size_mb}
            print(f"[OK] {dst_mp4.name} ({w}x{h}, 25fps, g=25, {size_mb:.2f} MB)", flush=True)
        manifest.append(entry)

    out_manifest = hf_space_dir / "bundle_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(f["size_mb"] for e in manifest for f in e["files"].values())
    print(f"\nBundled {len(manifest)} clip(s) -> {videos_dir} ({total_mb:.1f} MB total)", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Hugging Face Static Space video bundle.")
    parser.add_argument("--demos-root", type=Path, default=DEFAULT_DEMOS_ROOT)
    parser.add_argument("--hf-space-dir", type=Path, default=DEFAULT_HF_SPACE_DIR)
    parser.add_argument("--crf", type=int, default=23)
    args = parser.parse_args()
    build_bundle(demos_root=args.demos_root, hf_space_dir=args.hf_space_dir, crf=args.crf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
