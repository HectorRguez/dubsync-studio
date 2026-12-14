#!/usr/bin/env python3
"""Build Seamless Language-Switch Relay showcase videos (EN -> ES -> FR -> ZH) for README embeds.

Zero external Python dependencies (uses only stdlib + ffmpeg/ffprobe + Noto Sans).
Produces crisp 25fps BT.709 GitHub-ready MP4s (< 9 MB) with:
  - Clause-aligned seamless video & audio switches (zero mid-word cuts, click-free 50ms crossfade)
  - Minimal top-left language text with a crisp dark contrast edge (no pill box, no bottom timeline)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"

DEFAULT_DEMOS_ROOT = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/demos_chatterbox_vc"
)
DEFAULT_OUT_DIR = DEFAULT_DEMOS_ROOT / "relays"

LANG_LABELS = {
    "en_original": "ORIGINAL · ENGLISH",
    "es_original": "ORIGINAL · SPANISH",
    "en": "DUBBED · ENGLISH",
    "es": "DUBBED · SPANISH",
    "fr": "DUBBED · FRENCH",
    "zh": "DUBBED · MANDARIN",
}

# Clause-aligned switch points (updated & verified against target SRT boundaries — zero mid-word cuts)
RELAY_SPECS = [
    {
        "clip_id": "01_tears_of_steel",
        "title": "Tears of Steel (CC-BY 3.0 Blender Foundation)",
        "duration_s": 28.00,
        "segments": [
            ("en_original", 0.00, 4.20),
            ("es", 4.20, 8.72),
            ("fr", 8.72, 16.95),
            ("zh", 16.95, 28.00),
        ],
    },
    {
        "clip_id": "02_nasa_mars_report",
        "title": "NASA Mars Report (Public Domain)",
        "duration_s": 34.40,
        "segments": [
            ("en_original", 0.00, 8.65),
            ("es", 8.65, 14.52),
            ("fr", 14.52, 25.88),
            ("zh", 25.88, 34.40),
        ],
    },
    {
        "clip_id": "04_nasa_iss_chat",
        "title": "NASA ISS Live Chat — Spanish to EN/FR/ZH (Public Domain)",
        "duration_s": 36.00,
        "segments": [
            ("es_original", 0.00, 7.12),
            ("en", 7.12, 18.20),
            ("fr", 18.20, 30.98),
            ("zh", 30.98, 36.00),
        ],
    },
]


def _probe_dims(mp4: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(mp4),
        ],
        text=True,
    ).strip()
    w, h = out.split("x")
    return int(w), int(h)


def _escape_dt(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_relay(
    spec: dict,
    *,
    demos_root: Path = DEFAULT_DEMOS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    also_copy_to_clip_dir: bool = True,
) -> Path:
    clip_id = spec["clip_id"]
    total_dur = float(spec["duration_s"])
    segs = spec["segments"]
    src_dir = demos_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{clip_id}_relay_4lang.mp4"

    # Probe target dimensions from first dubbed render (exact 25fps BT.709 reference)
    orig_lang = next(lang for lang, _, _ in segs if lang.endswith("_original"))
    ref_dub_lang = next(lang for lang, _, _ in segs if not lang.endswith("_original"))
    w, h = _probe_dims(src_dir / f"{clip_id}_{ref_dub_lang}.mp4")
    fps = 25
    fade_s = 0.05  # 50ms click-free crossfade on audio switches

    # Scale minimal top-left label cleanly for any resolution (21px at 720p)
    font_size = max(16, int(round(h * 0.029)))
    text_x = max(20, int(round(w * 0.022)))
    text_y = max(18, int(round(h * 0.032)))
    border_w = round(max(1.6, font_size * 0.095), 2)

    with tempfile.TemporaryDirectory(prefix=f"relay_{clip_id}_") as tmp:
        work = Path(tmp)

        # 1. Normalize original video to exact 25fps BT.709 matching dubbed renders
        orig_25 = work / "orig_25fps.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_dir / f"{clip_id}_{orig_lang}.mp4"),
                "-vf", f"fps={fps},scale={w}:{h},scale=out_color_matrix=bt709:out_range=tv",
                "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                str(orig_25),
            ],
            check=True,
        )

        # 2. Cut exact frame-aligned video + audio segments (with +50ms tail overlap for click-free audio crossfade)
        seg_v_paths: list[Path] = []
        seg_a_paths: list[Path] = []
        for idx, (lang, t0, t1) in enumerate(segs):
            src_file = orig_25 if lang == orig_lang else (src_dir / f"{clip_id}_{lang}.mp4")
            dur = t1 - t0
            v_seg = work / f"seg_{idx:02d}_v.mp4"
            a_seg = work / f"seg_{idx:02d}_a.wav"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{t0:.3f}", "-i", str(src_file), "-t", f"{dur:.3f}",
                    "-an", "-r", str(fps),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(v_seg),
                ],
                check=True,
            )
            seg_v_paths.append(v_seg)

            extra_tail = fade_s if idx < len(segs) - 1 else 0.0
            a_dur = min(total_dur - t0, dur + extra_tail)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{t0:.3f}", "-i", str(src_file), "-t", f"{a_dur:.3f}",
                    "-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                    str(a_seg),
                ],
                check=True,
            )
            seg_a_paths.append(a_seg)

        # 3. Concat raw video slices losslessly + crossfade audio slices smoothly
        raw_concat_v = work / "concat_v.mp4"
        v_list = work / "vlist.txt"
        v_list.write_text("\n".join(f"file '{p}'" for p in seg_v_paths) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(v_list),
                "-c", "copy", str(raw_concat_v),
            ],
            check=True,
        )

        a_inputs: list[str] = []
        for p in seg_a_paths:
            a_inputs.extend(["-i", str(p)])
        af_parts: list[str] = []
        prev_lbl = "[0:a]"
        for i in range(1, len(seg_a_paths)):
            out_lbl = f"[a{i}]" if i < len(seg_a_paths) - 1 else "[aout]"
            af_parts.append(f"{prev_lbl}[{i}:a]acrossfade=d={fade_s:.3f}:c1=tri:c2=tri{out_lbl}")
            prev_lbl = out_lbl
        merged_a = work / "merged_a.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                *a_inputs,
                "-filter_complex", ";".join(af_parts),
                "-map", "[aout]", "-t", f"{total_dur:.3f}",
                "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                str(merged_a),
            ],
            check=True,
        )

        # 4. Minimal full-bleed overlay: crisp top-left text with dark contrast edge only (no pill, no timeline)
        fc: list[str] = []
        cur_v = "[0:v]"
        for i, (lang, t0, t1) in enumerate(segs):
            cond = f"between(t,{t0:.3f},{t1 - 0.001:.3f})" if i < len(segs) - 1 else f"gte(t,{t0:.3f})"
            lbl = _escape_dt(LANG_LABELS[lang])
            nxt_t = "[v_final]" if i == len(segs) - 1 else f"[v_t{i}]"
            fc.append(
                f"{cur_v}drawtext=fontfile={FONT_BOLD}:text='{lbl}':"
                f"x={text_x}:y={text_y}:fontsize={font_size}:fontcolor=0xFFFFFF@0.96:"
                f"borderw={border_w}:bordercolor=0x000000@0.85:"
                f"shadowx=0:shadowy=1.5:shadowcolor=0x000000@0.45:"
                f"enable='{cond}'{nxt_t}"
            )
            cur_v = nxt_t

        # 5. Final encode: crisp BT.709 H.264 (< 9 MB for GitHub README) + 160k AAC + faststart
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(raw_concat_v),
                "-i", str(merged_a),
                "-filter_complex", ";".join(fc),
                "-map", "[v_final]", "-map", "1:a",
                "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
        )

    if also_copy_to_clip_dir and out_mp4.parent != src_dir:
        shutil.copy2(out_mp4, src_dir / out_mp4.name)

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_mp4.name} ({w}x{h}, {total_dur:.1f}s, {size_mb:.2f} MB)", flush=True)
    return out_mp4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build clean 4-language seamless switch relay videos.")
    parser.add_argument("--demos-root", type=Path, default=DEFAULT_DEMOS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--clips", nargs="*", default=None, help="Optional subset of clip_ids to build")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (args.demos_root / "relays")
    wanted = set(args.clips) if args.clips else None
    for spec in RELAY_SPECS:
        if wanted and spec["clip_id"] not in wanted:
            continue
        build_relay(spec, demos_root=args.demos_root, out_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
