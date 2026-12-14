#!/usr/bin/env python3
"""Build Seamless Language-Switch Relay showcase videos (EN -> ES -> FR -> ZH) for README embeds.

Zero external Python dependencies (uses only stdlib + ffmpeg/ffprobe + Noto Sans).
Produces crisp 25fps BT.709 GitHub-ready MP4s (< 8 MB) with:
  - Clause-aligned seamless video & audio switches (zero mid-word cuts, click-free 60ms crossfade)
  - Anti-aliased frosted-glass floating language pill (top-left)
  - Subtle proportional 4-language segmented progress bar along the bottom edge
"""

from __future__ import annotations

import math
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"

DEMOS_ROOT = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/readme_demos_multilang"
)
OUT_DIR = Path(
    "/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32"
    "/antigravity-acp/brain/91feaf75-de94-45ac-a7c7-404cd9fd500a/scratch/showcase_relays"
)

LANG_META = {
    "en_original": {
        "short": "EN",
        "label": "ORIGINAL  |  ENGLISH",
        "dot_rgb": (226, 232, 240),
        "hex": "0xE2E8F0",
        "hex_dim": "0x64748B",
    },
    "es_original": {
        "short": "ES",
        "label": "ORIGINAL  |  SPANISH",
        "dot_rgb": (226, 232, 240),
        "hex": "0xE2E8F0",
        "hex_dim": "0x64748B",
    },
    "en": {
        "short": "EN",
        "label": "DUBBED  |  ENGLISH",
        "dot_rgb": (245, 158, 11),
        "hex": "0xF59E0B",
        "hex_dim": "0x784C0A",
    },
    "es": {
        "short": "ES",
        "label": "DUBBED  |  SPANISH",
        "dot_rgb": (245, 158, 11),
        "hex": "0xF59E0B",
        "hex_dim": "0x784C0A",
    },
    "fr": {
        "short": "FR",
        "label": "DUBBED  |  FRENCH",
        "dot_rgb": (56, 189, 248),
        "hex": "0x38BDF8",
        "hex_dim": "0x155E75",
    },
    "zh": {
        "short": "ZH",
        "label": "DUBBED  |  MANDARIN",
        "dot_rgb": (52, 211, 153),
        "hex": "0x34D399",
        "hex_dim": "0x065F46",
    },
}

# Clause-aligned switch points verified directly against SRT timestamps (zero mid-word cuts)
RELAY_SPECS = [
    {
        "clip_id": "01_tears_of_steel",
        "title": "Tears of Steel (CC-BY 3.0 Blender Foundation)",
        "duration_s": 28.00,
        "segments": [
            ("en_original", 0.00, 6.20),
            ("es", 6.20, 10.60),
            ("fr", 10.60, 20.55),
            ("zh", 20.55, 28.00),
        ],
    },
    {
        "clip_id": "02_nasa_mars_report",
        "title": "NASA Mars Report (Public Domain)",
        "duration_s": 34.40,
        "segments": [
            ("en_original", 0.00, 8.50),
            ("es", 8.50, 14.82),
            ("fr", 14.82, 25.85),
            ("zh", 25.85, 34.40),
        ],
    },
    {
        "clip_id": "04_nasa_iss_chat",
        "title": "NASA ISS Live Chat — Spanish to EN/FR/ZH (Public Domain)",
        "duration_s": 36.00,
        "segments": [
            ("es_original", 0.00, 6.70),
            ("en", 6.70, 18.20),
            ("fr", 18.20, 31.15),
            ("zh", 31.15, 36.00),
        ],
    },
]


def _write_png_rgba(path: Path, width: int, height: int, rgba_bytes: bytes) -> None:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(rgba_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _render_glass_pill_png(path: Path, width: int, height: int, dot_rgb: tuple[int, int, int]) -> None:
    """Render an anti-aliased frosted-glass rounded pill with a soft glowing status dot."""
    rad = height / 2.0 - 1.0
    dot_cx = 22.0
    dot_cy = height / 2.0
    dot_r = 5.5
    glow_r = 11.5
    bg_r, bg_g, bg_b, bg_a = 12, 16, 24, 206
    brd_r, brd_g, brd_b, brd_a = 255, 255, 255, 58
    dr, dg, db = dot_rgb

    buf = bytearray(width * height * 4)
    idx = 0
    for y in range(height):
        py = y + 0.5
        dy_c = py - height / 2.0
        for x in range(width):
            px = x + 0.5
            # Signed distance to rounded pill box
            qx = max(0.0, abs(px - width / 2.0) - (width / 2.0 - rad - 1.0))
            qy = max(0.0, abs(dy_c) - (height / 2.0 - rad - 1.0))
            sdf = math.hypot(qx, qy) - rad
            cov = max(0.0, min(1.0, 0.5 - sdf))
            if cov <= 0.0:
                idx += 4
                continue

            # Subtle 1px light glass border
            border_t = max(0.0, min(1.0, 1.0 - abs(sdf + 0.7))) * (brd_a / 255.0)
            r = bg_r * (1.0 - border_t) + brd_r * border_t
            g = bg_g * (1.0 - border_t) + brd_g * border_t
            b = bg_b * (1.0 - border_t) + brd_b * border_t
            a = min(255.0, (bg_a + brd_a * border_t * 0.5)) * cov

            # Status dot + soft halo glow
            dist_dot = math.hypot(px - dot_cx, py - dot_cy)
            if dist_dot < glow_r:
                dot_cov = max(0.0, min(1.0, dot_r + 0.5 - dist_dot))
                glow = max(0.0, (1.0 - dist_dot / glow_r)) ** 2 * 0.42
                mix = max(dot_cov, glow)
                r = r * (1.0 - mix) + dr * mix
                g = g * (1.0 - mix) + dg * mix
                b = b * (1.0 - mix) + db * mix
                a = max(a, 255.0 * dot_cov)

            buf[idx] = int(round(max(0.0, min(255.0, r))))
            buf[idx + 1] = int(round(max(0.0, min(255.0, g))))
            buf[idx + 2] = int(round(max(0.0, min(255.0, b))))
            buf[idx + 3] = int(round(max(0.0, min(255.0, a))))
            idx += 4

    _write_png_rgba(path, width, height, bytes(buf))


def _probe_dims(mp4: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(mp4)],
        text=True,
    ).strip()
    w, h = out.split("x")
    return int(w), int(h)


def _escape_dt(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_relay(spec: dict) -> Path:
    clip_id = spec["clip_id"]
    total_dur = float(spec["duration_s"])
    segs = spec["segments"]
    src_dir = DEMOS_ROOT / clip_id
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / f"{clip_id}_relay_4lang.mp4"

    # Probe target dimensions from first dubbed render (exact 25fps BT.709 reference)
    orig_lang = next(lang for lang, _, _ in segs if lang.endswith("_original"))
    ref_dub_lang = next(lang for lang, _, _ in segs if not lang.endswith("_original"))
    w, h = _probe_dims(src_dir / f"{clip_id}_{ref_dub_lang}.mp4")
    fps = 25
    fade_s = 0.05  # 50ms click-free crossfade on audio switches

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

        # 2. Pre-render anti-aliased frosted glass pills for each language
        pill_h = 38
        pill_widths = {
            "en_original": 236,
            "es_original": 236,
            "en": 222,
            "es": 222,
            "fr": 212,
            "zh": 238,
        }
        pill_paths: dict[str, Path] = {}
        for lang, pw in pill_widths.items():
            pp = work / f"pill_{lang}.png"
            _render_glass_pill_png(pp, pw, pill_h, LANG_META[lang]["dot_rgb"])
            pill_paths[lang] = pp

        # 3. Cut exact frame-aligned video + audio segments (with small audio overlap for smooth crossfade)
        seg_v_paths: list[Path] = []
        seg_a_paths: list[Path] = []
        for idx, (lang, t0, t1) in enumerate(segs):
            src_file = orig_25 if lang == orig_lang else (src_dir / f"{clip_id}_{lang}.mp4")
            dur = t1 - t0
            v_seg = work / f"seg_{idx:02d}_v.mp4"
            a_seg = work / f"seg_{idx:02d}_a.wav"

            # Exact video slice at 25fps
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

            # Audio slice with +fade_s tail overlap on non-final segments for seamless acrossfade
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

        # 4. Concat raw video slices losslessly + crossfade audio slices smoothly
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

        # Build chained acrossfade filter for seamless click-free audio transitions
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

        # 5. Composite minimal Apple/Linear-grade HUD:
        #    - Top-left frosted glass language pill (switches cleanly at t0..t1)
        #    - Bottom subtle scrim + 4-chapter proportional segmented progress bar + live sweep
        pill_x = 22
        pill_y = 20
        bar_pad_x = 22
        bar_w = w - 2 * bar_pad_x
        bar_h = 5
        bar_y = h - 18
        gap_px = 4

        overlay_inputs: list[str] = ["-i", str(raw_concat_v), "-i", str(merged_a)]
        lang_input_idx: dict[str, int] = {}
        next_in = 2
        for lang, _, _ in segs:
            if lang not in lang_input_idx:
                overlay_inputs.extend(["-i", str(pill_paths[lang])])
                lang_input_idx[lang] = next_in
                next_in += 1

        fc: list[str] = []
        cur_v = "[0:v]"

        # Subtle bottom gradient scrim (34px tall) so progress bar + tiny language ticks always read cleanly
        fc.append(f"{cur_v}drawbox=x=0:y={h - 38}:w={w}:h=38:color=0x0A0E16@0.48:t=fill[v_scrim]")
        cur_v = "[v_scrim]"

        # Overlay frosted glass pill + bold label for each segment's time window
        for i, (lang, t0, t1) in enumerate(segs):
            in_i = lang_input_idx[lang]
            cond = f"between(t,{t0:.3f},{t1 - 0.001:.3f})" if i < len(segs) - 1 else f"gte(t,{t0:.3f})"
            nxt = f"[v_p{i}]"
            fc.append(f"{cur_v}[{in_i}:v]overlay=x={pill_x}:y={pill_y}:enable='{cond}'{nxt}")
            cur_v = nxt

            meta = LANG_META[lang]
            lbl = _escape_dt(meta["label"])
            nxt_t = f"[v_t{i}]"
            fc.append(
                f"{cur_v}drawtext=fontfile={FONT_BOLD}:text='{lbl}':"
                f"x={pill_x + 36}:y={pill_y + 11}:fontsize=14:fontcolor=0xF8FAFC:enable='{cond}'{nxt_t}"
            )
            cur_v = nxt_t

        # Proportional 4-segment progress track + live illuminated fill sweep + tiny chapter labels
        for i, (lang, t0, t1) in enumerate(segs):
            meta = LANG_META[lang]
            sx = bar_pad_x + int(round((t0 / total_dur) * bar_w)) + (gap_px // 2 if i > 0 else 0)
            ex = bar_pad_x + int(round((t1 / total_dur) * bar_w)) - (gap_px // 2 if i < len(segs) - 1 else 0)
            sw = max(8, ex - sx)

            # Base dim track for this language segment
            nxt_b = f"[v_b{i}]"
            fc.append(f"{cur_v}drawbox=x={sx}:y={bar_y}:w={sw}:h={bar_h}:color=0xFFFFFF@0.22:t=fill{nxt_b}")
            cur_v = nxt_b

            # Completed full highlight once past t1
            if i < len(segs) - 1:
                nxt_done = f"[v_d{i}]"
                fc.append(
                    f"{cur_v}drawbox=x={sx}:y={bar_y}:w={sw}:h={bar_h}:"
                    f"color={meta['hex']}@0.88:t=fill:enable='gte(t,{t1:.3f})'{nxt_done}"
                )
                cur_v = nxt_done

            # Active sweeping indicator (sliding marker bar inside active segment; drawbox w is static in some ffmpeg builds,
            # so highlight active segment brightly + slide a bright white playhead tick across the bar!)
            cond_act = f"between(t,{t0:.3f},{t1 - 0.001:.3f})" if i < len(segs) - 1 else f"gte(t,{t0:.3f})"
            nxt_act = f"[v_a{i}]"
            fc.append(
                f"{cur_v}drawbox=x={sx}:y={bar_y - 1}:w={sw}:h={bar_h + 2}:"
                f"color={meta['hex']}@0.98:t=fill:enable='{cond_act}'{nxt_act}"
            )
            cur_v = nxt_act

            # Tiny crisp chapter code (`EN`, `ES`, `FR`, `ZH`) right above each segment
            nxt_lbl = f"[v_l{i}]"
            fc.append(
                f"{cur_v}drawtext=fontfile={FONT_BOLD}:text='{meta['short']}':"
                f"x={sx + 2}:y={bar_y - 16}:fontsize=11:fontcolor=0xFFFFFF@0.75{nxt_lbl}"
            )
            cur_v = nxt_lbl

        # Animated white playhead pill sweeping across the entire timeline bar via overlay on 4x9 white bar!
        head_png = work / "playhead.png"
        head_rgba = bytes([255, 255, 255, 245] * (4 * 11))
        _write_png_rgba(head_png, 4, 11, head_rgba)
        overlay_inputs.extend(["-i", str(head_png)])
        head_in = next_in
        fc.append(
            f"{cur_v}[{head_in}:v]overlay=x='{bar_pad_x}+({bar_w}-4)*min(1,t/{total_dur:.3f})':y={bar_y - 3}[v_final]"
        )

        # Final encode: crisp BT.709 H.264 (< 7 MB for GitHub README) + 160k AAC + faststart
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                *overlay_inputs,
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

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_mp4.name} ({w}x{h}, {total_dur:.1f}s, {size_mb:.2f} MB)", flush=True)
    return out_mp4


def main() -> int:
    for spec in RELAY_SPECS:
        build_relay(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
