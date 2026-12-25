"""Stage 4 — Final AAC audio + soft/burned subtitle MP4 remux."""

from __future__ import annotations

import os
from pathlib import Path

from libredub.common.ffmpeg import FRAME_SIZE_FILTER, SOURCE_CLOCK, run_ffmpeg

ISO639_1_TO_2: dict[str, str] = {
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "it": "ita",
    "pt": "por",
    "ja": "jpn",
    "ko": "kor",
    "zh": "zho",
    "ar": "ara",
    "ca": "cat",
    "hi": "hin",
    "nl": "nld",
    "pl": "pol",
    "ru": "rus",
    "sv": "swe",
    "tr": "tur",
}

def normalize_iso639_2(lang_code: str) -> str:
    """Convert ISO-639-1 language codes (e.g. 'es') to MP4-compliant ISO-639-2 codes ('spa')."""
    cleaned = lang_code.strip().lower().split("-")[0].split("_")[0]
    if cleaned in ISO639_1_TO_2:
        return ISO639_1_TO_2[cleaned]
    if len(cleaned) == 3 and cleaned.isalpha():
        return cleaned
    return "und"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a path for a single-quoted FFmpeg filter value."""
    escaped = str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return escaped.replace("'", r"'\''")  # nothing escapes a quote inside quotes: close, add it, reopen


def remux_high_quality_audio(
    video_path: Path,
    audio_path: Path,
    output_mp4: Path,
    *,
    subtitle_srt: Path | None = None,
    burn_subtitles: bool = False,
    subtitle_lang: str = "und",
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Remux lip-synced video with 48 kHz stereo 192k AAC dubbed audio and optional subtitles.

    - Default (`burn_subtitles=False`): copies video frames (`-c:v copy`) with zero re-encoding, or
      re-encodes them with `libx264` when MP4 cannot hold the source codec (ProRes, VP8).
      When `subtitle_srt` is provided, soft-muxes a selectable MP4 `mov_text` subtitle track
      tagged with its ISO-639-2 language code.
    - Burn-in (`burn_subtitles=True`): renders styled captions directly into the video via
      FFmpeg's `subtitles=` filter (libass) and re-encodes video with `libx264`.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_subtitles = (
        subtitle_srt is not None
        and subtitle_srt.exists()
        and subtitle_srt.stat().st_size > 0
    )

    inputs = ["-i", str(video_path), "-i", str(audio_path)]
    maps = ["-map", "0:v:0", "-map", "1:a:0"]
    h264 = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    subtitles: list[str] = []
    shortest = ["-shortest"]
    if has_subtitles and burn_subtitles:
        escaped_srt = _escape_ffmpeg_filter_path(subtitle_srt)
        force_style = (
            "FontName=DejaVu Sans,FontSize=20,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=24"
        )
        video = ["-vf", f"{FRAME_SIZE_FILTER},subtitles='{escaped_srt}':force_style='{force_style}'", *h264]
    else:
        video = ["-c:v", "copy"]
        try:  # does MP4 accept this codec? One frame is enough to know, and nothing is written
            run_ffmpeg(
                ["-i", str(video_path), "-map", "0:v:0", *video, "-frames:v", "1", "-f", "mp4", os.devnull],
                ffmpeg_bin=ffmpeg_bin,
            )
        except RuntimeError:
            video = ["-vf", FRAME_SIZE_FILTER, *h264]
        if has_subtitles:
            inputs += ["-i", str(subtitle_srt)]
            maps += ["-map", "2:0"]
            subtitles = ["-c:s", "mov_text", "-metadata:s:s:0", f"language={normalize_iso639_2(subtitle_lang)}"]
            shortest = []

    audio = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    output = ["-movflags", "+faststart", *shortest, str(output_mp4)]
    run_ffmpeg([*inputs, *SOURCE_CLOCK, *maps, *video, *audio, *subtitles, *output], ffmpeg_bin=ffmpeg_bin)
    return output_mp4
