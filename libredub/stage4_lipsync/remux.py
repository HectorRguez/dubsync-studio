"""Stage 4 — Final lossless AAC + soft/burned subtitle MP4 remux."""

from __future__ import annotations

from pathlib import Path

from libredub.common.ffmpeg import run_ffmpeg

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
}

def normalize_iso639_2(lang_code: str | None) -> str:
    """Convert ISO-639-1 language codes (e.g. 'es') to MP4-compliant ISO-639-2 codes ('spa')."""
    if not lang_code:
        return "und"
    cleaned = lang_code.strip().lower().split("-")[0].split("_")[0]
    if cleaned in ISO639_1_TO_2:
        return ISO639_1_TO_2[cleaned]
    if len(cleaned) == 3 and cleaned.isalpha():
        return cleaned
    return "und"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape filesystem path characters for FFmpeg libass ``subtitles=...`` filter."""
    raw = str(path.resolve())
    return (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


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
    """Remux lip-synced video with 44.1 kHz stereo 192k AAC dubbed audio and optional subtitles.

    - Default (`burn_subtitles=False`): copies video frames (`-c:v copy`) with zero re-encoding.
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

    if has_subtitles and burn_subtitles:
        assert subtitle_srt is not None
        escaped_srt = _escape_ffmpeg_filter_path(subtitle_srt)
        force_style = (
            "FontName=DejaVu Sans,FontSize=20,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=24"
        )
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                f"subtitles='{escaped_srt}':force_style='{force_style}'",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_mp4),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return output_mp4

    if has_subtitles:
        assert subtitle_srt is not None
        iso_lang = normalize_iso639_2(subtitle_lang)
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-i",
                str(subtitle_srt),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                f"language={iso_lang}",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return output_mp4

    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_mp4
