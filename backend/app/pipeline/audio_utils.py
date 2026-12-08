"""Pure FFmpeg/ffprobe and timing utilities for pause-aligned dubbing and studio mastering."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.schemas import SpeechSegment, WordTimestamp


@dataclass(frozen=True)
class AlignedClip:
    """A synthesized segment audio file aligned to its exact timeline position."""

    index: int
    start_s: float
    end_s: float
    audio_path: Path
    applied_atempo: float = 1.0


def run_ffmpeg(args: list[str], ffmpeg_bin: str = "ffmpeg") -> subprocess.CompletedProcess[str]:
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({result.returncode}): {result.stderr.strip()}")
    return result


def probe_media_duration(media_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return duration in seconds using ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {media_path}: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    duration_str = data.get("format", {}).get("duration")
    if duration_str is None:
        raise RuntimeError(f"Could not determine duration for {media_path}")
    return max(0.0, float(duration_str))


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract uncompressed PCM WAV from source video."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_wav


def split_words_on_pauses(
    words: Sequence[WordTimestamp],
    *,
    pause_threshold_s: float = 0.35,
    max_segment_duration_s: float = 12.0,
    min_words_before_punctuation_split: int = 3,
) -> list[SpeechSegment]:
    """Group word-level timestamps into pause-delimited clauses.

    Splitting on real acoustic speech pauses (>= 0.35s by default) prevents TTS from
    collapsing mid-sentence pauses into giant dead-air gaps when aligned back to video.
    """
    if not words:
        return []

    ordered = sorted(words, key=lambda w: (w.start, w.end))
    segments: list[SpeechSegment] = []
    current: list[WordTimestamp] = [ordered[0]]

    for prev_word, next_word in zip(ordered, ordered[1:]):
        gap = next_word.start - prev_word.end
        seg_duration = next_word.end - current[0].start
        prev_ends_sentence = prev_word.word.rstrip().endswith((".", "!", "?"))

        should_split = (
            gap >= pause_threshold_s
            or seg_duration > max_segment_duration_s
            or (
                prev_ends_sentence
                and len(current) >= min_words_before_punctuation_split
                and gap >= min(0.20, pause_threshold_s * 0.6)
            )
        )

        if should_split:
            segments.append(_build_segment(len(segments), current))
            current = [next_word]
        else:
            current.append(next_word)

    if current:
        segments.append(_build_segment(len(segments), current))

    return segments


def _build_segment(index: int, words: list[WordTimestamp]) -> SpeechSegment:
    text = " ".join(w.word.strip() for w in words if w.word.strip()).strip()
    return SpeechSegment(
        index=index,
        start=round(words[0].start, 3),
        end=round(max(words[-1].end, words[0].start + 0.05), 3),
        text=text,
        words=list(words),
    )


def compute_bounded_atempo(
    actual_duration_s: float,
    target_duration_s: float,
    *,
    min_ratio: float = 0.88,
    max_ratio: float = 1.18,
    deadband: float = 0.02,
) -> float:
    """Compute gentle bidirectional bounded atempo factor to align speech to original window.

    In FFmpeg, `atempo > 1.0` speeds up audio (shortens duration), while `atempo < 1.0`
    slows it down. Clamping to [0.88, 1.18] preserves natural vocal cadence without
    chipmunk or sluggish artifacts while preventing mid-sentence dead air.
    """
    if actual_duration_s <= 0.0 or target_duration_s <= 0.0:
        return 1.0
    if min_ratio > max_ratio:
        raise ValueError(f"min_ratio ({min_ratio}) must be <= max_ratio ({max_ratio})")

    raw_ratio = actual_duration_s / target_duration_s
    if abs(raw_ratio - 1.0) <= deadband:
        return 1.0

    clamped = max(min_ratio, min(max_ratio, raw_ratio))
    return round(clamped, 4)


def build_atempo_filter_chain(ratio: float) -> str:
    """Convert any positive tempo ratio into a valid chained FFmpeg atempo filter string."""
    if ratio <= 0.0:
        raise ValueError(f"atempo ratio must be > 0, got {ratio}")
    if math.isclose(ratio, 1.0, abs_tol=1e-3):
        return "anull"

    factors: list[float] = []
    remaining = ratio
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def trim_tts_silence(
    input_wav: Path,
    output_wav: Path,
    *,
    threshold_db: float = -42.0,
    min_silence_s: float = 0.03,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Trim leading and trailing digital/breath silence from raw TTS output."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af = (
        f"silenceremove=start_periods=1:start_duration={min_silence_s}:"
        f"start_threshold={threshold_db}dB,"
        f"areverse,"
        f"silenceremove=start_periods=1:start_duration={min_silence_s}:"
        f"start_threshold={threshold_db}dB,"
        f"areverse"
    )
    run_ffmpeg(
        [
            "-i",
            str(input_wav),
            "-af",
            af,
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    # Guard against aggressively quiet clips getting emptied out
    try:
        dur = probe_media_duration(output_wav)
    except RuntimeError:
        dur = 0.0
    if dur < 0.05:
        run_ffmpeg(
            [
                "-i",
                str(input_wav),
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
    return output_wav


def fit_segment_to_window(
    input_wav: Path,
    output_wav: Path,
    *,
    target_duration_s: float,
    min_atempo: float = 0.88,
    max_atempo: float = 1.18,
    energy_offset_db: float = 0.0,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[Path, float]:
    """Trim TTS silence, apply per-clause energy offset, and align tightly to original window."""
    trimmed_wav = output_wav.with_name(f"{output_wav.stem}_trimmed.wav")
    trim_tts_silence(input_wav, trimmed_wav, ffmpeg_bin=ffmpeg_bin)

    actual_duration_s = probe_media_duration(trimmed_wav, ffprobe_bin=ffprobe_bin)
    ratio = compute_bounded_atempo(
        actual_duration_s,
        target_duration_s,
        min_ratio=min_atempo,
        max_ratio=max_atempo,
    )
    atempo_chain = build_atempo_filter_chain(ratio)
    # Apply subtle 8ms edge fade to prevent clicks when stitching onto timeline
    filters = [atempo_chain, "afade=t=in:d=0.008"]
    if abs(energy_offset_db) >= 0.05:
        clamped_db = max(-3.0, min(3.0, float(energy_offset_db)))
        filters.append(f"volume={clamped_db:+.2f}dB")
    af = ",".join(filters)

    run_ffmpeg(
        [
            "-i",
            str(trimmed_wav),
            "-af",
            af,
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    trimmed_wav.unlink(missing_ok=True)
    return output_wav, ratio


def extract_clean_reference_clip(
    vocals_wav: Path,
    segments: Sequence[SpeechSegment],
    output_wav: Path,
    *,
    target_duration_s: float = 6.0,
    window: tuple[float, float] | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Path:
    """Extract a clean speaker vocal reference clip (5-8s) for ChatterboxVC timbre bridging."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    total_dur = probe_media_duration(vocals_wav, ffprobe_bin=ffprobe_bin)

    if window is not None and window[1] > window[0]:
        start_s = max(0.0, float(window[0]))
        dur_s = min(max(0.5, float(window[1] - window[0])), 8.0)
    elif segments:
        # Pick the longest segment near target_duration_s, or start of first speech segment
        best = max(segments, key=lambda s: min(s.duration, target_duration_s))
        start_s = max(0.0, best.start)
        dur_s = min(max(best.duration, min(target_duration_s, total_dur - start_s)), 8.0)
    else:
        start_s = 0.0
        dur_s = min(target_duration_s, total_dur)

    dur_s = max(1.0, min(dur_s, max(1.0, total_dur - start_s)))
    run_ffmpeg(
        [
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur_s:.3f}",
            "-i",
            str(vocals_wav),
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return output_wav


def assemble_timeline_and_mix(
    clips: Sequence[AlignedClip],
    *,
    total_duration_s: float,
    output_wav: Path,
    dry_vocals_out: Path | None = None,
    bg_stem_wav: Path | None = None,
    mix_room_tone: bool = True,
    target_lufs: float = -16.0,
    bg_gain_db: float = -2.0,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Place aligned speech clips on the master timeline, normalize to -16 LUFS, and mix room tone.

    When `dry_vocals_out` is provided, writes the normalized DRY dubbed vocals track there
    before mixing with the preserved BS-RoFormer Music+SFX/room-tone stem. Stage 5 lip-sync
    is driven strictly by dry dubbed vocals so drums/SFX never trigger lip jitter, while the
    final MP4 remux receives the full mixed `output_wav`.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if dry_vocals_out is not None:
        dry_vocals_out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.5, total_duration_s)

    vocals_track_wav = (
        dry_vocals_out
        if dry_vocals_out is not None
        else output_wav.with_name(f"{output_wav.stem}_vocals_norm.wav")
    )

    if not clips:
        # Generate silent stereo track if no speech clips exist
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=stereo",
                "-t",
                f"{duration:.3f}",
                "-c:a",
                "pcm_s16le",
                str(vocals_track_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
    else:
        # Input 0 is a silent stereo bed of exact total duration so timeline length is deterministic
        inputs: list[str] = [
            "-f",
            "lavfi",
            "-t",
            f"{duration:.3f}",
            "-i",
            "anullsrc=r=44100:cl=stereo",
        ]
        filter_parts: list[str] = []
        mix_labels = ["[0:a]"]

        for idx, clip in enumerate(clips, start=1):
            inputs.extend(["-i", str(clip.audio_path)])
            delay_ms = max(0, int(round(clip.start_s * 1000)))
            label = f"[s{idx}]"
            filter_parts.append(
                f"[{idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"adelay={delay_ms}|{delay_ms}{label}"
            )
            mix_labels.append(label)

        mix_inputs = "".join(mix_labels)
        filter_parts.append(
            f"{mix_inputs}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
            f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[vout]"
        )
        filter_complex = ";".join(filter_parts)

        run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-t",
                f"{duration:.3f}",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(vocals_track_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )

    if mix_room_tone and bg_stem_wav and bg_stem_wav.exists():
        # Mix normalized dubbed vocals with preserved BS-RoFormer Music+SFX / room-tone stem
        filter_complex = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[vox];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={bg_gain_db:.1f}dB[bg];"
            f"[vox][bg]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[mix]"
        )
        run_ffmpeg(
            [
                "-i",
                str(vocals_track_wav),
                "-i",
                str(bg_stem_wav),
                "-filter_complex",
                filter_complex,
                "-map",
                "[mix]",
                "-t",
                f"{duration:.3f}",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        if dry_vocals_out is None:
            vocals_track_wav.unlink(missing_ok=True)
    else:
        if dry_vocals_out is not None:
            if vocals_track_wav.resolve() != output_wav.resolve():
                shutil.copy2(vocals_track_wav, output_wav)
        else:
            vocals_track_wav.replace(output_wav)

    return output_wav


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
    "ru": "rus",
    "ar": "ara",
    "hi": "hin",
    "nl": "nld",
    "pl": "pol",
    "sv": "swe",
    "tr": "tur",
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
