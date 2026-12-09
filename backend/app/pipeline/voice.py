"""Stage 3: Native Voice Synthesis & Studio Audio Mastering via Vertex AI Gemini 3.8 Flash-Lite TTS.

Single uncompromising production voice engine (0 MB GPU VRAM, zero foreign accent bleed):
  1. For each detected speaker, creates a temporary prompted voice (`VOICE_TYPE_PROMPTED`) on
     Google Cloud Vertex AI from Stage 2 Gemini 4 Hydrogen's casting description + regional accent.
  2. Synthesizes every pause-aligned clause for that speaker with that locked voice ID via
     `gemini-3.8-flash-lite-tts` (`responseModalities: ["AUDIO"]`), guaranteeing 100% consistent
     timbre and native prosody across turns.
  3. Always deletes every temporary Vertex AI voice resource in a `finally:` block.
  4. Trims digital silence, applies bidirectional bounded `atempo` [0.88x, 1.18x] + per-clause
     `energy_offset_db`, enforces strict non-overlap timeline placement, exports isolated
     per-speaker dry vocal tracks (`speaker_left_dry.wav`, `speaker_right_dry.wav`) for Stage 4
     TBDub lip-sync, and masters the `-16 LUFS` broadcast mix with Stage 1's surgical BG stem.
"""

from __future__ import annotations

import base64
import re
import shutil
import struct
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    fit_segment_to_window,
    probe_media_duration,
    run_ffmpeg,
)
from app.pipeline.multispeaker import build_speaker_profiles, isolate_speaker_audio_track
from app.pipeline.vertex_auth import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from app.schemas import SpeechSegment, VoicePreviewRecord

VERTEX_TTS_MODEL_DEFAULT = "gemini-3.8-flash-lite-tts"

# Every voice is created with this pace. Left to the casting, the speaking rate ranges from about
# 5 to 9 syllables per second, and energy words alone ("enthusiastic", "upbeat") add 10-20%. This
# wording pulls such a voice back toward the rate Stage 2 sizes each translation for
# (`director._SPEECH_PACE`); voices still differ by about 10%. Change the two together.
VOICE_PACE_PROMPT = "Speaks at a steady, moderate pace: never rushed, never fast, even when excited."


def build_voice_design_prompt(
    accent: str,
    accent_style_prompt: str = "",
    casting_instruction: str = "",
) -> str:
    """Build the Vertex AI `VOICE_TYPE_PROMPTED` voice description for a speaker."""
    parts: list[str] = []
    if casting_instruction.strip():
        parts.append(casting_instruction.strip())
    else:
        parts.append(
            f"Clear, natural studio voice of an authentic native {accent} speaker, "
            "warm conversational cadence, crisp articulation, zero foreign accent."
        )

    joined = " ".join(parts).lower()
    if accent.strip() and accent.strip().lower() not in joined:
        parts.append(f"Authentic native {accent} accent with zero foreign accent bleed.")

    parts.append(VOICE_PACE_PROMPT)

    extra = accent_style_prompt.strip()
    if extra:
        parts.append(f"Delivery & style guidance: {extra}")

    return " ".join(parts)


def write_vertex_audio_payload(audio_bytes: bytes, mime_type: str, output_wav: Path) -> Path:
    """Write Vertex AI TTS audio bytes to a valid PCM16 WAV file (handles WAV or raw L16 PCM)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        output_wav.write_bytes(audio_bytes)
        return output_wav

    # Fallback: raw linear PCM (`audio/L16;rate=24000`) -> wrap with standard RIFF WAV header
    sample_rate = 24000
    for token in (mime_type or "").split(";"):
        tok = token.strip().lower()
        if tok.startswith("rate="):
            try:
                sample_rate = int(tok.split("=", 1)[1])
            except ValueError:
                pass
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return output_wav


@dataclass(frozen=True)
class VoiceResult:
    dubbed_audio_wav: Path
    dubbed_vocals_dry_wav: Path
    aligned_clips: list[AlignedClip]
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)
    tts_model: str = VERTEX_TTS_MODEL_DEFAULT
    estimated_cost_usd: float = 0.0


def run_voice_synthesis(
    segments: Sequence[SpeechSegment],
    bg_stem_wav: Path | None,
    job_dir: Path,
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: dict[str, str] | None = None,
    multi_speaker: bool = False,
    mix_room_tone: bool = True,
    target_lufs: float = -16.0,
    total_duration_s: float,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Synthesize every directed clause via Vertex AI `gemini-3.8-flash-lite-tts` & master audio."""
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT must be set in backend/.env for Stage 3 Vertex AI Voice Synthesis."
        )

    voice_dir = job_dir / "voice"
    raw_dir = voice_dir / "raw_segments"
    aligned_dir = voice_dir / "aligned_segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    duration_s = max(0.5, float(total_duration_s))
    bcp47_lang = resolve_bcp47_language_code(target_lang, accent)
    casting_map = speaker_casting or {}
    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    is_multi = multi_speaker or len(profiles) > 1

    token = resolve_gcp_access_token(settings.vertex_access_token)
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"
    tts_model = settings.vertex_tts_model
    synth_url = (
        f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}"
        f"/publishers/google/models/{tts_model}:generateContent"
    )

    created_voice_ids: dict[str, str] = {}
    raw_segment_wavs: dict[int, Path] = {}
    total_text_tokens = 0
    total_audio_tokens = 0
    run_tag = uuid.uuid4().hex[:8]

    try:
        # 1. Create one temporary prompted voice per speaker for 100% timbre lock
        for spk_id, profile in profiles.items():
            spk_segments = [seg for seg in segments if seg.speaker_id == spk_id]
            if not spk_segments:
                continue

            hydrogen_cast = (
                casting_map.get(spk_id)
                or casting_map.get(profile.speaker_slot)
                or casting_map.get(profile.speaker_slot.upper())
                or ""
            )
            voice_prompt = build_voice_design_prompt(
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                casting_instruction=hydrogen_cast,
            )
            if log_cb:
                log_cb(
                    f"[{spk_id}/{profile.speaker_slot}] Creating Vertex AI prompted voice "
                    f"({bcp47_lang})..."
                )

            created = vertex_http_json(
                voices_url,
                method="POST",
                payload={
                    "store": True,
                    "voice": {
                        "type": "VOICE_TYPE_PROMPTED",
                        "displayName": f"dubsync-tmp-{run_tag}-{spk_id.lower()}",
                        "languageCode": bcp47_lang,
                        "prompted": {"input": voice_prompt},
                    },
                },
                access_token=token,
                timeout_s=90.0,
            )
            voice_id = str(created.get("id") or "").strip()
            if not voice_id:
                raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID: {created}")
            created_voice_ids[spk_id] = voice_id

            usage = created.get("usage") or {}
            total_text_tokens += int(usage.get("promptTokenCount", 0) or 0)
            total_audio_tokens += int(usage.get("candidatesTokenCount", 0) or 0)

        # 2. Synthesize every clause using its speaker's locked voice ID
        for seg in segments:
            text_to_speak = (seg.translated_text or seg.text).strip()
            voice_id = created_voice_ids.get(seg.speaker_id)
            if not voice_id:
                raise RuntimeError(f"No Vertex AI voice created for speaker '{seg.speaker_id}'.")

            res = vertex_http_json(
                synth_url,
                method="POST",
                payload={
                    "contents": [{"role": "user", "parts": [{"text": text_to_speak}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "languageCode": bcp47_lang,
                            "voiceConfig": {"voice": voice_id},
                        },
                    },
                },
                access_token=token,
                timeout_s=90.0,
            )
            parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            inline = next((p.get("inlineData") for p in parts if "inlineData" in p), None)
            if not inline or not inline.get("data"):
                raise RuntimeError(
                    f"Vertex AI {tts_model} returned no audio inlineData for clause #{seg.index}."
                )

            raw_wav = raw_dir / f"seg_{seg.index:04d}.wav"
            write_vertex_audio_payload(
                base64.b64decode(inline["data"]),
                str(inline.get("mimeType") or "audio/wav"),
                raw_wav,
            )
            raw_segment_wavs[seg.index] = raw_wav

            u = res.get("usageMetadata") or {}
            total_text_tokens += int(u.get("promptTokenCount", 0) or 0)
            total_audio_tokens += int(u.get("candidatesTokenCount", 0) or 0)
    finally:
        # Guaranteed cleanup of every temporary Vertex AI voice resource
        for spk_id, voice_id in created_voice_ids.items():
            try:
                vertex_http_json(
                    f"{voices_url}/{voice_id}",
                    method="DELETE",
                    payload=None,
                    access_token=token,
                    timeout_s=30.0,
                )
                if log_cb:
                    log_cb(f"[{spk_id}] Deleted temporary Vertex AI voice {voice_id}.")
            except Exception as cleanup_exc:
                if log_cb:
                    log_cb(
                        f"[{spk_id}] Warning: failed to delete temporary Vertex voice "
                        f"{voice_id}: {cleanup_exc}"
                    )

    # 3. Trim silence, apply bidirectional bounded atempo [0.88x, 1.18x], and enforce non-overlap
    ordered_segments = sorted(segments, key=lambda s: (s.start, s.end, s.index))
    aligned_clips: list[AlignedClip] = []
    prev_end_by_speaker: dict[str, float] = {}

    for pos, seg in enumerate(ordered_segments):
        raw_wav = raw_segment_wavs[seg.index]
        aligned_wav = aligned_dir / f"aligned_{seg.index:04d}.wav"

        # Allow a tiny natural overrun only into trailing silence before the next clause
        next_start = ordered_segments[pos + 1].start if pos + 1 < len(ordered_segments) else duration_s
        min_start = max(seg.start, prev_end_by_speaker.get(seg.speaker_id, 0.0) + 0.02)
        target_dur = max(0.25, seg.duration)

        _, ratio = fit_segment_to_window(
            raw_wav,
            aligned_wav,
            target_duration_s=target_dur,
            min_atempo=settings.audio_atempo_min,
            max_atempo=settings.audio_atempo_max,
            energy_offset_db=seg.energy_offset_db,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        aligned_dur = probe_media_duration(aligned_wav, ffprobe_bin=settings.ffprobe_bin)
        placed_start_s = round(min(duration_s - 0.05, min_start), 3)
        # Keep non-overlapping boundary when the same speaker follows immediately
        max_allowed_end = duration_s
        if pos + 1 < len(ordered_segments) and ordered_segments[pos + 1].speaker_id == seg.speaker_id:
            max_allowed_end = min(duration_s, max(placed_start_s + 0.10, next_start - 0.02))
        placed_end_s = round(min(max_allowed_end, placed_start_s + max(0.05, aligned_dur)), 3)
        prev_end_by_speaker[seg.speaker_id] = placed_end_s

        aligned_clips.append(
            AlignedClip(
                index=seg.index,
                start_s=placed_start_s,
                end_s=max(round(placed_start_s + 0.05, 3), placed_end_s),
                audio_path=aligned_wav,
                applied_atempo=ratio,
            )
        )
        if log_cb:
            log_cb(
                f"Clause #{seg.index} [{seg.speaker_id}/{seg.speaker_slot} "
                f"{placed_start_s:.2f}s-{placed_end_s:.2f}s]: trimmed, atempo={ratio:.3f}x, "
                f"energy={seg.energy_offset_db:+.1f} dB"
            )

    # 4. Isolate per-speaker dry vocal tracks for multi-speaker TBDub active-span rendering
    speaker_dry_tracks: dict[str, Path] = {}
    if is_multi:
        for spk_id, profile in profiles.items():
            slot_key = profile.speaker_slot if profile.speaker_slot in ("left", "right") else spk_id.lower()
            spk_dry_wav = job_dir / f"speaker_{slot_key}_dry.wav"
            isolate_speaker_audio_track(
                spk_id,
                aligned_clips,
                ordered_segments,
                total_duration_s=duration_s,
                output_wav=spk_dry_wav,
                target_lufs=target_lufs,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            speaker_dry_tracks[slot_key] = spk_dry_wav
            if log_cb:
                log_cb(f"Exported isolated per-speaker dry vocal track: {spk_dry_wav.name}")

    # 5. Master broadcast stereo audio (-16 LUFS) with Stage 1 surgical background stem
    dubbed_audio_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    if log_cb:
        mix_msg = (
            "with preserved surgical Music+SFX+Ambience stem"
            if (mix_room_tone and bg_stem_wav)
            else "vocals only"
        )
        log_cb(
            f"Mastering timeline to {target_lufs:.1f} LUFS "
            f"(dry vocals -> {dubbed_vocals_dry_wav.name}, master mix {mix_msg})..."
        )

    assemble_timeline_and_mix(
        aligned_clips,
        total_duration_s=duration_s,
        output_wav=dubbed_audio_wav,
        dry_vocals_out=dubbed_vocals_dry_wav,
        bg_stem_wav=bg_stem_wav,
        mix_room_tone=mix_room_tone,
        target_lufs=target_lufs,
        bg_gain_db=settings.audio_bg_gain_db,
        ffmpeg_bin=settings.ffmpeg_bin,
    )

    est_usd = round((total_text_tokens * 0.50 + total_audio_tokens * 10.0) / 1_000_000.0, 5)
    return VoiceResult(
        dubbed_audio_wav=dubbed_audio_wav,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
        aligned_clips=aligned_clips,
        speaker_dry_tracks=speaker_dry_tracks,
        tts_model=tts_model,
        estimated_cost_usd=est_usd,
    )


def _safe_speaker_key(speaker_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (speaker_id or "SPEAKER_00").strip()).strip("_")
    return cleaned or "SPEAKER_00"


def _pick_preview_sample_text(spk_segments: Sequence[SpeechSegment], fallback_accent: str) -> str:
    parts: list[str] = []
    total = 0
    for seg in spk_segments:
        txt = (seg.translated_text or seg.text or "").strip()
        if not txt:
            continue
        parts.append(txt)
        total += len(txt)
        if total >= 65 or len(parts) >= 2:
            break
    joined = " ".join(parts).strip()
    if joined:
        return joined[:220]
    return f"Hola, esta es una prueba de voz natural con acento {fallback_accent}."


def _write_mock_preview_wav(out_wav: Path, *, freq_hz: int = 440, duration_s: float = 2.0, ffmpeg_bin: str = "ffmpeg") -> float:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which(ffmpeg_bin):
        try:
            run_ffmpeg(
                [
                    "-f", "lavfi",
                    "-i", f"sine=frequency={freq_hz}:duration={duration_s:.2f}:sample_rate=24000",
                    "-af", "volume=-16dB,afade=t=in:d=0.05,afade=t=out:st=1.8:d=0.2",
                    "-ac", "1", "-c:a", "pcm_s16le", str(out_wav),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            return duration_s
        except Exception:
            pass
    n_frames = int(duration_s * 16000)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", 0) * n_frames)
    return duration_s


def generate_speaker_voice_previews(
    segments: Sequence[SpeechSegment],
    job_dir: Path,
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: dict[str, str] | None = None,
    multi_speaker: bool = False,
    only_speaker_id: str | None = None,
    custom_sample_text: str | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[VoicePreviewRecord], list[tuple[str, Path]], float]:
    """Generate short playable audition WAVs per speaker (0 MB GPU VRAM, ~4-6s on Vertex AI).

    Returns (voice_preview_records, [(artifact_name, local_path), ...], estimated_cost_usd).
    """
    casting_map = speaker_casting or {}
    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    if not profiles:
        return [], [], 0.0

    target_speakers = [
        (spk_id, prof)
        for spk_id, prof in profiles.items()
        if not only_speaker_id or spk_id == only_speaker_id
    ]
    if not target_speakers:
        return [], [], 0.0

    bcp47_lang = resolve_bcp47_language_code(target_lang, accent)
    previews: list[VoicePreviewRecord] = []
    artifacts_out: list[tuple[str, Path]] = []

    if settings.mock_pipeline:
        for idx, (spk_id, profile) in enumerate(target_speakers):
            spk_segments = [s for s in segments if s.speaker_id == spk_id]
            sample_text = (custom_sample_text or "").strip() or _pick_preview_sample_text(spk_segments, accent)
            cast_str = (
                casting_map.get(spk_id)
                or casting_map.get(profile.speaker_slot)
                or casting_map.get(profile.speaker_slot.upper())
                or ""
            )
            voice_prompt = build_voice_design_prompt(
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                casting_instruction=cast_str,
            )
            artifact_name = f"voice_preview_{_safe_speaker_key(spk_id)}.wav"
            out_wav = job_dir / artifact_name
            dur = _write_mock_preview_wav(out_wav, freq_hz=360 + idx * 120, ffmpeg_bin=settings.ffmpeg_bin)
            previews.append(
                VoicePreviewRecord(
                    speaker_id=spk_id,
                    speaker_slot=profile.speaker_slot,
                    artifact_name=artifact_name,
                    sample_text=sample_text,
                    casting_prompt=cast_str or voice_prompt,
                    duration_s=round(dur, 2),
                    updated_at=datetime.now(timezone.utc),
                )
            )
            artifacts_out.append((artifact_name, out_wav))
        return previews, artifacts_out, 0.0

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set to generate Vertex AI voice previews.")

    token = resolve_gcp_access_token(settings.vertex_access_token)
    api_base = vertex_api_base(settings.vertex_location)
    voices_url = f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}/voices"
    tts_model = settings.vertex_tts_model
    synth_url = (
        f"{api_base}/v1beta1/projects/{project_id}/locations/{settings.vertex_location}"
        f"/publishers/google/models/{tts_model}:generateContent"
    )
    run_tag = uuid.uuid4().hex[:8]
    created_voice_ids: dict[str, str] = {}
    total_text_tokens = 0
    total_audio_tokens = 0

    try:
        for spk_id, profile in target_speakers:
            spk_segments = [s for s in segments if s.speaker_id == spk_id]
            sample_text = (custom_sample_text or "").strip() or _pick_preview_sample_text(spk_segments, accent)
            cast_str = (
                casting_map.get(spk_id)
                or casting_map.get(profile.speaker_slot)
                or casting_map.get(profile.speaker_slot.upper())
                or ""
            )
            voice_prompt = build_voice_design_prompt(
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                casting_instruction=cast_str,
            )
            if log_cb:
                log_cb(f"[{spk_id}] Generating voice audition preview ({bcp47_lang})...")

            created = vertex_http_json(
                voices_url,
                method="POST",
                payload={
                    "store": True,
                    "voice": {
                        "type": "VOICE_TYPE_PROMPTED",
                        "displayName": f"dubsync-prev-{run_tag}-{_safe_speaker_key(spk_id).lower()}",
                        "languageCode": bcp47_lang,
                        "prompted": {"input": voice_prompt},
                    },
                },
                access_token=token,
                timeout_s=90.0,
            )
            voice_id = str(created.get("id") or "").strip()
            if not voice_id:
                raise RuntimeError(f"Vertex AI CreateVoice returned no voice ID for preview: {created}")
            created_voice_ids[spk_id] = voice_id
            usage = created.get("usage") or {}
            total_text_tokens += int(usage.get("promptTokenCount", 0) or 0)
            total_audio_tokens += int(usage.get("candidatesTokenCount", 0) or 0)

            res = vertex_http_json(
                synth_url,
                method="POST",
                payload={
                    "contents": [{"role": "user", "parts": [{"text": sample_text}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "languageCode": bcp47_lang,
                            "voiceConfig": {"voice": voice_id},
                        },
                    },
                },
                access_token=token,
                timeout_s=90.0,
            )
            parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            inline = next((p.get("inlineData") for p in parts if "inlineData" in p), None)
            if not inline or not inline.get("data"):
                raise RuntimeError(f"Vertex AI {tts_model} returned no audio for {spk_id} preview.")

            artifact_name = f"voice_preview_{_safe_speaker_key(spk_id)}.wav"
            out_wav = job_dir / artifact_name
            write_vertex_audio_payload(
                base64.b64decode(inline["data"]),
                str(inline.get("mimeType") or "audio/wav"),
                out_wav,
            )
            u = res.get("usageMetadata") or {}
            total_text_tokens += int(u.get("promptTokenCount", 0) or 0)
            total_audio_tokens += int(u.get("candidatesTokenCount", 0) or 0)

            dur_s = 0.0
            try:
                dur_s = probe_media_duration(out_wav, ffprobe_bin=settings.ffprobe_bin)
            except Exception:
                pass

            previews.append(
                VoicePreviewRecord(
                    speaker_id=spk_id,
                    speaker_slot=profile.speaker_slot,
                    artifact_name=artifact_name,
                    sample_text=sample_text,
                    casting_prompt=cast_str or voice_prompt,
                    duration_s=round(dur_s, 2),
                    updated_at=datetime.now(timezone.utc),
                )
            )
            artifacts_out.append((artifact_name, out_wav))
            if log_cb:
                log_cb(f"[{spk_id}] Voice audition ready: {artifact_name} ({dur_s:.2f}s)")
    finally:
        for spk_id, voice_id in created_voice_ids.items():
            try:
                vertex_http_json(
                    f"{voices_url}/{voice_id}",
                    method="DELETE",
                    payload=None,
                    access_token=token,
                    timeout_s=30.0,
                )
            except Exception as cleanup_exc:
                if log_cb:
                    log_cb(f"[{spk_id}] Warning: failed to delete preview voice {voice_id}: {cleanup_exc}")

    est_usd = round((total_text_tokens * 0.50 + total_audio_tokens * 10.0) / 1_000_000.0, 5)
    return previews, artifacts_out, est_usd
