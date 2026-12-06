"""Stage 4: Zero-Accent-Bleed Per-Speaker Voice Cloning & Studio Audio Mastering.

Single 100% commercial-safe engine (Apache 2.0 + MIT — zero GPL):
  For each detected speaker:
    1. `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (Apache 2.0, guided by Gemma 4 casting + regional accent,
       or a user-supplied 5s native human `dialect_anchor_path`) -> 5s native target-language anchor
    2. 1-time 5s `ChatterboxVC` (MIT, with `PerthImplicitWatermarker` guard) timbre bridge onto
       that speaker's overlap-free solo reference clip -> cached target-language speaker prompt
    3. `Qwen3-TTS-12Hz-1.7B-Base` (ICL, Apache 2.0) synthesizes all clauses for that speaker +
       `librosa.effects.trim` VAD silence trim + bounded `atempo` [0.88, 1.15]

Outputs:
  - `dubbed_vocals_dry.wav` (-16 LUFS combined dry vocals for single-speaker lip-sync)
  - `speaker_<slot>_dry.wav` (isolated per-speaker dry vocals for 2-pass multi-speaker lip-sync)
  - `dubbed_audio.wav` (-16 LUFS master mix with preserved BS-RoFormer Music+SFX/room-tone stem)
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import (
    AlignedClip,
    assemble_timeline_and_mix,
    extract_clean_reference_clip,
    fit_segment_to_window,
    probe_media_duration,
)
from app.pipeline.multispeaker import build_speaker_profiles, isolate_speaker_audio_track
from app.pipeline.subprocess_utils import PipelineStageError, run_in_venv
from app.schemas import SpeechSegment

# ~5-second native phonetically rich bootstrap utterances per target language
NATIVE_BOOTSTRAP_SENTENCES: dict[str, str] = {
    "es": "Hola, hoy vamos a repasar cada detalle con calma para que todo quede claro y natural.",
    "en": "Hello, today we are going to walk through every detail clearly so everything sounds completely natural.",
    "fr": "Bonjour, aujourd'hui nous allons parcourir chaque detail calmement pour que tout reste naturel et clair.",
    "de": "Hallo, heute gehen wir jedes Detail ganz entspannt durch, damit alles vollkommen klar und natuerlich klingt.",
    "it": "Ciao, oggi vedremo ogni singolo dettaglio con calma affinche tutto risulti chiaro e naturale.",
    "pt": "Ola, hoje vamos revisar cada detalhe com calma para que tudo fique bem claro e natural.",
    "ja": "Konnichiwa, kyou wa subete no shousai o wakariyasuku shizen ni go-setsumei shimasu.",
    "ko": "Annyeonghaseyo, oneureun modeun naeyongeul jayeonseureopgo myeonghwakhage seolmyeonghae deurigesseumnida.",
    "zh": "Ni hao, jintian women hui qingxi ziran de jiangjie mei yi ge xijie.",
}

LANG_CODE_TO_QTTS_NAME: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
}


def build_voice_design_instruction(
    accent: str,
    gender_hint: str = "auto",
    accent_style_prompt: str = "",
    casting_instruction: str = "",
) -> str:
    """Build natural VoiceDesign instruction combining Gemma 4 casting + regional accent + guidance."""
    parts: list[str] = []
    if casting_instruction.strip():
        parts.append(casting_instruction.strip())
    else:
        gender_clause = ""
        if gender_hint == "male":
            gender_clause = "adult male speaker, "
        elif gender_hint == "female":
            gender_clause = "adult female speaker, "
        parts.append(
            f"Clear, natural studio narration by a native {gender_clause}{accent} speaker, "
            "warm conversational cadence, crisp articulation, zero foreign accent, studio microphone."
        )

    if accent.lower() not in " ".join(parts).lower():
        parts.append(f"Native {accent} accent with zero foreign accent bleed.")

    extra = accent_style_prompt.strip()
    if extra:
        parts.append(f"Additional style & delivery guidance: {extra}")

    return " ".join(parts)


_QTTS_VOICEDESIGN_WORKER = r"""
import json
import sys
from pathlib import Path

import librosa
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (Apache 2.0)...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        device_map=device,
        dtype=dtype,
    )

    outputs = []
    for item in cfg["items"]:
        out_path = Path(item["output_wav"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Synthesizing VoiceDesign anchor -> {out_path.name}", flush=True)
        wavs, sr = model.generate_voice_design(
            text=item["text"],
            language=cfg["language_name"],
            instruct=item["instruct"],
        )
        trimmed, _ = librosa.effects.trim(wavs[0], top_db=28)
        wav_out = trimmed if len(trimmed) > int(0.25 * sr) else wavs[0]
        sf.write(str(out_path), wav_out, sr)
        outputs.append({"index": item["index"], "wav": str(out_path), "sr": int(sr)})

    Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_QTTS_ICL_WORKER = r"""
import json
import sys
from pathlib import Path

import librosa
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading Qwen/Qwen3-TTS-12Hz-1.7B-Base (ICL, Apache 2.0)...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map=device,
        dtype=dtype,
    )

    ref_audio = cfg["ref_audio"]
    ref_text = str(cfg.get("ref_text") or "").strip()
    language_name = cfg["language_name"]
    x_vector_only = bool(cfg.get("x_vector_only_mode", not bool(ref_text)))

    prompt_items = None
    if hasattr(model, "create_voice_clone_prompt"):
        print(
            f"Building reusable ICL voice-clone prompt (x_vector_only_mode={x_vector_only})...",
            flush=True,
        )
        prompt_kwargs = {
            "ref_audio": ref_audio,
            "x_vector_only_mode": x_vector_only,
        }
        if ref_text and not x_vector_only:
            prompt_kwargs["ref_text"] = ref_text
        prompt_items = model.create_voice_clone_prompt(**prompt_kwargs)

    outputs = []
    for item in cfg["items"]:
        out_path = Path(item["output_wav"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Synthesizing segment {item['index']} ({len(item['text'])} chars)...", flush=True)
        if prompt_items is not None:
            wavs, sr = model.generate_voice_clone(
                text=item["text"],
                language=language_name,
                voice_clone_prompt=prompt_items,
            )
        else:
            clone_kwargs = {
                "text": item["text"],
                "language": language_name,
                "ref_audio": ref_audio,
            }
            if ref_text and not x_vector_only:
                clone_kwargs["ref_text"] = ref_text
            else:
                clone_kwargs["x_vector_only_mode"] = True
            wavs, sr = model.generate_voice_clone(**clone_kwargs)
        # VAD silence trim via librosa.effects.trim before bounded atempo alignment
        trimmed, _ = librosa.effects.trim(wavs[0], top_db=28)
        wav_out = trimmed if len(trimmed) > int(0.15 * sr) else wavs[0]
        sf.write(str(out_path), wav_out, sr)
        outputs.append({"index": item["index"], "wav": str(out_path), "sr": int(sr)})

    Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_CHATTERBOX_VC_WORKER = r"""
import json
import sys
from pathlib import Path

# Guard against perth.PerthImplicitWatermarker returning None in environments where
# the optional implicit watermarker asset is unavailable.
try:
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        class _NoOpWatermarker:
            def apply_watermark(self, wav, sample_rate=None, *args, **kwargs):
                return wav

        perth.PerthImplicitWatermarker = _NoOpWatermarker
except Exception:
    import types

    class _NoOpWatermarker:
        def apply_watermark(self, wav, sample_rate=None, *args, **kwargs):
            return wav

    perth_mod = types.ModuleType("perth")
    perth_mod.PerthImplicitWatermarker = _NoOpWatermarker
    sys.modules["perth"] = perth_mod

import soundfile as sf
import torch
from chatterbox.vc import ChatterboxVC


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading ChatterboxVC (MIT) on {device} (with PerthImplicitWatermarker guard)...", flush=True)
    model = ChatterboxVC.from_pretrained(device=device)

    target_voice_path = cfg["target_voice_wav"]
    outputs = []
    for item in cfg["items"]:
        out_path = Path(item["output_wav"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Bridging 5s native anchor timbre -> {out_path.name}...", flush=True)
        wav = model.generate(audio=item["source_wav"], target_voice_path=target_voice_path)
        wav_np = wav.squeeze().detach().cpu().numpy()
        sf.write(str(out_path), wav_np, model.sr)
        outputs.append({"index": item["index"], "wav": str(out_path), "sr": int(model.sr)})

    Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True)
class VoiceResult:
    dubbed_audio_wav: Path
    dubbed_vocals_dry_wav: Path
    speaker_prompt_wav: Path
    prompt_cache_hit: bool
    aligned_clips: list[AlignedClip]
    speaker_dry_tracks: dict[str, Path] = field(default_factory=dict)


def _prompt_cache_key(
    ref_wav: Path,
    target_lang: str,
    accent: str,
    instruct: str,
    *,
    dialect_anchor_path: Path | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(ref_wav.read_bytes())
    h.update(f"|cbvc_qwen3_icl|{target_lang}|{accent}|{instruct.strip()}|v3".encode("utf-8"))
    if dialect_anchor_path is not None and dialect_anchor_path.exists():
        h.update(b"|anchor|")
        h.update(dialect_anchor_path.read_bytes())
    return h.hexdigest()[:16]


def _prepare_native_bootstrap_clip(
    speaker_dir: Path,
    *,
    target_lang: str,
    language_name: str,
    accent: str,
    instruct: str,
    dialect_anchor_path: str | None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[Path, str]:
    """Return a ~5s native target-language anchor WAV and its transcript (empty for custom anchor)."""
    native_boot_wav = speaker_dir / "native_bootstrap_5s.wav"
    if dialect_anchor_path:
        anchor = Path(dialect_anchor_path)
        if not anchor.exists() or not anchor.is_file():
            raise PipelineStageError(
                f"Specified dialect_anchor_path does not exist: {dialect_anchor_path}"
            )
        if log_cb:
            log_cb(f"Using user-supplied 5s native dialect anchor clip: {anchor.name}")
        shutil.copy2(anchor, native_boot_wav)
        return native_boot_wav, ""

    bootstrap_text = NATIVE_BOOTSTRAP_SENTENCES.get(
        target_lang.lower(),
        NATIVE_BOOTSTRAP_SENTENCES["es"],
    )
    if log_cb:
        log_cb(
            f"Generating 5s native {accent} anchor clip via Qwen3-TTS-12Hz-1.7B-VoiceDesign..."
        )
    run_in_venv(
        settings.venv_python("qtts"),
        _QTTS_VOICEDESIGN_WORKER,
        {
            "language_name": language_name,
            "items": [
                {
                    "index": 0,
                    "text": bootstrap_text,
                    "instruct": instruct,
                    "output_wav": str(native_boot_wav),
                }
            ],
        },
        log_cb=log_cb,
        stage_label="qtts_bootstrap",
    )
    return native_boot_wav, bootstrap_text


def run_voice_synthesis(
    segments: Sequence[SpeechSegment],
    vocals_wav: Path,
    bg_stem_wav: Path | None,
    job_dir: Path,
    *,
    target_lang: str,
    accent: str,
    mix_room_tone: bool,
    target_lufs: float,
    speaker_gender_hint: str,
    total_duration_s: float | None,
    settings: Settings,
    accent_style_prompt: str = "",
    dialect_anchor_path: str | None = None,
    speaker_casting: dict[str, str] | None = None,
    multi_speaker: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Synthesize per-speaker translated clauses via VoiceDesign -> ChatterboxVC -> Qwen3-TTS ICL."""
    voice_dir = job_dir / "voice"
    raw_dir = voice_dir / "raw_segments"
    aligned_dir = voice_dir / "aligned_segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    duration_s = total_duration_s or probe_media_duration(vocals_wav, ffprobe_bin=settings.ffprobe_bin)
    language_name = LANG_CODE_TO_QTTS_NAME.get(target_lang.lower(), "Spanish")
    casting_map = speaker_casting or {}

    profiles = build_speaker_profiles(segments, multi_speaker=multi_speaker)
    if not profiles:
        profiles = build_speaker_profiles(
            [SpeechSegment(index=0, start=0.0, end=max(1.0, duration_s), text="")],
            multi_speaker=False,
        )

    cache_dir = settings.cache_dir / "speaker_prompts"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_cache_hits = True
    last_prompt_wav = voice_dir / "target_lang_speaker_prompt.wav"
    raw_segment_wavs: dict[int, Path] = {}
    is_multi = multi_speaker or len(profiles) > 1

    for spk_id, profile in profiles.items():
        spk_segments = [seg for seg in segments if seg.speaker_id == spk_id]
        if not spk_segments:
            continue

        spk_dir = voice_dir / f"speaker_{profile.speaker_slot}_{spk_id.lower()}"
        spk_dir.mkdir(parents=True, exist_ok=True)

        # Extract 6s clean overlap-free solo reference clip for this speaker
        speaker_ref_wav = spk_dir / "original_speaker_ref.wav"
        extract_clean_reference_clip(
            vocals_wav,
            spk_segments,
            speaker_ref_wav,
            target_duration_s=6.0,
            window=profile.solo_reference_window,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )

        # Resolve Gemma 4 casting instruction for this speaker (by speaker_id or slot)
        gemma_cast = (
            casting_map.get(spk_id)
            or casting_map.get(profile.speaker_slot)
            or casting_map.get(profile.speaker_slot.upper())
            or ""
        )
        instruct = build_voice_design_instruction(
            accent,
            speaker_gender_hint,
            accent_style_prompt=accent_style_prompt,
            casting_instruction=gemma_cast,
        )

        # Custom dialect_anchor_path applies to single-speaker runs (or first speaker)
        spk_anchor = dialect_anchor_path if (not is_multi or spk_id == "SPEAKER_00") else None
        anchor_path_obj = Path(spk_anchor) if spk_anchor else None

        cache_key = _prompt_cache_key(
            speaker_ref_wav,
            target_lang,
            accent,
            instruct,
            dialect_anchor_path=anchor_path_obj,
        )
        cached_prompt_wav = cache_dir / f"{cache_key}.wav"
        cached_meta_json = cache_dir / f"{cache_key}.json"
        bootstrap_text = (
            ""
            if spk_anchor
            else NATIVE_BOOTSTRAP_SENTENCES.get(target_lang.lower(), NATIVE_BOOTSTRAP_SENTENCES["es"])
        )

        if cached_prompt_wav.exists() and cached_meta_json.exists():
            bootstrap_text = json.loads(cached_meta_json.read_text(encoding="utf-8")).get(
                "bootstrap_text", bootstrap_text
            )
            if log_cb:
                log_cb(
                    f"[{spk_id}/{profile.speaker_slot}] Speaker prompt cache HIT ({cache_key}); "
                    "skipping 5s ChatterboxVC bootstrap."
                )
        else:
            all_cache_hits = False
            native_boot_wav, bootstrap_text = _prepare_native_bootstrap_clip(
                spk_dir,
                target_lang=target_lang,
                language_name=language_name,
                accent=accent,
                instruct=instruct,
                dialect_anchor_path=spk_anchor,
                settings=settings,
                log_cb=log_cb,
            )

            if log_cb:
                log_cb(
                    f"[{spk_id}/{profile.speaker_slot}] Converting 5s native anchor to original "
                    "speaker timbre via ChatterboxVC (MIT, PerthImplicitWatermarker guard)..."
                )
            run_in_venv(
                settings.venv_python("cbvc"),
                _CHATTERBOX_VC_WORKER,
                {
                    "target_voice_wav": str(speaker_ref_wav),
                    "items": [
                        {
                            "index": 0,
                            "source_wav": str(native_boot_wav),
                            "output_wav": str(cached_prompt_wav),
                        }
                    ],
                },
                log_cb=log_cb,
                stage_label="cbvc_bootstrap",
            )

            cached_meta_json.write_text(
                json.dumps(
                    {
                        "speaker_id": spk_id,
                        "speaker_slot": profile.speaker_slot,
                        "target_lang": target_lang,
                        "accent": accent,
                        "instruct": instruct,
                        "dialect_anchor_used": bool(spk_anchor),
                        "bootstrap_text": bootstrap_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        active_prompt_wav = spk_dir / "target_lang_speaker_prompt.wav"
        shutil.copy2(cached_prompt_wav, active_prompt_wav)
        last_prompt_wav = active_prompt_wav

        if log_cb:
            log_cb(
                f"[{spk_id}/{profile.speaker_slot}] Synthesizing {len(spk_segments)} clauses via "
                "Qwen3-TTS-12Hz-1.7B-Base (Zero-Accent ICL + librosa VAD trim)..."
            )
        icl_items = [
            {
                "index": seg.index,
                "text": (seg.translated_text or seg.text).strip(),
                "output_wav": str(raw_dir / f"seg_{seg.index:04d}.wav"),
            }
            for seg in spk_segments
        ]
        run_in_venv(
            settings.venv_python("qtts"),
            _QTTS_ICL_WORKER,
            {
                "language_name": language_name,
                "ref_audio": str(active_prompt_wav),
                "ref_text": bootstrap_text,
                "x_vector_only_mode": not bool(bootstrap_text),
                "items": icl_items,
            },
            log_cb=log_cb,
            stage_label="qtts_icl",
        )
        for item in icl_items:
            raw_segment_wavs[item["index"]] = Path(item["output_wav"])

    # Align every synthesized clause tightly to its original active speech window
    aligned_clips: list[AlignedClip] = []
    for seg in segments:
        raw_wav = raw_segment_wavs[seg.index]
        aligned_wav = aligned_dir / f"aligned_{seg.index:04d}.wav"
        _, ratio = fit_segment_to_window(
            raw_wav,
            aligned_wav,
            target_duration_s=max(0.25, seg.duration),
            min_atempo=settings.audio_atempo_min,
            max_atempo=settings.audio_atempo_max,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )
        aligned_dur = probe_media_duration(aligned_wav, ffprobe_bin=settings.ffprobe_bin)
        placed_end_s = round(min(duration_s, seg.start + max(0.05, aligned_dur)), 3)
        aligned_clips.append(
            AlignedClip(
                index=seg.index,
                start_s=seg.start,
                end_s=max(round(seg.start + 0.05, 3), placed_end_s),
                audio_path=aligned_wav,
                applied_atempo=ratio,
            )
        )
        if log_cb:
            log_cb(
                f"Clause #{seg.index} [{seg.speaker_id}/{seg.speaker_slot} "
                f"{seg.start:.2f}s-{placed_end_s:.2f}s]: VAD trimmed, bounded atempo={ratio:.3f}x"
            )

    # Isolate per-speaker dry vocal tracks for multi-speaker 2-pass LatentSync
    speaker_dry_tracks: dict[str, Path] = {}
    if is_multi:
        for spk_id, profile in profiles.items():
            slot_key = profile.speaker_slot if profile.speaker_slot in ("left", "right") else spk_id.lower()
            spk_dry_wav = job_dir / f"speaker_{slot_key}_dry.wav"
            isolate_speaker_audio_track(
                spk_id,
                aligned_clips,
                segments,
                total_duration_s=duration_s,
                output_wav=spk_dry_wav,
                target_lufs=target_lufs,
                ffmpeg_bin=settings.ffmpeg_bin,
            )
            speaker_dry_tracks[slot_key] = spk_dry_wav
            if log_cb:
                log_cb(f"Exported isolated per-speaker dry vocal track: {spk_dry_wav.name}")

    dubbed_audio_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    if log_cb:
        mix_msg = (
            "with preserved BS-RoFormer Music+SFX/room-tone stem"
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

    return VoiceResult(
        dubbed_audio_wav=dubbed_audio_wav,
        dubbed_vocals_dry_wav=dubbed_vocals_dry_wav,
        speaker_prompt_wav=last_prompt_wav,
        prompt_cache_hit=all_cache_hits and bool(raw_segment_wavs),
        aligned_clips=aligned_clips,
        speaker_dry_tracks=speaker_dry_tracks,
    )
