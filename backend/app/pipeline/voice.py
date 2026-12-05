"""Stage 4: Zero-Accent-Bleed Voice Synthesis & Studio Audio Mastering.

Supports four strategies:
  1. `bootstrap_cbvc_qwen3_icl` (Default, Apache 2.0 + MIT — Zero GPL):
     Generates a ~5s native target-language anchor clip via Qwen3-TTS-12Hz-1.7B-VoiceDesign
     (or uses a user-supplied 5s native human `dialect_anchor_path`), converts only that 5s clip
     to the original speaker's timbre via MIT ChatterboxVC (with `PerthImplicitWatermarker` guard),
     caches the target-language speaker prompt, and synthesizes all clauses via
     Qwen3-TTS-12Hz-1.7B-Base (ICL). Zero source-language accent bleed and zero GPL-3.0 code.
  2. `bootstrap_seedvc_qwen3_icl` (Optional GPL-3.0 isolated subprocess):
     Same 5s native anchor bootstrap + Qwen3-TTS-Base ICL, using Seed-VC (GPL-3.0) inside an
     isolated CLI subprocess venv for the 5s timbre conversion.
  3. `native_chatterboxvc` (MIT):
     Generates native target-language speech via Qwen3-TTS-VoiceDesign, then applies ChatterboxVC
     with a `perth.PerthImplicitWatermarker` no-op guard to every clause.
  4. `qwen3_direct_icl` (Apache 2.0):
     Direct zero-shot ICL via Qwen3-TTS-12Hz-1.7B-Base using the source speaker clip.

Every synthesized clause has leading/trailing TTS silence trimmed, is tightly aligned to its
original speech window via bounded `atempo` [0.88, 1.15], loudness-normalized to -16 LUFS into
`dubbed_vocals_dry.wav` (which drives Stage 5 lip-sync without drum/SFX jitter), and mixed back
with the BS-RoFormer Music+SFX/room-tone stem into `dubbed_audio.wav` for final MP4 remux.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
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
) -> str:
    """Build natural VoiceDesign style instruction for native accent bootstrap."""
    gender_clause = ""
    if gender_hint == "male":
        gender_clause = "adult male speaker, "
    elif gender_hint == "female":
        gender_clause = "adult female speaker, "
    base = (
        f"Clear, natural studio narration by a native {gender_clause}{accent} speaker, "
        "warm conversational cadence, crisp articulation, zero foreign accent, studio microphone."
    )
    extra = accent_style_prompt.strip()
    if extra:
        return f"{base} Additional style & delivery guidance: {extra}"
    return base


_QTTS_VOICEDESIGN_WORKER = r"""
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        device_map=device,
        dtype=dtype,
    )

    outputs = []
    for item in cfg["items"]:
        out_path = Path(item["output_wav"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Synthesizing VoiceDesign clip -> {out_path.name}", flush=True)
        wavs, sr = model.generate_voice_design(
            text=item["text"],
            language=cfg["language_name"],
            instruct=cfg["instruct"],
        )
        sf.write(str(out_path), wavs[0], sr)
        outputs.append({"index": item["index"], "wav": str(out_path), "sr": int(sr)})

    Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_QTTS_ICL_WORKER = r"""
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("Loading Qwen/Qwen3-TTS-12Hz-1.7B-Base (ICL)...", flush=True)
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
        sf.write(str(out_path), wavs[0], sr)
        outputs.append({"index": item["index"], "wav": str(out_path), "sr": int(sr)})

    Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

_SEEDVC_WORKER = r"""
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    seedvc_repo = Path(cfg["seedvc_repo"])
    source_wav = Path(cfg["source_wav"])
    target_wav = Path(cfg["target_wav"])
    output_wav = Path(cfg["output_wav"])
    out_dir = output_wav.parent / "seedvc_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    inference_py = seedvc_repo / "inference.py"
    if not inference_py.exists():
        raise FileNotFoundError(f"Seed-VC inference.py not found at {inference_py}")

    cmd = [
        sys.executable,
        str(inference_py),
        "--source",
        str(source_wav),
        "--target",
        str(target_wav),
        "--output",
        str(out_dir),
        "--diffusion-steps",
        str(cfg.get("diffusion_steps", 25)),
        "--length-adjust",
        "1.0",
        "--inference-cfg-rate",
        "0.7",
        "--f0-condition",
        "False",
        "--fp16",
        "True",
    ]
    print(f"Running Seed-VC timbre conversion: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(seedvc_repo), check=True)

    produced = sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not produced:
        raise RuntimeError(f"Seed-VC finished without writing a .wav in {out_dir}")

    shutil.copy2(produced[0], output_wav)
    Path(sys.argv[2]).write_text(json.dumps({"converted_wav": str(output_wav)}), encoding="utf-8")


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
    print(f"Loading ChatterboxVC on {device} (with PerthImplicitWatermarker guard)...", flush=True)
    model = ChatterboxVC.from_pretrained(device=device)

    target_voice_path = cfg["target_voice_wav"]
    outputs = []
    for item in cfg["items"]:
        out_path = Path(item["output_wav"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Converting segment {item['index']} via ChatterboxVC...", flush=True)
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


def _prompt_cache_key(
    ref_wav: Path,
    target_lang: str,
    accent: str,
    gender_hint: str,
    *,
    voice_strategy: str = "bootstrap_cbvc_qwen3_icl",
    accent_style_prompt: str = "",
    dialect_anchor_path: Path | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(ref_wav.read_bytes())
    h.update(
        f"|{voice_strategy}|{target_lang}|{accent}|{gender_hint}|{accent_style_prompt.strip()}|v2".encode(
            "utf-8"
        )
    )
    if dialect_anchor_path is not None and dialect_anchor_path.exists():
        h.update(b"|anchor|")
        h.update(dialect_anchor_path.read_bytes())
    return h.hexdigest()[:16]


def _prepare_native_bootstrap_clip(
    voice_dir: Path,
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
    native_boot_wav = voice_dir / "native_bootstrap_5s.wav"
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
            "instruct": instruct,
            "items": [{"index": 0, "text": bootstrap_text, "output_wav": str(native_boot_wav)}],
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
    voice_strategy: str,
    mix_room_tone: bool,
    target_lufs: float,
    speaker_gender_hint: str,
    total_duration_s: float | None,
    settings: Settings,
    accent_style_prompt: str = "",
    dialect_anchor_path: str | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> VoiceResult:
    """Synthesize translated segments, align to active speech windows, and master final track."""
    voice_dir = job_dir / "voice"
    raw_dir = voice_dir / "raw_segments"
    aligned_dir = voice_dir / "aligned_segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    duration_s = total_duration_s or probe_media_duration(vocals_wav, ffprobe_bin=settings.ffprobe_bin)
    language_name = LANG_CODE_TO_QTTS_NAME.get(target_lang.lower(), "Spanish")
    instruct = build_voice_design_instruction(
        accent,
        speaker_gender_hint,
        accent_style_prompt=accent_style_prompt,
    )

    # Extract 6s clean reference clip from original speaker vocals
    speaker_ref_wav = voice_dir / "original_speaker_ref.wav"
    extract_clean_reference_clip(
        vocals_wav,
        segments,
        speaker_ref_wav,
        target_duration_s=6.0,
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
    )

    anchor_path_obj = Path(dialect_anchor_path) if dialect_anchor_path else None
    prompt_cache_hit = False
    active_prompt_wav = speaker_ref_wav
    raw_segment_wavs: dict[int, Path] = {}

    if voice_strategy in ("bootstrap_cbvc_qwen3_icl", "bootstrap_seedvc_qwen3_icl"):
        use_cbvc = voice_strategy == "bootstrap_cbvc_qwen3_icl"
        vc_label = "ChatterboxVC (MIT)" if use_cbvc else "Seed-VC (optional GPL-3.0 subprocess)"
        cache_dir = settings.cache_dir / "speaker_prompts"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = _prompt_cache_key(
            speaker_ref_wav,
            target_lang,
            accent,
            speaker_gender_hint,
            voice_strategy=voice_strategy,
            accent_style_prompt=accent_style_prompt,
            dialect_anchor_path=anchor_path_obj,
        )
        cached_prompt_wav = cache_dir / f"{cache_key}.wav"
        cached_meta_json = cache_dir / f"{cache_key}.json"
        bootstrap_text = (
            ""
            if dialect_anchor_path
            else NATIVE_BOOTSTRAP_SENTENCES.get(target_lang.lower(), NATIVE_BOOTSTRAP_SENTENCES["es"])
        )

        if cached_prompt_wav.exists() and cached_meta_json.exists():
            prompt_cache_hit = True
            bootstrap_text = json.loads(cached_meta_json.read_text(encoding="utf-8")).get(
                "bootstrap_text", bootstrap_text
            )
            if log_cb:
                log_cb(
                    f"Speaker prompt cache HIT ({cache_key}); skipping 5s {vc_label} bootstrap."
                )
        else:
            native_boot_wav, bootstrap_text = _prepare_native_bootstrap_clip(
                voice_dir,
                target_lang=target_lang,
                language_name=language_name,
                accent=accent,
                instruct=instruct,
                dialect_anchor_path=dialect_anchor_path,
                settings=settings,
                log_cb=log_cb,
            )

            if use_cbvc:
                if log_cb:
                    log_cb(
                        "Converting 5s native anchor clip to original speaker timbre via "
                        "ChatterboxVC (MIT, PerthImplicitWatermarker guard)..."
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
            else:
                if log_cb:
                    log_cb(
                        "Converting 5s native anchor clip to original speaker timbre via "
                        "Seed-VC (optional GPL-3.0 isolated subprocess)..."
                    )
                run_in_venv(
                    settings.venv_python("seedvc"),
                    _SEEDVC_WORKER,
                    {
                        "seedvc_repo": str(settings.seedvc_repo_dir),
                        "source_wav": str(native_boot_wav),
                        "target_wav": str(speaker_ref_wav),
                        "output_wav": str(cached_prompt_wav),
                        "diffusion_steps": 25,
                    },
                    log_cb=log_cb,
                    stage_label="seedvc",
                )

            cached_meta_json.write_text(
                json.dumps(
                    {
                        "voice_strategy": voice_strategy,
                        "target_lang": target_lang,
                        "accent": accent,
                        "accent_style_prompt": accent_style_prompt,
                        "dialect_anchor_used": bool(dialect_anchor_path),
                        "bootstrap_text": bootstrap_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        active_prompt_wav = voice_dir / "target_lang_speaker_prompt.wav"
        shutil.copy2(cached_prompt_wav, active_prompt_wav)

        if log_cb:
            log_cb(
                f"Synthesizing {len(segments)} clauses via Qwen3-TTS-12Hz-1.7B-Base "
                f"(Zero-Accent-Bleed ICL, {vc_label} bootstrap)..."
            )
        icl_items = [
            {
                "index": seg.index,
                "text": (seg.translated_text or seg.text).strip(),
                "output_wav": str(raw_dir / f"seg_{seg.index:04d}.wav"),
            }
            for seg in segments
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

    elif voice_strategy == "native_chatterboxvc":
        native_dir = voice_dir / "native_tts"
        native_dir.mkdir(parents=True, exist_ok=True)
        vd_items = [
            {
                "index": seg.index,
                "text": (seg.translated_text or seg.text).strip(),
                "output_wav": str(native_dir / f"seg_{seg.index:04d}.wav"),
            }
            for seg in segments
        ]
        if log_cb:
            log_cb(f"Generating {len(segments)} native {accent} clauses via Qwen3-TTS-VoiceDesign...")
        run_in_venv(
            settings.venv_python("qtts"),
            _QTTS_VOICEDESIGN_WORKER,
            {
                "language_name": language_name,
                "instruct": instruct,
                "items": vd_items,
            },
            log_cb=log_cb,
            stage_label="qtts_native",
        )

        cb_items = [
            {
                "index": item["index"],
                "source_wav": item["output_wav"],
                "output_wav": str(raw_dir / f"seg_{item['index']:04d}.wav"),
            }
            for item in vd_items
        ]
        if log_cb:
            log_cb("Applying ChatterboxVC (MIT) timbre conversion with Perth watermarker guard...")
        run_in_venv(
            settings.venv_python("cbvc"),
            _CHATTERBOX_VC_WORKER,
            {
                "target_voice_wav": str(speaker_ref_wav),
                "items": cb_items,
            },
            log_cb=log_cb,
            stage_label="chatterboxvc",
        )
        for item in cb_items:
            raw_segment_wavs[item["index"]] = Path(item["output_wav"])

    elif voice_strategy == "qwen3_direct_icl":
        ref_text = " ".join(s.text for s in segments[:2]).strip() or "Hello."
        icl_items = [
            {
                "index": seg.index,
                "text": (seg.translated_text or seg.text).strip(),
                "output_wav": str(raw_dir / f"seg_{seg.index:04d}.wav"),
            }
            for seg in segments
        ]
        if log_cb:
            log_cb(f"Synthesizing {len(segments)} clauses directly via Qwen3-TTS-12Hz-1.7B-Base ICL...")
        run_in_venv(
            settings.venv_python("qtts"),
            _QTTS_ICL_WORKER,
            {
                "language_name": language_name,
                "ref_audio": str(speaker_ref_wav),
                "ref_text": ref_text,
                "items": icl_items,
            },
            log_cb=log_cb,
            stage_label="qtts_direct_icl",
        )
        for item in icl_items:
            raw_segment_wavs[item["index"]] = Path(item["output_wav"])
    else:
        raise PipelineStageError(f"Unsupported voice_strategy: {voice_strategy}")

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
                f"Clause #{seg.index} [{seg.start:.2f}s-{placed_end_s:.2f}s]: "
                f"silence trimmed, bounded atempo={ratio:.3f}x"
            )

    dubbed_audio_wav = job_dir / "dubbed_audio.wav"
    dubbed_vocals_dry_wav = job_dir / "dubbed_vocals_dry.wav"
    if log_cb:
        mix_msg = "with preserved BS-RoFormer Music+SFX/room-tone stem" if (mix_room_tone and bg_stem_wav) else "vocals only"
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
        speaker_prompt_wav=active_prompt_wav,
        prompt_cache_hit=prompt_cache_hit,
        aligned_clips=aligned_clips,
    )
