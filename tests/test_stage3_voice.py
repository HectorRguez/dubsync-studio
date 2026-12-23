"""Stage 3 behavioral tests — batching, Drama 3 tags, anchor selection/pace, silence trim, atempo & mixing."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from libredub.common.speech import estimate_speech_units, strip_vocal_tags
from libredub.stage3_voice.anchors import build_native_anchors, write_wav_bytes
from libredub.stage3_voice.batching import (
    TTSBatch,
    _clean_text_for_drama3,
    coalesce_tts_batches,
    select_speaker_anchor_text,
)
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine, clean_text_for_drama3
from libredub.stage3_voice.mix import assemble_timeline_and_mix
from libredub.stage3_voice.timing import (
    _compress_internal_pauses_wav,
    compute_bounded_atempo,
    fast_wav_duration,
    trim_tts_silence,
)
from libredub.types import AlignedClip, SpeechSegment


def _write_tone_wav(path: Path, *, sr: int = 24000, lead_sil_s: float = 0.0, tone_s: float = 1.0, tail_sil_s: float = 0.0, amp: float = 0.35) -> Path:
    n_lead = int(sr * lead_sil_s)
    n_tone = int(sr * tone_s)
    n_tail = int(sr * tail_sil_s)
    samples = [0] * n_lead
    samples += [int(amp * 32767.0 * math.sin(2.0 * math.pi * 330.0 * i / sr)) for i in range(n_tone)]
    samples += [0] * n_tail
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_raw_pcm_wav_wrapping_and_speech_units(tmp_path: Path) -> None:
    raw_pcm = struct.pack("<2400h", *([0] * 2400))
    out = write_wav_bytes(raw_pcm, tmp_path / "out.wav")
    assert abs((fast_wav_duration(out) or 0.0) - 0.1) < 0.01
    assert strip_vocal_tags("¡Hola! <chuckle> ¿Qué tal?") == "¡Hola! ¿Qué tal?"
    assert estimate_speech_units("Hello <laugh> world", "en") > estimate_speech_units("Hello world", "en")


def test_coalesce_tts_batches_and_drama3_tag_mapping() -> None:
    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="a", translated_text="Hello there", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=2.15, end=4.0, text="b", translated_text="how are you?", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=4.5, end=6.0, text="c", translated_text="Great!", speaker_id="SPEAKER_01"),
    ]
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 2
    assert len(batches[0].segments) == 2
    assert batches[1].speaker_id == "SPEAKER_01"

    assert "[laughing]" in clean_text_for_drama3("Wait <laugh> really?", delivery_style="warm")
    assert clean_text_for_drama3("Hello", delivery_style="calm").startswith("[calm]")
    assert clean_text_for_drama3("<chuckle> Hello", delivery_style="warm") == "[warm] [chuckle] Hello"
    assert clean_text_for_drama3("Eres una estrella. <chuckle>", delivery_style="warm") == "[warm] Eres una estrella. [chuckle]"
    assert "<laugh>" not in _clean_text_for_drama3("Hi <laugh> there")


def test_select_speaker_anchor_text_prefers_complete_sentence() -> None:
    b0 = TTSBatch(
        index=0,
        start=0.0,
        end=4.0,
        speaker_id="SPEAKER_00",
        speaker_slot="left",
        text="You hear it a lot in headlines, and the industry is changing fast every single month.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=0, start=0.0, end=4.0, text="x", translated_text="x"),),
    )
    anchor = select_speaker_anchor_text([b0], "en")
    assert anchor.endswith(".")
    assert len(anchor.split()) >= 8


def test_trim_silence_atempo_bounds_and_anchor_pause_compression(tmp_path: Path) -> None:
    from libredub.config import AUDIO_ATEMPO_MIN

    raw = _write_tone_wav(tmp_path / "raw.wav", lead_sil_s=0.4, tone_s=1.0, tail_sil_s=0.6)
    trimmed = trim_tts_silence(raw, tmp_path / "trimmed.wav")
    dur = fast_wav_duration(trimmed) or 0.0
    assert 0.90 <= dur <= 1.25

    assert AUDIO_ATEMPO_MIN == 1.0
    assert compute_bounded_atempo(2.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18) == 1.0
    assert compute_bounded_atempo(1.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18) == 1.0
    assert compute_bounded_atempo(3.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18) == 1.18

    # Long dead-air void inside an anchor (1.0s silence between two phrases) gets capped cleanly
    sr = 44100
    tone = [int(0.35 * 32767.0 * math.sin(2.0 * math.pi * 330.0 * i / sr)) for i in range(int(sr * 0.6))]
    samples = tone + [0] * sr + tone
    gapped = tmp_path / "gapped_anc.wav"
    with wave.open(str(gapped), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    assert _compress_internal_pauses_wav(gapped, max_pause_s=0.18, silence_db=-44.0) is True
    assert (fast_wav_duration(gapped) or 0.0) < 1.55


def test_assemble_timeline_and_mix_with_10hz_envelope(tmp_path: Path) -> None:
    c0 = _write_tone_wav(tmp_path / "c0.wav", sr=44100, tone_s=1.0, amp=0.25)
    bg = _write_tone_wav(tmp_path / "bg.wav", sr=44100, tone_s=3.0, amp=0.05)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.5, audio_path=c0, speaker_id="SPEAKER_00")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        mix_room_tone=True,
        source_vocal_rms_10hz_db=[-18.0] * 30,
    )
    assert out.exists() and dry.exists()
    assert abs((fast_wav_duration(out) or 0.0) - 3.0) < 0.15


def test_assemble_timeline_and_mix_preserves_intelligibility_over_loud_bg(tmp_path: Path) -> None:
    """A softer secondary speaker over loud music must stay clearly above the local BG level."""
    from libredub.stage3_voice.mix import _pcm16_stereo_10hz_rms_db, _percentile_active_rms_db, _read_pcm16_stereo

    # Dubbed clip at ~-16 dB RMS; loud background music at ~-18 dB RMS (amp=0.18 -> ~-18 dB RMS)
    c0 = _write_tone_wav(tmp_path / "barley.wav", sr=44100, tone_s=1.2, amp=0.22)
    bg = _write_tone_wav(tmp_path / "loud_bg.wav", sr=44100, tone_s=3.0, amp=0.18)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.7, audio_path=c0, speaker_id="SPEAKER_01")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        mix_room_tone=True,
        normalize_loudness=False,
        # Original vocal was ~-19 dB (only ~1 dB below/near the -18 dB BG)
        source_vocal_rms_10hz_db=[-19.0] * 30,
    )
    dry_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(dry))
    bg_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(bg))
    dry_db = _percentile_active_rms_db(dry_bins[5:17], active_floor_db=-48.0, pct=0.75)
    bg_db = _percentile_active_rms_db(bg_bins[5:17], active_floor_db=-55.0, pct=0.75)
    assert dry_db is not None and bg_db is not None
    # Vocal-over-BG floor keeps the dubbed line at least ~+2.5 dB above the local BG stem
    assert dry_db >= bg_db + 2.5


def test_audiocpp_drama3_rtx5090_config_defaults() -> None:
    eng = AudioCppDrama3Engine(model_path="/models/drama3.gguf", port=8012)
    cfg = eng.build_server_config()
    assert cfg["backend"] == "cuda"
    assert 8 <= cfg["threads"] <= 16
    model = cfg["models"][0]
    assert model["family"] == "fish_drama3"
    assert model["task"] == "tts"
    opts = model["session_options"]
    assert opts["moe_cpu_expert_layers"] == 0
    assert opts["fish_drama3.context_length"] == 4096
    assert opts["fish_drama3.perf_mode"] == "cuda_perf"


def test_bundled_native_anchors_catalog_and_zero_fallback(tmp_path: Path) -> None:
    import pytest
    from libredub.config import Settings
    from libredub.stage3_voice.anchors import ANCHORS_DIR, load_anchor_manifest

    manifest = load_anchor_manifest()
    assert len(manifest) >= 19
    for locale, genders in manifest.items():
        assert set(genders.keys()) == {"m", "f"}, f"{locale} must ship both m and f anchors"
        for g, entry in genders.items():
            p = ANCHORS_DIR / entry["file"]
            assert p.exists(), f"Missing bundled anchor {p}"
            assert p.read_bytes()[:4] == b"fLaC", f"{p} must be FLAC"
            assert len(entry["text"].strip()) >= 15

    batch_m = TTSBatch(
        index=0,
        start=0.0,
        end=2.5,
        speaker_id="SPEAKER_00",
        speaker_slot="auto",
        text="Hola a todos.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=0, start=0.0, end=2.5, text="Hello", translated_text="Hola"),),
    )
    batch_f = TTSBatch(
        index=1,
        start=3.0,
        end=5.5,
        speaker_id="SPEAKER_01",
        speaker_slot="auto",
        text="Encantada de conocerte.",
        delivery_style="bright",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=1, start=3.0, end=5.5, text="Nice to meet you", translated_text="Encantada"),),
    )
    res = build_native_anchors(
        {"SPEAKER_00": [batch_m], "SPEAKER_01": [batch_f]},
        tmp_path / "anchors",
        speaker_casting={"SPEAKER_00": "Warm male baritone", "SPEAKER_01": "Bright female alto"},
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        settings=Settings(),
    )
    assert res.by_speaker["SPEAKER_00"][0].name == "es-ES_m.flac"
    assert res.by_speaker["SPEAKER_01"][0].name == "es-ES_f.flac"
    assert res.by_speaker["SPEAKER_00"][0].exists() and res.by_speaker["SPEAKER_01"][0].exists()

    with pytest.raises(ValueError, match="No bundled native anchor"):
        build_native_anchors(
            {"SPEAKER_00": [batch_m]},
            tmp_path / "anchors",
            speaker_casting={"SPEAKER_00": "Male"},
            target_lang="zz",
            settings=Settings(),
        )


def test_drama3_server_config_uses_tts_task_and_anchor_strips_leading_punctuation() -> None:
    from libredub.stage3_voice.batching import select_speaker_anchor_text
    from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine
    from libredub.stage3_voice.synthesize import _Take, _flag_mismatched_takes

    engine = AudioCppDrama3Engine(model_path="/models/drama3.gguf")
    cfg = engine.build_server_config()
    assert cfg["models"][0]["task"] == "tts"

    breath_batch = TTSBatch(
        index=0,
        start=0.0,
        end=4.0,
        speaker_id="SPEAKER_02",
        speaker_slot="auto",
        text="<breath> Vamos a dar un paseo largo por la terraza ahora mismo, nunca había visto nada igual.",
        delivery_style="warm",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=0, start=0.0, end=4.0, text="Let us walk", translated_text="Vamos"),),
    )
    anchor_txt = select_speaker_anchor_text([breath_batch], "es")
    assert not anchor_txt.startswith(",")
    assert anchor_txt.startswith("Vamos")

    # A short line with a <chuckle> tag (2.83s vs 2.20s window) should NOT be over-flagged to tighten
    chuckle_batch = TTSBatch(
        index=5,
        start=10.0,
        end=12.2,
        speaker_id="SPEAKER_01",
        speaker_slot="auto",
        text="<chuckle> Te rindes muy fácil.",
        delivery_style="teasing",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=5, start=10.0, end=12.2, text="You give up easily", translated_text="Te rindes muy fácil."),),
    )
    flagged = _flag_mismatched_takes([_Take(chuckle_batch, Path("/tmp/x.wav"), 2.83)], "es")
    assert flagged == []
