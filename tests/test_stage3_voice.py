"""Stage 3 behavioral tests — batching, Drama 3 tags, anchor selection/pace, silence trim, atempo & mixing."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from libredub.common.pcm import read_pcm16, write_pcm16
from libredub.common.speech import estimate_speech_units, strip_vocal_tags
from libredub.stage3_voice.anchors import build_native_anchors
from libredub.stage3_voice.batching import (
    TTSBatch,
    coalesce_tts_batches,
)
from libredub.stage3_voice.gpu_drama3 import AudioCppDrama3Engine, clean_text_for_drama3
from libredub.stage3_voice.mix import _pcm16_stereo_10hz_rms_db, _read_pcm16_stereo, assemble_timeline_and_mix
from libredub.stage3_voice.timing import (
    _compress_internal_pauses_wav,
    compute_bounded_atempo,
    fit_segment_to_window,
    trim_tts_silence,
    wav_duration,
)
from libredub.stage3_voice.synthesize import _flag_mismatched_takes, _Take
from libredub.types import AlignedClip, SpeechSegment


def _write_tone_wav(path: Path, *, sr: int = 24000, ch: int = 1, lead_sil_s: float = 0.0, tone_s: float = 1.0, tail_sil_s: float = 0.0, amp: float = 0.35) -> Path:
    n_lead = int(sr * lead_sil_s)
    n_tone = int(sr * tone_s)
    n_tail = int(sr * tail_sil_s)
    samples = [0] * n_lead
    samples += [int(amp * 32767.0 * math.sin(2.0 * math.pi * 330.0 * i / sr)) for i in range(n_tone)]
    samples += [0] * n_tail
    samples = [s for s in samples for _ in range(ch)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def _append_tone(path: Path, tone_s: float) -> Path:
    """Append a tone to a 24 kHz mono WAV."""
    line = read_pcm16(path)
    tail = read_pcm16(_write_tone_wav(path.with_name("tail.wav"), tone_s=tone_s))
    assert line and tail
    write_pcm16(path, line[0] + tail[0], channels=1, sample_rate=24000)
    return path


def test_vocal_tag_stripping_and_speech_units() -> None:
    assert strip_vocal_tags("¡Hola! <chuckle> ¿Qué tal?") == "¡Hola! ¿Qué tal?"
    assert estimate_speech_units("Hello <laugh> world", "en") == estimate_speech_units("Hello world", "en") == 3.0


@pytest.mark.parametrize(
    ("lang", "text", "units"),
    [
        ("en", "Take the plate home", 4.0),
        ("en-GB", "Take the plate. Go home", 6.6),
        ("zh", "我们今天必须把这件事情做完", 13.0),
        ("zh_CN", "我们今天必须把这件事情做完", 13.0),
        ("ru", "Привет как твоя война сегодня", 10.0),
        ("hi", "नमस्ते आप कैसे हैं", 7.0),
        ("ar", "مرحبا كيف حالك اليوم", 10.0),
        ("fr", "l’homme d’hier", 3.0),
        ("pt", "não", 1.0),
        ("es", "Ángel", 2.0),
        ("tr", "kısa bir İstanbul", 6.0),
        ("es", "En 1999 y 2026", 18.0),
    ],
)
def test_speech_units_per_language(lang: str, text: str, units: float) -> None:
    assert estimate_speech_units(text, lang) == units


def test_coalesce_tts_batches_and_drama3_tag_mapping() -> None:
    segs = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="a", translated_text="Hello there", speaker_id="SPEAKER_00"),
        SpeechSegment(index=1, start=2.15, end=4.0, text="b", translated_text="how are you?", speaker_id="SPEAKER_00"),
        SpeechSegment(index=2, start=4.5, end=6.0, text="c", translated_text="Great!", speaker_id="SPEAKER_01"),
    ]
    batches = coalesce_tts_batches(segs)
    assert len(batches) == 2
    assert len(batches[0].segments) == 2
    assert batches[0].text == "Hello there how are you?"
    assert batches[1].speaker_id == "SPEAKER_01"

    assert "[laughing]" in clean_text_for_drama3("Wait <laugh> really?", delivery_style="warm")
    assert clean_text_for_drama3("Hello", delivery_style="calm").startswith("[calm]")
    assert clean_text_for_drama3("<chuckle> Hello", delivery_style="warm") == "[warm] [chuckle] Hello"
    assert clean_text_for_drama3("Eres una estrella. <chuckle>", delivery_style="warm") == "[warm] Eres una estrella. [chuckle]"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Hello.", "Then left."),
        ("你好。", "我们开始吧。"),
        ("「準備はいい？」", "始めましょう。"),
        ("क्या हाल है।", "चलो।"),
        ("كيف حالك؟", "هيا بنا."),
        ("« Bonjour !\u00a0»", "On y va."),
        ("„Sie rief: ‚Hallo!‘“", "Dann ging er."),
        ("»Hallo.«", "Dann ging er."),
        ("Bueno… <sigh>", "vamos."),
    ],
)
def test_finished_sentences_join_without_added_pause_and_split_at_real_gaps(first: str, second: str) -> None:
    def spoken(gap_s: float) -> list[str]:
        return [
            b.text
            for b in coalesce_tts_batches([
                SpeechSegment(index=0, start=0.0, end=2.0, text=first),
                SpeechSegment(index=1, start=2.0 + gap_s, end=4.0 + gap_s, text=second),
            ])
        ]

    assert spoken(0.3) == [f"{first} {second}"]
    assert spoken(0.4) == spoken(0.9) == [first, second]


def test_trim_silence_atempo_bounds_and_anchor_pause_compression(tmp_path: Path) -> None:
    from libredub.config import AUDIO_ATEMPO_MIN

    raw = _write_tone_wav(tmp_path / "raw.wav", lead_sil_s=0.4, tone_s=1.0, tail_sil_s=0.6)
    trimmed = trim_tts_silence(raw, tmp_path / "trimmed.wav")
    dur = wav_duration(trimmed)
    assert 1.0 <= dur <= 1.10

    assert compute_bounded_atempo(2.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18, deadband=0.02) == 1.0
    assert compute_bounded_atempo(1.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18, deadband=0.02) == 1.0
    assert compute_bounded_atempo(3.0, 2.0, min_ratio=AUDIO_ATEMPO_MIN, max_ratio=1.18, deadband=0.02) == 1.18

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
    assert _compress_internal_pauses_wav(gapped) is True
    assert abs(wav_duration(gapped) - 1.345) < 0.05  # both phrases and a 160 ms pause, minus the 15 ms crossfade


@pytest.mark.parametrize(
    ("pause_s", "tail_s", "kept_s"),
    [
        (1.6, 1.5, 4.1),  # a dramatic pause followed by the rest of the line
        (2.9, 2.0, 5.9),
        (1.6, 0.1, 1.0),  # a click after dead air
        (8.0, 0.1, 1.0),
        (3.5, 2.0, 1.0),  # a hallucinated phrase after a runaway void
    ],
)
def test_trim_keeps_speech_after_a_pause_but_cuts_runaway_tails(
    tmp_path: Path, pause_s: float, tail_s: float, kept_s: float
) -> None:
    take = _append_tone(_write_tone_wav(tmp_path / "take.wav", tone_s=1.0, tail_sil_s=pause_s), tail_s)
    trimmed = trim_tts_silence(take, tmp_path / "trimmed.wav")
    assert abs(wav_duration(trimmed) - kept_s) < 0.1


@pytest.mark.parametrize(("cap_s", "fitted_s"), [(9.98, 9.98), (12.0, 10.15)])
def test_take_just_over_its_cap_is_sped_up_instead_of_losing_its_last_syllable(
    tmp_path: Path, cap_s: float, fitted_s: float
) -> None:
    take = _append_tone(_write_tone_wav(tmp_path / "take.wav", tone_s=9.8, tail_sil_s=0.25), 0.1)
    out = fit_segment_to_window(
        take, tmp_path / "fit.wav", target_duration_s=10.0, min_atempo=1.0, max_atempo=1.18, max_duration_s=cap_s
    )
    assert abs(wav_duration(out) - fitted_s) < 0.05
    assert max(_pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(out))[-2:]) > -20.0


def test_assemble_timeline_and_mix_with_10hz_envelope(tmp_path: Path) -> None:
    from libredub.stage3_voice.mix import _measure_integrated_lufs

    c0 = _write_tone_wav(tmp_path / "c0.wav", sr=44100, ch=2, tone_s=1.0, amp=0.25)
    bg = _write_tone_wav(tmp_path / "bg.wav", sr=44100, ch=2, tone_s=3.0, amp=0.05)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.5, audio_path=c0, speaker_id="SPEAKER_00")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        source_vocal_rms_10hz_db=[-18.0] * 30,
    )
    dry_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(dry))
    out_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(out))
    # The voice sounds only in its slot (bin 15 holds the limiter's look-ahead tail), the background throughout
    assert min(dry_bins[5:15]) > -60.0 > max(dry_bins[:5] + dry_bins[16:])
    assert min(out_bins[:5] + out_bins[16:29]) > -60.0
    assert abs(_measure_integrated_lufs(out) + 16.0) < 0.5
    assert abs(wav_duration(out) - 3.0) < 0.15


def test_assemble_timeline_and_mix_preserves_intelligibility_over_loud_bg(tmp_path: Path) -> None:
    """A softer secondary speaker over loud music must stay clearly above the local BG level."""
    from libredub.common.pcm import active_rms_db

    # Dubbed clip at ~-16 dB RMS; loud background music at ~-18 dB RMS (amp=0.18 -> ~-18 dB RMS)
    c0 = _write_tone_wav(tmp_path / "barley.wav", sr=44100, ch=2, tone_s=1.2, amp=0.22)
    bg = _write_tone_wav(tmp_path / "loud_bg.wav", sr=44100, ch=2, tone_s=3.0, amp=0.18)
    out = tmp_path / "master.wav"
    dry = tmp_path / "dry.wav"
    assemble_timeline_and_mix(
        [AlignedClip(index=0, start_s=0.5, end_s=1.7, audio_path=c0, speaker_id="SPEAKER_01")],
        total_duration_s=3.0,
        output_wav=out,
        dry_vocals_out=dry,
        bg_stem_wav=bg,
        normalize_loudness=False,
        # Original vocal was ~-19 dB (only ~1 dB below/near the -18 dB BG)
        source_vocal_rms_10hz_db=[-19.0] * 30,
    )
    dry_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(dry))
    bg_bins = _pcm16_stereo_10hz_rms_db(_read_pcm16_stereo(bg))
    dry_db = active_rms_db(dry_bins, 0.5, 1.7)
    bg_db = active_rms_db(bg_bins, 0.5, 1.7, floor_db=-55.0)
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
    assert opts["fish_drama3.perf_mode"] == "cuda_perf"


@pytest.mark.parametrize(
    ("windows", "skipped"),
    [
        ([[1.24, 1.47], [1.69, 2.26]], "ref_too_quiet"),  # 0.8 s in total
        ([[1.0, 1.7], [2.0, 2.14]], "ref_too_quiet"),
        ([[1.0, 1.7]], "ref_too_short_0.70s"),
    ],
)
def test_converter_accepts_every_reference_the_script_parser_accepts(
    tmp_path: Path, windows: list[list[float]], skipped: str
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("soundfile")
    from libredub.stage3_voice.gpu_openvoice import _OpenVoiceV2Converter

    silence = _write_tone_wav(tmp_path / "vocals.wav", sr=44100, tone_s=3.0, amp=0.0)
    converter = object.__new__(_OpenVoiceV2Converter)  # a silent source stops the conversion before the model is needed
    _clips, stats = converter.convert_speaker_clips(silence, {"S": windows}, {"S": []})
    assert stats["speakers_skipped"]["S"].startswith(skipped)


def test_bundled_native_anchors_catalog_and_zero_fallback() -> None:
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
    texts = [entry["text"] for genders in manifest.values() for entry in genders.values()]
    assert len(set(texts)) == len(texts), "the voice cache tells anchors apart by their text"

    res = build_native_anchors(
        ["SPEAKER_00", "SPEAKER_01"],
        speaker_casting={"SPEAKER_00": "Warm male baritone", "SPEAKER_01": "Bright female alto"},
        target_lang="es",
        accent="Spain (Castilian Madrid)",
    )
    assert res["SPEAKER_00"][0].name == "es-ES_m.flac"
    assert res["SPEAKER_01"][0].name == "es-ES_f.flac"

    with pytest.raises(ValueError, match="No bundled native anchor"):
        build_native_anchors(
            ["SPEAKER_00"],
            speaker_casting={"SPEAKER_00": "Male"},
            target_lang="zz",
        )


@pytest.mark.parametrize("take_s", [1.0, 4.0])
def test_line_without_words_is_not_flagged(take_s: float) -> None:
    (batch,) = coalesce_tts_batches([SpeechSegment(index=0, start=0.0, end=2.0, text="<laugh>")])
    assert _flag_mismatched_takes([_Take(batch, Path("/tmp/x.wav"), take_s)], "es") == []


def test_vocal_tag_time_is_not_flagged_as_overlong() -> None:
    # A short line with a <chuckle> tag (2.83s vs 2.20s window) should NOT be over-flagged to tighten
    chuckle_batch = TTSBatch(
        index=5,
        start=10.0,
        end=12.2,
        speaker_id="SPEAKER_01",
        text="<chuckle> Te rindes muy fácil.",
        delivery_style="teasing",
        energy_offset_db=0.0,
        segments=(SpeechSegment(index=5, start=10.0, end=12.2, text="You give up easily", translated_text="Te rindes muy fácil."),),
    )
    flagged = _flag_mismatched_takes([_Take(chuckle_batch, Path("/tmp/x.wav"), 2.83)], "es")
    assert flagged == []


@pytest.mark.parametrize(
    ("text", "take_s", "direction", "rate", "current", "target"),
    [
        ("Buenos días, vengo por el paquete.", 1.4, "expand", 6.9, 11.0, 16),
        ("Buenos días, vengo por el paquete.", 2.8, "tighten", 3.93, 11.0, 7),  # a slow speaker's only line
        ("<laugh> Buenos días, vengo por el paquete.", 3.65, "tighten", 3.93, 11.0, 4),
        ("Buenos días.", 1.2, "expand", 2.5, 3.0, 5),  # a slow speaker
        ("Buenos días.", 2.6, "tighten", 1.15, 3.0, 2),
        ("<laugh> Hola amigos míos", 1.5, "expand", 6.9, 6.0, 10),
        ("<laugh> Hola amigos míos", 0.8, "expand", 6.9, 6.0, 15),  # a laugh shorter than its usual time
        ("Hola amigos míos", 0.2, "expand", 6.9, 6.0, 19),  # a take cut short
    ],
)
def test_timing_report_target_agrees_with_direction(
    text: str, take_s: float, direction: str, rate: float, current: float, target: int
) -> None:
    (batch,) = coalesce_tts_batches([SpeechSegment(index=0, start=0.0, end=2.0, text="source", translated_text=text)])
    (entry,) = _flag_mismatched_takes([_Take(batch, Path("/tmp/x.wav"), take_s)], "es")
    assert (entry["direction"], entry["voice_units_per_s"]) == (direction, rate)
    assert (entry["current_units"], entry["target_units"]) == (current, target)
