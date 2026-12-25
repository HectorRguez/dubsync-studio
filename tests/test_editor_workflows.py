"""Unit tests for editor workflows: WebVTT script plan/resume, ProRes 4444 alpha, NLE bundles, and 9:16 scaling."""

from __future__ import annotations

import json
import re
import resource
import subprocess
import wave
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from libredub.common.ffmpeg import normalize_video_to_25fps_bt709, run_ffmpeg, transcode_director_proxy
from libredub.common.nle_bundle import (
    AlphaOverlaySpan,
    VideoStreamInfo,
    build_fcp7_xml,
    export_nle_bundle,
    probe_video_stream_info,
)
from libredub.common.script_vtt import DubScriptPlan, parse_dub_script_vtt
from libredub.common.subtitles import build_subtitle_cues
from libredub.stage4_lipsync.gpu_composite import _build_straight_alpha_frame
from libredub.stage4_lipsync.gpu_tbdub import _encode_rgba_frames_prores4444
from libredub.stage4_lipsync.remux import remux_high_quality_audio
from libredub.types import AlignedClip, SpeechSegment


def _make_sine_wav(path: Path, dur_s: float = 1.0, sr: int = 44100) -> Path:
    n = int(sr * dur_s)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 12000).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


def _make_test_mp4(
    path: Path, *, w: int = 320, h: int = 180, fps: str = "24000/1001", dur_s: float = 1.2, sar: str = "1/1"
) -> Path:
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", f"testsrc=s={w}x{h}:r={fps}:d={dur_s},setsar={sar}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv444p", "-c:a", "aac", "-shortest",  # yuv420p cannot hold odd sizes
            str(path),
        ]
    )
    return path


def test_webvtt_script_parsing_and_human_edit_precedence(tmp_path: Path) -> None:
    raw_text = """WEBVTT

NOTE libredub: v1 | src=en | tgt=es | accent=Spain (Castilian Madrid)

NOTE speaker SPEAKER_00 | ref: 00:00.800-00:04.200, 00:11.500–00:16.900 | voice: Mid-30s male baritone | visual: Man left
NOTE speaker SPEAKER_01 | ref: 00:03.600-00:05.100 | voice: Late-20s female | visual: Woman right

NOTE source: We can't go back now!
style: urgent, shouting | energy: +1.5dB | vocal: <sigh> ¡No podemos volver atrás ahora!

1
00:00:01.200 --> 00:00:03.480
<v SPEAKER_00>¡No podemos volver atrás ahora!</v>

NOTE source: Then we finish it here.
style: calm

2
00:00:03.640 --> 00:00:05.120
<v SPEAKER_01>Entonces lo terminamos aquí.</v>
"""
    vtt = tmp_path / "dub_script.vtt"
    vtt.write_text(raw_text, encoding="utf-8")

    # Legacy single-line `NOTE source: ... | style: ...` remains backward-compatible
    legacy_vtt = tmp_path / "legacy.vtt"
    legacy_vtt.write_text(
        raw_text.replace(
            "NOTE source: We can't go back now!\nstyle: ",
            "NOTE source: We can't go back now! | style: ",
        ),
        encoding="utf-8",
    )
    parsed_legacy = parse_dub_script_vtt(legacy_vtt)
    assert parsed_legacy.segments[0].text == "We can't go back now!"
    assert parsed_legacy.segments[0].delivery_style == "urgent, shouting"

    parsed = parse_dub_script_vtt(vtt)
    assert parsed.source_lang == "en"
    assert parsed.target_lang == "es"
    assert parsed.accent == "Spain (Castilian Madrid)"
    assert parsed.speaker_casting["SPEAKER_00"] == "Mid-30s male baritone"
    assert parsed.speaker_visuals["SPEAKER_01"] == "Woman right"
    assert parsed.speaker_ref_windows["SPEAKER_00"] == [[0.8, 4.2], [11.5, 16.9]]
    assert [(s.start, s.end) for s in parsed.segments] == [(1.2, 3.48), (3.64, 5.12)]
    # Unedited cue preserves inline vocal tag from `NOTE vocal:`
    assert parsed.segments[0].translated_text == "<sigh> ¡No podemos volver atrás ahora!"
    assert parsed.segments[0].delivery_style == "urgent, shouting"
    assert parsed.segments[0].energy_offset_db == pytest.approx(1.5)

    # Editing ONLY the cue text (leaving old NOTE vocal untouched) overrides stale `NOTE vocal:`
    edited_vtt = tmp_path / "edited.vtt"
    edited_vtt.write_text(
        raw_text.replace(
            "<v SPEAKER_00>¡No podemos volver atrás ahora!</v>",
            "<v SPEAKER_00>No hay vuelta atrás.</v>",
        ),
        encoding="utf-8",
    )
    parsed_edited = parse_dub_script_vtt(edited_vtt)
    assert parsed_edited.segments[0].translated_text == "No hay vuelta atrás."

    # Captions from older versions lack the French spaces of `NOTE vocal:`, which is no human edit
    french_vtt = tmp_path / "french.vtt"
    french_vtt.write_text(
        "WEBVTT\n\nNOTE vocal: «\u00a0Vraiment ?\u00a0» <chuckle> Oui !\n\n"
        "00:00:01.000 --> 00:00:02.500\n<v SPEAKER_00>« Vraiment? » Oui!</v>\n",
        encoding="utf-8",
    )
    (french,) = parse_dub_script_vtt(french_vtt).segments
    assert french.translated_text == "«\u00a0Vraiment ?\u00a0» <chuckle> Oui !"

    # Plain stripped VTT (as re-exported by Resolve/Premiere without NOTE blocks) parses cleanly
    stripped = tmp_path / "stripped.vtt"
    stripped.write_text(
        "WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.500\n<v SPEAKER_00>Hola mundo.</v>\n",
        encoding="utf-8",
    )
    parsed_stripped = parse_dub_script_vtt(stripped)
    assert len(parsed_stripped.segments) == 1
    assert parsed_stripped.segments[0].speaker_id == "SPEAKER_00"
    assert parsed_stripped.segments[0].translated_text == "Hola mundo."


@pytest.mark.parametrize(
    ("line", "caption"),
    [
        ("Vraiment ? <chuckle> Oui !", "Vraiment ? Oui !"),
        ("Vraiment\u00a0? Oui\u202f!", "Vraiment\u00a0? Oui\u202f!"),
        ("Et maintenant tu recommences ? Moi, je suis fatigué", "Et maintenant tu recommences ?\nMoi, je suis fatigué"),
        ("Vraiment <chuckle>\u00a0? Oui\u202f<laugh> !", "Vraiment\u00a0? Oui\u202f!"),
        ("Hola <laugh>, amigo <sigh> <breath>.", "Hola, amigo."),
        ("Hola <laugh> , amigo <sigh> <breath> .", "Hola, amigo."),
        ("Vraiment <chuckle> ? <sigh> ...oui", "Vraiment ? ...oui"),
        ("¡<laugh> Hola!", "¡Hola!"),
        ("...y luego nos fuimos.", "...y luego nos fuimos."),
    ],
)
def test_caption_spacing_around_punctuation(line: str, caption: str) -> None:
    segment = SpeechSegment(index=0, start=0.0, end=2.0, text=line, speaker_id="B")
    (cue,) = build_subtitle_cues([segment], use_translated=False, include_speaker_labels=True)
    assert cue.text == f"[B] {caption}"


def test_captions_stay_in_time_order_when_placement_swaps_overlapping_speakers() -> None:
    segments = [
        SpeechSegment(index=0, start=0.0, end=2.0, text="Primera parte", speaker_id="A"),
        SpeechSegment(index=1, start=1.9, end=2.3, text="Sí", speaker_id="B"),
        SpeechSegment(index=2, start=2.1, end=4.0, text="segunda parte", speaker_id="A"),
    ]
    placements = {0: (0.02, 1.52), 1: (1.9, 2.3), 2: (1.595, 3.02)}
    cues = build_subtitle_cues(segments, use_translated=True, segment_placements=placements)
    assert [(c.start_s, c.end_s, c.text) for c in cues] == [
        (0.02, 1.52, "Primera parte"),
        (1.595, 1.9, "segunda parte"),
        (1.9, 2.3, "Sí"),
    ]


def test_captions_stay_in_time_order_when_a_long_one_is_split_beside_another_speaker() -> None:
    segments = [
        SpeechSegment(index=0, start=1.0, end=9.0, text="Una frase bastante larga " * 5, speaker_id="A"),
        SpeechSegment(index=1, start=1.0, end=3.0, text="¡Para ya, por favor!", speaker_id="B"),
    ]
    starts = [c.start_s for c in build_subtitle_cues(segments, use_translated=False)]
    assert len(starts) == 3 and starts == sorted(starts)


def _parse_script(tmp_path: Path, script: str) -> DubScriptPlan:
    vtt = tmp_path / "dub_script.vtt"
    vtt.write_text(script, encoding="utf-8")
    return parse_dub_script_vtt(vtt)


@pytest.mark.parametrize(
    "note",
    [
        "NOTE style=Teasing banter | energy=+0.5dB | source=You give up easily.",
        "NOTE source: You give up easily.\nstyle: Teasing banter | energy: +0.5dB",
    ],
    ids=["one_line", "two_lines"],
)
def test_note_inside_a_cue_is_metadata_not_dialogue(tmp_path: Path, note: str) -> None:
    script = f"WEBVTT\n\n00:00:02.000 --> 00:00:05.500\n{note}\n<v SPEAKER_01>Te rindes muy fácil. <chuckle>\n"
    plan = _parse_script(tmp_path, script + "NOTE speaker SPEAKER_01 | voice: Calm alto\n")
    assert plan.speaker_casting == {"SPEAKER_01": "Calm alto"}
    (seg,) = plan.segments
    assert (seg.speaker_id, seg.translated_text) == ("SPEAKER_01", "Te rindes muy fácil. <chuckle>")
    assert (seg.text, seg.delivery_style, seg.energy_offset_db) == ("You give up easily.", "Teasing banter", 0.5)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("", ""),
        (" | tgt", "\ntgt"),
        (" | ", "\n"),
        (" | ", " |\n  "),
        ("00:01.000-00:03.000, 00:05.000-00:07.000", "00:01,000-00:03,000, 00:05,000-00:07,000"),
        ("00:01.000-00:03.000, 00:05.000-00:07.000", "00:01,0-00:03,0,00:05,00-00:07,00"),
        ("00:01.000-00:03.000, 00:05.000-00:07.000", "1,000-3,000, 5,0-7,0"),
        ("00:01.000-00:03.000, 00:05.000-00:07.000", "00:01-00:03,00:05-00:07"),
        ("00:01.000-00:03.000, 00:05.000-00:07.000", "1-3,5-7"),
        ("00:03.000, ", "00:03.000,\n"),
        ("00:03.000, ", "00:03.000\n"),
        ("Bright female alto", "Bright\nfemale alto"),
        (" | voice", "\n30-40 years old\nvoice"),
        ("accent=Mexico City", "accent=Mexico City\nThe pace: 5-7"),
        ("ref: ", "ref="),
        ("NOTE speaker", "speaker"),
        ("NOTE speaker", "\nNOTE speaker"),
        ("Woman in red", "Woman in red\nvoice: gets hoarse"),
        ("Woman in red", "Woman in red\nSPEAKER_01 | ref: 00:11-00:13 | voice: Male baritone"),
    ],
)
def test_header_and_speaker_note_variants_are_read_whole(tmp_path: Path, old: str, new: str) -> None:
    notes = (
        "NOTE libredub: v1 | src=en | tgt=es | accent=Mexico City\n"
        "NOTE speaker S0 | ref: 00:01.000-00:03.000, 00:05.000-00:07.000 | voice: Bright female alto | visual: Woman in red\n"
        "NOTE Her\nvoice: gets hoarse\n"
    )
    plan = _parse_script(tmp_path, f"WEBVTT\n\n{notes.replace(old, new)}\n00:01.000 --> 00:02.000\n<v S0>Hola.</v>\n")
    assert (plan.source_lang, plan.target_lang, plan.accent) == ("en", "es", "Mexico City")
    assert plan.speaker_ref_windows == {"S0": [[1.0, 3.0], [5.0, 7.0]]}
    assert plan.speaker_casting == {"S0": "Bright female alto"}
    assert plan.speaker_visuals == {"S0": "Woman in red"}


_COMPACT_SCRIPT = """WEBVTT

NOTE libredub: v1 | source_lang=en | target_lang=fr | accent=France

NOTE speaker B0 | voice: Calm alto

NOTE source: One
style: calm

1
00:00:01.000 --> 00:00:02.000
<v A0>Un.</v>

NOTE source: Two
style: angry

2
00:00:03.000 --> 00:00:04.000
<v B0>Deux.</v>
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("", ""),
        ("angry\n\n2", "angry\n2"),
        ("angry\n\n2\n", "angry\n\n[B0] scene 2\n"),
        ("\n\n", "\n \t\n"),
        ("\n\n", "\n"),
        ("<v B0>", " \n<v B0>\n \n"),
        ("WEBVTT\n\n", "WEBVTT\n"),
        ("WEBVTT\n\n", "```vtt\nWEBVTT\nKind: captions\nTranslated by Ana\n"),
        ("00:00:03.000 --> 00:00:04.000", "00:00:03,000 --> 00:00:04,000"),
        ("00:00:03.000 --> 00:00:04.000", "00:00:03 --> 00:00:04"),
        ("00:00:04.000", "00:00:04.000 align:start position:10%"),
        ("NOTE source: Two", "NOTE old takes:\n<v B0>Two.</v>\n- 00:03.500 -> 00:04.100\n1:00 → 1:05 tightened\n\nNOTE source: Two"),
        ("<v B0>", "[B0] "),
    ],
    ids=[
        "as_documented", "note_touches_cue", "named_cue_id", "blank_line_with_spaces", "no_blank_lines",
        "line_of_spaces_inside_cue", "header_touches_webvtt", "header_in_code_fence", "srt_commas", "whole_seconds",
        "cue_settings", "comment_with_old_cues", "bracketed_speaker",
    ],
)
def test_script_layout_variants_parse_the_same(tmp_path: Path, old: str, new: str) -> None:
    plan = _parse_script(tmp_path, _COMPACT_SCRIPT.replace(old, new))
    assert (plan.source_lang, plan.target_lang, plan.accent) == ("en", "fr", "France")
    assert [(s.start, s.end, s.speaker_id, s.text, s.delivery_style, s.translated_text) for s in plan.segments] == [
        (1.0, 2.0, "A0", "One", "calm", "Un."),
        (3.0, 4.0, "B0", "Two", "angry", "Deux."),
    ]


def test_webvtt_character_escapes_are_decoded(tmp_path: Path) -> None:
    script = (
        "NOTE speaker Tom &amp; Ann | voice: Alto\n\nNOTE vocal: <sigh> Rock &amp; roll&nbsp;!\n\n"
        "00:01.000 --> 00:02.000\n<v Tom &amp; Ann>Rock &amp; roll&nbsp;!</v>\n"
    )
    plan = _parse_script(tmp_path, script)
    assert plan.speaker_casting == {"Tom & Ann": "Alto"}
    assert [(s.speaker_id, s.translated_text) for s in plan.segments] == [("Tom & Ann", "<sigh> Rock & roll\u00a0!")]


@pytest.mark.parametrize("gap", ["", " \n"], ids=["no_gap", "line_of_spaces"])
def test_note_between_two_touching_cues_belongs_to_the_next(tmp_path: Path, gap: str) -> None:
    script = f"00:01.000 --> 00:02.000\nUn.\n{gap}NOTE source: Two\nstyle: angry\n{gap}2\n00:03.000 --> 00:04.000\nDeux.\n"
    segments = _parse_script(tmp_path, script).segments
    assert [(s.translated_text, s.text, s.delivery_style) for s in segments] == [("Un.", "Un.", ""), ("Deux.", "Two", "angry")]


@pytest.mark.parametrize(
    ("note", "source", "style"),
    [
        ("NOTE source: I told him this:\nwe are leaving tonight\nstyle: calm", "I told him this:", "calm"),
        ("NOTE He mumbles here,\nso I guessed the last word.", "Un.", ""),
    ],
    ids=["wrapped_source", "two_line_comment"],
)
@pytest.mark.parametrize("gap", ["", "\n"], ids=["no_gap", "blank_line"])
def test_every_line_of_a_note_touching_the_dialogue_is_left_unspoken(
    tmp_path: Path, note: str, source: str, style: str, gap: str
) -> None:
    script = f"00:01.000 --> 00:02.000\n<v A0>Un.</v>\n{note}\n{gap}2\n00:03.000 --> 00:04.000\n<v A0>Deux.</v>\n"
    first, second = _parse_script(tmp_path, script).segments
    assert (first.translated_text, first.text, first.delivery_style) == ("Un.", source, style)
    assert second.translated_text == "Deux."


@pytest.mark.parametrize(
    ("old", "new", "quoted"),
    [
        ("00:00:03.000 -->", "00:00:03;000 -->", "00:00:03;000 --> 00:00:04.000"),
        ("00:00:03.000 -->", "[00:00:03.000 -->", "[00:00:03.000 --> 00:00:04.000"),
        ("--> 00:00:04.000\n<v B0>", "-> 00:00:04.000\n", r"00:00:03.000 -> 00:00:04.000\nDeux."),
        ("angry\n\n2\n00:00:03.000 -->", "angry\n2\n00:00:03.000 ->", "00:00:03.000 -> 00:00:04.000"),
        ("angry\n\n2\n00:00:03.000 --> 00:00:04.000", "angry", "<v B0>Deux."),
        ("\n\nNOTE source: Two\nstyle: angry\n\n2\n00:00:03.000 -->", "\n2\n[00:00:03.000 -->", "'[00:00:03.000 -->"),
        ("\n\nNOTE source: Two\nstyle: angry\n\n2\n00:00:03.000 -->", "\n2\n00:00:03.000 →", "'00:00:03.000 → 00:00:04.000"),
        ("Un.</v>", "Un.\n\nEncore.</v>", "Encore."),
        ("Un.</v>", "Un.</v>\n\n3... 2... 1...", "3... 2... 1..."),
        ("00:00:04.000\n", "00:00:04.000\n\n", "<v B0>Deux."),
        ("00:00:04.000\n", "00:00:04.000 ", "00:00:03.000 --> 00:00:04.000 <v B0>Deux."),
        ("00:00:04.000", "00:00:02.000", "00:00:03.000 --> 00:00:02.000"),
        ("Deux.</v>", "Deux.</v>\n<v A0>Trois.</v>", "<v A0>Trois."),
        ("\n\nNOTE source: Two\nstyle: angry\n\n2\n00:00:03.000 --> 00:00:04.000", "\nNOTE source: Two", "<v B0>Deux."),
        ("<v B0>", "- <v B0>", "at the start of the text"),
        ("<v B0>", "NOTE He mumbles here,\nso I guessed.\n<v SPEAKER_00>", "at the start of the text"),
        ("<v B0>", "[Laughs] ", "[Laughs] Deux."),
    ],
    ids=[
        "bad_timestamp", "bracketed_timing", "short_arrow_untagged", "short_arrow_touches_note", "no_timing_under_note",
        "bad_timing_touches_cue", "unicode_arrow_touches_cue", "second_paragraph", "countdown_without_timing", "blank_line_below_timing",
        "text_on_timing_line",
        "ends_before_start", "two_speakers", "no_timing_under_touching_note", "dash_before_speaker",
        "wrapped_note_above_dialogue", "bracketed_sound",
    ],
)
def test_script_cue_that_cannot_be_dubbed_as_written_is_reported(tmp_path: Path, old: str, new: str, quoted: str) -> None:
    with pytest.raises(ValueError, match=re.escape(quoted)):
        _parse_script(tmp_path, _COMPACT_SCRIPT.replace(old, new))


def test_bracketed_word_is_a_speaker_only_when_every_cue_has_a_label(tmp_path: Path) -> None:
    script = "00:01.000 --> 00:02.000\n[LEFT] Un.\n\n00:03.000 --> 00:04.000\n<v RIGHT>Deux.\n"
    segments = _parse_script(tmp_path, script).segments
    assert [(s.speaker_id, s.translated_text) for s in segments] == [("LEFT", "Un."), ("RIGHT", "Deux.")]
    with pytest.raises(ValueError, match=re.escape("[LEFT] Un.")):
        _parse_script(tmp_path, script.replace("<v RIGHT>", ""))


def test_straight_alpha_frame_and_prores4444_encode(tmp_path: Path) -> None:
    patch = np.full((64, 64, 3), 220, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 200

    rgba = _build_straight_alpha_frame((128, 160), patch, [40, 30, 104, 94], alpha=0.5, mask_u8=mask)
    assert rgba.shape == (128, 160, 4)
    # Outside mask: alpha is 0 and RGB is zeroed (pure transparent cutout, compact ProRes)
    assert int(rgba[5, 5, 3]) == 0
    assert tuple(int(v) for v in rgba[5, 5, :3]) == (0, 0, 0)
    # Inside masked region: RGB is un-multiplied patched (220), alpha is 200 * 0.5 = 100
    assert int(rgba[60, 70, 3]) == 100
    assert tuple(int(v) for v in rgba[60, 70, :3]) == (220, 220, 220)
    # Immediately outside feathered border (within 4 px DCT margin): un-multiplied RGB preserved, alpha=0
    assert int(rgba[44, 70, 3]) == 0
    assert tuple(int(v) for v in rgba[44, 70, :3]) == (220, 220, 220)

    mov = tmp_path / "shot_001_SPEAKER_00_alpha.mov"
    _encode_rgba_frames_prores4444([rgba] * 5, mov, target_fps_str="24000/1001")
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(mov), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 128, 160, 4)
    assert len(frames) == 5
    assert np.all(np.abs(frames[:, 60, 70, 3].astype(int) - 100) <= 3)

    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,color_space,color_primaries,color_transfer",
                "-of", "json", str(mov),
            ],
            text=True,
        )
    )["streams"][0]
    assert probe["codec_name"] == "prores"
    assert probe["pix_fmt"] in ("yuva444p10le", "yuva444p12le")
    assert probe["r_frame_rate"] == "24000/1001"
    assert probe["color_space"] == probe["color_primaries"] == probe["color_transfer"] == "bt709"


def test_export_nle_bundle_otio_fcp7_and_48k_24bit_stems(tmp_path: Path) -> None:
    src_mp4 = _make_test_mp4(tmp_path / "clip.mp4", w=320, h=180, fps="24000/1001", dur_s=2.0)
    # An earlier export of another cut under the same name must not survive in the bundle
    old_copy = tmp_path / "nle_bundle" / "media" / "source" / "clip.mp4"
    old_copy.parent.mkdir(parents=True)
    old_copy.write_bytes(b"previous cut")
    old_copy.chmod(0o444)
    bg_wav = _make_sine_wav(tmp_path / "bg.wav", dur_s=2.0)
    spk0_wav = _make_sine_wav(tmp_path / "spk0.wav", dur_s=2.0)
    line0_wav = _make_sine_wav(tmp_path / "line0.wav", dur_s=0.8)

    rgba = np.full((180, 320, 4), 128, dtype=np.uint8)
    alpha_mov = tmp_path / "nle_bundle" / "media" / "lipsync" / "shot_001_SPEAKER_00_alpha.mov"
    alpha_mov.parent.mkdir()  # the render stage writes the overlays straight into the bundle
    _encode_rgba_frames_prores4444([rgba] * 6, alpha_mov, target_fps_str="24000/1001")

    old_files = [
        tmp_path / "nle_bundle" / name
        for name in (
            "media/stems/dub_02_Removed.wav",
            "media/stems/clips/line_002_Removed.wav",
            "media/lipsync/shot_002_Removed_alpha.mov",
            "subtitles_es.srt",
        )
    ]
    for old in old_files:
        old.parent.mkdir(parents=True, exist_ok=True)
        old.touch()

    bundle = export_nle_bundle(
        tmp_path / "nle_bundle",
        source_video=src_mp4,
        target_lang="es",
        bg_stem_wav=bg_wav,
        speaker_dry_tracks={"SPEAKER_00": spk0_wav, "SPEAKER 00": spk0_wav},
        aligned_clips=[AlignedClip(index=0, start_s=0.25, end_s=1.05, audio_path=line0_wav, speaker_id="SPEAKER_00")],
        alpha_overlays=[
            AlphaOverlaySpan(start_s=start_s, end_s=start_s + 0.25, mov_path=alpha_mov) for start_s in (0.25, 0.4, 0.75)
        ],
        segments=[SpeechSegment(index=0, start=0.25, end=1.05, text="Hi", speaker_id="SPEAKER_00", translated_text="Hola")],
    )

    assert (bundle / "media" / "source" / "clip.mp4").read_bytes() == src_mp4.read_bytes()
    assert not any(old.exists() for old in old_files)

    otio = json.loads((bundle / "timeline.otio").read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    track_names = [t["name"] for t in otio["tracks"]["children"]]
    assert track_names == ["V1_Original", "V2_LipSync_Alpha", "V3_LipSync_Alpha", "A1_Music_SFX", "A2_SPEAKER_00"]
    # Frame counts at 24000/1001 fps: the dialogue line sits at 0.25-1.05 s and the overlays at 0.25, 0.4 and 0.75 s,
    # where the second one overlaps the first and needs its own track
    _v1, v2, v3, _a1, a2 = (
        [(ch["OTIO_SCHEMA"], ch["source_range"]["duration"]["value"]) for ch in t["children"]]
        for t in otio["tracks"]["children"]
    )
    assert v2 == [("Gap.1", 6), ("Clip.2", 6), ("Gap.1", 6), ("Clip.2", 6)]
    assert v3 == [("Gap.1", 10), ("Clip.2", 6)]
    assert a2 == [("Gap.1", 6), ("Clip.2", 19)]
    # Zero stray effects anywhere (prevents Resolve OTIO crash bug) and raw absolute paths (no file://)
    for t in otio["tracks"]["children"]:
        assert t["effects"] == []
        for ch in t["children"]:
            assert ch["effects"] == []
            if ch["OTIO_SCHEMA"] == "Clip.2":
                url = ch["media_references"]["DEFAULT_MEDIA"]["target_url"]
                assert not url.startswith("file://")
                assert Path(url).is_absolute() and Path(url).is_file()

    # Self-contained ASWF `.otioz` bundle: version.txt + content.otio + uncompressed flat media/
    otioz_path = bundle / "timeline.otioz"
    assert otioz_path.is_file()
    with zipfile.ZipFile(otioz_path, "r") as zf:
        assert zf.read("version.txt").decode("utf-8").strip() == "1.0.0"
        assert zf.getinfo("version.txt").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("content.otio").compress_type == zipfile.ZIP_STORED
        z_otio = json.loads(zf.read("content.otio").decode("utf-8"))
        names = set(zf.namelist())
        for t in z_otio["tracks"]["children"]:
            for ch in t["children"]:
                if ch["OTIO_SCHEMA"] == "Clip.2":
                    rel = ch["media_references"]["DEFAULT_MEDIA"]["target_url"]
                    assert rel.startswith("media/") and rel.count("/") == 1
                    assert rel in names
                    assert zf.getinfo(rel).compress_type == zipfile.ZIP_STORED

    xml_root = ET.fromstring((bundle / "timeline_fcp7.xml").read_text(encoding="utf-8"))
    assert xml_root.tag == "xmeml"
    assert xml_root.findtext(".//sequence/rate/timebase") == "24"
    assert xml_root.findtext(".//sequence/rate/ntsc") == "TRUE"
    pathurls = [el.text or "" for el in xml_root.findall(".//file/pathurl")]
    assert len(pathurls) == 6 and all(u.startswith("file://localhost/") for u in pathurls)

    video_tracks = [
        [(int(clip.findtext("start")), int(clip.findtext("end"))) for clip in track.findall("clipitem")]
        for track in xml_root.findall(".//video/track")
    ]
    assert video_tracks == [[(0, 48)], [(6, 12), (18, 24)], [(10, 16)]]

    stems = {p.name for p in (bundle / "media" / "stems").glob("*.wav")}
    assert stems == {"bg_music_sfx.wav", "dub_01_SPEAKER_00.wav", "dub_02_SPEAKER_00.wav"}

    bg_info = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_name,sample_rate,channels",
                "-of", "json", str(bundle / "media" / "stems" / "bg_music_sfx.wav"),
            ],
            text=True,
        )
    )["streams"][0]
    assert bg_info["codec_name"] == "pcm_s24le"
    assert int(bg_info["sample_rate"]) == 48000
    assert int(bg_info["channels"]) == 2


@pytest.mark.parametrize("fps", [(25, 1), (30000, 1001), (59, 2), (2300, 77)])
def test_fcp7_clips_sit_at_their_time_at_the_declared_rate(fps: tuple[int, int]) -> None:
    clip = AlignedClip(index=0, start_s=500.0, end_s=502.0, audio_path=Path("line.wav"), speaker_id="SPEAKER_00")
    xml = build_fcp7_xml(
        timeline_name="t",
        vinfo=VideoStreamInfo(240, 180, *fps, duration_s=600.0, pixel_aspect=4 / 3),
        source_rel_url="clip.mp4",
        bg_stem_rel_url=None,
        alpha_spans=[],
        speaker_clips={"SPEAKER_00": [(clip, "line.wav")]},
    )
    seq = ET.fromstring(xml).find("sequence")
    assert [el.text for el in seq.iter("width")] == ["320", "320"]
    rate = int(seq.findtext("rate/timebase")) * (1000 / 1001 if seq.findtext("rate/ntsc") == "TRUE" else 1)
    assert int(seq.findtext("duration")) / rate == pytest.approx(600.0, abs=0.02)
    assert int(seq.findtext("media/audio/track/clipitem/start")) / rate == pytest.approx(500.0, abs=0.02)


def test_probe_reports_a_rotated_phone_video_as_displayed(tmp_path: Path) -> None:
    stored = _make_test_mp4(tmp_path / "stored.mp4", w=240, h=180, dur_s=0.2, sar="4/3")
    phone = tmp_path / "phone.mp4"
    run_ffmpeg(["-display_rotation", "90", "-i", str(stored), "-c", "copy", str(phone)])
    info = probe_video_stream_info(phone)
    assert (info.width, info.height) == (180, 240)
    assert info.frame_size == (180, 320)


def test_probe_uses_the_stream_rate_when_there_is_no_average(tmp_path: Path) -> None:
    clip = tmp_path / "one_frame.ts"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc=s=64x64:r=30", "-frames:v", "1", "-c:v", "libx264", str(clip)])
    # FFmpeg reports the field rate here: twice the real rate, so every source frame still falls on a timeline frame
    assert probe_video_stream_info(clip).fps == 60


@pytest.mark.parametrize(
    ("source", "sar", "expected_proxy", "expected_normalized"),
    [
        ((360, 720), "1/1", (320, 640), (360, 720)),
        ((720, 360), "1/1", (640, 320), (720, 360)),
        ((161, 91), "1/1", (160, 90), (160, 90)),
        ((91, 161), "1/1", (90, 160), (90, 160)),
        ((240, 160), "8/9", (240, 180), (240, 180)),  # the pixel shapes of 4:3 and 16:9 NTSC DV
        ((240, 160), "32/27", (284, 160), (284, 160)),
    ],
)
def test_proxy_and_normalized_video_sizes(
    tmp_path: Path, source: tuple[int, int], sar: str, expected_proxy: tuple[int, int], expected_normalized: tuple[int, int]
) -> None:
    src = _make_test_mp4(tmp_path / "src.mp4", w=source[0], h=source[1], fps="30/1", dur_s=0.2, sar=sar)
    normalized = tmp_path / "normalized.mp4"
    normalize_video_to_25fps_bt709(src, normalized)
    proxy = transcode_director_proxy(src, tmp_path / "proxy.mp4")
    sizes = [(info.width, info.height) for info in map(probe_video_stream_info, (proxy, normalized))]
    assert sizes == [expected_proxy, expected_normalized]
    assert probe_video_stream_info(src).frame_size == expected_normalized


@pytest.mark.parametrize(("transfer", "signal"), [("bt709", 0.42), ("arib-std-b67", 0.38), ("smpte2084", 0.38)])
def test_reencoded_video_is_sdr_with_the_same_mid_grey(tmp_path: Path, transfer: str, signal: float) -> None:
    source = tmp_path / "source.mp4"
    grey = f"color=s=96x64:r=25:d=0.2,format=yuv420p10,geq=lum={64 + 876 * signal}:cb=512:cr=512"
    run_ffmpeg(["-f", "lavfi", "-i", f"{grey},setparams=color_trc={transfer}", "-c:v", "libx264", "-color_trc", transfer, str(source)])
    dub = _make_sine_wav(tmp_path / "dub.wav", dur_s=0.2)
    srt = tmp_path / "subtitles.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,200\nHola\n", encoding="utf-8")
    normalized = tmp_path / "normalized.mp4"
    normalize_video_to_25fps_bt709(source, normalized)
    proxy = transcode_director_proxy(source, tmp_path / "proxy.mp4")
    burned = remux_high_quality_audio(source, dub, tmp_path / "burned.mp4", subtitle_srt=srt, burn_subtitles=True)
    copied = remux_high_quality_audio(source, dub, tmp_path / "copied.mp4")

    def _transfer(video: Path) -> str:
        cmd = ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=color_transfer", "-of", "csv=p=0"]
        return subprocess.check_output([*cmd, video], text=True).strip()

    for video in (normalized, proxy, burned):
        assert _transfer(video) == "bt709"
        frame = subprocess.check_output(["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        assert frame[0] == pytest.approx(16 + 219 * 0.42, abs=2)
    assert _transfer(copied) == transfer


@pytest.mark.parametrize("burn_subtitles", [False, True])
def test_final_mp4_from_a_codec_mp4_cannot_hold(tmp_path: Path, burn_subtitles: bool) -> None:
    source = tmp_path / "screen.webm"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc=s=161x91:r=25:d=0.4,setsar=4/3", "-c:v", "libvpx", str(source)])
    srt = tmp_path / "o'brien [a,b]:c" / "subtitles.srt"
    srt.parent.mkdir()
    srt.write_text("1\n00:00:00,000 --> 00:00:00,400\nHola\n", encoding="utf-8")
    final = remux_high_quality_audio(
        source,
        _make_sine_wav(tmp_path / "dub.wav", dur_s=0.4),
        tmp_path / "final_dubbed.mp4",
        subtitle_srt=srt,
        burn_subtitles=burn_subtitles,
        subtitle_lang="es",
    )
    streams = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height", "-of", "csv=p=0", str(final)], text=True
    )
    assert streams.split() == ["h264,214,90", "aac", *([] if burn_subtitles else ["mov_text,N/A,N/A"])]


def test_video_that_starts_after_the_audio_keeps_its_time(tmp_path: Path) -> None:
    source = tmp_path / "recording.ts"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "sine=d=1", "-itsoffset", "0.6", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4",
            "-itsoffset", "0.6", "-f", "lavfi", "-i", "sine=d=0.4",  # the main audio track; the other one starts first
            "-map", "1", "-map", "2", "-map", "0", "-c:v", "libx264", "-c:a", "mp2", str(source),
        ]
    )
    normalized = tmp_path / "normalized.mp4"
    normalize_video_to_25fps_bt709(source, normalized)
    proxy = transcode_director_proxy(source, tmp_path / "proxy.mp4")
    final = remux_high_quality_audio(source, _make_sine_wav(tmp_path / "dub.wav"), tmp_path / "final_dubbed.mp4")
    for video in (normalized, proxy, final):
        frame_times = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pts_time", "-of", "csv=p=0", video],
            text=True,
        ).split()
        assert float(frame_times[-1].strip(",")) == pytest.approx(0.96, abs=0.03)


def test_final_mp4_is_not_recompressed_when_the_disk_is_full(tmp_path: Path) -> None:
    source = tmp_path / "lipsynced.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx264", "-qp", "1", "-g", "1", str(source)])
    dub = _make_sine_wav(tmp_path / "dub.wav", dur_s=0.4)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (source.stat().st_size * 3 // 4, limits[1]))  # stands in for the disk
    try:
        with pytest.raises(RuntimeError, match="FFmpeg failed"):
            remux_high_quality_audio(source, dub, tmp_path / "final_dubbed.mp4")
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
