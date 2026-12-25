"""Unit tests for editor workflows: WebVTT script plan/resume, ProRes 4444 alpha, NLE bundles, and 9:16 scaling."""

from __future__ import annotations

import json
import subprocess
import wave
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from libredub.common.ffmpeg import run_ffmpeg, transcode_director_proxy
from libredub.common.nle_bundle import (
    AlphaOverlaySpan,
    export_nle_bundle,
    probe_video_stream_info,
)
from libredub.common.script_vtt import parse_dub_script_vtt, write_dub_script_vtt
from libredub.stage4_lipsync.gpu_composite import _build_straight_alpha_frame
from libredub.stage4_lipsync.gpu_tbdub import _encode_rgba_frames_prores4444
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


def _make_test_mp4(path: Path, *, w: int = 320, h: int = 180, fps: str = "24000/1001", dur_s: float = 1.2) -> Path:
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", f"color=c=#334466:s={w}x{h}:r={fps}:d={dur_s}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(path),
        ]
    )
    return path


def test_webvtt_script_roundtrip_and_human_edit_precedence(tmp_path: Path) -> None:
    segs = [
        SpeechSegment(
            index=0,
            start=1.2,
            end=3.48,
            text="We can't go back now!",
            speaker_id="SPEAKER_00",
            speaker_slot="left",
            translated_text="<sigh> ¡No podemos volver atrás ahora!",
            delivery_style="urgent, shouting",
            energy_offset_db=1.5,
        ),
        SpeechSegment(
            index=1,
            start=3.64,
            end=5.12,
            text="Then we finish it here.",
            speaker_id="SPEAKER_01",
            speaker_slot="auto",
            translated_text="Entonces lo terminamos aquí.",
            delivery_style="calm",
            energy_offset_db=0.0,
        ),
    ]
    vtt = tmp_path / "dub_script.vtt"
    write_dub_script_vtt(
        vtt,
        segs,
        source_lang="en",
        target_lang="es",
        accent="Spain (Castilian Madrid)",
        speaker_casting={"SPEAKER_00": "Mid-30s male baritone", "SPEAKER_01": "Late-20s female"},
        speaker_visuals={"SPEAKER_00": "Man left", "SPEAKER_01": "Woman right"},
        speaker_ref_windows={"SPEAKER_00": [[0.8, 4.2], [11.5, 16.9]], "SPEAKER_01": [[3.6, 5.1]]},
    )

    raw_text = vtt.read_text(encoding="utf-8")
    # Cue body itself stays free of `<sigh>` so NLE subtitle tracks stay clean,
    # and `NOTE source:` sits cleanly on its own line above `style:` for easy bilingual QC.
    assert "<v SPEAKER_00>¡No podemos volver atrás ahora!</v>" in raw_text
    assert "NOTE speaker SPEAKER_00 | ref: 00:00.800-00:04.200, 00:11.500-00:16.900" in raw_text
    assert "NOTE source: We can't go back now!\nstyle: urgent, shouting | energy: +1.5dB | slot: left" in raw_text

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
    assert parsed.segments[0].speaker_slot == "left"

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

    # Alternate/legacy header keys and cue-embedded `NOTE style=...` lines parse cleanly without
    # collapsing speakers or feeding NOTE text into dialogue
    alt_vtt = tmp_path / "alt.vtt"
    alt_vtt.write_text(
        "WEBVTT\n\n"
        "NOTE libredub: source_lang=en | target_lang=es | accent=Spain (Castilian Madrid)\n"
        "NOTE libredub: speaker_casting SPEAKER_01=Bright female, 30s\n"
        "NOTE libredub: speaker_visuals SPEAKER_01=Woman in sunglasses\n"
        "NOTE libredub: speaker_ref_windows SPEAKER_01=2.00-5.50\n\n"
        "00:00:02.000 --> 00:00:05.500\n"
        "NOTE style=Teasing banter | energy=+0.5dB | src=You give up easily.\n"
        "<v SPEAKER_01>Te rindes muy fácil. <chuckle>\n",
        encoding="utf-8",
    )
    parsed_alt = parse_dub_script_vtt(alt_vtt)
    assert parsed_alt.source_lang == "en"
    assert parsed_alt.target_lang == "es"
    assert parsed_alt.speaker_casting["SPEAKER_01"] == "Bright female, 30s"
    assert parsed_alt.speaker_visuals["SPEAKER_01"] == "Woman in sunglasses"
    assert parsed_alt.speaker_ref_windows["SPEAKER_01"] == [[2.0, 5.5]]
    assert len(parsed_alt.segments) == 1
    assert parsed_alt.segments[0].speaker_id == "SPEAKER_01"
    assert parsed_alt.segments[0].translated_text == "Te rindes muy fácil. <chuckle>"
    assert parsed_alt.segments[0].delivery_style == "Teasing banter"
    assert parsed_alt.segments[0].text == "You give up easily."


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
    bg_wav = _make_sine_wav(tmp_path / "bg.wav", dur_s=2.0)
    spk0_wav = _make_sine_wav(tmp_path / "spk0.wav", dur_s=2.0)
    line0_wav = _make_sine_wav(tmp_path / "line0.wav", dur_s=0.8)

    rgba = np.full((180, 320, 4), 128, dtype=np.uint8)
    alpha_mov = tmp_path / "shot_001_SPEAKER_00_alpha.mov"
    _encode_rgba_frames_prores4444([rgba] * 6, alpha_mov, target_fps_str="24000/1001")

    bundle = export_nle_bundle(
        tmp_path / "nle_bundle",
        source_video=src_mp4,
        target_lang="es",
        bg_stem_wav=bg_wav,
        speaker_dry_tracks={"SPEAKER_00": spk0_wav},
        aligned_clips=[AlignedClip(index=0, start_s=0.25, end_s=1.05, audio_path=line0_wav, speaker_id="SPEAKER_00")],
        alpha_overlays=[
            AlphaOverlaySpan(start_s=0.25, end_s=0.5, mov_path=alpha_mov)
        ],
        segments=[SpeechSegment(index=0, start=0.25, end=1.05, text="Hi", speaker_id="SPEAKER_00", translated_text="Hola")],
    )

    otio = json.loads((bundle / "timeline.otio").read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    track_names = [t["name"] for t in otio["tracks"]["children"]]
    assert track_names == ["V1_Original", "V2_LipSync_Alpha", "A1_Music_SFX", "A2_SPEAKER_00"]
    # Frame counts at 24000/1001 fps: the overlay sits at 0.25-0.5 s and the dialogue line at 0.25-1.05 s
    _v1, v2, _a1, a2 = (
        [(ch["OTIO_SCHEMA"], ch["source_range"]["duration"]["value"]) for ch in t["children"]]
        for t in otio["tracks"]["children"]
    )
    assert v2 == [("Gap.1", 6), ("Clip.2", 6)]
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
    assert len(pathurls) == 4 and all(u.startswith("file://localhost/") for u in pathurls)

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


def test_vertical_9x16_longest_edge_proxy_scaling(tmp_path: Path) -> None:
    vert_src = _make_test_mp4(tmp_path / "vert.mp4", w=720, h=1280, fps="30/1", dur_s=0.4)
    proxy = transcode_director_proxy(vert_src, tmp_path / "vert_proxy.mp4")
    info = probe_video_stream_info(proxy)
    assert info.height == 640
    assert info.width == 360
