"""Unit tests for editor workflows: WebVTT script plan/resume, ProRes 4444 alpha, NLE bundles, and 9:16 scaling."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from dubsync.common.ffmpeg import run_ffmpeg
from dubsync.common.nle_bundle import (
    AlphaOverlaySpan,
    export_nle_bundle,
    probe_video_stream_info,
)
from dubsync.common.script_vtt import parse_dub_script_vtt, write_dub_script_vtt
from dubsync.config import Settings
from dubsync.pipeline import run_dubbing_pipeline
from dubsync.stage2_direct.proxies import _longest_edge_scale_filter, transcode_director_proxy
from dubsync.stage5_lipsync.gpu_composite import _build_straight_alpha_frame
from dubsync.stage5_lipsync.gpu_tbdub import _encode_rgba_frames_prores4444
from dubsync.types import AlignedClip, DubOptions, SpeechSegment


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
    assert len(parsed.segments) == 2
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


def test_straight_alpha_frame_and_prores4444_encode(tmp_path: Path) -> None:
    src = np.full((128, 160, 3), 180, dtype=np.uint8)
    patch = np.full((64, 64, 3), 220, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 200

    rgba = _build_straight_alpha_frame(src, patch, [40, 30, 104, 94], alpha=0.5, mask_u8=mask)
    assert rgba.shape == (128, 160, 4)
    # Outside bbox: alpha is 0, RGB stays un-multiplied source (180), NOT black (0)
    assert int(rgba[5, 5, 3]) == 0
    assert tuple(int(v) for v in rgba[5, 5, :3]) == (180, 180, 180)
    # Inside masked region: RGB is patched (220), alpha is 200 * 0.5 = 100
    assert int(rgba[60, 70, 3]) == 100
    assert tuple(int(v) for v in rgba[60, 70, :3]) == (220, 220, 220)

    mov = tmp_path / "shot_001_SPEAKER_00_alpha.mov"
    _encode_rgba_frames_prores4444([rgba] * 5, mov, src_fps=25, target_fps_str="24000/1001")
    assert mov.exists() and mov.stat().st_size > 1000

    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,color_space",
                "-of", "json", str(mov),
            ],
            text=True,
        )
    )["streams"][0]
    assert probe["codec_name"] == "prores"
    assert probe["pix_fmt"] in ("yuva444p10le", "yuva444p12le")
    assert probe["r_frame_rate"] == "24000/1001"
    assert probe["color_space"] == "bt709"


def test_export_nle_bundle_otio_fcp7_and_48k_24bit_stems(tmp_path: Path) -> None:
    src_mp4 = _make_test_mp4(tmp_path / "clip.mp4", w=320, h=180, fps="24000/1001", dur_s=2.0)
    bg_wav = _make_sine_wav(tmp_path / "bg.wav", dur_s=2.0)
    spk0_wav = _make_sine_wav(tmp_path / "spk0.wav", dur_s=2.0)
    line0_wav = _make_sine_wav(tmp_path / "line0.wav", dur_s=0.8)

    rgba = np.full((180, 320, 4), 128, dtype=np.uint8)
    alpha_mov = tmp_path / "shot_001_SPEAKER_00_alpha.mov"
    _encode_rgba_frames_prores4444([rgba] * 6, alpha_mov, src_fps=25, target_fps_str="24000/1001")

    bundle = export_nle_bundle(
        tmp_path / "nle_bundle",
        source_video=src_mp4,
        target_lang="es",
        bg_stem_wav=bg_wav,
        speaker_dry_tracks={"SPEAKER_00": spk0_wav},
        aligned_clips=[AlignedClip(index=0, start_s=0.25, end_s=1.05, audio_path=line0_wav, speaker_id="SPEAKER_00")],
        alpha_overlays=[
            AlphaOverlaySpan(span_index=0, speaker_id="SPEAKER_00", start_s=0.25, end_s=0.5, mov_path=alpha_mov)
        ],
        segments=[SpeechSegment(index=0, start=0.25, end=1.05, text="Hi", speaker_id="SPEAKER_00", translated_text="Hola")],
    )

    otio = json.loads((bundle / "timeline.otio").read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    track_names = [t["name"] for t in otio["tracks"]["children"]]
    assert track_names == ["V1_Original", "V2_LipSync_Alpha", "A1_Music_SFX", "A2_SPEAKER_00"]
    # Zero stray effects anywhere (prevents Resolve OTIO crash bug)
    for t in otio["tracks"]["children"]:
        assert t["effects"] == []

    xml_root = ET.fromstring((bundle / "timeline_fcp7.xml").read_text(encoding="utf-8"))
    assert xml_root.tag == "xmeml"
    assert xml_root.findtext(".//sequence/rate/timebase") == "24"
    assert xml_root.findtext(".//sequence/rate/ntsc") == "TRUE"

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
    assert "if(gte(iw,ih)" in _longest_edge_scale_filter(640)
    vert_src = _make_test_mp4(tmp_path / "vert.mp4", w=720, h=1280, fps="30/1", dur_s=0.4)
    proxy = transcode_director_proxy(vert_src, tmp_path / "vert_proxy.mp4")
    info = probe_video_stream_info(proxy)
    assert info.height == 640
    assert info.width == 360


def test_pipeline_plan_only_then_script_resume_uses_vtt_refs_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dubsync.pipeline as pipe_mod
    from dubsync.stage2_direct.director import DirectorResult
    from dubsync.stage3_voice.synthesize import VoiceResult

    src_mp4 = _make_test_mp4(tmp_path / "clip.mp4", w=320, h=180, fps="25/1", dur_s=1.2)
    bg_wav_src = _make_sine_wav(tmp_path / "raw_bg.wav", dur_s=1.2)
    flac_bytes = tmp_path / "raw_bg.flac"
    run_ffmpeg(["-i", str(bg_wav_src), "-c:a", "flac", str(flac_bytes)])
    bg_flac_bytes = flac_bytes.read_bytes()

    captured_refs: list[dict] = []
    drama3_calls: list[int] = []
    director_calls = [0]

    class _StubGPU:
        backend_name = "stub_gpu"

        def reset_timeline(self) -> None: ...
        def get_timeline(self) -> list[dict]: return []
        def cleanup(self, job_id: str) -> bool: return True

        def prepare(self, video_bytes: bytes, *, stage_job_id: str):
            return bg_flac_bytes, {"usd": 0.001}, {"total_frames": 30, "shots": [], "cut_indices": [0]}

        def convert_voices(self, ref_windows, clips_by_spk, **kwargs):
            captured_refs.append(dict(ref_windows))
            return {k: wav_b for pairs in clips_by_spk.values() for k, wav_b in pairs}, {"usd": 0.0}

        def synthesize_drama3(self, refs, jobs):
            drama3_calls.append(len(jobs))
            sample_wav = bg_wav_src.read_bytes()
            return {j["key"]: sample_wav for j in jobs}, {"usd": 0.0}

        def render(self, render_jobs, audio_map, **kwargs):
            return b"", {"spans_rendered": 0, "num_clips": 0, "actual_run_usd": 0.0, "alpha_overlays": []}

    def _fake_director(*args, **kwargs):
        director_calls[0] += 1
        return DirectorResult(
            segments=[
                SpeechSegment(
                    index=0,
                    start=0.1,
                    end=0.9,
                    text="Hello world",
                    speaker_id="SPEAKER_00",
                    translated_text="Hola mundo",
                    delivery_style="warm",
                )
            ],
            speaker_casting={"SPEAKER_00": "Warm male"},
            speaker_visuals={"SPEAKER_00": "Man center"},
            estimated_cost_usd=0.01,
        )

    def _fake_voice_synth(segments, bg_wav, work_dir, *, hybrid_anchor_builder, hybrid_batch_synthesizer, **kwargs):
        anc_wav = _make_sine_wav(work_dir / "anc.wav", dur_s=0.5)
        anchors, _ = hybrid_anchor_builder({"SPEAKER_00": (anc_wav, "Hola")}, segments)
        from dubsync.stage3_voice.batching import TTSBatch

        batches = [
            TTSBatch(
                index=0,
                speaker_id=segments[0].speaker_id,
                speaker_slot="auto",
                start=segments[0].start,
                end=segments[0].end,
                text=segments[0].translated_text or "",
                delivery_style=segments[0].delivery_style,
                energy_offset_db=0.0,
                segments=list(segments),
            )
        ]
        paths, _ = hybrid_batch_synthesizer(anchors, batches, "pass1")
        dub_wav = _make_sine_wav(work_dir / "dubbed_audio.wav", dur_s=1.2)
        dry_wav = _make_sine_wav(work_dir / "dubbed_vocals_dry.wav", dur_s=1.2)
        return VoiceResult(
            dubbed_audio_wav=dub_wav,
            dubbed_vocals_dry_wav=dry_wav,
            speaker_dry_tracks={"SPEAKER_00": dry_wav},
            speaker_dry_tracks_by_id={"SPEAKER_00": dry_wav},
            aligned_clips=[AlignedClip(index=0, start_s=0.1, end_s=0.9, audio_path=paths[0], speaker_id="SPEAKER_00")],
            segment_placements={0: (0.1, 0.9)},
            updated_segment_texts={},
            estimated_cost_usd=0.0,
            voice_cloning_stats={"usd": 0.0},
        )

    monkeypatch.setattr(pipe_mod, "run_hydrogen_director", _fake_director)
    monkeypatch.setattr(pipe_mod, "run_voice_synthesis", _fake_voice_synth)
    monkeypatch.setattr(pipe_mod, "precreate_vertex_voices", lambda *a, **k: ({}, 0.0))

    settings = Settings()
    work = tmp_path / "run_out"

    # Pass 1: --plan-only
    res1 = run_dubbing_pipeline(
        src_mp4, work, DubOptions(plan_only=True), settings, gpu_client=_StubGPU(), log_cb=lambda _: None
    )
    assert director_calls[0] == 1
    assert res1.script_vtt is not None and res1.script_vtt.exists()
    assert res1.final_dubbed_mp4 is None
    assert drama3_calls == []

    # Shift cue timestamps in VTT while keeping header `ref: 00:00.100-00:00.900` intact
    vtt_txt = res1.script_vtt.read_text(encoding="utf-8")
    edited_vtt = work / "dub_script_edited.vtt"
    edited_vtt.write_text(
        vtt_txt.replace("00:00:00.100 --> 00:00:00.900", "00:00:00.300 --> 00:00:1.100"),
        encoding="utf-8",
    )

    # Pass 2: --script + --nle-bundle (skips Stage 2, uses VTT header ref window `[0.1, 0.9]`, populates cache)
    res2 = run_dubbing_pipeline(
        src_mp4,
        work,
        DubOptions(script_vtt=edited_vtt, nle_bundle=True),
        settings,
        gpu_client=_StubGPU(),
        log_cb=lambda _: None,
    )
    assert director_calls[0] == 1  # Stage 2 skipped!
    # Preserves original VTT header ref window ([0.15, 0.85] after 50ms edge trim), NOT shifted [0.3, 1.1]!
    assert captured_refs[-1]["SPEAKER_00"] == [[0.15, 0.85]]
    assert drama3_calls == [1]
    assert res2.nle_bundle_dir is not None and (res2.nle_bundle_dir / "timeline.otio").exists()

    # Pass 3: Re-run same script -> 100% cache hit, zero new Drama 3 calls!
    run_dubbing_pipeline(
        src_mp4,
        work,
        DubOptions(script_vtt=edited_vtt, nle_bundle=False),
        settings,
        gpu_client=_StubGPU(),
        log_cb=lambda _: None,
    )
    assert drama3_calls == [1]
