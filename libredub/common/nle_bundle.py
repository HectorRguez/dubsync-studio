"""NLE delivery bundle exporter for DaVinci Resolve (Free & Studio) and Adobe Premiere Pro.

Outputs an editor-ready folder alongside the standard dubbed MP4:
  - `media/source/<source_video>`                  (V1 original untouched master)
  - `media/lipsync/shot_NNN_<SPEAKER>_alpha.mov`   (V2 trimmed ProRes 4444 straight-alpha mouth patches)
  - `media/stems/bg_music_sfx.wav`                 (A1 48 kHz 24-bit PCM background stem)
  - `media/stems/dub_<SPEAKER>.wav`                (per-speaker continuous 48 kHz 24-bit dry stems)
  - `media/stems/clips/line_NNN_<SPEAKER>.wav`     (A2+ individual timed 48 kHz 24-bit line clips)
  - `subtitles_<tgt>.vtt` & `.srt`                 (clean target captions)
  - `timeline.otioz`                               (Self-contained OTIOZ bundle — 1-click Resolve import, zero relink prompts)
  - `timeline.otio`                                (OpenTimelineIO — native Resolve Free/Studio & Premiere 26+)
  - `timeline_fcp7.xml`                            (FCP7 xmeml v5 — native Resolve & Premiere 24/25+)
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import urllib.parse
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree as ET

from libredub.common.ffmpeg import run_ffmpeg
from libredub.types import AlignedClip, SpeechSegment


@dataclass(frozen=True)
class VideoStreamInfo:
    width: int
    height: int
    fps_num: int
    fps_den: int
    duration_s: float

    @property
    def fps(self) -> float:
        return float(self.fps_num) / float(max(1, self.fps_den))

    @property
    def is_ntsc(self) -> bool:
        return self.fps_den == 1001

    @property
    def fcp7_timebase(self) -> int:
        return int(round(self.fps))


@dataclass(frozen=True)
class AlphaOverlaySpan:
    span_index: int
    speaker_id: str
    start_s: float
    end_s: float
    mov_path: Path


def probe_video_stream_info(video_path: Path, *, ffprobe_bin: str = "ffprobe") -> VideoStreamInfo:
    """Probe native width, height, exact rational frame rate, and duration via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    st = streams[0] if streams else {}
    w = int(st.get("width") or 1920)
    h = int(st.get("height") or 1080)

    fps_raw = str(st.get("avg_frame_rate") or st.get("r_frame_rate") or "25/1")
    if "/" in fps_raw:
        n_s, d_s = fps_raw.split("/", 1)
        num, den = int(n_s or 25), int(d_s or 1)
    else:
        frac = Fraction(float(fps_raw or 25.0)).limit_denominator(1001)
        num, den = frac.numerator, frac.denominator
    if num <= 0 or den <= 0 or (num / den) > 240.0:
        num, den = 25, 1

    dur_raw = data.get("format", {}).get("duration") or st.get("duration") or 0.0
    return VideoStreamInfo(width=w, height=h, fps_num=num, fps_den=den, duration_s=max(0.0, float(dur_raw)))


def convert_wav_48k_24bit(src_wav: Path, dst_wav: Path, *, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Transcode any WAV into broadcast/NLE-standard 48 kHz 24-bit PCM stereo WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        ["-i", str(src_wav), "-vn", "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2", str(dst_wav)],
        ffmpeg_bin=ffmpeg_bin,
    )
    return dst_wav


def _rt(value_frames: int, rate: float) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": round(float(rate), 6), "value": float(value_frames)}


def _tr(start_frames: int, dur_frames: int, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _rt(start_frames, rate),
        "duration": _rt(max(1, dur_frames), rate),
    }


def _otio_gap(dur_frames: int, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Gap.1",
        "metadata": {},
        "name": "",
        "source_range": _tr(0, dur_frames, rate),
        "effects": [],
        "markers": [],
        "enabled": True,
        "color": None,
    }


def _otio_clip(
    name: str,
    rel_url: str,
    dur_frames: int,
    rate: float,
    *,
    available_frames: int | None = None,
    src_start_frames: int = 0,
) -> dict[str, Any]:
    avail = max(dur_frames, int(available_frames or dur_frames))
    return {
        "OTIO_SCHEMA": "Clip.2",
        "metadata": {},
        "name": name,
        "source_range": _tr(src_start_frames, dur_frames, rate),
        "effects": [],
        "markers": [],
        "enabled": True,
        "color": None,
        "media_references": {
            "DEFAULT_MEDIA": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "metadata": {},
                "name": name,
                "available_range": _tr(0, avail, rate),
                "available_image_bounds": None,
                "target_url": rel_url,
            }
        },
        "active_media_reference_key": "DEFAULT_MEDIA",
    }


def _build_sparse_track_children(
    items: Sequence[tuple[int, int, str, str]],
    rate: float,
) -> list[dict[str, Any]]:
    """Build gap-padded OTIO track children from sorted `(start_f, dur_f, name, rel_url)` entries."""
    children: list[dict[str, Any]] = []
    cursor = 0
    for start_f, dur_f, name, rel_url in sorted(items, key=lambda x: x[0]):
        s_f = max(cursor, int(start_f))
        d_f = max(1, int(dur_f))
        if s_f > cursor:
            children.append(_otio_gap(s_f - cursor, rate))
        children.append(_otio_clip(name, rel_url, d_f, rate))
        cursor = s_f + d_f
    return children


def build_otio_timeline(
    *,
    timeline_name: str,
    vinfo: VideoStreamInfo,
    source_rel_url: str,
    bg_stem_rel_url: str | None,
    alpha_spans: Sequence[tuple[AlphaOverlaySpan, str]],
    speaker_clips: Mapping[str, Sequence[tuple[AlignedClip, str]]],
    segments: Sequence[SpeechSegment] = (),
) -> dict[str, Any]:
    """Build a clean, crash-free OpenTimelineIO v1 JSON dict (DaVinci Resolve + Premiere Pro 26+)."""
    rate = vinfo.fps
    total_frames = max(1, int(round(vinfo.duration_s * rate)))

    # V1: Untouched original master
    v1_track = {
        "OTIO_SCHEMA": "Track.1",
        "metadata": {},
        "name": "V1_Original",
        "source_range": None,
        "effects": [],
        "markers": [],
        "enabled": True,
        "color": None,
        "children": [_otio_clip(Path(source_rel_url).name, source_rel_url, total_frames, rate)],
        "kind": "Video",
    }

    tracks: list[dict[str, Any]] = [v1_track]

    # V2: Trimmed ProRes 4444 straight-alpha lip-sync mouth-patch overlays
    if alpha_spans:
        v2_items: list[tuple[int, int, str, str]] = []
        for span, rel_url in alpha_spans:
            sf = int(round(span.start_s * rate))
            ef = max(sf + 1, int(round(span.end_s * rate)))
            v2_items.append((sf, ef - sf, span.mov_path.name, rel_url))
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "metadata": {},
                "name": "V2_LipSync_Alpha",
                "source_range": None,
                "effects": [],
                "markers": [],
                "enabled": True,
                "color": None,
                "children": _build_sparse_track_children(v2_items, rate),
                "kind": "Video",
            }
        )

    # A1: Clean background music + SFX stem (48 kHz 24-bit WAV)
    if bg_stem_rel_url:
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "metadata": {},
                "name": "A1_Music_SFX",
                "source_range": None,
                "effects": [],
                "markers": [],
                "enabled": True,
                "color": None,
                "children": [_otio_clip("bg_music_sfx.wav", bg_stem_rel_url, total_frames, rate)],
                "kind": "Audio",
            }
        )

    # A2+: One audio track per speaker with individual timed dialogue clips
    for spk_idx, spk_id in enumerate(sorted(speaker_clips.keys()), start=2):
        spk_items: list[tuple[int, int, str, str]] = []
        for clip, rel_url in speaker_clips[spk_id]:
            sf = int(round(clip.start_s * rate))
            ef = max(sf + 1, int(round(clip.end_s * rate)))
            spk_items.append((sf, ef - sf, Path(rel_url).name, rel_url))
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "metadata": {},
                "name": f"A{spk_idx}_{spk_id}",
                "source_range": None,
                "effects": [],
                "markers": [],
                "enabled": True,
                "color": None,
                "children": _build_sparse_track_children(spk_items, rate),
                "kind": "Audio",
            }
        )

    # Add lightweight timeline markers for every dialogue line (great for Resolve/Premiere review)
    markers: list[dict[str, Any]] = []
    for seg in segments:
        s_t = seg.placed_start if seg.placed_start is not None else seg.start
        txt = (seg.translated_text or seg.text or "").strip()
        markers.append(
            {
                "OTIO_SCHEMA": "Marker.2",
                "metadata": {},
                "name": f"{seg.speaker_id}: {txt[:72]}",
                "marked_range": _tr(int(round(s_t * rate)), 1, rate),
                "color": "BLUE",
                "comment": "",
            }
        )

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {},
        "name": timeline_name,
        "global_start_time": _rt(0, rate),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "metadata": {},
            "name": "tracks",
            "source_range": None,
            "effects": [],
            "markers": markers,
            "enabled": True,
            "color": None,
            "children": tracks,
        },
    }


def build_fcp7_xml(
    *,
    timeline_name: str,
    vinfo: VideoStreamInfo,
    source_rel_url: str,
    bg_stem_rel_url: str | None,
    alpha_spans: Sequence[tuple[AlphaOverlaySpan, str]],
    speaker_clips: Mapping[str, Sequence[tuple[AlignedClip, str]]],
) -> str:
    """Build a clean FCP7 xmeml v5 timeline (works natively in DaVinci Resolve & Premiere Pro 24/25/26+)."""
    tb = vinfo.fcp7_timebase
    ntsc = "TRUE" if vinfo.is_ntsc else "FALSE"
    rate = vinfo.fps
    total_frames = max(1, int(round(vinfo.duration_s * rate)))

    xmeml = ET.Element("xmeml", version="5")
    seq = ET.SubElement(xmeml, "sequence")
    ET.SubElement(seq, "name").text = timeline_name
    ET.SubElement(seq, "duration").text = str(total_frames)

    def _add_rate(parent: ET.Element) -> None:
        r = ET.SubElement(parent, "rate")
        ET.SubElement(r, "timebase").text = str(tb)
        ET.SubElement(r, "ntsc").text = ntsc

    _add_rate(seq)
    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    vfmt = ET.SubElement(video, "format")
    sc = ET.SubElement(vfmt, "samplecharacteristics")
    _add_rate(sc)
    ET.SubElement(sc, "width").text = str(vinfo.width)
    ET.SubElement(sc, "height").text = str(vinfo.height)
    ET.SubElement(sc, "pixelaspectratio").text = "square"

    file_counter = 0

    def _add_clipitem(
        track: ET.Element,
        *,
        name: str,
        rel_url: str,
        start_f: int,
        end_f: int,
        is_video: bool,
    ) -> None:
        nonlocal file_counter
        file_counter += 1
        dur_f = max(1, end_f - start_f)
        ci = ET.SubElement(track, "clipitem", id=f"clipitem-{file_counter}")
        ET.SubElement(ci, "name").text = name
        ET.SubElement(ci, "duration").text = str(dur_f)
        _add_rate(ci)
        ET.SubElement(ci, "start").text = str(start_f)
        ET.SubElement(ci, "end").text = str(end_f)
        ET.SubElement(ci, "in").text = "0"
        ET.SubElement(ci, "out").text = str(dur_f)
        f_el = ET.SubElement(ci, "file", id=f"file-{file_counter}")
        ET.SubElement(f_el, "name").text = name
        ET.SubElement(f_el, "pathurl").text = rel_url
        _add_rate(f_el)
        ET.SubElement(f_el, "duration").text = str(dur_f)
        fm = ET.SubElement(f_el, "media")
        if is_video:
            fv = ET.SubElement(fm, "video")
            fsc = ET.SubElement(fv, "samplecharacteristics")
            ET.SubElement(fsc, "width").text = str(vinfo.width)
            ET.SubElement(fsc, "height").text = str(vinfo.height)
        else:
            fa = ET.SubElement(fm, "audio")
            ET.SubElement(fa, "channelcount").text = "2"
            asc = ET.SubElement(fa, "samplecharacteristics")
            ET.SubElement(asc, "depth").text = "24"
            ET.SubElement(asc, "samplerate").text = "48000"

    # V1 original
    v1 = ET.SubElement(video, "track")
    _add_clipitem(
        v1,
        name=Path(source_rel_url).name,
        rel_url=source_rel_url,
        start_f=0,
        end_f=total_frames,
        is_video=True,
    )

    # V2 trimmed ProRes 4444 alpha overlays
    if alpha_spans:
        v2 = ET.SubElement(video, "track")
        for span, rel_url in sorted(alpha_spans, key=lambda x: x[0].start_s):
            sf = int(round(span.start_s * rate))
            ef = max(sf + 1, int(round(span.end_s * rate)))
            _add_clipitem(
                v2,
                name=span.mov_path.name,
                rel_url=rel_url,
                start_f=sf,
                end_f=ef,
                is_video=True,
            )

    audio = ET.SubElement(media, "audio")
    if bg_stem_rel_url:
        a1 = ET.SubElement(audio, "track")
        _add_clipitem(
            a1,
            name="bg_music_sfx.wav",
            rel_url=bg_stem_rel_url,
            start_f=0,
            end_f=total_frames,
            is_video=False,
        )

    for spk_id in sorted(speaker_clips.keys()):
        at = ET.SubElement(audio, "track")
        for clip, rel_url in sorted(speaker_clips[spk_id], key=lambda x: x[0].start_s):
            sf = int(round(clip.start_s * rate))
            ef = max(sf + 1, int(round(clip.end_s * rate)))
            _add_clipitem(
                at,
                name=Path(rel_url).name,
                rel_url=rel_url,
                start_f=sf,
                end_f=ef,
                is_video=False,
            )

    ET.indent(xmeml, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(
        xmeml, encoding="unicode"
    ) + "\n"


def _to_otio_abs_path(path: Path) -> str:
    """Return a raw absolute POSIX path for DaVinci Resolve / Premiere `.otio` target_url (no file:// prefix)."""
    return path.resolve().as_posix()


def _to_fcp7_pathurl(path: Path) -> str:
    """Return a standard FCP7 xmeml v5 `file://localhost/...` URL for Premiere Pro & Resolve."""
    resolved = path.resolve().as_posix()
    if not resolved.startswith("/"):
        resolved = "/" + resolved
    return "file://localhost" + urllib.parse.quote(resolved, safe="/:")


def _resolve_media_path(target_url: str, media_base_dir: Path | None) -> Path:
    if target_url.startswith("file://"):
        parsed = urllib.parse.urlparse(target_url)
        raw = urllib.parse.unquote(parsed.path)
        return Path(raw)
    p = Path(target_url)
    if not p.is_absolute() and media_base_dir is not None:
        return (media_base_dir / p).resolve()
    return p.resolve()


def _dedupe_bundle_name(src: Path, used_lower: dict[str, Path]) -> str:
    stem, suffix = src.stem, src.suffix
    candidate = f"{stem}{suffix}"
    idx = 2
    while candidate.lower() in used_lower and used_lower[candidate.lower()] != src:
        candidate = f"{stem}_{idx}{suffix}"
        idx += 1
    used_lower[candidate.lower()] = src
    return candidate


def write_otioz_bundle(
    otioz_path: Path,
    otio_obj: Mapping[str, Any],
    *,
    media_base_dir: Path | None = None,
) -> Path:
    """Write a spec-compliant ASWF `.otioz` bundle (`version.txt`, `content.otio`, uncompressed `media/`).

    DaVinci Resolve imports `.otioz` natively in one step without prompting for media search paths.
    """
    bundled = copy.deepcopy(dict(otio_obj))
    used_lower: dict[str, Path] = {}
    media_files: dict[str, Path] = {}

    def _rewrite_refs(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("OTIO_SCHEMA") == "ExternalReference.1" and node.get("target_url"):
                src = _resolve_media_path(str(node["target_url"]), media_base_dir)
                if src.is_file():
                    arc_base = _dedupe_bundle_name(src, used_lower)
                    arc_name = f"media/{arc_base}"
                    media_files[arc_name] = src
                    node["target_url"] = arc_name
            for v in node.values():
                _rewrite_refs(v)
        elif isinstance(node, list):
            for item in node:
                _rewrite_refs(item)

    _rewrite_refs(bundled)

    otioz_path.parent.mkdir(parents=True, exist_ok=True)

    def _zip_info(arcname: str, compress_type: int) -> zipfile.ZipInfo:
        import time

        zi = zipfile.ZipInfo(arcname, date_time=time.localtime()[:6])
        zi.compress_type = compress_type
        zi.create_system = 3  # Unix
        # Ensure owner rw / group+other r permissions so OTIO / Resolve extract readable files.
        zi.external_attr = (0o100644 & 0xFFFF) << 16
        return zi

    with zipfile.ZipFile(otioz_path, "w") as zf:
        zf.writestr(_zip_info("version.txt", zipfile.ZIP_STORED), "1.0.0\n")
        zf.writestr(
            _zip_info("content.otio", zipfile.ZIP_STORED),
            json.dumps(bundled, indent=2) + "\n",
        )
        for arc_name, src_path in sorted(media_files.items()):
            zf.write(src_path, arcname=arc_name, compress_type=zipfile.ZIP_STORED)

    return otioz_path


def export_nle_bundle(
    bundle_dir: Path,
    *,
    source_video: Path,
    target_lang: str,
    bg_stem_wav: Path | None,
    speaker_dry_tracks: Mapping[str, Path],
    aligned_clips: Sequence[AlignedClip],
    alpha_overlays: Sequence[AlphaOverlaySpan] = (),
    segments: Sequence[SpeechSegment] = (),
    subtitles_srt: Path | None = None,
    subtitles_vtt: Path | None = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Path:
    """Assemble the complete DaVinci Resolve & Adobe Premiere Pro NLE delivery folder."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    src_dir = bundle_dir / "media" / "source"
    stems_dir = bundle_dir / "media" / "stems"
    clips_dir = stems_dir / "clips"
    lipsync_dir = bundle_dir / "media" / "lipsync"
    for d in (src_dir, stems_dir, clips_dir, lipsync_dir):
        d.mkdir(parents=True, exist_ok=True)

    vinfo = probe_video_stream_info(source_video, ffprobe_bin=ffprobe_bin)

    # 1. Source master reference
    src_dest = src_dir / source_video.name
    if not src_dest.exists():
        shutil.copy2(source_video, src_dest)

    # 2. 48 kHz 24-bit PCM background & continuous per-speaker stems
    bg_out: Path | None = None
    if bg_stem_wav is not None and bg_stem_wav.exists():
        bg_out = stems_dir / "bg_music_sfx.wav"
        convert_wav_48k_24bit(bg_stem_wav, bg_out, ffmpeg_bin=ffmpeg_bin)

    for spk_id, spk_wav in sorted(speaker_dry_tracks.items()):
        if spk_wav.exists():
            safe_spk = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in spk_id)
            convert_wav_48k_24bit(spk_wav, stems_dir / f"dub_{safe_spk}.wav", ffmpeg_bin=ffmpeg_bin)

    # 3. Per-speaker individual timed dialogue clips (48 kHz 24-bit WAV)
    speaker_clips_otio: dict[str, list[tuple[AlignedClip, str]]] = {}
    speaker_clips_fcp7: dict[str, list[tuple[AlignedClip, str]]] = {}
    for clip in sorted(aligned_clips, key=lambda c: (c.start_s, c.index)):
        if not clip.audio_path.exists():
            continue
        spk = clip.speaker_id or "SPEAKER_00"
        safe_spk = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in spk)
        out_name = f"line_{clip.index + 1:03d}_{safe_spk}.wav"
        clip_out = clips_dir / out_name
        convert_wav_48k_24bit(clip.audio_path, clip_out, ffmpeg_bin=ffmpeg_bin)
        speaker_clips_otio.setdefault(spk, []).append((clip, _to_otio_abs_path(clip_out)))
        speaker_clips_fcp7.setdefault(spk, []).append((clip, _to_fcp7_pathurl(clip_out)))

    # 4. Trimmed ProRes 4444 alpha mouth-patch overlays (moved/copied into media/lipsync/)
    alpha_otio_list: list[tuple[AlphaOverlaySpan, str]] = []
    alpha_fcp7_list: list[tuple[AlphaOverlaySpan, str]] = []
    for sp in sorted(alpha_overlays, key=lambda x: x.start_s):
        if not sp.mov_path.exists():
            continue
        dest_mov = lipsync_dir / sp.mov_path.name
        if sp.mov_path.resolve() != dest_mov.resolve():
            shutil.copy2(sp.mov_path, dest_mov)
        norm_span = AlphaOverlaySpan(
            span_index=sp.span_index,
            speaker_id=sp.speaker_id,
            start_s=sp.start_s,
            end_s=sp.end_s,
            mov_path=dest_mov,
        )
        alpha_otio_list.append((norm_span, _to_otio_abs_path(dest_mov)))
        alpha_fcp7_list.append((norm_span, _to_fcp7_pathurl(dest_mov)))

    # 5. Subtitles
    if subtitles_vtt is not None and subtitles_vtt.exists():
        shutil.copy2(subtitles_vtt, bundle_dir / f"subtitles_{target_lang}.vtt")
    if subtitles_srt is not None and subtitles_srt.exists():
        shutil.copy2(subtitles_srt, bundle_dir / f"subtitles_{target_lang}.srt")

    # 6. Native timeline exports (.otioz self-contained + local .otio + FCP7 .xml)
    tl_name = f"{source_video.stem}_{target_lang}_libredub"
    otio_obj = build_otio_timeline(
        timeline_name=tl_name,
        vinfo=vinfo,
        source_rel_url=_to_otio_abs_path(src_dest),
        bg_stem_rel_url=_to_otio_abs_path(bg_out) if bg_out is not None else None,
        alpha_spans=alpha_otio_list,
        speaker_clips=speaker_clips_otio,
        segments=segments,
    )
    (bundle_dir / "timeline.otio").write_text(json.dumps(otio_obj, indent=2) + "\n", encoding="utf-8")
    write_otioz_bundle(bundle_dir / "timeline.otioz", otio_obj, media_base_dir=bundle_dir)

    fcp7_str = build_fcp7_xml(
        timeline_name=tl_name,
        vinfo=vinfo,
        source_rel_url=_to_fcp7_pathurl(src_dest),
        bg_stem_rel_url=_to_fcp7_pathurl(bg_out) if bg_out is not None else None,
        alpha_spans=alpha_fcp7_list,
        speaker_clips=speaker_clips_fcp7,
    )
    (bundle_dir / "timeline_fcp7.xml").write_text(fcp7_str, encoding="utf-8")

    (bundle_dir / "README_IMPORT.txt").write_text(
        "LibreDub — NLE Delivery Bundle\n"
        "=====================================\n"
        "DaVinci Resolve (Free & Studio): File -> Import -> Timeline -> timeline.otioz (self-contained, zero relink prompts)\n"
        "                                 (Mac App Store Resolve: move timeline.otioz into ~/Movies first so macOS Sandbox allows extraction)\n"
        "                                 or timeline.otio / timeline_fcp7.xml\n"
        "Adobe Premiere Pro 26+:          File -> Import -> timeline.otio\n"
        "Adobe Premiere Pro 24/25:        File -> Import -> timeline_fcp7.xml\n\n"
        "Note: If you move this folder to another machine and Resolve or Premiere asks to locate\n"
        "media for timeline.otio / timeline_fcp7.xml, select the `media/` folder inside this bundle.\n\n"
        "Track Layout:\n"
        "  V1   Original untouched master video\n"
        "  V2   Trimmed ProRes 4444 straight-alpha lip-sync mouth overlays (press D in Resolve / Shift+E in Premiere to bypass any shot)\n"
        "  A1   Clean music & SFX stem (48 kHz 24-bit PCM WAV)\n"
        "  A2+  Per-speaker dry dialogue clips placed at exact timestamps (continuous stems also in media/stems/dub_*.wav)\n",
        encoding="utf-8",
    )
    return bundle_dir
