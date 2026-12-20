"""Stage 2 — Gemini 4 Hydrogen native audio+video Director (single-pass and parallel chunked)."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from dubsync.common.ffmpeg import probe_media_duration
from dubsync.common.vertex import resolve_gcp_access_token, vertex_api_base, vertex_http_json
from dubsync.config import VERTEX_HYDROGEN_MODEL as VERTEX_HYDROGEN_MODEL_DEFAULT, Settings
from dubsync.stage2_direct.parsing import (
    _LANG_NAMES,
    _extract_json_payload,
    _normalize_slot,
    _parse_optional_x,
    parse_hydrogen_director_payload,
    parse_hydrogen_speaker_visuals,
    parse_hydrogen_voice_refs,
    sanitize_vocal_tags,
    strip_vocal_tags,
)
from dubsync.stage2_direct.prompts import (
    build_chunked_director_prompt,
    build_global_speaker_registry_prompt,
    build_hydrogen_director_prompt,
)
from dubsync.stage2_direct.proxies import (
    detect_audio_silence_valleys,
    plan_audio_chunk_boundaries,
    transcode_director_chunk_proxy,
    transcode_director_proxy,
    transcode_global_speaker_proxy,
)
from dubsync.types import FaceSlot, SpeechSegment


@dataclass
class DirectorResult:
    """Unified output of Stage 2 Vertex AI Gemini 4 Hydrogen Director."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_layout: dict[str, float] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    speaker_voice_refs: dict[str, list[float]] = field(default_factory=dict)
    model_id: str = VERTEX_HYDROGEN_MODEL_DEFAULT
    usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    plan_json_path: Path | None = None


def _hedged_call(fn: Callable[[], object], *, hedge_after_s: float) -> object:
    """Run `fn()` and fire one speculative duplicate if it has not returned within `hedge_after_s`."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    try:
        f1 = pool.submit(fn)
        done, _ = concurrent.futures.wait([f1], timeout=max(1.0, float(hedge_after_s)))
        if done:
            return f1.result()
        f2 = pool.submit(fn)
        pending = {f1, f2}
        last_exc: Exception | None = None
        while pending:
            done_s, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for df in done_s:
                try:
                    return df.result()
                except Exception as exc:
                    last_exc = exc
        assert last_exc is not None
        raise last_exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def merge_chunked_director_segments(
    chunk_results: Sequence[tuple[float, float, list[SpeechSegment]]],
    *,
    speaker_layout: dict[str, float] | None = None,
    speaker_slots: dict[str, str] | None = None,
    multi_speaker: bool = False,
) -> list[SpeechSegment]:
    """Shift clip-local chunk timestamps onto the global timeline, enforce consistent speaker slots, and re-index."""
    layout = speaker_layout or {}
    slots_in = speaker_slots or {}

    canonical_slot: dict[str, FaceSlot] = {}
    if multi_speaker:
        all_spks: list[str] = []
        votes: dict[str, dict[str, int]] = {}
        for _, _, segs in chunk_results:
            for seg in segs:
                spk = seg.speaker_id
                if spk not in all_spks:
                    all_spks.append(spk)
                if seg.speaker_slot in ("left", "right"):
                    votes.setdefault(spk, {"left": 0, "right": 0})[seg.speaker_slot] += 1
        for spk in sorted(set(all_spks) | set(layout.keys()) | set(slots_in.keys())):
            raw_sl = _normalize_slot(slots_in.get(spk), "auto")
            if raw_sl in ("left", "right"):
                canonical_slot[spk] = raw_sl
            elif spk in layout:
                canonical_slot[spk] = "left" if float(layout[spk]) < 0.5 else "right"
            elif spk in votes and votes[spk]["left"] != votes[spk]["right"]:
                canonical_slot[spk] = "left" if votes[spk]["left"] > votes[spk]["right"] else "right"
            else:
                canonical_slot[spk] = "left" if len(canonical_slot) % 2 == 0 else "right"

    merged: list[SpeechSegment] = []
    for c_start, c_end, segs in sorted(chunk_results, key=lambda r: r[0]):
        c_dur = max(0.25, float(c_end) - float(c_start))
        for seg in segs:
            # Guard against model accidentally emitting global timestamps instead of clip-local ones
            if c_start >= 10.0 and seg.start >= c_start - 1.0 and seg.end <= c_end + 2.0 and seg.start > c_dur + 1.0:
                g_start = float(seg.start)
                g_end = float(seg.end)
            else:
                g_start = float(c_start) + float(seg.start)
                g_end = float(c_start) + float(seg.end)

            g_start = round(max(float(c_start), min(float(c_end) - 0.15, g_start)), 3)
            g_end = round(max(g_start + 0.15, min(float(c_end), g_end)), 3)
            slot: FaceSlot = canonical_slot.get(seg.speaker_id, "auto") if multi_speaker else "auto"
            merged.append(
                seg.model_copy(
                    update={
                        "start": g_start,
                        "end": g_end,
                        "speaker_slot": slot,
                    }
                )
            )

    merged.sort(key=lambda s: (s.start, s.end, s.index))
    # Dedupe any accidental exact duplicate near a chunk boundary
    deduped: list[SpeechSegment] = []
    for seg in merged:
        if deduped:
            prev = deduped[-1]
            if (
                prev.speaker_id == seg.speaker_id
                and abs(prev.start - seg.start) < 0.25
                and (prev.translated_text or "").strip().lower() == (seg.translated_text or "").strip().lower()
            ):
                continue
        deduped.append(seg)
    return [seg.model_copy(update={"index": idx}) for idx, seg in enumerate(deduped)]


def run_hydrogen_director_chunked(
    source_video: Path,
    job_dir: Path,
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    num_chunks: int = 6,
    max_concurrency: int = 6,
    chunk_thinking_level: str | None = None,
    use_speaker_anchors: bool = True,
    chunk_fps: float | None = None,
    high_fps_value: float = 1.0,
    media_resolution: str = "MEDIA_RESOLUTION_LOW",
    hedge_after_s: float = 13.0,
    max_hedges: int = 3,
    segments_override: Sequence[SegmentOverride] | None = None,
    on_registry_ready: Callable[[dict[str, str], dict[str, float]], None] | None = None,
    acoustic_speech_windows: Sequence[tuple[float, float]] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Unified Hydrogen-Orchestrated Chunked Stage 2 Direction on `gemini-4-hydrogen` (zero reconciliation).

    Single clean DAG:
      1. Global Pass (~12-15s): watches the full video at 0.5fps 384p to emit canonical
         `speaker_casting`, `speaker_visuals`, `speaker_anchor_spans`, and `high_detail_spans`.
      2. Fires `on_registry_ready` so Stage 3 Vertex `CreateVoice` overlaps behind chunk direction.
      3. Attaches 1fps solo close-up anchor clips ahead of every parallel chunk so all chunks share
         exact locked speaker IDs with zero post-hoc reconciliation.
    """
    if segments_override:
        return run_hydrogen_director(
            source_video,
            job_dir,
            source_lang=source_lang,
            target_lang=target_lang,
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            multi_speaker=multi_speaker,
            segments_override=segments_override,
            settings=settings,
            log_cb=log_cb,
        )

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT must be set in backend/.env for Stage 2 Gemini 4 Hydrogen Director."
        )

    director_dir = job_dir / "director"
    director_dir.mkdir(parents=True, exist_ok=True)
    plan_path = director_dir / "director_plan.json"

    t0 = time.monotonic()
    total_dur = probe_media_duration(source_video, ffprobe_bin=settings.ffprobe_bin)
    if num_chunks <= 1 or total_dur < 45.0:
        return run_hydrogen_director(
            source_video,
            job_dir,
            source_lang=source_lang,
            target_lang=target_lang,
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            multi_speaker=multi_speaker,
            acoustic_speech_windows=acoustic_speech_windows,
            settings=settings,
            log_cb=log_cb,
        )

    token = resolve_gcp_access_token(settings.vertex_access_token)
    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )
    eff_chunk_thinking = (chunk_thinking_level or "LOW").strip().upper()
    eff_media_res = (media_resolution or "").strip().upper()

    total_in_tok = 0
    total_out_tok = 0
    total_think_tok = 0

    def _call_hydrogen(
        video_b64: str | None,
        prompt_text: str,
        thinking_lvl: str,
        timeout_s: float = 150.0,
        use_media_res: bool = True,
        prefix_parts: Sequence[dict] | None = None,
        video_fps: float | None = None,
        override_media_res: str | None = None,
    ) -> tuple[str, int, int, int]:
        parts_in: list[dict] = list(prefix_parts) if prefix_parts else []
        if video_b64 is not None:
            v_part: dict = {"inlineData": {"mimeType": "video/mp4", "data": video_b64}}
            if video_fps is not None and float(video_fps) > 0.0:
                v_part["videoMetadata"] = {"fps": round(float(video_fps), 2)}
            parts_in.append(v_part)
        parts_in.append({"text": prompt_text})
        gen_cfg: dict = {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": thinking_lvl},
        }
        chosen_mres = (override_media_res if override_media_res is not None else eff_media_res).strip().upper()
        if (video_b64 is not None or prefix_parts) and use_media_res and chosen_mres:
            gen_cfg["mediaResolution"] = chosen_mres
        req_body = {
            "contents": [{"role": "user", "parts": parts_in}],
            "generationConfig": gen_cfg,
        }
        resp = vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=timeout_s)
        parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
        if not content:
            content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
        if not content:
            raise RuntimeError(f"Gemini 4 Hydrogen returned no text content: {json.dumps(resp)[:350]}")
        u = resp.get("usageMetadata") or {}
        return (
            content,
            int(u.get("promptTokenCount", 0) or 0),
            int(u.get("candidatesTokenCount", 0) or 0),
            int(u.get("thoughtsTokenCount", 0) or 0),
        )

    def _prep_chunk_b64(
        idx: int,
        c0: float,
        c1: float,
        *,
        fps: float = 1.0,
        max_width: int = 480,
        crf: int = 30,
        audio_bitrate: str = "48k",
        audio_rate: int = 16000,
    ) -> tuple[int, str]:
        cp = director_dir / f"chunk_{idx:02d}.mp4"
        transcode_director_chunk_proxy(
            source_video,
            cp,
            start_s=c0,
            end_s=c1,
            fps=fps,
            max_width=max_width,
            crf=crf,
            audio_bitrate=audio_bitrate,
            audio_rate=audio_rate,
            ffmpeg_bin=settings.ffmpeg_bin,
        )
        try:
            b64 = base64.b64encode(cp.read_bytes()).decode("ascii")
        finally:
            cp.unlink(missing_ok=True)
        return idx, b64

    def _run_global_registry_pass() -> tuple[dict, int, int, int, float]:
        tg0 = time.monotonic()
        gp = director_dir / "global_speakers_proxy.mp4"
        transcode_global_speaker_proxy(source_video, gp, ffmpeg_bin=settings.ffmpeg_bin)
        try:
            gb64 = base64.b64encode(gp.read_bytes()).decode("ascii")
        finally:
            gp.unlink(missing_ok=True)
        g_prompt = (
            build_global_speaker_registry_prompt(
                source_lang=source_lang,
                target_lang=target_lang,
                accent=accent,
                accent_style_prompt=accent_style_prompt,
            )
            + "\nOutput compact minified single-line JSON (no indentation) and keep internal thinking under 80 words total."
        )
        content, gi, go, gt = _hedged_call(
            lambda: _call_hydrogen(
                gb64,
                g_prompt,
                "LOW",
                timeout_s=42.0,
                use_media_res=True,
                override_media_res="MEDIA_RESOLUTION_LOW",
            ),
            hedge_after_s=11.0,
        )
        parsed = _extract_json_payload(content)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if not isinstance(parsed, dict):
            parsed = {}
        reg: dict = {
            "speaker_casting": {},
            "speaker_layout": {},
            "speaker_slots": {},
            "speaker_visuals": {},
            "speaker_anchor_spans": {},
            "speaker_voice_refs": {},
            "needs_high_fps": bool(parsed.get("needs_high_fps", False)),
            "high_detail_spans": [],
        }
        for spk, desc in (parsed.get("speaker_casting") or {}).items():
            txt = str(desc or "").strip()
            if txt:
                reg["speaker_casting"][str(spk).strip()] = txt
        for spk, pos in (parsed.get("speaker_layout") or {}).items():
            px = _parse_optional_x(pos)
            if px is not None:
                reg["speaker_layout"][str(spk).strip()] = px
        for spk, sl in (parsed.get("speaker_slots") or {}).items():
            nsl = _normalize_slot(sl, "auto")
            if nsl in ("left", "right"):
                reg["speaker_slots"][str(spk).strip()] = nsl
        for spk, vis in (parsed.get("speaker_visuals") or {}).items():
            txt = str(vis or "").strip()
            if txt:
                reg["speaker_visuals"][str(spk).strip()] = txt
        for spk, span in (parsed.get("speaker_anchor_spans") or {}).items():
            if isinstance(span, (list, tuple)) and len(span) >= 2:
                try:
                    a = max(0.0, min(total_dur - 0.5, float(span[0])))
                    b = max(a + 1.0, min(total_dur, float(span[1])))
                    # Trim 0.50s from the leading edge of >=2.1s anchors to eliminate L-cut audio bleed
                    # from the preceding speaker right across a camera cut!
                    if b - a >= 2.1:
                        a = round(a + 0.50, 2)
                    if b - a > 3.0:
                        b = round(a + 3.0, 2)
                    if b - a >= 1.0:
                        reg["speaker_anchor_spans"][str(spk).strip()] = [round(a, 2), round(b, 2)]
                except (TypeError, ValueError):
                    pass
        reg["speaker_voice_refs"] = parse_hydrogen_voice_refs(content, max_duration_s=total_dur)
        for hspan in (parsed.get("high_detail_spans") or []):
            if isinstance(hspan, (list, tuple)) and len(hspan) >= 2:
                try:
                    ha = max(0.0, min(total_dur, float(hspan[0])))
                    hb = max(ha, min(total_dur, float(hspan[1])))
                    if hb - ha >= 1.0:
                        reg["high_detail_spans"].append([round(ha, 2), round(hb, 2)])
                except (TypeError, ValueError):
                    pass
        return reg, gi, go, gt, round(time.monotonic() - tg0, 2)

    def _fire_registry_ready(reg: dict, g_s: float) -> None:
        if log_cb:
            log_cb(
                f"Global Speaker Registry Pass DONE in {g_s:.1f}s -> "
                f"{len(reg.get('speaker_casting', {}))} speaker(s), "
                f"layout={reg.get('speaker_layout', {})}"
            )
        if on_registry_ready is not None and reg.get("speaker_casting"):
            try:
                on_registry_ready(
                    dict(reg.get("speaker_casting") or {}),
                    dict(reg.get("speaker_layout") or {}),
                )
            except Exception as cb_exc:
                if log_cb:
                    log_cb(f"Warning: on_registry_ready callback error: {cb_exc}")

    # Overlap Global Speaker Registry Pass right at t=0 with silence-valley detection!
    speaker_registry: dict = {}
    global_pass_s = 0.0
    reg_fut: concurrent.futures.Future | None = None
    reg_consumed = False
    global_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if multi_speaker else None
    try:
        if global_pool is not None:
            reg_fut = global_pool.submit(_run_global_registry_pass)

        valleys = detect_audio_silence_valleys(source_video, ffmpeg_bin=settings.ffmpeg_bin)
        chunk_bounds = plan_audio_chunk_boundaries(total_dur, num_chunks, silence_valleys=valleys)
        if len(chunk_bounds) <= 1:
            if reg_fut is not None:
                reg_fut.cancel()
            return run_hydrogen_director(
                source_video,
                job_dir,
                source_lang=source_lang,
                target_lang=target_lang,
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                multi_speaker=multi_speaker,
                settings=settings,
                log_cb=log_cb,
            )

        if log_cb:
            b_str = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in chunk_bounds)
            log_cb(
                f"Parallel Stage 2 ({len(chunk_bounds)} silence-aligned chunks: [{b_str}], "
                f"thinking={eff_chunk_thinking}, res={eff_media_res or 'DEFAULT'})..."
            )

        # Step 2A (Hydrogen Global Orchestrator): finish Global Registry FIRST so Hydrogen picks clean
        # solo audio-visual anchors (`speaker_anchor_spans`) and upgrades only multi-speaker banter chunks!
        eff_chunk_fps = float(chunk_fps) if chunk_fps is not None else 1.0
        is_high_detail_mode = eff_chunk_fps > 1.0
        eff_chunk_w = 640 if is_high_detail_mode else 480
        eff_chunk_crf = 24 if is_high_detail_mode else 30
        eff_chunk_ab = "96k" if is_high_detail_mode else "48k"
        eff_chunk_ar = 24000 if is_high_detail_mode else 16000
        eff_chunk_mres = "MEDIA_RESOLUTION_HIGH" if is_high_detail_mode else eff_media_res
        base_chunk_thinking = eff_chunk_thinking
        chunk_high_detail: dict[int, bool] = {i: is_high_detail_mode for i in range(len(chunk_bounds))}
        anchor_prefix_parts: list[dict] = []
        anchors_attached: dict[str, list[float]] = {}
        anchor_prep_s = 0.0

        if reg_fut is not None:
            speaker_registry, gi, go, gt, global_pass_s = reg_fut.result()
            reg_consumed = True
            total_in_tok += gi
            total_out_tok += go
            total_think_tok += gt
            _fire_registry_ready(speaker_registry, global_pass_s)

            # Adaptive per-chunk detail/thinking orchestration driven by Hydrogen's Global Pass (Option B):
            # When `high_detail_spans` are identified, ONLY banter chunks overlapping those spans upgrade
            # to 640p + MEDIA_RESOLUTION_HIGH + MEDIUM thinking while solo-monologue chunks stay lean!
            if multi_speaker:
                n_spks = len(speaker_registry.get("speaker_casting") or speaker_registry.get("speaker_layout") or {})
                hd_spans = list(speaker_registry.get("high_detail_spans") or [])
                if hd_spans:
                    for ci, (c0_b, c1_b) in enumerate(chunk_bounds):
                        overlaps = any(min(c1_b, float(hb)) - max(c0_b, float(ha)) >= 1.0 for ha, hb in hd_spans)
                        if overlaps:
                            chunk_high_detail[ci] = True
                elif n_spks >= 3 or bool(speaker_registry.get("needs_high_fps")):
                    for ci in range(len(chunk_bounds)):
                        chunk_high_detail[ci] = True

                if any(chunk_high_detail.values()):
                    is_high_detail_mode = True
                    eff_chunk_fps = float(chunk_fps) if chunk_fps is not None else max(1.0, float(high_fps_value))
                    eff_chunk_w = 640
                    eff_chunk_crf = 24
                    eff_chunk_ab = "96k"
                    eff_chunk_ar = 24000
                    eff_chunk_mres = "MEDIA_RESOLUTION_HIGH"
                    if eff_chunk_thinking == "LOW":
                        eff_chunk_thinking = "MEDIUM"

            # Cut clean 1.6-3.0s audio-visual reference clips ONCE in parallel (~0.3s total!)
            raw_anchors = dict(speaker_registry.get("speaker_anchor_spans") or {})
            if use_speaker_anchors and multi_speaker and raw_anchors:
                ta0 = time.monotonic()
                layout_map = speaker_registry.get("speaker_layout") or {}
                slots_map = speaker_registry.get("speaker_slots") or {}
                vis_map = speaker_registry.get("speaker_visuals") or {}

                def _cut_anchor(item: tuple[str, list[float]]) -> tuple[str, list[float], str]:
                    spk_id, span = item
                    a0, a1 = float(span[0]), float(span[1])
                    safe_spk = re.sub(r"[^A-Za-z0-9_]+", "_", spk_id).strip("_") or "spk"
                    ap = director_dir / f"anchor_{safe_spk}.mp4"
                    transcode_director_chunk_proxy(
                        source_video,
                        ap,
                        start_s=a0,
                        end_s=a1,
                        fps=1.0,
                        max_width=480,
                        crf=26,
                        audio_bitrate="96k",
                        audio_rate=24000,
                        ffmpeg_bin=settings.ffmpeg_bin,
                    )
                    try:
                        ab64 = base64.b64encode(ap.read_bytes()).decode("ascii")
                    finally:
                        ap.unlink(missing_ok=True)
                    return spk_id, [a0, a1], ab64

                anchor_items = sorted(raw_anchors.items())
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(anchor_items))) as apool:
                    cut_rows = list(apool.map(_cut_anchor, anchor_items))
                for spk_id, span, ab64 in cut_rows:
                    anchors_attached[spk_id] = span
                    sx = layout_map.get(spk_id)
                    sl = slots_map.get(spk_id, "left" if (sx is not None and float(sx) < 0.5) else "right")
                    vis = str(vis_map.get(spk_id) or "").strip()
                    sx_txt = f"seat_x={float(sx):.2f}, " if sx is not None else ""
                    anchor_prefix_parts.append(
                        {"text": f"AUDIO-VISUAL SPEAKER REFERENCE FOR `{spk_id}` ({sx_txt}slot=`{sl}`): {vis}"}
                    )
                    anchor_prefix_parts.append(
                        {
                            "inlineData": {"mimeType": "video/mp4", "data": ab64},
                            "videoMetadata": {"fps": 1.0},
                        }
                    )
                if anchor_prefix_parts:
                    anchor_prefix_parts.append(
                        {
                            "text": (
                                "END OF SPEAKER REFERENCE CLIPS. DO NOT TRANSCRIBE THE REFERENCE CLIPS ABOVE. "
                                "Below is the ONLY TARGET CHUNK video clip to transcribe, diarize, and adapt "
                                "(starting at 0.00s):"
                            )
                        }
                    )
                anchor_prep_s = round(time.monotonic() - ta0, 2)

            if log_cb:
                hd_idxs = [ci for ci, flag in sorted(chunk_high_detail.items()) if flag]
                log_cb(
                    f"Hydrogen Orchestrator -> chunk_fps={eff_chunk_fps:.1f}, width={eff_chunk_w}p, "
                    f"res={eff_chunk_mres or 'DEFAULT'}, think={eff_chunk_thinking}, "
                    f"high_detail_chunks={hd_idxs}/{len(chunk_bounds)}, "
                    f"anchors={anchors_attached} ({anchor_prep_s:.2f}s)"
                )

        # Launch all K chunks immediately (each worker transcodes its own chunk proxy at its
        # selective per-chunk FPS/resolution and posts straight to Vertex AI!).
        chunk_b64s: dict[int, str] = {}
        chunk_b64_locks: dict[int, threading.Lock] = {i: threading.Lock() for i in range(len(chunk_bounds))}

        def _get_or_prep_chunk_b64(idx: int) -> str:
            with chunk_b64_locks[idx]:
                if idx not in chunk_b64s:
                    c0, c1 = chunk_bounds[idx]
                    c_hd = bool(chunk_high_detail.get(idx, False))
                    _, b64 = _prep_chunk_b64(
                        idx,
                        c0,
                        c1,
                        fps=eff_chunk_fps if c_hd else 1.0,
                        max_width=eff_chunk_w if c_hd else 480,
                        crf=eff_chunk_crf if c_hd else 30,
                        audio_bitrate=eff_chunk_ab if c_hd else "48k",
                        audio_rate=eff_chunk_ar if c_hd else 16000,
                    )
                    chunk_b64s[idx] = b64
                return chunk_b64s[idx]

        # Launch all K chunks in parallel with hedged speculative straggler rescue!
        t_chunks0 = time.monotonic()
        use_locked_prompt = multi_speaker and bool(speaker_registry)

        def _direct_one_chunk(idx: int, attempt_tag: str = "primary") -> dict:
            tc0 = time.monotonic()
            c0, c1 = chunk_bounds[idx]
            c_hd = bool(chunk_high_detail.get(idx, False))
            c_think = eff_chunk_thinking if c_hd else base_chunk_thinking
            c_mres = eff_chunk_mres if c_hd else eff_media_res
            c_fps = eff_chunk_fps if c_hd else 1.0
            c_timeout = 75.0 if (c_hd or c_think == "MEDIUM") else 50.0
            b64_val = _get_or_prep_chunk_b64(idx)
            c_prompt = build_chunked_director_prompt(
                source_lang=source_lang,
                target_lang=target_lang,
                accent=accent,
                accent_style_prompt=accent_style_prompt,
                multi_speaker=multi_speaker,
                chunk_index=idx,
                num_chunks=len(chunk_bounds),
                chunk_start_s=c0,
                chunk_end_s=c1,
                speaker_registry=speaker_registry if use_locked_prompt else None,
                has_audio_visual_anchors=bool(anchors_attached),
                high_fps_mode=c_hd,
                acoustic_speech_windows=acoustic_speech_windows,
            )
            content, ci, co, ct = _call_hydrogen(
                b64_val,
                c_prompt,
                c_think,
                timeout_s=c_timeout,
                use_media_res=True,
                prefix_parts=anchor_prefix_parts if anchor_prefix_parts else None,
                video_fps=c_fps if c_fps != 1.0 else None,
                override_media_res=c_mres,
            )
            parsed = _extract_json_payload(content)
            segs, c_cast, c_lay = parse_hydrogen_director_payload(content, multi_speaker=multi_speaker)
            c_vis: dict[str, str] = {}
            if isinstance(parsed, dict) and isinstance(parsed.get("speaker_visuals"), dict):
                for spk, desc in parsed["speaker_visuals"].items():
                    txt = str(desc or "").strip()
                    if txt:
                        c_vis[str(spk).strip()] = txt
            return {
                "idx": idx,
                "c0": c0,
                "c1": c1,
                "segs": segs,
                "casting": c_cast,
                "layout": c_lay,
                "visuals": c_vis,
                "in_tok": ci,
                "out_tok": co,
                "think_tok": ct,
                "wall_s": round(time.monotonic() - tc0, 2),
                "tag": attempt_tag,
            }

        eff_workers = max(1, min(int(max_concurrency) + max(0, int(max_hedges)), len(chunk_bounds) + max(0, int(max_hedges))))
        completed_chunks: dict[int, dict] = {}
        hedged_indices: set[int] = set()
        hedges_used = 0
        chunk_start_ts: dict[int, float] = {}
        fut_to_meta: dict[concurrent.futures.Future, tuple[int, str]] = {}

        cpool = concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers)
        try:
            for idx in range(len(chunk_bounds)):
                chunk_start_ts[idx] = time.monotonic()
                fut = cpool.submit(_direct_one_chunk, idx, "primary")
                fut_to_meta[fut] = (idx, "primary")

            while len(completed_chunks) < len(chunk_bounds):
                pending_futs = [f for f in fut_to_meta if not f.done()]
                done_futs = [f for f in fut_to_meta if f.done()]
                if not done_futs and pending_futs:
                    done_set, _ = concurrent.futures.wait(
                        pending_futs, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    done_futs = list(done_set)

                for df in done_futs:
                    c_idx, tag = fut_to_meta.pop(df)
                    if c_idx in completed_chunks:
                        continue
                    try:
                        res_obj = df.result()
                        completed_chunks[c_idx] = res_obj
                        total_in_tok += res_obj["in_tok"]
                        total_out_tok += res_obj["out_tok"]
                        total_think_tok += res_obj["think_tok"]
                    except Exception:
                        # If a hedged partner is still alive, let it resolve; otherwise re-raise!
                        still_alive = any(ci == c_idx for ci, _ in fut_to_meta.values())
                        if not still_alive:
                            raise

                # Hedged speculative straggler rescue once majority finished
                if (
                    hedge_after_s > 0
                    and hedges_used < max_hedges
                    and len(completed_chunks) >= max(2, len(chunk_bounds) // 2)
                    and len(completed_chunks) < len(chunk_bounds)
                ):
                    done_walls = sorted(r["wall_s"] for r in completed_chunks.values())
                    med_w = done_walls[len(done_walls) // 2]
                    min_h = max(float(hedge_after_s), 22.0) if eff_chunk_thinking == "MEDIUM" else float(hedge_after_s)
                    mult_h = 1.15 if eff_chunk_thinking == "MEDIUM" else 1.08
                    thresh = max(min_h, med_w * mult_h)
                    now_m = time.monotonic()
                    for idx in range(len(chunk_bounds)):
                        if idx in completed_chunks or idx in hedged_indices:
                            continue
                        if (now_m - chunk_start_ts[idx]) >= thresh and hedges_used < max_hedges:
                            hedged_indices.add(idx)
                            hedges_used += 1
                            if log_cb:
                                log_cb(
                                    f"Hedging straggler chunk {idx} after {now_m - chunk_start_ts[idx]:.1f}s "
                                    f"(median={med_w:.1f}s)..."
                                )
                            hf = cpool.submit(_direct_one_chunk, idx, "hedge")
                            fut_to_meta[hf] = (idx, "hedge")
        finally:
            # Don't block waiting on superseded straggler futures once all K chunks completed!
            cpool.shutdown(wait=False, cancel_futures=True)

        chunks_wall_s = round(time.monotonic() - t_chunks0, 2)
    finally:
        if global_pool is not None:
            global_pool.shutdown(wait=False, cancel_futures=True)

    ordered_chunks = [completed_chunks[i] for i in range(len(chunk_bounds))]

    chunk_rows: list[tuple[float, float, list[SpeechSegment]]] = []
    chunk_walls: list[float] = []
    fallback_casting: dict[str, str] = {}
    fallback_layout: dict[str, float] = {}
    fallback_visuals: dict[str, str] = {}
    for r in ordered_chunks:
        chunk_rows.append((r["c0"], r["c1"], r["segs"]))
        chunk_walls.append(r["wall_s"])
        for k, v in r["casting"].items():
            fallback_casting.setdefault(k, v)
        for k, v in r["layout"].items():
            fallback_layout.setdefault(k, v)
        for k, v in (r.get("visuals") or {}).items():
            fallback_visuals.setdefault(k, v)

    speaker_casting = dict(speaker_registry.get("speaker_casting") or {})
    for k, v in fallback_casting.items():
        speaker_casting.setdefault(k, v)
    speaker_layout = dict(speaker_registry.get("speaker_layout") or {})
    for k, v in fallback_layout.items():
        speaker_layout.setdefault(k, v)
    speaker_visuals = dict(speaker_registry.get("speaker_visuals") or {})
    for k, v in fallback_visuals.items():
        speaker_visuals.setdefault(k, v)
    speaker_voice_refs = dict(speaker_registry.get("speaker_voice_refs") or {})
    speaker_slots = dict(speaker_registry.get("speaker_slots") or {})

    segments = merge_chunked_director_segments(
        chunk_rows,
        speaker_layout=speaker_layout,
        speaker_slots=speaker_slots,
        multi_speaker=multi_speaker,
    )

    est_usd = round((total_in_tok * 1.50 + (total_out_tok + total_think_tok) * 7.50) / 1_000_000.0, 5)
    wall_s = round(time.monotonic() - t0, 2)

    plan_doc = {
        "model_id": model_id,
        "project": project_id,
        "location": location,
        "thinking_level": eff_chunk_thinking,
        "media_resolution": eff_chunk_mres or "DEFAULT",
        "effective_chunk_fps": eff_chunk_fps,
        "effective_chunk_width": eff_chunk_w,
        "anchors_attached": anchors_attached,
        "anchor_prep_s": anchor_prep_s,
        "needs_high_fps": bool(speaker_registry.get("needs_high_fps", False)),
        "high_detail_spans": list(speaker_registry.get("high_detail_spans") or []),
        "high_detail_chunks": [ci for ci, flag in sorted(chunk_high_detail.items()) if flag],
        "parallel_chunks": len(chunk_bounds),
        "chunk_bounds": [[a, b] for a, b in chunk_bounds],
        "global_pass_s": global_pass_s,
        "chunks_wall_s": chunks_wall_s,
        "chunk_walls_s": chunk_walls,
        "hedges_used": hedges_used,
        "wall_s": wall_s,
        "usage": {
            "prompt_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "thinking_tokens": total_think_tok,
        },
        "estimated_cost_usd": est_usd,
        "speaker_casting": speaker_casting,
        "speaker_layout": speaker_layout,
        "speaker_visuals": speaker_visuals,
        "speaker_voice_refs": speaker_voice_refs,
        "segments": [s.model_dump() for s in segments],
    }
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_cb:
        log_cb(
            f"Parallel Gemini 4 Hydrogen ({len(chunk_bounds)} chunks, {eff_chunk_thinking}) directed "
            f"{len(segments)} clauses ({len(speaker_casting)} speaker(s)) in {wall_s:.1f}s "
            f"[global={global_pass_s:.1f}s, chunks={chunks_wall_s:.1f}s, "
            f"hedges={hedges_used}, in={total_in_tok}, out={total_out_tok}, think={total_think_tok}, ~${est_usd:.4f}]."
        )

    return DirectorResult(
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_layout=speaker_layout,
        speaker_visuals=speaker_visuals,
        speaker_voice_refs=speaker_voice_refs,
        model_id=model_id,
        usage=plan_doc["usage"],
        estimated_cost_usd=est_usd,
        plan_json_path=plan_path,
    )


def run_hydrogen_director(
    source_video: Path,
    job_dir: Path,
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    parallel_chunks: int = 1,
    chunk_thinking_level: str | None = None,
    segments_override: Sequence[SegmentOverride] | None = None,
    on_registry_ready: Callable[[dict[str, str], dict[str, float]], None] | None = None,
    acoustic_speech_windows: Sequence[tuple[float, float]] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Execute Stage 2 Unified Video+Audio Direction on Vertex AI (`gemini-4-hydrogen`)."""
    if parallel_chunks > 1 and not segments_override:
        return run_hydrogen_director_chunked(
            source_video,
            job_dir,
            source_lang=source_lang,
            target_lang=target_lang,
            accent=accent,
            accent_style_prompt=accent_style_prompt,
            multi_speaker=multi_speaker,
            num_chunks=parallel_chunks,
            chunk_thinking_level=chunk_thinking_level,
            on_registry_ready=on_registry_ready,
            acoustic_speech_windows=acoustic_speech_windows,
            settings=settings,
            log_cb=log_cb,
        )
    director_dir = job_dir / "director"
    director_dir.mkdir(parents=True, exist_ok=True)
    plan_path = director_dir / "director_plan.json"

    if segments_override:
        out = [
            SpeechSegment(
                index=idx,
                start=float(s["start"]),
                end=float(s["end"]),
                text=str(s.get("text", "")),
                translated_text=str(s.get("translated_text") or s.get("text", "")),
                speaker_id=str(s.get("speaker_id") or "SPEAKER_00"),
                delivery_style=str(s.get("delivery_style") or ""),
            )
            if isinstance(s, dict)
            else s.model_copy(update={"index": idx})
            for idx, s in enumerate(segments_override)
        ]
        plan_path.write_text(
            json.dumps(
                {
                    "model_id": "segments_override",
                    "speaker_casting": {},
                    "segments": [s.model_dump() for s in out],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if log_cb:
            log_cb(f"Using human-in-the-loop segments_override ({len(out)} edited clauses).")
        return DirectorResult(
            segments=out,
            speaker_casting={},
            model_id="segments_override",
            plan_json_path=plan_path,
        )

    project_id = settings.google_cloud_project.strip()
    if not project_id:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT must be set in backend/.env for Stage 2 Gemini 4 Hydrogen Director."
        )

    t0 = time.monotonic()
    token = resolve_gcp_access_token(settings.vertex_access_token)

    proxy_mp4 = director_dir / "hydrogen_proxy_480p.mp4"
    if log_cb:
        log_cb("Transcoding compact 480p proxy MP4 for Gemini 4 Hydrogen native video+audio upload...")
    transcode_director_proxy(source_video, proxy_mp4, ffmpeg_bin=settings.ffmpeg_bin)
    try:
        video_b64 = base64.b64encode(proxy_mp4.read_bytes()).decode("ascii")
    finally:
        proxy_mp4.unlink(missing_ok=True)

    prompt = build_hydrogen_director_prompt(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
        acoustic_speech_windows=acoustic_speech_windows,
    )

    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )
    req_body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "video/mp4", "data": video_b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": settings.vertex_thinking_level},
        },
    }

    if log_cb:
        log_cb(
            f"Calling Vertex AI {model_id} (project={project_id}, location={location}, "
            f"thinking={settings.vertex_thinking_level}, payload={len(video_b64) // 1024} KB b64)..."
        )

    resp = vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=240.0)
    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
    if not content:
        content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
    if not content:
        raise RuntimeError(f"Gemini 4 Hydrogen returned no text content: {json.dumps(resp)[:400]}")

    segments, speaker_casting, speaker_layout = parse_hydrogen_director_payload(
        content, multi_speaker=multi_speaker
    )
    speaker_visuals = parse_hydrogen_speaker_visuals(content)
    speaker_voice_refs = parse_hydrogen_voice_refs(content)

    raw_usage = resp.get("usageMetadata") or {}
    in_tok = int(raw_usage.get("promptTokenCount", 0) or 0)
    out_tok = int(raw_usage.get("candidatesTokenCount", 0) or 0)
    think_tok = int(raw_usage.get("thoughtsTokenCount", 0) or 0)
    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    wall_s = round(time.monotonic() - t0, 2)

    plan_doc = {
        "model_id": model_id,
        "project": project_id,
        "location": location,
        "thinking_level": settings.vertex_thinking_level,
        "wall_s": wall_s,
        "usage": {
            "prompt_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
        },
        "estimated_cost_usd": est_usd,
        "speaker_casting": speaker_casting,
        "speaker_layout": speaker_layout,
        "speaker_visuals": speaker_visuals,
        "speaker_voice_refs": speaker_voice_refs,
        "segments": [s.model_dump() for s in segments],
    }
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_cb:
        log_cb(
            f"Gemini 4 Hydrogen directed {len(segments)} pause-aligned clauses "
            f"({len(speaker_casting)} voice casting profile(s)) in {wall_s:.1f}s "
            f"[in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )

    return DirectorResult(
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_layout=speaker_layout,
        speaker_visuals=speaker_visuals,
        speaker_voice_refs=speaker_voice_refs,
        model_id=model_id,
        usage=plan_doc["usage"],
        estimated_cost_usd=est_usd,
        plan_json_path=plan_path,
    )


