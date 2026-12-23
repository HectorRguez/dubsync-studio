"""Standard W3C WebVTT dubbing script writer & parser (`dub_script.vtt`).

Encodes all Stage 2 (Director) metadata cleanly inside standard WebVTT `NOTE` blocks so the
same `.vtt` file works natively in DaVinci Resolve, Adobe Premiere Pro, Subtitle Edit, and
plain text editors while carrying everything Stages 3–5 need with zero sidecar JSON:

- Header `NOTE libredub: v1 | src=... | tgt=... | accent=...`
- Per-speaker `NOTE speaker SPEAKER_XX | ref: MM:SS.mmm-MM:SS.mmm, ... | voice: ... | visual: ...`
  (original-audio reference windows decouple voice cloning from any cue timing edits!)
- Per-cue `NOTE source: <original line>` paired directly above `style: ... | energy: ... | slot: ... | vocal: ...`
- Standard `<v SPEAKER_XX>clean dialogue</v>` cues (100% clean subtitle display).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from libredub.common.subtitles import _clean_text, format_vtt_timestamp
from libredub.types import FaceSlot, SpeechSegment

_TIMESTAMP_LINE_RE = re.compile(
    r"^(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{1,2}\.\d{1,3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{1,2}\.\d{1,3})(?:\s+.*)?$"
)
_VOICE_TAG_RE = re.compile(r"^<v(?:\.[^>\s]+)?\s+([^>]+)>(.*?)(?:</v>)?$", re.S)
_RANGE_RE = re.compile(
    r"((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d{1,3})?|\d+(?:\.\d+)?)\s*-\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d{1,3})?|\d+(?:\.\d+)?)"
)


@dataclass
class DubScriptPlan:
    """Complete Stage 2 plan parsed from a standard WebVTT dubbing script."""

    segments: list[SpeechSegment] = field(default_factory=list)
    source_lang: str = ""
    target_lang: str = ""
    accent: str = ""
    accent_style_prompt: str = ""
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    speaker_ref_windows: dict[str, list[list[float]]] = field(default_factory=dict)


def parse_vtt_timestamp(ts: str) -> float:
    """Parse ``HH:MM:SS.mmm``, ``MM:SS.mmm``, or raw float seconds into seconds."""
    s = ts.strip().replace(",", ".")
    if ":" not in s:
        return max(0.0, float(s))
    parts = s.split(":")
    if len(parts) == 2:
        mins, secs = parts
        return max(0.0, int(mins) * 60.0 + float(secs))
    if len(parts) == 3:
        hrs, mins, secs = parts
        return max(0.0, int(hrs) * 3600.0 + int(mins) * 60.0 + float(secs))
    raise ValueError(f"Invalid WebVTT timestamp: {ts!r}")


def _format_ref_ts(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def _escape_note_val(val: str) -> str:
    return re.sub(r"\s+", " ", str(val or "").replace("|", "/")).strip()


def _parse_pipe_kv(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in body.split("|"):
        part = chunk.strip()
        if not part:
            continue
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.strip()
        elif "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _parse_ref_ranges(raw: str) -> list[list[float]]:
    windows: list[list[float]] = []
    for m in _RANGE_RE.finditer(raw):
        try:
            a = parse_vtt_timestamp(m.group(1))
            b = parse_vtt_timestamp(m.group(2))
        except ValueError:
            continue
        if b > a + 0.05:
            windows.append([round(a, 3), round(b, 3)])
    return windows


def write_dub_script_vtt(
    output_path: Path,
    segments: Sequence[SpeechSegment],
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    speaker_casting: Mapping[str, str] | None = None,
    speaker_visuals: Mapping[str, str] | None = None,
    speaker_ref_windows: Mapping[str, Sequence[Sequence[float]]] | None = None,
) -> Path:
    """Write a W3C-valid WebVTT dubbing script containing all Stage 2 plan metadata in `NOTE` blocks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    casting = dict(speaker_casting or {})
    visuals = dict(speaker_visuals or {})
    refs = dict(speaker_ref_windows or {})

    lines: list[str] = ["WEBVTT", ""]

    hdr_parts = [
        "libredub: v1",
        f"src={_escape_note_val(source_lang)}",
        f"tgt={_escape_note_val(target_lang)}",
        f"accent={_escape_note_val(accent)}",
    ]
    if accent_style_prompt.strip():
        hdr_parts.append(f"accent_style={_escape_note_val(accent_style_prompt)}")
    lines.append("NOTE " + " | ".join(hdr_parts))
    lines.append("")

    # Deterministic speaker order across casting, visuals, refs, and segments
    spk_order: list[str] = []
    for spk in (
        list(casting.keys())
        + list(visuals.keys())
        + list(refs.keys())
        + [s.speaker_id for s in segments]
    ):
        spk_s = str(spk or "").strip()
        if spk_s and spk_s not in spk_order:
            spk_order.append(spk_s)

    if spk_order:
        for spk in spk_order:
            parts = [f"speaker {spk}"]
            win_list = refs.get(spk) or []
            if win_list:
                formatted = ", ".join(
                    f"{_format_ref_ts(float(w[0]))}-{_format_ref_ts(float(w[1]))}"
                    for w in win_list
                    if len(w) >= 2 and float(w[1]) > float(w[0])
                )
                if formatted:
                    parts.append(f"ref: {formatted}")
            if casting.get(spk):
                parts.append(f"voice: {_escape_note_val(casting[spk])}")
            if visuals.get(spk):
                parts.append(f"visual: {_escape_note_val(visuals[spk])}")
            lines.append("NOTE " + " | ".join(parts))
        lines.append("")

    for idx, seg in enumerate(segments, start=1):
        raw_target = (seg.translated_text if seg.translated_text is not None else seg.text).strip()
        clean_target = _clean_text(raw_target) or raw_target
        source_line = _escape_note_val(seg.text) if (seg.text or "").strip() else ""
        meta_parts: list[str] = []
        if (seg.delivery_style or "").strip():
            meta_parts.append(f"style: {_escape_note_val(seg.delivery_style)}")
        if abs(float(seg.energy_offset_db or 0.0)) >= 0.05:
            meta_parts.append(f"energy: {float(seg.energy_offset_db):+.1f}dB")
        if seg.speaker_slot in ("left", "right"):
            meta_parts.append(f"slot: {seg.speaker_slot}")
        if raw_target != clean_target and "<" in raw_target:
            meta_parts.append(f"vocal: {_escape_note_val(raw_target)}")

        if source_line and meta_parts:
            lines.append(f"NOTE source: {source_line}")
            lines.append(" | ".join(meta_parts))
            lines.append("")
        elif source_line:
            lines.append(f"NOTE source: {source_line}")
            lines.append("")
        elif meta_parts:
            lines.append("NOTE " + " | ".join(meta_parts))
            lines.append("")

        lines.append(str(idx))
        lines.append(f"{format_vtt_timestamp(seg.start)} --> {format_vtt_timestamp(seg.end)}")
        spk = (seg.speaker_id or "SPEAKER_00").strip()
        lines.append(f"<v {spk}>{clean_target}</v>")
        lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path


def parse_dub_script_vtt(vtt_path: Path) -> DubScriptPlan:
    """Parse a standard WebVTT dubbing script (with or without LibreDub `NOTE` blocks)."""
    raw = vtt_path.read_text(encoding="utf-8-sig")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in re.split(r"\n{2,}", raw) if b.strip()]

    plan = DubScriptPlan()
    pending_cue_meta: dict[str, str] = {}
    seg_idx = 0

    for block in blocks:
        first_line = block.splitlines()[0].strip()
        if first_line.upper().startswith("WEBVTT"):
            continue
        if first_line.startswith("STYLE") or first_line.startswith("REGION"):
            continue

        if first_line.startswith("NOTE"):
            note_lines = block.splitlines()
            for nline in note_lines:
                nl = nline.strip()
                if not nl:
                    continue
                if nl.startswith("NOTE"):
                    nl = nl[4:].strip()
                if not nl:
                    continue
                low = nl.lower()
                if low.startswith(("libredub:", "dubsync:")):
                    rest = nl.split(":", 1)[1].strip()
                    rest_low = rest.lower()
                    # Also accept legacy/alternate single-speaker lines like:
                    #   NOTE libredub: speaker_casting SPEAKER_00=...
                    #   NOTE libredub: speaker_visuals SPEAKER_00=...
                    #   NOTE libredub: speaker_ref_windows SPEAKER_00=0.85-2.50, 8.90-10.75
                    alt_m = re.match(
                        r"^(speaker_casting|speaker_visuals|speaker_ref_windows)\s+([A-Za-z0-9_-]+)\s*[=:]\s*(.+)$",
                        rest,
                        flags=re.IGNORECASE,
                    )
                    if alt_m:
                        kind, spk_id, val = alt_m.group(1).lower(), alt_m.group(2).strip(), alt_m.group(3).strip()
                        if kind == "speaker_casting" and val:
                            plan.speaker_casting[spk_id] = val
                        elif kind == "speaker_visuals" and val:
                            plan.speaker_visuals[spk_id] = val
                        elif kind == "speaker_ref_windows" and val:
                            parsed_refs = _parse_ref_ranges(val)
                            if parsed_refs:
                                plan.speaker_ref_windows[spk_id] = parsed_refs
                    elif rest_low:
                        kv = _parse_pipe_kv(rest)
                        plan.source_lang = kv.get("src", kv.get("source_lang", plan.source_lang))
                        plan.target_lang = kv.get("tgt", kv.get("target_lang", plan.target_lang))
                        plan.accent = kv.get("accent", plan.accent)
                        plan.accent_style_prompt = kv.get("accent_style", plan.accent_style_prompt)
                elif low.startswith("speaker "):
                    parts = [p.strip() for p in nl.split("|")]
                    spk_id = parts[0][len("speaker "):].strip()
                    if spk_id:
                        kv = _parse_pipe_kv(" | ".join(parts[1:]))
                        if "voice" in kv and kv["voice"]:
                            plan.speaker_casting[spk_id] = kv["voice"]
                        if "visual" in kv and kv["visual"]:
                            plan.speaker_visuals[spk_id] = kv["visual"]
                        if "ref" in kv and kv["ref"]:
                            parsed_refs = _parse_ref_ranges(kv["ref"])
                            if parsed_refs:
                                plan.speaker_ref_windows[spk_id] = parsed_refs
                else:
                    kv = _parse_pipe_kv(nl)
                    if "src" in kv and "source" not in kv:
                        kv["source"] = kv["src"]
                    for key in ("source", "style", "cues", "energy", "slot", "vocal"):
                        if key in kv:
                            pending_cue_meta[key] = kv[key]
            continue

        # Parse cue block
        b_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        ts_idx = -1
        ts_match = None
        for i, ln in enumerate(b_lines):
            m = _TIMESTAMP_LINE_RE.match(ln)
            if m:
                ts_idx = i
                ts_match = m
                break
        if ts_match is None:
            pending_cue_meta.clear()
            continue

        start_s = round(parse_vtt_timestamp(ts_match.group("start")), 3)
        end_s = round(parse_vtt_timestamp(ts_match.group("end")), 3)
        if end_s <= start_s:
            end_s = round(start_s + 0.05, 3)

        # Tolerate agent-authored `NOTE ...` lines accidentally placed inside a cue body
        # (below the timestamp) so metadata is parsed instead of spoken aloud by TTS.
        body_lines: list[str] = []
        for ln in b_lines[ts_idx + 1 :]:
            if ln.startswith("NOTE ") or ln == "NOTE":
                kv = _parse_pipe_kv(ln[4:].strip())
                if "src" in kv and "source" not in kv:
                    kv["source"] = kv["src"]
                for key in ("source", "style", "cues", "energy", "slot", "vocal"):
                    if key in kv:
                        pending_cue_meta[key] = kv[key]
                continue
            body_lines.append(ln)

        payload_raw = " ".join(body_lines).strip()
        speaker_id = "SPEAKER_00"
        cue_text = payload_raw
        vm = _VOICE_TAG_RE.match(payload_raw)
        if vm:
            speaker_id = vm.group(1).strip() or "SPEAKER_00"
            cue_text = vm.group(2).strip()
        else:
            # Also tolerate `[SPEAKER_00] text` if converted from SRT
            bm = re.match(r"^\[(SPEAKER_\d+|[A-Za-z0-9_-]{2,24})\]\s*(.+)$", payload_raw)
            if bm:
                speaker_id = bm.group(1).strip()
                cue_text = bm.group(2).strip()

        cue_text = re.sub(r"</v>\s*$", "", cue_text).strip()
        if not cue_text:
            pending_cue_meta.clear()
            continue

        # Preserve inline vocal tags ONLY if the human did not alter the clean caption text
        vocal_raw = pending_cue_meta.get("vocal", "").strip()
        if vocal_raw and _clean_text(vocal_raw) == _clean_text(cue_text):
            translated_text = vocal_raw
        else:
            translated_text = cue_text

        source_text = pending_cue_meta.get("source", "").strip() or translated_text
        delivery_style = (pending_cue_meta.get("style") or pending_cue_meta.get("cues") or "").strip()

        energy_db = 0.0
        raw_energy = pending_cue_meta.get("energy", "").strip().lower().replace("db", "").strip()
        if raw_energy:
            try:
                energy_db = max(-3.0, min(3.0, float(raw_energy)))
            except ValueError:
                energy_db = 0.0

        raw_slot = pending_cue_meta.get("slot", "").strip().lower()
        speaker_slot: FaceSlot = raw_slot if raw_slot in ("left", "right") else "auto"

        plan.segments.append(
            SpeechSegment(
                index=seg_idx,
                start=start_s,
                end=end_s,
                text=source_text,
                speaker_id=speaker_id,
                speaker_slot=speaker_slot,
                translated_text=translated_text,
                delivery_style=delivery_style,
                energy_offset_db=energy_db,
            )
        )
        seg_idx += 1
        pending_cue_meta.clear()

    return plan


def hash_voice_job(
    speaker_id: str,
    text: str,
    delivery_style: str,
    ref_wav_sha256: str,
) -> str:
    """Stable short cache key for an individual Stage 3 Drama 3 synthesis batch."""
    h = hashlib.sha256()
    h.update(f"{speaker_id}\x1f{text.strip()}\x1f{delivery_style.strip()}\x1f{ref_wav_sha256}".encode("utf-8"))
    return h.hexdigest()[:20]
