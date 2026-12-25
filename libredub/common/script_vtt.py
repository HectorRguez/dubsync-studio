"""Standard W3C WebVTT dubbing script parser (`dub_script.vtt`).

Encodes all Stage 2 (Director) metadata cleanly inside standard WebVTT `NOTE` blocks so the
same `.vtt` file works natively in DaVinci Resolve, Adobe Premiere Pro, Subtitle Edit, and
plain text editors while carrying everything Stages 3–4 need with zero sidecar JSON:

- Header `NOTE libredub: v1 | src=... | tgt=... | accent=...`
- Per-speaker `NOTE speaker SPEAKER_XX | ref: MM:SS.mmm-MM:SS.mmm, ... | voice: ... | visual: ...`
  (original-audio reference windows decouple voice cloning from any cue timing edits!)
- Per-cue `NOTE source: <original line>` paired directly above `style: ... | energy: ... | vocal: ...`
- Standard `<v SPEAKER_XX>clean dialogue</v>` cues (100% clean subtitle display).
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from pathlib import Path

from libredub.common.speech import strip_vocal_tags
from libredub.types import SpeechSegment

_TIMESTAMP = r"(?:\d{1,2}:)?\d{1,2}:\d{1,2}(?:[.,]\d{1,3})?"
_TIMESTAMP_LINE_RE = re.compile(rf"^(?P<start>{_TIMESTAMP})\s*-->\s*(?P<end>{_TIMESTAMP})(?:\s+[^<]*)?$")
_TIMING = rf"[ \t]*{_TIMESTAMP}[ \t]*-->"
# Loose on purpose: also matches a timing line with a mistyped time or arrow, so that it can be reported
_TIMING_LIKE = r"[^\w\s]?\d\S*[ \t]*(?:-->|(?:[-=–—]+[ \t]*>|→)[ \t]*\d+:)"
_CUE_LINE = rf"[ \t]*(?:<v[.\s]|{_TIMING_LIKE})"
_NOTE_KEY = r"(?i:source|style|energy|vocal)\s*[:=]"
_NUMERIC_ID = r"(?:[ \t]*\d+[ \t]*\n)?"
_HEADER_RE = re.compile(rf"\A(?:(?:```.*)?\s*(?i:WEBVTT).*(?:\n(?!NOTE\b|{_CUE_LINE}).+)*)?")
_BLOCK_BREAK_RE = re.compile(
    rf"""
    \n(?:[ \t]*\n)+(?!NOTE\b|.*</?v\b).+\n(?={_TIMING})                     # blank line and cue id
    | \n{_NUMERIC_ID}(?={_TIMING})                                          # no blank line above a cue
    | \n(?=NOTE\b.*\n(?:(?:NOTE\b|{_NOTE_KEY}).*\n)*{_NUMERIC_ID}{_TIMING}) # or above its note
    | \n(?:[ \t]+\n)+(?=NOTE\b)                                             # line of spaces above a note
    | \n{{2,}}
    """,
    re.VERBOSE,
)
_TIMING_LIKE_RE = re.compile(_TIMING_LIKE)
_CUE_INSIDE_NOTE_RE = re.compile(rf"^(?:NOTE\s+)?{_NOTE_KEY}(?:.*\n)+?{_CUE_LINE}", re.MULTILINE)
_VOICE_TAG_RE = re.compile(r"<v(?:\.[^>\s]+)?\s+([^>]+)>")
_NOTE_CONTINUATION_RE = re.compile(_NOTE_KEY)
_NOTE_START_RE = re.compile(rf"\n(?=NOTE\b|(?i:speaker[\s_]|libredub:)|{_NOTE_KEY})")
_FIELD_BREAK_RE = re.compile(r"\||\n(?=(?:ref|voice|visual|src|source_lang|tgt|target_lang|accent)\s*[:=])", re.IGNORECASE)
_NO_TIMING_ERROR = (
    "Script text needs a timing line like 00:00:01.200 --> 00:00:03.480 directly above it (keep a comment in a NOTE block of its own)"
)
_REF_CLOCK = r"(?:(?:\d{1,2}:)?\d{1,2}:)?\d+"
# After the end of a span, a comma is a decimal mark unless the digits behind it start the next span
_RANGE_RE = re.compile(
    rf"({_REF_CLOCK}(?:[.,]\d+)?)\s*[-–]\s*({_REF_CLOCK}(?:\.\d+|,\d+(?![\d:]|\s*[-–]\s*\d))?)"
)


@dataclass
class DubScriptPlan:
    """Complete Stage 2 plan parsed from a standard WebVTT dubbing script."""

    segments: list[SpeechSegment] = field(default_factory=list)
    source_lang: str = ""
    target_lang: str = ""
    accent: str = ""
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    speaker_ref_windows: dict[str, list[list[float]]] = field(default_factory=dict)


def parse_vtt_timestamp(ts: str) -> float:
    """Parse ``HH:MM:SS.mmm`` (or SRT's ``,mmm``), ``MM:SS.mmm``, or raw float seconds into seconds."""
    seconds = 0.0
    for part in ts.split(":"):
        seconds = seconds * 60.0 + float(part.replace(",", "."))
    return seconds


def _parse_pipe_kv(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in _FIELD_BREAK_RE.split(body):
        key, *value = re.split("[:=]", chunk, maxsplit=1)
        if value:
            out.setdefault(key.strip().lower(), value[0].strip())
    return out


def _parse_ref_ranges(raw: str) -> list[list[float]]:
    windows: list[list[float]] = []
    # A wrapped list goes on after a comma or with another time; any other line below it is a comment
    spans = re.split(r"(?<!,)\n(?!\d+:\d)", raw)[0]
    for m in _RANGE_RE.finditer(spans):
        a = parse_vtt_timestamp(m.group(1))
        b = parse_vtt_timestamp(m.group(2))
        if b <= a:
            raise ValueError(f"`ref:` span {m.group(0)} must end after it starts.")
        windows.append([round(a, 3), round(b, 3)])
    return windows


def _words_and_marks(text: str) -> list[str]:
    """Split a line without its vocal tags, so that lines differing only in spaces around punctuation compare equal."""
    return re.findall(r"\w+|[^\w\s]", strip_vocal_tags(text))


def _read_note(lines: list[str], plan: DubScriptPlan, declared_speakers: set[str], cue_meta: dict[str, str]) -> None:
    """Store header and speaker notes, which may be wrapped, in ``plan`` and any other line in ``cue_meta``."""
    for note in _NOTE_START_RE.split("\n".join(ln.strip() for ln in lines)):
        note = note.removeprefix("NOTE").strip()
        low = note.lower()
        if low.startswith("libredub:"):
            kv = {k: v.split("\n")[0] for k, v in _parse_pipe_kv(note.split(":", 1)[1]).items()}
            plan.source_lang = kv.get("src", kv.get("source_lang", plan.source_lang))
            plan.target_lang = kv.get("tgt", kv.get("target_lang", plan.target_lang))
            plan.accent = kv.get("accent", plan.accent)
        elif low.startswith("speaker "):
            spk_id = re.split(r"[|\n]", note)[0][len("speaker "):].strip()
            if spk_id:
                declared_speakers.add(spk_id)
                kv = _parse_pipe_kv(note)
                if "voice" in kv and kv["voice"]:
                    plan.speaker_casting[spk_id] = kv["voice"].replace("\n", " ")
                if "visual" in kv and kv["visual"]:
                    plan.speaker_visuals[spk_id] = kv["visual"].replace("\n", " ")
                if "ref" in kv and kv["ref"]:
                    plan.speaker_ref_windows[spk_id] = _parse_ref_ranges(kv["ref"])
        else:
            for line in note.split("\n"):
                cue_meta.update(_parse_pipe_kv(line))


def parse_dub_script_vtt(vtt_path: Path) -> DubScriptPlan:
    """Parse a standard WebVTT dubbing script (with or without LibreDub `NOTE` blocks)."""
    raw = html.unescape(vtt_path.read_text(encoding="utf-8-sig"))
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = _HEADER_RE.sub("\n\n", raw)
    blocks = [b.strip() for b in _BLOCK_BREAK_RE.split(raw) if b.strip()]

    plan = DubScriptPlan()
    pending_cue_meta: dict[str, str] = {}
    declared_speakers: set[str] = set()
    bracketed_cues: list[tuple[str, str]] = []
    has_unlabelled_cue = False
    seg_idx = 0

    for block in blocks:
        first_line = block.splitlines()[0].strip()
        if first_line.startswith("STYLE") or first_line.startswith("REGION"):
            continue

        if first_line.startswith("NOTE"):
            if _CUE_INSIDE_NOTE_RE.search(block):
                raise ValueError(f"{_NO_TIMING_ERROR}: {block!r}")
            _read_note(block.splitlines(), plan, declared_speakers, pending_cue_meta)
            continue

        b_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        ts_match = _TIMESTAMP_LINE_RE.match(b_lines[0])
        if ts_match is None:
            if re.search(r"\w", block) and not block.isdecimal():
                raise ValueError(f"{_NO_TIMING_ERROR}: {block!r}")
            continue

        start_s = round(parse_vtt_timestamp(ts_match.group("start")), 3)
        end_s = round(parse_vtt_timestamp(ts_match.group("end")), 3)
        if end_s <= start_s:
            raise ValueError(f"Script cue must end after it starts: {b_lines[0]!r}")

        # Tolerate agent-authored `NOTE ...` lines accidentally placed inside a cue body
        # (below the timestamp) so metadata is parsed instead of spoken aloud by TTS.
        body_lines: list[str] = []
        notes_above: list[str] = []
        notes_below: list[str] = []
        in_note = False
        for ln in b_lines[1:]:
            if _TIMING_LIKE_RE.match(ln):
                raise ValueError(f"{_NO_TIMING_ERROR}: {ln!r}")
            starts_note = ln.startswith("NOTE ") or ln == "NOTE"
            # Below the dialogue, a note goes on to the end of the block unless a voice tag shows speech
            continues_note = _NOTE_CONTINUATION_RE.match(ln) or (body_lines and not re.search(r"</?v\b", ln))
            in_note = starts_note or (in_note and bool(continues_note))
            if not in_note:
                body_lines.append(ln)
            elif body_lines:
                notes_below.append(ln)
            else:
                notes_above.append(ln)
        trailing_meta: dict[str, str] = {}
        _read_note(notes_above, plan, declared_speakers, pending_cue_meta)
        _read_note(notes_below, plan, declared_speakers, trailing_meta)
        # A note below the dialogue is for the next cue when this cue already has one like it
        next_cue_meta: dict[str, str] = {}
        if trailing_meta.keys() & pending_cue_meta.keys():
            next_cue_meta = trailing_meta
        else:
            pending_cue_meta.update(trailing_meta)

        payload_raw = " ".join(body_lines).strip()
        speaker_id = "SPEAKER_00"
        cue_text = payload_raw
        vm = _VOICE_TAG_RE.match(payload_raw)
        if vm:
            speaker_id = vm.group(1).strip() or "SPEAKER_00"
            cue_text = payload_raw[vm.end() :]
        else:
            # Also tolerate `[SPEAKER_00] text` if converted from SRT
            bm = re.match(r"^\[(SPEAKER_\d+|[A-Za-z0-9_-]{2,24})\]\s*(.+)$", payload_raw)
            if bm:
                speaker_id = bm.group(1).strip()
                cue_text = bm.group(2).strip()
                bracketed_cues.append((speaker_id, block))
            elif payload_raw:
                has_unlabelled_cue = True

        if any(not vm or name.strip() != speaker_id for name in _VOICE_TAG_RE.findall(cue_text)):
            raise ValueError(f"Script cue must have one speaker, with its <v> tag at the start of the text: {block!r}")

        cue_text = re.sub(r"</v>\s*$", "", cue_text).strip()
        if not cue_text:
            pending_cue_meta = next_cue_meta
            continue

        # Preserve inline vocal tags ONLY if the human did not alter the clean caption text.
        # Older versions wrote that caption without the French space before ? ! : ;
        vocal_raw = pending_cue_meta.get("vocal", "").strip()
        if vocal_raw and _words_and_marks(vocal_raw) == _words_and_marks(cue_text):
            translated_text = vocal_raw
        else:
            translated_text = cue_text

        source_text = pending_cue_meta.get("source", "").strip() or translated_text
        delivery_style = pending_cue_meta.get("style", "").strip()

        energy_db = 0.0
        raw_energy = pending_cue_meta.get("energy", "").strip().lower().replace("db", "").strip()
        if raw_energy:
            try:
                energy_db = max(-3.0, min(3.0, float(raw_energy)))
            except ValueError:
                energy_db = 0.0

        plan.segments.append(
            SpeechSegment(
                index=seg_idx,
                start=start_s,
                end=end_s,
                text=source_text,
                speaker_id=speaker_id,
                translated_text=translated_text,
                delivery_style=delivery_style,
                energy_offset_db=energy_db,
            )
        )
        seg_idx += 1
        pending_cue_meta = next_cue_meta

    # `[Laughs]` looks like the label `[Alice]`: trust it only if no speaker is declared and every cue has a label
    if declared_speakers or has_unlabelled_cue:
        for name, block in bracketed_cues:
            if not name.startswith("SPEAKER_") and name not in declared_speakers:
                raise ValueError(
                    f"Script cue starts with [{name}], which is not a declared speaker. Write a sound as a vocal tag "
                    f"such as <laugh>, or declare the speaker with NOTE speaker {name}: {block!r}"
                )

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
