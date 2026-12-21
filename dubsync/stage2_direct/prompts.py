"""Stage 2 — Gemini 4 Hydrogen Director prompts (single-pass, global speaker registry, chunked)."""

from __future__ import annotations

from typing import Sequence

from dubsync.stage2_direct.parsing import (
    ALLOWED_VOCAL_TAGS,
    _COMMA_PAUSE_S,
    _FIT_TABLE_SECONDS,
    _LANG_NAMES,
    _SENTENCE_PAUSE_S,
    _SPEECH_PACE,
    _SPEECH_PACE_DEFAULT,
)

def build_timing_rules(target_lang: str, tgt_name: str) -> str:
    """How much text fits in a clause, the per-clause budget, and how to reach it."""
    pace = _SPEECH_PACE.get(target_lang.lower(), _SPEECH_PACE_DEFAULT)
    unit, rate = pace.unit, pace.units_per_s
    short_unit = unit.split(" (")[0]
    comma_units = round(_COMMA_PAUSE_S * rate)
    sentence_units = round(_SENTENCE_PAUSE_S * rate)
    laugh_units = max(1, round(0.55 * rate))
    medium_tag_units = max(1, round(0.40 * rate))
    short_tag_units = max(1, round(0.25 * rate))
    example_s = 2.6
    fit_table = "".join(
        f"    {seconds:.1f}s of speech = {round(seconds * rate)} {short_unit}\n"
        for seconds in _FIT_TABLE_SECONDS
    )
    timed_lines = "".join(f'    {seconds:.1f}s: "{line}"\n' for seconds, line in pace.timed_lines)
    also = f" ({pace.also} per second)" if pace.also else ""
    return (
        "TIMING RULES (each translated clause must take as long to say as the original clause):\n"
        f"- Every dubbing voice speaks {tgt_name} at a natural moderate baseline pace, however fast or slow "
        f"the original speaker is: about {rate:.1f} {unit} per second{also}. So the amount of "
        "text that fits depends only on how long the clause lasts:\n"
        f"{fit_table}"
        + (
            f"- Lines timed on this voice, to show how much {tgt_name} that is:\n{timed_lines}"
            if timed_lines
            else ""
        )
        + "- Pauses and vocal tags use up the clause too. Inside a clause the voice rests about "
        f"{_COMMA_PAUSE_S:.2f}s at each comma (count {comma_units}) and about "
        f"{_SENTENCE_PAUSE_S:.1f}s at each period, question mark or exclamation mark (count "
        f"{sentence_units}). Punctuation at the very end of the clause counts nothing. "
        f"If you include a grounded vocal tag, count it against `syllable_budget`: `<laugh>` = "
        f"{laugh_units}, `<chuckle>`/`<sigh>`/`<gasp>` = {medium_tag_units}, "
        f"`<breath>`/`<short pause>` = {short_tag_units}.\n"
        f"- For every clause set `syllable_budget` = round((end - start) x {rate:.1f}). Example: a "
        f"clause lasting {example_s:.1f}s has a budget of {round(example_s * rate)}.\n"
        f"- Write `translated_text` so that its {short_unit} plus its pause and tag counts land within "
        "10% of `syllable_budget`, and report the total you reached as `translated_syllables`. "
        "Count them; do not estimate from the length of the source text.\n"
        "- Too short is as wrong as too long. When the speaker is slow or draws words out, the "
        "budget is larger than a literal translation: say the same thing the fuller way a native "
        "speaker would (spell out what is implied, keep the connecting words, prefer the longer "
        "everyday wording). When the speaker is fast, the budget is smaller: say it the most "
        "compact natural way.\n"
        "- Do not use filler or hesitation words to reach the budget; write one only where the "
        "speaker says one. Never add facts and never drop meaning. If the budget cannot be met "
        "naturally, get as close as a native speaker plausibly would.\n"
        "- `end` is the instant the last word or trailing vocal reaction (`<laugh>`, `<chuckle>`, `<sigh>`) "
        "of the clause stops sounding, not the start of the next clause, so the budget measures real vocal "
        "activity and not the silence after it.\n"
    )


def _format_acoustic_speech_ruler(
    windows: Sequence[tuple[float, float]] | None,
    *,
    offset_s: float = 0.0,
    max_dur_s: float | None = None,
) -> str:
    """Format Stage 1 clean-vocal speech windows as a grounded input timeline ruler for Hydrogen."""
    if not windows:
        return ""
    local_wins: list[tuple[float, float]] = []
    for a, b in windows:
        la = max(0.0, float(a) - float(offset_s))
        lb = float(b) - float(offset_s)
        if max_dur_s is not None:
            lb = min(float(max_dur_s), lb)
        if lb - la >= 0.20:
            local_wins.append((round(la, 2), round(lb, 2)))
    if not local_wins:
        return ""
    lines = "\n".join(f"  - {a:.2f}s – {b:.2f}s ({b - a:.2f}s)" for a, b in local_wins)
    return (
        "ACOUSTIC VOCAL TIMELINE GUIDE (measured from the isolated vocal stem; long gaps between windows "
        "are typically music/SFX without speech):\n"
        f"{lines}\n"
        "Use this timeline as a grounded timestamp guide for `start`, `end`, and `syllable_budget` so speech "
        "stays tightly synced to actual vocal activity and avoids music-only gaps. You may split long windows "
        "internally at pauses or speaker turns and keep genuine overlaps. If you hear or see a quiet vocal "
        "reaction (such as a soft `<chuckle>`, `<laugh>`, `<sigh>`, or `<gasp>`) trailing right after a line "
        "slightly past a window edge, extend `end` to cover it and attach the tag to that clause rather than "
        "dropping the reaction.\n\n"
    )


def build_hydrogen_director_prompt(
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    acoustic_speech_windows: Sequence[tuple[float, float]] | None = None,
) -> str:
    """Build the native video+audio direction prompt for Gemini 4 Hydrogen."""
    ruler_prefix = _format_acoustic_speech_ruler(acoustic_speech_windows)
    src_name = _LANG_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    cleaned_style = accent_style_prompt.strip()

    speaker_rule = (
        "- Multi-speaker mode: identify EVERY distinct speaker (`SPEAKER_00`, `SPEAKER_01`, "
        "`SPEAKER_02`, ..., as many as appear — never merge two people into one ID!) using BOTH "
        "visual lip movement and voice timbre. Emit a top-level `speaker_layout` map giving each "
        "speaker's typical horizontal seat position in `[0.0, 1.0]` (`0.0` = far left, `0.5` = "
        "center, `1.0` = far right) when multiple speakers share a wide shot. On EVERY segment, emit "
        "`speaker_x`: the speaking person's horizontal face center in `[0.0, 1.0]` if their face is "
        "visible on camera during that turn (e.g. `0.50` in a single-person close-up, or `0.16`/`0.50`/"
        "`0.85` in a 3-host wide shot), or `null` if they speak off-camera while the video shows only "
        "a listener or B-roll. Also keep `speaker_slot` (`left` if on left side, `right` if on right "
        "side) consistent per speaker.\n"
        "- ACCURATE TIMING & TRUE SIMULTANEOUS OVERLAPS: Give exact `0.05s`-precision `start` and "
        "`end` timestamps tightly synced to the actual spoken audio onset/offset and camera cuts — "
        "NEVER round timestamps to a coarse `.00`/`.50s` grid. When two or more speakers genuinely "
        "overlap (banter, laughter, quick agreements like `'Yeah!'`, `'Exacto'`, `'Right'`, or "
        "interruptions), emit BOTH turns with their TRUE overlapping `start`/`end` timestamps "
        "(`next.start < prev.end`) instead of serializing them end-to-end or dropping simultaneous "
        "reactions. Keep short backchannels tightly bounded to when the word actually ends (~0.30-0.65s) "
        "so they never leave awkward dead air before the next line.\n"
        if multi_speaker
        else (
            "- Single-speaker mode: keep `speaker_id` = `SPEAKER_00`, `speaker_slot` = `auto`, and "
            "`speaker_x` = `0.50` (or `null` during pure off-camera B-roll) for all turns. Give exact "
            "`0.05s`-precision `start` and `end` timestamps tightly synced to speech onset/offset.\n"
        )
    )
    style_rule = (
        f"- Follow this custom dialect, idiom, and delivery guidance closely: {cleaned_style}\n"
        if cleaned_style
        else ""
    )

    # Keep the schema example consistent with the budget rule: its clause runs 0.10s-2.35s.
    pace = _SPEECH_PACE.get(target_lang.lower(), _SPEECH_PACE_DEFAULT)
    example_budget = round(2.25 * pace.units_per_s)

    casting_rule = (
        "- For `speaker_casting`, act like a theatrical dubbing director casting a **character-fitting "
        f"native {accent} voice actor** for each speaker. First extract each speaker's true vocal "
        "personality and style from the source video and audio — their approximate age, gender, "
        "natural energy, warmth vs. grit, gravitas, humor, and overall timbre vibe — so even though "
        "each voice is a fresh native actor (not a literal acoustic clone), it still feels unmistakably "
        "like the same person on screen. "
        + (
            "CRITICAL FOR MULTI-SPEAKER ENSEMBLES (2+ speakers): ALWAYS strictly match every speaker's "
            "TRUE observed gender AND natural baseline pitch register from the video and audio (male "
            "speaker -> explicitly `'Adult male'`; female speaker -> explicitly `'Adult female'`; NEVER "
            "switch gender, NEVER use female registers like `'alto'`/`'soprano'` for a male speaker, and "
            "NEVER push a lower/baritone speaker artificially up to a high tenor just for contrast!). "
            "Keep each speaker faithful to their real pitch register and distinguish same-gender speakers "
            "primarily through their actual observed vocal texture/timbre (warm/smooth vs. gravelly/raspy "
            "vs. crisp/clear), age, and persona. "
            if multi_speaker
            else ""
        )
        + "Do not describe how fast they speak: baseline cadence is handled by the timing rules.\n"
    )

    return ruler_prefix + (
        "Watch this video carefully (both visual lip movement and audio voices).\n"
        f"Transcribe every spoken turn in exact chronological order from {src_name}, give exact "
        "decimal `start` and `end` timestamps in seconds, cast each speaker's voice once in "
        "English for Vertex TTS Voice Design, and adapt each turn into natural, idiomatic spoken "
        f"{tgt_name} tailored for {accent}.\n"
        "CRITICAL DUBBING RULES:\n"
        f"{speaker_rule}"
        "- Keep continuous thoughts and sentences intact: ONLY start a new segment on a speaker "
        "change, a real audible pause/breath (>= 0.35s), or a clean sentence boundary ('.', '!', '?') "
        "when a monologue exceeds ~12s. NEVER split mid-sentence across tiny 0.00-0.30s gaps "
        "(cutting mid-phrase breaks vocal continuity and pitch).\n"
        f"{casting_rule}"
        "- For `speaker_visuals`, emit a short, unmistakable visual appearance description for each "
        "speaker in English (clothing color/style, hair/beard, gender/age, glasses, or distinctive props "
        "like a red jacket or cybernetic eye implant) so downstream face routing never confuses the "
        "speaker with a silent bystander standing nearby.\n"
        "- For `speaker_voice_refs`, choose ONE ideal `[start_s, end_s]` reference clip (1.5-8.5s) per "
        "speaker for voice timbre cloning. Pick a complete, uninterrupted phrase or sentence spoken in "
        "that speaker's normal, natural, unstrained baseline voice — ZERO overlapping speakers, ZERO "
        "screaming/shouting/laughter, ZERO walkie-talkie/radio distortion, and clean silence boundaries "
        "(never cut mid-word).\n"
        "- For every segment, emit `delivery_style`: a concise plain-language English stage direction "
        "(2-8 words) directly driving Fish Audio Drama 3's vocal acting, emotion, and intensity as seen "
        "and heard in that moment (e.g., `'Warm, amused podcast banter'`, `'Intense, hyped-up shouting'`, "
        "`'Calm, focused tactical report'`, `'Dry deadpan skepticism'`, `'Soft, heartfelt vulnerability'`). "
        "Hold the SAME `delivery_style` across consecutive segments by the same speaker whenever their "
        "mood has not genuinely shifted; only change `delivery_style` at a real emotional beat or speaker "
        "switch — never mid-sentence. Focus strictly on emotion and vocal attitude — NEVER put tempo/speed "
        "instructions (`'slowly'`, `'fast'`, `'drawn out'`) in `delivery_style`, because tempo overrides "
        "break `syllable_budget`.\n"
        "- Use clean spoken punctuation (`¿?`, `¡!`, commas, periods). NEVER put `[square bracket]` cues "
        "or trailing `...` ellipses inside `translated_text`. ALWAYS preserve genuine audible or visible "
        "non-verbal vocalizations from the source video/audio using these exact English angle-bracket tags "
        "at their true position inside `translated_text`: standalone `<laugh>`, `<chuckle>`, `<sigh>`, "
        "`<gasp>`, `<breath>`, `<short pause>`, plus paired word-level `<whisper>...</whisper>` or "
        "`<emphasis>...</emphasis>` (translated natively to Fish Audio Drama 3 control tags). For example, "
        "if a speaker laughs or chuckles right after delivering a line, end `translated_text` with `<laugh>` "
        "or `<chuckle>` and budget time for it — NEVER erase a real laugh by stretching dialogue words across "
        "its duration. Only tag genuine reactions actually heard or seen in the source.\n"
        "- Emit `energy_offset_db` in `[-2.0, 2.0]` (e.g. `0.0` normal, `-1.5` quiet backchannel, "
        "`+1.5` emphatic).\n"
        f"{style_rule}"
        f"{build_timing_rules(target_lang, tgt_name)}"
        "Output ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "speaker_casting": {\n'
        '    "SPEAKER_00": "Adult male, early 30s, deep warm resonant baritone, charismatic storyteller, authentic native speaker..."\n'
        "  },\n"
        '  "speaker_visuals": {\n'
        '    "SPEAKER_00": "Man in dark blazer with short brown hair and glasses"\n'
        "  },\n"
        '  "speaker_voice_refs": {\n'
        '    "SPEAKER_00": [0.25, 6.40]\n'
        "  },\n"
        '  "speaker_layout": {\n'
        '    "SPEAKER_00": 0.18\n'
        "  },\n"
        '  "segments": [\n'
        "    {\n"
        '      "index": 0,\n'
        '      "speaker_id": "SPEAKER_00",\n'
        '      "speaker_slot": "left",\n'
        '      "speaker_x": 0.18,\n'
        '      "start": 0.10,\n'
        '      "end": 2.35,\n'
        '      "source_text": "...",\n'
        f'      "syllable_budget": {example_budget},\n'
        '      "translated_text": "...",\n'
        f'      "translated_syllables": {example_budget},\n'
        '      "delivery_style": "Warm, engaged conversational storytelling",\n'
        '      "energy_offset_db": 0.0\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def build_global_speaker_registry_prompt(
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
) -> str:
    """Prompt for Fast Global Speaker Pass (Step 2A): establishes canonical speaker IDs, visuals, layout & casting."""
    src_name = _LANG_NAMES.get(source_lang.lower(), source_lang)
    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    cleaned_style = accent_style_prompt.strip()
    style_note = (
        f"- Incorporate this custom dialect/style guidance into the voice casting: {cleaned_style}\n"
        if cleaned_style
        else ""
    )
    return (
        "Watch and listen to this entire video to create the CANONICAL GLOBAL SPEAKER REGISTRY "
        "used to synchronize multiple parallel translation workers.\n"
        f"Source spoken language: {src_name}. Target dubbing language: {tgt_name} ({accent}).\n\n"
        "RULES:\n"
        "- Identify EVERY distinct human speaker who talks anywhere in the video (`SPEAKER_00`, "
        "`SPEAKER_01`, `SPEAKER_02`, ..., in order of first appearance). NEVER merge two distinct "
        "people into one speaker ID, and NEVER split one person into two IDs.\n"
        "- For each speaker emit:\n"
        "  1. `speaker_layout`: typical wide-shot horizontal face center in `[0.0, 1.0]` (`0.0` = far left, "
        "`0.5` = center, `1.0` = far right).\n"
        "  2. `speaker_slots`: `'left'` if typically on left side (`< 0.50`), else `'right'`.\n"
        "  3. `speaker_visuals`: a crisp, unmistakable visual + vocal fingerprint (gender, age, hair/beard/"
        "glasses, clothing color/type, studio seat/background side, and original voice timbre) so an "
        "independent worker viewing ANY 30-second slice of this video identifies the EXACT same `SPEAKER_XX` "
        "with 100% accuracy.\n"
        "  4. `speaker_casting`: theatrical dubbing voice-actor casting prompt in English for a "
        f"character-fitting native {accent} voice actor (explicit gender, age, pitch register, warmth "
        "vs. grit, gravitas, humor, timbre). STRICT GENDER LOCK: ALWAYS strictly match each speaker's "
        "TRUE gender seen and heard in the video (every male speaker MUST start with `'Adult male'` "
        "and use male registers like bass/baritone/tenor; every female speaker MUST start with "
        "`'Adult female'` — NEVER cast a female voice or use `'alto'`/`'soprano'` for a male speaker!). "
        "CRITICAL: ALWAYS match each speaker's TRUE observed baseline pitch register (never artificially "
        "push a deep/baritone speaker up to a high tenor just for contrast); differentiate same-gender "
        "speakers through their true observed timbre/texture (warm/smooth vs. gravelly/raspy), age, and "
        "persona. Do not describe how fast they speak.\n"
        "  5. `speaker_anchor_spans`: for EVERY speaker, scan the ENTIRE video from `0s` through the very end "
        "(including the middle and second half!) and pick ONE 100% PURE `[start_s, end_s]` window (2.0–3.0s long) "
        "where **ONLY that single speaker** talks with ZERO other voices or overlapping tails! "
        "CRITICAL: ALWAYS pick a SOLO CLOSE-UP shot (only 1 person on screen filling the frame) whenever that "
        "speaker has one anywhere in the video — start 0.3s AFTER the shot cut so the previous speaker's last "
        "syllable never leaks into the clip! NEVER pick a multi-person wide shot or rapid banter exchange if a "
        "solo close-up exists for that speaker!\n"
        "  6. `speaker_voice_refs`: for EVERY speaker, pick ONE ideal `[start_s, end_s]` reference clip "
        "(1.5–8.5s) for voice timbre cloning — a complete, uninterrupted phrase or sentence spoken in that "
        "speaker's normal, natural, unstrained baseline voice with ZERO overlapping voices, ZERO screaming/"
        "shouting/laughter, ZERO radio/walkie-talkie distortion, and clean phrase boundaries (never mid-word).\n"
        "  7. `needs_high_fps`: boolean — `true` if there are 3+ speakers OR multi-person wide shots "
        "with rapid turn-taking / overlapping banter (where higher spatial detail helps lip-motion attribution), "
        "else `false` (e.g., clean 2-speaker close-up interview cuts).\n"
        "  8. `high_detail_spans`: list of `[start_s, end_s]` time windows where 2+ speakers actively "
        "banter or overlap inside a multi-person wide shot (so only those hard banter chunks use high "
        "visual detail, while single-speaker narration / close-up sections stay fast and lean; `[]` if none).\n"
        f"{style_note}"
        "- Do NOT transcribe or translate any dialogue in this step.\n\n"
        "Output ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "speaker_layout": {"SPEAKER_00": 0.16, "SPEAKER_01": 0.85},\n'
        '  "speaker_slots": {"SPEAKER_00": "left", "SPEAKER_01": "right"},\n'
        '  "speaker_visuals": {\n'
        '    "SPEAKER_00": "Adult male, early 30s, beard, gray hoodie, seated far left (x=0.16) in wide shots, warm deep voice",\n'
        '    "SPEAKER_01": "Adult male, late 30s, glasses, navy jacket, seated far right (x=0.85), bright energetic voice"\n'
        "  },\n"
        '  "speaker_casting": {\n'
        '    "SPEAKER_00": "Adult male, early 30s, deep resonant baritone with subtle warmth, relaxed dry humor, authentic native speaker...",\n'
        '    "SPEAKER_01": "Adult male, late 30s, brighter crisp mid-tenor, energetic articulation, charismatic warmth, authentic native speaker..."\n'
        "  },\n"
        '  "speaker_anchor_spans": {"SPEAKER_00": [12.5, 15.0], "SPEAKER_01": [35.0, 38.0]},\n'
        '  "speaker_voice_refs": {"SPEAKER_00": [10.2, 16.4], "SPEAKER_01": [33.5, 39.8]},\n'
        '  "needs_high_fps": false,\n'
        '  "high_detail_spans": []\n'
        "}"
    )


def build_chunked_director_prompt(
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
    chunk_index: int,
    num_chunks: int,
    chunk_start_s: float,
    chunk_end_s: float,
    speaker_registry: dict | None = None,
    has_audio_visual_anchors: bool = False,
    high_fps_mode: bool = False,
    acoustic_speech_windows: Sequence[tuple[float, float]] | None = None,
) -> str:
    """Build a chunk-scoped Hydrogen Director prompt locked to the Global Speaker Registry."""
    base = build_hydrogen_director_prompt(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
    )
    chunk_dur_s = max(0.25, float(chunk_end_s) - float(chunk_start_s))
    chunk_ruler = _format_acoustic_speech_ruler(
        acoustic_speech_windows,
        offset_s=float(chunk_start_s),
        max_dur_s=chunk_dur_s,
    )
    # Keep syllable_budget accuracy while avoiding verbose syllable-by-syllable CoT scratchwork
    # (cuts hidden thinking tokens ~60% per chunk; Stage 3 closed-loop feedback refines outliers).
    base = base.replace(
        "Count them; do not estimate from the length of the source text.",
        "Estimate naturally in one pass without verbose syllable-by-syllable hyphenation scratchwork in your reasoning.",
    )
    chunk_dur = round(max(0.25, chunk_end_s - chunk_start_s), 2)
    lines = [
        f"PARALLEL CHUNK CONTEXT (Chunk {chunk_index + 1} of {num_chunks}, "
        f"full video {chunk_start_s:.2f}s–{chunk_end_s:.2f}s, clip duration {chunk_dur:.2f}s):",
        f"- Emit ALL `start` and `end` timestamps RELATIVE TO THE TARGET CHUNK CLIP (`0.00` to `{chunk_dur:.2f}` seconds).",
        "- Transcribe and adapt EVERY spoken utterance from `0.00s` through the very end of the target chunk without skipping the first or last words.",
    ]
    if has_audio_visual_anchors:
        lines.append(
            "- AUDIO-VISUAL SPEAKER REFERENCE CLIPS ATTACHED ABOVE: The short labeled video clips BEFORE the target "
            "chunk are REFERENCE EXAMPLES ONLY so you hear each speaker's exact voice timbre and see their face. "
            "NEVER transcribe or translate the reference clips — transcribe ONLY the final TARGET CHUNK clip, "
            "matching EVERY utterance strictly by BOTH voice timbre and lip/mouth movement to the exact `SPEAKER_XX` "
            "reference clip! Do NOT let a silent listener's hand gesture or head nod fool you into reassigning the speaker."
        )
    if multi_speaker and speaker_registry:
        layout = speaker_registry.get("speaker_layout") or {}
        slots = speaker_registry.get("speaker_slots") or {}
        visuals = speaker_registry.get("speaker_visuals") or {}
        casting = speaker_registry.get("speaker_casting") or {}
        all_spks = sorted(set(layout.keys()) | set(visuals.keys()) | set(casting.keys()))
        if all_spks:
            lines.append(
                "- LOCKED CANONICAL SPEAKER REGISTRY (MANDATORY — NEVER swap IDs or invent new speaker IDs!):"
            )
            for spk in all_spks:
                sx = layout.get(spk)
                sl = slots.get(spk, "left" if (sx is not None and float(sx) < 0.5) else "right")
                vis = str(visuals.get(spk) or casting.get(spk) or "").strip()
                sx_note = f"seat_x={float(sx):.2f}, " if sx is not None else ""
                lines.append(f"  * `{spk}` ({sx_note}speaker_slot=`{sl}`): {vis}")
            lines.append(
                "- Use ONLY the exact `SPEAKER_XX` IDs listed above. "
                "If a speaker from the registry does not speak during this chunk, simply omit them from `segments`. "
                "You may leave top-level `speaker_casting` and `speaker_visuals` empty `{}` because they are already locked globally."
            )
    elif not multi_speaker and chunk_index > 0:
        lines.append(
            "- Single-speaker chunk: keep `speaker_id` = `SPEAKER_00`, `speaker_slot` = `auto`. "
            "You may leave `speaker_casting` empty `{}`."
        )
    if high_fps_mode and multi_speaker:
        lines.append(
            "- Output compact minified single-line JSON (no indentation or extra whitespace). "
            "Carefully verify every turn's voice timbre + mouth motion against the speaker references before emitting `speaker_id`."
        )
    else:
        lines.append(
            "- Output compact minified single-line JSON (no indentation or extra whitespace) and keep internal thinking under 80 words total."
        )
    header = "\n".join(lines) + "\n\n" + chunk_ruler
    return header + base

