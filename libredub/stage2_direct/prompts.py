"""Stage 2 — The Gemini 4 Hydrogen Director prompt."""

from __future__ import annotations

from typing import Sequence

from libredub.stage2_direct.parsing import (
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


def _format_acoustic_speech_ruler(windows: Sequence[tuple[float, float]] | None) -> str:
    """Format Stage 1 clean-vocal speech windows as a grounded input timeline ruler for Hydrogen."""
    if not windows:
        return ""
    local_wins = [(max(0.0, float(a)), float(b)) for a, b in windows if float(b) - max(0.0, float(a)) >= 0.20]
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
        "Output ONLY compact minified single-line JSON (no indentation or line breaks) matching this exact schema:\n"
        '{"speaker_casting":{"SPEAKER_00":"Adult male, early 30s, deep warm resonant baritone, charismatic '
        'storyteller, authentic native speaker..."},'
        '"speaker_visuals":{"SPEAKER_00":"Man in dark blazer with short brown hair and glasses"},'
        '"speaker_voice_refs":{"SPEAKER_00":[0.25,6.40]},'
        '"speaker_layout":{"SPEAKER_00":0.18},'
        '"segments":[{"speaker_id":"SPEAKER_00","speaker_slot":"left","speaker_x":0.18,"start":0.10,"end":2.35,'
        f'"source_text":"...","syllable_budget":{example_budget},"translated_text":"...",'
        f'"translated_syllables":{example_budget},'
        '"delivery_style":"Warm, engaged conversational storytelling","energy_offset_db":0.0}]}'
    )
