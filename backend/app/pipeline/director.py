"""Stage 2: Unified Native Video+Audio Multimodal Director powered by Vertex AI Gemini 4 Hydrogen.

Ingests a compact 480p H.264 + 96k AAC proxy MP4 in ONE Vertex AI API call (0 MB GPU VRAM) and
returns in a single grounded JSON response:
  1. Exact chronological ASR split into pause-aligned sub-clauses (>= 0.30s breaths/pauses)
  2. Visual + audio speaker diarization (`SPEAKER_00`/`SPEAKER_01` <-> `left`/`right` in podcast mode)
  3. Per-speaker English Voice Design casting prompts for Stage 3 (`gemini-3.8-flash-lite-tts`)
  4. Idiomatic target-language translations written to a per-clause syllable budget (so each
     takes about as long to say as the original) + `energy_offset_db`

Also supports optional human-in-the-loop `segments_override` JSON for deterministic edited turns.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import Settings
from app.pipeline.audio_utils import probe_media_duration, run_ffmpeg
from app.pipeline.vertex_auth import (
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from app.schemas import FaceSlot, SegmentOverride, SpeechSegment

VERTEX_HYDROGEN_MODEL_DEFAULT = "gemini-4-hydrogen"

_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese (Mandarin)",
}

@dataclass(frozen=True)
class SpeechPace:
    """How much text the Stage 3 voice says per second in one language."""

    unit: str  # what Hydrogen counts for the budget
    units_per_s: float
    also: str  # the same pace in a measure that is easier to eyeball
    timed_lines: tuple[tuple[float, str], ...]  # (seconds, line) as spoken by the voice


# Measured on `gemini-3.8-flash-lite-tts` the way `scripts/calibrate_speech_rate.py` does it: six
# differently cast voices per language over two runs, created with a moderate pace prompt like
# `voice.VOICE_PACE_PROMPT`, each saying the same lines, with silence trimmed the way Stage 3
# trims it. The rate is the middle of those voices. They differ:
# from one voice to the next by about 10% (an energetic casting is faster, a calm or older one
# slower), and one voice by about 10% from line to line. So a translation that hits its budget
# exactly still needs the Stage 3 tempo stretch on roughly one clause in three; no wording here
# removes that. Measure again when the TTS model or the pace prompt changes.
_SPEECH_PACE: dict[str, SpeechPace] = {
    "es": SpeechPace("syllables", 6.9, "about 3.5 words", (
        (1.2, "Me gusta mucho este lugar."),
        (2.4, "Hoy vamos a hablar de un tema muy importante."),
        (4.7, "Cuando empezamos este proyecto nadie pensaba que llegaríamos tan lejos en tan poco tiempo."),
    )),
    "en": SpeechPace("syllables", 5.2, "about 4 words", (
        (2.8, "Today we are going to talk about something important."),
        (3.4, "Honestly I did not expect to see so many people here this morning."),
        (4.8, "When we started this project nobody thought we would get this far in such a short amount of time."),
    )),
    "fr": SpeechPace("syllables", 6.5, "about 4 words", (
        (1.3, "J'aime vraiment beaucoup cet endroit."),
        (2.6, "Aujourd'hui nous allons parler d'un sujet très important."),
        (4.6, "Quand nous avons commencé ce projet personne ne pensait que nous irions aussi loin en si peu de temps."),
    )),
    "de": SpeechPace("syllables", 6.0, "about 3.5 words", (
        (1.7, "Mir gefällt dieser Ort wirklich sehr."),
        (2.1, "Heute sprechen wir über ein sehr wichtiges Thema."),
        (5.5, "Als wir dieses Projekt begonnen haben dachte niemand dass wir in so kurzer Zeit so weit kommen würden."),
    )),
    "it": SpeechPace("syllables", 6.9, "about 3 words", (
        (1.4, "Mi piace molto questo posto."),
        (2.4, "Oggi parliamo di un argomento molto importante."),
        (5.9, "Quando abbiamo iniziato questo progetto nessuno pensava che saremmo arrivati così lontano in così poco tempo."),
    )),
    "pt": SpeechPace("syllables", 5.9, "about 3 words", (
        (1.6, "Eu gosto muito deste lugar."),
        (2.8, "Hoje vamos falar de um assunto muito importante."),
        (5.4, "Quando começamos este projeto ninguém pensava que chegaríamos tão longe em tão pouco tempo."),
    )),
    "ja": SpeechPace("morae (one per kana of the reading)", 7.9, "about 7 written characters", (
        (1.6, "この場所がとても好きです。"),
        (3.5, "ファンはいつも次の回で何が起こるのか知りたがっています。"),
        (6.0, "このプロジェクトを始めたとき誰もこんなに短い時間でここまで来られるとは思っていませんでした。"),
    )),
    "ko": SpeechPace("syllable blocks", 6.6, "about 2.5 words", (
        (3.0, "오늘은 아주 중요한 주제에 대해 이야기하겠습니다."),
        (3.6, "팬들은 항상 다음 회에서 무슨 일이 일어날지 알고 싶어 합니다."),
        (5.7, "우리가 이 프로젝트를 시작했을 때 이렇게 짧은 시간에 여기까지 올 줄은 아무도 몰랐습니다."),
    )),
    "zh": SpeechPace("characters", 5.7, "", (
        (1.6, "我真的很喜欢这个地方。"),
        (2.6, "今天我们要聊一个非常重要的话题。"),
        (5.7, "我们刚开始做这个项目的时候谁也没想到能在这么短的时间里走这么远。"),
    )),
}
# A language that has not been measured gets the middle of the measured range and no timed lines.
_SPEECH_PACE_DEFAULT = SpeechPace("syllables", 6.3, "", ())
# Rests inside one clause, measured on real dubs of conversational speech: about 0.35s at a comma
# that marks a hesitation, a list or an aside (a light grammatical comma costs less) and about
# 0.7s at a full stop.
_COMMA_PAUSE_S = 0.35
_SENTENCE_PAUSE_S = 0.7
# Clause lengths shown in the "how much text fits" table.
_FIT_TABLE_SECONDS = (1.0, 2.0, 3.0, 4.5, 6.0)

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)

# Verified non-speech inline vocal tags supported natively by Vertex AI `gemini-3.8-flash-lite-tts`
# (angle-bracket syntax ONLY; never [square brackets]).
ALLOWED_VOCAL_TAGS: tuple[str, ...] = (
    "laugh",
    "chuckle",
    "sigh",
    "gasp",
    "breath",
    "short pause",
)
_ALLOWED_VOCAL_TAG_SET = frozenset(ALLOWED_VOCAL_TAGS)
_ANGLE_TAG_RE = re.compile(r"<([^<>]{1,32})>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_vocal_tags(text: str) -> str:
    """Normalize whitelisted inline vocal tags to lowercase `<tag>` and drop any unknown `<...>` markup."""

    def _repl(match: re.Match[str]) -> str:
        inner = _MULTI_SPACE_RE.sub(" ", match.group(1)).strip().lower()
        return f"<{inner}>" if inner in _ALLOWED_VOCAL_TAG_SET else " "

    cleaned = _ANGLE_TAG_RE.sub(_repl, text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def strip_vocal_tags(text: str) -> str:
    """Remove all `<...>` inline vocal cue tags for clean subtitle/caption display."""
    cleaned = _ANGLE_TAG_RE.sub(" ", text)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    # Fix space before punctuation left behind if a tag sat immediately before `, . ! ?`
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class DirectorResult:
    """Unified output of Stage 2 Vertex AI Gemini 4 Hydrogen Director."""

    segments: list[SpeechSegment]
    speaker_casting: dict[str, str] = field(default_factory=dict)
    speaker_layout: dict[str, float] = field(default_factory=dict)
    speaker_visuals: dict[str, str] = field(default_factory=dict)
    model_id: str = VERTEX_HYDROGEN_MODEL_DEFAULT
    usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    plan_json_path: Path | None = None


def transcode_director_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact <=640px H.264 + 96k AAC proxy MP4 for fast Vertex inline video upload."""
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(source_video),
            "-vf",
            "scale='min(640,iw)':-2",
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(proxy_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4


_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


def detect_audio_silence_valleys(
    source_video: Path,
    *,
    noise_db: float = -32.0,
    min_silence_s: float = 0.18,
    ffmpeg_bin: str = "ffmpeg",
) -> list[tuple[float, float, float]]:
    """Return `[(start_s, end_s, dur_s), ...]` of acoustic silence valleys via fast FFmpeg silencedetect."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(source_video),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_s:.2f}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    valleys: list[tuple[float, float, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m_s = _SILENCE_START_RE.search(line)
        if m_s:
            try:
                cur_start = float(m_s.group(1))
            except ValueError:
                cur_start = None
            continue
        m_e = _SILENCE_END_RE.search(line)
        if m_e:
            try:
                end_s = float(m_e.group(1))
                dur_s = float(m_e.group(2))
                start_s = cur_start if cur_start is not None else max(0.0, end_s - dur_s)
                if dur_s > 0.0:
                    valleys.append((start_s, end_s, dur_s))
            except ValueError:
                pass
            cur_start = None
    return valleys


def plan_audio_chunk_boundaries(
    total_duration_s: float,
    num_chunks: int,
    *,
    silence_valleys: Sequence[tuple[float, float, float]] = (),
    search_window_s: float = 5.5,
    min_chunk_s: float = 12.0,
) -> list[tuple[float, float]]:
    """Split `[0.0, total_duration_s]` into `num_chunks` balanced chunks aligned to natural silence valleys."""
    dur = max(0.5, float(total_duration_s))
    k = max(1, int(num_chunks))
    if k == 1 or dur < min_chunk_s * 1.8:
        return [(0.0, round(dur, 3))]

    max_k = max(1, int(dur // min_chunk_s))
    k = min(k, max_k)
    if k == 1:
        return [(0.0, round(dur, 3))]

    cuts: list[float] = [0.0]
    for i in range(1, k):
        target = dur * (i / float(k))
        lo = max(cuts[-1] + min_chunk_s, target - search_window_s)
        hi = min(dur - min_chunk_s * (k - i), target + search_window_s)
        chosen = target
        if hi >= lo and silence_valleys:
            best_score = -1e9
            for s_start, s_end, s_dur in silence_valleys:
                mid = 0.5 * (s_start + s_end)
                if lo <= mid <= hi:
                    score = min(1.5, s_dur) - 0.06 * abs(mid - target)
                    if score > best_score:
                        best_score = score
                        chosen = mid
        chosen = round(max(cuts[-1] + 1.0, min(dur - 1.0, chosen)), 3)
        cuts.append(chosen)
    cuts.append(round(dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i] + 0.25]


def transcode_global_speaker_proxy(
    source_video: Path,
    proxy_mp4: Path,
    *,
    fps: float = 1.0,
    max_width: int = 320,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a tiny 1.0 fps 320px + 32k mono AAC full-video proxy for Global Speaker Orchestration.

    Matches Gemini's fast native 1fps ingestion rate (~1.2 MB for 140s, zero timestamp quantization
    drift) so even brief 2s solo close-ups are pinpointed accurately for `speaker_anchor_spans`.
    """
    proxy_mp4.parent.mkdir(parents=True, exist_ok=True)
    eff_fps = max(0.2, float(fps))
    eff_w = max(160, int(max_width))
    run_ffmpeg(
        [
            "-threads",
            "2",
            "-i",
            str(source_video),
            "-vf",
            f"fps={eff_fps:.2f},scale='min({eff_w},iw)':-2",
            "-c:v",
            "libx264",
            "-crf",
            "32",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            "32k",
            str(proxy_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return proxy_mp4


def transcode_director_chunk_proxy(
    source_video: Path,
    chunk_mp4: Path,
    *,
    start_s: float,
    end_s: float,
    fps: float = 1.0,
    max_width: int = 480,
    crf: int = 30,
    audio_bitrate: str = "48k",
    audio_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Create a compact H.264 + mono AAC proxy for one exact `[start_s, end_s]` chunk.

    Supports adaptive FPS (`1.0` for 1-2 speaker close-ups, `2.0-3.0` + `640p` + `96k` AAC for
    3+ speaker / wide-shot banter chunks) matched to Vertex AI `videoMetadata.fps`.
    """
    chunk_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur_s = max(0.25, float(end_s) - float(start_s))
    eff_fps = max(0.5, float(fps))
    eff_w = max(240, int(max_width))
    run_ffmpeg(
        [
            "-threads",
            "2",
            "-ss",
            f"{max(0.0, float(start_s)):.3f}",
            "-i",
            str(source_video),
            "-t",
            f"{dur_s:.3f}",
            "-vf",
            f"scale='min({eff_w},iw)':-2,fps={eff_fps:.2f}",
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-ac",
            "1",
            "-ar",
            str(int(audio_rate)),
            "-c:a",
            "aac",
            "-b:a",
            str(audio_bitrate),
            "-avoid_negative_ts",
            "make_zero",
            str(chunk_mp4),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    return chunk_mp4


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
        "- `end` is the instant the last word of the clause stops sounding, not the start of the "
        "next clause, so the budget measures speech and not the silence after it.\n"
    )


def build_hydrogen_director_prompt(
    *,
    source_lang: str,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    multi_speaker: bool = False,
) -> str:
    """Build the native video+audio direction prompt for Gemini 4 Hydrogen."""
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
            "TRUE observed gender from the video and audio (male speaker -> explicitly `'Adult male'`; "
            "female speaker -> explicitly `'Adult female'`; NEVER switch gender or use female vocal "
            "registers like `'alto'`/`'soprano'` for a male speaker!). Within each speaker's true gender "
            "and core personality, intentionally **maximize vocal contrast** across all speakers along "
            "pitch register (e.g., for two men: deep resonant baritone vs. brighter crisp tenor; for two "
            "women: warm rich alto vs. bright clear mezzo), vocal texture/timbre (smooth/warm vs. subtly "
            "gravelly/raspy vs. clean/bright), and persona so audio-only listeners can immediately "
            "distinguish every host and guest without ever mixing them up. "
            if multi_speaker
            else ""
        )
        + "Do not describe how fast they speak: baseline cadence is handled by the timing rules.\n"
    )

    return (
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
        "- For every segment, emit `delivery_style`: a concise English acting cue (2-6 words) "
        "capturing the speaker's exact emotional affect, warmth, resonance, and intensity as seen and "
        "heard in that moment (e.g., `'Warm, amused podcast banter'`, `'Earnest, leaning-in emphasis'`, "
        "`'Dry deadpan skepticism'`, `'Animated, excited storytelling'`). Hold the SAME `delivery_style` "
        "across consecutive segments by the same speaker whenever their mood has not genuinely shifted; "
        "only change `delivery_style` at a real emotional beat or speaker switch — never mid-sentence. "
        "Focus strictly on emotion and vocal attitude — NEVER put tempo/speed instructions (`'slowly'`, "
        "`'fast'`, `'drawn out'`) in `delivery_style`, because tempo overrides break `syllable_budget`.\n"
        "- Use clean spoken punctuation (`¿?`, `¡!`, commas, periods). NEVER put `[square bracket]` cues, "
        "XML/SSML tags, or trailing `...` ellipses inside `translated_text`. You MAY embed ONLY these "
        "exact English angle-bracket vocal tags sparingly inside `translated_text` when genuinely seen "
        "or heard in the source video/audio: `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, "
        "`<short pause>`. Never invent fake laughs or overuse tags.\n"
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


def _extract_json_payload(raw_content: str) -> object:
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if not obj_match:
            raise
        return json.loads(obj_match.group(1))


def _normalize_slot(raw_slot: object, default_slot: FaceSlot = "auto") -> FaceSlot:
    val = str(raw_slot or "").strip().lower()
    if val in ("left", "l", "speaker_left"):
        return "left"
    if val in ("right", "r", "speaker_right"):
        return "right"
    if val == "auto":
        return "auto"
    return default_slot


def _parse_optional_x(raw_val: object) -> float | None:
    if raw_val is None or raw_val == "":
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if val != val:  # NaN
        return None
    return round(max(0.0, min(1.0, val)), 3)


def parse_hydrogen_director_payload(
    raw_content: str,
    *,
    multi_speaker: bool = False,
) -> tuple[list[SpeechSegment], dict[str, str], dict[str, float]]:
    """Parse Gemini 4 Hydrogen Director JSON into (segments, speaker_casting, speaker_layout)."""
    parsed = _extract_json_payload(raw_content)

    speaker_casting: dict[str, str] = {}
    speaker_layout: dict[str, float] = {}
    if isinstance(parsed, dict):
        raw_casting = parsed.get("speaker_casting") or {}
        if isinstance(raw_casting, dict):
            for spk, desc in raw_casting.items():
                txt = str(desc or "").strip()
                if txt:
                    speaker_casting[str(spk).strip()] = txt
        raw_layout = parsed.get("speaker_layout") or {}
        if isinstance(raw_layout, dict):
            for spk, pos_val in raw_layout.items():
                px = _parse_optional_x(pos_val)
                if px is not None:
                    speaker_layout[str(spk).strip()] = px
        items = parsed.get("segments", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Gemini 4 Hydrogen Director response did not contain a JSON object or list.")

    if not isinstance(items, list) or not items:
        raise ValueError("Gemini 4 Hydrogen Director returned no spoken segments.")

    # Enforce consistent 1-to-1 speaker_id <-> speaker_slot mapping in multi-speaker mode
    slot_by_speaker: dict[str, FaceSlot] = {}
    if multi_speaker:
        votes: dict[str, dict[str, int]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
            raw_s = _normalize_slot(item.get("speaker_slot"), "auto")
            if raw_s in ("left", "right"):
                votes.setdefault(spk, {"left": 0, "right": 0})[raw_s] += 1

        # Deterministic assignment preserving majority vote per speaker (or speaker_layout side)
        ordered_spks = list(dict.fromkeys(
            (str(it.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00")
            for it in items
            if isinstance(it, dict)
        ))
        used_slots: set[str] = set()
        for idx, spk in enumerate(ordered_spks):
            v = votes.get(spk)
            if v and v["left"] != v["right"]:
                chosen: FaceSlot = "left" if v["left"] > v["right"] else "right"
            elif spk in speaker_layout:
                chosen = "left" if speaker_layout[spk] < 0.5 else "right"
            else:
                chosen = "left" if "left" not in used_slots else ("right" if "right" not in used_slots else ("left" if idx % 2 == 0 else "right"))
            slot_by_speaker[spk] = chosen
            used_slots.add(chosen)

    segments: list[SpeechSegment] = []
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Expected segment object at position {pos}.")
        start_s = max(0.0, float(item.get("start", 0.0)))
        end_s = max(start_s + 0.15, float(item.get("end", start_s + 1.0)))
        src_text = str(item.get("source_text") or item.get("text") or "").strip()
        tr_text = sanitize_vocal_tags(str(item.get("translated_text") or "").strip())
        if not tr_text:
            raise ValueError(f"Gemini 4 Hydrogen Director returned empty translated_text at index {pos}.")
        if not src_text:
            src_text = strip_vocal_tags(tr_text) or tr_text

        spk_id = str(item.get("speaker_id") or "SPEAKER_00").strip() or "SPEAKER_00"
        slot: FaceSlot = slot_by_speaker.get(spk_id, "auto") if multi_speaker else "auto"
        speaker_x = _parse_optional_x(item.get("speaker_x"))
        delivery_style = _MULTI_SPACE_RE.sub(" ", str(item.get("delivery_style") or "")).strip()[:120]
        raw_energy = float(item.get("energy_offset_db", 0.0) or 0.0)
        energy_db = round(max(-2.0, min(2.0, raw_energy)), 2)

        segments.append(
            SpeechSegment(
                index=pos,
                start=round(start_s, 3),
                end=round(end_s, 3),
                text=src_text,
                speaker_id=spk_id,
                speaker_slot=slot,
                speaker_x=speaker_x,
                translated_text=tr_text,
                delivery_style=delivery_style,
                energy_offset_db=energy_db,
            )
        )

    # Sort chronologically and re-index cleanly
    segments.sort(key=lambda s: (s.start, s.end, s.index))
    reindexed = [seg.model_copy(update={"index": idx}) for idx, seg in enumerate(segments)]
    return reindexed, speaker_casting, speaker_layout


def parse_hydrogen_speaker_visuals(raw_content: str) -> dict[str, str]:
    """Extract optional `speaker_visuals` map from a Gemini 4 Hydrogen Director JSON payload."""
    try:
        parsed = _extract_json_payload(raw_content)
    except Exception:
        return {}
    out: dict[str, str] = {}
    if isinstance(parsed, dict):
        raw_vis = parsed.get("speaker_visuals") or {}
        if isinstance(raw_vis, dict):
            for spk, desc in raw_vis.items():
                txt = str(desc or "").strip()
                if txt:
                    out[str(spk).strip()] = txt
    return out


def parse_hydrogen_director_json(
    raw_content: str,
    *,
    multi_speaker: bool = False,
) -> tuple[list[SpeechSegment], dict[str, str]]:
    """Parse Gemini 4 Hydrogen Director JSON into chronological SpeechSegments + speaker_casting."""
    segments, speaker_casting, _ = parse_hydrogen_director_payload(
        raw_content, multi_speaker=multi_speaker
    )
    return segments, speaker_casting


def apply_segments_override(overrides: Sequence[SegmentOverride]) -> list[SpeechSegment]:
    """Convert human-in-the-loop JSON segment overrides into SpeechSegment records."""
    return [
        SpeechSegment(
            index=idx,
            start=round(item.start, 3),
            end=round(item.end, 3),
            text=(item.source_text or strip_vocal_tags(item.text) or item.text).strip(),
            speaker_id=item.speaker_id,
            speaker_slot=item.speaker_slot,
            speaker_x=item.speaker_x,
            translated_text=sanitize_vocal_tags(item.text.strip()),
            delivery_style=item.delivery_style.strip(),
            energy_offset_db=round(max(-2.0, min(2.0, float(item.energy_offset_db))), 2),
        )
        for idx, item in enumerate(overrides)
    ]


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
        "CRITICAL: within each speaker's true gender, intentionally **maximize vocal contrast** across "
        "all speakers along pitch register (e.g., deep resonant baritone vs. brighter crisp tenor) and "
        "vocal texture (warm/smooth vs. raspy/gritty) so listeners immediately tell every speaker apart. "
        "Do not describe how fast they speak.\n"
        "  5. `speaker_anchor_spans`: for EVERY speaker, scan the ENTIRE video from `0s` through the very end "
        "(including the middle and second half!) and pick ONE 100% PURE `[start_s, end_s]` window (2.0–3.0s long) "
        "where **ONLY that single speaker** talks with ZERO other voices or overlapping tails! "
        "CRITICAL: ALWAYS pick a SOLO CLOSE-UP shot (only 1 person on screen filling the frame) whenever that "
        "speaker has one anywhere in the video — start 0.3s AFTER the shot cut so the previous speaker's last "
        "syllable never leaks into the clip! NEVER pick a multi-person wide shot or rapid banter exchange if a "
        "solo close-up exists for that speaker!\n"
        "  6. `needs_high_fps`: boolean — `true` if there are 3+ speakers OR multi-person wide shots "
        "with rapid turn-taking / overlapping banter (where higher spatial detail helps lip-motion attribution), "
        "else `false` (e.g., clean 2-speaker close-up interview cuts).\n"
        "  7. `high_detail_spans`: list of `[start_s, end_s]` time windows where 2+ speakers actively "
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
) -> str:
    """Build a chunk-scoped Hydrogen Director prompt locked to the Global Speaker Registry."""
    base = build_hydrogen_director_prompt(
        source_lang=source_lang,
        target_lang=target_lang,
        accent=accent,
        accent_style_prompt=accent_style_prompt,
        multi_speaker=multi_speaker,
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
                "- Use ONLY the exact `SPEAKER_XX` IDs and `speaker_slot` values listed above. "
                "If a speaker from the registry does not speak during this chunk, simply omit them from `segments`. "
                "You may leave top-level `speaker_casting` and `speaker_layout` empty `{}` because they are already locked globally."
            )
    elif multi_speaker:
        lines.append(
            "- Independent parallel multi-speaker chunk: leave top-level `speaker_casting` empty `{}` "
            "(handled globally), and emit top-level `speaker_visuals` mapping each local `SPEAKER_XX` "
            "who speaks in this clip to a brief unmistakable visual + clothing + seat description "
            "(e.g. `{\"SPEAKER_00\": \"Male 30s, beard, blue shirt, seated right x=0.85\"}`) so IDs "
            "reconcile cleanly across chunks."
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
    header = "\n".join(lines) + "\n\n"
    return header + base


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


def reconcile_chunk_speaker_ids_by_layout(
    global_layout: dict[str, float],
    chunk_layouts: dict[int, dict[str, float]],
    chunk_speakers: dict[int, list[str]],
    *,
    max_dist: float = 0.10,
    min_margin: float = 0.12,
) -> tuple[dict[int, dict[str, str]], list[int]]:
    """Fast deterministic 0.001s speaker-ID reconciliation when chunk wide-shot `layout_x` is unambiguous.

    Returns `(resolved_maps, ambiguous_chunk_indices)`. Any chunk whose local speakers do not each
    have an unmistakable 1-to-1 match within `max_dist` (and separated from the 2nd-closest global
    speaker by `>= min_margin`, e.g. single-person close-ups at `x=0.50`) is returned in
    `ambiguous_chunk_indices` for text-only visual-fingerprint reconciliation.
    """
    if not global_layout:
        return {}, sorted(chunk_speakers.keys())

    g_items = sorted((spk, float(gx)) for spk, gx in global_layout.items())
    resolved: dict[int, dict[str, str]] = {}
    ambiguous: list[int] = []

    for idx in sorted(chunk_speakers.keys()):
        spks = chunk_speakers[idx]
        if not spks:
            resolved[idx] = {}
            continue
        c_lay = chunk_layouts.get(idx) or {}
        if len(g_items) == 1:
            resolved[idx] = {s: g_items[0][0] for s in spks}
            continue

        cmap: dict[str, str] = {}
        used_global: set[str] = set()
        ok = True
        for s in spks:
            cx = c_lay.get(s)
            if cx is None:
                ok = False
                break
            dists = sorted((abs(float(cx) - gx), g_spk) for g_spk, gx in g_items)
            best_d, best_g = dists[0]
            second_d = dists[1][0] if len(dists) > 1 else 1.0
            if best_d > max_dist or (second_d - best_d) < min_margin or best_g in used_global:
                ok = False
                break
            cmap[s] = best_g
            used_global.add(best_g)

        if ok:
            resolved[idx] = cmap
        else:
            ambiguous.append(idx)

    return resolved, ambiguous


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
    parallel_global: bool = False,
    use_speaker_anchors: bool = True,
    chunk_fps: float | None = None,
    high_fps_value: float = 1.0,
    media_resolution: str = "MEDIA_RESOLUTION_LOW",
    hedge_after_s: float = 13.0,
    max_hedges: int = 3,
    segments_override: Sequence[SegmentOverride] | None = None,
    on_registry_ready: Callable[[dict[str, str], dict[str, float]], None] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> DirectorResult:
    """Hydrogen-Orchestrated Parallel Chunked Stage 2 Direction on `gemini-4-hydrogen`.

    Default architecture (`parallel_global=False`, `use_speaker_anchors=True`):
      1. Step 2A (Global Orchestrator, ~12-15s): watches the full video at 0.5fps 384p + 32k audio
         to produce canonical `speaker_casting`, `speaker_layout`, `speaker_visuals`,
         `speaker_anchor_spans` (1 clean solo 2-3.5s clip per speaker), and `needs_high_fps`.
      2. Immediately fires `on_registry_ready(speaker_casting, speaker_layout)` so Stage 3 Vertex
         `CreateVoice` (~18s) runs completely hidden behind Step 2B (`0.0s` critical path!).
      3. Cuts each speaker's 2-3.5s audio-visual reference clip once (~0.3s) and attaches them as
         labeled multi-part `inlineData` references (`videoMetadata.fps=1.0`) ahead of EVERY parallel
         chunk so Chunk 0 hears and sees every speaker's exact voice + face before `t=0.0s`.
      4. Adaptively upgrades 3+ speaker / wide-shot banter clips to `high_fps_value` (default 2.5fps)
         via Vertex `videoMetadata.fps` + `640p` + `96k` AAC + `MEDIA_RESOLUTION_MEDIUM`, while keeping
         1-2 speaker close-up clips lean at 1fps `480p` + `MEDIA_RESOLUTION_LOW`.
      5. Zero cross-chunk reconciliation needed (`reconcile_s=0.0s`) and hedged straggler rescue.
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
                f"thinking={eff_chunk_thinking}, res={eff_media_res or 'DEFAULT'}, "
                f"dag={'parallel_global' if parallel_global else 'seq_global'})..."
            )

        # Step 2A (Hydrogen Global Orchestrator — Option B): when parallel_global=False, finish Global
        # Registry FIRST so Hydrogen picks clean solo audio-visual anchors (`speaker_anchor_spans`) and
        # adaptively upgrades 3+ speaker / wide-shot banter clips to 640p + MEDIA_RESOLUTION_HIGH (280
        # tok/frame, 4x sharper faces!) + MEDIUM thinking while keeping 1-2 speaker close-ups lean!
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

        if not parallel_global and reg_fut is not None:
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
        use_locked_prompt = (not parallel_global) and multi_speaker and bool(speaker_registry)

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
                # Poll Global Registry completion immediately so Stage 3 CreateVoice starts ASAP!
                if reg_fut is not None and not reg_consumed and reg_fut.done():
                    speaker_registry, gi, go, gt, global_pass_s = reg_fut.result()
                    reg_consumed = True
                    total_in_tok += gi
                    total_out_tok += go
                    total_think_tok += gt
                    _fire_registry_ready(speaker_registry, global_pass_s)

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

        if reg_fut is not None and not reg_consumed:
            speaker_registry, gi, go, gt, global_pass_s = reg_fut.result()
            reg_consumed = True
            total_in_tok += gi
            total_out_tok += go
            total_think_tok += gt
            _fire_registry_ready(speaker_registry, global_pass_s)
    finally:
        if global_pool is not None:
            global_pool.shutdown(wait=False, cancel_futures=True)

    # Step 2C: Reconcile chunk-local speaker IDs onto canonical Global Speaker Registry when parallel_global=True
    reconcile_s = 0.0
    reconcile_method = "locked_prompt"
    ordered_chunks = [completed_chunks[i] for i in range(len(chunk_bounds))]

    if parallel_global and multi_speaker and speaker_registry.get("speaker_layout"):
        t_rec0 = time.monotonic()
        g_layout = dict(speaker_registry.get("speaker_layout") or {})
        g_visuals = dict(speaker_registry.get("speaker_visuals") or {})
        chunk_layouts = {r["idx"]: dict(r["layout"]) for r in ordered_chunks}
        chunk_speakers = {
            r["idx"]: sorted({s.speaker_id for s in r["segs"]})
            for r in ordered_chunks
        }
        resolved_maps, ambiguous_idxs = reconcile_chunk_speaker_ids_by_layout(
            g_layout, chunk_layouts, chunk_speakers
        )
        if not ambiguous_idxs:
            reconcile_method = "layout_fast"
        else:
            reconcile_method = "hydrogen_text"
            amb_payload: dict[str, dict] = {}
            for idx in ambiguous_idxs:
                r = completed_chunks[idx]
                spks = chunk_speakers[idx]
                amb_payload[str(idx)] = {
                    spk: {
                        "layout_x": r["layout"].get(spk),
                        "seg_xs": [s.speaker_x for s in r["segs"] if s.speaker_id == spk and s.speaker_x is not None][:5],
                        "visual": r["visuals"].get(spk, ""),
                        "sample": next((s.text[:70] for s in r["segs"] if s.speaker_id == spk), ""),
                    }
                    for spk in spks
                }
            rec_prompt = (
                "Map each chunk local speaker_id to its exact matching canonical global speaker_id "
                "using visual appearance, clothing, seat position, and sample dialogue.\n"
                f"CANONICAL GLOBAL REGISTRY:\n"
                f"{json.dumps({'layout': g_layout, 'visuals': g_visuals}, ensure_ascii=False)}\n\n"
                f"CHUNKS TO MAP:\n{json.dumps(amb_payload, ensure_ascii=False)}\n\n"
                'Keep internal thinking under 25 words and output compact minified JSON ONLY: {"chunk_maps":{"0":{"SPEAKER_00":"SPEAKER_01"}}}'
            )
            r_txt, ri, ro, rt = _hedged_call(
                lambda: _call_hydrogen(None, rec_prompt, "LOW", timeout_s=28.0, use_media_res=False),
                hedge_after_s=3.5,
            )  # type: ignore[misc]
            total_in_tok += ri
            total_out_tok += ro
            total_think_tok += rt
            r_parsed = _extract_json_payload(r_txt)
            c_maps = r_parsed.get("chunk_maps", {}) if isinstance(r_parsed, dict) else {}
            valid_global = set(g_layout.keys()) | set(speaker_registry.get("speaker_casting", {}).keys())
            for idx in ambiguous_idxs:
                raw_m = c_maps.get(str(idx)) or {}
                clean_m: dict[str, str] = {}
                if isinstance(raw_m, dict):
                    for l_spk, g_spk in raw_m.items():
                        gs = str(g_spk or "").strip()
                        if gs in valid_global:
                            clean_m[str(l_spk).strip()] = gs
                resolved_maps[idx] = clean_m

        # Apply reconciled speaker IDs cleanly across all chunks
        for r in ordered_chunks:
            cmap = resolved_maps.get(r["idx"]) or {}
            if cmap:
                r["segs"] = [
                    seg.model_copy(update={"speaker_id": cmap.get(seg.speaker_id, seg.speaker_id)})
                    for seg in r["segs"]
                ]
        reconcile_s = round(time.monotonic() - t_rec0, 2)

    chunk_rows: list[tuple[float, float, list[SpeechSegment]]] = []
    chunk_walls: list[float] = []
    fallback_casting: dict[str, str] = {}
    fallback_layout: dict[str, float] = {}
    for r in ordered_chunks:
        chunk_rows.append((r["c0"], r["c1"], r["segs"]))
        chunk_walls.append(r["wall_s"])
        for k, v in r["casting"].items():
            fallback_casting.setdefault(k, v)
        for k, v in r["layout"].items():
            fallback_layout.setdefault(k, v)

    speaker_casting = dict(speaker_registry.get("speaker_casting") or {})
    for k, v in fallback_casting.items():
        speaker_casting.setdefault(k, v)
    speaker_layout = dict(speaker_registry.get("speaker_layout") or {})
    for k, v in fallback_layout.items():
        speaker_layout.setdefault(k, v)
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
        "parallel_global": parallel_global,
        "parallel_chunks": len(chunk_bounds),
        "chunk_bounds": [[a, b] for a, b in chunk_bounds],
        "global_pass_s": global_pass_s,
        "chunks_wall_s": chunks_wall_s,
        "chunk_walls_s": chunk_walls,
        "hedges_used": hedges_used,
        "reconcile_method": "locked_anchored" if (not parallel_global and anchors_attached) else reconcile_method,
        "reconcile_s": reconcile_s,
        "wall_s": wall_s,
        "usage": {
            "prompt_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "thinking_tokens": total_think_tok,
        },
        "estimated_cost_usd": est_usd,
        "speaker_casting": speaker_casting,
        "speaker_layout": speaker_layout,
        "speaker_visuals": speaker_registry.get("speaker_visuals", {}),
        "segments": [s.model_dump() for s in segments],
    }
    plan_path.write_text(json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_cb:
        log_cb(
            f"Parallel Gemini 4 Hydrogen ({len(chunk_bounds)} chunks, {eff_chunk_thinking}) directed "
            f"{len(segments)} clauses ({len(speaker_casting)} speaker(s)) in {wall_s:.1f}s "
            f"[global={global_pass_s:.1f}s, chunks={chunks_wall_s:.1f}s, rec={reconcile_s:.1f}s({reconcile_method}), "
            f"hedges={hedges_used}, in={total_in_tok}, out={total_out_tok}, think={total_think_tok}, ~${est_usd:.4f}]."
        )

    return DirectorResult(
        segments=segments,
        speaker_casting=speaker_casting,
        speaker_layout=speaker_layout,
        speaker_visuals=dict(speaker_registry.get("speaker_visuals") or {}),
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
            settings=settings,
            log_cb=log_cb,
        )
    director_dir = job_dir / "director"
    director_dir.mkdir(parents=True, exist_ok=True)
    plan_path = director_dir / "director_plan.json"

    if segments_override:
        out = apply_segments_override(segments_override)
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
        model_id=model_id,
        usage=plan_doc["usage"],
        estimated_cost_usd=est_usd,
        plan_json_path=plan_path,
    )


_VOWEL_GROUP_RE = re.compile(r"[aeiouyáéíóúüàèìòùâêîôûäëïöœ]+", re.IGNORECASE)
_ALPHA_WORD_RE = re.compile(r"[a-zA-Záéíóúüñçàèìòùâêîôûäëïöœß']+")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def get_speech_pace(target_lang: str) -> SpeechPace:
    """Return the calibrated Stage 3 speech pace entry for `target_lang`."""
    return _SPEECH_PACE.get((target_lang or "").lower(), _SPEECH_PACE_DEFAULT)


def estimate_speech_units(text: str, target_lang: str) -> float:
    """Estimate spoken syllables/morae/characters (plus internal pauses and vocal tags) for `text`."""
    pace = get_speech_pace(target_lang)
    rate = pace.units_per_s
    lang = (target_lang or "").lower()

    # Count inline vocal tags first
    tag_units = 0.0
    for m in _ANGLE_TAG_RE.finditer(text or ""):
        tag = _MULTI_SPACE_RE.sub(" ", m.group(1)).strip().lower()
        if tag == "laugh":
            tag_units += 0.55 * rate
        elif tag in ("chuckle", "sigh", "gasp"):
            tag_units += 0.40 * rate
        elif tag in ("breath", "short pause"):
            tag_units += 0.25 * rate

    plain = strip_vocal_tags(text or "")
    if not plain:
        return tag_units

    # Internal punctuation pauses (ignore terminal punctuation at the very end)
    inner = plain.rstrip(" .!?…\"'”’)]")
    comma_count = inner.count(",") + inner.count(";")
    sent_count = inner.count(".") + inner.count("!") + inner.count("?")
    pause_units = comma_count * (_COMMA_PAUSE_S * rate) + sent_count * (_SENTENCE_PAUSE_S * rate)

    if lang in ("ja", "ko", "zh"):
        spoken = float(len(_CJK_CHAR_RE.findall(plain)))
        if spoken <= 0.0:
            spoken = float(len(plain.replace(" ", "")))
    else:
        spoken = 0.0
        for word in _ALPHA_WORD_RE.findall(plain):
            syls = len(_VOWEL_GROUP_RE.findall(word))
            # English silent trailing 'e' correction
            if lang == "en" and syls > 1 and word.lower().endswith("e") and not word.lower().endswith("le"):
                syls -= 1
            spoken += max(1, syls)

    return max(1.0, round(spoken + pause_units + tag_units, 1))


def rewrite_mismatched_batches_with_hydrogen(
    flagged_batches: Sequence[dict],
    *,
    target_lang: str,
    accent: str,
    accent_style_prompt: str = "",
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[dict[int, str], float, dict[str, int]]:
    """Closed-loop text-only Gemini 4 Hydrogen (`LOW`) rewrite for Pass-1 out-of-band TTS batches.

    Takes exact measured Pass-1 TTS durations and each cast voice's true speech rate, then
    rewrites ONLY the flagged short/long batches in ONE fast (~2.5-4s, ~$0.005) text-only JSON call.
    Returns `(rewrites_by_batch_index, estimated_cost_usd, usage)`.
    """
    if not flagged_batches or settings.mock_pipeline:
        return {}, 0.0, {}
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return {}, 0.0, {}

    tgt_name = _LANG_NAMES.get(target_lang.lower(), target_lang)
    pace = get_speech_pace(target_lang)
    short_unit = pace.unit.split(" (")[0]
    cleaned_style = accent_style_prompt.strip()
    style_note = f"- Keep this custom dialect/style guidance: {cleaned_style}\n" if cleaned_style else ""

    items_payload = []
    for item in flagged_batches:
        items_payload.append(
            {
                "batch_index": int(item["batch_index"]),
                "speaker_id": str(item.get("speaker_id") or "SPEAKER_00"),
                "direction": str(item["direction"]),
                "target_duration_s": round(float(item["target_s"]), 2),
                "measured_tts_duration_s": round(float(item["actual_s"]), 2),
                "measured_voice_rate_units_per_s": round(float(item.get("voice_units_per_s", pace.units_per_s)), 2),
                "target_units": int(item["target_units"]),
                "current_units": round(float(item.get("current_units", 0.0)), 1),
                "source_text": str(item.get("source_text") or ""),
                "current_translated_text": str(item.get("current_text") or ""),
                "delivery_style": str(item.get("delivery_style") or ""),
            }
        )

    t0 = time.monotonic()
    token = resolve_gcp_access_token(settings.vertex_access_token)
    model_id = settings.vertex_hydrogen_model
    location = settings.vertex_location
    url = (
        f"{vertex_api_base(location)}/v1beta1/projects/{project_id}/locations/{location}"
        f"/publishers/google/models/{model_id}:generateContent"
    )

    def _rewrite_group(group: list[dict]) -> tuple[dict[int, str], int, int, int]:
        g_prompt = (
            f"You are a precision dubbing script doctor refining {tgt_name} ({accent}) dubbing lines after "
            "actual Stage 3 TTS timing measurement.\n"
            "Each item below missed its spoken duration window on Pass 1 (`measured_tts_duration_s` vs "
            "`target_duration_s`) using this specific voice actor's TRUE measured speaking rate "
            f"(`measured_voice_rate_units_per_s` {short_unit}/s).\n\n"
            "REWRITE RULES:\n"
            "- For `direction: \"expand\"` (Pass 1 finished TOO EARLY, leaving dead air while the speaker's "
            "mouth keeps moving): rewrite into fuller, richer, 100% natural idiomatic spoken "
            f"{tgt_name} ({accent}) that reaches `target_units` {short_unit}. Spell out implied meaning, "
            "restore conversational connectors and natural phrasing from `source_text`, and when the "
            "original speaker paused or paced thoughtfully you may insert `<short pause>` (~0.30s) or "
            "`<breath>` (~0.25s) at natural clause boundaries. NEVER invent false facts or robotic filler.\n"
            "- For `direction: \"tighten\"` (Pass 1 ran TOO LONG, forcing unnatural speedup): rewrite into "
            f"tighter, punchier, natural idiomatic {tgt_name} ({accent}) near `target_units` {short_unit} "
            "without dropping core meaning.\n"
            "- Preserve any genuine `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>` tags if appropriate, and ONLY "
            "ever use these exact angle-bracket tags: `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<breath>`, "
            "`<short pause>`. NEVER use `[square brackets]` or trailing `...`.\n"
            f"{style_note}"
            "INPUT BATCHES:\n"
            f"{json.dumps(group, ensure_ascii=False)}\n\n"
            "Keep internal reasoning ultra-brief (under 25 words; do not compare multiple drafts). "
            'Output ONLY compact minified single-line JSON (no indentation) matching: {"rewrites":[{"batch_index":0,"translated_text":"..."}]}'
        )
        req_body = {
            "contents": [{"role": "user", "parts": [{"text": g_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        resp = _hedged_call(
            lambda: vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=35.0),
            hedge_after_s=5.5,
        )  # type: ignore[assignment]
        parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
        if not content:
            content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
        if not content:
            raise RuntimeError(f"Hydrogen duration feedback returned empty text: {json.dumps(resp)[:300]}")

        parsed = _extract_json_payload(content)
        raw_list = parsed.get("rewrites", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        allowed_indices = {int(it["batch_index"]) for it in group}
        g_rewrites: dict[int, str] = {}
        for entry in raw_list:
            if not isinstance(entry, dict) or "batch_index" not in entry:
                continue
            try:
                b_idx = int(entry["batch_index"])
            except (TypeError, ValueError):
                continue
            if b_idx not in allowed_indices:
                continue
            txt = sanitize_vocal_tags(str(entry.get("translated_text") or "").strip())
            if txt:
                g_rewrites[b_idx] = txt
        ru = resp.get("usageMetadata") or {}
        return (
            g_rewrites,
            int(ru.get("promptTokenCount", 0) or 0),
            int(ru.get("candidatesTokenCount", 0) or 0),
            int(ru.get("thoughtsTokenCount", 0) or 0),
        )

    # Split flagged sets into <=4 parallel mini-batches of <=2 items each -> ~5-7s on Hydrogen!
    if len(items_payload) <= 2:
        groups = [items_payload]
    else:
        n_groups = min(4, (len(items_payload) + 1) // 2)
        groups = [items_payload[i::n_groups] for i in range(n_groups)]

    rewrites: dict[int, str] = {}
    in_tok = 0
    out_tok = 0
    think_tok = 0
    if len(groups) == 1:
        g_rw, gi, go, gt = _rewrite_group(groups[0])
        rewrites.update(g_rw)
        in_tok, out_tok, think_tok = gi, go, gt
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as fpool:
            for g_rw, gi, go, gt in fpool.map(_rewrite_group, groups):
                rewrites.update(g_rw)
                in_tok += gi
                out_tok += go
                think_tok += gt

    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    usage = {"prompt_tokens": in_tok, "output_tokens": out_tok, "thinking_tokens": think_tok}
    if log_cb:
        log_cb(
            f"Hydrogen closed-loop feedback ({len(groups)} grp) rewrote {len(rewrites)}/{len(flagged_batches)} out-of-band "
            f"batch(es) in {time.monotonic() - t0:.1f}s [in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )
    return rewrites, est_usd, usage


def validate_shot_routing_with_hydrogen(
    contact_sheet_jpg: bytes,
    shot_proposals: Sequence[dict],
    speaker_casting: dict[str, str] | None = None,
    *,
    speaker_visuals: dict[str, str] | None = None,
    settings: Settings,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[list[dict], float, dict[str, int]]:
    """Pre-Stage-4 Visual Contact-Sheet Validation Gate using Gemini 4 Hydrogen (`LOW`, ~$0.005).

    Inspects an annotated shot contact sheet (`S0`, `S1`, ... with YuNet face boxes `T0`, `T1`, ...
    and proposed `SPEAKER_ID -> T#` / `skip_sface` labels) BEFORE H100 lip-sync starts.
    Returns `(overrides, estimated_cost_usd, usage)` where each override is:
      `{"shot_id": int, "speaker_id": str, "action": "skip" | "render", "track_id": int | None, "reason": str}`
    """
    if not contact_sheet_jpg or not shot_proposals or settings.mock_pipeline:
        return [], 0.0, {}
    project_id = settings.google_cloud_project.strip()
    if not project_id:
        return [], 0.0, {}

    t0 = time.monotonic()
    img_b64 = base64.b64encode(contact_sheet_jpg).decode("ascii")
    casting_clean = {k: str(v)[:180] for k, v in (speaker_casting or {}).items()}
    visuals_clean = {k: str(v)[:200] for k, v in (speaker_visuals or {}).items()}
    compact_props = []
    for sp in shot_proposals:
        compact_props.append(
            {
                "shot_id": int(sp["shot_id"]),
                "time_range": sp.get("time_range", ""),
                "num_faces": int(sp.get("num_faces", 0)),
                "tracks": sp.get("tracks", []),
                "proposals": sp.get("proposals", []),
            }
        )

    visual_section = (
        "SPEAKER VISUAL IDENTITIES (GROUND TRUTH — match every colored face box T# against these visual descriptions FIRST!):\n"
        f"{json.dumps(visuals_clean, ensure_ascii=False, indent=2)}\n\n"
        if visuals_clean
        else ""
    )

    prompt = (
        "You are a visual quality-control gate auditing face-to-speaker lip-sync assignments BEFORE "
        "expensive GPU rendering.\n"
        "Look carefully at the attached annotated shot contact sheet. Each panel is labeled `S<shot_id>` "
        "with colored face boxes `T0`, `T1`, `T2`, ... and a header summarizing our automatic YuNet+SFace "
        "proposed speaker routing.\n\n"
        f"{visual_section}"
        "SPEAKER VOICE PROFILES (gender, age, role):\n"
        f"{json.dumps(casting_clean, ensure_ascii=False, indent=2)}\n\n"
        "AUTOMATIC ROUTING PROPOSALS TO AUDIT:\n"
        f"{json.dumps(compact_props, ensure_ascii=False, indent=2)}\n\n"
        "AUDIT RULES (trust SPEAKER VISUAL IDENTITIES over automatic SFace/spatial proposals!):\n"
        "1. SILENT REACTION CUTAWAY / WRONG PERSON ON CLOSE-UP: If a 1-face panel (`num_faces == 1`) "
        "proposes `action: \"render\"` for `SPEAKER_X`, check whether the face shown actually matches "
        "`SPEAKER_X`'s visual identity (not a DIFFERENT person, off-camera voiceover B-roll, or a listener "
        "smiling silently while `SPEAKER_X` speaks off-camera). If it is the wrong person, emit an override "
        "with `action: \"skip\", track_id: null`.\n"
        "2. OVER-CONSERVATIVE SFACE SKIP RESCUE: If a panel was marked `action: \"skip_sface\"` but you "
        "visually confirm the face box `T0` IS genuinely the speaking `speaker_id` (e.g. extreme side "
        "angle or lighting change fooled SFace), emit `action: \"render\", track_id: 0`.\n"
        "3. MULTI-FACE TRACK SWAP / SYSTEMIC BYSTANDER CONFUSION: In any multi-face panel (`num_faces >= 2`), "
        "check WHICH colored box (`T0`, `T1`, `T2`, ...) actually sits on the face matching `SPEAKER_X`'s "
        "visual identity (clothing, hair, props, foreground speaking pose). Note that automatic routing can "
        "systematically lock onto the WRONG person (e.g. a silent bystander standing next to or behind the "
        "speaker across multiple panels!). Whenever `SPEAKER_X` is assigned to the wrong face box, emit "
        "`action: \"render\", track_id: <correct_track_int>` for EVERY wrong panel — or `action: \"skip\", "
        "track_id: null` if `SPEAKER_X` is not visible/facing the camera in that panel.\n"
        "4. FALSE-POSITIVE FACE BOX: If a proposed box `T#` sits on the back of a head, silhouette, blurry "
        "shoulder, poster, background TV screen, or non-speaking bystander, emit `action: \"skip\", track_id: null`.\n"
        "5. If all proposals already point to the exact right visible face for every speaker, return `{\"overrides\": []}`.\n\n"
        "Keep internal thinking concise (under 100 words) and output compact minified JSON ONLY:\n"
        '{"overrides": [{"shot_id": 14, "speaker_id": "SPEAKER_01", "action": "skip", "track_id": null, "reason": "..."}]}'
    )

    token = resolve_gcp_access_token(settings.vertex_access_token)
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
                    {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": "LOW"},
        },
    }
    resp = _hedged_call(
        lambda: vertex_http_json(url, method="POST", payload=req_body, access_token=token, timeout_s=30.0),
        hedge_after_s=7.5,
    )  # type: ignore[assignment]
    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = next((str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")), "")
    if not content:
        content = next((str(p.get("text", "")) for p in parts if p.get("text")), "")
    if not content:
        return [], 0.0, {}

    parsed = _extract_json_payload(content)
    raw_list = parsed.get("overrides", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    valid_shot_ids = {int(sp["shot_id"]) for sp in shot_proposals}
    overrides: list[dict] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        try:
            sid = int(entry["shot_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if sid not in valid_shot_ids:
            continue
        spk_id = str(entry.get("speaker_id") or "").strip()
        action = str(entry.get("action") or "").strip().lower()
        if not spk_id or action not in ("skip", "render"):
            continue
        raw_tid = entry.get("track_id")
        tid: int | None = None
        if action == "render":
            try:
                tid = int(raw_tid)
            except (TypeError, ValueError):
                continue
        overrides.append(
            {
                "shot_id": sid,
                "speaker_id": spk_id,
                "action": action,
                "track_id": tid,
                "reason": str(entry.get("reason") or "").strip()[:200],
            }
        )

    raw_usage = resp.get("usageMetadata") or {}
    in_tok = int(raw_usage.get("promptTokenCount", 0) or 0)
    out_tok = int(raw_usage.get("candidatesTokenCount", 0) or 0)
    think_tok = int(raw_usage.get("thoughtsTokenCount", 0) or 0)
    est_usd = round((in_tok * 1.50 + (out_tok + think_tok) * 7.50) / 1_000_000.0, 5)
    usage = {"prompt_tokens": in_tok, "output_tokens": out_tok, "thinking_tokens": think_tok}
    if log_cb:
        log_cb(
            f"Hydrogen visual contact-sheet gate audited {len(shot_proposals)} shot(s) in "
            f"{time.monotonic() - t0:.1f}s -> {len(overrides)} override(s) "
            f"[in={in_tok}, out={out_tok}, think={think_tok}, ~${est_usd:.4f}]."
        )
    return overrides, est_usd, usage


def apply_shot_routing_overrides(
    prepared_render_jobs: Sequence[dict],
    skipped_sface_jobs: Sequence[dict],
    shot_tracks_by_id: dict[int, dict],
    overrides: Sequence[dict],
) -> tuple[list[dict], dict[str, int]]:
    """Apply Hydrogen Contact-Sheet Gate overrides (`skip` / `render` track reassignment / SFace rescue).

    Pure Python helper: returns `(final_render_jobs, override_summary)`.
    """
    if not overrides:
        return list(prepared_render_jobs), {"skipped_by_gate": 0, "reassigned_by_gate": 0, "rescued_by_gate": 0}

    ov_map: dict[tuple[int, str], dict] = {}
    for ov in overrides:
        ov_map[(int(ov["shot_id"]), str(ov["speaker_id"]))] = ov

    final_jobs: list[dict] = []
    skipped_by_gate = 0
    reassigned_by_gate = 0
    rescued_by_gate = 0
    seen_pairs: set[tuple[int, str]] = set()

    for rj in prepared_render_jobs:
        sid = int(rj.get("shot_id", -1))
        spk = str(rj.get("speaker_id", ""))
        key = (sid, spk)
        seen_pairs.add(key)
        ov = ov_map.get(key)
        if ov is None:
            final_jobs.append(rj)
            continue
        if ov["action"] == "skip":
            skipped_by_gate += 1
            continue
        # action == "render": swap bboxes to requested track_id if valid
        tid = ov.get("track_id")
        shot_info = shot_tracks_by_id.get(sid) or shot_tracks_by_id.get(str(sid))  # type: ignore[arg-type]
        if tid is not None and shot_info and 0 <= int(tid) < len(shot_info.get("tracks", [])):
            s0 = int(shot_info["s0"])
            tr_boxes = shot_info["tracks"][int(tid)]["bboxes"]
            ru = max(0, int(rj["f0"]) - s0)
            rv = min(len(tr_boxes), int(rj["f1"]) - s0)
            if rv > ru and (rv - ru) == (int(rj["f1"]) - int(rj["f0"])):
                if int(tid) != int(rj.get("track_id", -1)):
                    reassigned_by_gate += 1
                updated = dict(rj)
                updated["track_id"] = int(tid)
                updated["bboxes"] = tr_boxes[ru:rv]
                final_jobs.append(updated)
                continue
        final_jobs.append(rj)

    # Handle SFace-skipped jobs rescued by Hydrogen (`action == "render"`)
    for sj in skipped_sface_jobs:
        sid = int(sj.get("shot_id", -1))
        spk = str(sj.get("speaker_id", ""))
        ov = ov_map.get((sid, spk))
        if ov is None or ov["action"] != "render":
            continue
        tid = ov.get("track_id")
        shot_info = shot_tracks_by_id.get(sid) or shot_tracks_by_id.get(str(sid))  # type: ignore[arg-type]
        if tid is not None and shot_info and 0 <= int(tid) < len(shot_info.get("tracks", [])):
            s0 = int(shot_info["s0"])
            tr_boxes = shot_info["tracks"][int(tid)]["bboxes"]
            ru = max(0, int(sj["f0"]) - s0)
            rv = min(len(tr_boxes), int(sj["f1"]) - s0)
            if rv > ru and (rv - ru) == (int(sj["f1"]) - int(sj["f0"])):
                rescued = dict(sj)
                rescued["track_id"] = int(tid)
                rescued["bboxes"] = tr_boxes[ru:rv]
                final_jobs.append(rescued)
                rescued_by_gate += 1

    final_jobs.sort(key=lambda r: (int(r["f0"]), int(r["f1"]), str(r.get("speaker_id", ""))))
    return final_jobs, {
        "skipped_by_gate": skipped_by_gate,
        "reassigned_by_gate": reassigned_by_gate,
        "rescued_by_gate": rescued_by_gate,
    }
