#!/usr/bin/env python3
"""Measure how fast the Stage 3 voice speaks each language, for `director._SPEECH_PACE`.

Creates three differently cast voices per language through the same voice prompt Stage 3 builds,
has each say the lines below, trims silence the way Stage 3 does and prints the rate and the time
per line. Run it again when the TTS model or `voice.VOICE_PACE_PROMPT` changes, then copy the
numbers into `director._SPEECH_PACE`.

    python scripts/calibrate_speech_rate.py            # all languages, about 10 minutes
    python scripts/calibrate_speech_rate.py es fr      # only these

It makes about 18 short TTS calls per language (a few cents for all nine).
"""

from __future__ import annotations

import base64
import re
import statistics
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.pipeline.audio_utils import probe_media_duration, trim_tts_silence
from app.pipeline.vertex_auth import (
    resolve_bcp47_language_code,
    resolve_gcp_access_token,
    vertex_api_base,
    vertex_http_json,
)
from app.pipeline.voice import build_voice_design_prompt, write_vertex_audio_payload

# Castings in the style Stage 2 writes them: one energetic, one relaxed, one calm.
CASTINGS = (
    "Adult male, late 20s to 30s, clear light baritone, upbeat, enthusiastic and conversational energy,",
    "Adult female, 30s to 40s, warm medium-pitched voice, friendly, playful and relaxed energy,",
    "Older male, 60s, deep slightly gravelly voice, calm, thoughtful and serious tone,",
)

ACCENTS = {
    "es": "Castilian Spanish (Spain)",
    "en": "American English",
    "fr": "Metropolitan French (France)",
    "de": "Standard German (Germany)",
    "it": "Standard Italian (Italy)",
    "pt": "Brazilian Portuguese",
    "ja": "Standard Japanese (Tokyo)",
    "ko": "Standard Korean (Seoul)",
    "zh": "Standard Mandarin Chinese",
}

# (line, count). The count is syllables counted by hand for the European languages, the kana
# reading for Japanese (one mora per kana), and None where every character is one unit.
LINES: dict[str, list[tuple[str, int | str | None]]] = {
    "es": [
        ("Me gusta mucho este lugar.", 9),
        ("Hoy vamos a hablar de un tema muy importante.", 15),
        ("La verdad es que no esperaba encontrar tanta gente aquí esta mañana.", 24),
        ("Los aficionados siempre quieren saber qué va a pasar en el próximo capítulo de la serie.", 30),
        ("Cuando empezamos este proyecto nadie pensaba que llegaríamos tan lejos en tan poco tiempo.", 31),
    ],
    "en": [
        ("I really like this place a lot.", 8),
        ("Today we are going to talk about something important.", 15),
        ("Honestly I did not expect to see so many people here this morning.", 19),
        ("The fans always want to know what is going to happen in the next episode of the series.", 24),
        ("When we started this project nobody thought we would get this far in such a short amount of time.", 23),
    ],
    "fr": [
        ("J'aime vraiment beaucoup cet endroit.", 8),
        ("Aujourd'hui nous allons parler d'un sujet très important.", 15),
        ("Honnêtement je ne m'attendais pas à voir autant de monde ici ce matin.", 20),
        ("Les fans veulent toujours savoir ce qui va se passer dans le prochain épisode de la série.", 24),
        ("Quand nous avons commencé ce projet personne ne pensait que nous irions aussi loin en si peu de temps.", 27),
    ],
    "de": [
        ("Mir gefällt dieser Ort wirklich sehr.", 9),
        ("Heute sprechen wir über ein sehr wichtiges Thema.", 14),
        ("Ehrlich gesagt habe ich nicht erwartet heute Morgen so viele Leute hier zu sehen.", 24),
        ("Die Fans wollen immer wissen was in der nächsten Folge der Serie passieren wird.", 23),
        ("Als wir dieses Projekt begonnen haben dachte niemand dass wir in so kurzer Zeit so weit kommen würden.", 28),
    ],
    "it": [
        ("Mi piace molto questo posto.", 9),
        ("Oggi parliamo di un argomento molto importante.", 17),
        ("Sinceramente non mi aspettavo di trovare così tanta gente qui stamattina.", 26),
        ("I fan vogliono sempre sapere cosa succederà nel prossimo episodio della serie.", 28),
        ("Quando abbiamo iniziato questo progetto nessuno pensava che saremmo arrivati così lontano in così poco tempo.", 40),
    ],
    "pt": [
        ("Eu gosto muito deste lugar.", 9),
        ("Hoje vamos falar de um assunto muito importante.", 17),
        ("Sinceramente eu não esperava encontrar tanta gente aqui esta manhã.", 24),
        ("Os fãs sempre querem saber o que vai acontecer no próximo episódio da série.", 26),
        ("Quando começamos este projeto ninguém pensava que chegaríamos tão longe em tão pouco tempo.", 31),
    ],
    "ja": [
        ("この場所がとても好きです。", "このばしょがとてもすきです"),
        ("今日はとても大切な話をします。", "きょうはとてもたいせつなはなしをします"),
        ("正直に言うと今朝ここにこんなに多くの人がいるとは思いませんでした。", "しょうじきにいうとけさここにこんなにおおくのひとがいるとはおもいませんでした"),
        ("ファンはいつも次の回で何が起こるのか知りたがっています。", "ふぁんはいつもつぎのかいでなにがおこるのかしりたがっています"),
        ("このプロジェクトを始めたとき誰もこんなに短い時間でここまで来られるとは思っていませんでした。", "このぷろじぇくとをはじめたときだれもこんなにみじかいじかんでここまでこられるとはおもっていませんでした"),
    ],
    "ko": [
        ("저는 이 장소가 정말 좋아요.", None),
        ("오늘은 아주 중요한 주제에 대해 이야기하겠습니다.", None),
        ("솔직히 오늘 아침에 여기에 이렇게 많은 사람이 있을 줄은 몰랐습니다.", None),
        ("팬들은 항상 다음 회에서 무슨 일이 일어날지 알고 싶어 합니다.", None),
        ("우리가 이 프로젝트를 시작했을 때 이렇게 짧은 시간에 여기까지 올 줄은 아무도 몰랐습니다.", None),
    ],
    "zh": [
        ("我真的很喜欢这个地方。", None),
        ("今天我们要聊一个非常重要的话题。", None),
        ("说实话我没想到今天早上这里会有这么多人。", None),
        ("粉丝们总是想知道下一集会发生什么事情。", None),
        ("我们刚开始做这个项目的时候谁也没想到能在这么短的时间里走这么远。", None),
    ],
}


def count_units(line: str, count: int | str | None) -> int:
    if isinstance(count, int):
        return count
    if isinstance(count, str):  # kana reading: small kana join the kana before them
        return len(re.sub(r"[ゃゅょぁぃぅぇぉ]", "", count))
    return len(re.sub(r"[\W\d_]", "", line))


def main() -> None:
    langs = sys.argv[1:] or list(LINES)
    unknown = [lang for lang in langs if lang not in LINES]
    if unknown:
        sys.exit(f"No calibration lines for: {', '.join(unknown)}")

    settings = get_settings()
    project = settings.google_cloud_project.strip()
    if not project:
        sys.exit("GOOGLE_CLOUD_PROJECT must be set in backend/.env.")
    token = resolve_gcp_access_token(settings.vertex_access_token)
    location = settings.vertex_location
    base = f"{vertex_api_base(location)}/v1beta1/projects/{project}/locations/{location}"
    voices_url = f"{base}/voices"
    synth_url = f"{base}/publishers/google/models/{settings.vertex_tts_model}:generateContent"
    tag = uuid.uuid4().hex[:8]
    work = Path(tempfile.mkdtemp(prefix="dubsync-pace-"))

    def time_voice(job: tuple[str, int]) -> tuple[str, list[float]]:
        """Seconds one new voice takes for each line of its language."""
        lang, cast_idx = job
        accent = ACCENTS[lang]
        bcp47 = resolve_bcp47_language_code(lang, accent)
        prompt = build_voice_design_prompt(
            accent, casting_instruction=f"{CASTINGS[cast_idx]} authentic native {accent} delivery."
        )
        voice_payload = {
            "store": True,
            "voice": {
                "type": "VOICE_TYPE_PROMPTED",
                "displayName": f"dubsync-pace-{tag}-{lang}-{cast_idx}",
                "languageCode": bcp47,
                "prompted": {"input": prompt},
            },
        }
        for attempt in range(8):  # voice creation has a low per-minute quota
            try:
                created = vertex_http_json(
                    voices_url, payload=voice_payload, access_token=token, timeout_s=90.0, max_retries=1
                )
                break
            except RuntimeError:
                if attempt == 7:
                    raise
                time.sleep(25)
        voice_id = str(created.get("id") or "")
        seconds: list[float] = []
        try:
            for pos, (line, _) in enumerate(LINES[lang]):
                inline = None
                for _ in range(3):  # the model now and then returns no audio
                    res = vertex_http_json(
                        synth_url,
                        payload={
                            "contents": [{"role": "user", "parts": [{"text": line}]}],
                            "generationConfig": {
                                "responseModalities": ["AUDIO"],
                                "speechConfig": {"languageCode": bcp47, "voiceConfig": {"voice": voice_id}},
                            },
                        },
                        access_token=token,
                        timeout_s=90.0,
                    )
                    parts = res.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    inline = next((p.get("inlineData") for p in parts if "inlineData" in p), None)
                    if inline:
                        break
                if not inline:
                    raise RuntimeError(f"No audio for {lang} line {pos}.")
                raw = work / f"{lang}_{cast_idx}_{pos}.wav"
                trimmed = work / f"{lang}_{cast_idx}_{pos}_trimmed.wav"
                write_vertex_audio_payload(
                    base64.b64decode(inline["data"]), str(inline.get("mimeType") or ""), raw
                )
                trim_tts_silence(raw, trimmed, ffmpeg_bin=settings.ffmpeg_bin)
                seconds.append(probe_media_duration(trimmed, ffprobe_bin=settings.ffprobe_bin))
        finally:
            vertex_http_json(
                f"{voices_url}/{voice_id}", method="DELETE", payload=None, access_token=token, timeout_s=30.0
            )
        print(f"  timed {lang} voice {cast_idx + 1}", file=sys.stderr, flush=True)
        return lang, seconds

    jobs = [(lang, idx) for lang in langs for idx in range(len(CASTINGS))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        timed = list(pool.map(time_voice, jobs))

    for lang in langs:
        units = [count_units(line, count) for line, count in LINES[lang]]
        per_voice = [seconds for timed_lang, seconds in timed if timed_lang == lang]
        rates = [sum(units) / sum(seconds) for seconds in per_voice]
        words = sum(len(line.split()) for line, _ in LINES[lang])
        words_per_s = statistics.mean(words / sum(seconds) for seconds in per_voice)
        print(
            f"{lang}: {statistics.mean(rates):.1f} units/s "
            f"(voices {min(rates):.1f}-{max(rates):.1f}), {words_per_s:.1f} words/s"
        )
        for pos, (line, _) in enumerate(LINES[lang]):
            mean_s = statistics.mean(seconds[pos] for seconds in per_voice)
            print(f"    {mean_s:.1f}s  {units[pos]:2d}  {line}")


if __name__ == "__main__":
    main()
