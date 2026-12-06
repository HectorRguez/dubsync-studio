#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "dubsync/audio_dsp.hpp"
#include "dubsync/cost_model.hpp"
#include "dubsync/isochrony.hpp"
#include "dubsync/subtitles.hpp"

int main() {
    using namespace dubsync;

    // 1. Multilingual syllable counting
    int en = count_syllables("Yeah I worked that out at the end of the questions The first time you asked them Okay", "en");
    int es_long = count_syllables("Sí, lo resolví al final de las preguntas, la primera vez que las hiciste. Vale", "es");
    int es_iso = count_syllables("Sí, lo pillé al final, la primera vez que preguntaste. Vale", "es");
    int fr = count_syllables("Bonjour, aujourd'hui nous allons parler de ce sujet très clair.", "fr");
    int ja = count_syllables("こんにちは、今日はよろしくお願いします。", "ja");
    assert(en >= 18 && en <= 22);
    assert(es_long >= 24);
    assert(es_iso >= 17 && es_iso <= 22);
    assert(fr >= 13 && fr <= 18);
    assert(ja >= 15);

    // 2. Budget & Isochrony Audit
    auto b = compute_syllable_budget(
        "Yeah I worked that out at the end of the questions The first time you asked them Okay",
        3.28, "en", "es");
    auto v_long = audit_isochrony(
        {"Sí, lo resolví al final de las preguntas, la primera vez que las hiciste. Vale"}, {b}, "es");
    auto v_iso = audit_isochrony(
        {"Sí, lo pillé al final, la primera vez que preguntaste. Vale"}, {b}, "es");
    assert(v_long.size() == 1 && v_long[0].direction == "too_long");
    assert(v_iso.empty());

    // 3. Audio DSP: WAV roundtrip + automatic dry-room bleed gating
    AudioBuffer voc{44100, 2, std::vector<float>(44100 * 2, 0.25f)};
    AudioBuffer dry_bg{44100, 2, std::vector<float>(44100 * 2, 0.01f)};  // -40 dBFS dry leak
    double before_db = compute_rms_db(dry_bg);
    gate_dry_room_bleed(dry_bg, voc);
    double after_db = compute_rms_db(dry_bg);
    assert(after_db < before_db - 15.0);

    // Real music bed (-14 dBFS) MUST NOT be gated!
    AudioBuffer music_bg{44100, 2, std::vector<float>(44100 * 2, 0.20f)};
    double m_before = compute_rms_db(music_bg);
    gate_dry_room_bleed(music_bg, voc);
    double m_after = compute_rms_db(music_bg);
    assert(std::fabs(m_after - m_before) < 0.01);

    // 4. Subtitles & Cost Model
    std::string tmp_srt = "/tmp/dubsync_test.srt";
    std::string tmp_vtt = "/tmp/dubsync_test.vtt";
    write_subtitles(tmp_srt, tmp_vtt, {{0.0, 2.5, "SPEAKER_00", "Hola mundo"}}, true);
    std::string srt_txt((std::istreambuf_iterator<char>(std::ifstream(tmp_srt).rdbuf())), {});
    assert(srt_txt.find("[SPEAKER_00] Hola mundo") != std::string::npos);
    std::filesystem::remove(tmp_srt);
    std::filesystem::remove(tmp_vtt);

    double cost = usd_per_video_minute(30.0, 60.0, 0.80);  // 0.5x RTF at $0.80/hr = $0.00667/min
    assert(std::fabs(cost - (0.5 / 60.0 * 0.80)) < 1e-6);

    std::cout << "ALL 4 C++20 CORE UNIT TEST SUITES PASSED! (cost@0.5xRTF=$" << cost << "/min)\n";
    return 0;
}
