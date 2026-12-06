// DubSync Studio — Stage 3: Zero-PyTorch C++20 Multimodal Director + Explicit Isochrony
// Drives google/gemma-4-12B-it-qat-q4_0-gguf via C++ llama-server (Apache 2.0, native audio + vision + text).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "dubsync/isochrony.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

std::string base64_encode(const unsigned char* data, size_t len) {
    static constexpr char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 0x3F]);
        out.push_back(tbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? tbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? tbl[v & 0x3F] : '=');
    }
    return out;
}

std::string read_file_b64(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::vector<unsigned char> buf((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
    return base64_encode(buf.data(), buf.size());
}

std::vector<std::string> extract_annotated_keyframes_b64(
    const std::string& video_path,
    bool multi_speaker,
    const std::string& debug_dir = "") {
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) throw std::runtime_error("Failed to open video: " + video_path);
    double total_frames = cap.get(cv::CAP_PROP_FRAME_COUNT);
    if (total_frames < 1.0) total_frames = 25.0;

    static constexpr double fracs[4] = {0.15, 0.40, 0.65, 0.85};
    std::vector<std::string> results;

    for (int k = 0; k < 4; ++k) {
        int fidx = std::clamp(static_cast<int>(total_frames * fracs[k]), 0,
                              std::max(0, static_cast<int>(total_frames) - 1));
        cap.set(cv::CAP_PROP_POS_FRAMES, fidx);
        cv::Mat frame;
        if (!cap.read(frame) || frame.empty()) continue;

        if (frame.cols > 768) {
            double sc = 768.0 / frame.cols;
            cv::resize(frame, frame, cv::Size(768, std::max(1, static_cast<int>(frame.rows * sc))),
                       0, 0, cv::INTER_AREA);
        }
        if (multi_speaker) {
            int mid = frame.cols / 2;
            cv::line(frame, cv::Point(mid, 0), cv::Point(mid, frame.rows),
                     cv::Scalar(255, 255, 255), 2);
            cv::rectangle(frame, cv::Rect(10, 10, 96, 30), cv::Scalar(42, 23, 15), cv::FILLED);
            cv::putText(frame, "[LEFT]", cv::Point(18, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(248, 189, 56), 2);
            cv::rectangle(frame, cv::Rect(frame.cols - 110, 10, 100, 30), cv::Scalar(42, 23, 15),
                          cv::FILLED);
            cv::putText(frame, "[RIGHT]", cv::Point(frame.cols - 102, 30), cv::FONT_HERSHEY_SIMPLEX,
                        0.6, cv::Scalar(153, 211, 52), 2);
        }
        if (!debug_dir.empty()) {
            fs::create_directories(debug_dir);
            cv::imwrite(debug_dir + "/kf_" + std::to_string(k) + ".jpg", frame);
        }
        std::vector<uchar> jpg;
        cv::imencode(".jpg", frame, jpg, {cv::IMWRITE_JPEG_QUALITY, 85});
        results.push_back(base64_encode(jpg.data(), jpg.size()));
    }
    return results;
}

size_t curl_write_cb(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t total = size * nmemb;
    static_cast<std::string*>(userp)->append(static_cast<char*>(contents), total);
    return total;
}

std::string http_post_json(const std::string& url, const std::string& body) {
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");
    std::string response;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 300L);

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("HTTP request failed: ") + curl_easy_strerror(res));
    }
    if (http_code < 200 || http_code >= 300) {
        throw std::runtime_error("HTTP " + std::to_string(http_code) + ": " + response.substr(0, 600));
    }
    return response;
}

json extract_json_from_llm(const std::string& raw) {
    std::string s = raw;
    // Strip <thought>...</thought> or <think>...</think>
    for (const char* tag : {"</thought>", "</think>"}) {
        auto pos = s.rfind(tag);
        if (pos != std::string::npos) s = s.substr(pos + std::strlen(tag));
    }
    // Strip markdown fences if present
    auto f1 = s.find("```");
    if (f1 != std::string::npos) {
        auto nl = s.find('\n', f1);
        auto f2 = s.rfind("```");
        if (nl != std::string::npos && f2 != std::string::npos && f2 > nl) {
            s = s.substr(nl + 1, f2 - nl - 1);
        }
    }
    auto b = s.find('{');
    auto e = s.rfind('}');
    if (b == std::string::npos || e == std::string::npos || e <= b) {
        throw std::runtime_error("No JSON object in Gemma 4 output: " + raw.substr(0, 400));
    }
    return json::parse(s.substr(b, e - b + 1));
}

std::string lang_full_name(const std::string& code) {
    if (code == "es") return "Spanish";
    if (code == "fr") return "French";
    if (code == "de") return "German";
    if (code == "it") return "Italian";
    if (code == "pt") return "Portuguese";
    if (code == "ja") return "Japanese";
    if (code == "ko") return "Korean";
    if (code == "zh") return "Chinese (Mandarin)";
    return "English";
}

}  // namespace

int main(int argc, char** argv) {
    std::string server_url = "http://127.0.0.1:8080/v1/chat/completions";
    std::string video_path;
    std::string audio_16k_path;
    std::string segments_in_path;
    std::string out_json_path;
    std::string source_lang = "en";
    std::string target_lang = "es";
    std::string accent = "Castilian Spanish (Spain)";
    std::string style_prompt;
    bool multi_speaker = false;
    bool enable_isochrony_retry = true;
    int max_tokens = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--server") server_url = next();
        else if (a == "--video") video_path = next();
        else if (a == "--audio") audio_16k_path = next();
        else if (a == "--segments") segments_in_path = next();
        else if (a == "--out") out_json_path = next();
        else if (a == "--source-lang") source_lang = next();
        else if (a == "--target-lang") target_lang = next();
        else if (a == "--accent") accent = next();
        else if (a == "--style") style_prompt = next();
        else if (a == "--multi-speaker") multi_speaker = true;
        else if (a == "--no-retry") enable_isochrony_retry = false;
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
    }

    if (segments_in_path.empty() || out_json_path.empty()) {
        std::cerr << "Usage: dubsync_director --video <mp4> --audio <16k.wav> "
                     "--segments <turns.json> --out <director_plan.json> "
                     "[--server http://127.0.0.1:8080/v1/chat/completions] "
                     "[--source-lang en] [--target-lang es] [--accent '...'] [--multi-speaker]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    json seg_doc = json::parse(std::ifstream(segments_in_path));
    json seg_array = seg_doc.is_array() ? seg_doc : seg_doc.at("segments");

    std::vector<dubsync::SyllableBudget> budgets;
    json payload_segs = json::array();
    for (size_t i = 0; i < seg_array.size(); ++i) {
        const auto& s = seg_array[i];
        double st = s.value("start", 0.0);
        double en = s.value("end", st + 1.0);
        std::string txt = s.value("text", s.value("en", ""));
        auto b = dubsync::compute_syllable_budget(txt, en - st, source_lang, target_lang);
        budgets.push_back(b);
        payload_segs.push_back({
            {"index", static_cast<int>(i)},
            {"initial_speaker_id", s.value("speaker_id", s.value("speaker", "SPEAKER_00"))},
            {"initial_speaker_slot", s.value("speaker_slot", multi_speaker ? "left" : "auto")},
            {"start_s", std::round(st * 100.0) / 100.0},
            {"end_s", std::round(en * 100.0) / 100.0},
            {"duration_s", std::round((en - st) * 100.0) / 100.0},
            {"source_syllables", b.source_syllables},
            {"target_syllables_min", b.min_syllables},
            {"target_syllables_max", b.max_syllables},
            {"source_text", txt}
        });
    }

    std::ostringstream sys;
    sys << "You are DubSync Studio's Multimodal Dubbing Director (Gemma 4 12B).\n"
        << "You receive 4 video keyframes, the 16 kHz vocals audio, and pre-segmented timed ASR turns.\n"
        << "Adapt the dialogue from " << lang_full_name(source_lang) << " into idiomatic, natural spoken "
        << lang_full_name(target_lang) << " for " << accent << ".\n"
        << "CRITICAL ISOCHRONY & DIRECTION RULES:\n";
    if (multi_speaker) {
        sys << "1. Inspect the 4 [LEFT]/[RIGHT] keyframes together with the audio to verify who speaks each turn. "
            << "Correct any acoustic misattribution! Assign speaker_id (SPEAKER_00, SPEAKER_01) and speaker_slot ('left' or 'right').\n";
    } else {
        sys << "1. Inspect the keyframes and audio to describe the speaker's age, gender, and delivery style. "
            << "Keep speaker_id='SPEAKER_00' and speaker_slot='auto'.\n";
    }
    sys << "2. Provide `speaker_casting`: a concise English VoiceDesign description per speaker_id "
        << "(age range, gender, vocal timbre, baseline energy, native " << accent << " delivery).\n"
        << "3. STRICT SYLLABLE-MATCHED ISOCHRONY: Every segment gives `source_syllables` and "
        << "`[target_syllables_min, target_syllables_max]`. Paraphrase and compress naturally "
        << "(use crisp everyday " << accent << " idioms, avoid wordy literal translations) so EVERY "
        << "`translated_text` fits INSIDE `[target_syllables_min, target_syllables_max]` syllables!\n"
        << "4. PER-TURN PROSODY & EMPHASIS DIRECTION (CRITICAL FOR NATURAL TTS):\n"
        << "   - Mirror the speaker's actual vocal tone, hesitations, and stress from the 16 kHz audio.\n"
        << "   - Use TTS-native punctuation inside `translated_text` (`...` for natural pauses/breaths, "
        << "`—` for pivots/interruptions, `¡!`/`¿?` for emphasis/rising intonation). NEVER put XML/SSML "
        << "or bracketed stage tags like `[laugh]` or `<emphasis>` inside `translated_text`.\n"
        << "   - For each segment, emit:\n"
        << "     * `delivery_mood`: one of `conversational`, `emphatic`, `amused`, `questioning`, `quiet`\n"
        << "     * `delivery_instruct`: 5-12 word English vocal direction (e.g., `warm amused chuckle, stressed punchline, relaxed pace`)\n"
        << "     * `energy_offset_db`: float in `[-4.0, 3.0]` matching original loudness (`0.0` normal, `-2.5` quiet aside, `+2.0` emphatic)\n"
        << "5. Preserve exact segment indices and count.\n";
    if (!style_prompt.empty()) {
        sys << "6. Follow this custom dialect/style guidance: " << style_prompt << "\n";
    }
    sys << "Output ONLY valid JSON matching:\n"
        << R"({"speaker_casting":{"SPEAKER_00":"..."},"segments":[{"index":0,"speaker_id":"SPEAKER_00","speaker_slot":"left","delivery_mood":"conversational","delivery_instruct":"...","energy_offset_db":0.0,"translated_text":"..."}]})";

    json user_content = json::array();
    if (!video_path.empty()) {
        auto kfs = extract_annotated_keyframes_b64(video_path, multi_speaker);
        for (const auto& b64 : kfs) {
            user_content.push_back({
                {"type", "image_url"},
                {"image_url", {{"url", "data:image/jpeg;base64," + b64}}}
            });
        }
    }
    if (!audio_16k_path.empty() && fs::exists(audio_16k_path)) {
        user_content.push_back({
            {"type", "input_audio"},
            {"input_audio", {{"data", read_file_b64(audio_16k_path)}, {"format", "wav"}}}
        });
    }
    json user_payload = {
        {"source_lang", source_lang},
        {"target_lang", target_lang},
        {"accent", accent},
        {"multi_speaker", multi_speaker},
        {"segments", payload_segs}
    };
    user_content.push_back({{"type", "text"}, {"text", user_payload.dump(2)}});

    json req = {
        {"model", "gemma-4-12b"},
        {"temperature", 0.1},
        {"max_tokens", max_tokens},
        {"messages", {
            {{"role", "system"}, {"content", sys.str()}},
            {{"role", "user"}, {"content", user_content}}
        }}
    };

    std::cout << "[dubsync_director] Calling C++ llama-server (" << payload_segs.size()
              << " segments, multi_speaker=" << multi_speaker << ")..." << std::endl;
    std::string raw_resp = http_post_json(server_url, req.dump());
    json resp_json = json::parse(raw_resp);
    std::string content = resp_json.at("choices").at(0).at("message").at("content").get<std::string>();
    json plan = extract_json_from_llm(content);

    // Map translated texts, prosody tags & run deterministic C++ syllable isochrony audit!
    std::vector<std::string> translations(seg_array.size());
    std::vector<std::string> spk_ids(seg_array.size());
    std::vector<std::string> spk_slots(seg_array.size());
    std::vector<std::string> moods(seg_array.size(), "conversational");
    std::vector<std::string> instructs(seg_array.size());
    std::vector<double> energy_dbs(seg_array.size(), 0.0);
    for (size_t i = 0; i < seg_array.size(); ++i) {
        spk_ids[i] = seg_array[i].value("speaker_id", seg_array[i].value("speaker", "SPEAKER_00"));
        spk_slots[i] = seg_array[i].value("speaker_slot", multi_speaker ? "left" : "auto");
    }
    for (const auto& item : plan.at("segments")) {
        int idx = item.value("index", -1);
        if (idx >= 0 && static_cast<size_t>(idx) < seg_array.size()) {
            translations[idx] = item.value("translated_text", item.value("text", ""));
            if (item.contains("speaker_id")) spk_ids[idx] = item["speaker_id"].get<std::string>();
            if (item.contains("speaker_slot")) spk_slots[idx] = item["speaker_slot"].get<std::string>();
            if (item.contains("delivery_mood") && item["delivery_mood"].is_string()) {
                std::string m = item["delivery_mood"].get<std::string>();
                if (m == "conversational" || m == "emphatic" || m == "amused" || m == "questioning" || m == "quiet") {
                    moods[idx] = m;
                }
            }
            if (item.contains("delivery_instruct") && item["delivery_instruct"].is_string()) {
                instructs[idx] = item["delivery_instruct"].get<std::string>();
            }
            if (item.contains("energy_offset_db") && item["energy_offset_db"].is_number()) {
                energy_dbs[idx] = std::clamp(item["energy_offset_db"].get<double>(), -4.0, 3.0);
            }
        }
    }

    auto violations = dubsync::audit_isochrony(translations, budgets, target_lang, 1.18);
    int tightened_count = 0;

    if (enable_isochrony_retry && !violations.empty()) {
        std::cout << "[dubsync_director] Isochrony audit flagged " << violations.size()
                  << " segment(s) — running 1-shot C++ tightening pass..." << std::endl;
        json fix_items = json::array();
        for (const auto& v : violations) {
            fix_items.push_back({
                {"index", v.index},
                {"source_text", payload_segs[v.index]["source_text"]},
                {"current_translation", translations[v.index]},
                {"actual_syllables", v.actual_syllables},
                {"required_syllables_min", v.min_syllables},
                {"required_syllables_max", v.max_syllables},
                {"issue", v.direction}
            });
        }
        std::ostringstream fix_prompt;
        fix_prompt << "Rewrite ONLY the following " << accent
                   << " dubbing lines so each strictly fits inside [required_syllables_min, required_syllables_max] "
                   << "syllables while preserving natural spoken meaning and tone.\n"
                   << "Return ONLY JSON: {\"rewrites\":[{\"index\":0,\"translated_text\":\"...\"}]}\n"
                   << fix_items.dump(2);

        json fix_req = {
            {"model", "gemma-4-12b"},
            {"temperature", 0.1},
            {"max_tokens", 1024},
            {"messages", {
                {{"role", "system"}, {"content", "You are an expert ADR dubbing script adapter specializing in syllable-matched isochrony. Output ONLY valid JSON."}},
                {{"role", "user"}, {"content", fix_prompt.str()}}
            }}
        };
        try {
            std::string fix_raw = http_post_json(server_url, fix_req.dump());
            json fix_resp = json::parse(fix_raw);
            std::string fix_content = fix_resp.at("choices").at(0).at("message").at("content").get<std::string>();
            json fix_json = extract_json_from_llm(fix_content);
            for (const auto& rw : fix_json.at("rewrites")) {
                int idx = rw.value("index", -1);
                std::string nt = rw.value("translated_text", "");
                if (idx >= 0 && static_cast<size_t>(idx) < translations.size() && !nt.empty()) {
                    int old_syl = dubsync::count_syllables(translations[idx], target_lang);
                    int new_syl = dubsync::count_syllables(nt, target_lang);
                    int tgt = budgets[idx].target_syllables;
                    // Keep rewrite if it moved closer to target syllable budget
                    if (std::abs(new_syl - tgt) < std::abs(old_syl - tgt)) {
                        std::cout << "  [tightened T" << idx << "] " << old_syl << " -> " << new_syl
                                  << " syl (target " << tgt << "): " << nt << std::endl;
                        translations[idx] = nt;
                        tightened_count++;
                    }
                }
            }
        } catch (const std::exception& ex) {
            std::cerr << "[dubsync_director] Warning: isochrony retry skipped: " << ex.what() << std::endl;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    json out_segs = json::array();
    double sum_ratio = 0.0;
    for (size_t i = 0; i < seg_array.size(); ++i) {
        int actual_syl = dubsync::count_syllables(translations[i], target_lang);
        double ratio = static_cast<double>(actual_syl) / std::max(1, budgets[i].target_syllables);
        sum_ratio += ratio;
        out_segs.push_back({
            {"index", static_cast<int>(i)},
            {"speaker_id", spk_ids[i]},
            {"speaker_slot", spk_slots[i]},
            {"start", seg_array[i].value("start", 0.0)},
            {"end", seg_array[i].value("end", 1.0)},
            {"source_text", payload_segs[i]["source_text"]},
            {"translated_text", translations[i]},
            {"delivery_mood", moods[i]},
            {"delivery_instruct", instructs[i]},
            {"energy_offset_db", std::round(energy_dbs[i] * 100.0) / 100.0},
            {"source_syllables", budgets[i].source_syllables},
            {"target_syllables", budgets[i].target_syllables},
            {"actual_syllables", actual_syl},
            {"isochrony_ratio", std::round(ratio * 1000.0) / 1000.0}
        });
    }

    json final_out = {
        {"model", "google/gemma-4-12B-it-qat-q4_0-gguf"},
        {"runtime", "llama.cpp CUDA (Zero-PyTorch C++)"},
        {"wall_s", std::round(wall_s * 1000.0) / 1000.0},
        {"initial_isochrony_violations", static_cast<int>(violations.size())},
        {"tightened_segments", tightened_count},
        {"mean_isochrony_ratio", seg_array.empty() ? 1.0 : std::round((sum_ratio / seg_array.size()) * 1000.0) / 1000.0},
        {"speaker_casting", plan.value("speaker_casting", json::object())},
        {"segments", out_segs}
    };

    std::ofstream ofs(out_json_path);
    ofs << final_out.dump(2) << "\n";
    std::cout << "[dubsync_director] Done in " << wall_s << "s | mean isochrony ratio="
              << final_out["mean_isochrony_ratio"] << " | tightened=" << tightened_count << std::endl;
    return 0;
}
