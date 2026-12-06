// DubSync Studio — Unified Zero-PyTorch C++20 End-to-End Orchestrator (`dubsync_cli`)
// Chains all 5 stages in pure native C++ / CUDA / TensorRT / ONNX Runtime / GGML:
//   Stage 1: dubsync_stems     (BS-RoFormer ep_317 TensorRT FP16 + FFTW3 + auto dry-room gate)
//   Stage 2: whisper-cli + dubsync_audio_tools diarize (DTW word timestamps + WavLM-SV ORT clustering)
//   Stage 3: llama-server + dubsync_director (Gemma 4 12B QAT Q4_0 audio+vision + explicit syllable isochrony)
//   Stage 4: qwen-tts + qwen-codec + tts-server + dubsync_audio_tools mix (Zero-accent ICL TTS + .srt/.vtt)
//   Stage 5: dubsync_lipsync   (1-pass or 2-pass LatentSync v1.6 512x512 TensorRT + Apache-2.0 FaceMesh ORT)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include "dubsync/audio_dsp.hpp"
#include "dubsync/cost_model.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

int run_cmd(const std::string& cmd) {
    std::cout << "[dubsync_cli] $ " << cmd << std::endl;
    int rc = std::system(cmd.c_str());
    return rc;
}

void must_run(const std::string& cmd, const std::string& label) {
    int rc = run_cmd(cmd);
    if (rc != 0) throw std::runtime_error(label + " failed (exit " + std::to_string(rc) + ")");
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string lang_to_qwentts(const std::string& code) {
    if (code == "es") return "Spanish";
    if (code == "fr") return "French";
    if (code == "de") return "German";
    if (code == "it") return "Italian";
    if (code == "pt") return "Portuguese";
    if (code == "ja") return "Japanese";
    if (code == "ko") return "Korean";
    if (code == "zh") return "Chinese";
    if (code == "ru") return "Russian";
    return "English";
}

std::string default_anchor_phrase(const std::string& target_lang, const std::string& accent) {
    if (target_lang == "es") {
        if (accent.find("Mexic") != std::string::npos) {
            return "Qué onda, hoy vamos a platicar con calma sobre este tema que está buenísimo y súper interesante.";
        }
        if (accent.find("Argent") != std::string::npos || accent.find("Rioplat") != std::string::npos) {
            return "Che, hoy vamos a charlar tranquilos sobre este tema que la verdad está buenísimo y súper claro.";
        }
        return "Hola, hoy vamos a hablar con calma sobre este tema que resulta realmente interesante y muy claro.";
    }
    if (target_lang == "fr") {
        return "Bonjour, aujourd'hui nous allons discuter tranquillement de ce sujet vraiment passionnant et très clair.";
    }
    if (target_lang == "de") {
        return "Hallo, heute sprechen wir in aller Ruhe über dieses wirklich spannende und sehr interessante Thema.";
    }
    if (target_lang == "it") {
        return "Ciao, oggi parliamo con calma di questo argomento davvero interessante e molto chiaro per tutti.";
    }
    return "Hello, today we are going to talk calmly about this topic, which is genuinely clear and engaging.";
}

size_t discard_cb(void* p, size_t s, size_t n, void*) { (void)p; return s * n; }

bool wait_http_health(const std::string& url, int timeout_s = 120) {
    for (int i = 0; i < timeout_s * 2; ++i) {
        CURL* curl = curl_easy_init();
        if (curl) {
            curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
            curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, discard_cb);
            curl_easy_setopt(curl, CURLOPT_TIMEOUT, 2L);
            CURLcode res = curl_easy_perform(curl);
            long code = 0;
            curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
            curl_easy_cleanup(curl);
            if (res == CURLE_OK && code >= 200 && code < 500) return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return false;
}

std::string query_gpu_name() {
    FILE* p = popen("nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1", "r");
    if (!p) return "Unknown GPU";
    char buf[256] = {};
    if (fgets(buf, sizeof(buf), p)) {
        pclose(p);
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        return s;
    }
    pclose(p);
    return "Unknown GPU";
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_video, work_dir, out_video;
    std::string bin_dir = "/content/dubsync_cpp/build";
    std::string llama_dir = "/content/src/llama.cpp/build/bin";
    std::string whisper_bin = "/content/src/whisper.cpp/build/bin/whisper-cli";
    std::string qwentts_dir = "/content/src/qwentts.cpp/build";
    std::string models_dir = "/content/models_cpp";
    std::string trt_dir = "/content/trt_engines";
    std::string source_lang = "en";
    std::string target_lang = "es";
    std::string accent = "Castilian Spanish (Spain)";
    std::string style_prompt;
    int max_speakers = 1;
    int steps = 20;
    bool skip_silent_chunks = false;
    bool burn_subtitles = true;
    std::string external_vc_cmd;  // Optional hook if user wants external 5s VC; default uses pure C++ qwen-codec .spk+.rvq hybrid!

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--video") input_video = next();
        else if (a == "--work-dir") work_dir = next();
        else if (a == "--out") out_video = next();
        else if (a == "--bin-dir") bin_dir = next();
        else if (a == "--llama-dir") llama_dir = next();
        else if (a == "--whisper-bin") whisper_bin = next();
        else if (a == "--qwentts-dir") qwentts_dir = next();
        else if (a == "--models-dir") models_dir = next();
        else if (a == "--trt-dir") trt_dir = next();
        else if (a == "--source-lang") source_lang = next();
        else if (a == "--target-lang") target_lang = next();
        else if (a == "--accent") accent = next();
        else if (a == "--style") style_prompt = next();
        else if (a == "--max-speakers") max_speakers = std::stoi(next());
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--skip-silent-chunks") skip_silent_chunks = true;
        else if (a == "--no-burn-subtitles") burn_subtitles = false;
        else if (a == "--vc-cmd") external_vc_cmd = next();
    }

    if (input_video.empty() || work_dir.empty() || out_video.empty()) {
        std::cerr << "Usage: dubsync_cli --video <in.mp4> --work-dir <dir> --out <out.mp4> "
                     "[--target-lang es] [--accent '...'] [--max-speakers 1|2] [--steps 20] [--skip-silent-chunks]\n";
        return 1;
    }

    fs::create_directories(work_dir);
    std::vector<dubsync::StageTiming> timings;
    double t_all0 = now_s();

    // Normalize input video to 25fps + extract 44.1kHz stereo WAV
    std::string norm_video = work_dir + "/input_25fps.mp4";
    std::string mix_wav = work_dir + "/input_44k.wav";
    must_run("ffmpeg -y -v error -i \"" + input_video + "\" -r 25 -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p -an \"" + norm_video + "\"", "video_norm");
    must_run("ffmpeg -y -v error -i \"" + input_video + "\" -ac 2 -ar 44100 \"" + mix_wav + "\"", "audio_extract");
    double vid_dur = dubsync::read_wav(mix_wav).duration_s();

    // STAGE 1: BS-RoFormer TensorRT Stem Separation
    std::string voc_wav = work_dir + "/vocals.wav";
    std::string bg_wav = work_dir + "/bg.wav";
    {
        double t0 = now_s();
        must_run("\"" + bin_dir + "/dubsync_stems\" --in \"" + mix_wav + "\" --vocals \"" + voc_wav +
                 "\" --bg \"" + bg_wav + "\" --engine \"" + trt_dir + "/bs_roformer_ep317.plan\" --meta \"" +
                 models_dir + "/onnx/bs_roformer_meta.json\" --report-json \"" + work_dir + "/stage1_stems.json\"",
                 "stage1_stems");
        timings.push_back({"Stage 1: Stems", "BS-RoFormer TRT FP16", now_s() - t0, 0.0});
    }

    // STAGE 2: Zero-PyTorch ASR + DTW Word Timestamps + WavLM-SV ONNX Acoustic Diarization
    std::string voc_16k = work_dir + "/vocals_16k.wav";
    std::string turns_json = work_dir + "/turns.json";
    std::string ref_dir = work_dir + "/refs";
    {
        double t0 = now_s();
        must_run("ffmpeg -y -v error -i \"" + voc_wav + "\" -ac 1 -ar 16000 \"" + voc_16k + "\"", "voc_16k");
        std::string wh_prefix = work_dir + "/whisper_words";
        std::string wh_lib_dir = fs::path(whisper_bin).parent_path().string();
        must_run("LD_LIBRARY_PATH=\"" + wh_lib_dir + ":$LD_LIBRARY_PATH\" \"" + whisper_bin +
                 "\" -m \"" + models_dir + "/gguf/ggml-large-v3-turbo-q8_0.bin\" -f \"" +
                 voc_16k + "\" -l " + source_lang + " -ojf -of \"" + wh_prefix + "\" -nfa --dtw large.v3.turbo",
                 "stage2_whisper");
        must_run("\"" + bin_dir + "/dubsync_audio_tools\" diarize --words \"" + wh_prefix + ".json\" --vocals \"" +
                 voc_16k + "\" --wavlm \"" + models_dir + "/onnx/wavlm_sv.onnx\" --out \"" + turns_json +
                 "\" --ref-dir \"" + ref_dir + "\" --max-speakers " + std::to_string(max_speakers),
                 "stage2_diarize");
        timings.push_back({"Stage 2: ASR+Diarize", "whisper.cpp+WavLM ORT", now_s() - t0, 0.0});
    }

    // STAGE 3: Gemma 4 12B QAT Q4_0 Multimodal Director + Explicit Isochrony (llama.cpp CUDA)
    std::string plan_json = work_dir + "/director_plan.json";
    {
        double t0 = now_s();
        std::string srv_log = work_dir + "/llama_server.log";
        std::string srv_cmd = "LD_LIBRARY_PATH=\"" + llama_dir + ":$LD_LIBRARY_PATH\" \"" + llama_dir +
                              "/llama-server\" -m \"" + models_dir +
                              "/gguf/gemma-4-12b-it-qat-q4_0.gguf\" --mmproj \"" + models_dir +
                              "/gguf/mmproj-gemma-4-12b-it-qat-q4_0.gguf\" -ngl 99 -c 8192 -np 1 --reasoning-budget 0 --port 18080 --jinja > \"" +
                              srv_log + "\" 2>&1 & echo $! > \"" + work_dir + "/llama.pid\"";
        must_run(srv_cmd, "start_llama_server");
        if (!wait_http_health("http://127.0.0.1:18080/health", 120)) {
            std::system(("kill $(cat \"" + work_dir + "/llama.pid\") 2>/dev/null || true").c_str());
            throw std::runtime_error("llama-server failed to become ready");
        }
        std::string dir_cmd = "\"" + bin_dir + "/dubsync_director\" --server http://127.0.0.1:18080/v1/chat/completions "
                              "--video \"" + norm_video + "\" --audio \"" + voc_16k + "\" --segments \"" + turns_json +
                              "\" --out \"" + plan_json + "\" --source-lang " + source_lang +
                              " --target-lang " + target_lang + " --accent \"" + accent + "\"";
        if (max_speakers > 1) dir_cmd += " --multi-speaker";
        if (!style_prompt.empty()) dir_cmd += " --style \"" + style_prompt + "\"";
        int drc = run_cmd(dir_cmd);
        std::system(("kill $(cat \"" + work_dir + "/llama.pid\") 2>/dev/null || true").c_str());
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (drc != 0) throw std::runtime_error("stage3_director failed");
        timings.push_back({"Stage 3: Director+Iso", "Gemma 4 12B llama.cpp", now_s() - t0, 0.0});
    }

    // STAGE 4: Zero-Accent Voice Cloning + TTS (qwentts.cpp CUDA) + Timeline Mix + .srt/.vtt
    std::string clips_dir = work_dir + "/tts_clips";
    std::string audio_out_dir = work_dir + "/audio_out";
    fs::create_directories(clips_dir);
    json plan = json::parse(std::ifstream(plan_json));
    std::set<std::string> speakers;
    std::map<std::string, std::string> spk_to_slot;
    for (const auto& seg : plan.at("segments")) {
        std::string spk = seg.value("speaker_id", "SPEAKER_00");
        speakers.insert(spk);
        spk_to_slot[spk] = seg.value("speaker_slot", "auto");
    }
    {
        double t0 = now_s();
        std::string qlang = lang_to_qwentts(target_lang);
        std::string vd_model = models_dir + "/gguf/qwen-talker-1.7b-voicedesign-Q8_0.gguf";
        std::string base_model = models_dir + "/gguf/qwen-talker-1.7b-base-Q8_0.gguf";
        std::string codec_model = models_dir + "/gguf/qwen-tokenizer-12hz-BF16.gguf";
        std::string anchor_text = default_anchor_phrase(target_lang, accent);
        std::string anchor_txt_path = clips_dir + "/anchor_text.txt";
        { std::ofstream f(anchor_txt_path); f << anchor_text << "\n"; }

        // 4a. Lock each speaker's original voice timbre (.spk) once
        std::map<std::string, std::string> spk_file;
        std::map<std::string, std::string> base_casting;
        for (const auto& spk : speakers) {
            std::string instruct = "Natural adult native " + accent + " speaker, clear conversational tone";
            if (plan.contains("speaker_casting") && plan["speaker_casting"].contains(spk)) {
                instruct = plan["speaker_casting"][spk].get<std::string>();
            }
            base_casting[spk] = instruct;
            std::string orig_ref = ref_dir + "/ref_" + spk + ".wav";
            if (fs::exists(orig_ref)) {
                must_run("\"" + qwentts_dir + "/qwen-codec\" --model \"" + codec_model + "\" --talker \"" + base_model +
                         "\" -i \"" + orig_ref + "\"", "stage4_codec_orig_" + spk);
                spk_file[spk] = ref_dir + "/ref_" + spk + ".spk";
            }
        }

        // 4b. Cache one VoiceDesign native-accent .rvq anchor per distinct (speaker_id, delivery_mood)
        //     so each turn gets dynamic prosody/emphasis while keeping the exact locked original .spk timbre!
        std::map<std::string, std::string> mood_rvq_file;
        for (const auto& seg : plan.at("segments")) {
            std::string spk = seg.value("speaker_id", "SPEAKER_00");
            std::string mood = seg.value("delivery_mood", "conversational");
            std::string key = spk + "__" + mood;
            if (mood_rvq_file.count(key)) continue;

            std::string instruct = base_casting[spk];
            std::string turn_cue = seg.value("delivery_instruct", "");
            if (!turn_cue.empty()) {
                instruct += " Delivery mood (" + mood + "): " + turn_cue;
            } else if (mood != "conversational") {
                instruct += " Delivery mood: " + mood + ".";
            }
            // Strip embedded double quotes so CLI arg stays clean
            for (char& ch : instruct) if (ch == '"') ch = '\'';

            std::string vd_wav = clips_dir + "/vd_" + key + ".wav";
            must_run("\"" + qwentts_dir + "/qwen-tts\" --model \"" + vd_model + "\" --codec \"" + codec_model +
                     "\" --instruct \"" + instruct + "\" --lang " + qlang + " -o \"" + vd_wav + "\" < \"" +
                     anchor_txt_path + "\"", "stage4_voicedesign_" + key);
            must_run("\"" + qwentts_dir + "/qwen-codec\" --model \"" + codec_model + "\" --talker \"" + base_model +
                     "\" -i \"" + vd_wav + "\"", "stage4_codec_vd_" + key);
            mood_rvq_file[key] = clips_dir + "/vd_" + key + ".rvq";
            if (spk_file.find(spk) == spk_file.end()) {
                spk_file[spk] = clips_dir + "/vd_" + key + ".spk";
            }
        }

        // 4c. Synthesize every translated segment via Base-1.7B ICL (locked .spk + mood-matched .rvq!)
        for (const auto& seg : plan.at("segments")) {
            int idx = seg.value("index", 0);
            std::string spk = seg.value("speaker_id", "SPEAKER_00");
            std::string mood = seg.value("delivery_mood", "conversational");
            std::string key = spk + "__" + mood;
            std::string txt = seg.value("translated_text", "");
            if (txt.empty()) continue;
            std::string seg_txt = clips_dir + "/seg_" + std::to_string(idx) + ".txt";
            std::string seg_wav = clips_dir + "/seg_" + std::to_string(idx) + ".wav";
            { std::ofstream f(seg_txt); f << txt << "\n"; }
            must_run("\"" + qwentts_dir + "/qwen-tts\" --model \"" + base_model + "\" --codec \"" + codec_model +
                     "\" --ref-spk \"" + spk_file[spk] + "\" --ref-rvq \"" + mood_rvq_file[key] +
                     "\" --ref-text \"" + anchor_txt_path + "\" --lang " + qlang + " -o \"" + seg_wav +
                     "\" < \"" + seg_txt + "\"", "stage4_tts_seg_" + std::to_string(idx));
        }

        // 4d. Mix timeline + generate isolated dry stems + free .srt/.vtt
        must_run("\"" + bin_dir + "/dubsync_audio_tools\" mix --plan \"" + plan_json + "\" --clips-dir \"" +
                 clips_dir + "\" --bg \"" + bg_wav + "\" --out-dir \"" + audio_out_dir + "\" --duration " +
                 std::to_string(vid_dur) + (max_speakers <= 1 ? " --no-speaker-labels" : ""),
                 "stage4_mix");
        timings.push_back({"Stage 4: Voice+Mix", "qwentts.cpp GGML CUDA", now_s() - t0, 0.0});
    }

    // STAGE 5: 1-Pass or 2-Pass Zero-PyTorch TensorRT LatentSync v1.6 (512x512)
    std::string synced_video = norm_video;
    {
        double t0 = now_s();
        std::vector<std::string> slots;
        if (max_speakers > 1) {
            if (fs::exists(audio_out_dir + "/dry_left.wav")) slots.push_back("left");
            if (fs::exists(audio_out_dir + "/dry_right.wav")) slots.push_back("right");
        }
        if (slots.empty()) slots.push_back("auto");

        int pass_idx = 0;
        for (const auto& slot : slots) {
            pass_idx++;
            std::string dry_wav = audio_out_dir + "/dry_" + slot + ".wav";
            if (!fs::exists(dry_wav)) dry_wav = audio_out_dir + "/master_mix.wav";
            std::string next_vid = work_dir + "/lipsync_pass_" + std::to_string(pass_idx) + "_" + slot + ".mp4";

            // Emit active original intervals for this slot if skip_silent_chunks is enabled
            std::string iv_path = work_dir + "/active_" + slot + ".json";
            json ivs = json::array();
            for (const auto& seg : plan.at("segments")) {
                if (seg.value("speaker_slot", "auto") == slot) {
                    ivs.push_back({seg.value("start", 0.0), seg.value("end", 0.0)});
                }
            }
            { std::ofstream f(iv_path); f << ivs.dump(); }

            std::string ls_cmd = "\"" + bin_dir + "/dubsync_lipsync\" --video \"" + synced_video +
                                 "\" --audio \"" + dry_wav + "\" --out \"" + next_vid + "\" --engine-dir \"" +
                                 trt_dir + "\" --aux-dir \"" + models_dir + "/onnx\" --face-slot " + slot +
                                 " --steps " + std::to_string(steps) + " --report-json \"" + work_dir +
                                 "/stage5_pass" + std::to_string(pass_idx) + ".json\"";
            if (skip_silent_chunks && slots.size() > 1) {
                ls_cmd += " --skip-silent-chunks --active-intervals \"" + iv_path + "\"";
            }
            must_run(ls_cmd, "stage5_lipsync_" + slot);
            synced_video = next_vid;
        }
        timings.push_back({"Stage 5: Lip-Sync", "LatentSync TRT FP16", now_s() - t0, 0.0});
    }

    // Final Mux: lossless video copy + 192k AAC master mix + soft mov_text subtitles (+ optional clean burned-in)
    {
        double t0 = now_s();
        must_run("ffmpeg -y -v error -i \"" + synced_video + "\" -i \"" + audio_out_dir + "/master_mix.wav\" -i \"" +
                 audio_out_dir + "/subtitles.srt\" -map 0:v:0 -map 1:a:0 -map 2:0 -c:v copy -c:a aac -b:a 192k "
                 "-c:s mov_text -shortest \"" + out_video + "\"", "final_mux");
        if (burn_subtitles) {
            std::string sub_out = out_video;
            auto pos = sub_out.rfind(".mp4");
            if (pos != std::string::npos) sub_out.insert(pos, "_subtitled");
            else sub_out += "_subtitled.mp4";
            must_run("ffmpeg -y -v error -i \"" + out_video + "\" -vf \"subtitles='" + audio_out_dir +
                     "/subtitles.srt':force_style='FontName=Liberation Sans,FontSize=18,PrimaryColour=&H00FFFFFF,"
                     "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,Outline=1,MarginV=20'\" "
                     "-c:v libx264 -preset fast -crf 18 -c:a copy \"" + sub_out + "\"", "burn_subtitles");
        }
        timings.push_back({"Stage 6: Final Mux", "FFmpeg", now_s() - t0, 0.0});
    }

    double total_s = now_s() - t_all0;
    std::string gpu_name = query_gpu_name();
    std::cout << "\n" << dubsync::format_cost_report(gpu_name, vid_dur, timings, 0.44, 0.80) << std::endl;

    json report = {
        {"gpu", gpu_name},
        {"video_duration_s", vid_dur},
        {"total_s", total_s},
        {"rtf", total_s / std::max(0.01, vid_dur)},
        {"steps", steps},
        {"max_speakers", max_speakers},
        {"skip_silent_chunks", skip_silent_chunks},
        {"stages", json::array()}
    };
    for (const auto& st : timings) {
        report["stages"].push_back({{"stage", st.stage}, {"backend", st.backend}, {"seconds", st.seconds}});
    }
    std::ofstream rf(work_dir + "/benchmark_report.json");
    rf << report.dump(2) << "\n";
    return 0;
}
