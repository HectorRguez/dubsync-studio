// DubSync Studio — Zero-PyTorch C++20 Acoustic Diarization (WavLM-SV ONNX) + Timeline Mixer + Subtitles

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dubsync/audio_dsp.hpp"
#include "dubsync/subtitles.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

struct WordTok {
    double start = 0.0;
    double end = 0.0;
    std::string text;
};

struct Turn {
    int index = 0;
    double start = 0.0;
    double end = 0.0;
    std::string text;
    std::string speaker_id = "SPEAKER_00";
    std::string speaker_slot = "auto";
    std::vector<float> emb;
};

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return s;
}

bool ends_with_sentence_punct(const std::string& w) {
    if (w.empty()) return false;
    char c = w.back();
    return c == '.' || c == '?' || c == '!';
}

bool is_interjection(const std::string& w) {
    std::string lw = lower_ascii(w);
    while (!lw.empty() && !std::isalpha(static_cast<unsigned char>(lw.back()))) lw.pop_back();
    return lw == "okay" || lw == "ok" || lw == "yeah" || lw == "yep" || lw == "right" ||
           lw == "ready" || lw == "sure" || lw == "yes" || lw == "no";
}

// Segment word stream into clean dialogue turns, splitting on pauses >= 0.24s,
// sentence-ending punctuation, OR short conversational interjections to prevent banter merging!
std::vector<Turn> segment_words_into_turns(const std::vector<WordTok>& words, bool multi_speaker) {
    std::vector<Turn> turns;
    if (words.empty()) return turns;

    Turn cur;
    cur.start = words[0].start;
    cur.end = words[0].end;
    cur.text = words[0].text;
    int cur_words = 1;

    for (size_t i = 1; i < words.size(); ++i) {
        const auto& w = words[i];
        double gap = w.start - cur.end;
        double cur_dur = cur.end - cur.start;
        bool split = false;
        if (gap >= 0.24) split = true;
        if (ends_with_sentence_punct(words[i - 1].text) && (cur_dur >= 0.9 || multi_speaker)) split = true;
        if (multi_speaker && is_interjection(w.text) && cur_words >= 3 && gap >= 0.06) split = true;
        if (multi_speaker && is_interjection(words[i - 1].text) && cur_words <= 2 && gap >= 0.06) split = true;
        if (cur_dur >= 6.5) split = true;

        if (split) {
            cur.index = static_cast<int>(turns.size());
            turns.push_back(cur);
            cur = Turn{};
            cur.start = w.start;
            cur.end = w.end;
            cur.text = w.text;
            cur_words = 1;
        } else {
            cur.end = std::max(cur.end, w.end);
            cur.text += " " + w.text;
            cur_words++;
        }
    }
    cur.index = static_cast<int>(turns.size());
    turns.push_back(cur);
    return turns;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return static_cast<float>(dot / std::max(1e-9, std::sqrt(na * nb)));
}

int cmd_diarize(int argc, char** argv) {
    std::string words_json, vocals_wav, wavlm_onnx, out_json, ref_dir;
    int max_speakers = 1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--words") words_json = next();
        else if (a == "--vocals") vocals_wav = next();
        else if (a == "--wavlm") wavlm_onnx = next();
        else if (a == "--out") out_json = next();
        else if (a == "--ref-dir") ref_dir = next();
        else if (a == "--max-speakers") max_speakers = std::stoi(next());
    }

    auto t0 = std::chrono::steady_clock::now();
    json wdoc = json::parse(std::ifstream(words_json));
    std::vector<WordTok> words;
    // Accept either [{"start":..,"end":..,"word":..}] or whisper.cpp JSON format
    if (wdoc.is_array()) {
        for (const auto& item : wdoc) {
            std::string t = trim(item.value("word", item.value("text", "")));
            if (!t.empty()) words.push_back({item.value("start", 0.0), item.value("end", 0.0), t});
        }
    } else if (wdoc.contains("transcription")) {
        for (const auto& seg : wdoc["transcription"]) {
            if (seg.contains("tokens")) {
                std::string cur_w;
                double ws = -1.0, we = 0.0;
                for (const auto& tok : seg["tokens"]) {
                    std::string txt = tok.value("text", "");
                    if (txt.empty() || txt[0] == '[') continue;
                    double ts = tok["offsets"].value("from", 0) / 1000.0;
                    double te = tok["offsets"].value("to", 0) / 1000.0;
                    if (txt[0] == ' ' && !cur_w.empty()) {
                        words.push_back({ws, std::max(ws + 0.05, we), trim(cur_w)});
                        cur_w.clear();
                        ws = -1.0;
                    }
                    if (ws < 0.0) ws = ts;
                    we = std::max(we, te);
                    cur_w += txt;
                }
                if (!trim(cur_w).empty()) {
                    words.push_back({std::max(0.0, ws), std::max(ws + 0.05, we), trim(cur_w)});
                }
            } else {
                std::string t = trim(seg.value("text", ""));
                double ts = seg["offsets"].value("from", 0) / 1000.0;
                double te = seg["offsets"].value("to", 0) / 1000.0;
                if (!t.empty()) words.push_back({ts, te, t});
            }
        }
    }

    auto turns = segment_words_into_turns(words, max_speakers > 1);
    auto voc_raw = dubsync::read_wav(vocals_wav);
    auto voc_16k = dubsync::resample_linear(dubsync::to_mono(voc_raw), 16000);

    // Extract WavLM-SV embeddings in C++ ONNX Runtime when multi-speaker
    if (max_speakers > 1 && !wavlm_onnx.empty() && turns.size() >= 2) {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "dubsync_wavlm");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session sess(env, wavlm_onnx.c_str(), opts);
        Ort::AllocatorWithDefaultOptions alloc;
        std::string in_name = sess.GetInputNameAllocated(0, alloc).get();
        std::string out_name = sess.GetOutputNameAllocated(0, alloc).get();
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        for (auto& tr : turns) {
            size_t s0 = static_cast<size_t>(std::max(0.0, tr.start * 16000.0));
            size_t s1 = std::min(voc_16k.samples.size(), static_cast<size_t>(tr.end * 16000.0));
            std::vector<float> slice;
            if (s1 > s0) slice.assign(voc_16k.samples.begin() + s0, voc_16k.samples.begin() + s1);
            if (slice.size() < 4800) slice.resize(4800, 0.0f);  // pad min 0.3s for WavLM conv stack
            if (slice.size() > 96000) slice.resize(96000);      // cap 6s

            std::vector<int64_t> dims = {1, static_cast<int64_t>(slice.size())};
            auto in_t = Ort::Value::CreateTensor<float>(mem, slice.data(), slice.size(), dims.data(), 2);
            const char* ins[] = {in_name.c_str()};
            const char* outs[] = {out_name.c_str()};
            auto res = sess.Run(Ort::RunOptions{nullptr}, ins, &in_t, 1, outs, 1);
            const float* ep = res[0].GetTensorData<float>();
            size_t ec = res[0].GetTensorTypeAndShapeInfo().GetElementCount();
            tr.emb.assign(ep, ep + ec);
        }

        // Farthest-pair initialization + 10 iterations of spherical 2-means cosine clustering
        size_t seed_a = 0, seed_b = 1;
        float min_sim = 2.0f;
        for (size_t i = 0; i < turns.size(); ++i) {
            for (size_t j = i + 1; j < turns.size(); ++j) {
                float sim = cosine_sim(turns[i].emb, turns[j].emb);
                if (sim < min_sim) {
                    min_sim = sim;
                    seed_a = i;
                    seed_b = j;
                }
            }
        }
        std::vector<float> c0 = turns[seed_a].emb;
        std::vector<float> c1 = turns[seed_b].emb;
        std::vector<int> labels(turns.size(), 0);
        for (int iter = 0; iter < 10; ++iter) {
            for (size_t i = 0; i < turns.size(); ++i) {
                labels[i] = (cosine_sim(turns[i].emb, c0) >= cosine_sim(turns[i].emb, c1)) ? 0 : 1;
            }
            std::vector<float> n0(c0.size(), 0.0f), n1(c1.size(), 0.0f);
            int k0 = 0, k1 = 0;
            for (size_t i = 0; i < turns.size(); ++i) {
                auto& dst = (labels[i] == 0) ? n0 : n1;
                (labels[i] == 0 ? k0 : k1)++;
                for (size_t d = 0; d < dst.size(); ++d) dst[d] += turns[i].emb[d];
            }
            if (k0 > 0) c0 = n0;
            if (k1 > 0) c1 = n1;
        }
        // Canonicalize: SPEAKER_00 is the speaker with greater total duration
        double dur0 = 0.0, dur1 = 0.0;
        for (size_t i = 0; i < turns.size(); ++i) {
            (labels[i] == 0 ? dur0 : dur1) += (turns[i].end - turns[i].start);
        }
        bool flip = (dur1 > dur0);
        for (size_t i = 0; i < turns.size(); ++i) {
            int lbl = flip ? (1 - labels[i]) : labels[i];
            turns[i].speaker_id = (lbl == 0) ? "SPEAKER_00" : "SPEAKER_01";
            turns[i].speaker_slot = (lbl == 0) ? "left" : "right";
        }
    }

    // Export clean per-speaker solo reference WAVs (up to 7s concatenated) for Voice Cloning
    if (!ref_dir.empty()) {
        fs::create_directories(ref_dir);
        std::map<std::string, std::vector<float>> ref_audio;
        auto voc_24k = dubsync::resample_linear(dubsync::to_mono(voc_raw), 24000);
        for (const auto& tr : turns) {
            auto& buf = ref_audio[tr.speaker_id];
            if (buf.size() >= 7 * 24000) continue;
            size_t s0 = static_cast<size_t>(std::max(0.0, tr.start * 24000.0));
            size_t s1 = std::min(voc_24k.samples.size(), static_cast<size_t>(tr.end * 24000.0));
            if (s1 > s0) {
                buf.insert(buf.end(), voc_24k.samples.begin() + s0, voc_24k.samples.begin() + s1);
                buf.insert(buf.end(), 2400, 0.0f);  // 100ms pause between reference slices
            }
        }
        for (auto& [spk, samples] : ref_audio) {
            if (samples.size() > 8 * 24000) samples.resize(8 * 24000);
            dubsync::write_wav_pcm16(ref_dir + "/ref_" + spk + ".wav", {24000, 1, samples});
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json out = {{"wall_s", wall_s}, {"segments", json::array()}};
    for (const auto& tr : turns) {
        out["segments"].push_back({
            {"index", tr.index},
            {"start", std::round(tr.start * 1000.0) / 1000.0},
            {"end", std::round(tr.end * 1000.0) / 1000.0},
            {"text", tr.text},
            {"speaker_id", tr.speaker_id},
            {"speaker_slot", tr.speaker_slot}
        });
    }
    std::ofstream ofs(out_json);
    ofs << out.dump(2) << "\n";
    std::cout << "[dubsync_audio_tools:diarize] " << turns.size() << " turns in " << wall_s << "s\n";
    return 0;
}

int cmd_mix(int argc, char** argv) {
    std::string plan_json, clips_dir, bg_wav, out_dir;
    double duration_s = 0.0;
    float bg_gain = 1.0f;
    float max_tempo = 1.22f;
    bool label_speakers = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--plan") plan_json = next();
        else if (a == "--clips-dir") clips_dir = next();
        else if (a == "--bg") bg_wav = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--duration") duration_s = std::stod(next());
        else if (a == "--bg-gain") bg_gain = std::stof(next());
        else if (a == "--max-tempo") max_tempo = std::stof(next());
        else if (a == "--no-speaker-labels") label_speakers = false;
    }

    fs::create_directories(out_dir);
    json plan = json::parse(std::ifstream(plan_json));
    auto bg = dubsync::read_wav(bg_wav);
    const int sr = 44100;
    if (bg.sample_rate != sr) bg = dubsync::resample_linear(bg, sr);
    if (bg.channels == 1) {
        dubsync::AudioBuffer st{sr, 2, std::vector<float>(bg.samples.size() * 2)};
        for (size_t i = 0; i < bg.samples.size(); ++i) {
            st.samples[i * 2] = bg.samples[i];
            st.samples[i * 2 + 1] = bg.samples[i];
        }
        bg = std::move(st);
    }
    if (duration_s <= 0.0) duration_s = bg.duration_s();
    size_t total_frames = static_cast<size_t>(std::llround(duration_s * sr));

    dubsync::AudioBuffer master{sr, 2, std::vector<float>(total_frames * 2, 0.0f)};
    for (size_t i = 0; i < std::min(total_frames, bg.num_frames()); ++i) {
        master.samples[i * 2 + 0] = bg.samples[i * 2 + 0] * bg_gain;
        master.samples[i * 2 + 1] = bg.samples[i * 2 + 1] * bg_gain;
    }

    std::map<std::string, dubsync::AudioBuffer> dry_by_slot;
    std::map<std::string, double> slot_cursor;
    std::vector<dubsync::SubtitleCue> cues;

    const auto& segs = plan.at("segments");
    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& s = segs[i];
        int idx = s.value("index", static_cast<int>(i));
        double st = s.value("start", 0.0);
        double en = s.value("end", st + 1.0);
        std::string slot = s.value("speaker_slot", "auto");
        std::string spk = s.value("speaker_id", "SPEAKER_00");
        std::string txt = s.value("translated_text", "");

        std::string wav_path = clips_dir + "/seg_" + std::to_string(idx) + ".wav";
        if (!fs::exists(wav_path)) continue;

        auto clip = dubsync::read_wav(wav_path);
        // Compute available slot until next turn by the SAME speaker (allow brief natural overlap across speakers!)
        double next_same_start = duration_s;
        for (size_t j = i + 1; j < segs.size(); ++j) {
            if (segs[j].value("speaker_slot", "auto") == slot) {
                next_same_start = segs[j].value("start", duration_s);
                break;
            }
        }
        double placed_start = std::max(st, slot_cursor[slot]);
        double avail_dur = std::max(0.35, std::min(next_same_start - placed_start - 0.04, (en - st) * 1.18));
        if (clip.duration_s() > avail_dur && clip.duration_s() > 0.35) {
            double tempo = std::clamp(clip.duration_s() / avail_dur, 1.0, static_cast<double>(max_tempo));
            if (tempo > 1.03) {
                std::string fit_path = clips_dir + "/seg_" + std::to_string(idx) + "_fit.wav";
                char cmd[1024];
                std::snprintf(cmd, sizeof(cmd),
                              "ffmpeg -y -v error -i \"%s\" -filter:a \"atempo=%.4f\" \"%s\"",
                              wav_path.c_str(), tempo, fit_path.c_str());
                if (std::system(cmd) == 0 && fs::exists(fit_path)) {
                    clip = dubsync::read_wav(fit_path);
                }
            }
        }

        if (dry_by_slot.find(slot) == dry_by_slot.end()) {
            dry_by_slot[slot] = {sr, 1, std::vector<float>(total_frames, 0.0f)};
        }
        float energy_db = std::clamp(s.value("energy_offset_db", 0.0f), -4.0f, 3.0f);
        float mix_gain = std::pow(10.0f, energy_db / 20.0f);
        auto clip_mono = dubsync::to_mono(clip);
        dubsync::mix_into_timeline(dry_by_slot[slot], clip_mono, placed_start, 1.0f);
        dubsync::mix_into_timeline(master, clip_mono, placed_start, mix_gain);
        slot_cursor[slot] = placed_start + clip.duration_s() + 0.04;

        cues.push_back({placed_start, std::min(duration_s, placed_start + clip.duration_s()), spk, txt});
    }

    dubsync::soft_limit_inplace(master, 0.96f);
    dubsync::write_wav_pcm16(out_dir + "/master_mix.wav", master);
    for (auto& [slot, buf] : dry_by_slot) {
        dubsync::soft_limit_inplace(buf, 0.96f);
        dubsync::write_wav_pcm16(out_dir + "/dry_" + slot + ".wav", buf);
    }
    dubsync::write_subtitles(out_dir + "/subtitles.srt", out_dir + "/subtitles.vtt", cues, label_speakers);
    std::cout << "[dubsync_audio_tools:mix] Wrote master_mix.wav, " << dry_by_slot.size()
              << " dry slot track(s), and subtitles.srt/.vtt\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: dubsync_audio_tools <diarize|mix> [options...]\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "diarize") return cmd_diarize(argc, argv);
    if (mode == "mix") return cmd_mix(argc, argv);
    std::cerr << "Unknown subcommand: " << mode << "\n";
    return 1;
}
