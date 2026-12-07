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
    int speaker = 0;
    float margin = 0.0f;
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

// Segment word stream into coherent dialogue turns:
// - ALWAYS split when the word-level acoustic speaker switches (even on 0ms banter gaps!)
// - Keep continuous same-speaker thoughts together up to ~0.45s pauses so TTS gets natural runway
std::vector<Turn> segment_words_into_turns(const std::vector<WordTok>& words, bool multi_speaker) {
    std::vector<Turn> turns;
    if (words.empty()) return turns;

    auto make_turn = [&](const WordTok& w) {
        Turn t;
        t.start = w.start;
        t.end = w.end;
        t.text = w.text;
        t.speaker_id = (w.speaker == 0) ? "SPEAKER_00" : "SPEAKER_01";
        t.speaker_slot = multi_speaker ? ((w.speaker == 0) ? "left" : "right") : "auto";
        return t;
    };

    Turn cur = make_turn(words[0]);
    int cur_spk = words[0].speaker;

    for (size_t i = 1; i < words.size(); ++i) {
        const auto& w = words[i];
        double gap = w.start - cur.end;
        double cur_dur = cur.end - cur.start;
        bool split = false;
        if (multi_speaker && w.speaker != cur_spk) split = true;
        if (gap >= 0.45) split = true;
        if (ends_with_sentence_punct(words[i - 1].text) && cur_dur >= 4.0) split = true;
        if (cur_dur >= 8.0 && (gap >= 0.15 || ends_with_sentence_punct(words[i - 1].text))) split = true;
        if (cur_dur >= 10.0) split = true;

        if (split) {
            cur.index = static_cast<int>(turns.size());
            turns.push_back(cur);
            cur = make_turn(w);
            cur_spk = w.speaker;
        } else {
            cur.end = std::max(cur.end, w.end);
            cur.text += " " + w.text;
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

void l2_normalize(std::vector<float>& v) {
    double n = 0.0;
    for (float x : v) n += static_cast<double>(x) * x;
    double inv = 1.0 / std::max(1e-9, std::sqrt(n));
    for (float& x : v) x = static_cast<float>(x * inv);
}

void export_speaker_refs_from_segments(
    const json& segs,
    const dubsync::AudioBuffer& voc_raw,
    const std::string& ref_dir) {
    if (ref_dir.empty()) return;
    fs::create_directories(ref_dir);
    auto voc_24k = dubsync::resample_linear(dubsync::to_mono(voc_raw), 24000);

    // Prefer longer, cleaner solo turns (>= 0.8s) first so reference clips aren't tiny whispers
    struct Span { double start, end; };
    std::map<std::string, std::vector<Span>> spans_by_spk;
    for (const auto& s : segs) {
        std::string spk = s.value("speaker_id", "SPEAKER_00");
        double st = s.value("start", 0.0);
        double en = s.value("end", st);
        if (en > st + 0.15) spans_by_spk[spk].push_back({st, en});
    }

    for (auto& [spk, spans] : spans_by_spk) {
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return (a.end - a.start) > (b.end - b.start);
        });
        std::vector<float> buf;
        for (const auto& sp : spans) {
            if (buf.size() >= 7 * 24000) break;
            size_t s0 = static_cast<size_t>(std::max(0.0, sp.start * 24000.0));
            size_t s1 = std::min(voc_24k.samples.size(), static_cast<size_t>(sp.end * 24000.0));
            if (s1 > s0) {
                buf.insert(buf.end(), voc_24k.samples.begin() + s0, voc_24k.samples.begin() + s1);
                buf.insert(buf.end(), 2400, 0.0f);  // 100ms clean pause
            }
        }
        if (buf.size() > 8 * 24000) buf.resize(8 * 24000);
        if (!buf.empty()) {
            dubsync::AudioBuffer out{24000, 1, std::move(buf)};
            dubsync::normalize_speech_rms_inplace(out, -18.0);
            dubsync::write_wav_pcm16(ref_dir + "/ref_" + spk + ".wav", out);
        }
    }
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

    auto voc_raw = dubsync::read_wav(vocals_wav);
    auto voc_16k = dubsync::resample_linear(dubsync::to_mono(voc_raw), 16000);

    // Word-level sliding-window WavLM-SV diarization BEFORE grouping words into turns,
    // so rapid back-and-forth banter (<0.2s gaps) splits cleanly at the exact speaker change!
    if (max_speakers > 1 && !wavlm_onnx.empty() && words.size() >= 2 && voc_16k.samples.size() >= 8000) {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "dubsync_wavlm");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session sess(env, wavlm_onnx.c_str(), opts);
        Ort::AllocatorWithDefaultOptions alloc;
        std::string in_name = sess.GetInputNameAllocated(0, alloc).get();
        std::string out_name = sess.GetOutputNameAllocated(0, alloc).get();
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        struct WinEmb {
            double start = 0.0;
            double end = 0.0;
            std::vector<float> emb;
        };
        std::vector<WinEmb> wins;
        const size_t win_n = 16000;   // 1.00 s (stable WavLM-SV speaker identity)
        const size_t hop_n = 3200;    // 0.20 s hop
        for (size_t s0 = 0; s0 < voc_16k.samples.size(); s0 += hop_n) {
            size_t s1 = std::min(voc_16k.samples.size(), s0 + win_n);
            if (s1 - s0 < 6400) break;  // skip tiny tail < 0.4s
            double acc = 0.0;
            for (size_t k = s0; k < s1; ++k) acc += static_cast<double>(voc_16k.samples[k]) * voc_16k.samples[k];
            double rms = std::sqrt(acc / static_cast<double>(s1 - s0));
            if (rms < 0.012) continue;  // skip silence / room floor so silence never forms a cluster

            std::vector<float> slice(voc_16k.samples.begin() + s0, voc_16k.samples.begin() + s1);
            std::vector<int64_t> dims = {1, static_cast<int64_t>(slice.size())};
            auto in_t = Ort::Value::CreateTensor<float>(mem, slice.data(), slice.size(), dims.data(), 2);
            const char* ins[] = {in_name.c_str()};
            const char* outs[] = {out_name.c_str()};
            auto res = sess.Run(Ort::RunOptions{nullptr}, ins, &in_t, 1, outs, 1);
            const float* ep = res[0].GetTensorData<float>();
            size_t ec = res[0].GetTensorTypeAndShapeInfo().GetElementCount();
            WinEmb we{static_cast<double>(s0) / 16000.0, static_cast<double>(s1) / 16000.0, {ep, ep + ec}};
            l2_normalize(we.emb);
            wins.push_back(std::move(we));
        }

        if (wins.size() >= 4) {
            // Farthest-pair initialization + 15 iterations of spherical 2-means cosine clustering
            size_t seed_a = 0, seed_b = 1;
            float min_sim = 2.0f;
            for (size_t i = 0; i < wins.size(); ++i) {
                for (size_t j = i + 1; j < wins.size(); ++j) {
                    float sim = cosine_sim(wins[i].emb, wins[j].emb);
                    if (sim < min_sim) {
                        min_sim = sim;
                        seed_a = i;
                        seed_b = j;
                    }
                }
            }
            std::vector<float> c0 = wins[seed_a].emb;
            std::vector<float> c1 = wins[seed_b].emb;
            std::vector<int> wlbl(wins.size(), 0);
            for (int iter = 0; iter < 15; ++iter) {
                for (size_t i = 0; i < wins.size(); ++i) {
                    wlbl[i] = (cosine_sim(wins[i].emb, c0) >= cosine_sim(wins[i].emb, c1)) ? 0 : 1;
                }
                std::vector<float> n0(c0.size(), 0.0f), n1(c1.size(), 0.0f);
                int k0 = 0, k1 = 0;
                for (size_t i = 0; i < wins.size(); ++i) {
                    auto& dst = (wlbl[i] == 0) ? n0 : n1;
                    (wlbl[i] == 0 ? k0 : k1)++;
                    for (size_t d = 0; d < dst.size(); ++d) dst[d] += wins[i].emb[d];
                }
                if (k0 > 0) { l2_normalize(n0); c0 = std::move(n0); }
                if (k1 > 0) { l2_normalize(n1); c1 = std::move(n1); }
            }

            // Score each word by overlap-weighted cosine margin against (c0, c1)
            for (auto& w : words) {
                double w_mid = 0.5 * (w.start + w.end);
                double num = 0.0, den = 0.0;
                for (const auto& win : wins) {
                    double ov = std::min(w.end, win.end) - std::max(w.start, win.start);
                    if (ov <= 0.0) continue;
                    // Emphasize windows whose center is closest to this word (reduces cross-turn bleed!)
                    double w_center = 0.5 * (win.start + win.end);
                    double dist = std::fabs(w_center - w_mid);
                    double weight = ov * std::exp(-2.5 * dist);
                    float margin = cosine_sim(win.emb, c0) - cosine_sim(win.emb, c1);
                    num += weight * margin;
                    den += weight;
                }
                if (den > 1e-6) {
                    w.margin = static_cast<float>(num / den);
                    w.speaker = (w.margin >= 0.0f) ? 0 : 1;
                }
            }

            // Smooth short mid-sentence acoustic flickers (runs of 1-3 words / < 0.85s surrounded by same speaker)
            // while preserving real paused interjections ("okay", "yep", "ready") and strong acoustic switches
            for (int pass = 0; pass < 2; ++pass) {
                size_t i = 0;
                while (i < words.size()) {
                    size_t j = i + 1;
                    while (j < words.size() && words[j].speaker == words[i].speaker) ++j;
                    if (i > 0 && j < words.size() && words[i - 1].speaker == words[j].speaker) {
                        size_t run_len = j - i;
                        double run_dur = words[j - 1].end - words[i].start;
                        double gap_before = words[i].start - words[i - 1].end;
                        double gap_after = words[j].start - words[j - 1].end;
                        float avg_margin = 0.0f;
                        bool has_interj = false;
                        for (size_t k = i; k < j; ++k) {
                            avg_margin += std::fabs(words[k].margin);
                            if (is_interjection(words[k].text)) has_interj = true;
                        }
                        avg_margin /= static_cast<float>(run_len);
                        bool keep_turn = (run_dur >= 1.60) ||
                                         (run_dur >= 0.85 && run_len >= 4 && (gap_before >= 0.12 || gap_after >= 0.12)) ||
                                         (avg_margin > 0.18f && (gap_before >= 0.10 || gap_after >= 0.10)) ||
                                         (has_interj && (gap_before >= 0.10 || gap_after >= 0.10));
                        if (!keep_turn) {
                            for (size_t k = i; k < j; ++k) words[k].speaker = words[i - 1].speaker;
                        }
                    }
                    i = j;
                }
            }

            // Canonicalize: cluster 0 = speaker with greater total spoken duration
            double dur0 = 0.0, dur1 = 0.0;
            for (const auto& w : words) {
                (w.speaker == 0 ? dur0 : dur1) += std::max(0.05, w.end - w.start);
            }
            if (dur1 > dur0) {
                for (auto& w : words) w.speaker = 1 - w.speaker;
            }
        }
    }

    auto turns = segment_words_into_turns(words, max_speakers > 1);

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
    export_speaker_refs_from_segments(out["segments"], voc_raw, ref_dir);

    std::ofstream ofs(out_json);
    ofs << out.dump(2) << "\n";
    std::cout << "[dubsync_audio_tools:diarize] " << turns.size() << " turns in " << wall_s << "s\n";
    return 0;
}

int cmd_export_refs(int argc, char** argv) {
    std::string plan_json, vocals_wav, ref_dir;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--plan") plan_json = next();
        else if (a == "--vocals") vocals_wav = next();
        else if (a == "--ref-dir") ref_dir = next();
    }
    json plan = json::parse(std::ifstream(plan_json));
    auto voc_raw = dubsync::read_wav(vocals_wav);
    export_speaker_refs_from_segments(plan.at("segments"), voc_raw, ref_dir);
    std::cout << "[dubsync_audio_tools:export-refs] Rebuilt clean verified speaker references in " << ref_dir << "\n";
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

        auto clip = dubsync::trim_silence(dubsync::read_wav(wav_path));
        dubsync::normalize_speech_rms_inplace(clip, -18.0);
        // Compute available slot until next turn by the SAME speaker, while also preventing
        // long spillovers (>0.20s) on top of the other speaker's next turn
        double next_same_start = duration_s;
        double next_any_start = duration_s;
        if (i + 1 < segs.size()) next_any_start = segs[i + 1].value("start", duration_s);
        for (size_t j = i + 1; j < segs.size(); ++j) {
            if (segs[j].value("speaker_slot", "auto") == slot) {
                next_same_start = segs[j].value("start", duration_s);
                break;
            }
        }
        double placed_start = std::max(st, slot_cursor[slot]);
        double hard_end = std::min(next_same_start - 0.04, next_any_start + 0.20);
        double avail_dur = std::max(0.35, std::min(hard_end - placed_start, (en - st) * 1.18));
        if (clip.duration_s() > avail_dur && clip.duration_s() > 0.35) {
            double tempo = std::clamp(clip.duration_s() / avail_dur, 1.0, static_cast<double>(max_tempo));
            if (tempo > 1.03) {
                std::string trimmed_path = clips_dir + "/seg_" + std::to_string(idx) + "_trim.wav";
                std::string fit_path = clips_dir + "/seg_" + std::to_string(idx) + "_fit.wav";
                dubsync::write_wav_pcm16(trimmed_path, clip);
                char cmd[1024];
                std::snprintf(cmd, sizeof(cmd),
                              "ffmpeg -y -v error -i \"%s\" -filter:a \"atempo=%.4f\" \"%s\"",
                              trimmed_path.c_str(), tempo, fit_path.c_str());
                if (std::system(cmd) == 0 && fs::exists(fit_path)) {
                    clip = dubsync::read_wav(fit_path);
                    dubsync::normalize_speech_rms_inplace(clip, -18.0);
                }
            }
        }

        if (dry_by_slot.find(slot) == dry_by_slot.end()) {
            dry_by_slot[slot] = {sr, 1, std::vector<float>(total_frames, 0.0f)};
        }
        float energy_db = std::clamp(s.value("energy_offset_db", 0.0f), -2.0f, 2.0f);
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
        std::cerr << "Usage: dubsync_audio_tools <diarize|export-refs|mix> [options...]\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "diarize") return cmd_diarize(argc, argv);
    if (mode == "export-refs") return cmd_export_refs(argc, argv);
    if (mode == "mix") return cmd_mix(argc, argv);
    std::cerr << "Unknown subcommand: " << mode << "\n";
    return 1;
}
