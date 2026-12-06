#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace dubsync {

struct SubtitleCue {
    double start_s = 0.0;
    double end_s = 1.0;
    std::string speaker_label;
    std::string text;
};

inline std::string fmt_srt_time(double t) {
    if (t < 0.0) t = 0.0;
    int total_ms = static_cast<int>(std::llround(t * 1000.0));
    int ms = total_ms % 1000;
    int total_s = total_ms / 1000;
    int s = total_s % 60;
    int m = (total_s / 60) % 60;
    int h = total_s / 3600;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d,%03d", h, m, s, ms);
    return buf;
}

inline std::string fmt_vtt_time(double t) {
    std::string s = fmt_srt_time(t);
    auto pos = s.find(',');
    if (pos != std::string::npos) s[pos] = '.';
    return s;
}

inline void write_subtitles(
    const std::string& srt_path,
    const std::string& vtt_path,
    const std::vector<SubtitleCue>& cues,
    bool include_speaker_labels = true) {
    std::ofstream srt(srt_path);
    std::ofstream vtt(vtt_path);
    vtt << "WEBVTT\n\n";

    int idx = 1;
    for (size_t i = 0; i < cues.size(); ++i) {
        const auto& c = cues[i];
        if (c.text.empty()) continue;
        // Clamp cue end cleanly before the next cue starts so burned subtitles never overlap
        double end_s = c.end_s;
        for (size_t j = i + 1; j < cues.size(); ++j) {
            if (!cues[j].text.empty()) {
                if (cues[j].start_s > c.start_s + 0.20) {
                    end_s = std::min(end_s, cues[j].start_s - 0.04);
                }
                break;
            }
        }
        std::string line = (include_speaker_labels && !c.speaker_label.empty())
                               ? ("[" + c.speaker_label + "] " + c.text)
                               : c.text;
        srt << idx << "\n"
            << fmt_srt_time(c.start_s) << " --> " << fmt_srt_time(end_s) << "\n"
            << line << "\n\n";
        vtt << fmt_vtt_time(c.start_s) << " --> " << fmt_vtt_time(end_s) << "\n"
            << line << "\n\n";
        idx++;
    }
}

}  // namespace dubsync
