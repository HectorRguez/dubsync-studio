#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dubsync {

struct AudioBuffer {
    int sample_rate = 44100;
    int channels = 1;
    // Interleaved float samples in [-1.0, 1.0]
    std::vector<float> samples;

    size_t num_frames() const {
        return channels > 0 ? samples.size() / static_cast<size_t>(channels) : 0;
    }

    double duration_s() const {
        return sample_rate > 0 ? static_cast<double>(num_frames()) / sample_rate : 0.0;
    }
};

inline AudioBuffer read_wav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open WAV: " + path);

    char riff[4];
    uint32_t chunk_size = 0;
    char wave[4];
    f.read(riff, 4);
    f.read(reinterpret_cast<char*>(&chunk_size), 4);
    f.read(wave, 4);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) {
        throw std::runtime_error("Invalid WAV header: " + path);
    }

    uint16_t audio_format = 1;
    uint16_t num_channels = 1;
    uint32_t sample_rate = 44100;
    uint16_t bits_per_sample = 16;
    std::vector<uint8_t> raw_data;

    while (f && !f.eof()) {
        char id[4];
        uint32_t sz = 0;
        if (!f.read(id, 4) || !f.read(reinterpret_cast<char*>(&sz), 4)) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(sz);
            f.read(reinterpret_cast<char*>(fmt.data()), sz);
            if (sz >= 16) {
                std::memcpy(&audio_format, fmt.data() + 0, 2);
                std::memcpy(&num_channels, fmt.data() + 2, 2);
                std::memcpy(&sample_rate, fmt.data() + 4, 4);
                std::memcpy(&bits_per_sample, fmt.data() + 14, 2);
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            raw_data.resize(sz);
            f.read(reinterpret_cast<char*>(raw_data.data()), sz);
        } else {
            f.seekg(static_cast<std::streamoff>(sz + (sz & 1)), std::ios::cur);
        }
    }

    AudioBuffer buf;
    buf.sample_rate = static_cast<int>(sample_rate);
    buf.channels = static_cast<int>(num_channels);

    if (audio_format == 1 && bits_per_sample == 16) {
        size_t n = raw_data.size() / 2;
        buf.samples.resize(n);
        const auto* ptr = reinterpret_cast<const int16_t*>(raw_data.data());
        for (size_t i = 0; i < n; ++i) buf.samples[i] = ptr[i] / 32768.0f;
    } else if (audio_format == 3 && bits_per_sample == 32) {
        size_t n = raw_data.size() / 4;
        buf.samples.resize(n);
        std::memcpy(buf.samples.data(), raw_data.data(), n * 4);
    } else {
        throw std::runtime_error("Unsupported WAV format/bit-depth in: " + path);
    }
    return buf;
}

inline void write_wav_pcm16(const std::string& path, const AudioBuffer& buf) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to create WAV: " + path);

    uint16_t num_channels = static_cast<uint16_t>(buf.channels);
    uint32_t sample_rate = static_cast<uint32_t>(buf.sample_rate);
    uint16_t bits_per_sample = 16;
    uint16_t block_align = num_channels * (bits_per_sample / 8);
    uint32_t byte_rate = sample_rate * block_align;
    uint32_t data_bytes = static_cast<uint32_t>(buf.samples.size() * 2);
    uint32_t riff_size = 36 + data_bytes;

    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    uint32_t fmt_size = 16;
    uint16_t pcm_fmt = 1;
    f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&pcm_fmt), 2);
    f.write(reinterpret_cast<const char*>(&num_channels), 2);
    f.write(reinterpret_cast<const char*>(&sample_rate), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_bytes), 4);

    std::vector<int16_t> pcm(buf.samples.size());
    for (size_t i = 0; i < buf.samples.size(); ++i) {
        float x = std::clamp(buf.samples[i], -1.0f, 1.0f);
        pcm[i] = static_cast<int16_t>(std::lrintf(x * 32767.0f));
    }
    f.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
}

inline AudioBuffer to_mono(const AudioBuffer& in) {
    if (in.channels == 1) return in;
    AudioBuffer out;
    out.sample_rate = in.sample_rate;
    out.channels = 1;
    size_t nf = in.num_frames();
    out.samples.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < in.channels; ++c) acc += in.samples[i * in.channels + c];
        out.samples[i] = acc / static_cast<float>(in.channels);
    }
    return out;
}

inline AudioBuffer resample_linear(const AudioBuffer& in, int target_sr) {
    if (in.sample_rate == target_sr) return in;
    size_t in_frames = in.num_frames();
    if (in_frames == 0) return {target_sr, in.channels, {}};

    size_t out_frames = std::max<size_t>(
        1, static_cast<size_t>(std::llround(static_cast<double>(in_frames) * target_sr / in.sample_rate)));
    AudioBuffer out;
    out.sample_rate = target_sr;
    out.channels = in.channels;
    out.samples.resize(out_frames * in.channels);

    double ratio = static_cast<double>(in.sample_rate) / target_sr;
    for (size_t i = 0; i < out_frames; ++i) {
        double src = i * ratio;
        size_t idx0 = std::min(in_frames - 1, static_cast<size_t>(src));
        size_t idx1 = std::min(in_frames - 1, idx0 + 1);
        float frac = static_cast<float>(src - idx0);
        for (int c = 0; c < in.channels; ++c) {
            float a = in.samples[idx0 * in.channels + c];
            float b = in.samples[idx1 * in.channels + c];
            out.samples[i * in.channels + c] = a + (b - a) * frac;
        }
    }
    return out;
}

inline double compute_rms_db(const AudioBuffer& buf) {
    if (buf.samples.empty()) return -120.0;
    double acc = 0.0;
    for (float x : buf.samples) acc += static_cast<double>(x) * x;
    double rms = std::sqrt(acc / static_cast<double>(buf.samples.size()));
    return 20.0 * std::log10(std::max(rms, 1e-7));
}

// Trim leading/trailing near-silence (below peak - threshold_db) while keeping a small natural pad
inline AudioBuffer trim_silence(const AudioBuffer& in, float threshold_db = 30.0f, double pad_s = 0.025) {
    if (in.samples.empty() || in.channels <= 0) return in;
    size_t nf = in.num_frames();
    float peak = 0.0f;
    for (float x : in.samples) peak = std::max(peak, std::fabs(x));
    if (peak < 1e-5f) return in;

    float thresh = peak * std::pow(10.0f, -threshold_db / 20.0f);
    size_t first = nf, last = 0;
    for (size_t i = 0; i < nf; ++i) {
        float m = 0.0f;
        for (int c = 0; c < in.channels; ++c) m = std::max(m, std::fabs(in.samples[i * in.channels + c]));
        if (m >= thresh) {
            if (first == nf) first = i;
            last = i;
        }
    }
    if (first >= nf || last < first) return in;
    size_t pad = static_cast<size_t>(std::llround(pad_s * in.sample_rate));
    size_t s0 = (first > pad) ? (first - pad) : 0;
    size_t s1 = std::min(nf, last + 1 + pad);
    if (s1 - s0 < static_cast<size_t>(in.sample_rate * 0.12)) return in;

    AudioBuffer out{in.sample_rate, in.channels, {}};
    out.samples.assign(
        in.samples.begin() + static_cast<std::ptrdiff_t>(s0 * in.channels),
        in.samples.begin() + static_cast<std::ptrdiff_t>(s1 * in.channels));
    return out;
}

// Normalize active speech RMS to target_dbfs (clamping gain to +/-10 dB to avoid boosting noise)
inline void normalize_speech_rms_inplace(AudioBuffer& buf, double target_dbfs = -18.0) {
    if (buf.samples.empty()) return;
    double cur_db = compute_rms_db(buf);
    if (cur_db < -50.0) return;
    double delta_db = std::clamp(target_dbfs - cur_db, -10.0, 10.0);
    float g = static_cast<float>(std::pow(10.0, delta_db / 20.0));
    float peak = 0.0f;
    for (float x : buf.samples) peak = std::max(peak, std::fabs(x));
    if (peak * g > 0.92f) g = 0.92f / std::max(peak, 1e-6f);
    for (float& x : buf.samples) x *= g;
}

// Automatically detects whether separated background stem contains genuine music/SFX
// versus quiet vocal-bleed in a dry speech-only room, and applies smooth gating if dry.
inline void gate_dry_room_bleed(AudioBuffer& bg, const AudioBuffer& vocals) {
    double bg_db = compute_rms_db(bg);
    double voc_db = compute_rms_db(vocals);
    // If background is > 20 dB quieter than vocals and below -34 dBFS, it is a dry studio room
    // with faint residual vocal leakage — attenuate smoothly to pure room floor (-18 dB).
    if (bg_db < -32.0 && (voc_db - bg_db) > 18.0) {
        constexpr float atten = 0.125f;  // -18 dB
        for (float& x : bg.samples) x *= atten;
    }
}

inline void mix_into_timeline(
    AudioBuffer& canvas,
    const AudioBuffer& clip,
    double start_s,
    float gain = 1.0f,
    double fade_s = 0.012) {
    AudioBuffer aligned = clip;
    if (aligned.sample_rate != canvas.sample_rate) {
        aligned = resample_linear(aligned, canvas.sample_rate);
    }
    size_t start_frame = static_cast<size_t>(std::max<long long>(0LL, std::llround(start_s * canvas.sample_rate)));
    size_t canvas_frames = canvas.num_frames();
    size_t clip_frames = aligned.num_frames();
    size_t fade_frames = static_cast<size_t>(std::llround(fade_s * canvas.sample_rate));

    for (size_t i = 0; i < clip_frames && (start_frame + i) < canvas_frames; ++i) {
        float env = 1.0f;
        if (fade_frames > 0) {
            if (i < fade_frames) env = static_cast<float>(i) / fade_frames;
            if (clip_frames - 1 - i < fade_frames) {
                env = std::min(env, static_cast<float>(clip_frames - 1 - i) / fade_frames);
            }
        }
        float w = gain * env;
        for (int c = 0; c < canvas.channels; ++c) {
            int src_c = (aligned.channels == 1) ? 0 : std::min(c, aligned.channels - 1);
            canvas.samples[(start_frame + i) * canvas.channels + c] +=
                aligned.samples[i * aligned.channels + src_c] * w;
        }
    }
}

inline void soft_limit_inplace(AudioBuffer& buf, float ceiling = 0.96f) {
    for (float& x : buf.samples) {
        if (std::fabs(x) > ceiling) {
            x = std::tanh(x / ceiling) * ceiling;
        }
    }
}

}  // namespace dubsync
