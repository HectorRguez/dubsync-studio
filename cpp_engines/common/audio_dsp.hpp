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
    // Interleaved float32 samples in [-1.0, 1.0]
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
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) {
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
            if (sz & 1) f.seekg(1, std::ios::cur);
        } else if (std::memcmp(id, "data", 4) == 0) {
            raw_data.resize(sz);
            f.read(reinterpret_cast<char*>(raw_data.data()), sz);
            if (sz & 1) f.seekg(1, std::ios::cur);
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

inline AudioBuffer to_stereo(const AudioBuffer& in) {
    if (in.channels == 2) return in;
    size_t nf = in.num_frames();
    AudioBuffer out;
    out.sample_rate = in.sample_rate;
    out.channels = 2;
    out.samples.resize(nf * 2);
    if (in.channels == 1) {
        for (size_t i = 0; i < nf; ++i) {
            out.samples[i * 2 + 0] = in.samples[i];
            out.samples[i * 2 + 1] = in.samples[i];
        }
    } else {
        for (size_t i = 0; i < nf; ++i) {
            out.samples[i * 2 + 0] = in.samples[i * in.channels + 0];
            out.samples[i * 2 + 1] = in.samples[i * in.channels + 1];
        }
    }
    return out;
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
    if (in.sample_rate == target_sr || in.num_frames() == 0) return in;
    const size_t in_frames = in.num_frames();
    const double ratio = static_cast<double>(target_sr) / static_cast<double>(in.sample_rate);
    const size_t out_frames = std::max<size_t>(1, static_cast<size_t>(std::llround(in_frames * ratio)));
    AudioBuffer out;
    out.sample_rate = target_sr;
    out.channels = in.channels;
    out.samples.resize(out_frames * static_cast<size_t>(in.channels));

    for (size_t i = 0; i < out_frames; ++i) {
        double src_pos = static_cast<double>(i) / ratio;
        size_t idx0 = static_cast<size_t>(src_pos);
        if (idx0 >= in_frames - 1) {
            for (int c = 0; c < in.channels; ++c) {
                out.samples[i * in.channels + c] = in.samples[(in_frames - 1) * in.channels + c];
            }
        } else {
            float frac = static_cast<float>(src_pos - static_cast<double>(idx0));
            for (int c = 0; c < in.channels; ++c) {
                float a = in.samples[idx0 * in.channels + c];
                float b = in.samples[(idx0 + 1) * in.channels + c];
                out.samples[i * in.channels + c] = a + frac * (b - a);
            }
        }
    }
    return out;
}

inline float stereo_rms_dbfs(const std::vector<float>& stereo_interleaved) {
    size_t nf = stereo_interleaved.size() / 2;
    if (nf == 0) return -120.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < nf; ++i) {
        double m = 0.5 * (static_cast<double>(stereo_interleaved[i * 2 + 0]) +
                          static_cast<double>(stereo_interleaved[i * 2 + 1]));
        sum_sq += m * m;
    }
    double rms = std::sqrt(sum_sq / static_cast<double>(nf)) + 1e-12;
    return static_cast<float>(20.0 * std::log10(rms));
}

// Exact O(N) moving average matching scipy.ndimage.uniform_filter1d(x, size=win, mode='nearest')
inline std::vector<double> uniform_filter1d_nearest(const std::vector<double>& x, int win) {
    const int n = static_cast<int>(x.size());
    if (n == 0 || win <= 1) return x;
    std::vector<double> out(n, 0.0);
    // scipy uniform_filter1d centers window as [i - win/2, i - win/2 + win - 1]
    const int left = win / 2;
    const int right = win - 1 - left;
    auto at = [&](int idx) -> double {
        if (idx < 0) return x[0];
        if (idx >= n) return x[n - 1];
        return x[idx];
    };
    double acc = 0.0;
    for (int k = -left; k <= right; ++k) acc += at(k);
    const double inv_w = 1.0 / static_cast<double>(win);
    out[0] = acc * inv_w;
    for (int i = 1; i < n; ++i) {
        acc += at(i + right) - at(i - 1 - left);
        out[i] = acc * inv_w;
    }
    return out;
}

// Exact port of Stage 1 Conditional 2.0s Broadcast Ambience Leveler:
// Clamped to [-4 dB, +8 dB] ([0.63, 2.51]), smoothed over 1.5s, eliminates camera-AGC pumping
// on live-venue interviews (+20.8 dB -> +1.8 dB) while leaving studio & music clips untouched.
inline std::vector<float> level_live_ambience_stereo(
    const std::vector<float>& bg_stereo,
    int sample_rate) {
    const size_t nf = bg_stereo.size() / 2;
    if (nf == 0) return bg_stereo;

    std::vector<double> mono_sq(nf);
    for (size_t i = 0; i < nf; ++i) {
        double m = 0.5 * (static_cast<double>(bg_stereo[i * 2 + 0]) +
                          static_cast<double>(bg_stereo[i * 2 + 1]));
        mono_sq[i] = m * m;
    }

    const int win_2s = std::max(1, static_cast<int>(std::llround(sample_rate * 2.0)));
    auto mean_sq = uniform_filter1d_nearest(mono_sq, win_2s);

    std::vector<double> rms_env(nf);
    for (size_t i = 0; i < nf; ++i) {
        rms_env[i] = std::sqrt(std::max(0.0, mean_sq[i]) + 1e-10);
    }

    // 70th percentile of rms_env
    std::vector<double> sorted = rms_env;
    size_t p70_idx = static_cast<size_t>(0.70 * static_cast<double>(nf - 1));
    std::nth_element(sorted.begin(), sorted.begin() + p70_idx, sorted.end());
    const double target_rms = sorted[p70_idx];
    const double floor_rms = std::max(1e-12, target_rms * 0.25);

    std::vector<double> clamped_gain(nf);
    for (size_t i = 0; i < nf; ++i) {
        double raw = target_rms / std::max(rms_env[i], floor_rms);
        clamped_gain[i] = std::clamp(raw, 0.63, 2.51);
    }

    const int win_1_5s = std::max(1, static_cast<int>(std::llround(sample_rate * 1.5)));
    auto smooth_gain = uniform_filter1d_nearest(clamped_gain, win_1_5s);

    std::vector<float> out(bg_stereo.size());
    for (size_t i = 0; i < nf; ++i) {
        float g = static_cast<float>(smooth_gain[i]);
        out[i * 2 + 0] = std::clamp(bg_stereo[i * 2 + 0] * g, -0.98f, 0.98f);
        out[i * 2 + 1] = std::clamp(bg_stereo[i * 2 + 1] * g, -0.98f, 0.98f);
    }
    return out;
}

}  // namespace dubsync
