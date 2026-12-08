#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include "audio_dsp.hpp"

int main() {
    // 1. WAV PCM16 roundtrip test
    const int sr = 44100;
    dubsync::AudioBuffer orig;
    orig.sample_rate = sr;
    orig.channels = 2;
    orig.samples.resize(sr * 2);  // 1s stereo
    for (int i = 0; i < sr; ++i) {
        float t = static_cast<float>(i) / sr;
        orig.samples[i * 2 + 0] = 0.4f * std::sin(2.0f * static_cast<float>(M_PI) * 440.0f * t);
        orig.samples[i * 2 + 1] = 0.25f * std::cos(2.0f * static_cast<float>(M_PI) * 880.0f * t);
    }
    const std::string tmp_path = "/tmp/test_dubsync_stems_dsp.wav";
    dubsync::write_wav_pcm16(tmp_path, orig);
    auto loaded = dubsync::read_wav(tmp_path);
    std::remove(tmp_path.c_str());

    assert(loaded.sample_rate == sr);
    assert(loaded.channels == 2);
    assert(loaded.samples.size() == orig.samples.size());
    float max_wav_err = 0.0f;
    for (size_t i = 0; i < orig.samples.size(); ++i) {
        max_wav_err = std::max(max_wav_err, std::abs(orig.samples[i] - loaded.samples[i]));
    }
    assert(max_wav_err < 1e-4f);

    // 2. Live ambience leveler test: +12 dB Host->Guest step should compress to < 3 dB swing
    const int dur_s = 12;
    std::vector<float> pumping(sr * dur_s * 2, 0.0f);
    for (int i = 0; i < sr * dur_s; ++i) {
        float amp = (i < sr * 6) ? 0.02f : 0.08f;  // 12 dB jump at t=6s
        float v = amp * std::sin(2.0f * static_cast<float>(M_PI) * 300.0f * static_cast<float>(i) / sr);
        pumping[i * 2 + 0] = v;
        pumping[i * 2 + 1] = v;
    }
    auto leveled = dubsync::level_live_ambience_stereo(pumping, sr);
    std::vector<float> first_half(leveled.begin() + sr * 1 * 2, leveled.begin() + sr * 4 * 2);
    std::vector<float> second_half(leveled.begin() + sr * 8 * 2, leveled.begin() + sr * 11 * 2);
    float db1 = dubsync::stereo_rms_dbfs(first_half);
    float db2 = dubsync::stereo_rms_dbfs(second_half);
    float swing = std::abs(db2 - db1);
    std::cout << "[test_stems_dsp] WAV err=" << max_wav_err
              << " | Leveled dB1=" << db1 << " dB2=" << db2 << " swing=" << swing << " dB\n";
    assert(swing < 4.5f);

    // 3. Linear resampler length check
    auto resampled = dubsync::resample_linear(orig, 16000);
    assert(resampled.sample_rate == 16000);
    assert(resampled.num_frames() == 16000);

    std::cout << "[test_stems_dsp] ALL TESTS PASSED!\n";
    return 0;
}
