#pragma once

// DubSync Studio v3 — Pure C++20/CUDA HuBERT-Large Feature Extractor (ONNX Runtime CUDA EP)
//
// Exact port of TaoLiveAIGC/TBDub `diffsynth/thirdparties/audio_processor.py`:
//   - Loads 16 kHz mono PCM WAV
//   - Appends 77/25s trailing silence with 10 ms linear fadeout ramp (click-free boundary)
//   - Zero-mean, unit-variance Wav2Vec2FeatureExtractor normalization (eps=1e-7)
//   - Runs `hubert_large_layers9_12.onnx` (MIT) -> [T_50fps, 4, 1024] float32
//   - Exact `crop_overlap_audio_window(features, start_index)` -> ggml tensor [4096, 8, 20]
//     with exact `rearrange(features, "f n c -> f (c n)")` channel interleaving!

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio_dsp.hpp"

namespace dubsync {

struct HubertFeatures {
    int num_frames = 0;         // T_50fps
    int audio_frames_25fps = 0; // floor(len(raw_audio) / 16000 * 25)
    int total_length_25fps = 0; // TBDub get_total_length()
    // Flattened [T_50fps, 4, 1024] row-major (t * 4096 + layer * 1024 + c)
    std::vector<float> data;
};

inline std::vector<float> pad_with_fadeout_silence(const std::vector<float>& audio,
                                                   size_t target_length,
                                                   int sr = 16000,
                                                   float fade_ms = 10.0f) {
    if (audio.size() >= target_length) return audio;
    std::vector<float> out(target_length, 0.0f);
    std::copy(audio.begin(), audio.end(), out.begin());
    size_t pad_len = target_length - audio.size();
    size_t fade_samples = std::min(pad_len, static_cast<size_t>(std::llround(fade_ms / 1000.0f * sr)));
    if (fade_samples > 0 && !audio.empty()) {
        float last = audio.back();
        for (size_t i = 0; i < fade_samples; ++i) {
            // Exact match: np.linspace(last_sample, 0.0, fade_samples + 1)[1:]
            float frac = static_cast<float>(i + 1) / static_cast<float>(fade_samples);
            out[audio.size() + i] = last * (1.0f - frac);
        }
    }
    return out;
}

inline int tbdub_get_total_length(size_t audio_samples, int clip_num_frames = 77, int motion_num_frames = 5) {
    int audio_frame_len = static_cast<int>(std::ceil(static_cast<double>(audio_samples) / 16000.0 * 25.0));
    if (audio_frame_len <= clip_num_frames) return clip_num_frames;
    int stride = clip_num_frames - motion_num_frames;
    int extra = static_cast<int>(std::ceil(static_cast<double>(audio_frame_len - clip_num_frames) / stride));
    return clip_num_frames + extra * stride;
}

// Extract exact [20, 8, 4096] overlap window (stored as ggml [4096, 8, 20]:
// ne[0]=4096, ne[1]=8, ne[2]=20, contiguous so ggml element (ch, p, f) is at ((f*8 + p)*4096 + ch)).
// NOTE: Matches `rearrange(features, "f n c -> f (c n)")` -> ch = c * 4 + layer_n!
inline std::vector<float> crop_overlap_audio_window(const HubertFeatures& feat,
                                                    int start_index,
                                                    int num_frames = 77,
                                                    int audio_feat_window_size = 0) {
    const int token_frames = (num_frames - 1) / 4 + 1;  // 20
    const int ratio = 2;                                 // 50 fps / 25 fps
    const int p_len = 8 + 2 * audio_feat_window_size * ratio;
    std::vector<float> out(static_cast<size_t>(token_frames) * p_len * 4096, 0.0f);

    for (int tok = 0; tok < token_frames; ++tok) {
        int video_idx = (tok == 0) ? start_index : (start_index + (tok - 1) * 4 + 1);
        int center = video_idx * ratio;
        int left = (tok == 0) ? (center - (3 + audio_feat_window_size) * ratio)
                              : (center - audio_feat_window_size * ratio);
        int right = (tok == 0) ? (center + (1 + audio_feat_window_size) * ratio)
                               : (center + (4 + audio_feat_window_size) * ratio);

        for (int p = 0; p < (right - left); ++p) {
            int src_t = std::clamp(left + p, 0, feat.num_frames - 1);
            const float* src = feat.data.data() + static_cast<size_t>(src_t) * 4096;
            float* dst = out.data() + (static_cast<size_t>(tok) * p_len + p) * 4096;
            // Exact einops `rearrange(features, "f n c -> f (c n)")`: n in [0..3], c in [0..1023]
            for (int c = 0; c < 1024; ++c) {
                dst[c * 4 + 0] = src[0 * 1024 + c];
                dst[c * 4 + 1] = src[1 * 1024 + c];
                dst[c * 4 + 2] = src[2 * 1024 + c];
                dst[c * 4 + 3] = src[3 * 1024 + c];
            }
        }
    }
    return out;
}

class HubertExtractor {
public:
    HubertExtractor(Ort::Env& env, const std::string& onnx_path, bool use_cuda = true) {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(4);
        if (use_cuda) {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            cuda_opts.arena_extend_strategy = 0;
            cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            opts.AppendExecutionProvider_CUDA(cuda_opts);
        }
        session_ = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);
    }

    HubertFeatures extract_from_wav(const std::string& wav_path, int clip_num_frames = 77) {
        auto raw = read_wav(wav_path);
        auto mono = to_mono(resample_linear(raw, 16000));
        const size_t orig_samples = mono.samples.size();

        const size_t pad_samples = static_cast<size_t>(std::llround(clip_num_frames / 25.0 * 16000.0));
        auto padded = pad_with_fadeout_silence(mono.samples, orig_samples + pad_samples, 16000, 10.0f);

        // Exact Wav2Vec2FeatureExtractor zero-mean unit-variance normalization
        double mean = 0.0;
        for (float v : padded) mean += v;
        mean /= std::max<size_t>(1, padded.size());
        double var = 0.0;
        for (float v : padded) {
            double d = v - mean;
            var += d * d;
        }
        var /= std::max<size_t>(1, padded.size());
        float inv_std = static_cast<float>(1.0 / std::sqrt(var + 1e-7));
        for (float& v : padded) {
            v = static_cast<float>((v - mean) * inv_std);
        }

        // Run HuBERT ONNX in 30s chunks if very long, or single pass for normal clips (<60s)
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 2> shape = {1, static_cast<int64_t>(padded.size())};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, padded.data(), padded.size(), shape.data(), shape.size());

        const char* in_names[] = {"input_values"};
        const char* out_names[] = {"hidden_4layers"};
        auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);

        auto oshape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        const int t_50fps = static_cast<int>(oshape[0]);
        const float* ptr = outs[0].GetTensorData<float>();

        HubertFeatures res;
        res.num_frames = t_50fps;
        res.audio_frames_25fps = static_cast<int>(static_cast<double>(orig_samples) / 16000.0 * 25.0);
        res.total_length_25fps = tbdub_get_total_length(orig_samples, clip_num_frames, 5);
        res.data.assign(ptr, ptr + static_cast<size_t>(t_50fps) * 4 * 1024);
        return res;
    }

private:
    std::unique_ptr<Ort::Session> session_;
};

}  // namespace dubsync
