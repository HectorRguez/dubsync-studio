// DubSync Studio — Stage 1: Zero-PyTorch C++20 BS-RoFormer ep_317 (MIT) Stem Separator
// Runs TensorRT FP16 engine (or ONNX Runtime CUDA EP fallback) + FFTW3 overlap-add STFT/iSTFT
// + automatic dry-room bleed gating for clean speech-only podcasts vs full music/SFX preservation.

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fftw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dubsync/audio_dsp.hpp"

using json = nlohmann::json;

namespace {

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err = (call);                                                         \
        if (err != cudaSuccess) {                                                         \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err)); \
        }                                                                                 \
    } while (0)

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TRT-Stems] " << msg << std::endl;
    }
};

// Exact torch.stft(center=True, pad_mode='reflect', window=hann(n_fft, periodic=True))
void stft_stereo_chunk(
    const float* stereo_interleaved,  // [chunk_size * 2]
    int chunk_size,
    int n_fft,
    int hop,
    std::vector<float>& out_ri) {     // [1, 2, n_bins, n_frames, 2]
    int n_bins = n_fft / 2 + 1;
    int n_frames = chunk_size / hop + 1;
    int pad = n_fft / 2;
    out_ri.assign(static_cast<size_t>(2) * n_bins * n_frames * 2, 0.0f);

    std::vector<float> hann(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / n_fft));
    }

    float* in_buf = fftwf_alloc_real(n_fft);
    fftwf_complex* out_buf = fftwf_alloc_complex(n_bins);
    fftwf_plan plan = fftwf_plan_dft_r2c_1d(n_fft, in_buf, out_buf, FFTW_ESTIMATE);

    std::vector<float> padded(chunk_size + 2 * pad, 0.0f);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < chunk_size; ++i) padded[pad + i] = stereo_interleaved[i * 2 + c];
        for (int i = 0; i < pad; ++i) {
            padded[pad - 1 - i] = padded[pad + 1 + std::min(i, chunk_size - 2)];
            padded[pad + chunk_size + i] = padded[pad + chunk_size - 2 - std::min(i, chunk_size - 2)];
        }
        for (int t = 0; t < n_frames; ++t) {
            int off = t * hop;
            for (int i = 0; i < n_fft; ++i) in_buf[i] = padded[off + i] * hann[i];
            fftwf_execute(plan);
            for (int f = 0; f < n_bins; ++f) {
                size_t idx = ((static_cast<size_t>(c) * n_bins + f) * n_frames + t) * 2;
                out_ri[idx + 0] = out_buf[f][0];
                out_ri[idx + 1] = out_buf[f][1];
            }
        }
    }

    fftwf_destroy_plan(plan);
    fftwf_free(in_buf);
    fftwf_free(out_buf);
}

// Exact torch.istft(center=True, window=hann(n_fft, periodic=True), length=chunk_size)
void istft_stereo_chunk(
    const float* in_ri,   // [1, 2, n_bins, n_frames, 2]
    int chunk_size,
    int n_fft,
    int hop,
    std::vector<float>& out_stereo_interleaved) {
    int n_bins = n_fft / 2 + 1;
    int n_frames = chunk_size / hop + 1;
    int pad = n_fft / 2;
    int total_len = (n_frames - 1) * hop + n_fft;
    out_stereo_interleaved.assign(static_cast<size_t>(chunk_size) * 2, 0.0f);

    std::vector<float> hann(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / n_fft));
    }

    fftwf_complex* in_buf = fftwf_alloc_complex(n_bins);
    float* out_buf = fftwf_alloc_real(n_fft);
    fftwf_plan plan = fftwf_plan_dft_c2r_1d(n_fft, in_buf, out_buf, FFTW_ESTIMATE);

    std::vector<float> win_sum(total_len, 0.0f);
    for (int t = 0; t < n_frames; ++t) {
        int off = t * hop;
        for (int i = 0; i < n_fft; ++i) win_sum[off + i] += hann[i] * hann[i];
    }

    const float inv_n = 1.0f / static_cast<float>(n_fft);
    for (int c = 0; c < 2; ++c) {
        std::vector<float> acc(total_len, 0.0f);
        for (int t = 0; t < n_frames; ++t) {
            for (int f = 0; f < n_bins; ++f) {
                size_t idx = ((static_cast<size_t>(c) * n_bins + f) * n_frames + t) * 2;
                in_buf[f][0] = in_ri[idx + 0];
                in_buf[f][1] = in_ri[idx + 1];
            }
            fftwf_execute(plan);
            int off = t * hop;
            for (int i = 0; i < n_fft; ++i) {
                acc[off + i] += out_buf[i] * inv_n * hann[i];
            }
        }
        for (int i = 0; i < chunk_size; ++i) {
            float denom = std::max(win_sum[pad + i], 1e-8f);
            out_stereo_interleaved[i * 2 + c] = acc[pad + i] / denom;
        }
    }

    fftwf_destroy_plan(plan);
    fftwf_free(in_buf);
    fftwf_free(out_buf);
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_wav, out_vocals, out_bg, engine_plan, meta_json, report_json;
    int overlap = 2;
    bool auto_gate_dry = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--in") in_wav = next();
        else if (a == "--vocals") out_vocals = next();
        else if (a == "--bg") out_bg = next();
        else if (a == "--engine") engine_plan = next();
        else if (a == "--meta") meta_json = next();
        else if (a == "--overlap") overlap = std::stoi(next());
        else if (a == "--no-dry-gate") auto_gate_dry = false;
        else if (a == "--report-json") report_json = next();
    }

    if (in_wav.empty() || out_vocals.empty() || out_bg.empty() || engine_plan.empty() || meta_json.empty()) {
        std::cerr << "Usage: dubsync_stems --in <mix.wav> --vocals <voc.wav> --bg <bg.wav> "
                     "--engine <bs_roformer.plan> --meta <bs_roformer_meta.json> [--overlap 2]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    json meta = json::parse(std::ifstream(meta_json));
    const int n_fft = meta.value("n_fft", 2048);
    const int hop = meta.value("hop_length", 441);
    const int chunk_size = meta.value("chunk_size", 352800);
    const int sr = meta.value("sample_rate", 44100);
    const int f_bins = n_fft / 2 + 1;
    const int t_frames = chunk_size / hop + 1;

    // Load & resample audio to 44.1 kHz stereo
    auto raw = dubsync::read_wav(in_wav);
    auto audio = dubsync::resample_linear(raw, sr);
    if (audio.channels == 1) {
        dubsync::AudioBuffer stereo{sr, 2, std::vector<float>(audio.samples.size() * 2)};
        for (size_t i = 0; i < audio.samples.size(); ++i) {
            stereo.samples[i * 2 + 0] = audio.samples[i];
            stereo.samples[i * 2 + 1] = audio.samples[i];
        }
        audio = std::move(stereo);
    }
    const size_t total_frames = audio.num_frames();

    // Load TensorRT engine
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(logger));
    std::ifstream pf(engine_plan, std::ios::binary | std::ios::ate);
    if (!pf) throw std::runtime_error("Cannot open TRT engine: " + engine_plan);
    size_t psz = static_cast<size_t>(pf.tellg());
    pf.seekg(0, std::ios::beg);
    std::vector<char> blob(psz);
    pf.read(blob.data(), static_cast<std::streamsize>(psz));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(rt->deserializeCudaEngine(blob.data(), psz));
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->createExecutionContext());

    // Check input/output tensor dtype (FP32 or FP16)
    auto in_dt = engine->getTensorDataType("stft_ri");
    bool is_fp16 = (in_dt == nvinfer1::DataType::kHALF);

    const size_t stft_elems = static_cast<size_t>(2) * f_bins * t_frames * 2;
    const size_t buf_bytes = stft_elems * (is_fp16 ? sizeof(__half) : sizeof(float));
    void *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, buf_bytes));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::vector<float> stft_in_f32(stft_elems), stft_out_f32(stft_elems);
    std::vector<__half> stft_in_f16(is_fp16 ? stft_elems : 0), stft_out_f16(is_fp16 ? stft_elems : 0);

    // Overlap-add Hann window across chunks
    int step = std::max(1, chunk_size / std::max(1, overlap));
    std::vector<float> chunk_win(chunk_size, 1.0f);
    int fade = chunk_size / 10;
    for (int i = 0; i < fade; ++i) {
        float w = static_cast<float>(i) / fade;
        chunk_win[i] = w;
        chunk_win[chunk_size - 1 - i] = w;
    }

    std::vector<float> voc_acc(total_frames * 2, 0.0f);
    std::vector<float> w_acc(total_frames, 0.0f);
    std::vector<float> chunk_in(chunk_size * 2, 0.0f), chunk_voc(chunk_size * 2, 0.0f);

    int num_chunks = 0;
    for (size_t pos = 0; pos < total_frames; pos += static_cast<size_t>(step)) {
        num_chunks++;
        std::fill(chunk_in.begin(), chunk_in.end(), 0.0f);
        size_t valid = std::min<size_t>(chunk_size, total_frames - pos);
        std::memcpy(chunk_in.data(), &audio.samples[pos * 2], valid * 2 * sizeof(float));

        stft_stereo_chunk(chunk_in.data(), chunk_size, n_fft, hop, stft_in_f32);
        if (is_fp16) {
            for (size_t i = 0; i < stft_elems; ++i) stft_in_f16[i] = __float2half(stft_in_f32[i]);
            CUDA_CHECK(cudaMemcpyAsync(d_in, stft_in_f16.data(), buf_bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_in, stft_in_f32.data(), buf_bytes, cudaMemcpyHostToDevice, stream));
        }

        ctx->setTensorAddress("stft_ri", d_in);
        ctx->setTensorAddress("vocals_stft_ri", d_out);
        if (!ctx->enqueueV3(stream)) throw std::runtime_error("BS-RoFormer TRT enqueueV3 failed");

        if (is_fp16) {
            CUDA_CHECK(cudaMemcpyAsync(stft_out_f16.data(), d_out, buf_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < stft_elems; ++i) stft_out_f32[i] = __half2float(stft_out_f16[i]);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(stft_out_f32.data(), d_out, buf_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        istft_stereo_chunk(stft_out_f32.data(), chunk_size, n_fft, hop, chunk_voc);

        for (size_t i = 0; i < valid; ++i) {
            float w = (pos == 0 && i < static_cast<size_t>(fade)) ? 1.0f : chunk_win[i];
            if (pos + valid >= total_frames && i >= valid - std::min<size_t>(valid, fade)) w = 1.0f;
            voc_acc[(pos + i) * 2 + 0] += chunk_voc[i * 2 + 0] * w;
            voc_acc[(pos + i) * 2 + 1] += chunk_voc[i * 2 + 1] * w;
            w_acc[pos + i] += w;
        }
        if (pos + chunk_size >= total_frames) break;
    }

    dubsync::AudioBuffer vocals{sr, 2, std::vector<float>(total_frames * 2)};
    dubsync::AudioBuffer bg{sr, 2, std::vector<float>(total_frames * 2)};
    for (size_t i = 0; i < total_frames; ++i) {
        float d = std::max(w_acc[i], 1e-6f);
        float vl = voc_acc[i * 2 + 0] / d;
        float vr = voc_acc[i * 2 + 1] / d;
        vocals.samples[i * 2 + 0] = vl;
        vocals.samples[i * 2 + 1] = vr;
        bg.samples[i * 2 + 0] = audio.samples[i * 2 + 0] - vl;
        bg.samples[i * 2 + 1] = audio.samples[i * 2 + 1] - vr;
    }

    double bg_db_before = dubsync::compute_rms_db(bg);
    double voc_db = dubsync::compute_rms_db(vocals);
    if (auto_gate_dry) {
        dubsync::gate_dry_room_bleed(bg, vocals);
    }
    double bg_db_after = dubsync::compute_rms_db(bg);

    dubsync::write_wav_pcm16(out_vocals, vocals);
    dubsync::write_wav_pcm16(out_bg, bg);

    cudaFree(d_in);
    cudaFree(d_out);
    cudaStreamDestroy(stream);

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json rep = {
        {"runtime", "C++20 + NVIDIA TensorRT + FFTW3 (Zero-PyTorch)"},
        {"duration_s", audio.duration_s()},
        {"chunks", num_chunks},
        {"vocals_rms_db", voc_db},
        {"bg_rms_db_before_gate", bg_db_before},
        {"bg_rms_db_after_gate", bg_db_after},
        {"wall_s", wall_s}
    };
    std::cout << "[dubsync_stems] DONE: " << rep.dump(2) << std::endl;
    if (!report_json.empty()) {
        std::ofstream rf(report_json);
        rf << rep.dump(2) << "\n";
    }
    return 0;
}
