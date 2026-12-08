// DubSync Studio v3 — Stage 4: Zero-PyTorch C++20/CUDA Alibaba TBDub V1.1 (2-Step Student)
//
// 100% Native C++20/CUDA binary — ZERO PyTorch, ZERO MediaPipe Python, ZERO DiffSynth Python:
//   1. Face tracking: MIT OpenCV YuNet (`cv::FaceDetectorYN`) + Apache-2.0 478-pt FaceLandmarker ONNX
//      + unconstrained linear gap interpolation + exact TBDub Savitzky-Golay bbox stabilization
//   2. Audio features: MIT `facebook/hubert-large-ll60k` layers (9..12) via ONNX Runtime CUDA EP
//   3. Visual dubbing: GGML CUDA (`sm_89-real`) `Wan2.2_VAE` (48-ch, F16) + `TBDubDiT` (5B Q8_0 GGUF)
//      100% GPU-resident on a single 24 GB NVIDIA L4 (~9.5 GB VRAM, ZERO CPU offload!)
//      2-step FlowMatchScheduler (sigma=[1.0, 0.5], timesteps=[1000, 500], cfg_merge=False)
//   4. Compositing: OpenMP CIE LAB color match + border crop blend + active-span 6-frame cosine
//      crossfade + FFmpeg libx264 CRF 17 pipe.

#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/vae/wan_vae.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "stable-diffusion.h"

#include "face_tracker.hpp"
#include "hubert_ort.hpp"
#include "tbdub_model.hpp"
#include "video_post.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

constexpr int TBDUB_FPS = 25;
constexpr int CLIP_NUM_FRAMES = 77;
constexpr int MOTION_NUM_FRAMES = 5;
constexpr int MOTION_LATENT_NUM_FRAMES = 2;

struct SlotJob {
    std::string slot;
    std::string audio_wav;
    std::vector<std::pair<int, int>> spans;  // [f0, f1) at 25 fps
};

// Convert vector of 512x512 RGB cv::Mat into 5D sd::Tensor<float> [W, H, T, C=3, N=1] in [0.0, 1.0]
sd::Tensor<float> frames_to_vae_tensor(const std::vector<cv::Mat>& frames_rgb) {
    const int T = static_cast<int>(frames_rgb.size());
    const int H = frames_rgb[0].rows;
    const int W = frames_rgb[0].cols;
    std::vector<float> buf(static_cast<size_t>(W) * H * T * 3);
    const size_t plane = static_cast<size_t>(W) * H;
    const size_t vol = plane * T;
    for (int t = 0; t < T; ++t) {
        const uint8_t* p = frames_rgb[t].data;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t pix = static_cast<size_t>(y) * W + x;
                size_t base = static_cast<size_t>(t) * plane + pix;
                buf[0 * vol + base] = p[pix * 3 + 0] / 255.0f;
                buf[1 * vol + base] = p[pix * 3 + 1] / 255.0f;
                buf[2 * vol + base] = p[pix * 3 + 2] / 255.0f;
            }
        }
    }
    return sd::Tensor<float>({W, H, T, 3, 1}, std::move(buf));
}

// Convert decoded 5D sd::Tensor<float> [W, H, T, C=3, N=1] in [0.0, 1.0] back to RGB cv::Mat frames
std::vector<cv::Mat> vae_tensor_to_frames(const sd::Tensor<float>& tensor) {
    const int W = static_cast<int>(tensor.shape()[0]);
    const int H = static_cast<int>(tensor.shape()[1]);
    const int T = static_cast<int>(tensor.shape()[2]);
    const size_t plane = static_cast<size_t>(W) * H;
    const size_t vol = plane * T;
    const float* d = tensor.data();
    std::vector<cv::Mat> frames(T);
    for (int t = 0; t < T; ++t) {
        frames[t].create(H, W, CV_8UC3);
        uint8_t* p = frames[t].data;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t pix = static_cast<size_t>(y) * W + x;
                size_t base = static_cast<size_t>(t) * plane + pix;
                for (int c = 0; c < 3; ++c) {
                    float v = std::clamp(d[c * vol + base], 0.0f, 1.0f) * 255.0f;
                    p[pix * 3 + c] = static_cast<uint8_t>(std::lrintf(v));
                }
            }
        }
    }
    return frames;
}

// Replace border latent pixels on frames [start_frame, T) with border_latents
// Tensor shape: [W, H, T, C] (4D)
void replace_latent_borders_inplace(sd::Tensor<float>& latents,
                                    const sd::Tensor<float>& ref_latents,
                                    int start_frame,
                                    int border_width) {
    if (border_width <= 0) return;
    const int W = static_cast<int>(latents.shape()[0]);
    const int H = static_cast<int>(latents.shape()[1]);
    const int T = static_cast<int>(latents.shape()[2]);
    const int C = static_cast<int>(latents.shape()[3]);
    float* dst = latents.data();
    const float* src = ref_latents.data();
    auto idx = [&](int x, int y, int t, int c) -> size_t {
        return (((static_cast<size_t>(c) * T + t) * H + y) * W + x);
    };
    for (int c = 0; c < C; ++c) {
        for (int t = start_frame; t < T; ++t) {
            for (int off = 0; off < border_width; ++off) {
                for (int x = 0; x < W; ++x) {
                    dst[idx(x, off, t, c)] = src[idx(x, off, t, c)];
                    dst[idx(x, H - 1 - off, t, c)] = src[idx(x, H - 1 - off, t, c)];
                }
                for (int y = 0; y < H; ++y) {
                    dst[idx(off, y, t, c)] = src[idx(off, y, t, c)];
                    dst[idx(W - 1 - off, y, t, c)] = src[idx(W - 1 - off, y, t, c)];
                }
            }
        }
    }
}

// Copy motion latents [W, H, M, C] into first M temporal frames of target [W, H, T, C]
void copy_motion_latents_head(sd::Tensor<float>& target, const sd::Tensor<float>& motion) {
    const int W = static_cast<int>(target.shape()[0]);
    const int H = static_cast<int>(target.shape()[1]);
    const int T = static_cast<int>(target.shape()[2]);
    const int C = static_cast<int>(target.shape()[3]);
    const int M = static_cast<int>(motion.shape()[2]);
    const size_t plane = static_cast<size_t>(W) * H;
    for (int c = 0; c < C; ++c) {
        std::memcpy(
            target.data() + static_cast<size_t>(c) * T * plane,
            motion.data() + static_cast<size_t>(c) * M * plane,
            static_cast<size_t>(M) * plane * sizeof(float));
    }
}

// Extract temporal slice [t0, t1) from 4D latent tensor [W, H, T, C]
sd::Tensor<float> slice_latent_time(const sd::Tensor<float>& src, int t0, int t1) {
    const int W = static_cast<int>(src.shape()[0]);
    const int H = static_cast<int>(src.shape()[1]);
    const int T = static_cast<int>(src.shape()[2]);
    const int C = static_cast<int>(src.shape()[3]);
    const int out_T = t1 - t0;
    const size_t plane = static_cast<size_t>(W) * H;
    std::vector<float> out(static_cast<size_t>(C) * out_T * plane);
    for (int c = 0; c < C; ++c) {
        std::memcpy(
            out.data() + static_cast<size_t>(c) * out_T * plane,
            src.data() + (static_cast<size_t>(c) * T + t0) * plane,
            static_cast<size_t>(out_T) * plane * sizeof(float));
    }
    return sd::Tensor<float>({W, H, out_T, C}, std::move(out));
}

// Concatenate list of 4D latent tensors [W, H, T_i, C] along temporal dim=2 -> 5D [W, H, sum(T_i), C, 1]
sd::Tensor<float> concat_latent_segments_5d(const std::vector<sd::Tensor<float>>& segs) {
    const int W = static_cast<int>(segs[0].shape()[0]);
    const int H = static_cast<int>(segs[0].shape()[1]);
    const int C = static_cast<int>(segs[0].shape()[3]);
    int total_T = 0;
    for (const auto& s : segs) total_T += static_cast<int>(s.shape()[2]);
    const size_t plane = static_cast<size_t>(W) * H;
    std::vector<float> out(static_cast<size_t>(C) * total_T * plane);
    for (int c = 0; c < C; ++c) {
        int t_off = 0;
        for (const auto& s : segs) {
            int ti = static_cast<int>(s.shape()[2]);
            std::memcpy(
                out.data() + (static_cast<size_t>(c) * total_T + t_off) * plane,
                s.data() + static_cast<size_t>(c) * ti * plane,
                static_cast<size_t>(ti) * plane * sizeof(float));
            t_off += ti;
        }
    }
    return sd::Tensor<float>({W, H, total_T, C, 1}, std::move(out));
}

sd::Tensor<float> load_null_prompt_emb(const std::string& bin_path) {
    std::ifstream f(bin_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open null_prompt_emb.bin: " + bin_path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    const size_t expected = static_cast<size_t>(512) * 4096 * sizeof(float);
    if (bytes != expected) {
        throw std::runtime_error("Unexpected null_prompt_emb.bin size: " + std::to_string(bytes));
    }
    std::vector<float> data(512 * 4096);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    return sd::Tensor<float>({4096, 512, 1}, std::move(data));
}

void slice_audio_16k_ffmpeg(const std::string& ffmpeg_bin,
                            const std::string& src_wav,
                            const std::string& dst_wav,
                            int f0,
                            int f1) {
    std::ostringstream cmd;
    cmd << "\"" << ffmpeg_bin << "\" -y -hide_banner -loglevel error"
        << " -ss " << std::fixed << std::setprecision(4) << (f0 / static_cast<double>(TBDUB_FPS))
        << " -t " << std::fixed << std::setprecision(4) << ((f1 - f0) / static_cast<double>(TBDUB_FPS))
        << " -i \"" << src_wav << "\""
        << " -ac 1 -ar 16000 -c:a pcm_s16le \"" << dst_wav << "\"";
    int rc = std::system(cmd.str().c_str());
    if (rc != 0) throw std::runtime_error("FFmpeg audio slice failed with rc=" + std::to_string(rc));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string video_25fps, slots_json_path, models_dir, out_mp4, work_dir, report_json;
        std::string ffmpeg_bin = "ffmpeg";
        int seed = 42;
        int n_threads = 8;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing argument for " + a);
                return argv[++i];
            };
            if (a == "--video-25fps") video_25fps = next();
            else if (a == "--slots-json") slots_json_path = next();
            else if (a == "--models-dir") models_dir = next();
            else if (a == "--out-mp4") out_mp4 = next();
            else if (a == "--work-dir") work_dir = next();
            else if (a == "--ffmpeg") ffmpeg_bin = next();
            else if (a == "--seed") seed = std::stoi(next());
            else if (a == "--threads") n_threads = std::stoi(next());
            else if (a == "--report-json") report_json = next();
        }

        if (video_25fps.empty() || slots_json_path.empty() || models_dir.empty() || out_mp4.empty()) {
            std::cerr << "Usage: dubsync_tbdub --video-25fps <in.mp4> --slots-json <jobs.json> "
                         "--models-dir <dir> --out-mp4 <raw_out.mp4> [--work-dir <dir>] [--seed 42]\n";
            return 1;
        }
        if (work_dir.empty()) work_dir = fs::path(out_mp4).parent_path().string();
        fs::create_directories(work_dir);

        auto t_total0 = std::chrono::steady_clock::now();

        // Parse slot jobs JSON: [{"slot":"auto"|"left"|"right", "audio_wav":"...", "spans":[[f0,f1],...]}]
        json slots_doc = json::parse(std::ifstream(slots_json_path));
        std::vector<SlotJob> slot_jobs;
        for (const auto& item : slots_doc) {
            SlotJob sj;
            sj.slot = item.at("slot").get<std::string>();
            sj.audio_wav = item.at("audio_wav").get<std::string>();
            for (const auto& sp : item.at("spans")) {
                sj.spans.emplace_back(sp.at(0).get<int>(), sp.at(1).get<int>());
            }
            if (!sj.spans.empty()) slot_jobs.push_back(std::move(sj));
        }

        // 1. Read 25 FPS source video frames into RGB memory
        cv::VideoCapture cap(video_25fps);
        if (!cap.isOpened()) throw std::runtime_error("Cannot open video: " + video_25fps);
        std::vector<cv::Mat> raw_frames;
        cv::Mat bgr;
        while (cap.read(bgr)) {
            cv::Mat rgb;
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            raw_frames.push_back(std::move(rgb));
        }
        cap.release();
        if (raw_frames.empty()) throw std::runtime_error("Video has 0 frames: " + video_25fps);
        const int total_frames = static_cast<int>(raw_frames.size());
        const int full_w = raw_frames[0].cols;
        const int full_h = raw_frames[0].rows;
        std::vector<cv::Mat> comp_frames;
        comp_frames.reserve(total_frames);
        for (const auto& fr : raw_frames) comp_frames.push_back(fr.clone());

        // 2. Track face bboxes per slot using pure C++20 YuNet + 478-pt FaceLandmarker ONNX
        Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "dubsync_tbdub");
        const std::string yunet_path = (fs::path(models_dir) / "face_detection_yunet_2023mar.onnx").string();
        const std::string lmk_path = (fs::path(models_dir) / "face_landmarker_478.onnx").string();
        std::map<std::string, std::vector<dubsync::FaceBBox>> bboxes_by_slot;
        for (const auto& sj : slot_jobs) {
            if (bboxes_by_slot.count(sj.slot)) continue;
            int x_off = 0, sw = full_w;
            if (sj.slot == "left") {
                x_off = 0;
                sw = full_w / 2;
            } else if (sj.slot == "right") {
                x_off = full_w / 2;
                sw = full_w - x_off;
            }
            bboxes_by_slot[sj.slot] = dubsync::track_slot_faces_cpp(
                raw_frames, x_off, sw, yunet_path, lmk_path, ort_env);
        }

        // 3. Initialize CUDA GGML backend + load Wan2.2_VAE (F16) + TBDubDiT (Q8_0 GGUF) + HuBERT ONNX
        sd_set_log_callback(
            [](enum sd_log_level_t level, const char* text, void*) {
                if (level >= SD_LOG_WARN && text) {
                    std::cerr << "[sd.cpp] " << text << std::flush;
                }
            },
            nullptr,
            false);

        auto t_load0 = std::chrono::steady_clock::now();
        ggml_backend_t cuda_backend = ggml_backend_cuda_init(0);
        if (!cuda_backend) throw std::runtime_error("Failed to initialize GGML CUDA backend on device 0");

        const std::string vae_path = (fs::path(models_dir) / "wan2.2_vae-f16.safetensors").string();
        std::string dit_path = (fs::path(models_dir) / "tbdub_student-q8_0.gguf").string();
        if (!fs::exists(dit_path)) {
            dit_path = (fs::path(models_dir) / "tbdub_student.safetensors").string();
        }
        const std::string null_emb_path = (fs::path(models_dir) / "null_prompt_emb.bin").string();
        const std::string hubert_onnx = (fs::path(models_dir) / "hubert_large_layers9_12.onnx").string();

        // Load Wan2.2_VAE (48-ch) GPU-resident (init_from_file_and_convert_name maps "vae." -> "first_stage_model.")
        auto vae_mm = std::make_shared<ModelManager>();
        ModelLoader vae_loader;
        vae_loader.set_n_threads(n_threads);
        if (!vae_loader.init_from_file_and_convert_name(vae_path, "vae.", VERSION_WAN2_2_TI2V) ||
            !vae_mm->set_loader(std::move(vae_loader))) {
            throw std::runtime_error("Failed to load Wan2.2_VAE: " + vae_path);
        }
        auto vae = std::make_shared<WAN::WanVAERunner>(
            cuda_backend, vae_mm->loader().get_tensor_storage_map(), "first_stage_model", false, VERSION_WAN2_2_TI2V, vae_mm);
        if (!vae_mm->register_runner_params(ModelComponent::VAE, *vae,
                                            ModelManager::ResidencyMode::ParamBackend,
                                            cuda_backend, cuda_backend) ||
            !vae_mm->validate_registered_tensors() ||
            !vae_mm->load_all_params_eagerly()) {
            throw std::runtime_error("Failed to register/load Wan2.2_VAE weights on CUDA");
        }

        // Load TBDubDiT 5B (Q8_0 GGUF ~6.6 GB) 100% GPU-resident on 24 GB L4
        auto dit_mm = std::make_shared<ModelManager>();
        ModelLoader dit_loader;
        dit_loader.set_n_threads(n_threads);
        if (!dit_loader.init_from_file(dit_path, "tbdub.") ||
            !dit_mm->set_loader(std::move(dit_loader))) {
            throw std::runtime_error("Failed to load TBDubDiT: " + dit_path);
        }
        auto dit = std::make_shared<TBDUB::TBDubRunner>(
            cuda_backend, dit_mm->loader().get_tensor_storage_map(), "tbdub", dit_mm);
        if (!dit_mm->register_runner_params(ModelComponent::Diffusion, *dit, "tbdub",
                                            ModelManager::ResidencyMode::ParamBackend,
                                            cuda_backend, cuda_backend) ||
            !dit_mm->validate_registered_tensors() ||
            !dit_mm->load_all_params_eagerly()) {
            throw std::runtime_error("Failed to register/load TBDubDiT weights on CUDA");
        }

        auto null_prompt = load_null_prompt_emb(null_emb_path);
        dubsync::HubertExtractor hubert(ort_env, hubert_onnx, true);

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::cout << "[dubsync_tbdub] Loaded Wan2.2_VAE + TBDubDiT-5B (Q8_0) + HuBERT on L4 GPU in "
                  << std::fixed << std::setprecision(2) << load_s << "s (0 MB CPU offload)" << std::endl;

        // Helper: run TBDub 2-step student on one active speaking span
        auto run_span = [&](const std::vector<cv::Mat>& span_raw,
                            const std::vector<dubsync::FaceBBox>& span_boxes,
                            const std::string& span_wav) -> std::vector<cv::Mat> {
            const int span_len = static_cast<int>(span_raw.size());
            std::vector<cv::Mat> span_ref(span_len);
            for (int i = 0; i < span_len; ++i) {
                const auto& b = span_boxes[i];
                cv::Mat crop = span_raw[i](cv::Rect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1));
                cv::resize(crop, span_ref[i], cv::Size(512, 512), 0, 0, cv::INTER_LINEAR);
            }

            auto hubert_feat = hubert.extract_from_wav(span_wav, CLIP_NUM_FRAMES);
            const int stride = CLIP_NUM_FRAMES - MOTION_NUM_FRAMES;  // 72
            const int real_len = std::min({span_len, hubert_feat.audio_frames_25fps, hubert_feat.total_length_25fps});
            const int num_clips = std::max(1, (real_len + stride - 1) / stride);
            const int req_len = num_clips * stride;

            auto pp_idx = dubsync::make_pingpong_indices(span_len, req_len);
            std::vector<cv::Mat> model_ref;
            model_ref.reserve(MOTION_NUM_FRAMES + req_len);
            for (int m = 0; m < MOTION_NUM_FRAMES; ++m) model_ref.push_back(span_ref[pp_idx[0]]);
            for (int idx : pp_idx) model_ref.push_back(span_ref[idx]);

            // Initial 5-frame motion prefix -> encode via Wan2.2_VAE -> [32, 32, 2, 48]
            std::vector<cv::Mat> init_motion(model_ref.begin(), model_ref.begin() + MOTION_NUM_FRAMES);
            auto m_in = frames_to_vae_tensor(init_motion);
            auto m_z5 = vae->vae_to_diffusion_latents(vae->encode(n_threads, m_in, sd::TilingConfig{}, false, false));
            sd::Tensor<float> motion_latents = m_z5.reshape({m_z5.shape()[0], m_z5.shape()[1], m_z5.shape()[2], m_z5.shape()[3]});

            std::vector<sd::Tensor<float>> latent_segments;
            // 2-step student schedule: sigmas = [1.0, 0.5], next_sigmas = [0.5, 0.0], timesteps = [1000.0, 500.0]
            const float sigmas[2] = {1.0f, 0.5f};
            const float next_sigmas[2] = {0.5f, 0.0f};
            const float timesteps[2] = {1000.0f, 500.0f};

            int clip_start = 0;
            for (int ci = 0; ci < num_clips; ++ci) {
                auto tc0 = std::chrono::steady_clock::now();
                std::vector<cv::Mat> ref_clip(
                    model_ref.begin() + clip_start,
                    model_ref.begin() + clip_start + CLIP_NUM_FRAMES);

                // Encode 77-frame reference face crop -> [32, 32, 20, 48]
                auto ref_in = frames_to_vae_tensor(ref_clip);
                auto ref_z5 = vae->vae_to_diffusion_latents(vae->encode(n_threads, ref_in, sd::TilingConfig{}, false, false));
                sd::Tensor<float> ref_latents = ref_z5.reshape({ref_z5.shape()[0], ref_z5.shape()[1], ref_z5.shape()[2], ref_z5.shape()[3]});

                // Build HuBERT overlap audio window [4096, 8, 20]
                int audio_start = clip_start - MOTION_NUM_FRAMES;
                auto aud_vec = dubsync::crop_overlap_audio_window(hubert_feat, audio_start, CLIP_NUM_FRAMES, 0);
                sd::Tensor<float> audio_feats({4096, 8, 20}, std::move(aud_vec));

                // Deterministic N(0, 1) noise matching seed + clip_idx
                std::mt19937 rng(static_cast<uint32_t>(seed + ci));
                std::normal_distribution<float> norm_dist(0.0f, 1.0f);
                std::vector<float> noise_vec(ref_latents.numel());
                for (float& v : noise_vec) v = norm_dist(rng);
                sd::Tensor<float> latents(ref_latents.shape(), std::move(noise_vec));
                copy_motion_latents_head(latents, motion_latents);

                // 2-step FlowMatch denoising loop (cfg_merge=False, batch=1)
                for (int step = 0; step < 2; ++step) {
                    auto vel = dit->compute_step(
                        n_threads,
                        latents,
                        ref_latents,
                        timesteps[step],
                        true,
                        MOTION_LATENT_NUM_FRAMES,
                        null_prompt,
                        audio_feats);
                    const float dt = next_sigmas[step] - sigmas[step];  // -0.5f
                    float* lp = latents.data();
                    const float* vp = vel.data();
                    const int64_t nel = latents.numel();
                    for (int64_t k = 0; k < nel; ++k) {
                        lp[k] += vp[k] * dt;
                    }
                    copy_motion_latents_head(latents, motion_latents);
                }

                // Final border latent replacement (border_width=1, start_frame=2)
                replace_latent_borders_inplace(latents, ref_latents, MOTION_LATENT_NUM_FRAMES, 1);
                copy_motion_latents_head(latents, motion_latents);

                // Carry last 2 latent frames as next clip's motion prefix
                const int T_lat = static_cast<int>(latents.shape()[2]);
                motion_latents = slice_latent_time(latents, T_lat - MOTION_LATENT_NUM_FRAMES, T_lat);

                if (ci == 0) {
                    latent_segments.push_back(std::move(latents));
                } else {
                    latent_segments.push_back(slice_latent_time(latents, MOTION_LATENT_NUM_FRAMES, T_lat));
                }

                // Release DiT compute buffer before next clip's VAE encode / final VAE decode
                dit->runner_end();

                clip_start += stride;
                double cs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
                std::cout << "  [dubsync_tbdub] clip " << (ci + 1) << "/" << num_clips
                          << " (2-step student) in " << std::fixed << std::setprecision(2) << cs << "s" << std::endl;
            }

            // Stateful 1-latent-frame causal + 2x2 spatial (288x288, 64px quintic Hermite overlap) Wan2.2_VAE decode
            // (~3.2 GB peak workspace VRAM on 24 GB L4, leaving >10 GB free headroom)
            auto td0 = std::chrono::steady_clock::now();
            auto full_z5 = concat_latent_segments_5d(latent_segments);
            auto vae_z5 = vae->diffusion_to_vae_latents(full_z5);
            sd::TilingConfig dec_tiling{};
            dec_tiling.enabled = true;
            dec_tiling.tile_size_w = 288;
            dec_tiling.tile_size_h = 288;
            dec_tiling.target_overlap = 0.25f;
            dec_tiling.temporal_tiling = true;
            dec_tiling.extra_tiling_args = "temporal_tile_frames=1,temporal_decode_frames=1";
            auto decoded5 = vae->decode(n_threads, vae_z5, dec_tiling, true, false, false);
            if (decoded5.empty()) {
                throw std::runtime_error("Wan2.2_VAE spatial+temporal tiled decode returned empty tensor");
            }
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            std::cout << "  [dubsync_tbdub] Wan2.2_VAE decode (" << full_z5.shape()[2]
                      << " latent frames, 2x2 spatial + 1f temporal) in "
                      << std::fixed << std::setprecision(2) << dec_s << "s" << std::endl;
            auto decoded_frames = vae_tensor_to_frames(decoded5);

            // Drop initial 5 motion prefix frames & clamp to span_len
            std::vector<cv::Mat> gen_vid;
            gen_vid.reserve(span_len);
            for (int i = MOTION_NUM_FRAMES; i < static_cast<int>(decoded_frames.size()) && static_cast<int>(gen_vid.size()) < span_len; ++i) {
                gen_vid.push_back(std::move(decoded_frames[i]));
            }
            while (static_cast<int>(gen_vid.size()) < span_len) {
                gen_vid.push_back(span_ref[gen_vid.size()].clone());
            }

            // OpenMP CIE LAB color match + border crop blend
            dubsync::color_correction_lab_inplace(gen_vid, span_ref);
            dubsync::blend_crop_with_ref_inplace(gen_vid, span_ref, 1);
            return gen_vid;
        };

        // 4. Render every active speaking span for every slot and composite seamlessly
        int spans_rendered = 0;
        for (const auto& sj : slot_jobs) {
            const auto& slot_boxes = bboxes_by_slot.at(sj.slot);
            std::cout << "[dubsync_tbdub] Rendering slot='" << sj.slot << "' across "
                      << sj.spans.size() << " active span(s)" << std::endl;
            for (size_t si = 0; si < sj.spans.size(); ++si) {
                int f0 = std::clamp(sj.spans[si].first, 0, total_frames);
                int f1 = std::clamp(sj.spans[si].second, f0, total_frames);
                if (f1 <= f0) continue;

                std::string span_wav = (fs::path(work_dir) / ("span_" + sj.slot + "_" + std::to_string(si) + ".wav")).string();
                slice_audio_16k_ffmpeg(ffmpeg_bin, sj.audio_wav, span_wav, f0, f1);

                std::vector<cv::Mat> span_raw(raw_frames.begin() + f0, raw_frames.begin() + f1);
                std::vector<dubsync::FaceBBox> span_boxes(slot_boxes.begin() + f0, slot_boxes.begin() + f1);

                auto blended = run_span(span_raw, span_boxes, span_wav);
                dubsync::composite_span_into_video(blended, comp_frames, slot_boxes, f0, f1, 6);
                ++spans_rendered;
            }
        }

        // 5. Pipe raw RGB24 frames directly to FFmpeg libx264 CRF 17 (video-only MP4)
        fs::create_directories(fs::path(out_mp4).parent_path());
        std::ostringstream ff_cmd;
        ff_cmd << "\"" << ffmpeg_bin << "\" -y -hide_banner -loglevel error"
               << " -f rawvideo -pix_fmt rgb24 -s " << full_w << "x" << full_h
               << " -r " << TBDUB_FPS << " -i pipe:0"
               << " -c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p \"" << out_mp4 << "\"";
        FILE* pipe = popen(ff_cmd.str().c_str(), "w");
        if (!pipe) throw std::runtime_error("Failed to launch FFmpeg encode pipe");
        const size_t frame_bytes = static_cast<size_t>(full_w) * full_h * 3;
        for (const auto& fr : comp_frames) {
            if (std::fwrite(fr.data, 1, frame_bytes, pipe) != frame_bytes) {
                pclose(pipe);
                throw std::runtime_error("Short write piping frame to FFmpeg");
            }
        }
        int ff_rc = pclose(pipe);
        if (ff_rc != 0) throw std::runtime_error("FFmpeg video encode failed rc=" + std::to_string(ff_rc));

        ggml_backend_free(cuda_backend);

        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
        std::cout << "[dubsync_tbdub] Complete: " << spans_rendered << " span(s) in "
                  << std::fixed << std::setprecision(2) << total_s << "s -> " << out_mp4 << std::endl;

        if (!report_json.empty()) {
            json rep = {
                {"raw_video", out_mp4},
                {"spans_rendered", spans_rendered},
                {"total_frames", total_frames},
                {"load_s", load_s},
                {"elapsed_s", total_s},
                {"engine", "cpp20_ggml_cuda_sm89_q8_0"},
            };
            std::ofstream rf(report_json);
            rf << rep.dump(2) << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[dubsync_tbdub] ERROR: " << e.what() << std::endl;
        return 2;
    }
}
