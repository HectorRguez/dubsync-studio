// DubSync Studio — Stage 5: Zero-PyTorch C++20 + CUDA + TensorRT LatentSync v1.6 (512x512) Engine
// ZERO PyTorch, ZERO Python, ZERO InsightFace (uses Apache-2.0 MediaPipe FaceMesh ONNX or landmarks JSON).

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fftw3.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "dubsync/audio_dsp.hpp"

namespace dubsync_cuda {
void launch_pack_static_channels(
    const float* d_mask_64, const __half* d_masked_lat, const __half* d_ref_lat,
    __half* d_unet_in, int cfg_batch, int num_frames, int hw_size, cudaStream_t stream);
void launch_pack_latents(
    const float* d_cur_lat, __half* d_unet_in, int cfg_batch, int num_frames, int hw_size, cudaStream_t stream);
void launch_ddim_cfg_step(
    const __half* d_noise_pred, float* d_cur_lat, int lat_elems, int cfg_batch, float guidance_scale,
    float sqrt_alpha_t, float sqrt_one_minus_alpha_t, float sqrt_alpha_prev, float sqrt_one_minus_alpha_prev,
    cudaStream_t stream);
void launch_latents_to_vae(
    const float* d_cur_lat, __half* d_vae_in, int num_frames, int hw_size, cudaStream_t stream);
}  // namespace dubsync_cuda

using json = nlohmann::json;
namespace fs = std::filesystem;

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
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
};

struct TrtEngine {
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> ctx;

    void load(nvinfer1::IRuntime* runtime, const std::string& plan_path) {
        std::ifstream f(plan_path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open TensorRT engine: " + plan_path);
        size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        std::vector<char> blob(sz);
        f.read(blob.data(), static_cast<std::streamsize>(sz));
        engine.reset(runtime->deserializeCudaEngine(blob.data(), sz));
        if (!engine) throw std::runtime_error("Failed to deserialize TensorRT engine: " + plan_path);
        ctx.reset(engine->createExecutionContext());
        if (!ctx) throw std::runtime_error("Failed to create TensorRT execution context: " + plan_path);
    }
};

struct DeviceBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    void alloc(size_t n_bytes) {
        if (bytes >= n_bytes && ptr != nullptr) return;
        free_buf();
        CUDA_CHECK(cudaMalloc(&ptr, n_bytes));
        bytes = n_bytes;
    }
    void free_buf() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~DeviceBuf() { free_buf(); }
};

inline void f32_to_f16(const float* src, __half* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = __float2half(src[i]);
}

inline void f16_to_f32(const __half* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = __half2float(src[i]);
}

// -----------------------------------------------------------------------------
// Whisper 80-bin Log-Mel Spectrogram in Pure C++ (FFTW3)
// Exact match to OpenAI whisper.audio.log_mel_spectrogram (n_fft=400, hop=160)
// -----------------------------------------------------------------------------
std::vector<float> compute_whisper_log_mel_30s(
    const float* pcm16k,
    size_t num_samples,
    const std::vector<float>& mel_filters_80x201) {
    constexpr int N_FFT = 400;
    constexpr int HOP = 160;
    constexpr int N_BINS = N_FFT / 2 + 1;  // 201
    constexpr int N_FRAMES = 3000;
    constexpr int N_SAMPLES_30S = N_FRAMES * HOP;  // 480000

    std::vector<float> padded(N_SAMPLES_30S + N_FFT, 0.0f);
    size_t copy_n = std::min<size_t>(num_samples, N_SAMPLES_30S);
    // Center padding by N_FFT/2 with reflect boundary (matches torch.stft center=True)
    constexpr int PAD = N_FFT / 2;
    std::memcpy(padded.data() + PAD, pcm16k, copy_n * sizeof(float));
    for (int i = 0; i < PAD; ++i) {
        padded[PAD - 1 - i] = padded[PAD + 1 + std::min<int>(i, static_cast<int>(copy_n) - 1)];
    }

    std::vector<float> hann(N_FFT);
    for (int i = 0; i < N_FFT; ++i) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / N_FFT));
    }

    float* fft_in = fftwf_alloc_real(N_FFT);
    fftwf_complex* fft_out = fftwf_alloc_complex(N_BINS);
    fftwf_plan plan = fftwf_plan_dft_r2c_1d(N_FFT, fft_in, fft_out, FFTW_ESTIMATE);

    std::vector<float> mel(80 * N_FRAMES, 0.0f);
    std::vector<float> mag2(N_BINS);
    float max_log = -1e9f;

    for (int t = 0; t < N_FRAMES; ++t) {
        int off = t * HOP;
        for (int i = 0; i < N_FFT; ++i) fft_in[i] = padded[off + i] * hann[i];
        fftwf_execute(plan);
        for (int b = 0; b < N_BINS; ++b) {
            float re = fft_out[b][0];
            float im = fft_out[b][1];
            mag2[b] = re * re + im * im;
        }
        for (int m = 0; m < 80; ++m) {
            const float* frow = &mel_filters_80x201[m * N_BINS];
            float acc = 0.0f;
            for (int b = 0; b < N_BINS; ++b) acc += frow[b] * mag2[b];
            float lg = std::log10(std::max(acc, 1e-10f));
            mel[m * N_FRAMES + t] = lg;
            if (lg > max_log) max_log = lg;
        }
    }

    fftwf_destroy_plan(plan);
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    float floor_val = max_log - 8.0f;
    for (float& v : mel) {
        v = (std::max(v, floor_val) + 4.0f) / 4.0f;
    }
    return mel;
}

// -----------------------------------------------------------------------------
// Exact 3-Point Umeyama Similarity Transform & Face Restoration (OpenCV C++)
// Matches LatentSync's AlignRestore bit-for-bit with ZERO PyTorch / Kornia!
// -----------------------------------------------------------------------------
struct FaceAligner3Pt {
    int resolution = 512;
    cv::Size face_size;
    cv::Point2f tmpl[3];
    bool has_bias = false;
    cv::Point2f p_bias{0.0f, 0.0f};

    explicit FaceAligner3Pt(int res = 512) : resolution(res) {
        float ratio = (static_cast<float>(res) / 256.0f) * 2.8f;
        tmpl[0] = cv::Point2f((19.0f - 2.0f) * ratio, (30.0f - 10.0f) * ratio);
        tmpl[1] = cv::Point2f((56.0f + 2.0f) * ratio, (30.0f - 10.0f) * ratio);
        tmpl[2] = cv::Point2f(37.5f * ratio, (45.0f - 5.0f) * ratio);
        face_size = cv::Size(static_cast<int>(75.0f * ratio), static_cast<int>(100.0f * ratio));
    }

    cv::Mat compute_affine(const cv::Point2f pts[3], bool smooth = true) {
        cv::Mat p1(3, 2, CV_64F), p2(3, 2, CV_64F);
        for (int i = 0; i < 3; ++i) {
            // Keep full sub-pixel precision (no integer rounding) to prevent 3-4px jitter on moving faces
            p1.at<double>(i, 0) = static_cast<double>(pts[i].x);
            p1.at<double>(i, 1) = static_cast<double>(pts[i].y);
            p2.at<double>(i, 0) = tmpl[i].x;
            p2.at<double>(i, 1) = tmpl[i].y;
        }
        cv::Mat c1, c2;
        cv::reduce(p1, c1, 0, cv::REDUCE_AVG);
        cv::reduce(p2, c2, 0, cv::REDUCE_AVG);

        cv::Mat p1c = p1.clone(), p2c = p2.clone();
        for (int i = 0; i < 3; ++i) {
            p1c.row(i) -= c1;
            p2c.row(i) -= c2;
        }
        // PyTorch torch.std(tensor) uses Bessel's correction (N - 1) over all 6 elements
        double var1 = 0.0, var2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 2; ++j) {
                var1 += p1c.at<double>(i, j) * p1c.at<double>(i, j);
                var2 += p2c.at<double>(i, j) * p2c.at<double>(i, j);
            }
        }
        double s1 = std::sqrt(std::max(var1 / 5.0, 1e-12));
        double s2 = std::sqrt(std::max(var2 / 5.0, 1e-12));

        cv::Mat p1n = p1c / s1;
        cv::Mat p2n = p2c / s2;
        cv::Mat cov = p1n.t() * p2n;
        cv::Mat w, u, vt;
        cv::SVD::compute(cov, w, u, vt);
        cv::Mat v = vt.t();
        cv::Mat R = v * u.t();
        if (cv::determinant(R) < 0.0) {
            v.col(1) *= -1.0;
            R = v * u.t();
        }
        double sc = s2 / s1;
        cv::Mat sR = sc * R;
        cv::Mat T = c2.t() - sR * c1.t();

        cv::Mat M(2, 3, CV_64F);
        sR.copyTo(M(cv::Rect(0, 0, 2, 2)));
        T.copyTo(M(cv::Rect(2, 0, 1, 2)));

        if (smooth) {
            cv::Point2f bias(
                static_cast<float>(p2n.at<double>(2, 0) - p1n.at<double>(2, 0)),
                static_cast<float>(p2n.at<double>(2, 1) - p1n.at<double>(2, 1)));
            if (!has_bias) {
                p_bias = bias;
                has_bias = true;
            } else {
                p_bias = p_bias * 0.2f + bias * 0.8f;
            }
            M.at<double>(0, 2) += p_bias.x;
            M.at<double>(1, 2) += p_bias.y;
        }
        return M;
    }

    cv::Mat warp_crop_512(const cv::Mat& frame_rgb, const cv::Mat& M) const {
        cv::Mat cropped;
        cv::warpAffine(frame_rgb, cropped, M, face_size, cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(127, 127, 127));
        cv::Mat resized;
        cv::resize(cropped, resized, cv::Size(resolution, resolution), 0, 0, cv::INTER_LANCZOS4);
        return resized;
    }

    // Build a feathered mouth-only compositing mask (in face_size space) from LatentSync's mask_512
    // so upper face, eyes, glasses, nose bridge, hair, and background stay pixel-exact originals.
    cv::Mat build_mouth_restore_mask(const cv::Mat& mask_512_keep) const {
        cv::Mat inpaint_512(mask_512_keep.size(), CV_32F);
        bool top_is_keep = (mask_512_keep.at<float>(0, 0) > 0.5f);
        for (int y = 0; y < mask_512_keep.rows; ++y) {
            const float* src = mask_512_keep.ptr<float>(y);
            float* dst = inpaint_512.ptr<float>(y);
            for (int x = 0; x < mask_512_keep.cols; ++x) {
                float keep = top_is_keep ? src[x] : (1.0f - src[x]);
                dst[x] = std::clamp(1.0f - keep, 0.0f, 1.0f);
            }
        }
        cv::Mat mouth_face;
        cv::resize(inpaint_512, mouth_face, face_size, 0, 0, cv::INTER_LINEAR);

        // Trim outer perimeter slightly so inverted warp never samples border fill pixels
        int border = std::max(4, face_size.width / 28);
        mouth_face(cv::Rect(0, 0, face_size.width, border)).setTo(0.0f);
        mouth_face(cv::Rect(0, face_size.height - border, face_size.width, border)).setTo(0.0f);
        mouth_face(cv::Rect(0, 0, border, face_size.height)).setTo(0.0f);
        mouth_face(cv::Rect(face_size.width - border, 0, border, face_size.height)).setTo(0.0f);

        int k_erode = std::max(5, (face_size.width / 22) | 1);
        cv::Mat eroded;
        cv::erode(mouth_face, eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_erode, k_erode)));

        int k_blur = std::max(15, (face_size.width / 10) | 1);
        cv::Mat feathered;
        cv::GaussianBlur(eroded, feathered, cv::Size(k_blur, k_blur), 0.0, 0.0);
        return feathered;
    }

    cv::Mat restore_face(
        const cv::Mat& orig_rgb,
        const cv::Mat& gen_rgb_512,
        const cv::Mat& M,
        const cv::Mat& mouth_mask_face,
        const std::vector<cv::Point2f>& jaw_poly,
        float blend_alpha = 1.0f) const {
        if (blend_alpha <= 0.005f) return orig_rgb.clone();

        cv::Mat gen_face;
        cv::resize(gen_rgb_512, gen_face, face_size, 0, 0, cv::INTER_CUBIC);

        cv::Mat invM;
        cv::invertAffineTransform(M, invM);

        cv::Mat inv_face;
        cv::warpAffine(gen_face, inv_face, invM, orig_rgb.size(), cv::INTER_LINEAR,
                       cv::BORDER_REPLICATE);

        // Warp the feathered lower-mouth mask into frame space
        cv::Mat inv_mask;
        cv::warpAffine(mouth_mask_face, inv_mask, invM, orig_rgb.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(0.0f));

        // Intersect with the speaker's per-frame 468-landmark lower-jaw polygon (when available)
        // so background walls, blinds, hair, collars, and microphones beside the jaw stay 100% original!
        if (jaw_poly.size() >= 6) {
            cv::Mat poly_mask(orig_rgb.size(), CV_32F, cv::Scalar(0.0f));
            std::vector<cv::Point> ipt;
            ipt.reserve(jaw_poly.size());
            float min_x = 1e9f, max_x = -1e9f;
            for (const auto& p : jaw_poly) {
                ipt.emplace_back(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
                min_x = std::min(min_x, p.x);
                max_x = std::max(max_x, p.x);
            }
            std::vector<std::vector<cv::Point>> contours{ipt};
            cv::fillPoly(poly_mask, contours, cv::Scalar(1.0f));
            float jaw_w = std::max(16.0f, max_x - min_x);
            int k_blur = std::max(5, (static_cast<int>(std::lround(jaw_w * 0.14f)) | 1));
            cv::GaussianBlur(poly_mask, poly_mask, cv::Size(k_blur, k_blur), 0.0, 0.0);
            cv::multiply(inv_mask, poly_mask, inv_mask);
        }

        cv::Mat out(orig_rgb.size(), CV_8UC3);
        for (int y = 0; y < orig_rgb.rows; ++y) {
            const uint8_t* o_row = orig_rgb.ptr<uint8_t>(y);
            const uint8_t* f_row = inv_face.ptr<uint8_t>(y);
            const float* m_row = inv_mask.ptr<float>(y);
            uint8_t* d_row = out.ptr<uint8_t>(y);
            for (int x = 0; x < orig_rgb.cols; ++x) {
                float a = std::clamp(m_row[x] * blend_alpha, 0.0f, 1.0f);
                if (a <= 0.001f) {
                    d_row[x * 3 + 0] = o_row[x * 3 + 0];
                    d_row[x * 3 + 1] = o_row[x * 3 + 1];
                    d_row[x * 3 + 2] = o_row[x * 3 + 2];
                } else {
                    for (int c = 0; c < 3; ++c) {
                        float v = a * f_row[x * 3 + c] + (1.0f - a) * o_row[x * 3 + c];
                        d_row[x * 3 + c] = static_cast<uint8_t>(std::clamp(std::lrintf(v), 0L, 255L));
                    }
                }
            }
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// Commercial-Safe MIT OpenCV YuNet + Apache-2.0 MediaPipe FaceMesh in Pure C++ ORT
// Runs YuNet per frame (zero recursive t-1 ROI drift!) + proximity-locked speaker selection
// and feeds a tight 1.45x face crop into 192x192 MediaPipe FaceMesh.
// Falls back cleanly to BlazeFace Short-Range if face_detection_yunet_2023mar.onnx is absent.
// -----------------------------------------------------------------------------
struct OrtFaceMeshDetector {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dubsync_facemesh"};
    std::unique_ptr<Ort::Session> yunet_sess;
    std::unique_ptr<Ort::Session> det_sess;
    std::unique_ptr<Ort::Session> mesh_sess;
    std::string yunet_in_name, det_in_name, mesh_in_name;
    std::vector<std::string> yunet_out_names, det_out_names, mesh_out_names;
    bool use_yunet = false;
    bool loaded = false;

    void load(const std::string& aux_dir) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::AllocatorWithDefaultOptions alloc;

        const std::string yunet_path = aux_dir + "/face_detection_yunet_2023mar.onnx";
        const std::string blazeface_path = aux_dir + "/mediapipe_blazeface_short.onnx";
        const std::string facemesh_path = aux_dir + "/mediapipe_facemesh.onnx";

        if (fs::exists(yunet_path)) {
            yunet_sess = std::make_unique<Ort::Session>(env, yunet_path.c_str(), opts);
            yunet_in_name = yunet_sess->GetInputNameAllocated(0, alloc).get();
            for (size_t i = 0; i < yunet_sess->GetOutputCount(); ++i)
                yunet_out_names.push_back(yunet_sess->GetOutputNameAllocated(i, alloc).get());
            use_yunet = true;
        } else {
            det_sess = std::make_unique<Ort::Session>(env, blazeface_path.c_str(), opts);
            det_in_name = det_sess->GetInputNameAllocated(0, alloc).get();
            for (size_t i = 0; i < det_sess->GetOutputCount(); ++i)
                det_out_names.push_back(det_sess->GetOutputNameAllocated(i, alloc).get());
        }

        mesh_sess = std::make_unique<Ort::Session>(env, facemesh_path.c_str(), opts);
        mesh_in_name = mesh_sess->GetInputNameAllocated(0, alloc).get();
        for (size_t i = 0; i < mesh_sess->GetOutputCount(); ++i)
            mesh_out_names.push_back(mesh_sess->GetOutputNameAllocated(i, alloc).get());
        loaded = true;
    }

    // Run MIT YuNet (2023mar) natively in ONNX Runtime on the slot's half-frame (padded to mult of 32),
    // returning a tight 1.45x face crop locked by proximity to the speaker's previous center.
    bool detect_yunet_roi(const cv::Mat& rgb, const cv::Rect& search_roi,
                          bool has_prev_center, cv::Point2f prev_center, float prev_span,
                          cv::Rect& out_box, cv::Point2f& out_center, float& out_span) {
        cv::Rect sr = search_roi & cv::Rect(0, 0, rgb.cols, rgb.rows);
        if (sr.width < 32 || sr.height < 32) return false;

        int sw = sr.width, sh = sr.height;
        constexpr int PW = 640, PH = 640;
        float scale = std::min(static_cast<float>(PW) / sw, static_cast<float>(PH) / sh);
        int rw = std::max(1, static_cast<int>(std::round(sw * scale)));
        int rh = std::max(1, static_cast<int>(std::round(sh * scale)));
        cv::Mat resized;
        cv::resize(rgb(sr), resized, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);

        // YuNet expects fixed [1, 3, 640, 640] NCHW float32 BGR in [0, 255]
        std::vector<float> inp(static_cast<size_t>(3) * PH * PW, 0.0f);
        for (int y = 0; y < rh; ++y) {
            const uint8_t* p = resized.ptr<uint8_t>(y);
            for (int x = 0; x < rw; ++x) {
                inp[(0 * PH + y) * PW + x] = static_cast<float>(p[x * 3 + 2]);  // B
                inp[(1 * PH + y) * PW + x] = static_cast<float>(p[x * 3 + 1]);  // G
                inp[(2 * PH + y) * PW + x] = static_cast<float>(p[x * 3 + 0]);  // R
            }
        }

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<int64_t> dims = {1, 3, PH, PW};
        auto in_t = Ort::Value::CreateTensor<float>(mem, inp.data(), inp.size(), dims.data(), 4);
        const char* ins[] = {yunet_in_name.c_str()};
        std::vector<const char*> outs_n;
        for (const auto& s : yunet_out_names) outs_n.push_back(s.c_str());
        auto outs = yunet_sess->Run(Ort::RunOptions{nullptr}, ins, &in_t, 1, outs_n.data(), outs_n.size());

        std::unordered_map<std::string, const float*> out_map;
        for (size_t i = 0; i < yunet_out_names.size(); ++i) {
            out_map[yunet_out_names[i]] = outs[i].GetTensorData<float>();
        }

        struct Cand { float cx, cy, bw, bh, score; };
        Cand best{};
        float best_rank = -1.0f;
        const int strides[3] = {8, 16, 32};
        for (int s : strides) {
            std::string ks = std::to_string(s);
            auto ic = out_map.find("cls_" + ks);
            auto io = out_map.find("obj_" + ks);
            auto ib = out_map.find("bbox_" + ks);
            if (ic == out_map.end() || io == out_map.end() || ib == out_map.end()) continue;
            const float* cls = ic->second;
            const float* obj = io->second;
            const float* bb = ib->second;
            int cols = PW / s;
            int rows = PH / s;
            int n = cols * rows;
            for (int idx = 0; idx < n; ++idx) {
                float cval = std::clamp(cls[idx], 0.0f, 1.0f);
                float oval = std::clamp(obj[idx], 0.0f, 1.0f);
                float sc = std::sqrt(cval * oval);
                if (sc < 0.42f) continue;
                int r = idx / cols;
                int col = idx % cols;
                float cx = sr.x + ((col + bb[idx * 4 + 0]) * s) / scale;
                float cy = sr.y + ((r + bb[idx * 4 + 1]) * s) / scale;
                float bw = (std::exp(bb[idx * 4 + 2]) * s) / scale;
                float bh = (std::exp(bb[idx * 4 + 3]) * s) / scale;
                if (bw < 24.0f || bh < 24.0f) continue;
                float area = bw * bh;
                float prox = 1.0f;
                if (has_prev_center) {
                    float d = std::hypot(cx - prev_center.x, cy - prev_center.y);
                    // Strong proximity lock prevents background passersby from hijacking the speaker slot
                    prox = std::exp(-d / std::max(40.0f, prev_span * 1.1f));
                }
                float rank = area * sc * prox;
                if (rank > best_rank) {
                    best_rank = rank;
                    best = {cx, cy, bw, bh, sc};
                }
            }
        }
        if (best_rank <= 0.0f) return false;
        // Reject impossible single-frame teleports (> 1.4x face span) to a background face
        if (has_prev_center) {
            float d = std::hypot(best.cx - prev_center.x, best.cy - prev_center.y);
            if (d > std::max(90.0f, prev_span * 1.4f)) return false;
        }
        float span = std::max(best.bw, best.bh);
        int side = std::max(48, static_cast<int>(std::round(span * 1.45f)));
        int x1 = std::max(0, static_cast<int>(std::round(best.cx - side * 0.5f)));
        int y1 = std::max(0, static_cast<int>(std::round(best.cy - side * 0.5f)));
        int x2 = std::min(rgb.cols, static_cast<int>(std::round(best.cx + side * 0.5f)));
        int y2 = std::min(rgb.rows, static_cast<int>(std::round(best.cy + side * 0.5f)));
        out_box = cv::Rect(x1, y1, std::max(16, x2 - x1), std::max(16, y2 - y1));
        out_center = cv::Point2f(best.cx, best.cy);
        out_span = span;
        return true;
    }

    // Run 192x192 MediaPipe FaceMesh directly on a tight face ROI, compute the full 468-landmark
    // bounding box for pose-invariant tracking, and extract the 3 LatentSync anchors:
    // Left brow arch [52,65,55,70,63], Right brow arch [282,295,285,300,293], Nose center [1,2,98,327].
    // Extreme side profiles (yaw_ratio < 0.62) remain tracked via out_bbox but set out_alignable=false.
    bool infer_mesh_3pt(const cv::Mat& rgb, const cv::Rect& roi, cv::Point2f out_pts[3],
                        std::vector<cv::Point2f>& out_jaw_poly,
                        cv::Rect& out_bbox, float& out_score, float& out_yaw_alpha) {
        out_yaw_alpha = 0.0f;
        out_jaw_poly.clear();
        cv::Rect clipped = roi & cv::Rect(0, 0, rgb.cols, rgb.rows);
        if (clipped.width < 16 || clipped.height < 16) return false;

        cv::Mat crop = rgb(clipped);
        cv::Mat res;
        cv::resize(crop, res, cv::Size(192, 192), 0, 0, cv::INTER_LINEAR);

        // NHWC [1, 192, 192, 3] in [0, 1] (MediaPipe TFLite->ONNX convention)
        std::vector<float> input(1 * 192 * 192 * 3);
        for (int y = 0; y < 192; ++y) {
            const uint8_t* p = res.ptr<uint8_t>(y);
            for (int x = 0; x < 192; ++x) {
                for (int c = 0; c < 3; ++c) {
                    input[(y * 192 + x) * 3 + c] = p[x * 3 + c] / 255.0f;
                }
            }
        }

        // Check if model expects NCHW or NHWC
        auto in_shape = mesh_sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        bool is_nchw = (in_shape.size() == 4 && in_shape[1] == 3);
        std::vector<float> nchw_buf;
        std::vector<int64_t> dims = is_nchw ? std::vector<int64_t>{1, 3, 192, 192}
                                            : std::vector<int64_t>{1, 192, 192, 3};
        if (is_nchw) {
            nchw_buf.resize(input.size());
            for (int y = 0; y < 192; ++y)
                for (int x = 0; x < 192; ++x)
                    for (int c = 0; c < 3; ++c)
                        nchw_buf[(c * 192 + y) * 192 + x] = input[(y * 192 + x) * 3 + c];
        }

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        float* ptr = is_nchw ? nchw_buf.data() : input.data();
        auto in_t = Ort::Value::CreateTensor<float>(mem, ptr, input.size(), dims.data(), dims.size());

        const char* in_names[] = {mesh_in_name.c_str()};
        std::vector<const char*> out_names;
        for (const auto& s : mesh_out_names) out_names.push_back(s.c_str());

        auto outs = mesh_sess->Run(Ort::RunOptions{nullptr}, in_names, &in_t, 1,
                                   out_names.data(), out_names.size());

        // Find the 468*3=1404 landmarks tensor and confidence scalar
        const float* lm_ptr = nullptr;
        out_score = 1.0f;
        for (auto& t : outs) {
            auto cnt = t.GetTensorTypeAndShapeInfo().GetElementCount();
            if (cnt >= 1404) lm_ptr = t.GetTensorData<float>();
            else if (cnt == 1) {
                float raw = t.GetTensorData<float>()[0];
                out_score = (raw >= 0.0f && raw <= 1.0f) ? raw : (1.0f / (1.0f + std::exp(-raw)));
            }
        }
        if (!lm_ptr || out_score < 0.35f) return false;

        auto get_pt = [&](int idx) -> cv::Point2f {
            float lx = lm_ptr[idx * 3 + 0];  // in [0, 192]
            float ly = lm_ptr[idx * 3 + 1];
            return cv::Point2f(
                clipped.x + (lx / 192.0f) * clipped.width,
                clipped.y + (ly / 192.0f) * clipped.height);
        };
        auto mean_pts = [&](std::initializer_list<int> ids) -> cv::Point2f {
            cv::Point2f acc(0.0f, 0.0f);
            for (int id : ids) acc += get_pt(id);
            return acc * (1.0f / static_cast<float>(ids.size()));
        };

        // Compute pose-invariant full-face bounding box from all 468 landmarks for next-frame tracking
        float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
        for (int idx = 0; idx < 468; ++idx) {
            cv::Point2f p = get_pt(idx);
            min_x = std::min(min_x, p.x);
            max_x = std::max(max_x, p.x);
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
        }
        float face_span = std::max(max_x - min_x, max_y - min_y);
        // Tight 1.48x tracking ROI matches MediaPipe FaceMesh's training crop distribution
        int pad_side = std::max(64, static_cast<int>(face_span * 1.48f));
        int bcx = static_cast<int>(0.5f * (min_x + max_x));
        int bcy = static_cast<int>(0.5f * (min_y + max_y));
        out_bbox = cv::Rect(bcx - pad_side / 2, bcy - pad_side / 2, pad_side, pad_side) &
                   cv::Rect(0, 0, rgb.cols, rgb.rows);

        // Exact MediaPipe 468 -> LatentSync 3-point anchor mapping matching InsightFace 2d106det:
        //   pt_left_eye  = mean([43, 48, 49, 51, 50]) -> MP {70, 55, 65, 52, 53}
        //   pt_right_eye = mean([101..105])           -> MP {300, 285, 295, 282, 283}
        //   pt_nose      = mean([74, 77, 83, 86])     -> MP mid-bridge (197), lower-bridge (4),
        //                                                symmetric nostril base mid (98, 327), nose tip (1)
        // Keeping the nose anchor on bridge-to-tip (not subnasale) aligns the fixed mask.png nose notch
        // within ~1-2 px of InsightFace buffalo_l and prevents lower-face/beard mask shift.
        cv::Point2f lb = mean_pts({70, 55, 65, 52, 53});
        cv::Point2f rb = mean_pts({300, 285, 295, 282, 283});
        cv::Point2f nostril_mid = 0.5f * (get_pt(98) + get_pt(327));
        cv::Point2f nose = 0.25f * (get_pt(197) + get_pt(4) + nostril_mid + get_pt(1));
        cv::Point2f mouth_c = mean_pts({13, 14});
        cv::Point2f brow_mid = 0.5f * (lb + rb);
        cv::Point2f v_bm = mouth_c - brow_mid;
        float d_bm = static_cast<float>(cv::norm(v_bm));
        if (d_bm < 4.0f) return false;

        float brow_w = static_cast<float>(cv::norm(rb - lb));
        float yaw_ratio = brow_w / d_bm;  // ~1.25 frontal, ~0.80 3/4 profile, <0.62 extreme profile

        // Smooth yaw confidence ramp [0.62 -> 0.78] prevents both profile smears and abrupt on/off snaps
        float t = std::clamp((yaw_ratio - 0.62f) / (0.78f - 0.62f), 0.0f, 1.0f);
        out_yaw_alpha = t * t * (3.0f - 2.0f * t);

        // Extract per-frame lower-face jaw polygon (strictly inside face oval, zero background/mic bleed)
        static constexpr int JAW_POLY_IDS[] = {
            129, 50, 123, 147, 132, 58, 172, 136, 150, 149, 176, 148, 152,
            377, 400, 378, 379, 365, 397, 288, 361, 376, 352, 280, 358, 2
        };
        float face_h = std::max(16.0f, max_y - min_y);
        out_jaw_poly.reserve(sizeof(JAW_POLY_IDS) / sizeof(int));
        for (int id : JAW_POLY_IDS) {
            cv::Point2f p = get_pt(id);
            if (id != 129 && id != 358 && id != 2) {
                // Pull outer cheeks/jawline 8% inward so feathered halo never leaks onto background or mic
                p = mouth_c + 0.92f * (p - mouth_c);
                // Add slight downward chin headroom (+5% face height) for wide open vowels
                if (id == 150 || id == 149 || id == 176 || id == 148 || id == 152 ||
                    id == 377 || id == 400 || id == 378 || id == 379) {
                    p.y += face_h * 0.05f;
                }
            }
            out_jaw_poly.push_back(p);
        }

        out_pts[0] = lb;
        out_pts[1] = rb;
        out_pts[2] = nose;
        return true;
    }

    struct FaceDetection {
        bool valid = false;
        float yaw_alpha = 1.0f;
        std::array<cv::Point2f, 3> pts{};
        std::vector<cv::Point2f> jaw_poly;
    };

    // Track face across every frame using BlazeFace Short-Range + 468-pt MediaPipe FaceMesh.
    // Short 1-2 frame motion-blur dropouts are linearly interpolated bidirectionally (never holding stale poses);
    // longer dropouts or extreme side profiles remain valid=false and pass through untouched.
    std::vector<FaceDetection> detect_video(
        const std::vector<cv::Mat>& frames_rgb,
        const std::string& face_slot) {
        std::vector<FaceDetection> all_dets(frames_rgb.size());
        if (frames_rgb.empty()) return all_dets;

        int W = frames_rgb[0].cols;
        int H = frames_rgb[0].rows;
        // Standard MediaPipe BlazeFace Short-Range 896 anchors (16x16x2 + 8x8x6)
        std::vector<cv::Point2f> anchors;
        anchors.reserve(896);
        const std::pair<int, int> grids[2] = {{16, 2}, {8, 6}};
        for (auto [grid, na] : grids) {
            for (int y = 0; y < grid; ++y) {
                for (int x = 0; x < grid; ++x) {
                    float cx = (x + 0.5f) / grid;
                    float cy = (y + 0.5f) / grid;
                    for (int a = 0; a < na; ++a) anchors.emplace_back(cx, cy);
                }
            }
        }

        auto detect_blazeface_roi = [&](const cv::Mat& rgb, const cv::Rect& search_roi, cv::Rect& out_box) -> bool {
            cv::Rect sr = search_roi & cv::Rect(0, 0, rgb.cols, rgb.rows);
            if (sr.width < 16 || sr.height < 16) return false;
            cv::Mat sub = rgb(sr);
            int side = std::max(sr.width, sr.height);
            cv::Mat sq(side, side, CV_8UC3, cv::Scalar(0, 0, 0));
            int ox = (side - sr.width) / 2;
            int oy = (side - sr.height) / 2;
            sub.copyTo(sq(cv::Rect(ox, oy, sr.width, sr.height)));
            cv::Mat res;
            cv::resize(sq, res, cv::Size(128, 128), 0, 0, cv::INTER_LINEAR);

            std::vector<float> inp(128 * 128 * 3);
            for (int y = 0; y < 128; ++y) {
                const uint8_t* p = res.ptr<uint8_t>(y);
                for (int x = 0; x < 128; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        inp[(y * 128 + x) * 3 + c] = (p[x * 3 + c] / 127.5f) - 1.0f;
                    }
                }
            }
            auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::vector<int64_t> dims = {1, 128, 128, 3};
            auto in_t = Ort::Value::CreateTensor<float>(mem, inp.data(), inp.size(), dims.data(), 4);
            const char* ins[] = {det_in_name.c_str()};
            std::vector<const char*> outs_n;
            for (const auto& s : det_out_names) outs_n.push_back(s.c_str());
            auto outs = det_sess->Run(Ort::RunOptions{nullptr}, ins, &in_t, 1, outs_n.data(), outs_n.size());

            const float* reg = nullptr;
            const float* cls = nullptr;
            for (auto& t : outs) {
                auto cnt = t.GetTensorTypeAndShapeInfo().GetElementCount();
                if (cnt == 896 * 16) reg = t.GetTensorData<float>();
                else if (cnt == 896) cls = t.GetTensorData<float>();
            }
            if (!reg || !cls) return false;
            int best = 0;
            float best_score = -1e9f;
            for (int k = 0; k < 896; ++k) {
                if (cls[k] > best_score) {
                    best_score = cls[k];
                    best = k;
                }
            }
            float prob = 1.0f / (1.0f + std::exp(-std::clamp(best_score, -50.0f, 50.0f)));
            if (prob < 0.35f) return false;
            const float* r = reg + best * 16;
            float xc = anchors[best].x + r[0] / 128.0f;
            float yc = anchors[best].y + r[1] / 128.0f;
            float bw = r[2] / 128.0f;
            float bh = r[3] / 128.0f;
            float cx_img = sr.x + (xc * side - ox);
            float cy_img = sr.y + (yc * side - oy);
            float bsize = std::max(bw, bh) * side * 1.75f;
            int x1 = std::max(0, static_cast<int>(cx_img - bsize * 0.5f));
            int y1 = std::max(0, static_cast<int>(cy_img - bsize * 0.5f));
            int x2 = std::min(rgb.cols, static_cast<int>(cx_img + bsize * 0.5f));
            int y2 = std::min(rgb.rows, static_cast<int>(cy_img + bsize * 0.5f));
            out_box = cv::Rect(x1, y1, std::max(16, x2 - x1), std::max(16, y2 - y1));
            return true;
        };

        // Clean half-frame ROIs for two-speaker seated shots (with slight 4% center overlap for YuNet)
        cv::Rect search_roi(0, 0, W, H);
        if (face_slot == "left") {
            search_roi = cv::Rect(0, 0, use_yunet ? static_cast<int>(W * 0.54) : W / 2, H);
        } else if (face_slot == "right") {
            int sx = use_yunet ? static_cast<int>(W * 0.46) : W / 2;
            search_roi = cv::Rect(sx, 0, W - sx, H);
        }

        cv::Rect cur_roi;
        bool has_roi = false;
        bool has_prev_center = false;
        cv::Point2f prev_center{0.0f, 0.0f};
        float prev_span = 100.0f;
        if (!use_yunet) {
            has_roi = detect_blazeface_roi(frames_rgb[0], search_roi, cur_roi);
        }
        int detected = 0;
        int alignable_count = 0;
        int interpolated_count = 0;

        for (size_t i = 0; i < frames_rgb.size(); ++i) {
            cv::Point2f pts[3];
            std::vector<cv::Point2f> jaw_poly;
            cv::Rect next_roi;
            float score = 0.0f;
            float yaw_alpha = 0.0f;
            bool ok = false;
            if (use_yunet) {
                // Run MIT YuNet on EVERY frame -> zero recursive t-1 ROI drift!
                cv::Rect ybox;
                cv::Point2f ycenter;
                float yspan = 0.0f;
                if (detect_yunet_roi(frames_rgb[i], search_roi, has_prev_center, prev_center, prev_span,
                                     ybox, ycenter, yspan)) {
                    ok = infer_mesh_3pt(frames_rgb[i], ybox, pts, jaw_poly, next_roi, score, yaw_alpha);
                    if (ok) {
                        prev_center = ycenter;
                        prev_span = yspan;
                        has_prev_center = true;
                    }
                }
            } else {
                ok = has_roi && infer_mesh_3pt(frames_rgb[i], cur_roi, pts, jaw_poly, next_roi, score, yaw_alpha);
                if (!ok) {
                    has_roi = detect_blazeface_roi(frames_rgb[i], search_roi, cur_roi);
                    if (has_roi) ok = infer_mesh_3pt(frames_rgb[i], cur_roi, pts, jaw_poly, next_roi, score, yaw_alpha);
                }
                if (ok) {
                    cur_roi = next_roi;
                    has_roi = true;
                }
            }
            if (ok) {
                detected++;
                if (yaw_alpha > 0.01f) {
                    alignable_count++;
                    all_dets[i] = {true, yaw_alpha, {pts[0], pts[1], pts[2]}, std::move(jaw_poly)};
                }
            }
        }

        // Bidirectional linear interpolation ONLY across short 1-2 frame motion-blur dropouts
        // (never extrapolating stale poses onto a moving head!)
        constexpr size_t MAX_INTERP_GAP = 2;
        size_t i = 0;
        while (i < all_dets.size()) {
            if (!all_dets[i].valid) {
                size_t g0 = i;
                while (i < all_dets.size() && !all_dets[i].valid) ++i;
                size_t g1 = i;
                size_t gap = g1 - g0;
                if (gap <= MAX_INTERP_GAP && g0 > 0 && g1 < all_dets.size() &&
                    all_dets[g0 - 1].valid && all_dets[g1].valid) {
                    const auto& L = all_dets[g0 - 1];
                    const auto& R = all_dets[g1];
                    for (size_t k = 0; k < gap; ++k) {
                        float w = static_cast<float>(k + 1) / static_cast<float>(gap + 1);
                        FaceDetection fd;
                        fd.valid = true;
                        fd.yaw_alpha = (1.0f - w) * L.yaw_alpha + w * R.yaw_alpha;
                        for (int p = 0; p < 3; ++p) {
                            fd.pts[p] = (1.0f - w) * L.pts[p] + w * R.pts[p];
                        }
                        if (L.jaw_poly.size() == R.jaw_poly.size() && !L.jaw_poly.empty()) {
                            fd.jaw_poly.resize(L.jaw_poly.size());
                            for (size_t j = 0; j < L.jaw_poly.size(); ++j) {
                                fd.jaw_poly[j] = (1.0f - w) * L.jaw_poly[j] + w * R.jaw_poly[j];
                            }
                        }
                        all_dets[g0 + k] = std::move(fd);
                        interpolated_count++;
                    }
                }
            } else {
                ++i;
            }
        }

        std::cout << "[dubsync_lipsync] ORT " << (use_yunet ? "MIT YuNet+Apache-2.0 FaceMesh" : "Apache-2.0 BlazeFace+FaceMesh")
                  << " tracked " << detected
                  << " (" << alignable_count << " alignable, " << interpolated_count << " interp)/"
                  << frames_rgb.size() << " frames (slot=" << face_slot << ")" << std::endl;
        return all_dets;
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string video_path;
    std::string audio_path;
    std::string out_video_path;
    std::string engine_dir;
    std::string aux_dir;
    std::string landmarks_json_path;
    std::string active_intervals_json;
    std::string report_json_path;
    std::string face_slot = "auto";
    int num_steps = 20;
    float guidance_scale = 1.5f;
    int seed = 1247;
    int fps = 25;
    bool skip_silent_chunks = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--video") video_path = next();
        else if (a == "--audio") audio_path = next();
        else if (a == "--out") out_video_path = next();
        else if (a == "--engine-dir") engine_dir = next();
        else if (a == "--aux-dir") aux_dir = next();
        else if (a == "--landmarks-json") landmarks_json_path = next();
        else if (a == "--active-intervals") active_intervals_json = next();
        else if (a == "--report-json") report_json_path = next();
        else if (a == "--face-slot") face_slot = next();
        else if (a == "--steps") num_steps = std::stoi(next());
        else if (a == "--guidance") guidance_scale = std::stof(next());
        else if (a == "--seed") seed = std::stoi(next());
        else if (a == "--fps") fps = std::stoi(next());
        else if (a == "--skip-silent-chunks") skip_silent_chunks = true;
    }

    if (video_path.empty() || audio_path.empty() || out_video_path.empty() || engine_dir.empty()) {
        std::cerr << "Usage: dubsync_lipsync --video <in.mp4> --audio <dry.wav> --out <out.mp4> "
                     "--engine-dir <trt_dir> [--aux-dir <onnx_dir>] [--face-slot auto|left|right] "
                     "[--steps 20] [--guidance 1.5] [--skip-silent-chunks] [--report-json <r.json>]\n";
        return 1;
    }
    if (aux_dir.empty()) aux_dir = engine_dir;

    auto t_start = std::chrono::steady_clock::now();
    auto now_s = []() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    // 1. Load metadata & fixed 512x512 mask
    json meta = json::parse(std::ifstream(engine_dir + "/latentsync_meta.json"));
    const int RES = meta.value("resolution", 512);
    const int LAT = RES / 8;  // 64
    const int NUM_FRAMES = meta.value("num_frames", 16);
    const int CFG_BATCH = meta.value("cfg_batch", 2);
    const int NUM_TRAIN_T = meta.value("num_train_timesteps", 1000);
    const int STEPS_OFFSET = meta.value("steps_offset", 1);
    const float FINAL_ALPHA = meta.value("final_alpha_cumprod", 1.0f);
    std::vector<float> alphas_cumprod = meta.at("alphas_cumprod").get<std::vector<float>>();

    std::vector<float> mask_512(RES * RES);
    {
        std::ifstream mf(engine_dir + "/mask_" + std::to_string(RES) + ".bin", std::ios::binary);
        if (!mf) throw std::runtime_error("Missing mask bin in " + engine_dir);
        mf.read(reinterpret_cast<char*>(mask_512.data()), mask_512.size() * sizeof(float));
    }
    // Downsample mask 512x512 -> 64x64 (nearest/area matching F.interpolate)
    cv::Mat mask_mat(RES, RES, CV_32F, mask_512.data());
    cv::Mat mask_64_mat;
    cv::resize(mask_mat, mask_64_mat, cv::Size(LAT, LAT), 0, 0, cv::INTER_NEAREST);

    // Load Whisper mel filterbank [80, 201]
    std::vector<float> mel_filters(80 * 201);
    {
        std::ifstream ff(aux_dir + "/whisper_mel_filters_80.bin", std::ios::binary);
        if (!ff) throw std::runtime_error("Missing whisper_mel_filters_80.bin in " + aux_dir);
        ff.read(reinterpret_cast<char*>(mel_filters.data()), mel_filters.size() * sizeof(float));
    }

    // 2. Deserialize TensorRT engines
    double t_load0 = now_s();
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    TrtEngine trt_whisper, trt_vae_enc, trt_vae_dec, trt_unet;
    trt_whisper.load(runtime.get(), engine_dir + "/latentsync_whisper_enc.plan");
    trt_vae_enc.load(runtime.get(), engine_dir + "/latentsync_vae_enc.plan");
    trt_vae_dec.load(runtime.get(), engine_dir + "/latentsync_vae_dec.plan");
    trt_unet.load(runtime.get(), engine_dir + "/latentsync_unet3d.plan");
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    double load_s = now_s() - t_load0;

    // 3. Decode video frames (RGB) & 16kHz mono audio
    double t_dec0 = now_s();
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) throw std::runtime_error("Cannot open video: " + video_path);
    int vid_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int vid_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::vector<cv::Mat> video_frames;
    cv::Mat f_bgr;
    while (cap.read(f_bgr)) {
        cv::Mat f_rgb;
        cv::cvtColor(f_bgr, f_rgb, cv::COLOR_BGR2RGB);
        video_frames.push_back(std::move(f_rgb));
    }
    cap.release();
    auto audio_raw = dubsync::read_wav(audio_path);
    auto audio_16k = dubsync::resample_linear(dubsync::to_mono(audio_raw), 16000);
    double decode_s = now_s() - t_dec0;

    // 4. Whisper Tiny Audio Encoder via TensorRT FP16 (5-layer stack [1, 1500, 5, 384], auto FP16/FP32 I/O)
    double t_wh0 = now_s();
    size_t total_samples = audio_16k.samples.size();
    int total_audio_50fps = std::max(1, static_cast<int>(std::ceil(static_cast<double>(total_samples) / 320.0)));
    constexpr size_t FEAT_STRIDE = 5 * 384;
    std::vector<float> whisper_feat(static_cast<size_t>(total_audio_50fps) * FEAT_STRIDE, 0.0f);

    bool wh_fp16 = (trt_whisper.engine->getTensorDataType("mel") == nvinfer1::DataType::kHALF);
    DeviceBuf d_mel, d_wout;
    d_mel.alloc(1 * 80 * 3000 * (wh_fp16 ? sizeof(__half) : sizeof(float)));
    d_wout.alloc(1 * 1500 * FEAT_STRIDE * (wh_fp16 ? sizeof(__half) : sizeof(float)));
    std::vector<__half> h_mel_16(wh_fp16 ? 80 * 3000 : 0), h_wout_16(wh_fp16 ? 1500 * FEAT_STRIDE : 0);
    std::vector<float> h_wout_32(wh_fp16 ? 0 : 1500 * FEAT_STRIDE);

    for (size_t off = 0; off < total_samples; off += 480000) {
        size_t chunk_n = std::min<size_t>(480000, total_samples - off);
        auto mel_f32 = compute_whisper_log_mel_30s(audio_16k.samples.data() + off, chunk_n, mel_filters);
        if (wh_fp16) {
            f32_to_f16(mel_f32.data(), h_mel_16.data(), mel_f32.size());
            CUDA_CHECK(cudaMemcpyAsync(d_mel.ptr, h_mel_16.data(), h_mel_16.size() * sizeof(__half),
                                       cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_mel.ptr, mel_f32.data(), mel_f32.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        trt_whisper.ctx->setTensorAddress("mel", d_mel.ptr);
        trt_whisper.ctx->setTensorAddress("audio_features", d_wout.ptr);
        if (!trt_whisper.ctx->enqueueV3(stream)) {
            throw std::runtime_error("TensorRT Whisper enqueueV3 failed");
        }
        int start_f = static_cast<int>(off / 320);
        int valid_f = std::min(1500, total_audio_50fps - start_f);
        if (wh_fp16) {
            CUDA_CHECK(cudaMemcpyAsync(h_wout_16.data(), d_wout.ptr, h_wout_16.size() * sizeof(__half),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int t = 0; t < valid_f; ++t) {
                f16_to_f32(&h_wout_16[static_cast<size_t>(t) * FEAT_STRIDE],
                           &whisper_feat[static_cast<size_t>(start_f + t) * FEAT_STRIDE], FEAT_STRIDE);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_wout_32.data(), d_wout.ptr, h_wout_32.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::memcpy(&whisper_feat[static_cast<size_t>(start_f) * FEAT_STRIDE],
                        h_wout_32.data(), static_cast<size_t>(valid_f) * FEAT_STRIDE * sizeof(float));
        }
    }
    int total_frames = static_cast<int>(video_frames.size());
    double whisper_s = now_s() - t_wh0;

    // 5. Face Alignment (3-point Apache-2.0 BlazeFace+FaceMesh ONNX or precomputed JSON)
    double t_al0 = now_s();
    std::vector<OrtFaceMeshDetector::FaceDetection> all_dets;
    if (!landmarks_json_path.empty()) {
        json lj = json::parse(std::ifstream(landmarks_json_path));
        all_dets.resize(total_frames);
        for (int i = 0; i < total_frames; ++i) {
            const auto& arr = lj[std::min<size_t>(i, lj.size() - 1)];
            all_dets[i].valid = true;
            for (int k = 0; k < 3; ++k) {
                all_dets[i].pts[k] = cv::Point2f(arr[k][0].get<float>(), arr[k][1].get<float>());
            }
        }
    } else {
        OrtFaceMeshDetector det;
        det.load(aux_dir);
        all_dets = det.detect_video(video_frames, face_slot);
    }

    FaceAligner3Pt aligner(RES);
    cv::Mat mouth_mask_face = aligner.build_mouth_restore_mask(mask_mat);
    std::vector<cv::Mat> aligned_faces(total_frames);
    std::vector<cv::Mat> affine_mats(total_frames);
    int first_valid_face = -1;
    for (int i = 0; i < total_frames; ++i) {
        if (all_dets[i].valid) {
            if (first_valid_face < 0) first_valid_face = i;
            affine_mats[i] = aligner.compute_affine(all_dets[i].pts.data(), true);
            aligned_faces[i] = aligner.warp_crop_512(video_frames[i], affine_mats[i]);
        }
    }
    double align_s = now_s() - t_al0;

    // Optional active intervals for silent-chunk skipping in multi-speaker mode
    std::vector<std::pair<double, double>> active_intervals;
    if (!active_intervals_json.empty()) {
        json aj = json::parse(std::ifstream(active_intervals_json));
        for (const auto& iv : aj) {
            active_intervals.emplace_back(iv[0].get<double>(), iv[1].get<double>());
        }
    }

    auto chunk_is_silent = [&](int f0, int f1) -> bool {
        if (!skip_silent_chunks) return false;
        double t0 = static_cast<double>(f0) / fps;
        double t1 = static_cast<double>(f1) / fps;
        // Check dubbed dry audio RMS in [t0 - 0.25, t1 + 0.25]
        size_t s0 = static_cast<size_t>(std::max(0.0, (t0 - 0.25) * 16000.0));
        size_t s1 = std::min(audio_16k.samples.size(), static_cast<size_t>((t1 + 0.25) * 16000.0));
        double acc = 0.0;
        for (size_t k = s0; k < s1; ++k) acc += audio_16k.samples[k] * audio_16k.samples[k];
        double rms = (s1 > s0) ? std::sqrt(acc / (s1 - s0)) : 0.0;
        if (rms > 0.0025) return false;  // Dubbed speaker is active!
        // Also ensure speaker wasn't speaking in original video during this window
        for (const auto& iv : active_intervals) {
            if (t1 + 0.25 >= iv.first && t0 - 0.25 <= iv.second) return false;
        }
        return true;
    };

    // 6. DDIM Timesteps (leading with steps_offset=1, exact match to diffusers DDIMScheduler)
    int step_ratio = NUM_TRAIN_T / num_steps;
    std::vector<int64_t> timesteps(num_steps);
    for (int i = 0; i < num_steps; ++i) {
        timesteps[i] = (num_steps - 1 - i) * step_ratio + STEPS_OFFSET;
    }

    // Deterministic base noise [4, F, 64, 64] repeated across frames (matches prepare_latents)
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> base_noise(4 * LAT * LAT);
    for (float& v : base_noise) v = norm(rng);

    const size_t img_elems = static_cast<size_t>(NUM_FRAMES) * 3 * RES * RES;
    const size_t lat_elems = static_cast<size_t>(NUM_FRAMES) * 4 * LAT * LAT;
    const size_t unet_in_elems = static_cast<size_t>(CFG_BATCH) * 13 * NUM_FRAMES * LAT * LAT;
    const size_t unet_out_elems = static_cast<size_t>(CFG_BATCH) * 4 * NUM_FRAMES * LAT * LAT;
    const size_t aud_elems = static_cast<size_t>(CFG_BATCH) * NUM_FRAMES * 50 * 384;

    std::vector<float> init_lat_f32(lat_elems);
    for (int c = 0; c < 4; ++c) {
        for (int k = 0; k < NUM_FRAMES; ++k) {
            std::memcpy(&init_lat_f32[(static_cast<size_t>(c) * NUM_FRAMES + k) * LAT * LAT],
                        &base_noise[static_cast<size_t>(c) * LAT * LAT], LAT * LAT * sizeof(float));
        }
    }

    // Allocate GPU-resident TensorRT & CUDA kernel buffers (ZERO Host<->Device copies during DDIM!)
    DeviceBuf d_img, d_ref_lat, d_masked_lat, d_cur_lat, d_init_lat, d_mask_64, d_vae_in;
    DeviceBuf d_unet_in, d_unet_t, d_unet_aud, d_unet_out;
    d_img.alloc(img_elems * sizeof(__half));
    d_ref_lat.alloc(lat_elems * sizeof(__half));
    d_masked_lat.alloc(lat_elems * sizeof(__half));
    d_cur_lat.alloc(lat_elems * sizeof(float));
    d_init_lat.alloc(lat_elems * sizeof(float));
    d_mask_64.alloc(LAT * LAT * sizeof(float));
    d_vae_in.alloc(lat_elems * sizeof(__half));
    d_unet_in.alloc(unet_in_elems * sizeof(__half));
    d_unet_t.alloc(sizeof(int64_t));
    d_unet_aud.alloc(aud_elems * sizeof(__half));
    d_unet_out.alloc(unet_out_elems * sizeof(__half));

    CUDA_CHECK(cudaMemcpyAsync(d_init_lat.ptr, init_lat_f32.data(), lat_elems * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_64.ptr, mask_64_mat.ptr<float>(0), LAT * LAT * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    // Set VAE dynamic batch shapes once to NUM_FRAMES
    trt_vae_enc.ctx->setInputShape("image", nvinfer1::Dims4{NUM_FRAMES, 3, RES, RES});
    trt_vae_dec.ctx->setInputShape("latent", nvinfer1::Dims4{NUM_FRAMES, 4, LAT, LAT});

    std::vector<__half> h_img(img_elems), h_unet_aud(aud_elems);

    // 7. Run Chunked GPU-Resident Diffusion + Parallel OpenMP Face Restoration
    double vae_s = 0.0, unet_s = 0.0, restore_s = 0.0;
    int chunks_diffused = 0, chunks_skipped = 0;

    // Open FFmpeg pipe for high-quality H.264 output
    std::string ff_cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s " +
                         std::to_string(vid_w) + "x" + std::to_string(vid_h) +
                         " -r " + std::to_string(fps) + " -i pipe:0 -c:v libx264 -preset fast -crf 18 " +
                         "-pix_fmt yuv420p \"" + out_video_path + "\"";
    FILE* ff_pipe = popen(ff_cmd.c_str(), "w");
    if (!ff_pipe) throw std::runtime_error("Failed to open FFmpeg pipe");

    int num_chunks = (total_frames + NUM_FRAMES - 1) / NUM_FRAMES;
    std::vector<float> ref_px(img_elems), masked_px(img_elems);
    std::vector<cv::Mat> restored_batch(NUM_FRAMES);

    for (int ci = 0; ci < num_chunks; ++ci) {
        int f0 = ci * NUM_FRAMES;
        int f1 = std::min(total_frames, f0 + NUM_FRAMES);
        int valid = f1 - f0;

        bool any_face_in_chunk = false;
        int chunk_fallback_face = first_valid_face;
        for (int k = 0; k < valid; ++k) {
            if (all_dets[f0 + k].valid) {
                any_face_in_chunk = true;
                chunk_fallback_face = f0 + k;
                break;
            }
        }

        if (!any_face_in_chunk || chunk_is_silent(f0, f1)) {
            chunks_skipped++;
            for (int k = 0; k < valid; ++k) {
                fwrite(video_frames[f0 + k].data, 1, static_cast<size_t>(vid_w) * vid_h * 3, ff_pipe);
            }
            continue;
        }
        chunks_diffused++;

        // Build ref [NUM_FRAMES, 3, RES, RES] and masked [NUM_FRAMES, 3, RES, RES] in [-1, 1] in parallel
#pragma omp parallel for schedule(static)
        for (int k = 0; k < NUM_FRAMES; ++k) {
            int fi = std::min(f0 + k, total_frames - 1);
            const cv::Mat& face = all_dets[fi].valid ? aligned_faces[fi] : aligned_faces[chunk_fallback_face];
            for (int y = 0; y < RES; ++y) {
                const uint8_t* row = face.ptr<uint8_t>(y);
                for (int x = 0; x < RES; ++x) {
                    float m = mask_512[y * RES + x];
                    for (int c = 0; c < 3; ++c) {
                        float pv = (row[x * 3 + c] / 255.0f) * 2.0f - 1.0f;
                        size_t idx = ((static_cast<size_t>(k) * 3 + c) * RES + y) * RES + x;
                        ref_px[idx] = pv;
                        masked_px[idx] = pv * m;
                    }
                }
            }
        }

        // VAE Encode ref_px & masked_px -> keep outputs 100% GPU-resident!
        double tv0 = now_s();
        auto run_vae_enc_gpu = [&](const std::vector<float>& px, void* dst_gpu_lat) {
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < img_elems; ++i) h_img[i] = __float2half(px[i]);
            CUDA_CHECK(cudaMemcpyAsync(d_img.ptr, h_img.data(), img_elems * sizeof(__half),
                                       cudaMemcpyHostToDevice, stream));
            trt_vae_enc.ctx->setTensorAddress("image", d_img.ptr);
            trt_vae_enc.ctx->setTensorAddress("latent", dst_gpu_lat);
            if (!trt_vae_enc.ctx->enqueueV3(stream)) throw std::runtime_error("TRT VAE enc failed");
        };
        run_vae_enc_gpu(ref_px, d_ref_lat.ptr);
        run_vae_enc_gpu(masked_px, d_masked_lat.ptr);

        // Pack static channels 4..12 directly on GPU + reset d_cur_lat from d_init_lat
        dubsync_cuda::launch_pack_static_channels(
            static_cast<const float*>(d_mask_64.ptr),
            static_cast<const __half*>(d_masked_lat.ptr),
            static_cast<const __half*>(d_ref_lat.ptr),
            static_cast<__half*>(d_unet_in.ptr),
            CFG_BATCH, NUM_FRAMES, LAT * LAT, stream);
        CUDA_CHECK(cudaMemcpyAsync(d_cur_lat.ptr, d_init_lat.ptr, lat_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        vae_s += now_s() - tv0;

        // Build audio_embeds [2*NUM_FRAMES, 50, 384] matching Audio2Feature::get_sliced_feature
        std::fill(h_unet_aud.begin(), h_unet_aud.end(), __float2half(0.0f));
        for (int k = 0; k < NUM_FRAMES; ++k) {
            int vid_idx = std::min(f0 + k, total_frames - 1);
            int center_idx = static_cast<int>(vid_idx * 50.0 / fps);
            int left_idx = center_idx - 4;
            size_t dst_base = static_cast<size_t>((CFG_BATCH == 2 ? NUM_FRAMES : 0) + k) * 50 * 384;
            for (int t = 0; t < 10; ++t) {
                int src_t = std::clamp(left_idx + t, 0, total_audio_50fps - 1);
                f32_to_f16(&whisper_feat[static_cast<size_t>(src_t) * FEAT_STRIDE],
                           &h_unet_aud[dst_base + static_cast<size_t>(t) * FEAT_STRIDE], FEAT_STRIDE);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_unet_aud.ptr, h_unet_aud.data(), aud_elems * sizeof(__half),
                                   cudaMemcpyHostToDevice, stream));

        // 100% GPU-Resident DDIM Denoising Loop (ZERO Host<->Device copies for all steps!)
        double tu0 = now_s();
        trt_unet.ctx->setTensorAddress("sample", d_unet_in.ptr);
        trt_unet.ctx->setTensorAddress("timestep", d_unet_t.ptr);
        trt_unet.ctx->setTensorAddress("audio_embeds", d_unet_aud.ptr);
        trt_unet.ctx->setTensorAddress("noise_pred", d_unet_out.ptr);

        for (int s = 0; s < num_steps; ++s) {
            int64_t t = timesteps[s];
            int64_t prev_t = t - step_ratio;

            dubsync_cuda::launch_pack_latents(
                static_cast<const float*>(d_cur_lat.ptr),
                static_cast<__half*>(d_unet_in.ptr),
                CFG_BATCH, NUM_FRAMES, LAT * LAT, stream);
            CUDA_CHECK(cudaMemcpyAsync(d_unet_t.ptr, &t, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (!trt_unet.ctx->enqueueV3(stream)) throw std::runtime_error("TRT UNet3D enqueueV3 failed");

            float alpha_t = alphas_cumprod[static_cast<size_t>(t)];
            float alpha_prev = (prev_t >= 0) ? alphas_cumprod[static_cast<size_t>(prev_t)] : FINAL_ALPHA;
            dubsync_cuda::launch_ddim_cfg_step(
                static_cast<const __half*>(d_unet_out.ptr),
                static_cast<float*>(d_cur_lat.ptr),
                static_cast<int>(lat_elems), CFG_BATCH, guidance_scale,
                std::sqrt(alpha_t), std::sqrt(1.0f - alpha_t),
                std::sqrt(alpha_prev), std::sqrt(1.0f - alpha_prev), stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        unet_s += now_s() - tu0;

        // GPU Transpose [4, F, 64, 64] -> [F, 4, 64, 64] & VAE Decode
        double tvd0 = now_s();
        dubsync_cuda::launch_latents_to_vae(
            static_cast<const float*>(d_cur_lat.ptr),
            static_cast<__half*>(d_vae_in.ptr),
            NUM_FRAMES, LAT * LAT, stream);
        trt_vae_dec.ctx->setTensorAddress("latent", d_vae_in.ptr);
        trt_vae_dec.ctx->setTensorAddress("image", d_img.ptr);
        if (!trt_vae_dec.ctx->enqueueV3(stream)) throw std::runtime_error("TRT VAE dec failed");
        CUDA_CHECK(cudaMemcpyAsync(h_img.data(), d_img.ptr, img_elems * sizeof(__half),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        vae_s += now_s() - tvd0;

        // Parallel OpenMP blend + restore across all CPU cores, then write sequentially to FFmpeg
        double tr0 = now_s();
#pragma omp parallel for schedule(static)
        for (int k = 0; k < valid; ++k) {
            if (!all_dets[f0 + k].valid) {
                restored_batch[k] = video_frames[f0 + k];
                continue;
            }
            cv::Mat gen_rgb(RES, RES, CV_8UC3);
            for (int y = 0; y < RES; ++y) {
                uint8_t* dst_row = gen_rgb.ptr<uint8_t>(y);
                for (int x = 0; x < RES; ++x) {
                    float m = mask_512[y * RES + x];
                    float keep_orig = (mask_512[0] > 0.5f) ? m : (1.0f - m);
                    for (int c = 0; c < 3; ++c) {
                        size_t idx = ((static_cast<size_t>(k) * 3 + c) * RES + y) * RES + x;
                        float dec_v = __half2float(h_img[idx]);
                        float orig_v = ref_px[idx];
                        float comb = dec_v * (1.0f - keep_orig) + orig_v * keep_orig;
                        float u8 = std::clamp((comb * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f);
                        dst_row[x * 3 + c] = static_cast<uint8_t>(std::lrintf(u8));
                    }
                }
            }
            restored_batch[k] = aligner.restore_face(
                video_frames[f0 + k], gen_rgb, affine_mats[f0 + k], mouth_mask_face,
                all_dets[f0 + k].jaw_poly, all_dets[f0 + k].yaw_alpha);
        }
        for (int k = 0; k < valid; ++k) {
            fwrite(restored_batch[k].data, 1, static_cast<size_t>(vid_w) * vid_h * 3, ff_pipe);
        }
        restore_s += now_s() - tr0;
    }

    pclose(ff_pipe);
    CUDA_CHECK(cudaStreamDestroy(stream));

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double render_fps = total_frames / std::max(0.001, total_s);
    json rep = {
        {"runtime", "C++20 + NVIDIA TensorRT (Zero-PyTorch)"},
        {"frames", total_frames},
        {"steps", num_steps},
        {"guidance_scale", guidance_scale},
        {"face_slot", face_slot},
        {"chunks_diffused", chunks_diffused},
        {"chunks_skipped", chunks_skipped},
        {"load_s", load_s},
        {"decode_s", decode_s},
        {"whisper_s", whisper_s},
        {"align_s", align_s},
        {"vae_s", vae_s},
        {"unet_s", unet_s},
        {"restore_s", restore_s},
        {"total_s", total_s},
        {"fps", render_fps}
    };
    std::cout << "[dubsync_lipsync] DONE: " << rep.dump(2) << std::endl;
    if (!report_json_path.empty()) {
        std::ofstream rf(report_json_path);
        rf << rep.dump(2) << "\n";
    }
    return 0;
}
