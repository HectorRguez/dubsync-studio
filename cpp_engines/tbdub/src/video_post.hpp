#pragma once

// DubSync Studio v3 — OpenMP-Parallelized Video Post-Processing for TBDub V1.1
//
// Exact C++20 port of TaoLiveAIGC/TBDub `video_utils.py` + DubSync Studio active-span compositing:
//   - Ping-pong sequence index builder
//   - Exact D65 CIE sRGB <-> XYZ <-> LAB color matching (`color_correction_lab`, parallelized via OpenMP)
//   - Double box-blur border feathering (`apply_inner_edge_mask` margin=16 blur=33, `paste_video_back` margin=8 blur=17)
//   - 6-frame cosine active-span crossfade preserving 100% original pixels outside active speaking spans

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "face_tracker.hpp"

namespace dubsync {

inline std::vector<int> make_pingpong_indices(int n, int target_length) {
    std::vector<int> out;
    out.reserve(target_length);
    if (n <= 1) {
        out.assign(target_length, 0);
        return out;
    }
    if (target_length <= n) {
        for (int i = 0; i < target_length; ++i) out.push_back(i);
        return out;
    }
    int period = 2 * (n - 1);
    for (int i = 0; i < target_length; ++i) {
        int rem = i % period;
        out.push_back(rem < n ? rem : (period - rem));
    }
    return out;
}

namespace detail {

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline float lab_f(float t) {
    constexpr float eps = 216.0f / 24389.0f;
    constexpr float k = 24389.0f / 27.0f;
    return (t > eps) ? std::cbrt(t) : ((k * t + 16.0f) / 116.0f);
}

inline float lab_finv(float t) {
    constexpr float delta = 6.0f / 29.0f;
    return (t > delta) ? (t * t * t) : (3.0f * delta * delta * (t - 4.0f / 29.0f));
}

inline void rgb_u8_to_lab_f32(const cv::Mat& rgb_u8, std::vector<float>& lab_out) {
    const int n = rgb_u8.rows * rgb_u8.cols;
    lab_out.resize(static_cast<size_t>(n) * 3);
    const uint8_t* p = rgb_u8.data;
    for (int i = 0; i < n; ++i) {
        float r = srgb_to_linear(p[i * 3 + 0] / 255.0f);
        float g = srgb_to_linear(p[i * 3 + 1] / 255.0f);
        float b = srgb_to_linear(p[i * 3 + 2] / 255.0f);
        // D65 sRGB -> XYZ
        float x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
        float y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f;
        float z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;
        float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
        lab_out[i * 3 + 0] = 116.0f * fy - 16.0f;
        lab_out[i * 3 + 1] = 500.0f * (fx - fy);
        lab_out[i * 3 + 2] = 200.0f * (fy - fz);
    }
}

inline void lab_f32_to_rgb_u8(const std::vector<float>& lab, int rows, int cols, cv::Mat& rgb_u8) {
    rgb_u8.create(rows, cols, CV_8UC3);
    const int n = rows * cols;
    uint8_t* p = rgb_u8.data;
    for (int i = 0; i < n; ++i) {
        float L = lab[i * 3 + 0];
        float a = lab[i * 3 + 1];
        float b = lab[i * 3 + 2];
        float fy = (L + 16.0f) / 116.0f;
        float fx = fy + a / 500.0f;
        float fz = fy - b / 200.0f;
        float x = 0.95047f * lab_finv(fx);
        float y = 1.00000f * lab_finv(fy);
        float z = 1.08883f * lab_finv(fz);
        float r =  3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
        float g = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
        float bl = 0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
        p[i * 3 + 0] = static_cast<uint8_t>(std::clamp(std::lrintf(linear_to_srgb(r) * 255.0f), 0L, 255L));
        p[i * 3 + 1] = static_cast<uint8_t>(std::clamp(std::lrintf(linear_to_srgb(g) * 255.0f), 0L, 255L));
        p[i * 3 + 2] = static_cast<uint8_t>(std::clamp(std::lrintf(linear_to_srgb(bl) * 255.0f), 0L, 255L));
    }
}

}  // namespace detail

// Exact parallelized LAB color matching for a vector of 512x512 RGB frames
inline void color_correction_lab_inplace(std::vector<cv::Mat>& gen_frames,
                                         const std::vector<cv::Mat>& ref_frames) {
    const int n = static_cast<int>(std::min(gen_frames.size(), ref_frames.size()));
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        std::vector<float> gen_lab, ref_lab;
        detail::rgb_u8_to_lab_f32(gen_frames[i], gen_lab);
        detail::rgb_u8_to_lab_f32(ref_frames[i], ref_lab);
        const int pix = gen_frames[i].rows * gen_frames[i].cols;
        for (int ch = 0; ch < 3; ++ch) {
            double mg = 0.0, mr = 0.0;
            for (int p = 0; p < pix; ++p) {
                mg += gen_lab[p * 3 + ch];
                mr += ref_lab[p * 3 + ch];
            }
            mg /= pix;
            mr /= pix;
            double vg = 0.0, vr = 0.0;
            for (int p = 0; p < pix; ++p) {
                double dg = gen_lab[p * 3 + ch] - mg;
                double dr = ref_lab[p * 3 + ch] - mr;
                vg += dg * dg;
                vr += dr * dr;
            }
            double sg = std::sqrt(vg / pix);
            double sr = std::sqrt(vr / pix);
            if (sg < 1e-8) {
                for (int p = 0; p < pix; ++p) gen_lab[p * 3 + ch] = static_cast<float>(mr);
            } else {
                double scale = sr / sg;
                for (int p = 0; p < pix; ++p) {
                    gen_lab[p * 3 + ch] = static_cast<float>((gen_lab[p * 3 + ch] - mg) * scale + mr);
                }
            }
        }
        detail::lab_f32_to_rgb_u8(gen_lab, gen_frames[i].rows, gen_frames[i].cols, gen_frames[i]);
    }
}

inline int normalize_blend_edge(int edge, int height, int width) {
    int max_edge = std::max(1, std::min(height, width) / 2 - 1);
    edge = std::clamp(edge, 1, max_edge);
    if (edge % 2 == 0) edge = (edge < max_edge) ? (edge + 1) : (edge - 1);
    return std::max(1, edge);
}

inline cv::Mat build_blurred_border_mask(int height, int width,
                                         int edge_up, int edge_down,
                                         int edge_left, int edge_right,
                                         int blur_kernel_size) {
    int k = normalize_blend_edge(blur_kernel_size, height, width);
    cv::Mat mask(height, width, CV_32FC1, cv::Scalar(1.0f));
    int y0 = std::clamp(edge_up, 0, height);
    int y1 = std::clamp(height - edge_down, y0, height);
    int x0 = std::clamp(edge_left, 0, width);
    int x1 = std::clamp(width - edge_right, x0, width);
    if (y1 > y0 && x1 > x0) {
        mask(cv::Rect(x0, y0, x1 - x0, y1 - y0)).setTo(cv::Scalar(0.0f));
    }
    cv::blur(mask, mask, cv::Size(k, k));
    cv::blur(mask, mask, cv::Size(k, k));
    return mask;
}

inline cv::Mat blend_with_mask_rgb(const cv::Mat& gen_rgb, const cv::Mat& ref_rgb, const cv::Mat& mask_f32) {
    cv::Mat out(gen_rgb.rows, gen_rgb.cols, CV_8UC3);
    const int n = gen_rgb.rows * gen_rgb.cols;
    const uint8_t* g = gen_rgb.data;
    const uint8_t* r = ref_rgb.data;
    const float* m = reinterpret_cast<const float*>(mask_f32.data);
    uint8_t* o = out.data;
    for (int i = 0; i < n; ++i) {
        float w = m[i];
        float iw = 1.0f - w;
        for (int c = 0; c < 3; ++c) {
            float v = g[i * 3 + c] * iw + r[i * 3 + c] * w;
            o[i * 3 + c] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }
    return out;
}

inline void blend_crop_with_ref_inplace(std::vector<cv::Mat>& gen_frames,
                                        const std::vector<cv::Mat>& ref_frames,
                                        int replace_border_latents_width = 1) {
    if (gen_frames.empty()) return;
    const int margin = replace_border_latents_width * 16;
    const int h = gen_frames[0].rows;
    const int w = gen_frames[0].cols;
    cv::Mat mask = build_blurred_border_mask(h, w, margin, margin, margin, margin, 33);
    const int n = static_cast<int>(std::min(gen_frames.size(), ref_frames.size()));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        gen_frames[i] = blend_with_mask_rgb(gen_frames[i], ref_frames[i], mask);
    }
}

// Paste dubbed 512x512 face crops back into comp_frames[f0..f1) with 6-frame cosine active-span crossfade
inline void composite_span_into_video(const std::vector<cv::Mat>& blended_crops,
                                      std::vector<cv::Mat>& comp_frames,
                                      const std::vector<FaceBBox>& full_bboxes,
                                      int f0,
                                      int f1,
                                      int fade_n = 6) {
    const int total_frames = static_cast<int>(comp_frames.size());
    const int span_len = std::min(f1 - f0, static_cast<int>(blended_crops.size()));
    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < span_len; ++k) {
        const int frame_idx = f0 + k;
        const FaceBBox& b = full_bboxes[frame_idx];
        const int bw = b.x2 - b.x1;
        const int bh = b.y2 - b.y1;
        cv::Mat resized;
        cv::resize(blended_crops[k], resized, cv::Size(bw, bh), 0, 0, cv::INTER_LINEAR);

        cv::Mat& canvas = comp_frames[frame_idx];
        cv::Mat orig_roi = canvas(cv::Rect(b.x1, b.y1, bw, bh)).clone();

        int em = std::clamp(8, 0, std::min(bh, bw) / 2 - 1);
        int eu = (b.y1 == 0) ? 0 : em;
        int ed = (b.y2 >= canvas.rows) ? 0 : em;
        int el = (b.x1 == 0) ? 0 : em;
        int er = (b.x2 >= canvas.cols) ? 0 : em;
        cv::Mat edge_mask = build_blurred_border_mask(bh, bw, eu, ed, el, er, 17);
        cv::Mat pasted_roi = blend_with_mask_rgb(resized, orig_roi, edge_mask);

        float alpha = 1.0f;
        if (f0 > 0 && k < fade_n) {
            alpha = std::min(alpha, 0.5f * (1.0f - std::cos(static_cast<float>(M_PI) * (k + 1) / (fade_n + 1))));
        }
        if (f1 < total_frames && (span_len - 1 - k) < fade_n) {
            int d_end = span_len - 1 - k;
            alpha = std::min(alpha, 0.5f * (1.0f - std::cos(static_cast<float>(M_PI) * (d_end + 1) / (fade_n + 1))));
        }

        if (alpha < 0.999f) {
            cv::Mat mixed;
            cv::addWeighted(orig_roi, 1.0 - alpha, pasted_roi, alpha, 0.0, mixed);
            mixed.copyTo(canvas(cv::Rect(b.x1, b.y1, bw, bh)));
        } else {
            pasted_roi.copyTo(canvas(cv::Rect(b.x1, b.y1, bw, bh)));
        }
    }
}

}  // namespace dubsync
