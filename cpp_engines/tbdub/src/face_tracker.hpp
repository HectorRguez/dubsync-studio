#pragma once

// DubSync Studio v3 — Pure C++20 Face Detection + 478-pt Landmark Tracker + TBDub BBox Smoother
//
// Zero MediaPipe Python runtime:
//   - Face detection: MIT OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, `cv::FaceDetectorYN`)
//   - 478-pt landmarks: Apache-2.0 MediaPipe FaceLandmarker (`face_landmarker_478.onnx`, ONNX Runtime)
//   - Unconstrained linear gap interpolation across turned/occluded listening frames
//   - Exact C++20 port of TBDub `preprocessing.py`:
//       5-pass quadratic Savitzky-Golay (mirror border) + (17, 7) moving average + 1.45x square crop
//       + 3-case adaptive bbox stabilization (`get_fix_bbox`, `get_size_fix_center_smooth_bbox`, `get_smooth_bbox`)

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dubsync {

struct FaceBBox {
    int x1 = 0;
    int y1 = 0;
    int x2 = 1;
    int y2 = 1;
};

struct FloatBBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 1.0f;
    float y2 = 1.0f;
};

inline int normalize_odd_window(int window_length, int size, int minimum = 3) {
    if (size <= 1) return 1;
    window_length = std::min(window_length, size);
    if (window_length % 2 == 0) window_length -= 1;
    window_length = std::max(minimum, window_length);
    if (window_length > size) window_length = (size % 2 == 1) ? size : (size - 1);
    return std::max(1, window_length);
}

// Analytical quadratic (polyorder=2) Savitzky-Golay filter coefficients for odd window size `m = 2h + 1`
// Exact closed form: c_k = (3m^2 - 7 - 20k^2) / (4m(m^2 - 4)) * 4 ... derived via Gram normal equations.
inline std::vector<double> savgol_poly2_coeffs(int m) {
    if (m < 3 || m % 2 == 0) return {1.0};
    const int h = m / 2;
    double s0 = static_cast<double>(m);
    double s2 = 0.0, s4 = 0.0;
    for (int k = -h; k <= h; ++k) {
        double d = static_cast<double>(k);
        s2 += d * d;
        s4 += d * d * d * d;
    }
    double det = s0 * s4 - s2 * s2;
    std::vector<double> coeffs(m, 0.0);
    for (int k = -h; k <= h; ++k) {
        double d = static_cast<double>(k);
        coeffs[k + h] = (s4 - s2 * d * d) / det;
    }
    return coeffs;
}

inline int reflect_mirror_idx(int idx, int n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

// mode: "mirror" (scipy savgol_filter mode='mirror') or "edge" (np.pad mode='edge')
inline std::vector<float> savgol_filter_1d(const std::vector<float>& x,
                                           int window_length,
                                           bool edge_pad = false) {
    const int n = static_cast<int>(x.size());
    window_length = normalize_odd_window(window_length, n, 3);
    if (n <= 2 || window_length < 3) return x;
    auto coeffs = savgol_poly2_coeffs(window_length);
    const int h = window_length / 2;
    std::vector<float> out(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -h; k <= h; ++k) {
            int idx = i + k;
            if (edge_pad) {
                idx = std::clamp(idx, 0, n - 1);
            } else {
                idx = reflect_mirror_idx(idx, n);
            }
            acc += coeffs[k + h] * static_cast<double>(x[idx]);
        }
        out[i] = static_cast<float>(acc);
    }
    return out;
}

inline std::vector<FloatBBox> window_smooth_bboxes(const std::vector<FloatBBox>& in, int win) {
    const int n = static_cast<int>(in.size());
    if (n <= 1 || win <= 1) return in;
    std::vector<FloatBBox> out(n);
    const int half = win / 2;
    for (int i = 0; i < n; ++i) {
        int s = std::max(0, i - half);
        int e = std::min(n, i + half + 1);
        float c = static_cast<float>(e - s);
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        for (int j = s; j < e; ++j) {
            x1 += in[j].x1;
            y1 += in[j].y1;
            x2 += in[j].x2;
            y2 += in[j].y2;
        }
        out[i] = {static_cast<float>(x1 / c), static_cast<float>(y1 / c),
                  static_cast<float>(x2 / c), static_cast<float>(y2 / c)};
    }
    return out;
}

inline std::vector<float> window_smooth_1d(const std::vector<float>& in, int win) {
    const int n = static_cast<int>(in.size());
    if (n <= 1 || win <= 1) return in;
    std::vector<float> out(n);
    const int half = win / 2;
    for (int i = 0; i < n; ++i) {
        int s = std::max(0, i - half);
        int e = std::min(n, i + half + 1);
        double acc = 0.0;
        for (int j = s; j < e; ++j) acc += in[j];
        out[i] = static_cast<float>(acc / static_cast<double>(e - s));
    }
    return out;
}

// Exact C++20 port of TBDub `build_face_bbox_from_landmarks` + `process_bbox`
inline std::pair<std::vector<FaceBBox>, int> build_and_smooth_tbdub_bboxes(
    std::vector<std::vector<std::array<float, 2>>> landmarks_norm,  // [T][P][2] in [0, 1]
    int ori_width,
    int ori_height) {
    const int T = static_cast<int>(landmarks_norm.size());
    if (T == 0 || landmarks_norm[0].empty()) {
        throw std::runtime_error("Empty landmarks passed to build_and_smooth_tbdub_bboxes");
    }
    const int P = static_cast<int>(landmarks_norm[0].size());

    // 5-pass Savitzky-Golay smoothing on normalized landmark trajectories
    const int base_win = normalize_odd_window(15, T, 5);
    std::vector<float> xs(T), ys(T);
    for (int pass = 0; pass < 5; ++pass) {
        int wl = normalize_odd_window(base_win + pass * 4, T, 5);
        if (wl <= 2) continue;
        for (int p = 0; p < P; ++p) {
            for (int t = 0; t < T; ++t) {
                xs[t] = landmarks_norm[t][p][0];
                ys[t] = landmarks_norm[t][p][1];
            }
            auto sx = savgol_filter_1d(xs, wl, false);
            auto sy = savgol_filter_1d(ys, wl, false);
            for (int t = 0; t < T; ++t) {
                landmarks_norm[t][p][0] = sx[t];
                landmarks_norm[t][p][1] = sy[t];
            }
        }
    }

    // Two moving-average passes (17, 7)
    for (int ws : {17, 7}) {
        int w = std::min(ws, T);
        if (w <= 1) continue;
        auto next_lmk = landmarks_norm;
        int half = w / 2;
        for (int t = 0; t < T; ++t) {
            int s = std::max(0, t - half);
            int e = std::min(T, t + half + 1);
            float inv = 1.0f / static_cast<float>(e - s);
            for (int p = 0; p < P; ++p) {
                float ax = 0.0f, ay = 0.0f;
                for (int j = s; j < e; ++j) {
                    ax += landmarks_norm[j][p][0];
                    ay += landmarks_norm[j][p][1];
                }
                next_lmk[t][p][0] = ax * inv;
                next_lmk[t][p][1] = ay * inv;
            }
        }
        landmarks_norm = std::move(next_lmk);
    }

    // Build 1.45x square bounding boxes clamped to [0, ori_width] x [0, ori_height]
    const float fw = static_cast<float>(ori_width);
    const float fh = static_cast<float>(ori_height);
    std::vector<FloatBBox> bboxes(T);
    for (int t = 0; t < T; ++t) {
        float x1 = fw, y1 = fh, x2 = 0.0f, y2 = 0.0f;
        for (int p = 0; p < P; ++p) {
            float px = std::clamp(landmarks_norm[t][p][0], 0.0f, 1.0f) * fw;
            float py = std::clamp(landmarks_norm[t][p][1], 0.0f, 1.0f) * fh;
            x1 = std::min(x1, px);
            y1 = std::min(y1, py);
            x2 = std::max(x2, px);
            y2 = std::max(y2, py);
        }
        float cx = 0.5f * (x1 + x2);
        float cy = 0.5f * (y1 + y2);
        float max_side = std::max(x2 - x1, y2 - y1) * 1.45f;
        float nx1 = cx - 0.5f * max_side;
        float ny1 = cy - 0.5f * max_side;
        float nx2 = cx + 0.5f * max_side;
        float ny2 = cy + 0.5f * max_side;
        if (nx1 < 0.0f) { nx1 = 0.0f; nx2 = std::min(max_side, fw); }
        if (nx2 > fw) { nx2 = fw; nx1 = std::max(0.0f, fw - max_side); }
        if (ny1 < 0.0f) { ny1 = 0.0f; ny2 = std::min(max_side, fh); }
        if (ny2 > fh) { ny2 = fh; ny1 = std::max(0.0f, fh - max_side); }
        if (fw < max_side || fh < max_side) {
            float md = std::min(fw, fh);
            nx1 = std::clamp(cx - 0.5f * md, 0.0f, fw - md);
            ny1 = std::clamp(cy - 0.5f * md, 0.0f, fh - md);
            nx2 = nx1 + md;
            ny2 = ny1 + md;
        }
        bboxes[t] = {nx1, ny1, nx2, ny2};
    }

    if (T > 1) {
        bboxes = window_smooth_bboxes(bboxes, std::min(7, T));
        for (auto& b : bboxes) {
            float w = b.x2 - b.x1, h = b.y2 - b.y1;
            if (std::abs(w - h) > 1e-4f) {
                float side = std::max(w, h);
                float cx = 0.5f * (b.x1 + b.x2), cy = 0.5f * (b.y1 + b.y2);
                b = {cx - 0.5f * side, cy - 0.5f * side, cx + 0.5f * side, cy + 0.5f * side};
            }
        }
    }

    // judge_case_flag
    float min_x1 = bboxes[0].x1, min_y1 = bboxes[0].y1, max_x2 = bboxes[0].x2, max_y2 = bboxes[0].y2;
    for (const auto& b : bboxes) {
        min_x1 = std::min(min_x1, b.x1);
        min_y1 = std::min(min_y1, b.y1);
        max_x2 = std::max(max_x2, b.x2);
        max_y2 = std::max(max_y2, b.y2);
    }
    float tol_x = (max_x2 - min_x1) * 0.16f;
    float tol_y = (max_y2 - min_y1) * 0.16f;
    bool case1 = true;
    for (const auto& b : bboxes) {
        if (std::abs(b.x1 - min_x1) > tol_x || std::abs(max_x2 - b.x2) > tol_x ||
            std::abs(b.y1 - min_y1) > tol_y || std::abs(max_y2 - b.y2) > tol_y) {
            case1 = false;
            break;
        }
    }
    int case_flag = 3;
    if (case1) {
        case_flag = 1;
    } else {
        double mean_side = 0.0;
        for (const auto& b : bboxes) mean_side += (b.x2 - b.x1);
        mean_side /= T;
        bool case2 = true;
        for (const auto& b : bboxes) {
            float s = b.x2 - b.x1;
            if (s < mean_side * 0.9 || s > mean_side * 1.1) { case2 = false; break; }
        }
        case_flag = case2 ? 2 : 3;
    }

    if (case_flag == 1) {
        bboxes = window_smooth_bboxes(bboxes, 5);
        float gx1 = bboxes[0].x1, gy1 = bboxes[0].y1, gx2 = bboxes[0].x2, gy2 = bboxes[0].y2;
        for (const auto& b : bboxes) {
            gx1 = std::min(gx1, b.x1); gy1 = std::min(gy1, b.y1);
            gx2 = std::max(gx2, b.x2); gy2 = std::max(gy2, b.y2);
        }
        float side = std::min({std::max(gx2 - gx1, gy2 - gy1), fw, fh});
        float cx = 0.5f * (gx1 + gx2), cy = 0.5f * (gy1 + gy2);
        float x1 = std::clamp(cx - 0.5f * side, 0.0f, fw - side);
        float y1 = std::clamp(cy - 0.5f * side, 0.0f, fh - side);
        std::fill(bboxes.begin(), bboxes.end(), FloatBBox{x1, y1, x1 + side, y1 + side});
    } else if (case_flag == 2) {
        bboxes = window_smooth_bboxes(bboxes, 5);
        std::vector<float> cx(T), cy(T);
        float max_side = 0.0f;
        for (int t = 0; t < T; ++t) {
            cx[t] = 0.5f * (bboxes[t].x1 + bboxes[t].x2);
            cy[t] = 0.5f * (bboxes[t].y1 + bboxes[t].y2);
            max_side = std::max(max_side, bboxes[t].x2 - bboxes[t].x1);
        }
        max_side = std::min({max_side, fw, fh});
        cx = window_smooth_1d(cx, 15); cy = window_smooth_1d(cy, 15);
        cx = savgol_filter_1d(cx, 25, true); cy = savgol_filter_1d(cy, 25, true);
        cx = window_smooth_1d(cx, 11); cy = window_smooth_1d(cy, 11);
        cx = window_smooth_1d(cx, 7);  cy = window_smooth_1d(cy, 7);
        cx = window_smooth_1d(cx, 3);  cy = window_smooth_1d(cy, 3);
        for (int t = 0; t < T; ++t) {
            float x1 = std::clamp(cx[t] - 0.5f * max_side, 0.0f, fw - max_side);
            float y1 = std::clamp(cy[t] - 0.5f * max_side, 0.0f, fh - max_side);
            bboxes[t] = {x1, y1, x1 + max_side, y1 + max_side};
        }
    } else {
        bboxes = window_smooth_bboxes(bboxes, 5);
        bboxes = window_smooth_bboxes(bboxes, 11);
        std::vector<float> bx1(T), by1(T), bx2(T), by2(T);
        for (int t = 0; t < T; ++t) {
            bx1[t] = bboxes[t].x1; by1[t] = bboxes[t].y1;
            bx2[t] = bboxes[t].x2; by2[t] = bboxes[t].y2;
        }
        bx1 = savgol_filter_1d(bx1, 25, true); by1 = savgol_filter_1d(by1, 25, true);
        bx2 = savgol_filter_1d(bx2, 25, true); by2 = savgol_filter_1d(by2, 25, true);
        for (int t = 0; t < T; ++t) bboxes[t] = {bx1[t], by1[t], bx2[t], by2[t]};
        bboxes = window_smooth_bboxes(bboxes, 7);
        bboxes = window_smooth_bboxes(bboxes, 3);

        std::vector<float> sides(T);
        for (int t = 0; t < T; ++t) sides[t] = std::min(bboxes[t].x2 - bboxes[t].x1, bboxes[t].y2 - bboxes[t].y1);
        sides = window_smooth_1d(sides, 11);
        sides = savgol_filter_1d(sides, 25, true);
        sides = window_smooth_1d(sides, 7);
        for (int t = 0; t < T; ++t) {
            float x1 = std::max(0.0f, bboxes[t].x1);
            float y1 = std::max(0.0f, bboxes[t].y1);
            float s  = std::min({sides[t], fh - y1, fw - x1});
            bboxes[t] = {x1, y1, x1 + s, y1 + s};
        }
        bboxes = window_smooth_bboxes(bboxes, 11);
        bboxes = window_smooth_bboxes(bboxes, 7);
        bboxes = window_smooth_bboxes(bboxes, 3);
    }

    std::vector<FaceBBox> out(T);
    for (int t = 0; t < T; ++t) {
        int x1 = std::clamp(static_cast<int>(std::floor(bboxes[t].x1)), 0, ori_width - 1);
        int y1 = std::clamp(static_cast<int>(std::floor(bboxes[t].y1)), 0, ori_height - 1);
        int x2 = std::clamp(static_cast<int>(std::ceil(bboxes[t].x2)), x1 + 1, ori_width);
        int y2 = std::clamp(static_cast<int>(std::ceil(bboxes[t].y2)), y1 + 1, ori_height);
        out[t] = {x1, y1, x2, y2};
    }
    return {out, case_flag};
}

// Track faces in a spatial slot [x_offset, x_offset + slot_width) across all RGB frames.
// Uses MIT OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) + Apache-2.0 478-pt
// FaceLandmarker ONNX directly via ONNX Runtime (zero OpenCV DNN / zero MediaPipe Python!).
inline std::vector<FaceBBox> track_slot_faces_cpp(
    const std::vector<cv::Mat>& frames_rgb,
    int x_offset,
    int slot_width,
    const std::string& yunet_onnx,
    const std::string& landmarker_onnx,
    Ort::Env& ort_env) {
    const int T = static_cast<int>(frames_rgb.size());
    const int H = frames_rgb[0].rows;

    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(4);
    Ort::Session yunet_sess(ort_env, yunet_onnx.c_str(), opts);
    Ort::Session lmk_sess(ort_env, landmarker_onnx.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    // YuNet 2023mar fixed input: "input" [1, 3, 640, 640] BGR float32 in [0, 255]
    constexpr int YN_SIZE = 640;
    const char* yn_in_names[] = {"input"};
    const char* yn_out_names[] = {
        "cls_8", "cls_16", "cls_32",
        "obj_8", "obj_16", "obj_32",
        "bbox_8", "bbox_16", "bbox_32",
    };
    std::array<int64_t, 4> yn_in_dims = {1, 3, YN_SIZE, YN_SIZE};
    std::vector<float> yn_input(static_cast<size_t>(3) * YN_SIZE * YN_SIZE, 0.0f);
    const float yn_scale = static_cast<float>(YN_SIZE) / static_cast<float>(std::max(slot_width, H));
    const int yn_nw = std::clamp(static_cast<int>(std::lround(slot_width * yn_scale)), 1, YN_SIZE);
    const int yn_nh = std::clamp(static_cast<int>(std::lround(H * yn_scale)), 1, YN_SIZE);

    auto in_name_alloc = lmk_sess.GetInputNameAllocated(0, alloc);
    std::string in_name = in_name_alloc.get();
    auto in_shape = lmk_sess.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const bool is_nchw = (in_shape.size() == 4 && in_shape[1] == 3);
    const int in_h = static_cast<int>(is_nchw ? in_shape[2] : in_shape[1]);
    const int in_w = static_cast<int>(is_nchw ? in_shape[3] : in_shape[2]);

    const size_t n_outs = lmk_sess.GetOutputCount();
    std::vector<std::string> out_names_str;
    std::vector<const char*> out_names;
    int lmk_out_idx = 0;
    for (size_t i = 0; i < n_outs; ++i) {
        auto on = lmk_sess.GetOutputNameAllocated(i, alloc);
        out_names_str.push_back(on.get());
        auto oshape = lmk_sess.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        int64_t elems = 1;
        for (auto d : oshape) elems *= (d > 0 ? d : 1);
        if (elems >= 468 * 3) lmk_out_idx = static_cast<int>(i);
    }
    for (const auto& s : out_names_str) out_names.push_back(s.c_str());

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> lmk_input(static_cast<size_t>(3) * in_h * in_w);
    std::array<int64_t, 4> in_dims = is_nchw ? std::array<int64_t, 4>{1, 3, in_h, in_w}
                                             : std::array<int64_t, 4>{1, in_h, in_w, 3};

    constexpr int NUM_LMK = 478;
    std::vector<bool> valid(T, false);
    std::vector<std::vector<std::array<float, 2>>> landmarks(T);

    cv::Mat roi_bgr, yn_resized, crop_rgb;
    const int strides[3] = {8, 16, 32};
    for (int t = 0; t < T; ++t) {
        cv::Mat roi_rgb = frames_rgb[t](cv::Rect(x_offset, 0, slot_width, H));
        cv::cvtColor(roi_rgb, roi_bgr, cv::COLOR_RGB2BGR);
        cv::resize(roi_bgr, yn_resized, cv::Size(yn_nw, yn_nh), 0, 0, cv::INTER_LINEAR);

        // Letterbox into NCHW BGR float32 [1, 3, 640, 640] (zero-padded bottom/right)
        std::fill(yn_input.begin(), yn_input.end(), 0.0f);
        const size_t plane = static_cast<size_t>(YN_SIZE) * YN_SIZE;
        for (int y = 0; y < yn_nh; ++y) {
            const uint8_t* row = yn_resized.ptr<uint8_t>(y);
            size_t row_off = static_cast<size_t>(y) * YN_SIZE;
            for (int x = 0; x < yn_nw; ++x) {
                yn_input[0 * plane + row_off + x] = static_cast<float>(row[x * 3 + 0]);
                yn_input[1 * plane + row_off + x] = static_cast<float>(row[x * 3 + 1]);
                yn_input[2 * plane + row_off + x] = static_cast<float>(row[x * 3 + 2]);
            }
        }

        Ort::Value yn_tensor = Ort::Value::CreateTensor<float>(
            mem_info, yn_input.data(), yn_input.size(), yn_in_dims.data(), yn_in_dims.size());
        auto yn_outs = yunet_sess.Run(
            Ort::RunOptions{nullptr}, yn_in_names, &yn_tensor, 1, yn_out_names, 9);

        float best_score = 0.42f;
        float fx = 0.0f, fy = 0.0f, fw_box = 0.0f, fh_box = 0.0f;
        bool found = false;
        for (int si = 0; si < 3; ++si) {
            const int stride = strides[si];
            const int cols = YN_SIZE / stride;
            const int rows = YN_SIZE / stride;
            const int n_cells = rows * cols;
            const float* cls = yn_outs[si].GetTensorData<float>();
            const float* obj = yn_outs[3 + si].GetTensorData<float>();
            const float* bbox = yn_outs[6 + si].GetTensorData<float>();
            for (int idx = 0; idx < n_cells; ++idx) {
                float c_val = std::clamp(cls[idx], 0.0f, 1.0f);
                float o_val = std::clamp(obj[idx], 0.0f, 1.0f);
                float sc = std::sqrt(c_val * o_val);
                if (sc > best_score) {
                    best_score = sc;
                    int r = idx / cols;
                    int c = idx % cols;
                    float dx = bbox[idx * 4 + 0];
                    float dy = bbox[idx * 4 + 1];
                    float dw = bbox[idx * 4 + 2];
                    float dh = bbox[idx * 4 + 3];
                    float cx = (static_cast<float>(c) + dx) * static_cast<float>(stride) / yn_scale;
                    float cy = (static_cast<float>(r) + dy) * static_cast<float>(stride) / yn_scale;
                    float bw = std::exp(dw) * static_cast<float>(stride) / yn_scale;
                    float bh = std::exp(dh) * static_cast<float>(stride) / yn_scale;
                    fx = cx - 0.5f * bw;
                    fy = cy - 0.5f * bh;
                    fw_box = bw;
                    fh_box = bh;
                    found = true;
                }
            }
        }
        if (!found || fw_box <= 8.0f || fh_box <= 8.0f) continue;

        float side = std::max(fw_box, fh_box) * 1.5f;
        float ox = fx + 0.5f * fw_box - 0.5f * side;
        float oy = fy + 0.5f * fh_box - 0.5f * side;
        cv::Mat M = (cv::Mat_<float>(2, 3) << side / static_cast<float>(in_w), 0.0f, ox,
                                              0.0f, side / static_cast<float>(in_h), oy);
        cv::warpAffine(roi_rgb, crop_rgb, M, cv::Size(in_w, in_h),
                       cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);

        if (is_nchw) {
            for (int y = 0; y < in_h; ++y) {
                const uint8_t* row = crop_rgb.ptr<uint8_t>(y);
                for (int x = 0; x < in_w; ++x) {
                    lmk_input[0 * in_h * in_w + y * in_w + x] = row[x * 3 + 0] / 255.0f;
                    lmk_input[1 * in_h * in_w + y * in_w + x] = row[x * 3 + 1] / 255.0f;
                    lmk_input[2 * in_h * in_w + y * in_w + x] = row[x * 3 + 2] / 255.0f;
                }
            }
        } else {
            for (int i = 0; i < in_h * in_w * 3; ++i) {
                lmk_input[i] = crop_rgb.data[i] / 255.0f;
            }
        }

        const char* in_names_arr[] = {in_name.c_str()};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, lmk_input.data(), lmk_input.size(), in_dims.data(), in_dims.size());
        auto outs = lmk_sess.Run(Ort::RunOptions{nullptr}, in_names_arr, &in_tensor, 1,
                                 out_names.data(), out_names.size());
        const float* pts_raw = outs[lmk_out_idx].GetTensorData<float>();
        const size_t total_vals = outs[lmk_out_idx].GetTensorTypeAndShapeInfo().GetElementCount();
        const int n_pts = std::min(NUM_LMK, static_cast<int>(total_vals / 3));

        // Detect whether coordinates are normalized [0,1] or pixel [0,in_w]
        float max_xy = 0.0f;
        for (int p = 0; p < n_pts; ++p) {
            max_xy = std::max({max_xy, std::abs(pts_raw[p * 3 + 0]), std::abs(pts_raw[p * 3 + 1])});
        }
        const float scale_x = (max_xy <= 2.0f) ? static_cast<float>(in_w) : 1.0f;
        const float scale_y = (max_xy <= 2.0f) ? static_cast<float>(in_h) : 1.0f;

        landmarks[t].resize(n_pts);
        const float sx = side / static_cast<float>(in_w);
        const float sy = side / static_cast<float>(in_h);
        for (int p = 0; p < n_pts; ++p) {
            float lx = pts_raw[p * 3 + 0] * scale_x;
            float ly = pts_raw[p * 3 + 1] * scale_y;
            float gx = (lx * sx + ox) / static_cast<float>(slot_width);
            float gy = (ly * sy + oy) / static_cast<float>(H);
            landmarks[t][p] = {gx, gy};
        }
        valid[t] = true;
    }

    // Unconstrained linear gap interpolation across turned/missing frames
    std::vector<int> valid_idx;
    for (int t = 0; t < T; ++t) {
        if (valid[t]) valid_idx.push_back(t);
    }
    if (valid_idx.empty()) {
        throw std::runtime_error("No face detected in target slot by YuNet + FaceLandmarker.");
    }
    const int n_pts = static_cast<int>(landmarks[valid_idx[0]].size());
    int interpolated = 0;
    for (int t = 0; t < T; ++t) {
        if (valid[t]) continue;
        ++interpolated;
        landmarks[t].resize(n_pts);
        auto it = std::lower_bound(valid_idx.begin(), valid_idx.end(), t);
        if (it == valid_idx.begin()) {
            landmarks[t] = landmarks[*it];
        } else if (it == valid_idx.end()) {
            landmarks[t] = landmarks[valid_idx.back()];
        } else {
            int i1 = *it;
            int i0 = *(it - 1);
            float alpha = static_cast<float>(t - i0) / static_cast<float>(i1 - i0);
            for (int p = 0; p < n_pts; ++p) {
                landmarks[t][p][0] = landmarks[i0][p][0] * (1.0f - alpha) + landmarks[i1][p][0] * alpha;
                landmarks[t][p][1] = landmarks[i0][p][1] * (1.0f - alpha) + landmarks[i1][p][1] * alpha;
            }
        }
    }

    auto [slot_boxes, crop_mode] = build_and_smooth_tbdub_bboxes(std::move(landmarks), slot_width, H);
    for (auto& b : slot_boxes) {
        b.x1 += x_offset;
        b.x2 += x_offset;
    }
    std::cout << "[dubsync_tbdub] FaceTrack offset=" << x_offset << " width=" << slot_width
              << " frames=" << T << " interpolated=" << interpolated
              << " crop_mode=" << crop_mode << std::endl;
    return slot_boxes;
}

}  // namespace dubsync
