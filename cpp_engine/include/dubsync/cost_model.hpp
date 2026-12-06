#pragma once

#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace dubsync {

struct StageTiming {
    std::string stage;
    std::string backend;
    double seconds = 0.0;
    double peak_vram_gb = 0.0;
};

struct GpuPricing {
    std::string gpu_name;
    double vram_gb = 24.0;
    double colab_cu_per_hr = 0.0;
    double cloud_usd_per_hr_low = 0.0;   // e.g. Vast.ai / RunPod Community / Spot
    double cloud_usd_per_hr_prod = 0.0;  // e.g. RunPod Secure / Modal / Lambda On-Demand
};

inline std::vector<GpuPricing> default_gpu_pricing() {
    return {
        {"NVIDIA T4",       16.0,  1.96, 0.20, 0.53},
        {"NVIDIA L4",       24.0,  4.82, 0.44, 0.80},
        {"NVIDIA RTX 4090", 24.0,  0.00, 0.34, 0.69},
        {"NVIDIA L40S",     48.0,  0.00, 0.86, 1.14},
        {"NVIDIA A100-40G", 40.0, 11.77, 1.09, 1.64},
        {"NVIDIA A100-80G", 80.0, 13.08, 1.39, 1.99},
        {"NVIDIA H100-80G", 80.0, 15.00, 2.19, 2.99},
    };
}

inline double usd_per_video_minute(double runtime_s, double video_duration_s, double gpu_usd_per_hr) {
    if (video_duration_s <= 0.0) return 0.0;
    double rtf = runtime_s / video_duration_s;  // GPU seconds per video second
    double gpu_hours_per_video_min = (rtf * 60.0) / 3600.0;
    return gpu_hours_per_video_min * gpu_usd_per_hr;
}

inline std::string format_cost_report(
    const std::string& gpu_name,
    double video_duration_s,
    const std::vector<StageTiming>& stages,
    double cloud_usd_per_hr_low,
    double cloud_usd_per_hr_prod) {
    double total_s = 0.0;
    double max_vram = 0.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "=== DubSync C++ Zero-PyTorch Cost & Timing Report (" << gpu_name << ") ===\n";
    os << "Video duration: " << video_duration_s << " s\n";
    for (const auto& s : stages) {
        total_s += s.seconds;
        if (s.peak_vram_gb > max_vram) max_vram = s.peak_vram_gb;
        os << "  - " << std::left << std::setw(24) << s.stage
           << " [" << std::setw(26) << s.backend << "] "
           << std::right << std::setw(7) << s.seconds << " s";
        if (s.peak_vram_gb > 0.0) os << "  (peak " << s.peak_vram_gb << " GB)";
        os << "\n";
    }
    double rtf = video_duration_s > 0.0 ? (total_s / video_duration_s) : 0.0;
    double cost_low = usd_per_video_minute(total_s, video_duration_s, cloud_usd_per_hr_low);
    double cost_prod = usd_per_video_minute(total_s, video_duration_s, cloud_usd_per_hr_prod);
    os << "TOTAL: " << total_s << " s  |  RTF: " << rtf << "x  |  Peak VRAM: " << max_vram << " GB\n";
    os << "Est. Cost / 1 min dubbed video: $" << std::setprecision(4) << cost_low
       << " (spot/budget @ $" << std::setprecision(2) << cloud_usd_per_hr_low << "/hr)  —  $"
       << std::setprecision(4) << cost_prod
       << " (prod @ $" << std::setprecision(2) << cloud_usd_per_hr_prod << "/hr)\n";
    return os.str();
}

}  // namespace dubsync
