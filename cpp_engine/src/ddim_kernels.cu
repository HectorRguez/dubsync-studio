// Pure CUDA FP16/FP32 kernels for Zero-Copy GPU-Resident LatentSync DDIM Denoising Loop
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace dubsync_cuda {

// Pack cur_lat [4, F, H, W] (float32) into unet_in [B, 13, F, H, W] (half) channels 0..3
__global__ void pack_latents_kernel(
    const float* __restrict__ cur_lat,
    __half* __restrict__ unet_in,
    int cfg_batch,
    int num_frames,
    int hw_size) {
    int total_per_b = 4 * num_frames * hw_size;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_per_b) return;
    __half v = __float2half(cur_lat[idx]);
    int stride_b = 13 * num_frames * hw_size;
    for (int b = 0; b < cfg_batch; ++b) {
        unet_in[b * stride_b + idx] = v;
    }
}

// Pack static channels 4..12 directly on GPU from mask_64 [H*W], masked_lat [F,4,H,W], ref_lat [F,4,H,W]
__global__ void pack_static_channels_kernel(
    const float* __restrict__ mask_64,
    const __half* __restrict__ masked_lat,
    const __half* __restrict__ ref_lat,
    __half* __restrict__ unet_in,
    int cfg_batch,
    int num_frames,
    int hw_size) {
    int total = num_frames * hw_size;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / hw_size;
    int hw = idx % hw_size;
    __half m_val = __float2half(mask_64[hw]);
    int stride_b = 13 * num_frames * hw_size;

    for (int b = 0; b < cfg_batch; ++b) {
        int base_b = b * stride_b;
        // Channel 4: mask
        unet_in[base_b + (4 * num_frames + f) * hw_size + hw] = m_val;
        // Channels 5..8: masked_lat, Channels 9..12: ref_lat (source is [F, 4, H, W])
        for (int c = 0; c < 4; ++c) {
            int src = (f * 4 + c) * hw_size + hw;
            unet_in[base_b + ((5 + c) * num_frames + f) * hw_size + hw] = masked_lat[src];
            unet_in[base_b + ((9 + c) * num_frames + f) * hw_size + hw] = ref_lat[src];
        }
    }
}

// Fused CFG + DDIM step in FP32 on GPU (ZERO Host<->Device copies!)
__global__ void ddim_cfg_step_kernel(
    const __half* __restrict__ noise_pred,
    float* __restrict__ cur_lat,
    int lat_elems,
    int cfg_batch,
    float guidance_scale,
    float sqrt_alpha_t,
    float sqrt_one_minus_alpha_t,
    float sqrt_alpha_prev,
    float sqrt_one_minus_alpha_prev) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_elems) return;

    float eps_uncond = __half2float(noise_pred[idx]);
    float eps = (cfg_batch == 2)
                    ? (eps_uncond + guidance_scale * (__half2float(noise_pred[lat_elems + idx]) - eps_uncond))
                    : eps_uncond;
    float x_t = cur_lat[idx];
    float x0 = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t;
    cur_lat[idx] = sqrt_alpha_prev * x0 + sqrt_one_minus_alpha_prev * eps;
}

// Transpose [4, F, H, W] float32 -> [F, 4, H, W] half directly on GPU for VAE decoder
__global__ void latents_to_vae_kernel(
    const float* __restrict__ cur_lat,
    __half* __restrict__ vae_in,
    int num_frames,
    int hw_size) {
    int total = 4 * num_frames * hw_size;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx / (num_frames * hw_size);
    int rem = idx % (num_frames * hw_size);
    int f = rem / hw_size;
    int hw = rem % hw_size;
    vae_in[(f * 4 + c) * hw_size + hw] = __float2half(cur_lat[idx]);
}

void launch_pack_static_channels(
    const float* d_mask_64,
    const __half* d_masked_lat,
    const __half* d_ref_lat,
    __half* d_unet_in,
    int cfg_batch,
    int num_frames,
    int hw_size,
    cudaStream_t stream) {
    int total = num_frames * hw_size;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    pack_static_channels_kernel<<<blocks, threads, 0, stream>>>(
        d_mask_64, d_masked_lat, d_ref_lat, d_unet_in, cfg_batch, num_frames, hw_size);
}

void launch_pack_latents(
    const float* d_cur_lat,
    __half* d_unet_in,
    int cfg_batch,
    int num_frames,
    int hw_size,
    cudaStream_t stream) {
    int total = 4 * num_frames * hw_size;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    pack_latents_kernel<<<blocks, threads, 0, stream>>>(
        d_cur_lat, d_unet_in, cfg_batch, num_frames, hw_size);
}

void launch_ddim_cfg_step(
    const __half* d_noise_pred,
    float* d_cur_lat,
    int lat_elems,
    int cfg_batch,
    float guidance_scale,
    float sqrt_alpha_t,
    float sqrt_one_minus_alpha_t,
    float sqrt_alpha_prev,
    float sqrt_one_minus_alpha_prev,
    cudaStream_t stream) {
    int threads = 256;
    int blocks = (lat_elems + threads - 1) / threads;
    ddim_cfg_step_kernel<<<blocks, threads, 0, stream>>>(
        d_noise_pred, d_cur_lat, lat_elems, cfg_batch, guidance_scale,
        sqrt_alpha_t, sqrt_one_minus_alpha_t, sqrt_alpha_prev, sqrt_one_minus_alpha_prev);
}

void launch_latents_to_vae(
    const float* d_cur_lat,
    __half* d_vae_in,
    int num_frames,
    int hw_size,
    cudaStream_t stream) {
    int total = 4 * num_frames * hw_size;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    latents_to_vae_kernel<<<blocks, threads, 0, stream>>>(
        d_cur_lat, d_vae_in, num_frames, hw_size);
}

}  // namespace dubsync_cuda
