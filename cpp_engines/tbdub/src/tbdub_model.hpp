#pragma once

// DubSync Studio v3 — Alibaba TBDub V1.1 (2-Step Distilled Student) GGML CUDA Architecture
// Built directly on leejet/stable-diffusion.cpp (MIT) Wan2.2-5B + Wan2.2_VAE primitives.
//
// Exact tensor & forward-pass parity with TaoLiveAIGC/TBDub (`diffsynth/models/tbdub_dit.py`
// + `audio_modules.py` + `pipelines/tbdub.py` `model_fn_wan_video`):
//   - Wan2.2-5B backbone: dim=3072, ffn_dim=14336, num_heads=24, num_layers=30,
//     in_dim=48, out_dim=48, patch_size=(1,2,2), eps=1e-6, axes_dim={44,42,42}
//   - AudioProjModule: Linear(4096->1536) -> 4x AudioProjLayer (LayerNorm + pos_embed.pe +
//     24-head self-attn [no qkv bias] + LayerNorm + GEGLU FeedForward) -> Linear(1536->3072)
//   - Every DiTBlock (0..29): joint [ref, tgt] self_attn (10240 tokens, ref RoPE h/w+16,
//     tgt RoPE h/w+0) -> split -> text cross_attn on tgt only -> per-frame audio_attn on
//     tgt only ([3072, 256, 20] attending to [3072, 8, 20]) -> concat -> modulated FFN
//   - Head on tgt tokens only -> unpatchify -> [32, 32, 20, 48]

#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/ggml_extend_backend.h"
#include "core/ggml_tensor_utils.h"
#include "model/common/block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/wan.hpp"
#include "model_loader.h"
#include "model_manager.h"

namespace TBDUB {

using WAN::Head;
using WAN::modulate_mul;
using WAN::modulate_time;
using WAN::WanSelfAttention;
using WAN::WanT2VCrossAttention;

// Exact port of diffusers.models.attention.Attention (query_dim=1536, heads=24, dim_head=64, bias=False, out_bias=True)
class DiffusersSelfAttention : public GGMLBlock {
protected:
    int64_t dim_;
    int64_t num_heads_;

public:
    DiffusersSelfAttention(int64_t dim, int64_t num_heads)
        : dim_(dim), num_heads_(num_heads) {
        blocks["to_q"]     = std::make_shared<Linear>(dim, dim, false);
        blocks["to_k"]     = std::make_shared<Linear>(dim, dim, false);
        blocks["to_v"]     = std::make_shared<Linear>(dim, dim, false);
        blocks["to_out.0"] = std::make_shared<Linear>(dim, dim, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        // x: [dim, seq_w, N]  (N = batch * frames = 20, seq_w = 8)
        auto to_q   = std::dynamic_pointer_cast<Linear>(blocks["to_q"]);
        auto to_k   = std::dynamic_pointer_cast<Linear>(blocks["to_k"]);
        auto to_v   = std::dynamic_pointer_cast<Linear>(blocks["to_v"]);
        auto to_out = std::dynamic_pointer_cast<Linear>(blocks["to_out.0"]);

        auto q = to_q->forward(ctx, x);
        auto k = to_k->forward(ctx, x);
        auto v = to_v->forward(ctx, x);

        auto out = ggml_ext_attention_ext(ctx, q, k, v, num_heads_, nullptr, false, ctx->attn_type);
        return to_out->forward(ctx, out);
    }
};

// Exact port of TaoLiveAIGC/TBDub `AudioProjLayer`
class AudioProjLayer : public GGMLBlock {
protected:
    int64_t dim_;
    int64_t num_heads_;

    void init_params(ggml_context* ctx,
                     const String2TensorStorage& tensor_storage_map = {},
                     const std::string prefix                       = "") override {
        // Checkpoint stores audio_embedding.layers.<i>.pos_embed.pe as [1, 100, 1536] -> ggml [1536, 100, 1]
        auto it = tensor_storage_map.find(prefix + "pos_embed.pe");
        if (it != tensor_storage_map.end()) {
            params["pos_embed.pe"] = ggml_new_tensor(ctx, GGML_TYPE_F32, it->second.n_dims, it->second.ne);
        } else {
            params["pos_embed.pe"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim_, 100, 1);
        }
    }

public:
    AudioProjLayer(int64_t dim = 1536, int64_t num_heads = 24)
        : dim_(dim), num_heads_(num_heads) {
        blocks["norm1"] = std::make_shared<LayerNorm>(dim, 1e-5f, true);
        blocks["attn"]  = std::make_shared<DiffusersSelfAttention>(dim, num_heads);
        blocks["norm2"] = std::make_shared<LayerNorm>(dim, 1e-5f, true);
        blocks["ff"]    = std::make_shared<FeedForward>(dim, dim, 4, FeedForward::Activation::GEGLU, false, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        // x: [dim=1536, w=8, F=20]
        auto norm1 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto attn  = std::dynamic_pointer_cast<DiffusersSelfAttention>(blocks["attn"]);
        auto norm2 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
        auto ff    = std::dynamic_pointer_cast<FeedForward>(blocks["ff"]);

        auto pe_full = params["pos_embed.pe"];                       // [1536, 100, 1]
        auto pe      = ggml_ext_slice(ctx, pe_full, 1, 0, x->ne[1]); // [1536, 8, 1]

        auto h = norm1->forward(ctx, x);
        h      = ggml_add(ctx->ggml_ctx, h, pe);
        x      = ggml_add(ctx->ggml_ctx, x, attn->forward(ctx, h));

        auto h2 = norm2->forward(ctx, x);
        x       = ggml_add(ctx->ggml_ctx, x, ff->forward(ctx, h2));
        return x;
    }
};

// Exact port of TaoLiveAIGC/TBDub `AudioProjModule`
class AudioProjModule : public GGMLBlock {
protected:
    int64_t input_dim_;
    int64_t intermediate_dim_;
    int64_t output_dim_;
    int num_layers_;

public:
    AudioProjModule(int64_t input_dim        = 4096,
                    int64_t intermediate_dim = 1536,
                    int64_t output_dim       = 3072,
                    int num_layers           = 4,
                    int64_t num_heads        = 24)
        : input_dim_(input_dim),
          intermediate_dim_(intermediate_dim),
          output_dim_(output_dim),
          num_layers_(num_layers) {
        blocks["proj_in"] = std::make_shared<Linear>(input_dim, intermediate_dim, true);
        for (int i = 0; i < num_layers; ++i) {
            blocks["layers." + std::to_string(i)] = std::make_shared<AudioProjLayer>(intermediate_dim, num_heads);
        }
        blocks["proj_out"] = std::make_shared<Linear>(intermediate_dim, output_dim, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* audio_feats) {
        // audio_feats: [4096, 8, 20] -> returns [3072, 8, 20]
        auto proj_in  = std::dynamic_pointer_cast<Linear>(blocks["proj_in"]);
        auto proj_out = std::dynamic_pointer_cast<Linear>(blocks["proj_out"]);
        auto x        = proj_in->forward(ctx, audio_feats);
        for (int i = 0; i < num_layers_; ++i) {
            auto layer = std::dynamic_pointer_cast<AudioProjLayer>(blocks["layers." + std::to_string(i)]);
            x          = layer->forward(ctx, x);
        }
        return proj_out->forward(ctx, x);
    }
};

// Exact port of TaoLiveAIGC/TBDub `DiTBlock` (Wan2.2-5B block + per-frame `audio_attn` on target half)
class TBDubBlock : public GGMLBlock {
protected:
    int64_t dim_;

    void init_params(ggml_context* ctx,
                     const String2TensorStorage& tensor_storage_map = {},
                     const std::string prefix                       = "") override {
        params["modulation"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim_, 6, 1);
    }

public:
    TBDubBlock(int64_t dim       = 3072,
               int64_t ffn_dim   = 14336,
               int64_t num_heads = 24,
               float eps         = 1e-6f)
        : dim_(dim) {
        blocks["norm1"]      = std::make_shared<LayerNorm>(dim, eps, false);
        blocks["self_attn"]  = std::make_shared<WanSelfAttention>(dim, num_heads, true, eps);
        blocks["norm3"]      = std::make_shared<LayerNorm>(dim, eps, true);
        blocks["cross_attn"] = std::make_shared<WanT2VCrossAttention>(dim, num_heads, true, eps);
        blocks["norm4"]      = std::make_shared<LayerNorm>(dim, eps, true);
        blocks["audio_attn"] = std::make_shared<WanT2VCrossAttention>(dim, num_heads, true, eps);
        blocks["norm2"]      = std::make_shared<LayerNorm>(dim, eps, false);
        blocks["ffn.0"]      = std::make_shared<Linear>(dim, ffn_dim, true);
        blocks["ffn.2"]      = std::make_shared<Linear>(ffn_dim, dim, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* x,            // [3072, 2*F*hw, 1]
                         ggml_tensor* e0,           // [3072, 6, 2*F]
                         ggml_tensor* pe,           // [2, 2, 64, 2*F*hw]
                         ggml_tensor* context,      // [3072, 512, 1]
                         ggml_tensor* audio_embeds, // [3072, 8, F]
                         int64_t f_frames) {
        auto modulation = params["modulation"];
        auto e          = ggml_add(ctx->ggml_ctx, e0, modulation);  // [3072, 6, 2*F]
        auto es         = ggml_ext_chunk(ctx, e, 6, 1);             // 6 x [3072, 1, 2*F]

        auto norm1      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto self_attn  = std::dynamic_pointer_cast<WanSelfAttention>(blocks["self_attn"]);
        auto norm3      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm3"]);
        auto cross_attn = std::dynamic_pointer_cast<WanT2VCrossAttention>(blocks["cross_attn"]);
        auto norm4      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm4"]);
        auto audio_attn = std::dynamic_pointer_cast<WanT2VCrossAttention>(blocks["audio_attn"]);
        auto norm2      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
        auto ffn_0      = std::dynamic_pointer_cast<Linear>(blocks["ffn.0"]);
        auto ffn_2      = std::dynamic_pointer_cast<Linear>(blocks["ffn.2"]);

        // 1. Joint [ref, tgt] self-attention with 3D RoPE
        auto y = modulate_time(ctx, norm1->forward(ctx, x), es[0], es[1]);
        y      = self_attn->forward(ctx, y, pe);
        x      = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, y, es[2]));

        // 2. Split [x_ref, x_tgt]: text cross-attention + per-frame audio cross-attention on x_tgt ONLY
        const int64_t half_seq = x->ne[1] / 2;
        const int64_t hw       = half_seq / f_frames;
        auto x_ref             = ggml_ext_slice(ctx, x, 1, 0, half_seq);
        auto x_tgt             = ggml_ext_slice(ctx, x, 1, half_seq, x->ne[1]);

        x_tgt = ggml_add(ctx->ggml_ctx,
                         x_tgt,
                         cross_attn->forward(ctx, norm3->forward(ctx, x_tgt), context, 0));

        // Reshape x_tgt: [3072, F*hw, 1] -> [3072, hw, F] so each latent frame attends to its 8 audio tokens
        auto x_tgt_f = ggml_reshape_3d(ctx->ggml_ctx, x_tgt, dim_, hw, f_frames);
        auto a_res   = audio_attn->forward(ctx, norm4->forward(ctx, x_tgt_f), audio_embeds, 0);
        x_tgt_f      = ggml_add(ctx->ggml_ctx, x_tgt_f, a_res);
        x_tgt        = ggml_reshape_3d(ctx->ggml_ctx, x_tgt_f, dim_, half_seq, 1);

        x = ggml_concat(ctx->ggml_ctx, x_ref, x_tgt, 1);

        // 3. Modulated FFN over all [ref, tgt] tokens
        y = modulate_time(ctx, norm2->forward(ctx, x), es[3], es[4]);
        y = ffn_0->forward(ctx, y);
        y = ggml_ext_gelu(ctx, y);
        y = ffn_2->forward(ctx, y);
        x = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, y, es[5]));

        return x;
    }
};

// Exact port of TaoLiveAIGC/TBDub `TBDubDiT` (Wan2.2-5B 2-Step Student)
class TBDubDiT : public GGMLBlock {
public:
    static constexpr int64_t DIM        = 3072;
    static constexpr int64_t IN_DIM     = 48;
    static constexpr int64_t OUT_DIM    = 48;
    static constexpr int64_t FFN_DIM    = 14336;
    static constexpr int64_t TEXT_DIM   = 4096;
    static constexpr int64_t FREQ_DIM   = 256;
    static constexpr int64_t NUM_HEADS  = 24;
    static constexpr int NUM_LAYERS     = 30;
    static constexpr float NORM_EPS     = 1e-6f;
    static constexpr int PATCH_T        = 1;
    static constexpr int PATCH_H        = 2;
    static constexpr int PATCH_W        = 2;

    TBDubDiT() {
        blocks["patch_embedding"]   = std::make_shared<Conv3d>(IN_DIM, DIM, std::make_tuple(PATCH_T, PATCH_H, PATCH_W), std::make_tuple(PATCH_T, PATCH_H, PATCH_W));
        blocks["text_embedding.0"]  = std::make_shared<Linear>(TEXT_DIM, DIM, true);
        blocks["text_embedding.2"]  = std::make_shared<Linear>(DIM, DIM, true);
        blocks["time_embedding.0"]  = std::make_shared<Linear>(FREQ_DIM, DIM, true);
        blocks["time_embedding.2"]  = std::make_shared<Linear>(DIM, DIM, true);
        blocks["time_projection.1"] = std::make_shared<Linear>(DIM, DIM * 6, true);
        blocks["audio_embedding"]   = std::make_shared<AudioProjModule>(4096, 1536, DIM, 4, 24);
        for (int i = 0; i < NUM_LAYERS; ++i) {
            blocks["blocks." + std::to_string(i)] = std::make_shared<TBDubBlock>(DIM, FFN_DIM, NUM_HEADS, NORM_EPS);
        }
        blocks["head"] = std::make_shared<Head>(DIM, OUT_DIM, std::make_tuple(PATCH_T, PATCH_H, PATCH_W), NORM_EPS);
    }

    static ggml_tensor* unpatchify(GGMLRunnerContext* runner_ctx,
                                   ggml_tensor* x,
                                   int64_t t_len,
                                   int64_t h_len,
                                   int64_t w_len) {
        auto ctx         = runner_ctx->ggml_ctx;
        const int64_t pt = PATCH_T, ph = PATCH_H, pw = PATCH_W;
        const int64_t C  = OUT_DIM;
        // x: [pt*ph*pw*C, t_len*h_len*w_len, 1] -> [w_len*pw, h_len*ph, t_len*pt, C]
        x = ggml_reshape_4d(ctx, x, C, pw * ph * pt, w_len * h_len * t_len, 1);
        x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_4d(ctx, x, pw, ph * pt, w_len, h_len * t_len * C);
        x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx, x, pw * w_len, ph, pt, h_len * t_len * C);
        x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx, x, pw * w_len, pt, ph * h_len, t_len * C);
        x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx, x, pw * w_len, ph * h_len, pt * t_len, C);
        return x;
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* latents,     // [W=32, H=32, F=20, C=48]
                         ggml_tensor* ref_latents, // [W=32, H=32, F=20, C=48]
                         ggml_tensor* time_sin,    // [256, 2*F=40] precomputed float64 sinusoidal_embedding_1d
                         ggml_tensor* context,     // [4096, 512, 1] null_prompt_emb
                         ggml_tensor* audio_feats, // [4096, 8, F=20]
                         ggml_tensor* pe) {        // [2, 2, 64, 2*F*h*w=10240]
        const int64_t f_frames = latents->ne[2];
        const int64_t h_len    = latents->ne[1] / PATCH_H;
        const int64_t w_len    = latents->ne[0] / PATCH_W;
        const int64_t half_seq = f_frames * h_len * w_len;

        auto patch_emb   = std::dynamic_pointer_cast<Conv3d>(blocks["patch_embedding"]);
        auto text_emb_0  = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.0"]);
        auto text_emb_2  = std::dynamic_pointer_cast<Linear>(blocks["text_embedding.2"]);
        auto time_emb_0  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.0"]);
        auto time_emb_2  = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.2"]);
        auto time_proj_1 = std::dynamic_pointer_cast<Linear>(blocks["time_projection.1"]);
        auto audio_emb   = std::dynamic_pointer_cast<AudioProjModule>(blocks["audio_embedding"]);
        auto head        = std::dynamic_pointer_cast<Head>(blocks["head"]);

        // 1. Frame-level timestep embedding (exact equivalent of per-token modulation since spatial patches share t)
        auto e  = time_emb_0->forward(ctx, time_sin);      // [3072, 2*F]
        e       = ggml_silu_inplace(ctx->ggml_ctx, e);
        e       = time_emb_2->forward(ctx, e);             // [3072, 2*F]
        auto e0 = ggml_silu(ctx->ggml_ctx, e);
        e0      = time_proj_1->forward(ctx, e0);           // [3072*6, 2*F]
        e0      = ggml_reshape_3d(ctx->ggml_ctx, e0, DIM, 6, 2 * f_frames);

        // 2. Constant null-prompt text embedding
        auto ctx_emb = text_emb_0->forward(ctx, context);
        ctx_emb      = ggml_ext_gelu(ctx, ctx_emb);
        ctx_emb      = text_emb_2->forward(ctx, ctx_emb);  // [3072, 512, 1]

        // 3. HuBERT -> AudioProjModule -> [3072, 8, F]
        auto audio_embeds = audio_emb->forward(ctx, audio_feats);

        // 4. Concatenate [ref_latents, latents] along temporal dim=2 -> [32, 32, 40, 48] -> patchify
        auto x_cat = ggml_concat(ctx->ggml_ctx, ref_latents, latents, 2);
        auto x     = patch_emb->forward(ctx, x_cat);       // [16, 16, 40, 3072]
        x          = ggml_reshape_3d(ctx->ggml_ctx, x, x->ne[0] * x->ne[1] * x->ne[2], x->ne[3], 1);
        x          = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 1, 0, 2, 3));  // [3072, 10240, 1]

        // 5. 30 DiT blocks
        for (int i = 0; i < NUM_LAYERS; ++i) {
            auto blk = std::dynamic_pointer_cast<TBDubBlock>(blocks["blocks." + std::to_string(i)]);
            x        = blk->forward(ctx, x, e0, pe, ctx_emb, audio_embeds, f_frames);
        }

        // 6. Head on target half ONLY + unpatchify back to [32, 32, 20, 48]
        auto x_tgt = ggml_ext_slice(ctx, x, 1, half_seq, 2 * half_seq);
        auto e_tgt = ggml_ext_slice(ctx, e, 1, f_frames, 2 * f_frames);
        x_tgt      = head->forward(ctx, x_tgt, e_tgt);
        return unpatchify(ctx, x_tgt, f_frames, h_len, w_len);
    }
};

// Exact TBDub 3D RoPE matching `tbdub.py` lines 740-750:
//   ref_freqs: f in [0, F), h in [H, 2H), w in [W, 2W)
//   tgt_freqs: f in [0, F), h in [0, H),  w in [0, W)
inline sd::Tensor<float> build_tbdub_pe(int f_frames, int h_len, int w_len) {
    const std::vector<int> axes_dim = {44, 42, 42};
    const int total_tokens          = 2 * f_frames * h_len * w_len;
    std::vector<std::vector<float>> ids;
    ids.reserve(total_tokens);

    // Reference half first (spatial offset +h_len, +w_len)
    for (int f = 0; f < f_frames; ++f) {
        for (int h = 0; h < h_len; ++h) {
            for (int w = 0; w < w_len; ++w) {
                ids.push_back({static_cast<float>(f),
                               static_cast<float>(h + h_len),
                               static_cast<float>(w + w_len)});
            }
        }
    }
    // Target half second (origin 0, 0)
    for (int f = 0; f < f_frames; ++f) {
        for (int h = 0; h < h_len; ++h) {
            for (int w = 0; w < w_len; ++w) {
                ids.push_back({static_cast<float>(f),
                               static_cast<float>(h),
                               static_cast<float>(w)});
            }
        }
    }

    auto pe_vec = Rope::embed_nd(ids, 1, {10000.f, 10000.f, 10000.f}, axes_dim);
    return sd::Tensor<float>({2, 2, 64, total_tokens}, std::move(pe_vec));
}

// Exact float64 sinusoidal_embedding_1d matching `tbdub_dit.py` lines 70-74
inline sd::Tensor<float> build_tbdub_time_sin(int f_frames,
                                              float t_step,
                                              bool use_motion_latents,
                                              int motion_latent_frames = 2) {
    constexpr int DIM  = 256;
    constexpr int HALF = DIM / 2;
    const int n_frames = 2 * f_frames;
    std::vector<double> inv_freq(HALF);
    for (int i = 0; i < HALF; ++i) {
        inv_freq[i] = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(HALF));
    }

    std::vector<float> data(static_cast<size_t>(DIM) * n_frames, 0.0f);
    for (int idx = 0; idx < n_frames; ++idx) {
        double pos = 0.0;
        if (idx >= f_frames) {
            int tgt_f = idx - f_frames;
            if (!use_motion_latents || tgt_f >= motion_latent_frames) {
                pos = static_cast<double>(t_step);
            }
        }
        float* row = data.data() + static_cast<size_t>(idx) * DIM;
        for (int i = 0; i < HALF; ++i) {
            double ang     = pos * inv_freq[i];
            row[i]         = static_cast<float>(std::cos(ang));
            row[HALF + i]  = static_cast<float>(std::sin(ang));
        }
    }
    return sd::Tensor<float>({DIM, n_frames}, std::move(data));
}

class TBDubRunner : public GGMLRunner {
public:
    TBDubDiT dit;
    sd::Tensor<float> pe_cache_;
    int pe_f_ = 0, pe_h_ = 0, pe_w_ = 0;

    TBDubRunner(ggml_backend_t backend,
                const String2TensorStorage& tensor_storage_map      = {},
                const std::string& prefix                           = "tbdub",
                std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager) {
        dit.init(params_ctx, tensor_storage_map, prefix);
    }

    std::string get_desc() override { return "tbdub_dit_5b"; }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
        dit.get_param_tensors(tensors, prefix);
    }

    sd::Tensor<float> compute_step(int n_threads,
                                   const sd::Tensor<float>& latents,
                                   const sd::Tensor<float>& ref_latents,
                                   float t_step,
                                   bool use_motion_latents,
                                   int motion_latent_frames,
                                   const sd::Tensor<float>& context,
                                   const sd::Tensor<float>& audio_feats) {
        const int f_frames = static_cast<int>(latents.shape()[2]);
        const int h_len    = static_cast<int>(latents.shape()[1]) / TBDubDiT::PATCH_H;
        const int w_len    = static_cast<int>(latents.shape()[0]) / TBDubDiT::PATCH_W;

        if (pe_f_ != f_frames || pe_h_ != h_len || pe_w_ != w_len) {
            pe_cache_ = build_tbdub_pe(f_frames, h_len, w_len);
            pe_f_     = f_frames;
            pe_h_     = h_len;
            pe_w_     = w_len;
        }
        auto time_sin = build_tbdub_time_sin(f_frames, t_step, use_motion_latents, motion_latent_frames);

        auto get_graph = [&]() -> ggml_cgraph* {
            ggml_cgraph* gf = new_graph_custom(16384);
            auto* x_t       = make_input(latents);
            auto* ref_t     = make_input(ref_latents);
            auto* tsin_t    = make_input(time_sin);
            auto* ctx_t     = make_input(context);
            auto* aud_t     = make_input(audio_feats);
            auto* pe_t      = make_input(pe_cache_);

            auto runner_ctx = get_context();
            auto* out       = dit.forward(&runner_ctx, x_t, ref_t, tsin_t, ctx_t, aud_t, pe_t);
            ggml_build_forward_expand(gf, out);
            return gf;
        };
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), latents.dim());
    }
};

}  // namespace TBDUB
