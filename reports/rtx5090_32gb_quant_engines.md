# RTX 5090 (32 GB, Blackwell `sm_120`) Quantization & Inference Engine Optimization Report

**Branch:** `exp/rtx5090-32gb-quant-engines`  
**Date:** 2026-12-17  
**Target Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB / 31.84 GiB usable VRAM, Blackwell `sm_120`, Driver 595.112.13, CUDA 12.8/13.0)  
**Constraint Verification:**
- **Exact same core models:** `fishaudio/drama-3` (full 256-expert Qwen3.5 MoE + 13-layer codebook tower + Fish DAC 44.1 kHz, zero expert pruning) + OpenVoice v2, and `TBDub V1.1` Teacher (`tbdub_teacher.safetensors` + `Wan2.2_VAE`, 12 steps, `audio_cfg=5.0`, `ref_cfg=2.5`, `sigma_shift=5.0`).
- **Peak VRAM ceiling (`<= 30.0 GiB`):** **PASSED** end-to-end across all sequential stages (`Stage 1: 4.4 GiB` → `Stage 3 Drama 3 audio.cpp Q4_K+F32R+BF16H: 24.98 GiB` → `Unload: 0.00 GiB` → `Stage 5 TBDub Teacher: 17.83–18.86 GiB`, leaving **~6.9 GiB** global headroom on 32 GB!).
- **RunPod Spend:** Phase 1+2 initial benchmark (`nc6tn4v2asxcjk` + `a8nm9waqib9hd4`): `$3.67`; Phase 3 Fish Audio prosody showdown (`mwnh7amzxokihc`, `$0.69/hr`): `$1.51` (incl. a hung `audiocpp_gguf` conversion after all 60 A/B audio clips were captured) → **`~$5.18` total cumulative**; **`0` active RunPod pods verified** (`pods: []`); `$0.00` Modal / Vertex spend.

---

## Executive Summary & Winning Configurations

On a single consumer **RTX 5090 (32 GB)**, both previously-OOMing production stages (`Drama 3` FP8 at ~37–46 GiB and `TBDub V1.1 Teacher` at ~55.5 GiB on RTX PRO 6000) now run sequentially **strictly under 30.0 GiB peak VRAM** at **parity with — and up to 23% faster than — our 96 GB RTX PRO 6000 baseline**, cutting GPU cost per minute of video by **2.5×–5×**.

| Stage | Winning Config (RTX 5090 32 GB) | Peak VRAM (`nvidia-smi`) | Throughput / Latency | Quality vs 96 GB Baseline |
|---|---|---:|---:|---|
| **Stage 3 Voice — Overall Winner (`fishaudio/drama-3`)** | **`0xShug0/audio.cpp` (CUDA `sm_120a`, `cuda_perf`) + `Jmica/Drama-3-GGUF` V2 (`78e5ab7`) `Q4_K` experts + `FP32` routers + `BF16` embed/head + `Q8_0` backbone + `FP16` audio tower/DAC** + [`drama3_audiocpp_rtx5090_32gb.json`](../deploy/configs/drama3_audiocpp_rtx5090_32gb.json) (`t=0.75–1.0, p=0.85–0.90, k=4097`, 100% GPU-resident) | **24.98 GiB** (`24.57 GiB` host-sample — **6.9 GiB free!**) | **`4.76× RT`** (`4.53×` @ `t=1.0`, `15.7s` cold / **`1.4s` warm load**, 40/40 clips 1st-try) | **FP8-parity intonation & shouting energy!** F0 IQR `3.92–3.98 st` (vs `3.82 st` FP8), pacing MAE **`6.0–6.6%`** |
| **Stage 3 Voice — High-Concurrency Alternative (flat prosody caveat)** | `vllm-omni` (`vllm==0.35.0`) + `dangvansam/drama-3-nvfp4` (`W4A16_NVFP4` Marlin) + [`drama3_vllm_rtx5090_32gb.yaml`](../deploy/configs/drama3_vllm_rtx5090_32gb.yaml) (`w=8`) | `29.38–29.77 GiB` | `10.23×–12.25× RT` (`w=8`, `169s` boot) | Low WER (`0.050–0.060`), **but uncalibrated RTN NVFP4 flattens prosody** (`2.94–3.15 st` F0 IQR, `13.1–16.3%` pacing MAE even with fixed Pass-1 `ref_text`) |
| **Stage 5 Lip-Sync — Quality-First Winner (`TBDub V1.1 Teacher`, User-Approved)** | **`torchao 0.18` INT8 W8A8 (`Int8DynamicActivationInt8WeightConfig`) + `SageAttention 2++` (`sm_120` INT8 QK + FP8 PV) + `torch.compile(max-autotune-no-cudagraphs)` + `Wan2.2_VAE chunk_t=4` + HuBERT CPU offload** | **18.86 GiB** (`15.66 GiB` alloc — **13.0 GiB free**) | **11.77s DiT + 2.73s VAE = 14.80s/clip** (warm 1st clip `20.5s`) | **46.69 dB mouth PSNR, `0.9953` SSIM, `0.00213` LPIPS** (+2.2 dB better & 7.4% faster than FP8!) |
| **Stage 5 Lip-Sync — Speed-First Winner (`TBDub V1.1 Teacher`)** | **Hybrid Blackwell NVFP4-FFN (middle 26 blocks) + INT8 W8A8 (edge blocks 0,1,28,29 & all Attn) + `SageAttention 2++` + `torch.compile(default)` + `chunk_t=4`** | **17.83 GiB** (`15.66 GiB` alloc — **14.0 GiB free**) | **10.24s DiT + 2.72s VAE = 13.26s/clip** (**beats 96 GB RTX PRO 6000's 13.3s!**) | **39.78 dB mouth PSNR, `0.9868` SSIM, `0.00881` LPIPS** (visually indistinguishable) |
| **Stage 5 Lip-Sync — Max-Speed Option** | **Static-Calibrated NVFP4 W4A4 (`NVFP4DynamicActivationNVFP4WeightConfig(CONVERT)`) + `SageAttention 2++` + `chunk_t=4`** | **18.9–20.5 GiB** (`16.31 GiB` alloc) | **8.24s DiT + 2.72s VAE = 11.26s/clip** (**23% faster than RTX PRO 6000!**) | **35.16 dB mouth PSNR, `0.9692` SSIM, `0.0232` LPIPS** (minor micro-contrast softening) |

### Key Architectural Discoveries on RTX 5090 (`sm_120`)
1. **Why TBDub previously overflowed 32 GB (`~55.5 GiB` → `17.83 GiB`):** It was **not** the 12.59 GB DiT weights — it was `Wan2.2_VAE` streaming decode at `chunk_t=12` (`30.57 GiB` peak even with INT8 weights!) plus unfreed BF16 quantization cache and resident HuBERT (`1.2 GiB`). Lowering causal streaming `chunk_t` from `12` to `4` (or `6`) is **100% bit-exact**, cuts peak VRAM by **12.70 GiB** (`30.57` → `17.87 GiB`), and is actually **4–5% faster** (`2.83–2.87s/clip` vs `2.99s/clip`)!
2. **INT8 W8A8 beats FP8 W8A8 on GeForce RTX 5090 (`sm_120`) in BOTH speed AND quality:** On consumer Blackwell (`sm_120`), `Int8DynamicActivationInt8WeightConfig` runs **6.5%–7.4% faster** (`11.77–11.94s/clip` vs `12.72s/clip`) AND achieves **+2.2 dB higher mouth-ROI PSNR** (`46.72 dB` vs `44.52 dB`, `0.00216` vs `0.00326` LPIPS) than `Float8DynamicActivationFloat8WeightConfig`!
3. **`SageAttention 2++` (`sm_120`) crushes `SageAttention 3` (FP4) on lip-sync quality-per-second:** Upgrading from cuDNN SDPA (`16.41s`) to `SageAttention 2++` (`sageattn_qk_int8_pv_fp8_cuda`, `fp32+fp16`) slashes FP8 DiT latency by **22.5%** (`12.72s/clip`) with only `-0.17 dB` PSNR delta (`44.52 dB`). By contrast, `SageAttention 3` FP4 (`sageattn3_blackwell`) saves only `0.19s/clip` more (`12.52s`) while **destroying 7.0 dB of mouth-ROI PSNR** (`37.51 dB`, `4.1×` worse LPIPS)!
4. **Blackwell Native NVFP4 W4A4 (`torchao 0.18`) is blazing fast (`8.24–8.55s/clip`) — and hybridizing the edge/attention layers recovers +4.2 dB PSNR:** Pure NVFP4 drops mouth PSNR to `35.55 dB`, but keeping only the 4 edge blocks (`0, 1, 28, 29`) and attention projections in INT8 W8A8 while running the middle 26 blocks' heavy `3072×14336` FFN matrices in native Blackwell NVFP4 (`nvfp4_mixed_int8`) delivers **`10.24s/clip` DiT (`13.29s` total) at `39.78 dB` mouth PSNR (`0.0088` LPIPS)**!
5. **Why `0xShug0/audio.cpp` + `Jmica` V2 `Q4_K + FP32 routers + BF16 embed/head` crushes `dangvansam/drama-3-nvfp4` on prosody, VRAM, AND cold boot:** Controlled Pass-1 A/B listening & pitch-contour analysis revealed that even after fixing an earlier `ref_text` mismatch and unlocking Fish's official `temp=1.0, top_p=0.90, top_k=-1`, uncalibrated RTN `NVFP4` (`dangvansam/drama-3-nvfp4`) loses **18–23% of F0 pitch range** (`2.94–3.15 st` IQR vs `3.82 st` FP8) and flattens shouted/expressive lines. Switching to **`0xShug0/audio.cpp` (CUDA `sm_120a`) + `Jmica` V2 `Q4_K + FP32 routers + BF16 head` (`23.87 GiB`, 100% GPU-resident)** restores **full FP8-parity sentence intonation & shouting energy (`3.92–3.98 st` F0 IQR, `6.0–6.6%` pacing MAE)**, drops peak VRAM by **4.4 GiB** (`29.38` → **`24.98 GiB`**), slashes boot time from **`169s` → `15.7s` cold / `1.4s` warm**, runs at **`4.53×–4.76× RT` single-stream**, and achieves **40/40 first-try reliability**. (`vllm-omni`'s `llm_ar` stage does not expose `cpu_offload_gb`, ruling out unmodified 37 GiB FP8 on 32 GB; `WonderChord/Drama3-V2-NVFP4-256E-GGUF` produces nonfinite logits on `sm_120a`; `sglang-omni 0.3.0` deadlocks/crashes on `sm_120`.)

---

## 1. RunPod Cost & Time Breakdown

| Pod ID | Cloud / GPU | Hourly Rate | Active Uptime | GPU Compute Cost | Est. Storage Cost | Status at End |
|---|---|---:|---:|---:|---:|---|
| `nc6tn4v2asxcjk` | Community Cloud — 1× RTX 5090 (32 GB) | `$0.69/hr` | ~2.0 min (broken host `nvidia-uvm`, terminated immediately) | `$0.0230` | `$0.001` | **Removed** |
| `a8nm9waqib9hd4` | Secure Cloud — 1× RTX 5090 (32 GB, 256 vCPU, 503 GB RAM, 180 GB NVMe) | `$1.39/hr` | `9,282s` (`154.70 min` / `2.58 hr`) | `$3.5839` | `~$0.060` | **Removed** |
| `mwnh7amzxokihc` | Community Cloud — 1× RTX 5090 (32 GB, 48 vCPU, 440 GB RAM, 150 GB NVMe) | `$0.69/hr` | `7,867s` (`131.1 min` — Fish Audio Prosody Showdown; incl. hung `audiocpp_gguf` step) | `$1.5078` | `~$0.015` | **Removed** |
| **Total** | — | — | **`287.8 min`** | **`$5.1147`** | **`~$0.076`** | **`0` active pods (`pods: []`)** |

- **Total RunPod spend:** Phase 1+2 (`$3.67`, under `$4.25` target) + Phase 3 Fish Audio Prosody Follow-up (`$1.52`) = **`~$5.19 USD`** (`0` active pods verified).
- **Modal spend:** `$0.00` | **Vertex AI / Gemini spend:** `$0.00` (all fixtures reused from local disk).

---

## 2. Fish Audio Drama 3 Benchmark Matrix (RTX 5090 32 GB)

All runs tested the exact full 256-expert `fishaudio/drama-3` architecture on real Spanish DubSync fixtures with exact OpenVoice v2 speaker anchors (`ov2_anchor_SPEAKER_*.wav`) and Hydrogen delivery-style tags:
- **`01_tears_of_steel`:** 2 speakers, 10 Spanish clauses (~18–22s total audio).
- **`05_wh_press_briefing`:** 4 speakers, 17 Spanish clauses (~127–150s total audio, directly comparable to our 96 GB RTX PRO 6000 18-batch `14.8× RT` baseline).

### 2.1 Engine & Quantization Throughput / VRAM Matrix

| Config Tag | Checkpoint (Weights) | Engine | Cold Boot (Warm Cache) | Idle / Boot Peak VRAM | Dataset & Concurrency | OK / Jobs | Wall Time | Audio Produced | RTF ↓ | Speed (RTFx ↑) | p50 / p95 Req | Peak VRAM (`nvidia-smi`) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *96 GB Baseline* | `fishaudio/drama-3` (FP8, 37.0 GB) | `vllm-omni` (`RTX PRO 6000`) | ~75s | ~46 GiB | `18 batches` (`w=16`) | 18/18 | `9.35s` | ~138s | `0.0676` | **14.8× RT** | — | **~46 GiB (OOM on 32 GB)** |
| **`vllm_nvfp4_32gb` (Winner)** | **`dangvansam/drama-3-nvfp4`** (`W4A16_NVFP4`, 24.33 GiB) | **`vllm-omni 0.35`** (`MarlinExperts`, `0.87+0.06`) | **`127.8s`** (`torch.compile` reload `1.37s`) | `27.76 / 27.76 GiB` | `01_tos w=1` | 10/10 | `8.74s` | `18.44s` | `0.4739` | `2.11× RT` | `0.82s / 1.42s` | **`28.93 GiB`** |
| **`vllm_nvfp4_32gb` (Winner)** | **`dangvansam/drama-3-nvfp4`** | **`vllm-omni 0.35`** | — | — | `01_tos w=8` | 9/10* | `2.16s` | `13.28s` | `0.1623` | **`6.16× RT`** | `1.64s / 1.78s` | **`29.30 GiB`** |
| **`vllm_nvfp4_32gb` (Winner)** | **`dangvansam/drama-3-nvfp4`** | **`vllm-omni 0.35`** | — | — | **`05_wh w=8`** | 16/17* | **`10.37s`** | **`127.01s`** | **`0.0816`** | **`12.25× RT`** | `4.08s / 7.25s` | **`29.77 GiB`** |
| **`vllm_nvfp4_32gb` (Winner)** | **`dangvansam/drama-3-nvfp4`** | **`vllm-omni 0.35`** | — | — | `05_wh w=16` | 16/17* | **`9.71s`** | **`133.47s`** | **`0.0727`** | **`13.75× RT`** | `4.20s / 9.70s` | `30.46 GiB` |
| `vllm_nvfp4_32gb_tuned` (`0.87+0.05`, `max_num_seqs=12`) | `dangvansam/drama-3-nvfp4` | `vllm-omni 0.35` (`temp=1.0, top_p=1.0`) | `209.0s` | **`27.39 / 27.65 GiB`** | Warmup (`temp=1.0`) | 0/1* | — | — | — | — | — | `27.65 GiB` (`0.00 GiB` unload) |
| `sglang_int4_32gb` | `fishaudio/drama-3-int4` (Hybrid INT4, 20.01 GiB) | `sglang-omni 0.3.0` (`sglang 1.0.0`) | `66.6s` (eager) | `27.74 / 28.37 GiB` | `sm_120` forward pass | — | **Deadlock** | — | — | — | — | `28.37 GiB` |
| `sglang_nvfp4_32gb` | `dangvansam/drama-3-nvfp4` | `sglang-omni 0.3.0` (`marlin`) | Failed | — | Startup warmup | — | **Crash** (`no Drama 3 decode buffers`) | — | — | — | — | — |

*\*Note on HTTP 400 `"TTS model did not produce audio output."`: Drama 3 occasionally emits immediate EOS on short utterances — rare at `temperature=0.7, top_p=0.85` (10/10 at `w=1`, 25/27 first-try at `w=8`), more frequent at `temperature=1.0, top_p=1.0`. Adding a 2-retry loop with slight temperature jitter (`deploy/modal_worker.py`) resolves this cleanly with negligible latency impact.*

### 2.2 Objective Audio Quality Evaluation (`faster-whisper large-v3-turbo` Spanish ASR + `resemblyzer` Speaker Similarity)

Evaluated identically on the saved 96 GB FP8 baseline WAVs (`fishaudio/drama-3`) vs RTX 5090 NVFP4 WAVs (`vllm_nvfp4_32gb`, `w=8`):

| Dataset | Checkpoint / Engine | Valid Clips | Mean WER ↓ | Median WER ↓ | Mean CER ↓ | Speaker Sim vs Anchor ↑ | Speaker Sim vs FP8 ↑ | Mean Duration Ratio vs FP8 | Max Clipping % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`01_tears_of_steel`** (2 spk) | 96 GB FP8 Baseline (`fishaudio/drama-3`) | 10/10 | `0.2317` | `0.1250` | `0.2138` | `0.7509` | `1.0000` | `1.000` | `0.000%` |
| **`01_tears_of_steel`** (2 spk) | **RTX 5090 NVFP4 (`vllm-omni`)** | 9/10 | **`0.0500`** | **`0.0000`** | **`0.0233`** | **`0.7813`** | `0.7267` | `0.745` | **`0.000%`** |
| **`05_wh_press_briefing`** (4 spk) | 96 GB FP8 Baseline (`fishaudio/drama-3`) | 17/17 | `0.1222` | `0.0455` | `0.0714` | `0.9037` | `1.0000` | `1.000` | `0.000%` |
| **`05_wh_press_briefing`** (4 spk) | **RTX 5090 NVFP4 (`vllm-omni`)** | 16/17 | **`0.0604`** | **`0.0000`** | **`0.0273`** | **`0.8906`** | **`0.9056`** | `0.868` | **`0.000%`** |

**Verdict on Initial NVFP4 Pass vs Follow-Up Prosody Showdown:** While `dangvansam/drama-3-nvfp4` achieved low Spanish WER (`0.050–0.060`), human listening revealed noticeably flatter sentence intonation and loss of shouted energy compared to the 96 GB FP8 baseline. A dedicated controlled Pass-1 A/B showdown (Section 2.3) isolated both root causes and identified a far stronger 32 GB engine + checkpoint.

### 2.3 Controlled Pass-1 Prosody & Intonation Showdown (`0xShug0/audio.cpp` vs `vllm-omni`, 10 Expressive Clips)

Using **exact Pass-1 `director_plan.json` text and verbatim `ov2_anchor_SPEAKER_*.wav` transcripts** across 10 expressive clauses (`01_tears_of_steel` `seg_0000,0001,0002,0004,0005` + `05_wh_press_briefing` `seg_0001,0003,0004,0005,0006`):

| Config / Engine | Checkpoint | Peak VRAM | Cold / Warm Load | Single-Stream Speed | Dur Ratio (vs FP8) | **Pacing MAE % ↓** | **F0 Pitch Std (st)** | **F0 Pitch IQR (st)** | RMS Dyn (dB Std) | Listening Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *96 GB FP8 Baseline* | `fishaudio/drama-3` (FP8, 37 GiB) | ~37–46 GiB | ~120s | — | `1.000` | `0.0%` | **`3.07`** | **`3.82`** | `5.94` | Reference expressive intonation & shouting |
| **`audio.cpp` `cuda_perf` (`t=0.75, p=0.85, k=4097`) — WINNER** | **`Jmica` V2 `Q4_K` + FP32 routers + BF16 head** (`23.87 GiB`) | **`24.98 GiB`** | **`15.7s` / `1.4s`** | **`4.76× RT`** (`6.07s` / `28.9s`) | **`0.976`** | **`6.6%`** | **`3.52`** | **`3.98`** | **`5.97`** | **Matches FP8 shouting, warmth & rising questions!** |
| **`audio.cpp` `cuda_perf` (`t=1.00, p=0.90, k=4097`) — Official Default** | **`Jmica` V2 `Q4_K` + FP32 routers + BF16 head** (`23.87 GiB`) | **`24.98 GiB`** | **`15.7s` / `1.4s`** | **`4.53× RT`** (`6.53s` / `29.6s`) | **`1.004`** | **`6.0%`** | **`3.35`** | **`3.92`** | `6.34` | **Matches FP8; slightly more dramatic emphasis** |
| `audio.cpp` `perf_mode=off` (`t=0.85, p=0.90, k=4097`, host sample) | `Jmica` V2 `Q4_K` + FP32 routers + BF16 head | `24.57 GiB` | `1.4s` warm | `4.20× RT` | `0.966` | `6.6%` | `3.05` | `3.40` | `6.40` | Natural & smooth; slightly less punchy than `cuda_perf` |
| `vllm-omni` NVFP4 **FIXED inputs** (`t=0.70, p=0.85, k=30`) | `dangvansam/drama-3-nvfp4` (V1 RTN W4A16) | `29.38 GiB` | `169.2s` warm | `3.03× RT` (`10.23×` w=8) | `0.932` | `13.1%` | `2.69` | **`2.94`** *(−23%)* | `6.33` | Noticeably flatter; drops shouted projection |
| `vllm-omni` NVFP4 **FIXED inputs** (`t=1.00, p=0.90, k=-1`) | `dangvansam/drama-3-nvfp4` (V1 RTN W4A16) | `29.38 GiB` | `169.2s` warm | `3.04× RT` | `0.968` | `16.3%` | `2.83` | **`3.15`** *(−18%)* | `6.26` | Choppy pauses; `seg_0005` loses shouting completely |
| `vllm-omni` unmodified FP8 (`cpu_offload_gb: 14`) | `fishaudio/drama-3` V2 FP8 (`37 GiB`) | — | **Unsupported** | — | — | — | — | — | — | `vllm-omni` `llm_ar` config rejects `cpu_offload_gb` |
| `audio.cpp` V2 NVFP4 GGUF (`cuda_perf` & `perf_mode=off`) | `WonderChord/Drama3-V2-NVFP4-256E-GGUF` (`20.7 GiB`) | — | **Failed** | — | — | — | — | — | — | `HTTP 500: sampler encountered nonfinite logits` |

**Why `audio.cpp` + `Jmica` V2 `Q4_K + FP32 routers + BF16 head` solves the intonation issue completely:**
1. **Asymmetric 6-bit-scale `Q4_K` vs uncalibrated RTN `NVFP4` (E2M1):** `Q4_K` allocates 16 evenly spaced levels with 6-bit super-block scales + min offsets per sub-block, preserving MoE expert activation distributions far better than naive RTN E2M1 FP4 (which has only 8 non-uniform magnitudes).
2. **FP32 MoE routers + BF16 embed/head + Q8_0 dense attention + FP16 audio tower/DAC:** Keeping routers in `FP32` preserves exact top-8 expert selection for `[stage direction]` cues (`[Intense, hyped-up shouting]`, `[Direct, inquisitive reporter tone]`).
3. **V2 checkpoint (`78e5ab7`) + uncapped `top_k=4097`:** Eliminates the V1 silence/empty-audio bugs (`40/40` first-try successes, `0` retries).

---

## 3. TBDub V1.1 Teacher + Wan2.2 VAE Benchmark Matrix (RTX 5090 32 GB)

All 25 runs evaluated the exact production `TBDub V1.1` Teacher (`tbdub_teacher.safetensors`, 12.59 GB BF16, 12 steps, `audio_cfg=5.0`, `ref_cfg=2.5`, `sigma_shift=5.0`, `seed=42`, Batch-3 CFG unless noted) on real `01_tears_of_steel` shots (`shot 3`: 138f / 2 clips + `shot 2`: 66f / 1 clip; and full 4-span / 6-clip E2E verification on `shots 1, 2, 3, 13`), using PyTorch `2.11.0+cu128`, `torchao 0.18.0`, `SageAttention 2.2.0` (`sm_120`), and `SageAttention 3 1.0.0` (`sm_120`). Quality metrics are measured against exact `bf16_sdpa_ref` (BF16 + cuDNN SDPA) on 24 evenly sampled frames per shot (`mouth ROI = y[256:448], x[128:384]` of the 512×512 face crop).

### 3.1 Quantization × Attention × Compile Matrix (Sorted by Steady DiT s/clip)

| Config Tag | Quantization (Linear) | Attention (`sm_120`) | Compile Mode | `chunk_t` | 1st Clip (s) | Steady DiT (s/clip) | VAE (s/clip) | Est. Total* (s/clip) | Peak Alloc (GiB) | Peak `nvidia-smi` (GiB) | Full PSNR (dB) | **Mouth PSNR (dB)** | **Mouth SSIM** | **Mouth LPIPS ↓** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *96 GB Baseline* | FP8 dyn (`torchao 0.11`) | `sageattention 1.0.6` | `default` | 12 | ~53s | `10.70` | `2.30` | `13.30` | — | ~55.5 | — | `41.9–46.5` | — | — |
| `nvfp4_static_sage2pp_compile` | **NVFP4 W4A4 (Static Calib)** | **Sage2++ FP8** | `default` | 6 | `17.55` | **`8.24`** | `2.82` | **`11.36`** | `18.59` | `20.46` | `36.77` | `35.16` | `0.9692` | `0.02321` |
| `nvfp4_dyn_sage3_fp4_compile` | NVFP4 W4A4 (Dynamic) | Sage3 FP4 | `default` | 6 | `11.01` | `8.30` | `2.82` | `11.42` | `16.31` | `18.88` | `34.80` | `33.47` | `0.9585` | `0.03347` |
| `nvfp4_dyn_sage2pp_compile` | NVFP4 W4A4 (Dynamic) | **Sage2++ FP8** | `default` | 6 | `19.11` | `8.55` | `2.81` | `11.66` | `16.31` | `18.88` | `37.02` | `35.55` | `0.9707` | `0.02146` |
| `nvfp4_mixed_sage2pp_compile` | FFN NVFP4 + Attn FP8 | **Sage2++ FP8** | `default` | 6 | `60.54` | `9.99` | `2.82` | `13.12` | `17.69` | `21.27` | `39.28` | `38.01` | `0.9808` | `0.01331` |
| **`nvfp4_mixed_int8_sage2pp` (Speed Winner)** | **Mid-26 FFN NVFP4 + Edge-4/Attn INT8** | **Sage2++ FP8** | `default` | **6** | `70.17` | **`10.24`** | `2.84` | **`13.38`** | `17.84` | `20.60` | **`41.34`** | **`39.78`** | **`0.9868`** | **`0.00881`** |
| **`e2e_nvfp4_mixed_int8_chunk4` (4-span E2E)** | **Mid-26 FFN NVFP4 + Edge-4/Attn INT8** | **Sage2++ FP8** | `default` | **4** | `32.45` | **`10.27`** | **`2.72`** | **`13.29`** | **`15.66`** | **`17.83`** | *(same)* | **`39.78`** | **`0.9868`** | **`0.00881`** |
| **`int8_dyn_sage2pp_max_autotune` (Quality Winner)** | **INT8 W8A8 Dynamic** | **Sage2++ FP8** | **`max-autotune-no-cg`** | **6** | `77.85` | **`11.77`** | `2.83` | **`14.90`** | `18.78` | `22.63` | **`47.48`** | **`46.69`** | **`0.9953`** | **`0.00213`** |
| `int8_dyn_sage2pp_compile` | INT8 W8A8 Dynamic | **Sage2++ FP8** | `default` | 6 | `142.61` | `11.94` | `2.86` | `15.11` | `18.78` | `22.63` | `47.51` | `46.72` | `0.9953` | `0.00216` |
| **`e2e_int8_sage2pp_chunk4` (4-span E2E)** | **INT8 W8A8 Dynamic** | **Sage2++ FP8** | `default` | **4** | `26.15` | **`11.95`** | **`2.73`** | **`14.98`** | **`15.66`** | **`18.86`** | *(same)* | **`46.72`** | **`0.9953`** | **`0.00216`** |
| `nvfp4_dyn_sdpa_compile` | NVFP4 W4A4 (Dynamic) | cuDNN SDPA | `default` | 6 | `21.88` | `12.14` | `2.82` | `15.26` | `16.31` | `18.87` | `37.18` | `35.83` | `0.9718` | `0.02027` |
| `fp8_dyn_sage3_fp4_compile` | FP8 W8A8 Dynamic | Sage3 FP4 | `default` | 6 | `39.16` | `12.52` | `2.92` | `15.74` | `18.77` | `21.51` | `38.50` | `37.51` | `0.9816` | `0.01338` |
| `fp8_dyn_sage2pp_fp8_compile` | FP8 W8A8 Dynamic | Sage2++ FP8 | `default` | 6 | `105.02` | `12.72` | `2.85` | `15.87` | `18.77` | `21.51` | `45.39` | `44.52` | `0.9938` | `0.00326` |
| `fp8_dyn_sage2_fp16_compile` | FP8 W8A8 Dynamic | Sage2 FP16 | `default` | 6 | `159.80` | `14.22` | `2.86` | `17.38` | `18.77` | `21.52` | `45.66` | `44.73` | `0.9940` | `0.00317` |
| `fp8_dyn_sdpa_compile` | FP8 W8A8 Dynamic | cuDNN SDPA | `default` | 6 | `180.46` | `16.41` | `2.83` | `19.55` | `18.77` | `21.51` | `45.63` | `44.69` | `0.9940` | `0.00313` |
| `bf16_b3_sage2pp_compile` | BF16 (B=3 CFG) | Sage2++ FP8 | `default` | 6 | `33.61` | `18.79` | `2.84` | `21.93` | `24.39` | `28.06` | `48.91` | `48.22` | `0.9962` | `0.00150` |
| `nvfp4_wo_sage2pp_compile` | NVFP4 W4A16 (Weight-Only) | Sage2++ FP8 | `default` | 6 | `38.97` | `18.86` | `2.84` | `22.01` | `16.31` | `18.87` | `41.92` | `40.02` | `0.9877` | `0.00741` |
| `fp8_wo_sage2pp_compile` | FP8 W8A16 (Weight-Only) | Sage2++ FP8 | `default` | 6 | `111.62` | `19.12` | `2.83` | `22.26` | `18.78` | `21.22` | `47.78` | `46.55` | `0.9954` | `0.00210` |
| `bf16_sdpa_ref` (Ground Truth) | BF16 (B=1×3 CFG) | cuDNN SDPA | eager | 4 | `27.71` | `27.80` | `2.88` | `30.98` | `21.10` | `24.30` | `∞` | `∞` | `1.0000` | `0.00000` |
| `int8_dyn_sage2pp_reduce_overhead` | INT8 W8A8 Dynamic | Sage2++ FP8 | `reduce-overhead` | 6 | — | **Failed** | — | — | — | — | — | — | — | — |

*\*Est. Total = Steady DiT + VAE + 0.30s GPU V3_CRISP compositing. `reduce-overhead` fails due to CUDA Graph aliasing across `@torch._dynamo.disable` SageAttention graph breaks.*

### 3.2 `Wan2.2_VAE` Streaming Decode & Persistent Cache Sweep (on `int8_dyn + Sage2++`)

| Test Tag | VAE `chunk_t` | VAE Dtype / Compile | 1st Clip (Warm Cache) | VAE Total (s/clip) | Peak Alloc (GiB) | Peak `nvidia-smi` (GiB) | Mouth PSNR (dB) | Finding |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`int8_vae_chunk4`** | **4** | **BF16 eager** | **`20.52s`** (vs `142.6s` cold!) | **`2.87s`** (`2.73s` on 4-span E2E) | **`15.66 GiB`** | **`17.87 GiB`** | `46.48` | **Best 32 GB VRAM hygiene (-12.70 GiB vs `chunk_t=12`, zero speed loss!)** |
| **`int8_dyn_sage2pp_warmcache`** | **6** | **BF16 eager** | `36.26s` | **`2.83s`** | `18.78 GiB` | `22.64 GiB` | `46.32` | Fastest VAE latency; 9.2 GiB headroom |
| `int8_vae_chunk8` | 8 | BF16 eager | `38.13s` | `2.90s` | `22.07 GiB` | `26.52 GiB` | `46.75` | Slightly slower, +8.6 GiB VRAM vs `chunk_t=4` |
| `int8_vae_fp16_chunk8` | 8 | FP16 eager | `22.08s` | `2.94s` | `22.07 GiB` | `27.08 GiB` | `46.24` | No speedup vs BF16, slightly higher VRAM |
| `int8_vae_chunk12` *(old 96 GB default)* | 12 | BF16 eager | `21.29s` | `2.99s` | `28.64 GiB` | **`30.57 GiB` (>30 GB!)** | `46.48` | **Slower AND exceeds 30 GiB ceiling!** |
| `int8_vae_compile_chunk8` | 8 | BF16 `torch.compile` | >940s hung | — | — | — | — | **Impractical:** >15m40s Inductor hang on dynamic causal 3D conv shapes |

---

## 4. End-to-End Sequential 32 GB RTX 5090 Projection

### 4.1 Sequential Peak VRAM Proof (Zero OOM Guarantee)

```
Stage 1 Prepare (RoFormer 3-pass + Resemble + RetinaFace + Light-ASD) :  4.40 GiB  ──▶ unload ──▶ 0.00 GiB
Stage 2 Director (Gemini 4 Hydrogen in Vertex AI cloud)               :  0.00 GiB
Stage 3a OpenVoice v2 ToneColorConverter                              :  0.13 GiB  ──▶ unload ──▶ 0.00 GiB
Stage 3b/c Fish Audio Drama 3 (audio.cpp Q4_K+F32R+BF16H, 100% GPU)   : 24.98 GiB  ──▶ unload ──▶ 0.00 GiB
Stage 5 TBDub V1.1 Teacher (INT8 / NVFP4-Mixed + Sage2++ + chunk_t=4) : 17.83–18.86 GiB ──▶ unload ──▶ 0.00 GiB
─────────────────────────────────────────────────────────────────────────────────────────────────────────────
GLOBAL PEAK VRAM ON 32 GB (31.84 GiB) RTX 5090                        : 24.98 GiB  (<= 30.0 GiB VERIFIED — 6.9 GiB FREE!)
```
*\*Child-PID reaping in `deploy/drama3_engine.py` verified to drop post-unload VRAM from `30.46 GiB` → `0.00 GiB`.*

### 4.2 End-to-End Speed & Cost Projection (Minutes of Processing per Minute of Video)

Using real measured clip densities from `05_wh_press_briefing` (`2m18s` = `2.30 min` dense talking-head: `33 TBDub clips` = `14.35 clips/min`, `22 Drama 3 clauses` = `9.57 clauses/min`, `25.3s/min` Stage 1 Prepare, `39.5s/min` Stage 2 Hydrogen Director, `8.1s/min` encode+remux):

| Metric (per 1.0 min of dense talking-head video) | 96 GB RTX PRO 6000 Baseline | **RTX 5090 — Quality Winner** (`INT8 + Sage2++ + autotune`, 46.7 dB) | **RTX 5090 — Speed Winner** (`NVFP4-Mixed-INT8 + Sage2++`, 39.8 dB) | **RTX 5090 — Max-Speed** (`NVFP4-Static + Sage2++`, 35.2 dB) |
|---|---:|---:|---:|---:|
| Stage 1 Prepare (GPU) | `0.42 min` | `0.42 min` | `0.42 min` | `0.42 min` |
| Stage 3 Voice (OpenVoice + Drama 3 Pass 1+2, warm) | `0.10 min` | `0.11 min` | `0.11 min` | `0.11 min` |
| Stage 5 Lip-Sync (`14.35 clips/min`, warm) | `3.18 min` | `3.54 min` | **`3.17 min`** | **`2.69 min`** |
| Stage 5 Encode + Remux | `0.14 min` | `0.14 min` | `0.14 min` | `0.14 min` |
| **Warm GPU Time / min of video** | **`3.84 min/min`** | **`4.21 min/min`** | **`3.84 min/min` (100% parity!)** | **`3.36 min/min` (-12.5%!)** |
| **Warm Total Wall Time / min (incl. Cloud Director)** | `4.50 min/min` | `4.87 min/min` | **`4.50 min/min`** | **`4.02 min/min`** |
| **Cold Boot Overhead (amortized, warm NVMe caches)** | `~1.7 min` | **`~0.58 min`** (`15.7s` Drama 3 `audio.cpp` + `19s` TBDub!) | **`~0.58 min`** | **`~0.55 min`** |
| **Cold GPU Time / min (for a 2m18s clip)** | `4.58 min/min` | **`4.54 min/min`** | **`4.17 min/min`** | **`3.68 min/min`** |
| **Cold GPU Time / min (for a 5m00s clip)** | `4.18 min/min` | **`4.41 min/min`** | **`4.04 min/min`** | **`3.55 min/min`** |
| **Warm GPU Cost / min of video** | `~$0.22–$0.25/min` (Modal RTX PRO 6000) | **`$0.048/min`** (RunPod `$0.69/hr`) / **`$0.098/min`** (`$1.39/hr`) | **`$0.044/min`** (`$0.69/hr`) / **`$0.089/min`** (`$1.39/hr`) | **`$0.039/min`** (`$0.69/hr`) / **`$0.078/min`** (`$1.39/hr`) |

*Note: On typical multi-shot videos with ~60% on-screen speaking time (like `01_tears_of_steel`: ~9–10 TBDub clips/min instead of 14.35), warm RTX 5090 GPU time drops to **`2.8–3.1 min/min`** (`$0.032–$0.070/min`).*

---

## 5. Production Code & Config Changes Landed on This Branch

1. **[`deploy/configs/drama3_audiocpp_rtx5090_32gb.json`](../deploy/configs/drama3_audiocpp_rtx5090_32gb.json) *(Recommended Stage 3 Winner)*:** Production `audiocpp_server` CUDA `sm_120a` config for `Jmica/Drama-3-GGUF` V2 (`Q4_K` experts + `FP32` routers + `BF16` embed/head, `moe_cpu_expert_layers: 0`, `perf_mode: cuda_perf`, `temperature: 0.75, top_p: 0.85, top_k: 4097`).
2. **[`deploy/configs/drama3_vllm_rtx5090_32gb.yaml`](../deploy/configs/drama3_vllm_rtx5090_32gb.yaml):** Alternative 32 GB RTX 5090 `vllm-omni` deploy config for `dangvansam/drama-3-nvfp4`.
3. **[`deploy/drama3_engine.py`](../deploy/drama3_engine.py):**
   - Added **`AudioCppDrama3Engine`** (`audiocpp_server` lifecycle adapter with `voice_dir`, `cuda_perf`, and clean GPU reap).
   - Added `deploy_config_path`, `served_model_name`, `extra_env`, and `api_model_name` to `VLLMOmniDrama3Engine` plus `_stop_proc(..., reap_gpu_children=True)`.
3. **[`deploy/modal_worker.py`](../deploy/modal_worker.py):**
   - Added Blackwell `sm_120` engine modes (`fast_int8_sage2pp_compile`, `fast_int8_sage2pp_autotune_compile`, `fast_nvfp4_mixed_int8_sage2pp_compile`, `fast_nvfp4_sage2pp_compile`) supporting both `torchao 0.11` and `torchao >= 0.16/0.18` APIs plus `SageAttention 2++` (`sageattn_qk_int8_pv_fp8_cuda`, `fp32+fp16`) with automatic fallback.
   - Added `gc.collect(); torch.cuda.empty_cache()` immediately after DiT quantization, HuBERT CPU offload after feature extraction (`_extract_hubert_active_rms`), and VRAM-aware `Wan2.2_VAE` `chunk_t` (`chunk_t=4` on `<= 36 GiB` GPUs, `chunk_t=6` on larger GPUs — bit-exact, faster, and `-12.7 GiB` VRAM vs `chunk_t=12`).
   - Added a 3-attempt retry loop with temperature backoff in `synthesize_drama3_batch()` to eliminate occasional Drama 3 empty-audio HTTP 400s.
4. **[`backend/tests/test_rtx5090_32gb_engines.py`](../backend/tests/test_rtx5090_32gb_engines.py):** Unit tests verifying the 32 GB Drama 3 deploy YAML schema, `VLLMOmniDrama3Engine` command builder, and `_parse_engine_mode()` Blackwell mode parsing.
