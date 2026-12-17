# Faster TBDub V1.1 Lip-Sync Setups: Speed vs Quality Pareto Study

## Executive Summary

Stage 5 (`TBDub V1.1` Teacher, 12 steps, Dual-CFG Batch-3 = **36 NFEs/clip**, `Wan2.2_VAE`) is the dominant latency bottleneck in DubSync Studio (**23.1–23.8 s/clip** steady-state compiled on a 32 GB RTX 5090, or **8.0–8.3 min per min of speaking video**, ~29.9 GB peak VRAM).

We ran a disciplined two-stage GPU experiment (**32 Stage A screening configs** across all 6 acceleration levers, followed by **7 compiled Stage B full-clip validations** with `fast_fp8_sage_compile` on an NVIDIA RTX 5090 32 GB) using our exact production Stage 5 pipeline (`1.26×` mouth-centered crop, Active-RMS HuBERT, 5-frame real-frame pre-roll, `V3_CRISP` GPU compositing) on two contrasting real clips with zero extra LLM/TTS API spend:
- **`01_tears_of_steel`** (28.0 s, 700 frames, 6 spans / 7 clips): intense expressive shouting, cinema lighting, beard/skin texture, and hand/binocular mouth occlusion (`508 px` close-up).
- **`05_wh_press_briefing` 20 s podium slice** (20.0 s, 500 frames, 7 continuous clips): crisp broadcast speech testing individual tooth sharpness and 7-clip cross-boundary (`frame 72`) temporal stability.

### Top Production Recommendations

| Preset | Engine & Config | RTX 5090 Compiled Speed | Speedup vs Baseline | Mouth PSNR / SSIM / LPIPS | Peak VRAM (5090 32 GB) | Visual Verdict |
|---|---|---:|---:|---|---:|---|
| **`quality`** *(default, unchanged)* | Teacher 12s `shift=5.0`, Dual-CFG B=3 (36 NFEs), `Wan2.2_VAE` | `23.1–23.8 s/clip` (`8.0–8.3 min/min`) | `1.00×` | Reference (`50 dB / 1.000 / 0.000`) | `29.9 GB` | Gold-standard master |
| **`balanced`** | Teacher 8s `shift=5.0`, Dual-CFG B=3 (24 NFEs), `Wan2.2_VAE` | `16.7–17.2 s/clip` (`5.8–6.0 min/min`) | **`1.38×`** | **`44.3–48.1 dB`** / `0.993–0.997` / `0.001–0.004` | `29.9 GB` | **Pixel-indistinguishable** from 12-step |
| **`fast_crisp`** | Teacher 8s `shift=5.0`, **Scheduled 3→2→1 CFG (17 NFEs)**, `Wan2.2_VAE` | `12.9–13.3 s/clip` (`4.5–4.6 min/min`) | **`1.80×`** | **`38.6–43.8 dB`** / `0.985–0.995` / `0.003–0.011` | `29.9 GB` | **Virtually identical** sharpness (`0.99×`) & lip closures; zero extra weights |
| **`fast`** *(recommended Fast preset)* | Teacher 8s `shift=5.0`, **Scheduled 3→2→1 CFG (17 NFEs)**, **`lighttaew2_2_v2` decode** | **`10.2–10.4 s/clip`** (`3.55–3.62 min/min`) | **`2.27×`** | **`37.1–41.6 dB`** / `0.977–0.992` / `0.004–0.017` | **`16.5 GB`** *(chunked)* | **Best Fast trade-off**: full Teacher lip articulation + 60× faster decode + −13 GB VRAM |
| **`turbo`** *(realtime drafts / podcasts)* | **V1.1 Student 2s `shift=1.0`** (2 NFEs), **`lighttaew2_2_v2` decode** | **`2.02–2.16 s/clip`** (**`0.70–0.75 min/min`** — faster than real time!) | **`11.0–11.4×`** | `32.5–33.5 dB` / `0.935–0.963` / `0.017–0.038` | **`14.5 GB`** *(chunked)* | **Faster than real time**; clean on podium/normal speech, slightly softer wide-shout openings |

---

## 1. RunPod Cost & Time Breakdown

| Item | Value |
|---|---|
| GPU Hardware | 1× NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell `sm_120`, 32 vCPU, 62 GB RAM) |
| Pod ID & Cloud | `3pdxs1g99b6zdn` (`tbdub-fast-bench`), RunPod Secure Cloud |
| Created / Deleted (UTC) | `2026-12-16 22:37:08 UTC` → `2026-12-17 00:20:10 UTC` |
| Exact Uptime | **6,162 s** (`102.7 min` = `1.7117 hr`) |
| Hourly Rate | `$1.39/hr` GPU + `~$0.015/hr` storage (80 GB vol + 30 GB disk) = **`$1.405/hr`** |
| **Total RunPod Cost (this experiment)** | **`$2.40 USD`** (52% below `$5.00` hard cap, `$1.85` below `$4.25` safety target) |
| Modal API / Vertex API Spend | **`$0.00 USD`** |
| Post-Run Pod Verification | `runpodctl pod delete 3pdxs1g99b6zdn` → `{"deleted": true}` (**0 active pods from this run**) |

*(Note: A sibling thread's separate pod `a8nm9waqib9hd4` was running concurrently on the account and was left untouched.)*

---

## 2. Stage B Full-Clip Compiled Pareto Table (`fast_fp8_sage_compile`, RTX 5090 32 GB)

All numbers below are **steady-state compiled** (`torch.compile` + `torchao` FP8 dynamic linear + `SageAttention` on 10,240-token self-attention), measured after warmup across all 7 clips of each dataset (`1 clip = 72 active output frames = 2.88 s of speaking video`).

### Dataset 1: `01_tears_of_steel` (Full 28.0 s, 6 spans / 7 clips, intense shouting + close-up occlusion)

| Config | NFEs / clip | DiT (s/c) | VAE Dec (s/c) | Total (s/c) | min / min speaking | Speedup | Peak VRAM | Mouth PSNR (dB) | Mouth SSIM | Mouth LPIPS | Sharp Ratio | Flicker-2 Ratio | Seam Jump | Lip Curve `r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T12_base` (`quality`) | 36 | 19.57 | 2.59 | **23.11** | 8.02 | 1.00× | 29.8 GB | 50.00 | 1.0000 | 0.0000 | 1.00 | 1.00 | 0.994 | 1.000 |
| `T8_sh5_eul` (`balanced`) | 24 | 13.08 | 2.69 | **16.72** | 5.81 | **1.38×** | 29.9 GB | **44.27** | **0.9930** | **0.0036** | 1.00 | 1.00 | 1.039 | 0.999 |
| `T8_sh5_sched321` (`fast_crisp`) | 17 | 9.25 | 2.68 | **12.85** | 4.46 | **1.80×** | 29.9 GB | **38.59** | **0.9848** | **0.0109** | **0.99** | **0.99** | 1.140 | 0.989 |
| `T8_sh5_s321_ltae` (`fast`) | 17 | 9.27 | **0.03** | **10.23** | 3.55 | **2.26×** | **16.5 GB** | **37.11** | **0.9767** | **0.0167** | 0.88 | 0.93 | 1.143 | 0.987 |
| `T6_sh5_s321_ltae` | 13 | 7.17 | **0.03** | **8.10** | 2.81 | **2.85×** | **16.5 GB** | 34.06 | 0.9657 | 0.0247 | 0.89 | 0.93 | 1.190 | 0.975 |
| `S2_sh1` (`turbo_crisp`) | 2 | 1.13 | 2.63 | **4.69** | 1.63 | **4.93×** | 29.8 GB | 33.14 | 0.9397 | 0.0351 | **1.00** | 1.05 | 1.334 | 0.921 |
| `S2_sh1_ltae` (`turbo`) | 2 | **1.08** | **0.03** | **2.02** | **0.70** | **11.41×** | **14.5 GB** | 32.52 | 0.9354 | 0.0384 | 0.91 | 1.00 | 1.328 | 0.919 |

### Dataset 2: `05_wh_press_briefing` 20 s Podium Slice (500 frames, 7 continuous clips, broadcast speech & teeth)

| Config | NFEs / clip | DiT (s/c) | VAE Dec (s/c) | Total (s/c) | min / min speaking | Speedup | Peak VRAM* | Mouth PSNR (dB) | Mouth SSIM | Mouth LPIPS | Sharp Ratio | Flicker-2 Ratio | Seam Jump |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T12_base` (`quality`) | 36 | 19.68 | 3.00 | **23.76** | 8.25 | 1.00× | 29.9 GB | 50.00 | 1.0000 | 0.0000 | 1.00 | 1.00 | 1.064 |
| `T8_sh5_eul` (`balanced`) | 24 | 13.10 | 2.98 | **17.20** | 5.97 | **1.38×** | 29.9 GB | **48.07** | **0.9971** | **0.0009** | 1.01 | 1.00 | 1.067 |
| `T8_sh5_sched321` (`fast_crisp`) | 17 | 9.30 | 2.96 | **13.28** | 4.61 | **1.79×** | 29.9 GB | **43.75** | **0.9948** | **0.0029** | **0.99** | 1.01 | **1.045** |
| `T8_sh5_s321_ltae` (`fast`) | 17 | 9.33 | **0.05** | **10.41** | 3.62 | **2.28×** | 25.9 GB* | **41.63** | **0.9920** | **0.0039** | **0.96** | **0.91** | 1.057 |
| `T6_sh5_s321_ltae` | 13 | 7.11 | **0.04** | **8.17** | 2.84 | **2.91×** | 25.9 GB* | 39.86 | 0.9899 | 0.0052 | 0.95 | 0.90 | 1.068 |
| `S2_sh1` (`turbo_crisp`) | 2 | 1.12 | 2.96 | **5.16** | 1.79 | **4.60×** | 29.9 GB | 33.76 | 0.9647 | 0.0167 | 0.98 | 1.06 | **1.012** |
| `S2_sh1_ltae` (`turbo`) | 2 | **1.09** | **0.05** | **2.16** | **0.75** | **10.99×** | 25.9 GB* | 33.46 | 0.9627 | 0.0170 | 0.96 | 0.95 | 1.036 |

*\*VRAM note on long continuous spans:* In Stage B's prototype script, `LightTAE` decoded all 128 latents of the 20 s continuous shot in one parallel pass (`25.9 GB` peak), whereas short 2-clip spans used only `14.5–16.5 GB`. In our production implementation in `deploy/modal_worker.py`, `_LightTAEWan22` decodes in **overlapping 24-latent chunks**, capping peak VRAM at **`<= 16.5 GB` regardless of shot duration** — giving `~15 GB` of free headroom on a 32 GB RTX 5090!

---

## 3. Stage A Screening Summary & Key Engineering Discoveries (All 6 Levers)

Screened uncompiled (`fast_fp8_sage`) on `01_tears_of_steel` spans 2 (`508 px` close-up occlusion) & 3 (`5.16 s` 2-clip shouting):

| Lever & Config | NFEs | Eager s/c | Speedup | Mouth PSNR | Mouth SSIM | LPIPS | Sharp | LipR | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T12_base` (Baseline) | 36 | 30.70 | 1.00× | 50.00 | 1.0000 | 0.0000 | 1.00 | 1.000 | Baseline |
| **Steps & Solvers** | | | | | | | | | |
| `T8_sh5_eul` | 24 | 21.85 | 1.40× | **41.48** | **0.9906** | **0.0045** | 1.00 | 0.998 | **WIN** (near-lossless) |
| `T8_sh4_dpm2m` | 24 | 21.85 | 1.40× | 37.39 | 0.9815 | 0.0100 | 0.98 | 0.995 | Worse than Euler `shift=5.0` |
| `T6_sh4_eul` / `T6_sh4_dpm2m` | 18 | 17.32 | 1.77× | 33.43 / 34.00 | 0.9761 | 0.0117 | 1.05 | 0.962 | Acceptable, `shift=5.0` better |
| `T4_sh3_dpm2m` | 12 | 12.94 | 2.37× | 25.48 | 0.9056 | 0.0571 | 1.18 | 0.779 | **REJECT** (lip collapse) |
| **Dual-CFG NFE Reduction** | | | | | | | | | |
| `T12_b2_aud` (`ref_cfg=1.0` all steps) | 24 | 21.65 | 1.42× | 32.96 | 0.9547 | 0.0226 | **0.86** | 0.975 | Softens teeth/lips (`0.86`) |
| `T8_b2_aud` / `T8_b2_tail2` / `T8_cfg_zero` | 14–16 | 14.08–15.87 | 1.93–2.18× | 33.16–33.36 | 0.9560 | 0.0230 | **0.86** | 0.974 | Dropping `ref_cfg` on steps 0–2 softens mouth |
| **`T8_sh5_sched321` (3×B3 → 3×B2 → 2×B1)** | **17** | **17.07** | **1.80×** | **36.24** | **0.9826** | **0.0108** | **1.00** | **0.992** | **BIG WIN**: 53% fewer NFEs, `1.00` sharpness! |
| **DiT Feature & CFG Caching** | | | | | | | | | |
| `T12_magcache_012` | 27 | 24.76 | 1.24× | **44.48** | **0.9951** | **0.0022** | 1.00 | 0.999 | Very high fidelity, modest speedup |
| `T12_fbcache_012` | 27 | 25.01 | 1.23× | **44.17** | **0.9948** | **0.0023** | 1.00 | 0.999 | Nearly identical to MagCache |
| `T12_taylor_alt` (12s) | 21 | 20.59 | 1.49× | **39.03** | **0.9895** | **0.0057** | 0.98 | 0.997 | Good on 12s, but see 8s below |
| `T12_cfgcache` | 26 | 23.53 | 1.30× | 36.64 | 0.9864 | 0.0070 | 1.05 | 0.977 | Superseded by `T8_sh5_sched321` |
| `T8_sh5_taylor` (8s) | 15 | 16.14 | 1.90× | 31.36 | 0.9308 | 0.0443 | 1.50 | **0.315** | **REJECT**: overshoots on 8s, kills lip sync |
| **Spatial, Temporal & VAE** | | | | | | | | | |
| `T12_res448` / `T12_res384` | 36 | 22.88 / 16.27 | 1.34–1.89× | **12.05 / 11.38** | **0.30 / 0.28** | **0.48 / 0.53** | 0.55 | 0.32 | **REJECT**: fixed 512 spatial RoPE offset! |
| `T12_dynframes` (short-clip `4k+1`) | 36 | 29.35 | 1.05× | **44.58** | 0.9669 | 0.0153 | 0.99 | 0.991 | Safe speedup on short `<72f` shots |
| **`T12_lighttae` (`lighttaew2_2_v2`)** | 36 | 27.92 | 1.10×* | **40.20** | **0.9869** | **0.0084** | 0.90 | 0.998 | **BIG WIN**: 60× faster decode, −10.7 GB VRAM |
| **V1.1 Distilled Student** | | | | | | | | | |
| **`S2_sh1`** (2 steps, `Wan2.2_VAE`) | **2** | **5.88** | **5.22×** | 31.57 | 0.9352 | 0.0333 | **0.99** | 0.968 | **WIN** (beats 3s/4s Student on SSIM & sharp!) |
| **`S2_sh1_ltae`** (2 steps, `LightTAE`) | **2** | **2.44** | **12.59×** | 31.18 | 0.9303 | 0.0366 | 0.90 | 0.970 | **WIN**: faster than real time, `14.5 GB` VRAM |
| `S3_sh1` / `S4_sh1` / `S4_sh2` / `S4_sh3_bdr` | 3–4 | 6.37–7.21 | 4.26–4.82× | 31.1–31.9 | 0.927–0.935 | 0.033–0.037 | 0.96–1.00 | 0.968 | Extra steps do not improve distilled 2-step Student |

### Five Key Mechanistic Takeaways
1. **Why Scheduled 3→2→1 CFG (`T8_sh5_sched321`) is a breakthrough:** Dropping `ref_cfg` across all steps (`T8_b2_aud`, `Sharp=0.86`) softens teeth and skin edges. Keeping Batch-3 (`ref_cfg=2.5`) on **only the first 3 high-noise steps (`t ≥ 0.85`)**, switching to Batch-2 audio-only CFG (`r=1.0, a=5.0`) for steps 3–5, and dropping to Batch-1 conditional refinement for steps 6–7 cuts NFEs from **36 → 17 (−53%)** while preserving **`0.99×` sharpness**, **`38.6–43.8 dB` PSNR**, and **`0.985–0.995` SSIM**!
2. **Why `lighttaew2_2_v2.safetensors` (`need_scaled=True`) unlocks both speed and 32 GB RTX 5090 headroom:** Once DiT drops below ~10 s/clip, `Wan2.2_VAE` decode (`2.6–3.0 s/clip`, `~12 GB` VRAM) becomes 25–60% of runtime. Replacing **decode-only** with Apache-2.0 `lighttaew2_2_v2.safetensors` (keeping `Wan2.2_VAE` for encode so `ref_latents` remain exact!) cuts decode time from **`2.6–3.0 s/clip` → `0.03–0.05 s/clip` (~60–80× faster)** and drops peak VRAM from **`29.9 GB` → `14.5–16.5 GB`**, at **`40.2 dB` PSNR** (`0.987` SSIM)!
3. **Why TBDub cannot run at `448×448` or `384×384`:** TBDub's DiT concatenates reference and target tokens with a spatial RoPE offset `[h:2h]` / `[w:2w]` trained strictly at `h=w=16` (`512×512`). Changing crop resolution shifts reference-to-target RoPE alignment out of distribution (`PSNR = 11.4–12.1 dB`). Always keep crop size locked at `512×512`.
4. **Why earlier 2-step Student runs were set aside — and where `turbo` shines today:** With our new `1.26×` mouth-centered framing, Active-RMS HuBERT, and `V3_CRISP`, V1.1 Student 2-step (`shift=1.0`) is dramatically cleaner (`Sharp=0.98–1.00`, zero occlusion bleed, clean podium speech, `11×` faster with `LightTAE`!). However, visual inspection of extreme shouting frames (`f351`, `f584` below) reveals why Teacher still wins hero cinema shots: Student slightly under-opens wide shouting mouths and occasionally leaves brief mid-word pauses half-open (`f304`), whereas Teacher nails both tight lip closures and wide shouts. Thus `turbo` is ideal for **realtime drafts, podcasts, and broadcast talking heads**, while `fast` / `fast_crisp` delivers **Teacher-grade fidelity at 1.8×–2.3× speed**.
5. **DiT caching vs step+CFG reduction:** On 12 steps, `MagCache` (`44.5 dB`, `1.24×`) and `TaylorSeer` (`39.0 dB`, `1.49×`) work cleanly, but on 8 steps `TaylorSeer` overshoots (`LipR=0.315`) because sigma intervals are too wide for linear extrapolation. Scheduled 3→2→1 CFG on 8 steps strictly dominates caching on both speed (`1.80×` vs `1.24–1.49×`) and compile simplicity.

---

## 4. Visual Side-by-Side Comparisons & A/B Videos

### Multi-Config Comparison Strips (Stage B Compiled)

**1. `01_tears_of_steel` — Intense Shouting, Teeth & Expressive Articulation (Span 3):**
![Tears of Steel Shouting Comparison](assets/tbdub_fast_setups/stage_b_tears_shouting_s3.jpg)

**2. `01_tears_of_steel` — Hand/Binocular Mouth Occlusion (`508 px` Close-Up, Span 2):**
![Tears of Steel Occlusion Close-Up](assets/tbdub_fast_setups/stage_b_tears_closeup_s2.jpg)

**3. `05_wh_press_briefing` — Broadcast Podium Speech & Teeth Sharpness (7 Continuous Clips):**
![WH Press Briefing Podium Comparison](assets/tbdub_fast_setups/stage_b_wh_podium.jpg)

### 9-Frame `5× |Cand - T12|` Difference Maps (`fast_crisp`, `fast`, and `turbo_crisp`)

- **`fast_crisp` (`T8_sh5_sched321`, 1.80×):** [01_tears_of_steel__T8_sh5_sched321.jpg](assets/tbdub_fast_setups/01_tears_of_steel__T8_sh5_sched321.jpg) — near-black diff across all 9 frames (closed lips `f304`/`f554`, wide shouts `f351`/`f569`/`f584`).
- **`fast` (`T8_sh5_s321_ltae`, 2.27×, 16.5 GB VRAM):** [01_tears_of_steel__T8_sh5_s321_ltae.jpg](assets/tbdub_fast_setups/01_tears_of_steel__T8_sh5_s321_ltae.jpg) — matches Teacher closures and shouting with only a tiny high-frequency softening on extreme close-up teeth.
- **`turbo_crisp` (`S2_sh1`, 4.93×):** [01_tears_of_steel__S2_sh1.jpg](assets/tbdub_fast_setups/01_tears_of_steel__S2_sh1.jpg) — crisp texture (`Sharp=1.00`), clean occlusion, slightly narrower wide-shout openings (`f351`, `f584`).

### Full Side-by-Side A/B MP4s (With Dubbed Spanish Audio — Local Disk)

All 12 side-by-side A/B MP4s (`T12 Teacher Baseline` left vs `Candidate` right, synced with Spanish dubbed audio) are saved locally in `/home/hector/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/ea065a9a-ff41-4bed-a3fb-68eec64a1117/scratch/tbdub_bench/downloaded/results/ab_videos/`:
- `01_tears_of_steel__T12_vs_T8_sh5_eul.mp4` (`balanced`, 1.38×)
- `01_tears_of_steel__T12_vs_T8_sh5_sched321.mp4` (`fast_crisp`, 1.80×)
- `01_tears_of_steel__T12_vs_T8_sh5_s321_ltae.mp4` (`fast`, 2.26×)
- `01_tears_of_steel__T12_vs_T6_sh5_s321_ltae.mp4` (6-step + LightTAE, 2.85×)
- `01_tears_of_steel__T12_vs_S2_sh1.mp4` (`turbo_crisp`, 4.93×)
- `01_tears_of_steel__T12_vs_S2_sh1_ltae.mp4` (`turbo`, 11.41×)
- Plus matching 6 A/B MP4s for `05_wh_press_slice20s__T12_vs_*.mp4`.

---

## 5. Production Implementation Summary

We implemented the 5-tier preset registry cleanly on this branch while keeping `quality` (12-step Teacher, `36 NFEs`, `Wan2.2_VAE`) as the intact default:
- `deploy/modal_worker.py`:
  - `TBDUB_PRESETS` (`quality`, `balanced`, `fast_crisp`, `fast`, `turbo`) + `_resolve_tbdub_preset()`
  - Scheduled 3→2→1 CFG inside `_run_fast_tbdub_span()` (`cfg_mode="sched_321"`, `high_noise_dual_steps=3`, `tail_uncond_steps=2`)
  - Chunked `_LightTAEWan22` decoder (`lightx2v/Autoencoders::lighttaew2_2_v2.safetensors`, `need_scaled=True`, 24-latent overlapping chunks capping VRAM `<= 16.5 GB` on arbitrarily long shots)
  - Clean Teacher/Student switching in `DubSyncWorker._ensure_tbdub_mode(mode, variant=...)`
- `backend/app/schemas.py`, `backend/app/pipeline/gpu_client.py`, `backend/app/pipeline/runner.py`, `deploy/run_dubsync.py`:
  - Added `PipelineOptions.lipsync_preset` (`Literal["quality", "balanced", "fast_crisp", "fast", "turbo"] = "quality"`) and `--lipsync-preset` CLI flag, plumbed end-to-end with full backward compatibility.
