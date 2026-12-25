# muse-glimmer-cuda

A bare-metal C++20/CUDA (`sm_120a`) inference server built specifically for **Meta Muse Glimmer 1.5 30B** on a single **16 GB consumer Blackwell GPU (`RTX 5070 Ti`)** and **32 GB DDR5 RAM** — alongside an active desktop compositor.

The server delivers full **4.00 bpw EXL3** model fidelity (`HQ-4.00bpw`, 6-bit `lm_head`), a **384K** context window, **`2.13–2.32×` speculative decoding**, **CPU-offloaded `ViT-G/14` vision**, and **persistent multi-session hot context** (`VRAM → DDR5 → NVMe/SSD`) with zero-config startup.

Rather than wrapping a general-purpose stack (PyTorch, `cuBLAS`/`cuBLASLt`, or `ggml-cuda`), every memory arena and hot GPU kernel is written or isolated in C++20/CUDA strictly for `sm_120a`. Stripping heavyweight frameworks eliminates hidden driver allocations, keeps the memory layout deterministic, and lets full 4-bit weights, a `384K` KV cache, and speculative decoding stay permanently resident on a 16 GB card.

## Why This Configuration (Maximum Quality on 16 GB VRAM + 32 GB RAM)

Fitting a dense 30B multimodal model into 16 GB VRAM and 32 GB RAM typically forces painful compromises — dropping to ~3 bpw weights, offloading `lm_head` to host RAM, capping context to 32K–64K, or dropping speculative decoding. This engine avoids all of them through four deliberate choices:

- **Full `4.00 bpw` decoder + `6-bit lm_head` in GDDR7 (`12.68 GiB`):** Placing the lossless `BF16` input embedding table (`embed_tokens`, `2.51 GiB`) in pinned host DDR5 and removing PyTorch/`cuBLASLt` lets all 52 decoder layers of **`Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`** plus the 6-bit output head stay on GPU. Even Meta's `Official NVFP4` checkpoint (`16.2 GiB` of weights alone) cannot fit on a 16 GB card.
- **Ultralight speculative decoding (`0.11 GiB`):** Dedicated draft models such as `DFlash-2` require `1.7–1.9 GiB` of VRAM, forcing the main model down to 3-bit precision. Instead, **`oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX`** (`117.6M`-parameter diffusion LoRA, quantized per-channel from `FP32` to `FP8 E4M3`) adds just `0.11 GiB` while accelerating decoding by more than **`2×`** with mathematically lossless verification.
- **Hybrid `384K` KV cache (`1.62 GiB` instead of `4.88 GiB` FP16):** Muse Glimmer 1.5 uses `39` local Sliding Window Attention (`SWA`, window `2048`) layers and only `13` global NoPE layers (`GQA 16:1`, 2 KV heads). Keeping all `39` SWA layers in lossless `FP16` ring buffers (`97.5 MiB`) and quantizing only the `13` global layers to `Asym-Int4Group32` (`1 560 MiB`) supports `384K` tokens inside `1.62 GiB` VRAM with exact long-context recall.
- **Zero-VRAM vision on CPU (`ViT-G/14`):** Image encoding runs purely on the host CPU with AVX-512 via statically linked `llama.cpp` `tools/mtmd` (`GGML_CUDA=OFF`, `~1.55 GiB` RAM, **`0 B` GPU VRAM**). Encoded BF16 image spans are injected directly before the shared `embed_norm` layer.

### Target Hardware & Memory Footprint

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti 16 GB GDDR7 (`GB203`, `sm_120`, 70 SMs, `48 MiB` L2, `896 GB/s` nominal / `853.8 GB/s` read-only / `764.7 GB/s` D2D, active desktop) |
| **Interconnect** | PCIe Gen 5 ×16 |
| **CPU** | AMD Ryzen 5 7600 (Zen 4, 6C/12T, up to `5.21 GHz`, full AVX-512 incl. `vbmi`, `vnni`, `bf16`) |
| **RAM** | 32 GB DDR5 EXPO (`29.7 GiB` OS-visible) |
| **OS / Toolchain** | Ubuntu 26.04.1 LTS (Linux `7.0.0`), Driver `595.112.07`, CUDA `13.1`, GCC `15.2.0`, CMake `4.2.3`, `libpcre2-8` `10.46` |

- **VRAM (`14.78 GiB` NVML / `15 130 MiB`, `14.85 GiB` budget):** `Weights 12.68 + KV 1.62 + Scratch 0.13 + SoloSpec 0.11 + CUDA ctx 0.23 GiB`
- **DDR5 Host RAM:** `2.57 GiB` pinned (`embed_tokens` + DMA ring) `+ ~1.55 GiB` vision encoder `+ 12.0 GiB` auto-sized pageable LRU prefix cache
- **NVMe/SSD L3 Cache:** auto-enabled persistent cache (auto-capped to free disk space, up to `32.0 GiB`)

## Quantization Quality (Upstream `HonkQuant` Benchmarks)

On a 16 GB card, **`HQ-4.00bpw`** delivers higher fidelity than Meta's larger `Official NVFP4` checkpoint — **`2.1×` lower mean KL divergence**, smaller perplexity drift, better long-context `Top-1` agreement, and **`77.5%` greedy `HumanEval`** (`1.3 pp` from the `50.5 GiB` `BF16` reference):

| Variant | Weights | Mean KLD ↓ | Med KLD ↓ | p90 / p99 KLD ↓ | PPL (Δ) ↓ | 2K / 16K Top-1 ↑ | 16K Mean KL ↓ | KV Q4_4 KL ↓ | HumanEval ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16` *(ref)* | `50.5 GiB` | — | — | — | `6.56` | `100.0% / 100.0%` | — | — | `78.8%` |
| **`HQ-4.00bpw`** *(used)* | **`12.7 GiB`** | **`0.0152`** | **`0.0045`** | **`0.0295 / 0.2040`** | **`6.61 (+0.73%)`** | **`97.9% / 95.4%`** | **`0.0139`** | **`0.0062`** | **`77.5%`** |
| `Official NVFP4` | `16.2 GiB` | `0.0321` | `0.0126` | `0.0681 / 0.3578` | `6.69 (+1.86%)` | `96.6% / 93.3%` | `0.0303` | `0.0148` | `76.3%` |

*Source:* [`Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw) (`exllamav3/eval/qbench.py` on `wikitext-2-raw-v1`, `eval2k`, `eval16k`, and greedy `HumanEval`). This engine matches stock `ExLlamaV3` within `0–1 ULP` per projection and `100/100` greedy tokens.

*Actual text-decoder EXL3 bitrate inventory (`13.597 GB` total weight payload):*
- `mlp.gate_proj` + `mlp.up_proj`: `52 × h3` (`3.5 bpw`, `6.047 GB`)
- `mlp.down_proj`: `44 × k5` + `8 × k4` (`4.187 GB`)
- `self_attn.{q,k,v,gate}_proj`: `39 × k4` + `13 × k5` (`1.601 GB`)
- `self_attn.o_proj`: `39 × k4` + `13 × k5` (`0.753 GB`)
- `lm_head`: `1 × k6` padded to `202 112` (`1.009 GB`)
- `embed_tokens`: lossless `BF16` in pinned host DDR5 (`2.505 GiB`)

## Measured Speed & End-to-End Performance

The active text-decoder weight payload (`13.597 GB`) sets a hard read-only GDDR7 transfer floor of **`15.93 ms/step`** at the RTX 5070 Ti's measured `853.8 GB/s` streaming read bandwidth (`1.258 ms/GiB`). Including trellis dequantization, Hadamard transforms, `52` transformer layers, `SoloSpec` LoRA, and `lm_head` Top-K sampling, a full speculative `M = 16` step executes in **`21.12–21.34 ms`** on short contexts (`~75%` of raw read-only silicon bandwidth end-to-end).

| Workload | Input (tok) | Output (tok) | Prefill / TTFT | Decode Speed | Step Time | GPU VRAM (NVML) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-Prompt Coding / Logic / JSON / Tools Panel (`6,2,8`) | `160–430` | `218–320` | `117 ms` | **`106.1 tok/s` avg** (`159.6` JSON) | `21.34 ms` | `14.78 GiB` |
| Short Code (C++20 ring buffer) | `178` | `256` | `117.5 ms` | **`100.4 tok/s`** | **`21.16 ms`** | `14.78 GiB` |
| Prefill `15K` | `14 985` | `42` | **`3 013 tok/s`** (`4.97 s`) | **`134.4 tok/s`** | `21.79 ms` | `14.78 GiB` |
| Warm `15K` Prefix Cache (DDR5) | `15 006` (`14 985` hit) | `32` | **`47.2 ms` TTFT** (`8.6 ms` restore) | **`109.4 tok/s`** | `21.79 ms` | `14.78 GiB` |
| Prefill `60K` | `59 532` | `37` | **`2 738 tok/s`** (`21.74 s`) | **`120.5 tok/s`** | `22.98 ms` | `14.78 GiB` |
| Warm `60K` Prefix Cache (DDR5) | `59 553` (`59 532` hit) | `32` | **`58.4 ms` TTFT** (`17.3 ms` restore) | **`103.7 tok/s`** | `22.99 ms` | `14.78 GiB` |
| Cold `193K` + 3-Key NIAH (`ALPHA`/`OMEGA`/`SIGMA`) | `193 224` | `62` | **`2 091 tok/s`** (`92.40 s`) | **`128.0 tok/s`** | `26.48 ms` | `14.78 GiB` |
| Cold-Restart `193K` SSD Resume | `193 269` (`193 224` hit) | `64` | **`257.7 ms` TTFT** (`124.0 ms` restore) | **`118.7 tok/s`** | `26.53 ms` | `14.78 GiB` |
| Cold `208K` + 3-Key NIAH (`ALPHA`/`OMEGA`/`SIGMA`) | `207 825` | `62` | **`2 041 tok/s`** (`101.83 s`) | **`126.3 tok/s`** | `26.84 ms` | `14.78 GiB` |
| Cold-Restart `208K` SSD Resume | `207 870` (`207 825` hit) | `128` | **`264.3 ms` TTFT** (`129.4 ms` restore) | `79.8 tok/s` | `26.97 ms` | `14.78 GiB` |
| Vision `448×448` (`256` img tok, CPU AVX-512) | `416` | `62` | `8.47 s` CPU + `149.2 ms` GPU | **`151.4 tok/s`** | `21.21 ms` | `14.78 GiB` |
| `250K` + Vision `1792×1792` (`4 096` img tok) | `249 873` | `97` | `224.2 s` CPU + GPU pass | **`85.2 tok/s`** | — | `14.78 GiB` |
| Stochastic (`top_k` `10..64`, `S=0` repack) | `159` | `21–44` | `119 ms` | **`99.2–110.8 tok/s`** | `21.3 ms` | `14.78 GiB` |

*Plain autoregressive baseline:* `45.7 tok/s` (`~21.9 ms/step`). With `SoloSpec` `M = 16` (`6,2,8` CUDA Graph), decoding reaches `106.1 tok/s` average across the 8-prompt panel and `151–160 tok/s` on structured JSON and visual descriptions.

*SoloSpec `M = 16` profile comparison (8-prompt panel, identical CUDA Graph size):*

| Profile `(V, S, D)` | Avg Speed | Weighted Speed | Mean Accept | Avg Step Time |
| --- | ---: | ---: | ---: | ---: |
| **`6,2,8`** *(default)* | **`106.11 tok/s`** | **`102.59 tok/s`** | **`2.263`** | **`21.34 ms`** |
| `5,4,7` | `105.25 tok/s` | `102.05 tok/s` | `2.251` | `21.39 ms` |
| `5,3,8` | `104.87 tok/s` | `101.62 tok/s` | `2.248` | `21.44 ms` |

## Multi-Session Hot Context (`VRAM → DDR5 → NVMe/SSD`)

Agentic workflows routinely run several independent sessions in parallel (multiple coding terminals, background research, interactive chat). Even though the GPU executes one request at a time, switching between sessions never triggers a cold prefill from token zero — every session's KV state flows automatically across three cache tiers:

1. **L1 — VRAM:** The most recent session stays live on GPU (`0 ms` restore on consecutive turns).
2. **L2 — DDR5 RAM (auto-sized LRU, `12.0 GiB` on 32 GB systems):** When another session takes the GPU, completed `512`-token global KV blocks (`2.03 MiB` each) plus a `1:1` SWA ring snapshot (`97.5 MiB`) indexed at exact `committed_len()` are copied through a `64 MiB` double-buffered pinned DMA ring overlapped with a persistent 3-thread CPU `CopyPool`. Returning to a warm session restores `60K` tokens in `17.3 ms` and `250K` tokens in `~69 ms` over PCIe Gen 5 ×16.
3. **L3 — Persistent NVMe/SSD (auto-enabled, up to `32.0 GiB`):** Blocks and end-of-turn SWA snapshots persist atomically (`0700`/`0600`) under a model and KV-layout fingerprint. Entries evicted from RAM spill to disk, and end-of-turn `.snp` writes run after the HTTP response / `[DONE]` frame is flushed to the client socket. Restarting the server restores `193K–208K` tokens from SSD in **`124–129 ms`** (`258–264 ms` TTFT) with zero cold recomputation.

**Correctness guarantees:** Single-pass `O(N)` 128-bit chained block hashing mixes `SHA-256` digests of raw image bytes so distinct images of identical resolution never collide. LRU promotion and refresh iterate blocks in descending order so prefix root block `0` always stays hottest and eviction trims only session tails. `SoloSpec` parameters are excluded from the cache fingerprint because `0 ULP` verifier isolation makes KV contents invariant to draft precision or profile. `--current-date` defaults to `none` so crossing midnight never invalidates cached prefixes.

## System Architecture

![System Architecture: Hardware Memory Map and Data Flow](assets/architecture.svg)

## Technical Deep Dive (`sm_120` Hardware–Software Co-Design)

### Consumer Blackwell (`sm_120`, GB203) Silicon Characteristics
- **MMA throughput asymmetry:** Consumer Blackwell delivers **`175.8 TFLOPS`** with `FP16` accumulation (`mma.m16n8k16.f16`), but drops `2×` to **`87.9 TFLOPS`** for `FP32` accumulation and for every `BF16` MMA (no 16-bit accumulator PTX instruction exists for `BF16`).
- **FP64 execution limit:** Only 2 FP64 units per SM (`1/64` of FP32 throughput) make naive per-head, per-layer trigonometric RoPE computation a measurable bottleneck unless hoisted.
- **GDDR7 & L2 hierarchy:** `70` SMs backed by a `48 MiB` L2 cache achieve `853.8 GB/s` pure streaming read bandwidth (`__ldcs`, `1.258 ms/GiB`) and `764.7 GB/s` device-to-device copy bandwidth. Keeping prefill weight tiles `<= 26 MiB` holds them resident inside L2 rather than spilling to GDDR7.
- **Shared memory & occupancy:** Each SM exposes `101 376 B` opt-in dynamic SMEM (`99 KiB`) and `65 536` registers. All cooperative decode and attention kernels are sized directly against those hard caps.
- **Minimal binary footprint:** Compiled strictly for `CMAKE_CUDA_ARCHITECTURES=120a-real` without `--compress-mode=size` (avoiding lazy SASS decompression stalls on first invocation). `ldd` links only **`libcudart.so.13`** and **`libpcre2-8.so.0`** — zero PyTorch, `cuBLAS`/`cuBLASLt`, or `ggml-cuda`.

### Cooperative EXL3 Decode Kernels
- **Lock-free partial slots & `occ = 2`:** On `sm_120`, `EXL3_SLOT_ARGS` writes non-final split-K tiles into private per-CTA scratch slots instead of serializing on global barriers. Combined with `TILESIZE_M = 16`, this unlocks **`occ = 2` (`140` CTAs across `70` SMs)** even when `n / tn < 70` (such as `6656 / 256 = 26`).
- **Zero dead reduction SMEM when `TILEBLOCKS_K == 1`:** `sh_c` reduction storage is allocated strictly when `tileblocks_k > 1`, freeing **`32 KiB` of SMEM per CTA** for `TILESIZE_K = 16` (`256`-thread) kernels where all 8 warps issue `cp.async` loads with zero intra-block `sh_c` reduction.
- **`FP16` MMA accumulation (`EXL3_GEMM_H_ACC = 1`):** Enabling `H_ACC` on `sm_120` uses the full-rate `175.8 TFLOPS` `FP16`-acc MMA pipeline and flushes partial sums to `FP32` once during `reduce()` (no mid-loop flush penalty).
- **Per-shape tuning matched to the real `HQ-4.00bpw` inventory:**
  - `h3_mlp` (`52×` `gate+up`, `6656 → 19968`, `3.5 bpw`): `exl3_mgemm_h3_mlp_kernel` (`16, 16, 512, SH=8, F=1`, `occ = 2`, `32 KiB` SMEM, pre-rotated input, no output Hadamard because SwiGLU consumes unrotated gate/up). Dropping `FRAG_STAGES` from `2` to `1` halves live `frag_b` register pressure so `8` stages pipeline in flight.
  - `k5_down` (`44×` `mlp.down`, `19968 → 6656`, `5 bpw`): `16, 16, 256, SH=6, F=2`, `occ = 2` (`112.05 µs` in `nsys`, `747.9 GB/s` microbench). Narrower `tn = 128` drops to `664.7 GB/s` due to halved `A`-tile reuse and doubled launch overhead; wider `tn = 512` peaks at `735.4 GB/s`.
  - `k4_o` / `k4_down` (`39× o_proj` + `8× mlp.down`, `4 bpw`) and `k4_qkvg` (`39×`, `mgemm`): `16, 16, 256, SH=8, F=1`, `occ = 2` (`36 864 B` SMEM; `k4_o` median `24.38 µs`, `k4_qkvg` `42.15 µs`).
  - `k5_qkvg` (`13×`, `mgemm`): `16, 16, 256, SH=6, F=1`, `occ = 2` (`50.84 µs` in `nsys`, `841.2 GB/s` peak microbench).
  - `k5_o` (`13×`): `SHAPE_3` (`16, 32, 256, SH=4, F=2`, `29.14 µs`).
  - `k6_lm` (`lm_head`, `6656 → 202 112`, `6 bpw`): `16, 16, 128, SH=8, F=1`, `occ = 2` (`24 576 B` SMEM, `1.298 ms`).
- **Fused Hadamard transforms & eliminated barriers:** Input `had_128` rotations are fused directly into `rmsnorm_f32_resid_add_and_next_rmsnorm_had_f16`, `swiglu_guad_had_f16`, and `splitk_reduce_kernel` (4 heads/CTA, writing both unrotated `gated_out` for LoRA and rotated `a_had` for `o_proj`). Dense `exl3_mgemm` uses `shmem_out_had = true` in FP32 shared memory, removing redundant global round-trips and grid barriers. Independent per-projection `suh` vectors preserve exact `fp16_gauge_balance` scaling while keeping `x_raw` untouched for `SoloSpec`.

### Prefill & Long-Context Global Attention (`cp3`)
- **`Int8_L2_26M` Tensor-Core prefill:** Pure-CUDA `igemm_had_kernel` reconstructs `EXL3` slices to `INT8` inside `<= 26 MiB` L2-resident buffers (`48 MiB` L2), delivering `3 013 tok/s @ 15K` and `2 738 tok/s @ 60K` without `cuBLASLt`.
- **`GQA 16:1` FlashAttention-2 tiling:** Each `512`-thread CTA pairs `16` query positions with all `16` Q heads sharing `1` KV head (`grid(2, m/16)`), cutting KV global traffic and `Asym-Int4Group32` dequantization by `16×` versus per-head tiling. Short prefill chunks (`m < 256`) dispatch through Split-K decode attention for higher SM utilization.
- **Hoisted RoPE (`0 ULP` exact):** `precompute_rope_cos_sin_kernel` computes `m × 64` `float2` `(cos, sin)` pairs once per batch in FP64 (`d_rope_cos_sin`), eliminating `99.96%` of FP64 `fmod`/`sincosf` instructions across `39` SWA layers on `sm_120`'s `1/64`-rate FP64 units.
- **`1 warp = 1 head` KV write kernel:** `qk_norm_rope_kv_write_hybrid_kernel` flattens `(m × n_heads)` into `8`-warp blocks (`0 B` SMEM, `0` `__syncthreads()`), computing NEOX `half2` RoPE pairs and 4-group warp `Asym-Int4Group32` quantization entirely in registers (`1.44 µs` min, `3.30 µs` median).
- **2-barrier, 3-stage `cp.async` pipeline (`K_BC = 64`, `K_STAGES = 3`):** Both `splitk_flash_decode_global_w16_bc64_cp3_kernel` and `flash_attn2_prefill_gqa16_global_cp3_kernel` dequantize tile `0` before the loop, issue the next `cp.async` refill immediately so all `3` compressed stages (`30 KiB`) stay in flight throughout MMA, and synchronize with `2` barriers per tile instead of `3`. Out-of-range tail rows `(k0 + r) >= s_hi` explicitly zero `s_k`/`s_v` to prevent `0.0 × NaN` poisoning from reused `Q`-staging shared memory.
- **Strict `FP32` online-softmax accumulator (`float o_acc[16][4]`):** Tile-local `Q@K^T` and `P@V` stay in fast `FP16` MMA (`shift = rm + 3.0f`, `beta = 8.0f * exp2(rm - m_new)`), while the cross-tile output numerator accumulates in `FP32`. This completely prevents `FP16` mantissa swamping (`> 4 096`) and overflow (`> 65 504 → Inf/NaN`) on diffuse global NoPE heads spanning `100K–384K` tokens (verified to `max_err = 0.000000` on uniform `250K` diffuse stress tests, including `V = 2.5`).
- **Bank-conflict-free `s_q_hi` staging (`96 256 B` SMEM):** Staging `q_frag[4..7]` (`32 KiB`) in `s_q_hi` at `[(bo + j) * 512 + tid]` cuts register pressure by `16` regs/thread with zero bank conflicts, shrinking prefill stack frames from `104 B` to `40 B` (`112 B / 88 B` spills) and decode stack frames from `144 B` to `80 B` (`308 B` spills) within `sm_120`'s `101 376 B` opt-in SMEM limit.
- **Single-wave Split-K sizing:** `splits_global = 35` (`70` CTAs across `2` KV heads = `1` full wave on `70` SMs) outperforms `70` and `105` splits across `208K–384K` while keeping `active_splits` computed inside the kernel for CUDA Graph shape stability.
- **Pre-initialized kernel attributes:** Shared-memory carveouts and opt-in sizes are registered once via `std::call_once` (`init_attention_decode_attrs`, `init_attention_prefill_attrs`, `init_solospec_lora_attrs`, `exl3_init`, `ops::init_kernel_attrs`, `kv::init_kernel_attrs`) during engine startup outside graph capture.

### `SoloSpec FP8`, Numerical Discipline & Server Engineering
- **Direct `FP16` Tensor-Core LoRA (`~0.53 ms/step`):** `lora_a_tc_f16_kernel`, `lora_b_qkv_tc_f16_kernel`, and `lora_b_o_tc_f16_kernel` exploit dot-product `K`-permutation invariance to load contiguous 16-byte `uint4` `FP8 E4M3` weights directly into `mma.m16n8k16` fragments — zero SMEM transposition in `lora_a` and single-wave grid sizing on `70` SMs.
- **`0 ULP` verifier isolation & lossless sampling:** `SoloSpec-MLX` keeps native HF `NEOX` channel ordering with per-channel `FP8 E4M3` scales (`amax / 448.0f`), reads unrotated `x_raw`, and isolates draft rows via two-phase `24`-slot `in_flight_kv` staging before `commit_kv`. Stochastic sampling automatically repacks unused sibling slots (`S = 0`, e.g., `7,0,9` at `M = 16`) with exact Leviathan rejection sampling.
- **Bounded `CUDA Graphs` & eager warmup:** `spec_graphs_` is capped at `<= 4` graphs keyed solely by `topk_k ∈ {5, 64}` (`0 MiB` VRAM growth across client `top_k` values). Startup warmup runs `m = 1, 21, 16` and resets KV state so even the first cold-restart SSD resume incurs no module-init stall.
- **Deterministic normalization & IEEE separation:** Layer norms apply centered `(1.0f + w)` strictly by tensor name while `model.language_model.norm` applies non-centered `w`. `--use_fast_math` is restricted to EXL3 sources; RMSNorm, RoPE, KV quantization, LoRA, and logit softcapping compile with strict IEEE semantics (`attention_*.cu` uses `--ftz=true`).
- **Host vision pinning:** `VisionEncoder` applies `sched_setaffinity` to physical CPU cores inside `encode_image_bytes()` so lazy `ggml-cpu` thread-pool creation stays off SMT siblings, with AVX-512 `vbmi`/`vnni`/`bf16` enabled and `GGML_CUDA=OFF`.
- **Native POSIX server & tokenizer:** Zero-subprocess C++20 BPE tokenizer (`PCRE2-8` JIT with single-pass UTF-8 check avoiding `O(N²)` revalidation and flat raw-byte vocab lookup), deferred RFC-8259 JSON PDA (`to=self` unconstrained, activates strictly on `to=user<|message|>`), `60 s` socket timeouts, `int64_t` `max_tokens` bounds checking, lock-free atomic `/health` counters, and async-signal-safe `SIGINT`/`SIGTERM` worker draining.

## Quick Start & Usage

### Build

```bash
sudo apt install cmake g++ git libpcre2-dev
./scripts/build_vision_cpu.sh          # builds CPU-only llama.cpp tools/mtmd (GGML_CUDA=OFF)
cmake -B build && cmake --build build -j
ldd build/muse_glimmer_server          # CUDA dependency: libcudart.so.13 only
```

### Model Artifacts

Place the three upstream artifacts inside `$MGE_MODEL_ROOT` (or pass paths explicitly):

| Path | Upstream Artifact | Size |
| --- | --- | --- |
| `exl3-hq-4.00bpw/` | `Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw` | `~17 GB` |
| `solospec-mlx/` | `oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX` | `~449 MB` |
| `mmproj/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `~1.6 GB` |

### Zero-Config Run

```bash
MGE_MODEL_ROOT=/path/to/models ./build/muse_glimmer_server
```

No extra flags are required for daily use: the server auto-detects physical CPU cores for vision (`sysfs`), scales the DDR5 cache cap to host RAM, chooses a writable L3 SSD cache directory capped to free disk space, enables vision automatically when `mmproj` is present (`2048` max tokens per image), and defaults `--current-date` to `none` for cross-day prefix stability.

### CLI Options

| Flag | Default | Purpose |
| --- | --- | --- |
| `--model DIR` | `$MGE_MODEL_ROOT/exl3-hq-4.00bpw` | Base EXL3 model directory |
| `--solospec DIR` | `$MGE_MODEL_ROOT/solospec-mlx` | SoloSpec-MLX adapter directory |
| `--mmproj FILE` | `$MGE_MODEL_ROOT/mmproj/...INT4.gguf` | CPU vision projector GGUF |
| `--no-vision` | off | Disable CPU-only vision encoder |
| `--solospec-fp16` | off (`FP8 E4M3`) | Keep SoloSpec LoRA weights in `FP16` |
| `--host ADDR` / `--port PORT` | `127.0.0.1` / `8080` | HTTP bind address and port |
| `--model-id ID` | `muse-glimmer-1.5-30b` | Model ID exposed on `/v1/models` |
| `--max-seq N` | `393216` (`384K`) | Maximum context window in tokens (aligned to 32) |
| `--prefix-cache-gb GB` | auto from RAM (`12.0` on 32 GB) | DDR5 pageable LRU cache cap |
| `--prefix-cache-dir DIR\|none` | auto (`$MGE_PREFIX_CACHE_DIR` / XDG / model root / `$HOME/.cache`) | Persistent L3 SSD cache directory (`none` disables) |
| `--prefix-cache-disk-gb GB` | auto from free disk (up to `32.0`) | L3 SSD cache cap |
| `--vision-threads N` | auto physical cores (`6` on 6C/12T) | CPU threads for vision encoder |
| `--image-max-tokens N` | `2048` | Max vision tokens per image |
| `--current-date YYYY-MM-DD\|today\|none` | `none` | Optional date injected into the chat template |
| `--profile V,S,D` | `6,2,8` | One-Pass SoloSpec batch profile |
| `--no-graph` | off | Disable CUDA Graphs for speculative decode |

## HTTP / OpenAI-Compatible API

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Lock-free status with atomic `prefix_cache_*` and `prefix_cache_disk_*` counters |
| `GET` | `/v1/models` | OpenAI-format model list |
| `OPTIONS` | `*` | CORS preflight (`204`, `Access-Control-Allow-Origin: *`) |
| `POST` | `/v1/chat/completions` | Chat completion (`stream: true/false`, multimodal, tools, JSON) |

- **Request fields:** `messages` (text or `image_url` base64 data URIs), `stream` (`false`), `max_tokens` / `max_completion_tokens` (`4096`), `temperature` (`1.0`), `top_p` (`0.95`), `top_k` (`64`; `<=0` or `>64` clamped to `64`), `seed`, `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`), `tools` (including `namespace` schemas), and `response_format` (`json_object` / `json_schema` — a deferred RFC-8259 PDA activates on `to=user<|message|>` so reasoning in `to=self` stays unconstrained; enforces valid JSON syntax and root container type).
- **Response fields:** Separates `reasoning_content` (`to=self`), `content` (`to=user`), and parallel `tool_calls` (zero special-token leakage). Includes `usage.prompt_tokens_details.cached_tokens` and `timings` (`ttft_ms`, `restore_ms`, `cache_source` in `vram`/`ddr5`/`ssd`/`miss`, `decode_tok_per_s`, `mean_accept`).

```bash
# Streaming SSE
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Compute 17*23."}],"reasoning_effort":"low","temperature":0,"stream":true}'

# Deferred JSON constraint (free reasoning in to=self, strict JSON in to=user)
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Return JSON with city and sum (12+30)."}],"reasoning_effort":"low","response_format":{"type":"json_object"},"temperature":0}'
```

## Repository Layout & License

```text
CMakeLists.txt  LICENSE  README.md  THIRD_PARTY_LICENSES.md
assets/architecture.svg
scripts/build_vision_cpu.sh
src/
  main.cpp      common/   engine/   kernels/{exl3/,*.cu,*.cuh}
  loader/       server/   tokenizer/  vision/
```

Licensed under the **MIT License** ([LICENSE](LICENSE)) — the most permissive standard OSI license compatible with adapted and linked dependencies documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). External model artifacts are governed by their upstream licenses.
