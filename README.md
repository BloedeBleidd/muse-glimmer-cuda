# muse-glimmer-cuda

A bare-metal C++20/CUDA (`sm_120a`) inference server built specifically for **Meta Muse Glimmer 1.5 30B** on a single **16 GB consumer Blackwell GPU (`RTX 5070 Ti`)** and **32 GB DDR5 RAM** — alongside an active desktop compositor.

The server delivers full **4.00 bpw EXL3** model fidelity (`HQ-4.00bpw`, 6-bit `lm_head`), a **384K** context window, **`2.3–5.6×` speculative decoding**, **CPU-offloaded `ViT-G/14` vision**, and **persistent multi-session hot context** (`VRAM → DDR5 → NVMe/SSD`) with zero-config startup.

Rather than wrapping a general-purpose framework (PyTorch, `cuBLAS`/`cuBLASLt`, or `ggml-cuda`), every memory arena and hot GPU kernel is written or isolated in C++20/CUDA strictly for `sm_120a`. Stripping heavyweight frameworks eliminates hidden driver allocations, keeps the memory layout deterministic, and lets full 4-bit weights, a `384K` KV cache, and speculative decoding stay permanently resident on a 16 GB card.

## Why This Configuration (Maximum Quality on 16 GB VRAM + 32 GB RAM)

Fitting a dense 30B multimodal model into 16 GB VRAM and 32 GB RAM typically forces painful compromises — dropping to ~3 bpw weights, offloading `lm_head` to host RAM, capping context to 32K–64K, or dropping speculative decoding. This engine avoids all of them through four deliberate choices:

- **Full `4.00 bpw` decoder + `6-bit lm_head` in GDDR7 (`12.68 GiB`):** Placing the lossless `BF16` input embedding table (`embed_tokens`, `2.51 GiB`) in pinned host DDR5 and removing PyTorch/`cuBLASLt` lets all 52 decoder layers of **`Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`** plus the 6-bit output head stay on GPU. Even Meta's `Official NVFP4` checkpoint (`16.2 GiB` of weights alone) cannot fit on a 16 GB card.
- **Ultralight speculative decoding (`0.11 GiB`):** Dedicated draft models such as `DFlash-2` require `1.7–1.9 GiB` of VRAM, forcing the main model down to 3-bit precision. Instead, **`oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX`** (`117.6M`-parameter diffusion LoRA, quantized per-channel from `FP32` to `FP8 E4M3`) paired with a zero-VRAM host n-gram index adds just `0.11 GiB` while accelerating decoding by **`2.3–5.6×`** with mathematically lossless verification.
- **Hybrid `384K` KV cache (`1.62 GiB` instead of `4.88 GiB` FP16):** Muse Glimmer 1.5 uses `39` local Sliding Window Attention (`SWA`, window `2048`) layers and only `13` global NoPE layers (`GQA 16:1`, 2 KV heads). Keeping all `39` SWA layers in lossless `FP16` ring buffers (`97.5 MiB`) and quantizing only the `13` global layers to `Asym-Int4Group32` (`1 560 MiB`) fits `384K` tokens inside `1.62 GiB` VRAM with exact long-context recall.
- **Zero-VRAM vision on CPU (`ViT-G/14`):** Image encoding runs purely on the host CPU with AVX-512 via statically linked `llama.cpp` `tools/mtmd` (`GGML_CUDA=OFF`, `~1.55 GiB` RAM, **`0 B` GPU VRAM**). Encoded BF16 image spans are injected directly before the shared `embed_norm` layer.

### Target Hardware & Memory Footprint

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti 16 GB GDDR7 (`GB203`, `sm_120`, 70 SMs, `48 MiB` L2, `896 GB/s` nominal / `853.8 GB/s` read-only / `764.7 GB/s` D2D, active desktop) |
| **Interconnect** | PCIe Gen 5 ×16 |
| **CPU** | AMD Ryzen 5 7600 (Zen 4, 6C/12T, up to `5.21 GHz`, full AVX-512 incl. `vbmi`, `vnni`, `bf16`) |
| **RAM** | 32 GB DDR5 EXPO (`29.7 GiB` OS-visible) |
| **OS / Toolchain** | Ubuntu 26.04.1 LTS (Linux `7.0.0`), Driver `595.112.07`, CUDA `13.1`, GCC `15.2.0`, CMake `4.2.3`, `libpcre2-8` `10.46` |

- **VRAM (`14.78 GiB` NVML / `15 134 MiB`, `14.85 GiB` budget):** `Weights 12.68 + KV 1.62 + Scratch 0.13 + SoloSpec 0.11 + CUDA ctx 0.24 GiB`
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

*Text-decoder EXL3 bitrate inventory (`13.597 GB` active weight payload):*
- `mlp.gate_proj` + `mlp.up_proj`: `52 × h3` (`3.5 bpw`, `6.047 GB`)
- `mlp.down_proj`: `44 × k5` + `8 × k4` (`4.187 GB`)
- `self_attn.{q,k,v,gate}_proj`: `39 × k4` + `13 × k5` (`1.601 GB`)
- `self_attn.o_proj`: `39 × k4` + `13 × k5` (`0.753 GB`)
- `lm_head`: `1 × k6` padded to `202 112` (`1.009 GB`)
- `embed_tokens`: lossless `BF16` in pinned host DDR5 (`2.505 GiB`)

## Measured Speed & End-to-End Performance

The active text-decoder weight payload (`13.597 GB`) sets a hard read-only GDDR7 transfer floor of **`15.93 ms/step`** at the RTX 5070 Ti's measured `853.8 GB/s` streaming read bandwidth (`1.258 ms/GiB`). Including trellis dequantization, Hadamard transforms, `52` transformer layers, `SoloSpec` LoRA, KV commit, and split-vocab `lm_head` Top-K, a full `M = 16` speculative CUDA Graph executes in **`21.01 ms`** (`21.06–21.33 ms` end-to-end with host verification — **`~75–76%` of raw read-only silicon bandwidth**).

| Workload | Input (tok) | Output (tok) | Prefill / TTFT | Decode Speed | Step Time | GPU VRAM (NVML) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-Prompt Coding / Logic / JSON / Tools Panel (`6,2,8`) | `160–730` | `218–320` | `139 ms` | **`106.6 tok/s` avg** (`159.8` JSON) | `21.24 ms` | `14.78 GiB` |
| Short Code (C++20 ring buffer, greedy) | `178` | `384` | `131.7 ms` | **`104.1 tok/s`** | **`21.14 ms`** | `14.78 GiB` |
| Short Code (C++20 ring buffer, `temp=1.0, top_k=64`) | `178` | `384` | `133.7 ms` | **`108.8 tok/s`** | **`21.33 ms`** | `14.78 GiB` |
| Code Refactoring / Verbatim Edit (`SoloSpec` + Prompt Lookup) | `328` | `371–512` | `184.1 ms` | **`146.8–257.9 tok/s`** | **`21.18 ms`** | `14.78 GiB` |
| Prefill `15K` | `14 985` | `47` | **`3 352 tok/s`** (`4.47 s`) | **`151.3 tok/s`** | `21.72 ms` | `14.78 GiB` |
| Warm `15K` Prefix Cache (DDR5) | `15 006` (`14 985` hit) | `32` | **`90.4 ms` TTFT** (`8.3 ms` restore) | **`109.9 tok/s`** | `21.70 ms` | `14.78 GiB` |
| Prefill `60K` | `59 532` | `46` | **`3 022 tok/s`** (`19.70 s`) | **`115.7 tok/s`** | `22.88 ms` | `14.78 GiB` |
| Warm `60K` Prefix Cache (DDR5) | `59 550` (`59 532` hit) | `32` | **`103.9 ms` TTFT** (`17.1 ms` restore) | **`104.3 tok/s`** | `22.85 ms` | `14.78 GiB` |
| Cold `207K` + 3-Key NIAH (`ALPHA`/`BETA`/`GAMMA`) | `206 757` | `106` | **`2 203 tok/s`** (`93.86 s`) | **`130.6 tok/s`** | `26.79 ms` | `14.78 GiB` |
| Warm `207K` DDR5 Resume (`256`-tok C++ decode) | `206 841` (`206 757` hit) | `256` | `57.3 ms` restore | **`79.6 tok/s`** | `26.90 ms` | `14.78 GiB` |
| Cold-Restart `208K` SSD Resume | `207 870` (`207 825` hit) | `128` | **`304.2 ms` TTFT** (`128.6 ms` restore) | `80.2 tok/s` | `26.84 ms` | `14.78 GiB` |
| Vision `448×448` Turn 1 (`256` img tok, CPU AVX-512) | `415` | `62` | `8.35 s` CPU + `187 ms` GPU | **`152.4 tok/s`** | `21.07 ms` | `14.78 GiB` |
| Vision `448×448` Turn 2 (DDR5 hit, lazy ViT skip) | `444` (`415` hit) | `64` | **`85.4 ms` TTFT** (`5.7 ms` restore, `0` ViT) | **`115.0 tok/s`** | `21.06 ms` | `14.78 GiB` |
| `250K` + Vision `1792×1792` (`4 096` img tok) | `249 873` | `97` | `224.2 s` CPU + GPU pass | **`85.2 tok/s`** | — | `14.78 GiB` |

*Notes:* Plain autoregressive baseline is `45.7 tok/s` (`~21.9 ms/step`). `ttft_ms` measures wall time from request start to the first visible `content`, `reasoning_content`, or `tool_calls` delta (after internal ATEM header routing).

*SoloSpec `M = 16` profile comparison (8-prompt panel, identical CUDA Graph size):*

| Profile `(V, S, D)` | Avg Speed | Weighted Speed | Mean Accept | Avg Step Time |
| --- | ---: | ---: | ---: | ---: |
| **`6,2,8`** *(default)* | **`106.57 tok/s`** | **`103.08 tok/s`** | **`2.263`** | **`21.24 ms`** |
| `5,4,7` | `105.25 tok/s` | `102.05 tok/s` | `2.251` | `21.39 ms` |
| `5,3,8` | `104.87 tok/s` | `101.62 tok/s` | `2.248` | `21.44 ms` |

## Multi-Session Hot Context (`VRAM → DDR5 → NVMe/SSD`)

Agentic workflows routinely interleave several independent sessions (multiple coding terminals, background research, interactive chat). Switching between sessions never triggers a cold prefill from token zero — KV state flows automatically across three cache tiers:

1. **L1 — VRAM:** The active session stays live on GPU (`0 ms` restore on consecutive turns; compared against L2/L3 so a longer cached branch always wins).
2. **L2 — DDR5 RAM (auto-sized LRU, `12.0 GiB` on 32 GB systems):** Completed `512`-token global KV blocks (`2.03 MiB` each) plus a `1:1` SWA ring snapshot (`97.5 MiB`) indexed at exact `committed_len()` transfer through a `64 MiB` double-buffered pinned DMA ring overlapped with a 3-thread CPU `CopyPool`. Restoring `60K` tokens takes `17.1 ms` and `207K` tokens takes `57.3 ms` over PCIe Gen 5 ×16.
3. **L3 — Persistent NVMe/SSD (auto-enabled, up to `32.0 GiB`):** Blocks and SWA snapshots persist atomically (`0700`/`0600`) under a model and KV-layout fingerprint. Mid-request saves and RAM evictions perform zero synchronous disk I/O; end-of-turn SSD writes run after the HTTP response is flushed and outside the GPU lock so queued requests start immediately. Restarting the server restores `208K` tokens from SSD in **`128.6 ms`** (`304.2 ms` TTFT).

**Cache invariants:** Single-pass `O(N)` 128-bit chained block hashing mixes `SHA-256` digests of raw image bytes so distinct images of identical resolution never collide. A unified monotonic-timestamp LRU orders each session's snapshot ahead of its descending blocks across RAM and SSD (persisted atomically in `lru.idx`), retiring inactive sessions cleanly without stranding orphaned `.blk` files or evicting shared prefix roots (`block 0`). Reasoning turns persist both prompt-end and end-of-turn boundaries, truncated turns skip unmatchable mid-thought snapshots, and `--current-date` defaults to `none` so crossing midnight never invalidates prefixes.

## System Architecture

![System Architecture: Hardware Memory Map and Data Flow](assets/architecture.svg)

## Technical Deep Dive (`sm_120` Hardware–Software Co-Design)

### Consumer Blackwell (`sm_120`, GB203) Silicon Constraints
- **MMA throughput asymmetry:** Consumer Blackwell delivers **`175.8 TFLOPS`** with `FP16` accumulation (`mma.m16n8k16.f16`), but drops `2×` to **`87.9 TFLOPS`** for `FP32` accumulation and for all `BF16` MMAs.
- **FP64 execution limit:** Only 2 FP64 units per SM (`1/64` of FP32 rate) make naive per-head, per-layer RoPE trigonometry a bottleneck unless hoisted.
- **GDDR7 & L2 hierarchy:** `70` SMs backed by a `48 MiB` L2 cache sustain `853.8 GB/s` streaming read bandwidth (`__ldcs`, `1.258 ms/GiB`) and `764.7 GB/s` D2D copy bandwidth, with up to `36 MiB` of persisting L2 window capacity.
- **SM resources & binary footprint:** Kernels are sized directly against `sm_120`'s `101 376 B` (`99 KiB`) opt-in dynamic SMEM and `65 536`-register file, compiled strictly for `120a-real` without SASS compression stalls, and linked dynamically only against **`libcudart.so.13`** and **`libpcre2-8.so.0`**.

### Cooperative EXL3 Decode Kernels
- **Lock-free split-K slots & `occ = 2`:** Non-final split-K tiles write to private per-CTA scratch slots instead of serializing on global barriers, unlocking **`occ = 2` (`140` CTAs across `70` SMs)** at `TILESIZE_M = 16`.
- **Zero dead reduction SMEM & `FP16` MMA (`H_ACC = 1`):** `sh_c` reduction SMEM is omitted when `tileblocks_k == 1` (saving `32 KiB/CTA`), while `FP16` MMA accumulation runs at full `175.8 TFLOPS` rate and flushes once to `FP32` during `reduce()`.
- **Per-shape tuning for `HQ-4.00bpw`:**
  - `h3_mlp` (`52×` `gate+up`, `6656 → 19968`, `3.5 bpw`): `16×16×512, SH=8, F=1`, `occ = 2`, `32 KiB` SMEM, pre-rotated input, output Hadamard deferred to fused SwiGLU.
  - `k5_down` (`44×` `mlp.down`, `19968 → 6656`, `5 bpw`): `16×16×256, SH=6, F=2`, `occ = 2` (`112.05 µs`, `747.9 GB/s`).
  - `k4_o` / `k4_down` (`47×`, `4 bpw`) & `k4_qkvg` (`39×` `mgemm`): `16×16×256, SH=8, F=1`, `occ = 2` (`24.38 µs` / `42.15 µs`).
  - `k5_qkvg` (`13×` `mgemm`) & `k5_o` (`13×`): `16×16×256, SH=6, F=1` (`50.84 µs`, `841.2 GB/s` peak) and `16×32×256, SH=4, F=2` (`29.14 µs`).
  - `k6_lm` (`lm_head`, `6656 → 202 112`, `6 bpw`): `16×16×128, SH=8, F=1`, `occ = 2` (`1.298 ms`).
- **Fused Hadamard rotations:** Input `had_128` transforms and `suh` scaling fuse into RMSNorm, SwiGLU (`swiglu_guad_had_f16`), and `splitk_reduce_kernel` (emitting unrotated `gated_out` for LoRA alongside rotated `a_had` for `o_proj`), eliminating extra global passes and grid barriers.

### Prefill & Long-Context Attention (`cp2` SWA + `cp3` Global)
- **L2-resident `INT8` Tensor-Core prefill (`3 352 tok/s @ 15K`):** `igemm_had` places reconstructed `INT8` weight slices at offset `0` of `work_union_` inside a `36 MiB` persisting L2 window (`26 MiB` slices for `K = 6656`, `4 × 31.69 MiB` balanced slices for `mlp.down` `K = 19968`), dispatching `BM = 128, BN = 128` (`ig`) on wide tiles and `BM = 64, BN = 128` (`ig64`, `2 CTAs/SM`) when `<= 35` CTAs would underfill `70` SMs.
- **`GQA 16:1` FlashAttention-2 pipelines:** Each `512`-thread CTA pairs `16` query positions with all `16` Q heads sharing `1` KV head (`16×` less KV traffic and `Int4` dequantization). The `39` SWA layers use a 2-stage `cp.async` `FP16` pipeline (`98 KiB` SMEM, hardware zero-fill, `1` barrier/tile, `5.72 ms` across all `39` layers at `m = 512`), while the `13` global layers use a 2-barrier, 3-stage `cp.async` pipeline (`K_BC = 64`, `30 KiB` compressed stages) for both prefill and decode.
- **Hoisted FP64 RoPE & 0-SMEM KV write:** `precompute_rope_cos_sin_kernel` computes `m × 64` `(sin, cos)` pairs once per batch in FP64, and `qk_norm_rope_kv_write_hybrid_kernel` maps `1 warp = 1 head` (`0 B` SMEM, `0` barriers) for register-only NEOX RoPE and `Asym-Int4Group32` quantization.
- **Diffuse-safe `FP32` online softmax & `s_q_hi` staging:** Tile-local `Q@K^T` and `P@V` run in `FP16` MMA (`shift = rm + 3.0f`), while cross-tile numerators accumulate in `FP32` (`o_acc[16][4]`), preventing `FP16` swamping and overflow out to `384K` tokens. Bank-conflict-free `s_q_hi` staging (`32 KiB`) and `warp_attend_tile16_splitq` cut register pressure by `16` regs/thread (`60 B` decode spills), paired with single-wave `splits_global = 35` (`70` CTAs on `70` SMs).

### `SoloSpec FP8`, Multimodal & Server Engineering
- **Direct `FP16` Tensor-Core LoRA (`0.533 ms / 52 layers`):** `lora_a` and `lora_b` exploit dot-product `K`-permutation invariance to feed contiguous 16-byte `uint4` `FP8 E4M3` weights directly into `mma.m16n8k16` fragments in single-wave grids (`36` / `52` CTAs) with vectorized `half2`/`float2` accumulation.
- **In-graph `commit_kv` & bounded `CUDA Graphs` (`21.01 ms/step`):** Single-wave `commit_kv_kernel<<<52, 256>>>` runs as node `0` inside the speculative CUDA Graph (committing round `t` before layer `0` of round `t + 1` overwrites `in_flight_kv`), with `spec_graphs_` capped at `<= 4` graphs (`topk_k ∈ {5, 64}`, `0 MiB` VRAM growth) and startup warmup across `m = 1, 21, 16, 256`.
- **`0 ULP` verifier isolation, lossless sampling & prompt lookup:** Two-phase `24`-slot `in_flight_kv` staging isolates draft rows from verifier state. Stochastic mode eliminates trailing non-LoRA `MASK` rows from `v_bits` (`cur_V = filled_v → cur_D <= 12`, `+7.0%` throughput) and applies strict `u < accept_p` Leviathan rejection sampling with protocol-safe CPU repetition/presence/frequency penalties. A `256 KiB` host 4-gram `PromptLookupIndex` (`0 B` VRAM) fills empty draft slots in greedy and stochastic (`q = 1.0`) modes and bursts exact 8-gram matches up to `V = 12` (`cur_D <= 12` across all `M <= 24` profiles) inside the same CUDA Graph (`257.9 tok/s` on file edits).
- **Split-vocab register-resident `logits_softcap_topk` (`STACK: 0`, `0 B` VRAM):** Partitions the `202 048`-token vocabulary across `16` splits (`m = 1`, `14.4 µs`) or `8` splits (`m = 16`, `128` CTAs = `1` full wave, `32.7 µs` at `k = 5`, `~64 µs` at `k = 64`), reusing idle `work_union_` for partials with `float4 __ldcs` streaming, monotone `tanhf` skip, block-wide exactness certification, and a zero-SMEM warp-shuffle merge.
- **Lazy non-blocking CPU vision:** `VisionEncoder` caches lightweight image probes, hands off up to `8` preprocessed tensors (`64 MiB` cap), and peeks prefix-cache coverage so warm multi-turn chats skip `ViT-G/14` completely (`85.4 ms` TTFT). Cold vision runs outside the GPU lock on physical CPU cores (`sched_setaffinity`, AVX-512 `vbmi`/`vnni`/`bf16`, `GGML_CUDA=OFF`) without blocking concurrent text requests.
- **Hardened C++20/POSIX server:** Native BPE tokenizer (`PCRE2-8` JIT on validated UTF-8 spans with safe raw-byte splitting), typed segment chat rendering, depth-capped RFC-8259 JSON parser, deferred RFC-8259/3629 JSON grammar PDA (`to=self` free reasoning, `to=user` strict JSON), streaming `stop`-sequence holdback, union-type tool coercion, `32`-worker `503` backpressure, prefill/vision disconnect cancellation with `10 s` SSE keep-alives, immediate release of request/image buffers, and strict IEEE compilation outside EXL3 (`--ftz=true` on attention only).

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

- **Request fields:** `messages` (text or `image_url` base64 data URIs), `stream` (`false`), `max_tokens` / `max_completion_tokens` (`4096`), `temperature` (`1.0`), `top_p` (`0.95`), `top_k` (`64`; `<=0` or `>64` clamped to `64`), `seed`, `stop` (string or array of stop strings; matched on `content` with streaming prefix holdback), `repetition_penalty` (`1.0`), `presence_penalty` (`0.0`), `frequency_penalty` (`0.0`), `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`), `tools` (including `namespace` schemas), and `response_format` (`json_object` / `json_schema` — a deferred RFC-8259 PDA activates on `to=user<|message|>` so reasoning in `to=self` stays unconstrained; enforces valid JSON syntax and root container type).
- **Response fields:** Separates `reasoning_content` (`to=self`), `content` (`to=user`), and parallel `tool_calls` (zero special-token leakage). Includes `usage.prompt_tokens_details.cached_tokens` and `timings` (`ttft_ms`, `restore_ms`, `cache_source` in `vram`/`ddr5`/`ssd`/`miss`, `decode_tok_per_s`, `mean_accept`) in both non-streaming JSON responses and the final streaming SSE chunk.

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
