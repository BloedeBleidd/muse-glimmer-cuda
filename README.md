# muse-glimmer-cuda

A bare-metal C++20/CUDA (`sm_120`) inference server built specifically for **Meta Muse Glimmer 1.5 30B** on a single **16 GB consumer Blackwell GPU (`RTX 5070 Ti`)** and **32 GB DDR5 RAM** — alongside an active desktop compositor.

The server delivers full **4.00 bpw EXL3** model fidelity (`HQ-4.00bpw`, 6-bit `lm_head`), a **384K** context window, **`2.13×` speculative decoding**, **CPU-offloaded `ViT-G/14` vision**, and **persistent multi-session hot context** (`VRAM → DDR5 → NVMe/SSD`) with zero-config startup.

Rather than wrapping a general-purpose stack (PyTorch, `cuBLAS`/`cuBLASLt`, or `ggml-cuda`), every memory arena and hot GPU kernel is written or isolated in C++20/CUDA for `sm_120`. Removing heavyweight frameworks eliminates hundreds of megabytes of hidden driver allocations, keeps the entire memory layout deterministic, and frees enough VRAM to keep full 4-bit weights, `384K` KV cache, and speculative decoding permanently resident on a 16 GB card.

## Why This Configuration (Maximum Quality on 16 GB VRAM + 32 GB RAM)

Fitting a dense 30B multimodal model into 16 GB VRAM and 32 GB RAM usually forces painful compromises — dropping to ~3 bpw weights, offloading `lm_head` to system RAM, cutting context to 32K–64K, or giving up speculative decoding. This engine avoids all of them through four deliberate choices:

- **Full `4.00 bpw` decoder + `6-bit lm_head` in GDDR7 (`12.68 GiB`):** Moving the lossless `BF16` input embedding table (`embed_tokens`, `2.51 GiB`) to pinned host DDR5 and stripping PyTorch/`cuBLASLt` lets all 52 decoder layers of **`Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`** plus the 6-bit output head stay on GPU. Even Meta's `Official NVFP4` checkpoint (`16.2 GiB` of weights alone) cannot fit on a 16 GB card.
- **Ultralight speculative decoding (`0.11 GiB`):** Dedicated draft models such as `DFlash-2` require `1.7–1.9 GiB` of VRAM, which would force the main model down to 3-bit precision. Instead, **`oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX`** (`117.6M`-parameter diffusion LoRA, quantized per-channel from `FP32` to `FP8 E4M3`) adds just `0.11 GiB` while accelerating decoding by **`2.13×`** with mathematically lossless verification.
- **Hybrid `384K` KV cache (`1.62 GiB` instead of `4.88 GiB` FP16):** Muse Glimmer 1.5 uses `39` local Sliding Window Attention (`SWA`, window `2048`) layers and only `13` global NoPE layers (`GQA 16:1`, 2 KV heads). Keeping all `39` SWA layers in lossless `FP16` ring buffers (`97.5 MiB`) and quantizing only the `13` global layers to `Asym-Int4Group32` (`1 560 MiB`) supports `384K` tokens inside `1.62 GiB` VRAM with `100%` long-context recall.
- **Zero-VRAM vision on CPU (`ViT-G/14`):** Image encoding runs purely on the host CPU with AVX-512 via statically linked `llama.cpp` `tools/mtmd` (`GGML_CUDA=OFF`, `~1.55 GiB` RAM, **`0 B` GPU VRAM**). Encoded BF16 image spans are injected directly before the shared `embed_norm` layer.

### Target Hardware & Memory Footprint

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti 16 GB GDDR7 (`GB203`, `sm_120`, 70 SMs, `48 MiB` L2, `896 GB/s` nominal / `764.7 GB/s` D2D, active desktop) |
| **Interconnect** | PCIe Gen 5 ×16 |
| **CPU** | AMD Ryzen 5 7600 (Zen 4, 6C/12T, up to `5.21 GHz`, full AVX-512 incl. `vbmi`, `vnni`, `bf16`) |
| **RAM** | 32 GB DDR5 EXPO (`29.7 GiB` OS-visible) |
| **OS / Toolchain** | Ubuntu 26.04.1 LTS (Linux `7.0.0`), Driver `595.112.07`, CUDA `13.1`, GCC `15.2.0`, CMake `4.2.3`, `libpcre2-8` `10.46` |

- **VRAM (`14.78 GiB` NVML peak, `14.85 GiB` budget):** `Weights 12.68 + KV 1.62 + Scratch 0.13 + SoloSpec 0.11 + CUDA ctx 0.23 GiB`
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

*Bitrate allocation:* 260 attention tensors average `4.25 bpw` (`4.0–5.0`), 156 dense MLP tensors average `3.95 bpw` (`3.5–5.0`), `lm_head` is `6.00 bpw`, and `embed_tokens` stays lossless `BF16` in host RAM.

## Measured Speed & End-to-End Performance

Every step reads `13.73 GB` of active weights and adapter data from GDDR7. At the RTX 5070 Ti's measured `764.7 GB/s` D2D bandwidth, the physical transfer floor is `~18.0 ms/step`. Plain autoregressive decode runs at **`45.7 tok/s`** (`~21.9 ms/step`, ~82% of measured D2D), and `One-Pass SoloSpec FP8` lifts that to **`97.1 tok/s` average** and up to **`129.5 tok/s`** on code, JSON, and tool calls (`2.13×` speedup).

| Workload | Input (tok) | Output (tok) | Prefill / TTFT | Decode Speed | GPU VRAM (NVML) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short Code / JSON / SSE | `160–203` | `45–76` | `119–121 ms` | **`114.3–129.5 tok/s`** | `14.78 GiB` | `2.77–3.12 tok/step` |
| Stochastic (`top_k` `10..64`, `S=0`) | `159` | `21–44` | `119 ms` | **`99.2–110.8 tok/s`** | `14.78 GiB` | `0 MiB` VRAM growth; `7,0,9` @ `M=16` |
| 8-Prompt Coding/Logic Panel | `220–430` | `250–512` | — | **`97.1 tok/s` avg** | `14.78 GiB` | `2.13×` vs `45.7 tok/s` AR (`6,2,8` graph) |
| Prefill `16K` | `16 384` | `1` | **`2 717.5 tok/s`** (`6.0 s`) | — | `14.66 GiB` | `Int8_L2_26M` in `48 MiB` L2 |
| Cold `250K` + 3-Key NIAH | `249 662` | `95` | `221.5 s` (`1 127 tok/s`) | **`71.9–87.4 tok/s`** | `14.78 GiB` | `100%` recall (`1.5%/50%/99.6%`); `2.80 GiB` cache |
| Warm `250K` Prefix Cache (DDR5) | `249 775` (`249 756` hit) | `39` | **`388 ms` srv / `474 ms` client** | **`87.4 tok/s`** | `14.78 GiB` | `69.2 ms` PCIe 5.0 restore (`~17.6 GB/s`) |
| Warm SSD Multi-Session Resume | `3 324–3 582` (`3 295–3 554` hit) | `46–71` | `55.6–81.8 ms` restore / `146–175 ms` TTFT | **`97.3–101.3 tok/s`** | `14.78 GiB` | Cross-restart resume; `100%` recall |
| Vision `448×448` | `425` (`256` img) | `49–140` | `8.85 s` CPU + `160 ms` GPU | **`90.5–123.5 tok/s`** | `14.78 GiB` | `0 B` vision VRAM; `~1.55 GiB` RAM |
| `250K` + Vision `1792×1792` | `249 873` (`4 096` img) | `97` | `224.2 s` CPU + `222.6 s` GPU | **`85.2 tok/s`** | `14.78 GiB` | `0 B` vision VRAM; `100%` recall |

## Multi-Session Hot Context (`VRAM → DDR5 → NVMe/SSD`)

Agentic workflows routinely run several independent sessions in parallel (multiple coding terminals, background research, interactive chat). Even though the GPU executes one request at a time, switching between sessions never triggers a cold prefill from token zero — every session's KV state flows automatically across three cache tiers:

1. **L1 — VRAM:** The most recent session stays live on GPU (`0 ms` restore on consecutive turns).
2. **L2 — DDR5 RAM (auto-sized LRU, `12.0 GiB` on 32 GB systems):** When another session takes the GPU, completed `512`-token global KV blocks plus a `1:1` SWA ring snapshot indexed at `committed_len()` are saved over a `64 MiB` double-buffered pinned DMA ring. Returning to a warm session restores up to `250K` tokens over PCIe 5.0 in **`69.2 ms`** (`~17.6 GB/s`), so the GPU only computes the newly appended tokens.
3. **L3 — Persistent NVMe/SSD (auto-enabled, up to `32.0 GiB`):** Blocks and end-of-turn SWA snapshots are written atomically (`0700`/`0600`) with a model and KV-layout fingerprint. Entries evicted from RAM spill to disk, and shutdown flushes remaining state. Switching back to an evicted session — or restarting the server or machine — loads the session from SSD, promotes it back into DDR5, and continues seamlessly from the exact last turn.

**Correctness guarantees:** Each block uses a single-pass `O(N)` 128-bit chained hash that mixes image `SHA-256` digests so different images of identical resolution never collide. Corrupted or mismatched-fingerprint files are safely ignored at startup, and `--current-date` defaults to `none` so crossing midnight never invalidates cached prefixes.

## System Architecture

![System Architecture: Hardware Memory Map and Data Flow](assets/architecture.svg)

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

No extra flags are needed for daily use: the server auto-detects physical CPU cores for vision (`sysfs`), scales the DDR5 cache cap to host RAM, chooses a writable L3 SSD cache directory and caps it based on free disk space, enables vision automatically when `mmproj` is present (`2048` max tokens per image), and defaults `--current-date` to `none` for cross-day prefix stability.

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

## Low-Level Implementation Details

- **Consumer `sm_120` Tensor-Core prefill (`Int8_L2_26M`):** On consumer Blackwell, `FP32`-acc and `BF16` MMA run at half rate (`87.9` vs `175.8 TFLOPS`). Prefill uses pure-CUDA `INT8` Tensor Cores with `<= 26 MiB` weight slices kept resident inside the `48 MiB` L2 cache — achieving `2 717.5 tok/s` at `16K` without `cuBLASLt` (`150–250 MiB` VRAM saved).
- **Cooperative EXL3 decode & capped `CUDA Graphs`:** Grouped `exl3_mgemm` kernels (`Shapes 1–4, 5, 8`) read the `12.68 GiB` weights once per speculative batch (`M = 16`). The `CUDA Graphs` cache is strictly bounded and keyed by `topk_k ∈ {5, 64}` (`0 MiB` VRAM growth across client `top_k` values). Stochastic decoding automatically repacks unused sibling slots (`S = 0`, e.g., `7,0,9` at `M = 16`) with lossless Leviathan rejection sampling.
- **`0 ULP` verifier isolation:** SoloSpec LoRA reads unrotated pre-Hadamard activations (`x_raw`) while `24`-slot `in_flight_kv` staging and two-phase attention separate verifier/sibling rows from draft rows before `commit_kv` writes the accepted path.
- **Numerical discipline & minimal linkage:** Compiled strictly for `CMAKE_CUDA_ARCHITECTURES=120`; `ldd` links only `libcudart.so.13` and `libpcre2-8.so.0`. Exact IEEE CUDA flags (no `--use_fast_math`) apply to RMSNorm, RoPE, KV quantization, attention, LoRA, and logit softcapping; `--use_fast_math` is restricted to EXL3 kernels.
- **Native tokenizer & POSIX server:** Zero-subprocess C++20 BPE tokenizer (`PCRE2-8` JIT with single-pass UTF-8 check), `60 s` socket timeouts, `int64_t` `max_tokens` bounds, lock-free atomic `/health` counters, and async-signal-safe `SIGINT`/`SIGTERM` worker draining.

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
