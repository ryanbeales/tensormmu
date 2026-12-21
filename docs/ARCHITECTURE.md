# TensorMMU Architecture, Benchmarks & Comparisons

[**← Back to Main README**](../README.md) · [**Qwen4 Guide**](QWEN4.md) · [**Gemma 4 + RTX 5060 Ti Guide**](GEMMA4.md)

This document holds the deeper architectural design, kernel optimizations, historical 80B/167B optimization tables, AWS/Kubernetes scaling notes, and comparisons with other local MoE inference engines.

---

## 1. Hardware-Inspired 3-Tier Virtual Memory Hierarchy

Modern CPUs do not require an entire binary to fit in L1/L2 cache before executing an instruction — they rely on a **Memory Management Unit (MMU)**, **Translation Lookaside Buffer (TLB)**, and tiered caches (`L1 -> L2 -> RAM -> NVMe`). TensorMMU applies that exact architecture to Sparse Mixture-of-Experts (`MoE`) LLMs:

- **L1 GPU VRAM TLB Cache (`1,008 GB/s` on RTX 4090 / `3.35 TB/s` on H100) + `W4A8-dp4a` / `W3A8-dp4a` + `RHT64` MoE Kernels:**
  - Keeps the always-active trunk + hottest `K` 4 KB-aligned `UINT4` or `UINT3` (`TMMU_L1_BITS=3`) expert pages resident in GPU VRAM, with 2-hit scan-resistant L1 admission and persistent warm TLB profiles (`warm_tlb_profile.json`).
  - Uses PTX `ld.global.cs` (`L2::evict_first`) streaming weight loads + `49.5 MiB` hardware L2 SRAM persistence (`CU_ACCESS_PROPERTY_PERSISTING`) for `GatedDeltaNet` recurrent state (`1,234–1,302 GB/s` effective bandwidth).
  - Zero-bank-conflict `dp4a.u32.s32` / `INT8` MMA decode kernels (**`2.08×–3.01×` faster** on `UINT4` and **`1.53×–1.98×` faster** on `UINT3` across `M = 1..8` on RTX 4090) with optional `RHT64` 64-point Hadamard outlier rotation for 3-bit expert accuracy.
- **L2 Zero-Copy Pinned DDR5 (`cuMemHostAlloc` + `UINT4-WINA` / `UINT3-WINA` + Rank-16 Gate Sketch):**
  - Allocates exact-byte device-mapped pinned RAM (eliminating PyTorch `CachingHostAllocator` power-of-2 slab waste).
  - Runs **Gate-First conditional neuron-major PCIe fetch** (inspired by [WINA](https://arxiv.org/abs/2505.19427)): scores neuron salience (`|act(gate)| · ||W_down[:,j]||`) and fetches only the top-`k` `(up_j, down_j)` neuron slabs over PCIe, with offline exact **Co-Activation Strip Permutation** (`TMMU_WINA_STRIP_PERM=1`) grouping correlated neurons into 16-neuron bursts.
  - **In-VRAM Rank-16 Gate Sketch (`TMMU_L2_WINA_SKETCH_RANK=16`):** Pins a tiny low-rank SVD sketch `W_gate ≈ A @ B` (`+209 MiB` VRAM for 30×128 Gemma 4 experts) so Phase-1 neuron scoring runs in VRAM with **0 B PCIe reads**, and `moe_wina_gate_up_down_q3_kernel` streams only the `k_keep` selected neurons' `(gate, up, down)` rows over PCIe with exact gate activation — pushing Gemma 4 26B on RTX 5060 Ti (PCIe Gen4 x8) to **`65.4 tok/s` avg / `69.9 tok/s` peak GSM8K (`5/5`)**.
  - **Router-Tiered Tail Expert Skipping (`TMMU_TAIL_DROP_WEIGHT`, `TMMU_TAIL_DROP_MIN_K`):** Zero-sync CUDA-Graph-safe GPU route pruning that drops tiny-weight tail experts (e.g., `< 6%`) across both L1 and L2 while strictly preserving at least the top-`min_k` experts per token and renormalizing weights.
  - `UINT3-WINA` (`--l2-wina-bits 3`, `32-weights-into-3-uint32`) shrinks L2 pages **`-30%`** (`1.875 -> 1.316 MiB`), fitting `206` experts/layer on 80B or `143` experts/layer on 167B in `13–14 GiB` RAM, and `100%` of `Gemma-4-26B-A4B-it` / `Qwen4-35B-A3B` across L1+L2 with zero NVMe stalls on 8–16 GB GPUs.
- **L3 NVMe Pinned DMA Ring + Zero-VRAM NVMe-Mmap N-gram PLE (`runtime/mmap_ngram.py`):**
  - Streams unmapped cold expert misses behind Shared-MLP compute with CUDA-Graphed `prune_cold_l3_routes` (`--cold-drop-weight`).
  - Serves `Qwen4-35B-A3B`'s `38.2 GiB` and `Qwen3.8-Flash-Next`'s `95.4 GiB` full-`BF16` N-gram PLE tables directly via read-only `MADV_RANDOM` OS `mmap` + deduplicated sorted prefill lookup (`0 B` VRAM, `~0 B` RSS, `~4,000×` less disk I/O than default kernel readahead).

---

## 2. Core Runtime Subsystems

- **Bit-Exact Lossless `BF16` GPU-zram (`ZipServ-TC4`, `--lossless-bf16 core`, `runtime/lossless_bf16_kernels.py`):**
  - Inspired by [ZipServ](https://arxiv.org/abs/2603.17435), replaces variable-length entropy bitstreams with a warp-coalesced **4-bit top-15 exponent bitmap** (`[K/64, N, 64]` `sign_mant` + `[K/64, N, 8]` `exp_4bit` + sorted per-row outlier list for `<0.02%` outliers), achieving **`12.02 bpw` (`-24.9%` VRAM, `0` bit diffs)**.
  - Fuses on-the-fly exponent reconstruction directly into a self-contained NVRTC **PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core kernel** (`1 <= M <= 16`, `1,079 GB/s` effective on RTX 4090 Cold-L2 DRAM — **`1.12×–1.48×` faster than `cuBLAS` BF16**).
  - Hooks directly into Qwen4 `GatedDeltaNet` fused `qkvz` projections (`171.6 tok/s` in `17.90 GiB` VRAM), dense core layers, and GPU-resident Vision/Audio towers (`-493 MiB` across 271 layers on `Gemma-4-E4B-it`).
- **`vAttention` Zero-Recapture CUDA VMM + `INT8` / `RHT32-INT4` KV Cache (`--kv-cache-dtype int8|int4`):**
  - Decouples 64-bit GPU virtual address reservation (`cuMemAddressReserve`) from `2 MiB` physical page mapping (`cuMemMap`) so KV slabs grow (`4K -> 256K+`) and trim (`trim_physical_kv`) with **zero CUDA Graph recaptures** and zero double-allocation copy spikes.
  - Supports symmetric `INT8` (`10.16 MiB / 1K` on `Qwen4-35B-A3B`) and in-register 32-point Randomized Walsh-Hadamard **`RHT32-INT4`** (`--kv-cache-dtype int4`: **`5.62 MiB / 1K`** on Qwen4, `3.56×` smaller & `1.26×` faster 32K Split-K GQA decode than `BF16`, `7.2×` lower outlier-KV error than naive INT4, plus `3.56×` smaller CPU RAM prefix snapshots).
- **Radix Prefix Cache & CUDA-Graphed Multi-Agent Batching (`runtime/radix_prefix_cache.py`, `runtime/multi_agent_batcher.py`):**
  - Tree-structured prefix caching across turns and concurrent coding agents (with SHA-256 image keys for multimodal turns) plus CUDA-graphed `StaticCache` multi-agent batching (`TMMU_MAX_BATCH_SIZE=2..4`).
- **Lossless Stochastic (`temp > 0`) `DFlash` / `DFlash2` + `mtp.*` + `PLD` Speculative Decoding & GPU Grammar Bitmasking:**
  - Supports official Hugging Face `mtp.*` heads (`1.7–2.6 tok/step`), `DFlash` v1 (bidirectional, e.g. `z-lab/gemma-4-26B-A4B-it-DFlash`), and `DFlash2` causal block-diffusion drafters (`incoai/Qwen4-35B-A3B-DFlash2`) with saturation-EMA adaptive block sizing (`B in {6, 8, 10, 12}`), multi-width survival graphs, and `PLD+DFlash2` fusion — with zero FlashInfer/Triton dependencies.
  - Exact Leviathan/Chen residual rejection sampling (`KL = 0`) across **both greedy and stochastic (`temperature > 0`, `top_p`, `top_k`, `repetition_penalty`) sampling**.
  - `<think>...</think>`-aware OpenAI `response_format` (`json_object` / strict `json_schema`) pushdown-automaton NVRTC vocabulary bitmasking (`15.3 µs` for `8 × 248,320` logits on RTX 4090).
- **Zero-Recompile Multimodal `VisionSidecar` (`runtime/vision_sidecar.py`):**
  - Enables OpenAI `image_url` and Anthropic `image` content blocks on top of existing text-only `.tmmu` cartridges without recompiling weights.
  - Auto-extracts only visual tensors (`~852 MiB` on `Qwen4-35B-A3B`) into `<cartridge_dir>/vision.safetensors` with a pure-PIL processor (no `torchvision`/`xgrammar`), automatically keeping vision GPU-resident on 24+ GB GPUs or CPU-offloaded with on-demand PCIe staging on 16 GB GPUs (`TMMU_VISION_DEVICE=auto`), and feeding 3D M-RoPE `position_ids` + `rope_delta` directly into `NVMGraphDecodeRunner`.
- **Precision-First Default + Zero-Recompile Runtime `FP8`/`INT8`/`INT4` GDN Hot-Swap:**
  - Keeps sensitive recurrent gates, routers, QSA indexers, hyper-connections, and N-gram tables in full `BF16`/`FP32` by default, while allowing `--gdn-in-proj-dtype auto|fp8|bf16|int8|int4` at serve time on the **exact same `.tmmu` cartridge** (`-1.50 GiB` in `int8`, `-2.11 GiB` in `int4`, or native Ada/Blackwell `fp8` on `sm_89+`, always keeping `[in_proj_b; in_proj_a]` decay gates in `BF16`).

---

## 3. Large-MoE Optimization Breakdown (`80B` & `167B` on 1× RTX 4090)

### `Qwen3-Next-80B-A3B` (`16.8 -> 62.3 tok/s`, `3.22×` Peak Speedup)

Benchmarked back-to-back on the exact same 5-problem GSM8K suite on a single RTX 4090 (24 GB) + 32 GB DDR5 PC:

| Milestone | L1 / L2 Slots | Mean `tok/s` | Peak `tok/s` | L3 NVMe Misses | `TLB` Hit % | GSM8K |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **1. Baseline `UINT4`** (`L2=94`, no WINA / MTP / Lookahead) | `170 / 94` | `16.79` (`1.00×`) | `19.37` (`1.00×`) | — | `92.8%` | `5/5` |
| **2. + Exact-Byte `cuMemHostAlloc` L2 + Lookahead + `UINT4-WINA` + Native `mtp.*` (`K=1`)** | `170 / 137` | `21.55` (`1.28×`) | `29.83` (`1.54×`) | `14,377` | `96.6%` | `5/5` |
| **3. + CUDA-Graphed Cold L3 Drop (`9%`) + Dynamic Warm `K=2` MTP** | `170 / 137` | `28.18` (`1.68×`) | `38.46` (`1.99×`) | `5,920` (`-59%`) | `98.3%` | `5/5` |
| **4. + `UINT3-WINA 65%` Cold L2 (`1.316 MiB/exp`, `-30%` RAM)** | `170 / 196` | `29.46` (`1.75×`) | `40.32` (`2.08×`) | `3,497` (`-76%`) | `99.0%` | `5/5` |
| **5. + Hybrid-KV VRAM Reclaim + All-Hit Fast Piecewise + `two_tier` (Cold)** | `191 / 206` | `31.20` (`1.86×`) | `48.25` (`2.49×`) | `3,106` | `99.4%` | `4/5`* |
| **6. + Persistent Warm TLB Profile (`warm_tlb_profile.json` Restart)** | **`186 / 206`** | **`39.66` (`2.36×`)** | **`62.34` (`3.22×`)** | **`1,125` (`-92%`)** | **`99.8%`** | **`5/5`** |

```powershell
# Default conservative serve (UINT4-WINA 50%, cold-drop 6%):
tmmu serve --model checkpoints/Qwen3-Next-80B-A3B-Instruct.tmmu --port 8000

# Turbo 80B mode (UINT3-WINA 65% + ColdDrop 9%, up to 62.3 tok/s on RTX 4090 + 32 GB RAM):
tmmu serve --model checkpoints/Qwen3-Next-80B-A3B-Instruct.tmmu --l2-wina-bits 3 --l2-wina-ratio 0.65 --cold-drop-weight 0.09
```

### `Qwen3.8-Flash-Next` (`167B` / `335 GiB` BF16) on `24 GB VRAM + 23.5 GB RAM`

Running `Qwen/Qwen3.8-Flash-Next` on only `47.5 GiB` combined VRAM+RAM (where vLLM, SGLang, and KTransformers OOM, and standard `llama.cpp` Q4_K_M thrashes NVMe at `~1–3 tok/s`):

| Milestone (`Qwen3.8-Flash-Next`, 1× RTX 4090 + 23.5 GB WSL2 RAM) | Decode `tok/s` | `ms/tok` | `tok/step` | MTP Accept % | `TLB` Hit % | PCIe MB/tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Initial bring-up** (eager PyTorch GDN fallback, no graphs, PLD) | `0.84` (`1.0×`) | `1,184.0` | `1.43` | `58.3%` | `88.40%` | `438.3` |
| **2. + Fused NVRTC GDN + `piecewise_graph` + INT8 KV (`cold_drop=0.09`)** | `5.21` (`6.2×`) | `191.9` | `1.50` | `55.0%` | `95.24%` | `313.4` |
| **3. + Native 4-Stream MTP + `cold_drop=0.13`** | **`9.04` (`10.8×`)** | **`110.7`** | **`2.55`** | **`81.8%`** | **`98.45%`** | **`160.8`** |

- **Mixed-Precision Layout:** Full **BF16** for the `95.4 GiB` NVMe-mmap N-gram PLE table, token embeddings, RMSNorms, routers, hyper-connections, GDN conv1d, and MTP fusion; full **FP32** for GatedDeltaNet recurrent states; **INT8** for attention projections, shared experts, `lm_head`, and KV caches; **UINT4** (`group_size=64`) for L1/L3 routed experts; **3-bit WINA** (`65%` keep ratio) for L2 RAM experts.
- **Hardware Bottleneck Note:** On `23.5 GiB` RAM, `210/512` (`41%`) of experts fit in L1 VRAM + L2 RAM (`~160 MB/tok` L3 NVMe reads); on `64+ GiB` RAM hosts, 100% of experts fit in L1+L2 with zero NVMe stalls.

---

## 4. Scaling on Cloud GPUs & Kubernetes

TensorMMU automatically scales `vm_mode`, L1 `tlb_slots`, and L2 Zero-Copy pinned RAM based on detected GPU VRAM and host RAM — using the **exact same `.tmmu` cartridge**:

- **`g5.2xlarge` / `g6.2xlarge` (24 GB A10G / L4):** Runs 26B–80B Sparse-MoE models in `vm_paged` mode (`L1 + L2 Zero-Copy + L3 NVMe`). *(Avoid `g4dn` T4 `sm_75`, which lacks Ampere BF16/Tensor features — `tmmu check` catches and blocks it.)*
- **`g6e.2xlarge` / `g6e.4xlarge` (48 GB L40S + 64–128 GB RAM):** Promotes 26B/35B models to `all_resident` (`UINT4`), and maps 100% of `Qwen3-Next-80B`'s 44 GB cartridge across L1 VRAM + L2 Zero-Copy (`full_graph`, zero NVMe faults).
- **`p4d` / `p5` (80 GB A100 / 80 GB H100 / 141 GB H200):** Promotes 80B cartridges to `all_resident` inside HBM, or unlocks 200B–400B+ Sparse-MoE models on a single GPU via `vm_paged` tiering.

### Kubernetes Health Probes (`deploy/k8s-deployment.yaml`)

| Endpoint | Purpose | While Downloading / Compiling / Loading | When Model Loaded |
| :--- | :--- | :--- | :--- |
| `GET /livez` (`/healthz`) | K8s `livenessProbe` | `200 OK` (`{"alive": true, "ready": false, "state": "compiling", ...}`) | `200 OK` |
| `GET /readyz` | K8s `readinessProbe` | `503 Service Unavailable` + `Retry-After: 10` | `200 OK` |
| `POST /v1/messages` | Anthropic Messages + Tools | `503` (`overloaded_error`, includes `state` & `progress_pct`) | `200 OK` / SSE |
| `POST /v1/chat/completions` | OpenAI Chat + Tools | `503` (`model_not_ready`, includes `state` & `progress_pct`) | `200 OK` / SSE |

---

## 5. Related Work, Alternatives & Architectural Lineage

### Alternative Local MoE & Hybrid Inference Engines

- **[Basalt (`basaltllm.com`)](https://basaltllm.com):** Blackwell-native (`sm_120`/`sm_121`) local inference engine shipping self-contained `.basalt` packs (weights, vision, `INT8` hyper-connections, and bundled `MTP`/`DFlash2` drafters) using hardware `NVFP4`/`MXFP8` Tensor Cores, mixed-bitrate `STQ-Trellis` (`1.5–4.0 bpw`) per-expert packs, quantized `N-gram PLE` (`--ple-io ram|direct`), and VRAM+RAM expert tiering. **Where TensorMMU differs:** TensorMMU runs across `sm_80+` (Ampere/Ada/Hopper/Blackwell, including RTX 4090 `sm_89`) directly from Hugging Face `.safetensors`, keeps `N-gram PLE` (`mmap`), hyper-connections, and `GatedDeltaNet` trunks in native `BF16`/`FP32` by default, and adds Gate-First `WINA` L2 Zero-Copy + L3 NVMe paging for larger 80B–167B MoEs.
- **[Magnitude (`magnitudedev/magnitude`)](https://github.com/magnitudedev/magnitude):** Rust/Seismic local agent engine that tiers Sparse-MoE weights across `GPU VRAM -> System RAM -> NVMe` with `DFlash` / `DFlash2` across Metal, CUDA, Vulkan, and CPU. **Where TensorMMU differs:** Magnitude prioritizes cross-platform support and whole-model low-bit quantization (`NVFP4` / `Q2_0`), whereas TensorMMU targets NVIDIA CUDA Graphs and Zero-Copy `WINA` TLB paging while keeping sensitive recurrent trunks (`GatedDeltaNet`), routers, QSA indexers, and zero-VRAM `N-gram PLE` tables in **native `BF16`/`FP32` precision** directly from Hugging Face `.safetensors`.
- **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata), [PolyStrata (`simplexai-labs/PolyStrata`)](https://github.com/simplexai-labs/PolyStrata) & [MoMoE (`aflin/momoe`)](https://github.com/aflin/momoe):** Specialized C++/`llama.cpp` forks combining aggressive `2–3 bit` (`IQ2_XS` / `IQ3`) GGUF quants, native MTP drafting, and concurrent CPU `AVX-512` compute for non-cached experts. **Where TensorMMU differs:** TensorMMU runs **100% of experts on the GPU** compiled directly from Hugging Face `.safetensors` — paging across VRAM, zero-copy DDR5, and NVMe inside CUDA Graphs (even on 24–32 GB consumer PCs or CPU-constrained Kubernetes pods).
- **[Colibrì (`JustVugg/colibri`)](https://github.com/JustVugg/colibri):** Pure-C hierarchical engine (`NVMe -> RAM -> VRAM`) using async C file I/O (`pread` / `io_uring`) and persistent `.coli_usage` hot-store pinning. **When to prefer Colibrì:** ultra-giant 400B–744B MoEs on disk-bound consumer PCs with zero Python dependencies. **Where TensorMMU differs:** targets maximum single-GPU speed and full OpenAI/Anthropic agent serving in the 26B–167B+ regime via `cudaHostAllocMapped` L2 Zero-Copy, CUDA Graphs, `DFlash`/`DFlash2`, and native tool calling.
- **[Adaptive KV Streaming (`RaymondHuang210129/llama.cpp-adaptive-kv-streaming`)](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming):** Orthogonal and complementary — pages long-context KV blocks from System RAM when weights fit in VRAM, whereas TensorMMU pages MoE weights while growing a `vAttention` GPU-resident `INT8`/`RHT32-INT4` KV cache on demand.
- **`llama.cpp` (`-ot` expert offload) & `KTransformers`:** Offload cold MoE experts to host CPU cores (`AVX-512` / `AMX`). Great on 8–12 channel server CPUs; TensorMMU executes 100% of active experts on NVIDIA GPU SMs via L1 TLB + L2 Zero-Copy so 2-channel DDR5 desktops aren't bottlenecked by CPU GEMV threads.
- **Unified-Memory Engines (`Halogen Flash Server`, `MLX`):** Achieve `~37–45+ tok/s` on 80B MoEs when the entire model sits in 128 GB+ unified memory (AMD Strix Halo / Apple M-series Ultra). TensorMMU brings tiered virtual memory to discrete NVIDIA GPUs (`8 GB`–`141 GB`).

### Research Lineage & Cited Papers

TensorMMU builds on and adapts several key hardware-aware LLM inference papers into self-contained NVRTC kernels:

- **ZipServ ([arXiv:2603.17435](https://arxiv.org/abs/2603.17435)):** *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression* — inspired TensorMMU's bit-exact 4-bit Tensor Core lossless `BF16` GPU-zram (`ZipServ-TC4`, `runtime/lossless_bf16_kernels.py`).
- **WINA ([arXiv:2505.19427](https://arxiv.org/abs/2505.19427), [microsoft/wina](https://github.com/microsoft/wina)):** *WINA: Weight Informed Neuron Activation for Accelerating Large Language Model Inference* — foundation for TensorMMU's Gate-First `UINT3/4-WINA` L2 Zero-Copy paging, extended with Co-Activation Strip Permutation and In-VRAM Rank-16 Gate Sketches (`runtime/moe_tlb_kernels.py`).
- **DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)):** *DFlash: Block Diffusion for Flash Speculative Decoding* — powers TensorMMU's bidirectional `DFlash` v1 (Gemma 4) and causal `DFlash2` (Qwen4) parallel block-diffusion drafters (`runtime/dflash2_drafter.py`).
- **vAttention ([arXiv:2405.04437](https://arxiv.org/abs/2405.04437)):** *vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention* — inspires TensorMMU's zero-recapture CUDA VMM growable KV cache (`runtime/vattention_kv.py`).

### From `NeuralVM` to `TensorMMU`

This project began under the working name **`NeuralVM`** (*Neural Virtual Machine*) exploring SVD hot-skeleton + cold-neuron paging on *dense* models (Phases 1–5 and B–E, preserved in `benchmarks/`). Those experiments proved that post-hoc dense FFN paging breaks down because dense layers activate 100% of channels per token — whereas **native Sparse-MoE routing (`1.95%–6.25%` active weights)** and **deterministic host lookup tables (`PLE` / DeepSeek *Engram*)** provide true hardware locality where a GPU MMU + TLB + L1/L2/L3 cache hierarchy runs losslessly at interactive agent speeds.
