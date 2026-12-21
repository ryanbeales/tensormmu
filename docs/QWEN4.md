# Running & Tuning `Qwen/Qwen4-35B-A3B` in TensorMMU

[**← Back to Main TensorMMU README**](../README.md) · [**Gemma 4 + RTX 5060 Ti Guide**](GEMMA4.md) · [**Architecture Deep-Dive**](ARCHITECTURE.md)

This guide documents how TensorMMU (`v0.6.50`) compiles, quantizes, and serves **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`), why specific components are kept in full `BF16`/`FP32` precision (with opt-in [ZipServ](https://arxiv.org/abs/2603.17435)-inspired bit-exact lossless `BF16` GPU-zram saving `-24.9%` VRAM at `0` bit diffs) while others use custom NVRTC CUDA kernels, how `VisionSidecar` and multi-agent batching work, what context windows fit in VRAM, and what performance to expect from **8 GB entry-level GPUs (RTX 5060)** up to **32 GB flagship GPUs (RTX 5090)** and datacenter HBM cards.

---

## 1. Architecture At a Glance (`Qwen4-35B-A3B`)

`Qwen4-35B-A3B` combines five distinct mechanisms in a 40-layer hybrid backbone (`~75B` total raw parameter capacity on disk when counting its `38.15 GiB` N-gram table and native `MTP` layer, with only **`3.0B` active trunk+MoE parameters per token**):

1. **3:1 Hybrid Sequence Mixing (`40` layers):**
   - **`30` `GatedDeltaNet` (`linear_attention`) layers:** Linear recurrent state (`[1, 32, 128, 128]` `FP32` = `2 MiB/layer`, `0 B/token` growth) + 4-tap causal depthwise `conv1d` + sigmoid-gated `RMSNormGated`.
   - **`10` `Qwen4MoeTextAttention` (`full_attention` / QSA) layers:** Grouped-Query Attention (`16` query heads, `2` KV heads, `head_dim = 256`, sigmoid output gate) paired with a **Query-Aware Sparse Attention (`QSA`) Indexer** (`4:1` key-block compression, selecting at most `2,048` historical KV tokens per query regardless of total sequence length).
2. **Fine-Grained Sparse MoE (`40` layers):** `256` routed SwiGLU experts (`2048 × 512` each, Top-8 active per token) + `1` always-active shared expert per layer.
3. **4-Stream Hyper-Connections (`81` `GatedResidual` blocks):** Widens the residual stream `4×` (`4 × 2048 = 8,192`) with learned dynamic mixing before every attention block, every MoE block, and the final output mixer.
4. **Layer-1 Hashed N-Gram Per-Layer Embedding (`PLE`):** A **`38.15 GiB`** `BF16` multi-head hashed N-gram lookup table + gated dilated depthwise convolution injected at Layer 1.
5. **Native 4-Stream Multi-Token Prediction (`mtp.*`):** Official 1-layer sparse-MoE (`256` experts) speculative drafter operating directly on the 4-stream hyper-connection state.

In naive `BF16`, loading `Qwen4-35B-A3B` + its N-gram PLE table requires **`> 110 GiB` of VRAM**. On a single 24 GB RTX 4090, TensorMMU runs the entire model at **`143.9 – 212.0 tok/s`** greedy (`123.2 tok/s` stochastic `temp=0.7`) with `DFlash2`, **`157.3 tok/s` aggregate across 4 concurrent coding agents**, and full multimodal vision (`Qwen4MoeVisionModel` `851.8 MiB`) inside **`19.12 GiB` VRAM** (`17.73 – 18.10 GiB` text-only) — and scales down to **8 GB–16 GB GPUs** via L2 Zero-Copy paging.

---

## 2. What We Quantized & Tuned vs. What We Left Alone

Whole-model `Q3_K` / `Q4_K` quantization treats every matrix equally, degrading recurrent state stability and router accuracy on long agent sessions. TensorMMU uses an explicit **sensitivity-aware mixed-precision split**:

### Per-Component Bit-Depth & Residence Table

| Model Component | Count / Shape | Precision in TensorMMU | Residence (`24 GB` Config) | Footprint | Status |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Token Embeddings** (`embed_tokens`) | `248,320 × 2048` | **16-bit (`BF16`)** | **Zero-Copy Pinned RAM** (`CpuOffloadEmbedding`) | `0.95 GiB` RAM (`0 B` VRAM) | **Left unquantized** (CUDA-Graph-chained GPU lookup) |
| **Layer-1 N-Gram PLE Table** | `ngram_ple_layer_001` | **16-bit (`BF16`)** | **NVMe `mmap`** (`MADV_RANDOM`) | `38.15 GiB` disk (`0 B` VRAM) | **Left unquantized** (`O(1)` OS page reads) |
| **PLE Gate, Conv1d & Norms** | Layer `1` | **16-bit (`BF16`)** | GPU VRAM | `~18 MiB` | **Left unquantized** |
| **4-Stream Hyper-Connections** | `81 × GatedResidual` | **16-bit (`BF16`)** + **`FP32`** accum | GPU VRAM (`qwen4_hc` NVRTC) | `~52 MiB` | **Left unquantized** (fused into NVRTC kernels) |
| **GDN Recurrent State & `A_log`** | `30` layers | **32-bit (`FP32`)** | GPU VRAM (`[1, 32, 128, 128]`) | **`60 MiB` flat** (`0 B/tok`) | **Left unquantized** (prevents drift over 100K tok) |
| **GDN Input Projections, `conv1d` & `RMSNormGated`** | `30` layers (`in_proj_qkv/z/b/a`) | **16-bit (`BF16`)** or **`FP8`** (`--gdn-in-proj-dtype auto\|fp8\|bf16\|int8\|int4`, `b/a` always `BF16`) | GPU VRAM (fused single `in_proj` + Split-V NVRTC) | `~3.21 GiB` *(`1.71 GiB` in `fp8`/`int8` / `1.10 GiB` in `int4`)* | **Zero-recompile runtime precision hot-swap** |
| **GDN Output Projection** (`out_proj`) | `30` layers (`4096 -> 2048`) | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` / `vec16`) | `~240 MiB` | **Quantized + tuned** |
| **QSA Attention Projections** (`q/k/v/o_proj`) | `10` layers | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` / `vec16`) | `~380 MiB` | **Quantized + tuned** |
| **QSA Indexer + `q_norm` / `k_norm`** | `10` layers | **16-bit (`BF16`)** | GPU VRAM (Flash-Sparse-QSA) | `~22 MiB` | **Left unquantized** (exact top-`2048` block recall) |
| **MoE Top-8 Routers** (`mlp.gate`) | `40` layers (`2048 -> 256`) | **16-bit (`BF16`)** + **`FP32`** softmax | GPU VRAM | `~40 MiB` | **Left unquantized** (zero expert-routing shift) |
| **Shared Dense Experts** (`gate/up/down`) | `40` layers | **8-bit (`INT8`)** row-wise (`BF16` gate) | GPU VRAM (`dp4a` / `vec16`) | `~125 MiB` | **Quantized + tuned** |
| **Routed MoE Specialists** (`256/layer`) | **`10,240` experts** | **3-bit (`UINT3` + `RHT64`)** group-`64` (`3.50 bpw` eff.; `UINT4` on disk / `32+ GB` GPUs) | **GPU L1 VRAM** (`256/256` on 24 GB; tiered `L1+L2` on 8–16 GB) | **`12.66 GiB`** (`UINT3`) / `16.30 GiB` (`UINT4`) | **Quantized + `dp4a` / `INT8` MMA + `RHT64`** |
| **Output Vocab Head** (`lm_head`) | `2048 -> 248,320` | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` @ `908 GB/s`) | `~485 MiB` | **Quantized + `dp4a` tuned** (`23×` faster) |
| **Native 4-Stream `MTP` Drafter** | `1` layer + `256` experts | **`INT8`** core + **`BF16`** HC + **4-bit (`UINT4`)** group-`64` experts | GPU VRAM (`100%` L1 resident) | `~534 MiB` | **Quantized + confidence-tuned** (`K=2, 0.55`) |
| **Optional `DFlash2` Block-Diffusion Drafter** | `5` GQA layers (`395M`, adaptive `B in {6,8,10,12}`) | **16-bit (`BF16`)** weights & `2048`-win KV *(opt-in `TMMU_DFLASH_DTYPE=int8`)* | GPU VRAM (+ opt-in Zero-Copy RAM codebooks) | `~755 MiB` *(`~512 MiB` w/ ZC codebooks; replaces `MTP`)* | **Lossless greedy & `temp > 0` parallel drafting (`--draft-mode dflash`)** |
| **Vision Sidecar (`Qwen4MoeVisionModel`)** | Zero-recompile multimodal sidecar | **16-bit (`BF16`)** | **GPU VRAM** on `24+ GB` / **CPU RAM + PCIe staging** on `16 GB` (`TMMU_VISION_DEVICE=auto`) | `~852 MiB` *(or `0 B` steady VRAM on 16 GB)* | **Auto-extracted to `vision.safetensors`; M-RoPE CUDA Graph decode** |
| **Active Decode KV Cache** | `10` QSA + `1` MTP | **`INT8`** default (`10.2–12.2 MiB / 1K`) or **`RHT32-INT4`** (`--kv-cache-dtype int4`, **`5.62 MiB / 1K`**) | `vAttention` CUDA VMM GPU VRAM (+ `RadixPrefixCache`) | **`5.62 – 12.16 MiB / 1K` tok** | **Zero-recapture growable VMM + Split-K GQA** |

### Why We Left Those Specific Parts Unquantized

1. **`GatedDeltaNet` Inputs (`in_proj_qkv/z/b/a`), `conv1d`, `A_log`, and Recurrent State (`BF16`/`FP32`):** Unlike standard softmax attention (which re-attends to raw past tokens on every step), `GatedDeltaNet` compresses the entire prompt history into a fixed `[32, 128, 128]` matrix via multiplicative decay `exp(g_t)` and rank-1 delta updates. Quantizing `in_proj_qkv/b/a` or storing recurrent state below `FP32` introduces compounding drift over 20K–100K token coding sessions. Keeping the recurrent core in native `BF16`/`FP32` costs only `~1.6 GiB` over `INT8` while preserving full trunk precision.
2. **MoE Routers, QSA Indexers & 4-Stream Hyper-Connections (`BF16`):** Combined across all 40 layers, routers (`40 MiB`), QSA indexers (`22 MiB`), and 81 hyper-connection mixers (`52 MiB`) total **`~114 MiB`** (`0.6%` of VRAM). Leaving them in `BF16` with `FP32` reductions guarantees zero expert misrouting and identical sparse block selection up to `100K+` context.
3. **Embeddings (`0.95 GiB`) & Layer-1 N-Gram PLE (`38.15 GiB`) (`BF16`):** Because input token IDs are known deterministically before Layer 0, both tables only ever fetch `1–4` rows per decode step (`< 32 KB`). Offloading `embed_tokens` to CPU RAM (`TMMU_CPU_EMBED=1`) and mapping the `38.15 GiB` PLE file with `MADV_RANDOM` (`runtime/mmap_ngram.py`) reduces their GPU VRAM cost to **literally `0 B`** with zero quantization loss.

### Kernel & Runtime Optimizations Applied

| Optimization | Files | Impact Measured on RTX 4090 |
| :--- | :--- | :--- |
| **`dp4a.s32.s32` (`M>=2`) & `vec16` (`M=1`) `INT8` Linear Kernels** | `runtime/quant_linear_phase_c.py` | `248K`-vocab `lm_head`: **`14.51 ms -> 0.56 ms`** (`25.9×` faster, `908 GB/s` = 90% peak GDDR6X BW, `cos=0.999996`) |
| **Register-Unrolled SMEM + 8-Warp Split-K `UINT3-L1` MoE Decode** | `runtime/moe_tlb_kernels.py` | Eliminates NVRTC `MAX_M` local-memory array spills + unpacks 64 `UINT3` weights once across all `M` tokens (`40` layers @ `M=5`: **`43.73 ms -> 6.75 ms`**, `6.5×` faster, `cos=1.000000`) |
| **Tensor-Core `BF16` Grouped MoE Prefill (`tc_batch=32` `bmm`)** | `runtime/moe_tlb_kernels.py`, `runtime/moe_expert_tlb.py` | Replaces 8-token FP32 SIMT waves with direct `UINT3/4 -> BF16` Tensor-Core `torch.bmm` + fused SwiGLU epilogue (`40` layers @ `M=1024`: **`1,160 ms -> 404 ms`**, `2.9×` faster, `cos=0.999989`) |
| **ZipServ-Inspired Lossless `BF16` GPU-zram (`ZipServ-TC4`, `--lossless-bf16 core`)** | `runtime/lossless_bf16_kernels.py`, `runtime/vision_sidecar.py` | Bit-exact 4-bit top-15 exponent compression (`12.02 bpw`, `0.015%` outliers, **`0` bit diffs**) fused with PTX `mma.sync.m16n8k16` Tensor Cores (`1,079 GB/s` effective, **`1.12×–1.48×` faster than `cuBLAS`** on Cold-L2 DRAM); compresses GDN `in_proj_{qkv,z}` + `VisionSidecar` (`-24.9%` VRAM) while pushing live Quicksort decode to **`171.6 tok/s`** in `17.90 GiB` VRAM |
| **Fused `BF16` GDN `in_proj` + 128-CTA Split-V Prefill & Unrolled Decode** | `runtime/qwen3_next_kernels.py` | Fuses `in_proj_{qkv,z,b,a}` (`120 -> 30` GEMMs, `0 B` extra VRAM), unrolls `K=128` recurrence, and adds zero-barrier 1-warp Split-V prefill (`30` GDN layers @ `1K`: **`232 ms -> 27.4 ms`**, **`8.5×` faster**) |
| **Fused NVRTC 4-Stream Hyper-Connection & GDN Gated-Norm Kernels** | `runtime/qwen4_hc_kernels.py`, `runtime/qwen3_next_kernels.py` | Collapses ~1,600 PyTorch launches across `81` `GatedResidual` blocks (`2.85 -> 0.90 ms` at `M=1`) + fuses `RMSNormGated(sigmoid)` into GDN recurrence |
| **Fused NVRTC Online Flash-Sparse-QSA GQA Prefill Kernel** | `runtime/qwen4_hc_kernels.py` | Replaces HF's `[1, 1, T, L]` dense mask + `3.62 GiB` FP32 SDPA fallback: **`622.5 ms -> 9.68 ms/layer`** at 48K (`64×` faster, **`0 B`** scratch VRAM, `cos=1.000000` vs FP32 gold); **`55K` cold prefill `455.5s -> 43.2s` (`10.5×` faster)** |
| **Chained Multi-Step `K`-Draft `NativeMTP` CUDA Graph + Zero-Copy Embed** | `runtime/native_mtp.py`, `runtime/mmap_ngram.py` | Captures all `K` (`1..6`) MTP draft steps + Zero-Copy GPU embedding lookups into **one** sync-free CUDA Graph; Split-K GQA cuts 18K MTP attn `10.2 -> 1.0 ms` |
| **CUDA-Graphed `DFlash2` Adaptive Block-Diffusion + `PLD` Fusion** | `runtime/dflash2_drafter.py`, `runtime/cuda_graph_decode.py` | Taps target layers `[19, 23, 27, 31, 35]` inside target CUDA Graphs (`0` extra syncs), adapts `B in {6,8,10,12}` via saturation-EMA + multi-width survival graphs, and supports exact `KL=0` stochastic (`temp > 0`) verification |
| **Zero-Recompile Opt-In `FP8` / `INT8` / `INT4` GDN `in_proj`** | `runtime/qwen3_next_kernels.py`, `decompiler/nvm_serializer.py` | Passing `--gdn-in-proj-dtype auto\|fp8\|bf16\|int8\|int4` live-swaps `[in_proj_qkv; in_proj_z]` (native Ada/Blackwell `FP8` on `sm_89+`, or `-1.50..-2.11 GiB` in `INT8`/`INT4`) while keeping `[in_proj_b; in_proj_a]` decay gates in `BF16` |
| **Zero-Recompile `VisionSidecar` + M-RoPE + `RadixPrefixCache` + Multi-Agent Batching** | `runtime/vision_sidecar.py`, `runtime/radix_prefix_cache.py`, `runtime/multi_agent_batcher.py` | Adds OpenAI `image_url` / Anthropic `image` support without recompiling `.tmmu` cartridges (`852 MiB` GPU-resident on 24 GB or CPU-offloaded on 16 GB, with 1-image GPU micro-batching in `v0.6.22`), SHA-256 image-aware Radix prefix caching, and CUDA-graphed `StaticCache` multi-agent batching (`157.3 tok/s` aggregate @ `batch=4`) |
| **Graceful VRAM Pressure Relief, Incremental KV Eviction & Prefill Slack Guard** | `runtime/cuda_graph_decode.py`, `runtime/openai_server.py`, `runtime/multi_agent_batcher.py` | Evicts `BF16` prefill `DynamicCache` layer-by-layer as `INT8` static KV binds (`55K` peak VRAM **`19.85 GiB`**, `+2.12 GiB` delta, zero WSL2 WDDM paging) and automatically relieves VRAM pressure / recovers from transient OOMs (`v0.6.21`) |
| **CUDA 12.8 (`cu128`) + Forward-Compatible NVRTC PTX Fallback** | `runtime/nvrtc_utils.py`, `Dockerfile` | Native cubin + PTX fallback across Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100/120`) |

---

## 3. Measured RTX 4090 Performance & Context Window Scaling

### Live `v0.6.50` / `v0.6.8` Benchmarks (RTX 4090 24 GB, `DFlash2` + `ZipServ-TC4` Lossless `BF16` GDN + GPU-Resident `VisionSidecar`)

Measured live inside Kubernetes on **WSL2 (`1× RTX 4090 24 GB`, `22.45 GiB` usable VRAM, CUDA 12.8)** with `TMMU_L1_BITS=3`, `TMMU_TLB_SLOTS=256` (`all_resident`), `TMMU_GDN_IN_PROJ_DTYPE=bf16`, `TMMU_LOSSLESS_BF16=core` (`ZipServ-TC4`, `0` bit diffs), `TMMU_TAIL_DROP_WEIGHT=0.0`, `TMMU_DRAFT_MODE=dflash` (`incoai/Qwen4-35B-A3B-DFlash2`), `TMMU_CPU_EMBED=1`, and `Qwen4MoeVisionModel` (`gpu_resident`), steady allocated VRAM **`17.90 GiB`** (`18,331 MiB` with lossless BF16, down from `19.12 GiB`):

| Workload (Live, 1× RTX 4090) | Prompt / Gen | Sampling | TTFT | Decode / Throughput | Notes |
| :--- | :---: | :---: | ---: | ---: | :--- |
| **Code Generation — Quicksort (`v0.6.48+`, `ZipServ-TC4`)** | `32 / 192` | Greedy (`t=0.0`) | **`0.35 s`** | **`171.6 tok/s`** | End-to-end wall speed w/ lossless `BF16` GDN + `DFlash2` (`17.90 GiB` VRAM) |
| **GSM8K Math Reasoning (CoT)** | `90 / 512` | Greedy (`t=0.0`) | **`0.41 s`** | **`168.1 tok/s`** | `148.3 tok/s` end-to-end *(up to **`212.0 tok/s`** on shorter GSM8K CoT)* |
| **Code Generation — Dijkstra (`heapq`)** | `48 / 512` | Greedy (`t=0.0`) | **`0.40 s`** | **`143.9 tok/s`** | `129.5 tok/s` end-to-end |
| **Stochastic Code Generation — Thread-Safe LRU** | `44 / 512` | **Stochastic (`t=0.7`)** | **`0.39 s`** | **`123.2 tok/s`** | Lossless `KL=0` residual `DFlash2` verification (`112.7 tok/s` end-to-end) |
| **3.3K Cold Code Context** | `3,270 / 256` | Greedy (`t=0.0`) | **`2.99 s`** | **`88.0 tok/s`** | `~1,093 tok/s` cold prefill |
| **Multi-Agent Batch (`batch=2` concurrent)** | `2 × 256` | Greedy (`t=0.0`) | — | **`120.1 tok/s` agg.** | **`60.0 tok/s`** per agent (end-to-end incl. prefill) |
| **Multi-Agent Batch (`batch=4` concurrent)** | `4 × 256` | Greedy (`t=0.0`) | — | **`157.3 tok/s` agg.** | **`39.3 tok/s`** per agent (end-to-end incl. prefill) |

### Extended Context-Scaling & Drafter Comparison (RTX 4090 24 GB)

Measured on the same RTX 4090 (`all_resident` `256/256` `UINT3`, `17.73 – 18.10 GiB` text-only VRAM):

| Workload | Prompt Tokens | Cache State | TTFT | Decode Throughput | Notes |
| :--- | ---: | :---: | ---: | ---: | :--- |
| **GSM8K Math Reasoning (`DFlash2` `B=8`, CoT)** | `~60` | Warm | `0.36 s` | **`211.99 tok/s`** (`4.72 ms/tok`) | **`5.95 tok/step`**, `72.1%` accept (`77.5` raw `K=0`) |
| **HumanEval Python + CoT (`DFlash2` `B=8`, 1024 tok)** | `~75` | Warm | **`0.31 s`** | **`146.94 tok/s`** (`6.81 ms/tok`) | **`4.69 tok/step`**, `52.8%` accept (`83.3` raw `K=0`) |
| **Code Generation (`K=0`, raw)** | `~40` | Warm | `0.48 s` | **`91.82 tok/s`** (`10.89 ms/tok`) | No drafting |
| **Code Generation (`K=2` Native MTP)** | `~40` | Warm | **`0.29 s`** | **`128.31 tok/s`** (`7.79 ms/tok`) | `2.22–2.32 tok/step`, `78–84%` MTP accept |
| **Medium Context Spec & Prose (`DFlash2` / `K=2`)** | `~2,600` | Warm | **`1.22 s`** | **`111.32 – 114.83 tok/s`** | **`~2,130` prefill tok/s** (`79.8–85.9` raw `K=0`) |
| **18K Long Context (Cold)** | `~18,000` | Cold | **`10.46 s`** | **`61.77 tok/s`** | **`~1,720` prefill tok/s** (`2.3×` faster Tensor-Core + Split-V) |
| **18K Long Context (Warm Prefix)** | `~18,000` | Warm (`CPU LRU`) | **`2.63 s`** | **`72.76 tok/s`** | `13.74 ms/tok`, `78.5%` MTP accept |
| **55K Agent/Cron Context (Cold)** | `~55,000` | Cold | **`43.24 s`** | **`33.90 tok/s`** *(64-tok reply)* | `~1,270` prefill tok/s (`10.5×` faster vs `455.5s`); `19.85 GiB` peak VRAM |
| **55K Agent/Cron Context (Warm Prefix)** | `~55,000` | Warm (`CPU LRU`) | **`3.23 s`** | **`60.24 tok/s`** | `16.60 ms/tok`, `2.42 tok/step`, `86.0%` MTP accept |

### Context Window Scaling (`12.16 MiB / 1K` Decode KV Growth)

Because `30/40` layers use constant-memory `GatedDeltaNet` states (`60 MiB` total at any length) and the NVRTC Flash-Sparse-QSA kernel allocates `0 B` of attention masks:

- **Steady-State Decode KV Growth:** **`12.16 MiB / 1K` tokens** (`10.16 MiB` `INT8` main KV + `2.00 MiB` `BF16` MTP KV = **`~1.19 GiB` per `100,000` tokens**).
- **Cold-Prefill Peak Overhead:** **`~38 MiB / 1K` tokens** above steady base VRAM (temporary `BF16` prefill KV + `4:1` compressed QSA block-indexer scores, freed immediately when `INT8` decode KV binds).
- **Architectural Limit:** **`1,048,576` tokens (`1M`)** (`max_position_embeddings = 1048576`, `rope_theta = 10,000,000`).
- **Practical Single-Card Context Windows on RTX 4090 (24 GB):**
  - **`256/256` `UINT3` (`17.73 GiB` base, `114.8 – 128.3 tok/s`):** Up to **`~105K – 115K` tokens** under WSL2 (`22.45 GiB` usable VRAM) or **`~135K – 145K` tokens** on native headless Linux (`23.6 GiB` usable VRAM) with zero WDDM/PCIe thrashing.
  - **`192/256` `UINT3` + `64` L2 (`14.46 GiB` base, `70 – 82 tok/s`):** Up to **`~185K – 200K` tokens** under WSL2 (`+3.29 GiB` pinned DDR5 RAM).

---

## 4. Expected Performance Across Smaller & Larger GPUs (RTX 5060 to RTX 5090 & H100)

TensorMMU requires **Ampere or newer (`sm_80+`: RTX 30, 40, 50 series, L4, L40S, A100, H100, B200)** for native `BF16` and Tensor Core support *(Turing RTX 20-series / T4 `sm_75` is caught and blocked by `tmmu check`)*.

Across all GPUs with **`>= 24 GB` System RAM**, **100% of `Qwen4-35B-A3B`'s 256 experts/layer remain mapped across `L1 VRAM + L2 Zero-Copy DDR5` (`0` NVMe misses during decode)** — smaller GPUs simply hold fewer hot experts in L1 VRAM (`50.6 MiB/slot` in `UINT3`) and stream the remaining active experts over PCIe via Gate-First `UINT3-WINA` (`51.4 MiB/slot` in pinned RAM):

| GPU | Arch | VRAM & Bandwidth | Recommended Config | Steady VRAM + L2 RAM | Max Safe Context | Expected Raw (`K=0`) | Expected `MTP` (`K=2/3`) |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: |
| **RTX 5060** | `sm_120` | **8 GB GDDR7** (`448 GB/s`, PCIe 5.0 x8) | `L1_BITS=3`, `SLOTS=28` | `6.5 GiB` VRAM + `11.5 GiB` RAM | **`45K – 65K`** | `~25 – 32 tok/s` | **`~36 – 50 tok/s`** |
| **RTX 3060 / 4070 / 5070** | `sm_86–120` | **12 GB** (`360–672 GB/s`) | `L1_BITS=3`, `SLOTS=104` | `10.4 GiB` VRAM + `7.6 GiB` RAM | **`50K – 75K`** | `~36 – 50 tok/s` | **`~52 – 74 tok/s`** |
| **RTX 4060 Ti 16 GB** | `sm_89` | **16 GB GDDR6** (`288 GB/s`, PCIe 4.0 x8) | `L1_BITS=3`, `SLOTS=184` | `14.1 GiB` VRAM + `3.7 GiB` RAM | **`55K – 80K`** | `~28 – 35 tok/s` | **`~42 – 55 tok/s`** |
| **RTX 5060 Ti 16 GB** | `sm_120` | **16 GB GDDR7** (`448 GB/s`, PCIe 5.0 x8) | `L1_BITS=3`, `SLOTS=184` | `14.1 GiB` VRAM + `3.7 GiB` RAM | **`55K – 80K`** | `~40 – 48 tok/s` | **`~58 – 75 tok/s`** |
| **RTX 3090 / 3090 Ti** | `sm_86` | **24 GB GDDR6X** (`936–1,008 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | `17.73 GiB` VRAM + `0` RAM | **`105K – 135K`** | `~78 – 86 tok/s` | **`~100 – 118 tok/s`** |
| **RTX 4090** *(Measured)* | `sm_89` | **24 GB GDDR6X** (`1,008 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | **`17.73 GiB` VRAM + `0` RAM** | **`105K – 145K`** | **`85.9 – 91.8 tok/s`** | **`114.8 – 128.3 tok/s`** |
| **RTX 5090** *(Speed / Max Ctx)* | `sm_120` | **32 GB GDDR7** (`1,792 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | `17.73 GiB` VRAM + `0` RAM | **`320K – 360K`** | `~145 – 158 tok/s` | **`~200 – 225 tok/s`** |
| **RTX 5090** *(Lossless 4-Bit)* | `sm_120` | **32 GB GDDR7** (`1,792 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`210K – 240K`** | `~128 – 140 tok/s` | **`~180 – 205 tok/s`** |
| **NVIDIA L40S** | `sm_89` | **48 GB GDDR6** (`864 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`600K+`** | `~72 – 80 tok/s` | **`~98 – 115 tok/s`** |
| **NVIDIA H100 SXM** | `sm_90` | **80 GB HBM3** (`3,350 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`1,048K` (`1M`)** | `~210 – 240 tok/s` | **`~285 – 350+ tok/s`** |

### Spotlight: Entry-Level **RTX 5060 (8 GB GDDR7)** vs. Flagship **RTX 5090 (32 GB GDDR7)**

- **Why the 8 GB RTX 5060 Punches Way Above Its Weight (`~36–50 tok/s`):**
  1. The always-active trunk (`GDN` + `QSA` + `lm_head` + `MTP`) fits in **`5.15 GiB` VRAM**, leaving room for **`24–32` hot `UINT3` L1 expert slots** (`~35–42%` hit rate once warmed via `warm_tlb_profile.json`) plus `~0.8 GiB` for a **`45K–65K` `INT8` KV cache**.
  2. Even with an x8 physical connector, **PCIe 5.0 x8 delivers `~26–28 GB/s` of sustained Zero-Copy bandwidth** (matching PCIe 4.0 x16!), while GDDR7 provides **`448 GB/s`** for the resident trunk. With `224–232` L2 `UINT3-WINA` slots in `~11.5 GiB` of host DDR5 RAM (`50%` gate-first neuron keep = `~0.75 MiB` read per L2 expert), PCIe adds only `~8–9 ms` per speculative step — running a 35B MoE + 38 GiB PLE model interactively on an 8 GB card with **zero CPU GEMV bottleneck**.
- **Why the 32 GB RTX 5090 Is the Sweet Spot (`~200–225 tok/s` or Lossless `UINT4`):**
  1. **Bandwidth Scaling (`1,792 GB/s` vs `1,008 GB/s`):** Single-batch `all_resident` decode is ~85% memory-bandwidth bound (`~7.2 GB` read per step). Pairing `1.78×` GDDR7 bandwidth with `170` SMs (`1.33×` 4090) and a `96 MB` L2 cache pushes `UINT3` `all_resident` decode past **`200 tok/s`** while leaving **`~13.5 GiB` free VRAM for `320K+` token contexts**.
  2. **No-Compromise `UINT4` Mode:** Unlike 24 GB cards (where `256/256` `UINT4` experts would take `21.4 GiB` and squeeze long-context headroom), the 32 GB RTX 5090 holds **all `256/256` 4-bit group-64 experts + GPU-resident `embed_tokens` in `22.35 GiB` VRAM** with **`~9 GiB` (`210K+` tokens) of headroom to spare**.

---

## 5. Recommended Launch Configurations

### 24 GB GPUs (RTX 3090 / 4090 — `all_resident` `UINT3`, `114.8 – 128.3 tok/s`)

```bash
docker run --gpus all --shm-size=8g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e TMMU_MODEL="Qwen/Qwen4-35B-A3B" \
  -e TMMU_L1_BITS="3" \
  -e TMMU_TLB_SLOTS="256" \
  -e TMMU_CPU_EMBED="1" \
  -e TMMU_MTP_WARM_K="2" \
  -e TMMU_MTP_MIN_CONF="0.55" \
  ghcr.io/ryanbeales/tensormmu:latest
```

### 24 GB GPUs — Recommended `DFlash2` + Bit-Exact Lossless `BF16` (`ZipServ-TC4`)

Keep the exact same compiled `.tmmu` cartridge and choose between **Recommended Lossless `BF16` (`--gdn-in-proj-dtype bf16 --lossless-bf16 core`: `-24.9%` VRAM, `0` bit diffs, `171.6+ tok/s`)** and **Opt-In Low-VRAM `INT8` (`--gdn-in-proj-dtype int8`)** at serve time *(note: keep `TMMU_TAIL_DROP_WEIGHT=0.0` on `all_resident` Qwen4 so `DFlash2` acceptance stays maximal)*:

```bash
# 1. Recommended: Bit-Exact Lossless BF16 GDN (`ZipServ-TC4`) + DFlash2 Block-Diffusion (~17.9 GiB VRAM):
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="256" TMMU_CPU_EMBED="1" TMMU_LOSSLESS_BF16="core" \
  tmmu serve --model Qwen/Qwen4-35B-A3B \
  --draft-mode dflash --dflash-model incoai/Qwen4-35B-A3B-DFlash2 \
  --gdn-in-proj-dtype bf16 --lossless-bf16 core \
  --port 8000

# 2. Extra Context/VRAM Headroom (INT8 GDN qkv+z, BF16 b+a decay gates, DFlash2):
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="256" TMMU_CPU_EMBED="1" \
  tmmu serve --model Qwen/Qwen4-35B-A3B \
  --draft-mode dflash --dflash-model incoai/Qwen4-35B-A3B-DFlash2 \
  --gdn-in-proj-dtype int8 \
  --port 8000
```

### 32+ GB GPUs (RTX 5090 / L40S / H100 — Lossless `UINT4` `all_resident` or Max-Speed `UINT3`)

```bash
# Lossless 4-bit experts + GPU embeddings (~22.4 GiB VRAM, 210K+ context on 32 GB):
TMMU_L1_BITS="4" TMMU_TLB_SLOTS="256" TMMU_CPU_EMBED="0" \
  tmmu serve --model Qwen/Qwen4-35B-A3B --port 8000

# Or maximum speed (~185-205 tok/s) + 320K+ context on RTX 5090:
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="256" TMMU_CPU_EMBED="0" \
  tmmu serve --model Qwen/Qwen4-35B-A3B --port 8000
```

### 16 GB GPUs (RTX 5060 Ti 16 GB / RTX 4060 Ti 16 GB + `16–32 GB` System RAM)

> **Important:** Always set `TMMU_TLB_SLOTS` explicitly on 16 GB cards (`184` on headless Linux, or `168` on Windows/WSL2 where the desktop compositor reserves `~1 GiB` VRAM). Leaving `TMMU_TLB_SLOTS` unset defaults to a conservative `96` slots (`~9.9 GiB` VRAM), leaving speed on the table.

```bash
# Docker (use TMMU_TLB_SLOTS="184" on native Linux, or "168" on Windows/WSL2):
docker run --gpus all --shm-size=8g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e TMMU_MODEL="Qwen/Qwen4-35B-A3B" \
  -e TMMU_L1_BITS="3" \
  -e TMMU_TLB_SLOTS="184" \
  -e TMMU_CPU_EMBED="1" \
  -e TMMU_L2_WINA_BITS="3" \
  -e TMMU_L2_WINA_RATIO="0.50" \
  -e TMMU_MTP_WARM_K="2" \
  -e TMMU_MTP_MIN_CONF="0.55" \
  ghcr.io/ryanbeales/tensormmu:latest

# Or Python CLI directly:
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="184" TMMU_CPU_EMBED="1" \
TMMU_L2_WINA_BITS="3" TMMU_L2_WINA_RATIO="0.50" \
TMMU_MTP_WARM_K="2" TMMU_MTP_MIN_CONF="0.55" \
  tmmu serve --model Qwen/Qwen4-35B-A3B --port 8000
```

### 8 GB – 12 GB GPUs (RTX 5060 8 GB / RTX 4070 / RTX 5070 + `24–32 GB` System RAM)

```bash
# 12 GB GPU (~10.4 GiB VRAM + 7.6 GiB L2 DDR5 RAM; use "92" on Windows/WSL2):
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="104" TMMU_CPU_EMBED="1" \
TMMU_L2_WINA_BITS="3" TMMU_L2_WINA_RATIO="0.50" \
TMMU_MTP_WARM_K="2" TMMU_MTP_MIN_CONF="0.55" \
  tmmu serve --model Qwen/Qwen4-35B-A3B --port 8000

# 8 GB GPU (~6.5 GiB VRAM + 11.5 GiB L2 DDR5 RAM; use "20" on Windows/WSL2):
TMMU_L1_BITS="3" TMMU_TLB_SLOTS="28" TMMU_CPU_EMBED="1" \
TMMU_L2_WINA_BITS="3" TMMU_L2_WINA_RATIO="0.50" \
TMMU_MTP_WARM_K="2" TMMU_MTP_MIN_CONF="0.55" \
  tmmu serve --model Qwen/Qwen4-35B-A3B --port 8000
```
