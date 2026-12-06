# Running & Tuning `Qwen/Qwen4-35B-A3B` in TensorMMU

[**← Back to Main TensorMMU README**](../README.md)

This guide documents how TensorMMU compiles, quantizes, and serves **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`), why specific components were kept in full `BF16`/`FP32` precision while others were custom-quantized with fused NVRTC CUDA kernels, what context windows fit in VRAM, and what performance to expect from **8 GB entry-level GPUs (RTX 5060)** up to **32 GB flagship GPUs (RTX 5090)** and datacenter HBM cards.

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

In naive `BF16`, loading `Qwen4-35B-A3B` + its N-gram PLE table requires **`> 110 GiB` of VRAM**. TensorMMU runs the entire model at **`118.6 tok/s`** inside **`17.75 GiB` VRAM** on a single 24 GB RTX 4090 — and scales down to **8 GB GPUs** via L2 Zero-Copy paging.

---

## 2. What We Quantized & Tuned vs. What We Left Alone

Whole-model `Q3_K` / `Q4_K` quantization treats every matrix equally, degrading recurrent state stability and router accuracy on long agent sessions. TensorMMU uses an explicit **sensitivity-aware mixed-precision split**:

### Per-Component Bit-Depth & Residence Table

| Model Component | Count / Shape | Precision in TensorMMU | Residence (`24 GB` Config) | Footprint | Status |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Token Embeddings** (`embed_tokens`) | `248,320 × 2048` | **16-bit (`BF16`)** | **CPU RAM** (`CpuOffloadEmbedding`) | `0.95 GiB` RAM (`0 B` VRAM) | **Left unquantized** (`<0.01 ms` CPU row lookup) |
| **Layer-1 N-Gram PLE Table** | `ngram_ple_layer_001` | **16-bit (`BF16`)** | **NVMe `mmap`** (`MADV_RANDOM`) | `38.15 GiB` disk (`0 B` VRAM) | **Left unquantized** (`O(1)` OS page reads) |
| **PLE Gate, Conv1d & Norms** | Layer `1` | **16-bit (`BF16`)** | GPU VRAM | `~18 MiB` | **Left unquantized** |
| **4-Stream Hyper-Connections** | `81 × GatedResidual` | **16-bit (`BF16`)** + **`FP32`** accum | GPU VRAM (`qwen4_hc` NVRTC) | `~52 MiB` | **Left unquantized** (fused into NVRTC kernels) |
| **GDN Recurrent State & `A_log`** | `30` layers | **32-bit (`FP32`)** | GPU VRAM (`[1, 32, 128, 128]`) | **`60 MiB` flat** (`0 B/tok`) | **Left unquantized** (prevents drift over 100K tok) |
| **GDN Input Projections, `conv1d` & `RMSNormGated`** | `30` layers (`in_proj_qkv/z/b/a`) | **16-bit (`BF16`)** | GPU VRAM (`qwen3_next` NVRTC) | `~3.21 GiB` | **Left unquantized** (feeds recurrent delta rule) |
| **GDN Output Projection** (`out_proj`) | `30` layers (`4096 -> 2048`) | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` / `vec16`) | `~240 MiB` | **Quantized + tuned** |
| **QSA Attention Projections** (`q/k/v/o_proj`) | `10` layers | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` / `vec16`) | `~380 MiB` | **Quantized + tuned** |
| **QSA Indexer + `q_norm` / `k_norm`** | `10` layers | **16-bit (`BF16`)** | GPU VRAM (Flash-Sparse-QSA) | `~22 MiB` | **Left unquantized** (exact top-`2048` block recall) |
| **MoE Top-8 Routers** (`mlp.gate`) | `40` layers (`2048 -> 256`) | **16-bit (`BF16`)** + **`FP32`** softmax | GPU VRAM | `~40 MiB` | **Left unquantized** (zero expert-routing shift) |
| **Shared Dense Experts** (`gate/up/down`) | `40` layers | **8-bit (`INT8`)** row-wise (`BF16` gate) | GPU VRAM (`dp4a` / `vec16`) | `~125 MiB` | **Quantized + tuned** |
| **Routed MoE Specialists** (`256/layer`) | **`10,240` experts** | **3-bit (`UINT3`)** group-`64` + `BF16` `(wmin, scale)` (`3.50 bpw` eff.; `UINT4` on disk / `32+ GB` GPUs) | **GPU L1 VRAM** (`256/256` on 24 GB; tiered `L1+L2` on 8–16 GB) | **`12.66 GiB`** (`UINT3`) / `16.30 GiB` (`UINT4`) | **Quantized + NVRTC Split-K tuned** |
| **Output Vocab Head** (`lm_head`) | `2048 -> 248,320` | **8-bit (`INT8`)** row-wise + `BF16` scale | GPU VRAM (`dp4a` @ `908 GB/s`) | `~485 MiB` | **Quantized + `dp4a` tuned** (`23×` faster) |
| **Native 4-Stream `MTP` Drafter** | `1` layer + `256` experts | **`INT8`** core + **`BF16`** HC + **4-bit (`UINT4`)** group-`64` experts | GPU VRAM (`100%` L1 resident) | `~534 MiB` | **Quantized + confidence-tuned** (`K=2, 0.55`) |
| **Vision / Multimodal Towers** | Unused for text/code | **Stripped at compile time** | — | `0 B` | **Removed** (saves `~0.9 GiB` VRAM) |
| **Active Decode KV Cache** | `10` QSA + `1` MTP | **`INT8`** per-(head, tok) (`BF16` for MTP) | GPU VRAM (+ `INT8` CPU LRU) | **`12.16 MiB / 1K` tok** | **Quantized + Split-K GQA tuned** |

### Why We Left Those Specific Parts Unquantized

1. **`GatedDeltaNet` Inputs (`in_proj_qkv/z/b/a`), `conv1d`, `A_log`, and Recurrent State (`BF16`/`FP32`):** Unlike standard softmax attention (which re-attends to raw past tokens on every step), `GatedDeltaNet` compresses the entire prompt history into a fixed `[32, 128, 128]` matrix via multiplicative decay `exp(g_t)` and rank-1 delta updates. Quantizing `in_proj_qkv/b/a` or storing recurrent state below `FP32` introduces compounding drift over 20K–100K token coding sessions. Keeping the recurrent core in native `BF16`/`FP32` costs only `~1.6 GiB` over `INT8` while preserving full trunk precision.
2. **MoE Routers, QSA Indexers & 4-Stream Hyper-Connections (`BF16`):** Combined across all 40 layers, routers (`40 MiB`), QSA indexers (`22 MiB`), and 81 hyper-connection mixers (`52 MiB`) total **`~114 MiB`** (`0.6%` of VRAM). Leaving them in `BF16` with `FP32` reductions guarantees zero expert misrouting and identical sparse block selection up to `100K+` context.
3. **Embeddings (`0.95 GiB`) & Layer-1 N-Gram PLE (`38.15 GiB`) (`BF16`):** Because input token IDs are known deterministically before Layer 0, both tables only ever fetch `1–4` rows per decode step (`< 32 KB`). Offloading `embed_tokens` to CPU RAM (`TMMU_CPU_EMBED=1`) and mapping the `38.15 GiB` PLE file with `MADV_RANDOM` (`runtime/mmap_ngram.py`) reduces their GPU VRAM cost to **literally `0 B`** with zero quantization loss.

### Kernel & Runtime Optimizations Applied

| Optimization | Files | Impact Measured on RTX 4090 |
| :--- | :--- | :--- |
| **`dp4a.s32.s32` (`M>=2`) & `vec16` (`M=1`) `INT8` Linear Kernels** | `runtime/quant_linear_phase_c.py` | `248K`-vocab `lm_head`: **`14.51 ms -> 0.56 ms`** (`25.9×` faster, `908 GB/s` = 90% peak GDDR6X BW, `cos=0.999996`) |
| **Deduplicated SMEM + 8-Warp Split-K `UINT3-L1` MoE Kernels** | `runtime/moe_tlb_kernels.py` | 40 MoE layers at `M=5`: **`43.73 ms -> 8.85 ms`** (`4.9×` faster, `cos=1.000000`); direct-slot `UINT3` prefill unpack eliminates ~10K copies/1K tok |
| **Fused NVRTC 4-Stream Hyper-Connection & GDN Gated-Norm Kernels** | `runtime/qwen4_hc_kernels.py`, `runtime/qwen3_next_kernels.py` | Collapses ~1,600 PyTorch launches across `81` `GatedResidual` blocks (`2.85 -> 0.90 ms` at `M=1`) + fuses `RMSNormGated(sigmoid)` into GDN recurrence |
| **Fused NVRTC Online Flash-Sparse-QSA GQA Prefill Kernel** | `runtime/qwen4_hc_kernels.py` | Replaces HF's `[1, 1, T, L]` dense mask + `3.62 GiB` FP32 SDPA fallback: **`622.5 ms -> 9.68 ms/layer`** at 48K (`64×` faster, **`0 B`** scratch VRAM, `cos=1.000000` vs FP32 gold); **`55K` cold prefill `455.5s -> 80.3s` (`5.7×` faster)** |
| **Split-K GQA `NativeMTP` + Confidence Gating (`K=2, conf=0.55`)** | `runtime/native_mtp.py`, `runtime/openai_server.py` | MTP attention on 18K prompts: **`10.20 ms -> 1.01 ms`** (`10×` faster); `256/256` MTP experts pinned in VRAM; `K=2, min_conf=0.55` hits `78–85%` draft acceptance |
| **Incremental KV Eviction & Prefill Allocator Slack Guard** | `runtime/cuda_graph_decode.py`, `runtime/openai_server.py` | Evicts `BF16` prefill `DynamicCache` layer-by-layer as `INT8` static KV binds, keeping `55K` peak VRAM at **`19.71 GiB`** (`+1.96 GiB` delta, zero WSL2 WDDM paging) |
| **CUDA 12.8 (`cu128`) + Forward-Compatible NVRTC PTX Fallback** | `runtime/nvrtc_utils.py`, `Dockerfile` | Native cubin + PTX fallback across Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100/120`) |

---

## 3. Measured RTX 4090 Performance & Context Window Scaling

Measured live inside Kubernetes on **WSL2 (`1× RTX 4090 24 GB`, `22.45 GiB` usable VRAM, CUDA 12.8, PyTorch `2.11+cu128`)** with `TMMU_L1_BITS=3`, `TMMU_TLB_SLOTS=256` (`all_resident`), `TMMU_CPU_EMBED=1`, `TMMU_MTP_WARM_K=2`, and `TMMU_MTP_MIN_CONF=0.55`:

| Workload | Prompt Tokens | Cache State | TTFT | Decode Throughput | Notes |
| :--- | ---: | :---: | ---: | ---: | :--- |
| **Code Generation (`K=0`, raw single-token)** | `~40` | Warm | `0.27 s` | **`75.05 tok/s`** (`13.32 ms/tok`) | Zero speculation baseline |
| **Code Generation (`K=2` default)** | `~40` | Warm | **`0.24 s`** | **`118.57 tok/s`** (`8.43 ms/tok`) | `2.26 tok/step`, `84.5%` MTP accept |
| **Medium Context Prose (`K=2` / `K=3`)** | `~2,600` | Warm | `3.11 s` | **`91.99 – 94.65 tok/s`** | `~840` prefill tok/s |
| **18K Long Context (Cold)** | `~18,000` | Cold | `24.2 s` | **`59.00 tok/s`** | `~750` prefill tok/s |
| **18K Long Context (Warm Prefix)** | `~18,000` | Warm (`CPU LRU`) | **`2.22 s`** | **`70.14 tok/s`** | `81.6%` MTP accept |
| **55K Agent/Cron Context (Cold)** | `~55,000` | Cold | **`80.3 s`** | **`34.31 tok/s`** *(64-tok reply)* | Includes one-time 57K CUDA graph capture; `19.71 GiB` peak VRAM |
| **55K Agent/Cron Context (Warm Prefix)** | `~55,000` | Warm (`CPU LRU`) | **`2.64 s`** | **`52.19 tok/s`** | `2.33 tok/step`, `80.0%` MTP accept |

### Context Window Scaling (`12.16 MiB / 1K` Decode KV Growth)

Because `30/40` layers use constant-memory `GatedDeltaNet` states (`60 MiB` total at any length) and the NVRTC Flash-Sparse-QSA kernel allocates `0 B` of attention masks:

- **Steady-State Decode KV Growth:** **`12.16 MiB / 1K` tokens** (`10.16 MiB` `INT8` main KV + `2.00 MiB` `BF16` MTP KV = **`~1.19 GiB` per `100,000` tokens**).
- **Cold-Prefill Peak Overhead:** **`~36–39 MiB / 1K` tokens** above steady base VRAM (temporary `BF16` prefill KV + `4:1` compressed QSA block-indexer scores, freed immediately when `INT8` decode KV binds).
- **Architectural Limit:** **`1,048,576` tokens (`1M`)** (`max_position_embeddings = 1048576`, `rope_theta = 10,000,000`).
- **Practical Single-Card Context Windows on RTX 4090 (24 GB):**
  - **`256/256` `UINT3` (`17.75 GiB` base, `118.6 tok/s`):** Up to **`~105K – 115K` tokens** under WSL2 (`22.45 GiB` usable VRAM) or **`~135K – 145K` tokens** on native headless Linux (`23.6 GiB` usable VRAM) with zero WDDM/PCIe thrashing.
  - **`192/256` `UINT3` + `64` L2 (`14.46 GiB` base, `62.0 – 74.6 tok/s`):** Up to **`~185K – 200K` tokens** under WSL2 (`+3.29 GiB` pinned DDR5 RAM).

---

## 4. Expected Performance Across Smaller & Larger GPUs (RTX 5060 to RTX 5090 & H100)

TensorMMU requires **Ampere or newer (`sm_80+`: RTX 30, 40, 50 series, L4, L40S, A100, H100, B200)** for native `BF16` and Tensor Core support *(Turing RTX 20-series / T4 `sm_75` is caught and blocked by `tmmu check`)*.

Across all GPUs with **`>= 24 GB` System RAM**, **100% of `Qwen4-35B-A3B`'s 256 experts/layer remain mapped across `L1 VRAM + L2 Zero-Copy DDR5` (`0` NVMe misses during decode)** — smaller GPUs simply hold fewer hot experts in L1 VRAM (`50.6 MiB/slot` in `UINT3`) and stream the remaining active experts over PCIe via Gate-First `UINT3-WINA` (`51.4 MiB/slot` in pinned RAM):

| GPU | Arch | VRAM & Bandwidth | Recommended Config | Steady VRAM + L2 RAM | Max Safe Context | Expected Raw (`K=0`) | Expected `MTP` (`K=2/3`) |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: |
| **RTX 5060** | `sm_120` | **8 GB GDDR7** (`448 GB/s`, PCIe 5.0 x8) | `L1_BITS=3`, `SLOTS=28` | `6.5 GiB` VRAM + `11.5 GiB` RAM | **`45K – 65K`** | `~22 – 28 tok/s` | **`~32 – 45 tok/s`** |
| **RTX 3060 / 4070 / 5070** | `sm_86–120` | **12 GB** (`360–672 GB/s`) | `L1_BITS=3`, `SLOTS=104` | `10.4 GiB` VRAM + `7.6 GiB` RAM | **`50K – 75K`** | `~32 – 44 tok/s` | **`~45 – 65 tok/s`** |
| **RTX 4060 Ti 16 GB** | `sm_89` | **16 GB GDDR6** (`288 GB/s`, PCIe 4.0 x8) | `L1_BITS=3`, `SLOTS=184` | `14.1 GiB` VRAM + `3.7 GiB` RAM | **`55K – 80K`** | `~25 – 30 tok/s` | **`~36 – 48 tok/s`** |
| **RTX 5060 Ti 16 GB** | `sm_120` | **16 GB GDDR7** (`448 GB/s`, PCIe 5.0 x8) | `L1_BITS=3`, `SLOTS=184` | `14.1 GiB` VRAM + `3.7 GiB` RAM | **`55K – 80K`** | `~35 – 42 tok/s` | **`~50 – 66 tok/s`** |
| **RTX 3090 / 3090 Ti** | `sm_86` | **24 GB GDDR6X** (`936–1,008 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | `17.75 GiB` VRAM + `0` RAM | **`105K – 135K`** | `~64 – 70 tok/s` | **`~82 – 105 tok/s`** |
| **RTX 4090** *(Measured)* | `sm_89` | **24 GB GDDR6X** (`1,008 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | **`17.75 GiB` VRAM + `0` RAM** | **`105K – 145K`** | **`75.1 tok/s`** | **`92.0 – 118.6 tok/s`** |
| **RTX 5090** *(Speed / Max Ctx)* | `sm_120` | **32 GB GDDR7** (`1,792 GB/s`) | `L1_BITS=3`, `SLOTS=256` (`all_resident`) | `17.75 GiB` VRAM + `0` RAM | **`320K – 360K`** | `~125 – 132 tok/s` | **`~185 – 205 tok/s`** |
| **RTX 5090** *(Lossless 4-Bit)* | `sm_120` | **32 GB GDDR7** (`1,792 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`210K – 240K`** | `~112 – 120 tok/s` | **`~165 – 190 tok/s`** |
| **NVIDIA L40S** | `sm_89` | **48 GB GDDR6** (`864 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`600K+`** | `~62 – 68 tok/s` | **`~88 – 105 tok/s`** |
| **NVIDIA H100 SXM** | `sm_90` | **80 GB HBM3** (`3,350 GB/s`) | `L1_BITS=4`, `SLOTS=256`, `CPU_EMBED=0` | `22.35 GiB` VRAM + `0` RAM | **`1,048K` (`1M`)** | `~185 – 210 tok/s` | **`~260 – 320+ tok/s`** |

### Spotlight: Entry-Level **RTX 5060 (8 GB GDDR7)** vs. Flagship **RTX 5090 (32 GB GDDR7)**

- **Why the 8 GB RTX 5060 Punches Way Above Its Weight (`~32–45 tok/s`):**
  1. The always-active trunk (`GDN` + `QSA` + `lm_head` + `MTP`) fits in **`5.15 GiB` VRAM**, leaving room for **`24–32` hot `UINT3` L1 expert slots** (`~35–42%` hit rate once warmed via `warm_tlb_profile.json`) plus `~0.8 GiB` for a **`45K–65K` `INT8` KV cache**.
  2. Even with an x8 physical connector, **PCIe 5.0 x8 delivers `~26–28 GB/s` of sustained Zero-Copy bandwidth** (matching PCIe 4.0 x16!), while GDDR7 provides **`448 GB/s`** for the resident trunk. With `224–232` L2 `UINT3-WINA` slots in `~11.5 GiB` of host DDR5 RAM (`50%` gate-first neuron keep = `~0.75 MiB` read per L2 expert), PCIe adds only `~8–9 ms` per speculative step — running a 35B MoE + 38 GiB PLE model interactively on an 8 GB card with **zero CPU GEMV bottleneck**.
- **Why the 32 GB RTX 5090 Is the Sweet Spot (`~185–205 tok/s` or Lossless `UINT4`):**
  1. **Bandwidth Scaling (`1,792 GB/s` vs `1,008 GB/s`):** Single-batch `all_resident` decode is ~85% memory-bandwidth bound (`~7.2 GB` read per step). Pairing `1.78×` GDDR7 bandwidth with `170` SMs (`1.33×` 4090) and a `96 MB` L2 cache pushes `UINT3` `all_resident` decode close to **`200 tok/s`** while leaving **`~13.5 GiB` free VRAM for `320K+` token contexts**.
  2. **No-Compromise `UINT4` Mode:** Unlike 24 GB cards (where `256/256` `UINT4` experts would take `21.4 GiB` and squeeze long-context headroom), the 32 GB RTX 5090 holds **all `256/256` 4-bit group-64 experts + GPU-resident `embed_tokens` in `22.35 GiB` VRAM** with **`~9 GiB` (`210K+` tokens) of headroom to spare**.

---

## 5. Recommended Launch Configurations

### 24 GB GPUs (RTX 3090 / 4090 — `all_resident` `UINT3`, `118.6 tok/s`)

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
