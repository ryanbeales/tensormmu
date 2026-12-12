# TensorMMU (`tmmu`)

**Hardware-Inspired GPU Virtual Memory, TLB Paging & Zero-Copy Inference Server for Sparse-MoE LLMs and Coding Agents.**

> **Target Platforms:** Linux & Windows with NVIDIA GPUs (`sm_80+`: RTX 30/40/50-series, A10G, L4, L40S, A100, H100, H200, Blackwell). *(macOS/Metal is not targeted at this time.)*

Modern CPUs do not require an entire binary to fit in L1/L2 cache before executing an instruction — they rely on a **Memory Management Unit (MMU)**, **Translation Lookaside Buffer (TLB)**, and tiered caches (`L1 -> L2 -> RAM -> NVMe`).

**TensorMMU** applies that exact computer-architecture design to Sparse Mixture-of-Experts (`MoE`) LLMs such as **`Qwen/Qwen4-35B-A3B`** (`35B` total / `3B` active, `256` experts/layer + `38.2 GiB` NVMe-mmap N-gram PLE + 4-stream hyper-connections), **`Qwen/Qwen3.8-Flash-Next`** (`167B` total / `6B` active, `512` experts/layer + `95.4 GiB` NVMe-mmap N-gram PLE), **`Qwen/Qwen3-Next-80B-A3B-Instruct`** (`80B` total / `3B` active, `512` experts/layer), and **`google/gemma-4-26B-A4B-it`** (`26B` total / `3.8B` active, `128` experts/layer):

- **L1 GPU VRAM TLB Cache (`1,008 GB/s` on RTX 4090 / `3.35 TB/s` on H100) + `W4A8-dp4a` / `W3A8-dp4a` MoE Kernels:** Keeps the always-active trunk + hottest `K` 4 KB-aligned `UINT4` or `UINT3` (`TMMU_L1_BITS=3`) expert pages resident on GPU, with 2-hit scan-resistant L1 admission, persistent warm TLB profiles (`warm_tlb_profile.json`), PTX `ld.global.cs` (`L2::evict_first`) streaming weight loads + `49.5 MiB` hardware L2 SRAM persistence (`CU_ACCESS_PROPERTY_PERSISTING`) for `GatedDeltaNet` recurrent state (`1,234–1,302 GB/s` effective bandwidth), and zero-bank-conflict `dp4a.u32.s32` decode kernels (**`2.08×–3.01×` faster** on `UINT4` and **`1.53×–1.98×` faster** on `UINT3` across `M = 1..8` on RTX 4090).
- **L2 Zero-Copy Pinned DDR5 (`cuMemHostAlloc` + `UINT4-WINA` / `UINT3-WINA`):** Allocates exact-byte device-mapped pinned RAM (zero PyTorch power-of-2 slab waste) and runs Gate-First conditional neuron-major PCIe fetch (`UINT3-WINA` shrinks L2 pages `-30%`, fitting `206` experts/layer on 80B or `143` experts/layer on 167B in `13–14 GiB` RAM, and `100%` of `Qwen4-35B-A3B` in `14.3 GiB` VRAM + `3.3 GiB` RAM).
- **L3 NVMe Pinned DMA Ring + Zero-VRAM NVMe-Mmap N-gram PLE (`runtime/mmap_ngram.py`):** Streams unmapped cold expert misses behind Shared-MLP compute with CUDA-Graphed `prune_cold_l3_routes`, and serves `Qwen4-35B-A3B`'s `38.2 GiB` / `Qwen3.8-Flash-Next`'s `95.4 GiB` full-BF16 N-gram table directly via read-only `MADV_RANDOM` OS `mmap` + deduplicated sorted prefill lookup (`0 B` VRAM, `~0 B` RSS, `~4,000×` less disk I/O than default kernel readahead).
- **`vAttention` Zero-Recapture CUDA VMM + `INT8` / `RHT32-INT4` KV Cache (`--kv-cache-dtype int8|int4`):** Decouples 64-bit GPU virtual address reservation (`cuMemAddressReserve`) from `2 MiB` physical page mapping (`cuMemMap`) so KV slabs grow (`4K -> 256K+`) and trim (`trim_physical_kv`) with **zero CUDA Graph recaptures** and zero double-allocation copy spikes. Supports symmetric `INT8` (`10.16 MiB / 1K` on `Qwen4-35B-A3B`) and in-register 32-point Randomized Walsh-Hadamard **`RHT32-INT4`** (`--kv-cache-dtype int4`: **`5.62 MiB / 1K`**, `3.56×` smaller & `1.26×` faster 32K Split-K GQA decode than `BF16`, `7.2×` lower outlier-KV error than naive INT4, plus `3.56×` smaller CPU RAM prefix snapshots).
- **Lossless Stochastic (`temp > 0`) `DFlash2` + `mtp.*` + `PLD` Speculative Decoding & GPU Grammar Bitmasking:** Supports official Hugging Face `mtp.*` heads (`1.7–2.6 tok/step`) and 8-token parallel `DFlash2` block-diffusion drafters (`--draft-mode dflash`, zero FlashInfer/Triton dependencies) across **both greedy and stochastic (`temperature > 0`, `top_p`, `top_k`, `repetition_penalty`) sampling** via exact Leviathan/Chen residual rejection sampling (`KL = 0`), paired with `<think>...</think>`-aware OpenAI `response_format` (`json_object` / strict `json_schema`) pushdown-automaton NVRTC vocabulary bitmasking (`15.3 µs` for `8 × 248,320` logits on RTX 4090).
- **Precision-First Default (`BF16`/`FP32` Recurrent Core) + Zero-Recompile Fast Mode (`--gdn-in-proj-dtype int8|int4`):** Unlike aggressive 2-bit/4-bit runtimes that quantize recurrent gates, routers, and N-gram tables, TensorMMU defaults to unquantized `BF16` GatedDeltaNet `in_proj`/routers/QSA/PLE + `FP32` recurrent state for drift-free 100K-token coding sessions — while letting users opt into `--gdn-in-proj-dtype int8` (`-1.50 GiB` VRAM) or `int4` (`-2.11 GiB` VRAM) at serve time on the **exact same `.tmmu` cartridge** (keeping `[in_proj_b; in_proj_a]` decay gates in exact `BF16`).
- **Agent-Ready OpenAI + Anthropic Endpoints & Native Tool Calling:** Serves `/v1/chat/completions` **and** `/v1/messages` (Claude Code, Anthropic SDK, Oh My Pi, Cline, Cursor, Hermes) with structured `tool_calls` / `tool_use`, `max_tokens=32768` + `thinking_token_budget=6144` defaults, and `O(1)`-overhead growable KV caches.

---

## Measured Single-GPU Performance (1× RTX 4090 24 GB)

| Model | Total / Active | Host RAM | Cartridge Size | Allocated GPU VRAM | TTFT | Decode Throughput | Quality / Tooling |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** *(`qwen4_moe`, `full_graph`)* | 35B / 3.0B (`256E` top-8 + `38.2 GiB` N-gram PLE) | 23.5 GiB (WSL2) | 59.2 GB | **18.10 GiB** (`DFlash2`) / **17.73 GiB** (`MTP`) (`256/256` L1 `INT3`, `BF16` GDN) | `0.31 s` *(warm)* / `10.5 s` *(18K cold)* / `43.2 s` *(55K cold)* | **140.9 – 212.0 tok/s** (`DFlash2` `B=8`; `114.8–128.3` `K=2` MTP; `77.5–91.8` raw `K=0`) | Structured `tool_calls`, `100%` L1 hit |
| **`Qwen3.8-Flash-Next`** *(`qwen4_exp`)* | 167B / 6.0B (`512E` top-10 + `95.4 GiB` N-gram PLE) | 23.5 GiB (WSL2) | 166.0 GB | **17.82 GiB** (`67` L1 + `143` L2 `UINT3-WINA` + `302` L3) | `22.4 s` *(cold)* | **9.04 tok/s** (`2.55 tok/step`, `81.8%` 4-stream MTP) | Structured `tool_calls` |
| **`Qwen3-Next-80B-A3B-Instruct`** *(Turbo Warm)* | 80B / 3.0B (`512E` top-10) | 32 GiB DDR5 | 44.0 GB | **18.80 GiB** (`186` L1 + `206` L2 `UINT3-WINA` + `120` L3) | `2.6 s` | **39.7 tok/s** (**`62.3` peak**) | **100%** GSM8K (5/5) |
| **`Gemma-4-26B-A4B-it`** | 26B / 3.8B (`128E` top-8) | 32 GiB DDR5 | 15.3 GB | **8.15 GiB** (`48` L1 + `80` L2) | `523 ms` | **49.1 – 55.2 tok/s** | **100%** GSM8K (5/5) |
| *Naive BF16 Layer Offloading* | 80B / 3.0B | 32 GiB DDR5 | 160 GB | 22.40 GiB | `14.2 s` | *0.38 tok/s* | 100% |

### `Qwen4-35B-A3B` Live Context-Scaling Benchmarks (1× RTX 4090 24 GB)

> **Deep-Dive Guide:** See **[`docs/QWEN4.md`](docs/QWEN4.md)** for the full per-component bit-depth & residence table (what we quantized vs. left in `BF16`/`FP32`), NVRTC kernel optimizations, context window math up to `1M`, and expected `tok/s` from **RTX 5060 (8 GB)** up to **RTX 5090 (32 GB)** and **H100 (80 GB)**.

Served in zero-sync `full_graph` CUDA Graph mode (`CUDA 12.8`) with `TMMU_L1_BITS=3`, `TMMU_TLB_SLOTS=256` (`all_resident` on 24 GB GPUs, `0` PCIe traffic), **full 16-bit `BF16` `GatedDeltaNet` `in_proj`** (`TMMU_GDN_IN_PROJ_DTYPE=bf16`) + `FP32` recurrent state, `TMMU_CPU_EMBED=1` (Zero-Copy GPU chained lookup), `MADV_RANDOM` NVMe-mmap N-gram PLE, Tensor-Core `BF16` grouped MoE prefill, 128-CTA Split-V GDN + Flash-Sparse-QSA, and either **`DFlash2` 8-token block-diffusion drafting** (`--draft-mode dflash --dflash-model incoai/Qwen4-35B-A3B-DFlash2`) or `K`-chained 4-stream Native MTP:

| Scenario | Prompt Tokens | Cache State | TTFT | Prefill Speed | Decode Speed |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **GSM8K math reasoning (`DFlash2` `B=8`, CoT)** | `~60` | Warm | **0.36 s** | — | **211.99 tok/s** (`4.72 ms/tok`, `5.95 tok/step`, `72.1%` accept; `77.5` raw `K=0`) |
| **HumanEval Python + CoT (`DFlash2` `B=8`, 1024 tok)** | `~75` | Warm | **0.31 s** | — | **146.94 tok/s** (`6.81 ms/tok`, `4.69 tok/step`, `52.8%` accept; `83.3` raw `K=0`) |
| **Code generation — Dijkstra / LRU Cache (`DFlash2` `B=8`)** | `~65` | Warm | **0.33 s** | — | **140.89 – 146.54 tok/s** (`6.82–7.10 ms/tok`, `4.71–4.73 tok/step`, `81.5` raw `K=0`) |
| Warm code generation (`K=2` Native MTP / `K=0` raw) | `~40` | Warm | **0.29 s** | — | **128.31 tok/s** (`7.79 ms/tok`, `78–84%` MTP; `91.82` raw `K=0`) |
| Medium context spec & prose (`DFlash2` / `K=2` MTP) | `~2,600` | Warm | **1.22 s** | **`~2,130 tok/s`** | **111.32 – 114.83 tok/s** (`8.71–8.98 ms/tok`; `79.8–85.9` raw `K=0`) |
| Long context (58 tok gen) | `~18,000` | Cold | **10.46 s** | **`~1,720 tok/s`** | **61.77 tok/s** (`16.2 ms/tok`) |
| Long context (128 tok gen) | `~18,000` | Warm (`CPU LRU`) | **2.63 s** | — | **72.76 tok/s** (`13.7 ms/tok`, `78.5%` MTP) |
| Agent / cron scale (64 tok gen) | `~55,000` | Cold | **43.24 s** | **`~1,270 tok/s`** | **33.90 tok/s** *(incl. 1st 57K graph capture)* |
| Agent / cron scale (64 tok gen) | `~55,000` | Warm (`CPU LRU`) | **3.23 s** | — | **60.24 tok/s** (`16.6 ms/tok`, `86.0%` MTP) |

- **Memory Footprint & GPU Scaling (`8 GB` RTX 5060 → `32 GB` RTX 5090):** **`18.10 GiB`** steady VRAM with `DFlash2` (`17.73 GiB` with `NativeMTP`, or **`~16.6 GiB`** with opt-in `--gdn-in-proj-dtype int8`; `19.85 GiB` peak at `55K` context, `0.0 GiB` L2 RAM) on 24 GB GPUs (`256/256` `UINT3` L1 slots) with **`10.2–12.2 MiB / 1K tokens`** decode KV growth (`~105K–145K` safe context on 24 GB). Scales down to **8 GB RTX 5060** (`~36–50+ tok/s`, `45K–65K` context via PCIe 5.0 `UINT3-WINA` L2), **16 GB RTX 5060 Ti** (`~58–95 tok/s`), and up to **32 GB RTX 5090** (`~265–375 tok/s` with `DFlash2` & `320K+` context in `UINT3`, or lossless `256/256` `UINT4`) — see [`docs/QWEN4.md`](docs/QWEN4.md).
- **Zero-Readahead N-gram PLE (`MADV_RANDOM`) & Fused NVRTC Kernels:** Disabling Linux sequential readahead + sorting/deduplicating prefill N-gram indices cut cold multi-thousand-token disk reads from `272.2 GiB` down to `69.0 MB` (`~4,000×` reduction); `dp4a.s32.s32` `INT8×INT8` GEMV (`lm_head`: `14.5 ms -> 0.56 ms`, `908 GB/s`), register-unrolled `UINT3-L1` MoE (`43.7 ms -> 6.75 ms`) + Tensor-Core `BF16` MoE prefill (`2.9×` faster), fused `in_proj` + `prep_conv` + 128-CTA Split-V GDN (`3.49 ms` across all 30 layers at `M=8`, `8.5×` faster prefill), fused NVRTC Flash-Sparse-QSA (`64×` faster, `0 B` mask VRAM, `10.5×` faster 55K cold prefill), and CUDA-Graphed `DFlash2` (`0.000 ms` `post_next_hc_mix` tap reuse + `2.66 ms` 7-draft block proposal) boosted live decode **`>5.7×`** (`33–37 -> 140.9–212.0 tok/s`) while keeping 100% `BF16`/`FP32` recurrent precision.

### `Qwen3.8-Flash-Next` (`167B` / `335 GiB` BF16) on a Memory-Constrained Single RTX 4090 (`24 GB VRAM + 23.5 GB RAM`)

Running `Qwen/Qwen3.8-Flash-Next` on only `47.5 GiB` combined VRAM+RAM (where vLLM, SGLang, and KTransformers OOM, and standard `llama.cpp` Q4_K_M thrashes NVMe at `~1–3 tok/s`):

| Milestone (`Qwen3.8-Flash-Next`, 1× RTX 4090 + 23.5 GB WSL2 RAM) | Decode `tok/s` | `ms/tok` | `tok/step` | MTP Accept % | `TLB` Hit % | PCIe MB/tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Initial bring-up** (eager PyTorch GDN fallback, no graphs, PLD) | `0.84` (`1.0×`) | `1,184.0` | `1.43` | `58.3%` | `88.40%` | `438.3` |
| **2. + Fused NVRTC GDN + `piecewise_graph` + INT8 KV (`cold_drop=0.09`)** | `5.21` (`6.2×`) | `191.9` | `1.50` | `55.0%` | `95.24%` | `313.4` |
| **3. + Native 4-Stream MTP + `cold_drop=0.13`** | **`9.04` (`10.8×`)** | **`110.7`** | **`2.55`** | **`81.8%`** | **`98.45%`** | **`160.8`** |

- **Mixed-Precision Layout (higher precision than whole-model `IQ2`/`IQ3` GGUFs):** Full **BF16** for the `95.4 GiB` NVMe-mmap N-gram PLE table, token embeddings, RMSNorms, routers, hyper-connections, GDN conv1d, and MTP fusion (`fc_embedding`/`fc_hidden`); full **FP32** for GatedDeltaNet recurrent states; **INT8** for attention projections, shared experts, `lm_head`, and active/prefix KV caches; **UINT4** (`group_size=64`) for L1/L3 routed experts and MTP experts; **3-bit WINA** (`65%` keep ratio) for L2 RAM experts.
- **Hardware Bottleneck Note:** On `23.5 GiB` RAM, `210/512` (`41%`) of experts fit in L1 VRAM + L2 RAM, leaving `~160 MB/tok` of cold L3 NVMe reads; on `64+ GiB` RAM hosts, 100% of experts fit in L1+L2 with zero NVMe stalls.

### How We Took `Qwen3-Next-80B` from `16.8 -> 62.3 tok/s` (`3.22×` Peak Speedup)

Each optimization below was benchmarked back-to-back on the exact same 5-problem GSM8K suite on a single RTX 4090 (24 GB) + 32 GB DDR5 PC:

| Milestone | L1 / L2 Slots | Mean `tok/s` | Peak `tok/s` | L3 NVMe Misses | `TLB` Hit % | GSM8K |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **1. Baseline `UINT4`** (`L2=94`, no WINA / MTP / Lookahead) | `170 / 94` | `16.79` (`1.00×`) | `19.37` (`1.00×`) | — | `92.8%` | `5/5` |
| **2. + Exact-Byte `cuMemHostAlloc` L2 + Lookahead + `UINT4-WINA` + Native `mtp.*` (`K=1`)** | `170 / 137` | `21.55` (`1.28×`) | `29.83` (`1.54×`) | `14,377` | `96.6%` | `5/5` |
| **3. + CUDA-Graphed Cold L3 Drop (`9%`) + Dynamic Warm `K=2` MTP** | `170 / 137` | `28.18` (`1.68×`) | `38.46` (`1.99×`) | `5,920` (`-59%`) | `98.3%` | `5/5` |
| **4. + `UINT3-WINA 65%` Cold L2 (`1.316 MiB/exp`, `-30%` RAM)** | `170 / 196` | `29.46` (`1.75×`) | `40.32` (`2.08×`) | `3,497` (`-76%`) | `99.0%` | `5/5` |
| **5. + Hybrid-KV VRAM Reclaim + All-Hit Fast Piecewise + `two_tier` (Cold)** | `191 / 206` | `31.20` (`1.86×`) | `48.25` (`2.49×`) | `3,106` | `99.4%` | `4/5`* |
| **6. + Persistent Warm TLB Profile (`warm_tlb_profile.json` Restart)** | **`186 / 206`** | **`39.66` (`2.36×`)** | **`62.34` (`3.22×`)** | **`1,125` (`-92%`)** | **`99.8%`** | **`5/5`** |

- **Exact-Byte `cuMemHostAlloc` Flexible L2:** Eliminates PyTorch `CachingHostAllocator`'s power-of-2 slab rounding (which silently wasted ~2× pinned RAM per layer) and scales L2 dynamically to free host RAM instead of a fixed cap.
- **`UINT4-WINA` & `UINT3-WINA` Gate-First Conditional Fetch:** Computes `gate_proj` first on L2 Zero-Copy hits, scores neuron salience (`|SiLU(gate)| · ||W_down[:,j]||`), and fetches only the top-`k` `(up_j, down_j)` neuron slabs over PCIe. In 3-bit mode (`--l2-wina-bits 3`), exact `32-weights-into-3-uint32` packing shrinks L2 pages `-30%` (`1.875 -> 1.316 MiB`), expanding L2 capacity `+43%` (`137 -> 196–206` experts/layer).
- **CUDA-Graphed Hardware-Tier Cold L3 Expert Dropping (`--cold-drop-weight`):** Checks `gpu_expert_to_slot` live inside the CUDA Graph with zero extra syncs and drops an expert **only** if it is both physically unmapped on slow L3 NVMe (`slot == -1`) and below the normalized router-weight threshold (never touching L1/L2 hits or top-1), renormalizing remaining weights.
- **CUDA-Graphed Native `mtp.*` + `PLD` (`two_tier`):** Uses the model's official multi-token prediction head (`+190 MiB` VRAM) with a rolling L3-miss EMA gate that automatically unlocks `K=2` when warm (`K=3` when 100% L1+L2 mapped), averaging `2.32 tok/step`.
- **Hybrid-KV VRAM Reclaim + All-Hit Fast Piecewise + Persistent Warm TLB:** Reclaims unused VRAM on low-KV hybrid models (`GatedDeltaNet`, `24 MiB / 1K`), skips Python LRU/set churn on all-hit layers, and persists warmed L1+L2 expert ranks across restarts (`warm_tlb_profile.json`).

```powershell
# Default conservative serve (UINT4-WINA 50%, cold-drop 6%):
tmmu serve --model checkpoints/Qwen3-Next-80B-A3B-Instruct.tmmu --port 8000

# Turbo 80B mode (UINT3-WINA 65% + ColdDrop 9%, up to 62.3 tok/s on RTX 4090 + 32 GB RAM):
tmmu serve --model checkpoints/Qwen3-Next-80B-A3B-Instruct.tmmu --l2-wina-bits 3 --l2-wina-ratio 0.65 --cold-drop-weight 0.09
```

Open `docs/index.html` (or visit `http://localhost:8000/about` when running the server) for the full architecture walkthrough and Dense vs. Sparse-MoE findings.

---

## Quickstart (Python CLI)

### 1. Install

```powershell
# Create virtual environment and install PyTorch CUDA + TensorMMU
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### 2. Pre-Flight GPU & Disk Safety Check (`tmmu check`)

Before downloading 50–160 GB of weights, verify that your NVIDIA GPU (`sm_80+`), free VRAM, System RAM / cgroup limit, and disk have headroom — and see the auto-selected `tlb_slots` tier:

```powershell
tmmu check google/gemma-4-26B-A4B-it
tmmu check Qwen/Qwen3-Next-80B-A3B-Instruct
```

If a model cannot safely fit on your GPU (or if you accidentally launch on an unsupported pre-Ampere instance such as AWS `g4dn` Turing T4 `sm_75`), TensorMMU prints an explicit breakdown of `Core VRAM`, `Minimum Viable VRAM`, and `Recommended VRAM` and blocks before OOMing (override with `--force` only if intentional).

### 3. Stream-Compile & Serve (`tmmu compile` / `tmmu serve`)

Streaming compilation processes **one transformer layer at a time** (`< 2.0 GiB` peak VRAM for 26B, `< 4.8 GiB` peak VRAM for 80B):

```powershell
# Compile explicitly:
tmmu compile google/gemma-4-26B-A4B-it -o checkpoints/gemma-4-26B-A4B-it.tmmu

# Serve OpenAI + Anthropic + Playground UI:
tmmu serve --model checkpoints/gemma-4-26B-A4B-it.tmmu --port 8000
```

Or pass a Hugging Face repo ID directly to `tmmu serve` — the HTTP server binds **immediately**, returns `503 Service Unavailable` (`Retry-After: 10`) with live progress on `/v1/messages` and `/v1/chat/completions` while downloading and compiling in the background, and flips `/readyz` from `503` to `200 OK` automatically once loaded:

```powershell
tmmu serve --model google/gemma-4-26B-A4B-it --host 0.0.0.0 --port 8000
```

---

## Docker & Kubernetes Serving

### Docker Compose (Download + Compile + Serve)

```bash
# Downloads & stream-compiles TMMU_MODEL into ./checkpoints on first run,
# answering 200 on /livez and 503 on /readyz & /v1/messages until ready:
TMMU_MODEL=google/gemma-4-26B-A4B-it docker compose up --build
```

### Direct `docker run` (GHCR Package or Local Build)

```bash
# Pull prebuilt image from GitHub Container Registry (or run `docker build -t tensormmu:latest .`):
docker pull ghcr.io/ryanbeales/tensormmu:latest

docker run --gpus all --shm-size=4g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e TMMU_MODEL="Qwen/Qwen3-Next-80B-A3B-Instruct" \
  ghcr.io/ryanbeales/tensormmu:latest
```

### Kubernetes Probes (`deploy/k8s-deployment.yaml`)

| Endpoint | Purpose | While Downloading / Compiling / Loading | When Model Loaded |
| :--- | :--- | :--- | :--- |
| `GET /livez` (`/healthz`) | K8s `livenessProbe` | `200 OK` (`{"alive": true, "ready": false, "state": "compiling", ...}`) | `200 OK` |
| `GET /readyz` | K8s `readinessProbe` | `503 Service Unavailable` + `Retry-After: 10` | `200 OK` |
| `POST /v1/messages` | Anthropic Messages + Tools | `503` (`overloaded_error`, includes `state` & `progress_pct`) | `200 OK` / SSE |
| `POST /v1/chat/completions` | OpenAI Chat + Tools | `503` (`model_not_ready`, includes `state` & `progress_pct`) | `200 OK` / SSE |

See [`deploy/k8s-deployment.yaml`](deploy/k8s-deployment.yaml) for a complete Kubernetes `Deployment` + `Service` manifest with `/dev/shm` memory mount and cgroup-aware L2 pinned RAM sizing.

---

## Using TensorMMU with Coding Agents

### Agent `max_tokens` & Thinking Budget Tuning

Following the findings in [Tuning a Local Coding Agent](https://doug.sh/posts/tuning-a-local-coding-agent-oh-my-pi/), leaving `max_tokens` at `4,096` or `8,192` causes coding agents to truncate file-write tool calls mid-JSON whenever reasoning consumes 5,000–6,000 tokens. TensorMMU solves both halves of this problem out of the box:

1. **Default `max_tokens = 32,768`** (configurable via `--max-tokens` or `TMMU_DEFAULT_MAX_TOKENS`), backed by **`vAttention` CUDA Virtual Memory (`cuMemAddressReserve` / `cuMemMap`) static-VA KV slabs** (`4K -> 8K -> 16K -> 32K -> 256K+` with **0 CUDA Graph recaptures** and `--kv-cache-dtype int4` shrinking `Qwen4-35B` KV to `5.62 MiB / 1K`) so short turns map minimal physical `2 MiB` frames while long agent sessions expand seamlessly in-place.
2. **Bounded `thinking_token_budget = 6,144`** (configurable via `--thinking-budget`, OpenAI `reasoning_effort: "low"|"medium"|"high"`, or Anthropic `thinking: {"type": "enabled", "budget_tokens": 4096}`), automatically closing `<think>` / `<|channel>thought` when the reasoning budget is reached so `26,000+` tokens remain available for tool calls and code — and deferring `response_format` (`json_object` / `json_schema`) GPU grammar bitmasking until `</think>` closes so chain-of-thought stays unconstrained while the final JSON payload is guaranteed 100% schema-valid.

### Claude Code / Anthropic SDK (`/v1/messages`)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="tmmu-local"

claude --model gemma-4-26B-A4B-it-nvm-moe
```

### OpenAI SDK Tool Calling (`/v1/chat/completions`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="tmmu-local")

resp = client.chat.completions.create(
    model="gemma-4-26B-A4B-it-nvm-moe",
    messages=[{"role": "user", "content": "Run git status in the workspace using run_shell."}],
    tools=[{
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command in the workspace",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }],
)
print(resp.choices[0].message.tool_calls)
```

---

## Scaling Up on AWS GPU Instances

TensorMMU automatically scales `vm_mode`, L1 `tlb_slots`, and L2 Zero-Copy pinned RAM based on detected GPU HBM and host RAM — using the **exact same `.tmmu` / `.nvm` cartridge**:

- **`g5.2xlarge` / `g6.2xlarge` (24 GB A10G / L4):** Runs 26B–80B Sparse-MoE models in `vm_paged` mode (`L1 + L2 Zero-Copy + L3 NVMe`). *(Avoid `g4dn` T4 `sm_75`, which lacks BF16/Ampere tensor features — `tmmu check` will catch and warn immediately.)*
- **`g6e.2xlarge` / `g6e.4xlarge` (48 GB L40S + 64–128 GB RAM):** Automatically promotes 26B models to `all_resident` in HBM/GDDR6, and maps **100% of `Qwen3-Next-80B`'s 44 GB cartridge across L1 VRAM + L2 Zero-Copy** (`full_graph` mode, zero NVMe faults!).
- **`p4d` / `p5` (80 GB A100 / 80 GB H100 / 141 GB H200):** Automatically promotes `80B` cartridges to `all_resident` inside HBM, or unlocks **200B–400B+ Sparse-MoE models** (`Qwen3-235B-A22B`, DeepSeek-class MoEs) on a single GPU via `vm_paged` tiering!

---

## Related Work, Alternatives & Architectural Lineage

### Alternative Local MoE & Hybrid Inference Engines
Depending on your hardware and model size, several strong alternatives explore complementary points in the design space:

- **[Magnitude (`magnitudedev/magnitude`)](https://github.com/magnitudedev/magnitude):** A Rust/Seismic local agent inference engine that also tiers Sparse-MoE weights across `GPU VRAM -> System RAM -> NVMe` with `DFlash` / `DFlash2` speculative drafting across Metal, CUDA, Vulkan, and CPU. **Where TensorMMU differs:** Magnitude prioritizes cross-platform support and peak throughput via whole-model low-bit quantization (`NVFP4` / `Q2_0`), whereas TensorMMU targets NVIDIA CUDA Graphs and Zero-Copy `WINA` TLB paging while keeping sensitive recurrent trunks (`GatedDeltaNet`), routers, sparse attention indexers, and zero-VRAM `N-gram PLE` tables in **native `BF16`/`FP32` precision** directly from Hugging Face `.safetensors`.
- **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata), [PolyStrata (`simplexai-labs/PolyStrata`)](https://github.com/simplexai-labs/PolyStrata) & [MoMoE (`aflin/momoe`)](https://github.com/aflin/momoe):** Specialized C++/`llama.cpp` forks that hit higher peak `tok/s` (`~95–120+` on `Qwen3.8-Flash-Next` with `64 GB+` RAM) by combining aggressive `2–3 bit` (`IQ2_XS` / `IQ3`) GGUF quants, native Multi-Token Prediction (`MTP`) drafting, and **concurrent CPU `AVX-512` compute** for non-cached experts (with `Coaade-Inc/strataflow` exploring GGML per-expert streaming). **Where TensorMMU differs:** TensorMMU runs **100% of experts on the GPU** at lossless `4-bit` (`UINT4` group-64) compiled directly from Hugging Face `.safetensors` — paging across VRAM, zero-copy DDR5, and NVMe inside CUDA Graphs (even on `32 GB` RAM PCs or CPU-constrained Kubernetes pods) and scaling straight onto `48–141 GB` AWS GPUs.
- **[Colibrì (`JustVugg/colibri`)](https://github.com/JustVugg/colibri):** A pure-C hierarchical inference engine that also treats `NVMe -> System RAM -> GPU VRAM` as a demand-paged hierarchy for Sparse-MoE models, using explicit async C file I/O (`pread` / `io_uring`) and persistent `.coli_usage` hot-store pinning. **When to prefer Colibrì:** ultra-giant `400B–744B` MoEs (e.g., `GLM-5`, full `DeepSeek-V3/R1`) on disk-bound consumer PCs with zero Python/PyTorch runtime dependencies. **Where TensorMMU differs:** TensorMMU targets maximum single-GPU speed (`28–55 tok/s`) and full OpenAI/Anthropic agent serving in the `26B–120B+` regime (and `200B+` on AWS HBM GPUs) via `cudaHostAllocMapped` L2 Zero-Copy reads, Full/Piecewise CUDA Graphs, and native tool-calling endpoints.
- **[Raymond's Adaptive KV Streaming (`RaymondHuang210129/llama.cpp-adaptive-kv-streaming`)](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming):** Orthogonal and complementary — pages **long-context KV cache blocks** (`128K–256K` tokens) from System RAM through a shared GPU VRAM ring buffer when model weights already fit in VRAM, whereas TensorMMU pages **MoE model weights** while growing a GPU-resident KV cache on demand (`4K -> 32K`).
- **`llama.cpp` (`-ot` expert offload) & `KTransformers`:** Offload cold MoE experts to **host CPU cores** (`AVX-512` / `AMX`) instead of paging expert weights across PCIe onto the GPU. Great on workstation/server CPUs with 8–12 channel DDR5, whereas TensorMMU executes 100% of active experts on NVIDIA GPU SMs via L1 TLB + L2 Zero-Copy so ordinary 2-channel DDR5 desktops aren't bottlenecked by CPU GEMV threads.
- **Unified-Memory Engines (`Halogen Flash Server`, `MLX`):** Achieve `~37–45+ tok/s` on `80B` MoEs when the entire model sits in `128 GB+` unified memory (e.g., AMD Strix Halo or Apple M-series Ultra) with no PCIe boundary. TensorMMU brings tiered memory to discrete NVIDIA GPUs (`24 GB` RTX up to `80–141 GB` H100/H200) where weights exceed GPU VRAM.

### Google & DeepSeek Conditional / Neural Memory (and Why We Renamed from `NeuralVM`)
TensorMMU sits directly alongside recent architectural work from **Google** and **DeepSeek** on decoupling massive static knowledge capacity from active per-token GPU compute:

- **DeepSeek *Engram* (*Conditional Memory via Scalable Lookup*):** Introduces *conditional memory* alongside MoE conditional compute — storing massive static N-gram knowledge tables in host CPU DRAM/NVMe and prefetching deterministic `O(1)` hash lookups over PCIe with minimal latency overhead.
- **Google *Per-Layer Embeddings (`PLE`)* & *Titans* (*Neural Long-Term Memory*):** Google's Gemma ecosystem (`PLE`, supported directly in TensorMMU's compiler via zero-VRAM `ple_host.safetensors` offloading) shortcuts per-layer token knowledge lookup from host memory, while Google's *Titans* explores test-time-trained neural long-term memory modules.
- **From `NeuralVM` to `TensorMMU`:** This project began under the working name **`NeuralVM`** (*Neural Virtual Machine*) with the goal of decompiling *dense* models into hot reasoning trunks + swappable knowledge pages. Our Phases A–E experiments (preserved in this repo) showed that post-hoc *dense* FFN paging breaks down because dense layers activate 100% of channels per token — whereas **native Sparse-MoE routing (`1.95%–6.25%` active weights) and deterministic host lookup tables (`PLE` / `Engram`)** provide true hardware locality where a **GPU Memory Management Unit (`TensorMMU`) + TLB + L1/L2/L3 cache hierarchy** runs losslessly at interactive agent speeds.

---

## Repository Layout

- `tensormmu/` — Unified CLI (`tmmu check`, `tmmu compile`, `tmmu serve`), GPU/RAM/cgroup/disk safety checks (`hardware_safety.py`), streaming compiler wrapper (`compiler.py`), and OpenAI + Anthropic tool-call protocol engine (`tool_parser.py`).
- `runtime/` — NVRTC CUDA MoE-TLB, `UINT4-WINA`/`UINT3-WINA` & exact-byte `cuMemHostAlloc` Zero-Copy kernels (`moe_tlb_kernels.py`), 3-tier TLB cache & Cold L3 Drop manager (`moe_expert_tlb.py`), growable INT8-KV Full/Piecewise CUDA Graph decode runner (`cuda_graph_decode.py`), CUDA-graphed Native `mtp.*` drafter (`native_mtp.py`), zero-VRAM NVMe-mmap N-gram PLE & `qwen4_exp` patches (`mmap_ngram.py`), GatedDeltaNet fused kernels (`qwen3_next_kernels.py`), speculative decoding (`speculative_vm.py`), and HTTP/SSE server (`openai_server.py`).
- `decompiler/` — `O(1)`-VRAM single-layer streaming `.safetensors -> .tmmu/.nvm` serializer (`nvm_serializer.py`).
- `docs/QWEN4.md` — Dedicated `Qwen/Qwen4-35B-A3B` architecture, mixed-precision quantization rationale, context scaling, and GPU tier guide (`RTX 5060` 8 GB → `RTX 5090` 32 GB → `H100` 80 GB).
- `docs/index.html` — Standalone technical explanation website (also served at `GET /about`).
- `benchmarks/` — Historical Phase 1–H research & benchmark reproduction scripts plus archived RTX 4090 JSON telemetry (`benchmarks/results/`).
- `Dockerfile`, `docker-compose.yml`, `deploy/k8s-deployment.yaml` — Container & Kubernetes deployment manifests.

## License

[MIT](LICENSE)
