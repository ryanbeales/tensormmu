# Running & Tuning `google/gemma-4-26B-A4B-it` in TensorMMU (RTX 5060 Ti 16 GB & RTX 4090)

[**← Back to Main TensorMMU README**](../README.md) · [**Qwen4 Guide**](QWEN4.md) · [**Architecture Deep-Dive**](ARCHITECTURE.md)

This guide covers how TensorMMU (`v0.6.22`) runs **`google/gemma-4-26B-A4B-it`** (and dense **`google/gemma-4-E4B-it` / `E2B`**) — with a dedicated walkthrough for deploying `26B-A4B` on an **NVIDIA RTX 5060 Ti 16 GB (`sm_120`, Blackwell)** using `UINT3` L1 + `UINT3-WINA` L2 Zero-Copy paging, `RHT32-INT4` KV compression, bidirectional `DFlash` speculative decoding (`z-lab/gemma-4-26B-A4B-it-DFlash`), zero-recompile SigLIP vision & native audio, and automatic VRAM pressure relief.

---

## 1. Model Architecture & Memory Profile

`google/gemma-4-26B-A4B-it` is a 30-layer Sparse-MoE multimodal model (`26B` total / `3.8B` active per token):

- **5:1 Sliding-Window + Global Attention Hybrid (`30` layers):** `25` sliding-window attention layers (`DynamicSlidingWindowLayer`) + `5` global attention layers (`DynamicLayer`), with `Gemma4RMSNorm` and per-layer rotary embeddings.
- **Fine-Grained Sparse MoE (`128` experts/layer, Top-8 active):** Compiles into a **`15.3 GB`** `.tmmu` cartridge (`< 2.0 GiB` peak VRAM during streaming compilation).
- **VRAM Tiers (`tmmu check` on RTX 5060 Ti 16 GB):**
  - **Core Trunk:** `4.55 GiB`
  - **Minimum Viable:** `5.76 GiB`
  - **Recommended (`vm_paged`):** `10.45 GiB`
  - **All-Resident (`128/128` L1):** `14.23 GiB`
  - **KV Cache Growth:** `61.9 MiB / 1K` tokens in `INT8` (shrinks `~2×` further with `--kv-cache-dtype int4` / `RHT32-INT4`).

Because all `128` experts/layer easily fit across `L1 VRAM + L2 Zero-Copy pinned DDR5` on any 16 GB GPU with `>= 16 GB` host RAM, **100% of experts remain mapped (`0` NVMe misses)** and TensorMMU runs in zero-sync **`full_graph` CUDA Graph** mode.

---

## 2. Measured Performance (RTX 5060 Ti 16 GB & RTX 4090 24 GB)

| Hardware | TensorMMU Config | Allocated VRAM | TTFT | Decode Throughput | Quality / Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **1× RTX 5060 Ti 16 GB** (`sm_120`, 32 GB RAM, Kubernetes) | `v0.6.8`, `vm_paged` (`78/128` L1 `UINT3` + `50` L2 `UINT3-WINA`), `RHT32-INT4` KV, `z-lab/gemma-4-26B-A4B-it-DFlash`, `full_graph` | **`11.63 GiB`** (`11,908 MiB`) | **`0.40 s`** | **`31.3 tok/s`** (`30.0 tok/s` E2E, GSM8K CoT) | Zero NVMe misses, PCIe 5.0 L2 Zero-Copy |
| **1× RTX 4090 24 GB** (`sm_89`, 32 GB DDR5) | `vm_paged` (`48` L1 + `80` L2 Zero-Copy), `full_graph` | **`8.15 GiB`** | **`0.52 s`** | **`49.1 – 55.2 tok/s`** | **100% GSM8K (5/5)**, `100%` L1+L2 mapped |

---

## 3. RTX 5060 Ti 16 GB (`sm_120`) Install & Tuning Guide

### Hardware & Environment Tested
- **GPU:** NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120` Blackwell, `15.48 GiB` total VRAM, `448 GB/s` GDDR7, PCIe 5.0)
- **Host RAM:** `32 GiB` (`~20.8 GiB` available to pod)
- **Runtime:** `ghcr.io/ryanbeales/tensormmu:latest` (`v0.6.8`, Python 3.11 + PyTorch CUDA 12.8 `cu128` wheels with bundled `libnvrtc.so.12`)
- **Storage:** `/models` mounted on local NVMe or NFS PVC (`15.3 GB` cartridge + HF cache)

### Key Tuning Flags for 16 GB GPUs

| Setting | Value | Why It Matters on 16 GB (`RTX 5060 Ti`) |
| :--- | :--- | :--- |
| `TMMU_MODEL` | `google/gemma-4-26B-A4B-it` | Auto-compiles or loads existing `gemma-4-26B-A4B-it.tmmu` cartridge. |
| `TMMU_DRAFT_MODE` | `dflash` | Enables parallel block-diffusion speculative decoding. |
| `TMMU_DFLASH_MODEL` | `z-lab/gemma-4-26B-A4B-it-DFlash` | Official Gemma 4 26B bidirectional DFlash v1 drafter. |
| `TMMU_L1_BITS` | `3` | Packs L1 VRAM experts in 3-bit (`UINT3`), fitting more hot experts on GPU. |
| `TMMU_L2_WINA_BITS` | `3` | Packs L2 Zero-Copy RAM experts in `UINT3-WINA` (`-30%` RAM, faster PCIe transfer). |
| `TMMU_L2_WINA_RATIO` | `0.50` | Gate-First conditional fetch reads only the top 50% active neurons over PCIe. |
| `TMMU_KV_CACHE_DTYPE` | `int4` | Enables `RHT32-INT4` Walsh-Hadamard KV cache compression (`~3.56×` smaller than `BF16`, crucial for Gemma 4's `61.9 MiB/1K` `INT8` KV footprint). |
| `TMMU_CPU_EMBED` | `1` | Offloads token embeddings to Zero-Copy pinned RAM (`0 B` VRAM). |
| `TMMU_VISION_DEVICE` | `auto` | Keeps vision weights offloaded to CPU RAM (`0 B` steady VRAM) when free VRAM `< 2.5 GiB`, staging over PCIe only during image prefills. |
| `TMMU_TLB_SLOTS` | **`64`** *(shared 16 GB)* / **`72`** *(dedicated 16 GB)* | **Important headroom tip (see below).** |
| `TMMU_PREFIX_CACHE_RAM_MB` | `1024` | Bounds CPU Radix prefix cache snapshots to `1 GiB` RAM. |
| `TMMU_MAX_BATCH_SIZE` | `2` | Keeps StaticCache batching memory tight on 16 GB cards. |
| `PYTORCH_CUDA_ALLOC_CONF` | `max_split_size_mb:128,garbage_collection_threshold:0.75` | Reduces CUDA allocator fragmentation on 16 GB VRAM. |

> [!TIP]
> **16 GB VRAM Headroom (`TMMU_TLB_SLOTS`) & `v0.6.21` Auto-Recovery:** On a shared RTX 5060 Ti (e.g., `~13.5 / 15.48 GiB` free VRAM when another workload or desktop compositor uses ~2 GiB), auto-config selects `tlb_slots=78/128`. As of **`v0.6.21`**, TensorMMU includes **graceful VRAM pressure relief and automatic OOM recovery** (flushing prefix cache / staging buffers and retrying cleanly instead of crashing), and `v0.6.16` adds tied CPU embed + `FP8` `lm_head` and `TMMU_SHARED_MLP_DTYPE=int4`. Setting **`TMMU_TLB_SLOTS=56`–`64`** on shared 16 GB cards (or **`72`–`80`** on dedicated headless 16 GB cards) still gives the smoothest steady-state prefill and long-context headroom.

### Gemma 4 Runtime Notes (`v0.6.5`–`v0.6.22`)
- **1-Image GPU Micro-Batching (`v0.6.22`):** `VisionSidecar` encodes multi-image prompts 1 image at a time on GPU to keep peak SigLIP activation VRAM bounded on 16 GB cards.
- **Graceful VRAM Pressure Relief & OOM Recovery (`v0.6.21`):** Automatic VRAM headroom checks, cache eviction, and OOM retry across the server, `MultiAgentBatcher`, and `VisionSidecar`.
- **Zero-Recompile Native Audio (`v0.6.20`) & SigLIP Vision (`v0.6.17`, `v0.6.19`):** Supports OpenAI `input_audio` / `audio_url` (WAV/PCM16) and `image_url` / Anthropic `image` on existing `.tmmu` cartridges without recompiling, including single-shard `model.safetensors` fallback and Gemma-4-E4B multimodal `per_layer_inputs`.
- **Tied CPU Embed + `FP8` `lm_head` & `INT4` Shared MLP (`v0.6.16`):** Reduces steady VRAM for `Gemma-4-26B-A4B-it` via `TMMU_SHARED_MLP_DTYPE=int4` and `FP8` `lm_head` support.
- **Dense Gemma-4-E4B / E2B Full CUDA Graphs (`v0.6.9`–`v0.6.15`):** Full CUDA Graph decode with per-layer embeddings, shared KV layers, `all_resident` `ResidentW4MLP` (`uint4_vec16` load-time folding), chunked `INT8` `lm_head`, and 16-warp `phase_c_tlb_down_add_kernel`.
- **Empty Thought-Block Stripping (`v0.6.14`):** Strips empty Gemma-4 `<|channel>thought<channel|>` blocks in both streaming and non-streaming responses.
- **Bidirectional DFlash v1 Guard (`v0.6.7`):** `z-lab/gemma-4-26B-A4B-it-DFlash` uses bidirectional DFlash v1 (`is_causal=False`), which TensorMMU automatically detects via `dflash_is_causal` so draft graph capture handles both bidirectional DFlash v1 (Gemma 4) and causal DFlash2 (Qwen4).
- **Zero-Sync RoPE inside CUDA Graphs (`v0.6.6`):** Bypasses Hugging Face's `@dynamic_rope_update` GPU→CPU sync during Gemma 4 CUDA Graph capture so decode stays in `full_graph` mode.
- **`transformers 5.26+` Compatibility (`v0.6.5`):** Supports `Gemma4RMSNorm.variance_epsilon` and OOM-safe CPU fallback in `VisionSidecar`.

---

## 4. Launch Examples

### Python CLI (RTX 5060 Ti 16 GB)

```powershell
# PowerShell (Windows / local venv):
$env:TMMU_L1_BITS = "3"
$env:TMMU_TLB_SLOTS = "64"
$env:TMMU_CPU_EMBED = "1"
$env:TMMU_VISION_DEVICE = "auto"
$env:TMMU_PREFIX_CACHE_RAM_MB = "1024"
$env:TMMU_MAX_BATCH_SIZE = "2"

tmmu serve --model google/gemma-4-26B-A4B-it `
  --draft-mode dflash --dflash-model z-lab/gemma-4-26B-A4B-it-DFlash `
  --kv-cache-dtype int4 --l2-wina-bits 3 --l2-wina-ratio 0.50 --cold-drop-weight 0.0 `
  --host 0.0.0.0 --port 8000
```

```bash
# Linux / WSL2:
TMMU_L1_BITS=3 TMMU_TLB_SLOTS=64 TMMU_CPU_EMBED=1 TMMU_VISION_DEVICE=auto \
TMMU_PREFIX_CACHE_RAM_MB=1024 TMMU_MAX_BATCH_SIZE=2 \
tmmu serve --model google/gemma-4-26B-A4B-it \
  --draft-mode dflash --dflash-model z-lab/gemma-4-26B-A4B-it-DFlash \
  --kv-cache-dtype int4 --l2-wina-bits 3 --l2-wina-ratio 0.50 --cold-drop-weight 0.0 \
  --host 0.0.0.0 --port 8000
```

### Docker (`ghcr.io/ryanbeales/tensormmu:latest`)

```bash
docker run --gpus all --shm-size=2g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e HF_TOKEN="$HF_TOKEN" \
  -e TMMU_MODEL="google/gemma-4-26B-A4B-it" \
  -e TMMU_DRAFT_MODE="dflash" \
  -e TMMU_DFLASH_MODEL="z-lab/gemma-4-26B-A4B-it-DFlash" \
  -e TMMU_L1_BITS="3" \
  -e TMMU_TLB_SLOTS="64" \
  -e TMMU_KV_CACHE_DTYPE="int4" \
  -e TMMU_CPU_EMBED="1" \
  -e TMMU_VISION_DEVICE="auto" \
  -e TMMU_L2_WINA_BITS="3" \
  -e TMMU_L2_WINA_RATIO="0.50" \
  -e TMMU_COLD_DROP_WEIGHT="0.0" \
  -e TMMU_PREFIX_CACHE_RAM_MB="1024" \
  -e TMMU_MAX_BATCH_SIZE="2" \
  -e PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.75" \
  ghcr.io/ryanbeales/tensormmu:latest
```

### Kubernetes Snippet (RTX 5060 Ti 16 GB Node)

```yaml
spec:
  nodeSelector:
    nvidia.com/gpu.product: NVIDIA-GeForce-RTX-5060-Ti
  runtimeClassName: nvidia
  containers:
    - name: tensormmu
      image: ghcr.io/ryanbeales/tensormmu:latest
      args: ["--host", "0.0.0.0", "--port", "8000", "--fail-livez-on-error"]
      env:
        - name: TMMU_MODEL
          value: "google/gemma-4-26B-A4B-it"
        - name: TMMU_DRAFT_MODE
          value: "dflash"
        - name: TMMU_DFLASH_MODEL
          value: "z-lab/gemma-4-26B-A4B-it-DFlash"
        - name: TMMU_L1_BITS
          value: "3"
        - name: TMMU_TLB_SLOTS
          value: "64"
        - name: TMMU_KV_CACHE_DTYPE
          value: "int4"
        - name: TMMU_CPU_EMBED
          value: "1"
        - name: TMMU_VISION_DEVICE
          value: "auto"
        - name: TMMU_L2_WINA_BITS
          value: "3"
        - name: TMMU_L2_WINA_RATIO
          value: "0.50"
        - name: TMMU_COLD_DROP_WEIGHT
          value: "0.0"
        - name: TMMU_PREFIX_CACHE_RAM_MB
          value: "1024"
        - name: TMMU_MAX_BATCH_SIZE
          value: "2"
        - name: PYTORCH_CUDA_ALLOC_CONF
          value: "max_split_size_mb:128,garbage_collection_threshold:0.75"
      resources:
        requests: { nvidia.com/gpu: "1" }
        limits:   { nvidia.com/gpu: "1" }
```

### 24 GB+ GPUs (RTX 3090 / 4090 / 5090 — All-Resident)

On 24 GB+ cards, all `128/128` experts fit directly in L1 VRAM (`~14.2 GiB` in `UINT3`, or `~8.15 GiB` with `48` L1 + `80` L2 Zero-Copy):

```bash
tmmu serve --model google/gemma-4-26B-A4B-it \
  --draft-mode dflash --dflash-model z-lab/gemma-4-26B-A4B-it-DFlash \
  --host 0.0.0.0 --port 8000
```
