# TensorMMU (`tmmu`)

**Hardware-Inspired GPU Virtual Memory, TLB Paging & Zero-Copy Inference Server for Sparse-MoE LLMs and Coding Agents.**

> **Target Platforms:** Linux & Windows with NVIDIA GPUs (`sm_80+`: RTX 30/40/50-series, A10G, L4, L40S, A100, H100, H200, Blackwell). *(macOS/Metal is not targeted.)*

Modern CPUs do not require an entire binary to fit in L1 cache before executing — they rely on an **MMU**, a **TLB**, and tiered memory (`L1 -> L2 -> RAM -> NVMe`). **TensorMMU** applies that exact architecture to Sparse Mixture-of-Experts (`MoE`) and hybrid LLMs like **`Qwen/Qwen4-35B-A3B`**, **`google/gemma-4-26B-A4B-it`**, **`google/gemma-4-E4B-it`**, **`Qwen/Qwen3-Next-80B-A3B-Instruct`**, and **`Qwen/Qwen3.8-Flash-Next` (`167B`)**.

### Why TensorMMU?
- **100% GPU-Executed Tiered MoE (`L1 VRAM TLB -> L2 Zero-Copy DDR5 WINA -> L3 NVMe DMA`):** Runs every active expert on GPU SMs inside CUDA Graphs — with graceful VRAM pressure relief & automatic OOM recovery (`v0.6.21`) and no server-CPU `AVX-512` bottleneck on 2-channel consumer desktops.
- **Precision-First Mixed Bit-Depth (`BF16`/`FP32` Core + Zero-VRAM `BF16` PLE):** Compiles directly from Hugging Face `.safetensors` (or pulls pre-compiled `.tmmu` cartridges), keeping `GatedDeltaNet` recurrent cores, routers, sparse-attention indexers, and `38–95 GiB` NVMe-mmap N-gram PLE tables unquantized while packing cold experts in `UINT4`/`UINT3` + `RHT64` Hadamard rotation (plus `ResidentW4MLP` `uint4_vec16` for dense `all_resident` cartridges like Gemma-4-E4B).
- **Agent-Ready Speed & Multimodal Features Out of the Box:** Lossless greedy & stochastic (`temp > 0`) `DFlash`/`DFlash2` + `MTP` speculative decoding, `vAttention` zero-recapture growable `INT8`/`RHT32-INT4` KV caches, Radix prefix caching, CUDA-graphed multi-agent batching, zero-recompile `VisionSidecar` (Qwen4 & Gemma 4 SigLIP vision with 1-image GPU micro-batching + Gemma 4 native `input_audio` / `audio_url`), GPU JSON-schema bitmasking, and native OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) tool calling.

---

## Headline Benchmarks

Measured live on single consumer NVIDIA GPUs (`TensorMMU v0.6.8` for `Qwen4-35B-A3B` and `Gemma-4-26B-A4B-it` RTX 5060 Ti; full breakdowns in [`docs/QWEN4.md`](docs/QWEN4.md), [`docs/GEMMA4.md`](docs/GEMMA4.md), and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)):

| Model | GPU / RAM | Allocated VRAM | TTFT | Batch=1 Decode | Batch=4 Aggregate | Highlights |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** *(35B / 3B active + 38.2 GiB PLE)* | 1× **RTX 4090 24 GB** + 23.5 GB RAM | **19.12 GiB** *(w/ GPU Vision)* / **18.10 GiB** *(text)* | **`0.39–0.41 s`** | **`143.9 – 239.7 tok/s`** (**`372 tok/s` peak** Math CoT) · **`123.2 tok/s`** *(`temp=0.7`)* | **`157.3 tok/s`** wall (**`188.0 tok/s` peak decode**, `47.0`/stream) | **`60.2 tok/s`** @ 55K warm ctx, `BF16` GDN + `VisionSidecar` |
| **`Gemma-4-26B-A4B-it`** *(26B / 3.8B active, 128E)* | 1× **RTX 5060 Ti 16 GB** (`sm_120`) + 32 GB RAM | **11.63 GiB** | **`0.38–0.40 s`** | **`31.3 – 64.1 tok/s`** (**`64.1 tok/s` peak** Math CoT, `8.7 tok/step` `DFlash`) | — | `78/128` L1 `UINT3` + `50` L2 `UINT3-WINA`, `RHT32-INT4` KV, `0` NVMe misses |
| **`Gemma-4-26B-A4B-it`** *(26B / 3.8B active, 128E)* | 1× **RTX 4090 24 GB** + 32 GB RAM | **8.15 GiB** | **`0.52 s`** | **`49.1 – 55.2 tok/s`** | — | `48` L1 + `80` L2 Zero-Copy, **100% GSM8K (5/5)** |
| **`Qwen3-Next-80B-A3B`** *(80B / 3B active, 512E)* | 1× **RTX 4090 24 GB** + 32 GB RAM | **18.80 GiB** | **`2.6 s`** | **`39.7 tok/s`** (**`62.3` peak**) | — | `99.8%` TLB hit, **100% GSM8K (5/5)** *(vs. `0.38 tok/s` naive BF16 offload)* |
| **`Qwen3.8-Flash-Next`** *(167B / 6B + 95.4 GiB PLE)* | 1× **RTX 4090 24 GB** + 23.5 GB RAM | **17.82 GiB** | `22.4 s` *(cold)* | **`9.04 tok/s`** (`2.55 tok/step`) | — | Runs a `335 GiB` BF16 model in `47.5 GiB` total VRAM+RAM (`81.8%` MTP) |

---

## Quickstart

### 1. Install (Python CLI)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux/WSL2: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

Check hardware fit before downloading weights (`sm_80+` required):

```powershell
tmmu check Qwen/Qwen4-35B-A3B
tmmu check google/gemma-4-26B-A4B-it
```

---

### 2. Run `Qwen/Qwen4-35B-A3B` (24 GB RTX 3090/4090 or 32 GB RTX 5090)

Serves full `BF16` `GatedDeltaNet` + `256/256` `UINT3` L1 + `DFlash2` block-diffusion drafting + zero-recompile `VisionSidecar` (`~19.1 GiB` VRAM, `144–240 tok/s` mean / **`372 tok/s` peak** on RTX 4090):

```bash
# Python CLI (Linux/WSL2):
TMMU_L1_BITS=3 TMMU_TLB_SLOTS=256 TMMU_CPU_EMBED=1 TMMU_MAX_BATCH_SIZE=4 \
tmmu serve --model Qwen/Qwen4-35B-A3B \
  --draft-mode dflash --dflash-model incoai/Qwen4-35B-A3B-DFlash2 \
  --gdn-in-proj-dtype bf16 --host 0.0.0.0 --port 8000
```

```bash
# Docker (auto-downloads & stream-compiles on first run):
docker run --gpus all --shm-size=8g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e TMMU_MODEL="Qwen/Qwen4-35B-A3B" \
  -e TMMU_DRAFT_MODE="dflash" \
  -e TMMU_DFLASH_MODEL="incoai/Qwen4-35B-A3B-DFlash2" \
  -e TMMU_GDN_IN_PROJ_DTYPE="bf16" \
  -e TMMU_L1_BITS="3" -e TMMU_TLB_SLOTS="256" -e TMMU_CPU_EMBED="1" \
  -e TMMU_MAX_BATCH_SIZE="4" \
  ghcr.io/ryanbeales/tensormmu:latest
```

> Need lower VRAM or faster GDN on Ada/Blackwell? Pass `--gdn-in-proj-dtype fp8` (or `int8` / `int4`) and `--kv-cache-dtype int4` on the **exact same `.tmmu` cartridge** — no recompile required. See **[`docs/QWEN4.md`](docs/QWEN4.md)** for 8 GB–80 GB GPU configs.

---

### 3. Run `google/gemma-4-26B-A4B-it` (16 GB RTX 5060 Ti or 24 GB RTX 4090)

Serves `Gemma-4-26B-A4B-it` with `UINT3` L1 + `UINT3-WINA` L2 Zero-Copy, `RHT32-INT4` KV compression, and bidirectional `DFlash` (`z-lab/gemma-4-26B-A4B-it-DFlash`):

```bash
# Python CLI — RTX 5060 Ti 16 GB (use TMMU_TLB_SLOTS=64 on shared 16 GB cards, or omit on 24 GB+):
TMMU_L1_BITS=3 TMMU_TLB_SLOTS=64 TMMU_CPU_EMBED=1 TMMU_VISION_DEVICE=auto \
TMMU_PREFIX_CACHE_RAM_MB=1024 TMMU_MAX_BATCH_SIZE=2 \
tmmu serve --model google/gemma-4-26B-A4B-it \
  --draft-mode dflash --dflash-model z-lab/gemma-4-26B-A4B-it-DFlash \
  --kv-cache-dtype int4 --l2-wina-bits 3 --l2-wina-ratio 0.50 --cold-drop-weight 0.0 \
  --host 0.0.0.0 --port 8000
```

```bash
# Docker — RTX 5060 Ti 16 GB:
docker run --gpus all --shm-size=2g -p 8000:8000 \
  -v "$(pwd)/checkpoints:/models/cartridges" \
  -v "$(pwd)/hf_cache:/models/hf_cache" \
  -e HF_TOKEN="$HF_TOKEN" \
  -e TMMU_MODEL="google/gemma-4-26B-A4B-it" \
  -e TMMU_DRAFT_MODE="dflash" \
  -e TMMU_DFLASH_MODEL="z-lab/gemma-4-26B-A4B-it-DFlash" \
  -e TMMU_L1_BITS="3" -e TMMU_TLB_SLOTS="64" -e TMMU_KV_CACHE_DTYPE="int4" \
  -e TMMU_CPU_EMBED="1" -e TMMU_VISION_DEVICE="auto" \
  -e TMMU_L2_WINA_BITS="3" -e TMMU_L2_WINA_RATIO="0.50" -e TMMU_COLD_DROP_WEIGHT="0.0" \
  -e TMMU_PREFIX_CACHE_RAM_MB="1024" -e TMMU_MAX_BATCH_SIZE="2" \
  ghcr.io/ryanbeales/tensormmu:latest
```

> See **[`docs/GEMMA4.md`](docs/GEMMA4.md)** for full RTX 5060 Ti 16 GB tuning tips, Kubernetes manifests, and 24 GB+ all-resident configs.

---

### 4. Connect Coding Agents (Claude Code / OpenAI SDK)

TensorMMU defaults to `max_tokens=32768` and `thinking_token_budget=6144` so reasoning never truncates tool-call JSON, and serves both Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` (including multimodal `image` / `image_url` and Gemma 4 `input_audio` / `audio_url` blocks):

```bash
# Claude Code / Anthropic SDK:
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="tmmu-local"
claude --model Qwen4-35B-A3B
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="tmmu-local")
resp = client.chat.completions.create(
    model="gemma-4-26B-A4B-it",
    messages=[{"role": "user", "content": "Write a Python O(1) LRU cache."}],
)
print(resp.choices[0].message.content)
```

---

## Documentation & Guides

- **[`docs/QWEN4.md`](docs/QWEN4.md)** — `Qwen/Qwen4-35B-A3B` mixed-precision table, `v0.6.8` RTX 4090 benchmarks (single-stream, stochastic `temp=0.7`, multi-agent batching, `55K` context), `VisionSidecar`, and 8 GB–80 GB GPU scaling.
- **[`docs/GEMMA4.md`](docs/GEMMA4.md)** — `google/gemma-4-26B-A4B-it` setup, **RTX 5060 Ti 16 GB (`sm_120`)** install & VRAM headroom tuning, bidirectional `DFlash` v1, and Kubernetes/Docker examples.
- **[`docs/NEMOCHONK.md`](docs/NEMOCHONK.md)** — `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5) native GDP + 2-matrix `dp4a` + `full_graph` CUDA Graph experiments, per-layer bit-depth sensitivity (`UINT3` vs `UINT2`), and RTX 4090 speed/quality trade-offs.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 3-tier virtual memory internals (`L1/L2/L3`, `WINA`, `vAttention` VMM, `RHT32-INT4` KV, `RHT64` W3A8), 80B/167B optimization tables, AWS/K8s scaling, and comparisons with Magnitude, Strata, Colibrì, `llama.cpp`, and KTransformers.
- **[`docs/index.html`](docs/index.html)** — Standalone visual architecture overview (also served live at `GET /about`).
- **[`benchmarks/README.md`](benchmarks/README.md)** — Historical Phase 1–H research scripts and archived RTX 4090 JSON telemetry.

## License

[MIT](LICENSE)
