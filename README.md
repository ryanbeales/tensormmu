# TensorMMU (`tmmu`)

**Hardware-Inspired GPU Virtual Memory, TLB Paging & Zero-Copy Inference Server for Sparse-MoE LLMs and Coding Agents.**

> **Target Platforms:** Linux & Windows with NVIDIA GPUs (`sm_80+`: RTX 30/40/50-series, A10G, L4, L40S, A100, H100, H200, Blackwell). *(macOS/Metal is not targeted.)*

Modern CPUs do not require an entire binary to fit in L1 cache before executing — they rely on an **MMU**, a **TLB**, and tiered memory (`L1 -> L2 -> RAM -> NVMe`). **TensorMMU** applies that exact architecture to Sparse Mixture-of-Experts (`MoE`) and hybrid LLMs like **`Qwen/Qwen4-35B-A3B`**, **`google/gemma-4-26B-A4B-it`**, **`google/gemma-4-E4B-it`**, **`Qwen/Qwen3-Next-80B-A3B-Instruct`**, and **`Qwen/Qwen3.8-Flash-Next` (`167B`)**.

### Why TensorMMU?
- **100% GPU-Executed Tiered MoE (`L1 VRAM TLB -> L2 Zero-Copy DDR5 WINA -> L3 NVMe DMA`):** Runs every active expert on GPU SMs inside CUDA Graphs — with In-VRAM Rank-16 Gate Sketches, Co-Activation Strip Permutation, Router-Tiered Tail Expert Skipping (`TMMU_TAIL_DROP_WEIGHT`), graceful VRAM pressure relief & automatic OOM recovery, and no server-CPU `AVX-512` bottleneck on 2-channel consumer desktops.
- **Bit-Exact Lossless `BF16` GPU-zram (`ZipServ-TC4`) & Mixed Bit-Depth:** Compiles directly from Hugging Face `.safetensors` (or pulls pre-compiled `.tmmu` cartridges), keeping `GatedDeltaNet` recurrent cores, routers, sparse-attention indexers, Vision/Audio towers, and `38–95 GiB` NVMe-mmap N-gram PLE tables unquantized — with opt-in ZipServ-inspired bit-exact 4-bit exponent compression (`--lossless-bf16 core`: `-24.9%` VRAM, `0` bit diffs, fused PTX `mma.sync.m16n8k16` Tensor Core kernel `1.12×–1.48×` faster than `cuBLAS`) alongside `UINT4`/`UINT3` + `RHT64` experts.
- **Agent-Ready Speed & Multimodal Features Out of the Box:** Lossless greedy & stochastic (`temp > 0`) `DFlash`/`DFlash2` + `MTP` speculative decoding, `vAttention` zero-recapture growable `INT8`/`RHT32-INT4` KV caches, Radix prefix caching, CUDA-graphed multi-agent batching, zero-recompile `VisionSidecar` (Qwen4 & Gemma 4 SigLIP vision with 1-image GPU micro-batching + Gemma 4 native `input_audio` / `audio_url`), GPU JSON-schema bitmasking, and native OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) tool calling.

---

## Headline Benchmarks

Measured live on single consumer NVIDIA GPUs (`TensorMMU v0.6.50` for `Qwen4-35B-A3B`, `Gemma-4-26B-A4B-it`, and `Gemma-4-E4B-it`; full breakdowns in [`docs/QWEN4.md`](docs/QWEN4.md), [`docs/GEMMA4.md`](docs/GEMMA4.md), and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)):

| Model | GPU / RAM | Allocated VRAM | TTFT | Batch=1 Decode | Batch=4 Aggregate | Highlights |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** *(35B / 3B active + 38.2 GiB PLE)* | 1× **RTX 4090 24 GB** + 23.5 GB RAM | **17.90 GiB** *(w/ `ZipServ-TC4` + Vision)* | **`0.39–0.41 s`** | **`171.6 – 239.7 tok/s`** (**`372 tok/s` peak** Math CoT) · **`123.2 tok/s`** *(`temp=0.7`)* | **`157.3 tok/s`** wall (**`188.0 tok/s` peak decode**, `47.0`/stream) | Lossless `BF16` GDN (`-24.9%`, `0` bit diffs), **`60.2 tok/s`** @ 55K warm ctx |
| **`Gemma-4-26B-A4B-it`** *(26B / 3.8B active, 128E)* | 1× **RTX 5060 Ti 16 GB** (`sm_120`) + 32 GB RAM | **9.82 GiB** | **`0.38–0.40 s`** | **`34.4 – 65.4 tok/s`** (**`69.9 tok/s` peak** GSM8K CoT, **100% 5/5**) | — | `64/128` L1 + `64` L2 `UINT3-WINA` (`0.35`) + **Rank-16 Gate Sketch** + `tail_drop=0.06` |
| **`Gemma-4-26B-A4B-it`** *(26B / 3.8B active, 128E)* | 1× **RTX 4090 24 GB** + 32 GB RAM | **8.15 GiB** | **`0.52 s`** | **`49.1 – 55.2 tok/s`** | — | `48` L1 + `80` L2 Zero-Copy, **100% GSM8K (5/5)** |
| **`Gemma-4-E4B-it`** *(Dense + Vision + Audio)* | 1× **RTX 3060 12 GB** (`sm_86`) | **4.77 GiB** | **`0.40 s`** | **`42.1 – 51.4 tok/s`** | — | `all_resident` + **`ZipServ-TC4`** lossless BF16 on Text+Vision+Audio (`-493 MiB`, `0` bit diffs) |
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

Serves bit-exact lossless `BF16` `GatedDeltaNet` (`ZipServ-TC4`, `-24.9%` VRAM) + `256/256` `UINT3` L1 + `DFlash2` block-diffusion drafting + zero-recompile `VisionSidecar` (`~17.9 GiB` VRAM, **`171.6–240 tok/s`** / **`372 tok/s` peak** on RTX 4090):

```bash
# Python CLI (Linux/WSL2):
TMMU_L1_BITS=3 TMMU_TLB_SLOTS=256 TMMU_CPU_EMBED=1 TMMU_MAX_BATCH_SIZE=4 \
TMMU_LOSSLESS_BF16=core \
tmmu serve --model Qwen/Qwen4-35B-A3B \
  --draft-mode dflash --dflash-model incoai/Qwen4-35B-A3B-DFlash2 \
  --gdn-in-proj-dtype bf16 --lossless-bf16 core --host 0.0.0.0 --port 8000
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
  -e TMMU_LOSSLESS_BF16="core" \
  -e TMMU_L1_BITS="3" -e TMMU_TLB_SLOTS="256" -e TMMU_CPU_EMBED="1" \
  -e TMMU_MAX_BATCH_SIZE="4" \
  ghcr.io/ryanbeales/tensormmu:latest
```

> Need lower VRAM or faster GDN on Ada/Blackwell? Pass `--gdn-in-proj-dtype fp8` (or `int8` / `int4`) and `--kv-cache-dtype int4` on the **exact same `.tmmu` cartridge** — no recompile required. See **[`docs/QWEN4.md`](docs/QWEN4.md)** for 8 GB–80 GB GPU configs.

---

### 3. Run `google/gemma-4-26B-A4B-it` (16 GB RTX 5060 Ti or 24 GB RTX 4090)

Serves `Gemma-4-26B-A4B-it` with `UINT3` L1 + `UINT3-WINA` (`0.35`) L2 Zero-Copy + In-VRAM Rank-16 Gate Sketch + Router-Tiered Tail Drop (`0.06`), `RHT32-INT4` KV compression, and bidirectional `DFlash` (`z-lab/gemma-4-26B-A4B-it-DFlash`) at **`65.4 tok/s` avg / `69.9 tok/s` peak GSM8K (5/5)** in **`9.82 GiB` VRAM**:

```bash
# Python CLI — RTX 5060 Ti 16 GB (use TMMU_TLB_SLOTS=64 on shared 16 GB cards, or omit on 24 GB+):
TMMU_L1_BITS=3 TMMU_TLB_SLOTS=64 TMMU_CPU_EMBED=1 TMMU_VISION_DEVICE=auto \
TMMU_LOSSLESS_BF16=core TMMU_L2_WINA_SKETCH_RANK=16 \
TMMU_TAIL_DROP_WEIGHT=0.06 TMMU_TAIL_DROP_MIN_K=4 \
TMMU_PREFIX_CACHE_RAM_MB=1024 TMMU_MAX_BATCH_SIZE=1 \
tmmu serve --model google/gemma-4-26B-A4B-it \
  --draft-mode dflash --dflash-model z-lab/gemma-4-26B-A4B-it-DFlash \
  --kv-cache-dtype int4 --l2-wina-bits 3 --l2-wina-ratio 0.35 --cold-drop-weight 0.0 \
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
  -e TMMU_LOSSLESS_BF16="core" \
  -e TMMU_L1_BITS="3" -e TMMU_TLB_SLOTS="64" -e TMMU_KV_CACHE_DTYPE="int4" \
  -e TMMU_CPU_EMBED="1" -e TMMU_VISION_DEVICE="auto" \
  -e TMMU_L2_WINA_BITS="3" -e TMMU_L2_WINA_RATIO="0.35" -e TMMU_L2_WINA_SKETCH_RANK="16" \
  -e TMMU_TAIL_DROP_WEIGHT="0.06" -e TMMU_TAIL_DROP_MIN_K="4" -e TMMU_COLD_DROP_WEIGHT="0.0" \
  -e TMMU_PREFIX_CACHE_RAM_MB="1024" -e TMMU_MAX_BATCH_SIZE="1" \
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

- **[`docs/QWEN4.md`](docs/QWEN4.md)** — `Qwen/Qwen4-35B-A3B` mixed-precision table, `v0.6.50` RTX 4090 benchmarks (`ZipServ-TC4` lossless BF16, stochastic `temp=0.7`, multi-agent batching, `55K` context), `VisionSidecar`, and 8 GB–80 GB GPU scaling.
- **[`docs/GEMMA4.md`](docs/GEMMA4.md)** — `google/gemma-4-26B-A4B-it` & `E4B-it` setup, **RTX 5060 Ti 16 GB (`sm_120`)** & **RTX 3060 12 GB** tuning (`ZipServ-TC4`, Rank-16 Gate Sketch, `TMMU_TAIL_DROP_WEIGHT`), bidirectional `DFlash` v1, and Kubernetes/Docker examples.
- **[`docs/NEMOCHONK.md`](docs/NEMOCHONK.md)** — `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5) native GDP + 2-matrix `dp4a` + `full_graph` CUDA Graph experiments, per-layer bit-depth sensitivity (`UINT3` vs `UINT2`), and RTX 4090 speed/quality trade-offs.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 3-tier virtual memory internals (`L1/L2/L3`, `ZipServ-TC4`, `WINA` + Rank-16 Sketch, `vAttention` VMM, `RHT32-INT4` KV, `RHT64` W3A8), research paper references, 80B/167B optimization tables, AWS/K8s scaling, and engine comparisons.
- **[`docs/index.html`](docs/index.html)** — Standalone visual architecture overview (also served live at `GET /about`).
- **[`benchmarks/README.md`](benchmarks/README.md)** — Historical Phase 1–H research scripts and archived RTX 4090 JSON telemetry.

## License

[MIT](LICENSE)
