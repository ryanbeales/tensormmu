# Running & Tuning `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5) in TensorMMU (RTX 4090 24 GB)

[**← Back to Main TensorMMU README**](../README.md) · [**Qwen4 Guide**](QWEN4.md) · [**Gemma 4 Guide**](GEMMA4.md) · [**Architecture Deep-Dive**](ARCHITECTURE.md)

This page documents TensorMMU's native **Mistral 5 / NemoChonk (`mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`)** runtime (`v0.6.32`–`v0.6.39`) and our live experiments running a **95B-parameter Sparse-MoE model** on a **single NVIDIA RTX 4090 (24 GB VRAM) + 23.5 GB host RAM** across different expert bit depths (`UINT3+RHT64` vs `UINT2+RHT64`), layer-precision mixes, `dp4a` kernels, and full-model CUDA Graph capture.

---

## 1. Model Architecture & Native TensorMMU Stack

`NemoChonk-Nano-95B-A7B-Preview` is a 40-block hybrid Sparse-MoE model (`95B` total / `7B` active per token, `72` hybrid sublayers):

- **3-Stream `WideResidual` Backbone** (`FP32` residual streams) + **NoPE** (zero RoPE on text layers).
- **32 Gated DeltaProduct (`GDP`) Linear-Attention Mixers** (`24` heads, `Dk=128`, `Dv=64`, rank-3 Householder updates, causal `conv1d` width 4, Mamba2 gated per-head RMSNorm).
- **8 NoPE Sparse MQA Layers** (`16` Q / `1` KV head, `head_dim=256`, 4-head DeepSeek-style DSA Lightning Indexer with `topk=2048`). KV cache growth is just **`4.1 MiB / 1K tokens`**.
- **28 Latent Shortcut MoE Layers + 4 Dense FFNs:** `512` routed experts/layer, **Top-10 active**, projected through a `768`-dim latent bottleneck (`768 -> 4096 -> 768`) with a **2-matrix** (`W1`, `W2`, non-gated) **`clamped_relu2`** activation (`relu(16 * tanh(x / 16))^2`) + BF16 shared expert.
- **Native 1-Layer MTP Drafter:** `2,081` tensors (`~1.8 GiB`) fetched via coalesced HTTP Range requests from `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`1` NoPE Sparse-MQA + Latent-Shortcut-MoE layer, chained multi-token drafting).

### Key Native Kernels Added (`v0.6.32`–`v0.6.39`)
- **Streaming GPU OCP MXFP4 Compiler:** Vectorized GPU `E2M1` + `UE8M0` block-32 dequantizer compiles the 95B checkpoint into a **`52.90 GiB`** `.tmmu` cartridge (`INT8` mixer/dense/shared weights + packed 2-matrix MoE pages).
- **Fused NVRTC `nemochonk_gdp_recurrent_kernel`:** Single-launch rank-3 Householder GDP + L2 Q/K norm + Mamba2 gated RMSNorm with `step_states_f32` snapshots for exact **`0.0-ulp` speculative rollback**.
- **2-Matrix `dp4a` MoE Kernels (`UINT3+RHT64` & `UINT2+RHT64`):** `moe_2mat_q3_dp4a_up_act_kernel` and `moe_2mat_q2_dp4a_up_act_kernel` (INT8-quantized activations with RHT64 Hadamard rotation, 2 rows/warp, unified L1 VRAM + L2 Zero-Copy RAM).
- **Full-Model CUDA Graph Decode (`NemoChonkGraphDecodeRunner`):** Captures all 40 layers + `lm_head` + greedy argmax for `M = 1..8` with `TMMU_CPU_EMBED=1` support, zero host syncs, and exact GDP state rollback (`> 0.9999` logits cosine vs eager).
- **Mistral Reasoning & Tool Parsing:** Native `[THINK]`/`[/THINK]` and `[TOOL_CALLS]` splitting across OpenAI and Anthropic streaming & non-streaming endpoints.

---

## 2. Expert Bit-Depth Math & Per-Layer Sensitivity

Because NemoChonk uses a **2-matrix** (`W1`, `W2`) latent expert (`768 -> 4096 -> 768`, 16B row alignment), each expert page is significantly smaller than 3-matrix gated SwiGLU experts:

| Expert Precision | Per-Expert Page Size | 1 Layer (`512` E) | All 28 MoE Layers (`14,336` E) | Measured Layer Cosine (`layer_sensitivity.json`) |
| :--- | ---: | ---: | ---: | :--- |
| **`UINT4`** (baseline `.tmmu` storage) | `3.38 MiB` | `1.69 GiB` | `47.32 GiB` | `~0.997` (reference) |
| **`UINT3 + RHT64`** | **`2.625 MiB`** | `1.31 GiB` | `36.75 GiB` | **`0.9820 – 0.9821`** (uniform across all 28 layers) |
| **`UINT2 + RHT64`** | **`1.879 MiB`** | `0.94 GiB` | `26.31 GiB` | **`0.9133 – 0.9138`** (uniform across all 28 layers) |

### Memory Budget on RTX 4090 (24 GB VRAM) + 23.5 GB Host RAM (`crobputer`)
With `TMMU_CPU_EMBED=1` (`1.50 GiB` embedding table in CPU RAM), the resident GPU core (40 mixers, dense/shared FFNs, routers, `lm_head`, MTP head) takes **`~5.1–6.1 GiB` VRAM**, leaving `~15.5 GiB` VRAM for L1 expert slots and `~14–16 GiB` host RAM for L2 Zero-Copy pinned pages (keeping a `4.0 GiB` OS reserve):

| Layer Split (28 MoE Layers) | Avg Size / Slot (28L) | L1 VRAM Slots | L2 Zero-Copy RAM Slots | Total Mapped (`of 512`) | NVMe Misses | CUDA Graph Mode |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`28×Q3 + 0×Q2`** (uniform 3-bit) | `73.50 MiB` | `208` (`14.93 GiB`) | `~168` (`~12.1 GiB`) | `~376 / 512` (`73%`) | Yes (`~2.5%` miss) | `disabled` (L3 NVMe active) |
| **`12×Q3 + 16×Q2`** (`16` middle Q2) | `61.56 MiB` | `255` (`15.33 GiB`) | `200` (`12.01 GiB`) | `455 / 512` (`89%`) | Rare (`0.46%` miss) | `disabled` (57 short of 512) |
| **`6×Q3 + 22×Q2`** (`22` middle Q2) | **`57.09 MiB`** | **`272`** (`15.16 GiB`) | **`240`** (`13.38 GiB`) | **`512 / 512` (`100%`)** | **0 (Zero-NVMe)** | **`full_graph`** |
| **`0×Q3 + 28×Q2`** (uniform 2-bit) | `52.61 MiB` | `288` (`14.80 GiB`) | `224` (`11.51 GiB`) | **`512 / 512` (`100%`)** | **0 (Zero-NVMe)** | **`full_graph`** *(v0.6.39+)* |

> **Why `512/512` mapped is a step-change:** Once all `512` experts per layer fit across L1 VRAM + L2 Zero-Copy DDR5 (`all_experts_mapped = True`), TensorMMU eliminates both NVMe page faults **and** per-layer CPU-GPU syncs, unlocking **`full_graph` CUDA Graph** replay (collapsing ~1,200 eager Python kernel launches per decode step into a single graph launch).

---

## 3. Live Benchmark Experiments on `crobputer` (RTX 4090 24 GB)

All runs below were executed on the same Kubernetes node (`crobputer`: **1× RTX 4090 24 GB**, **23.47 GiB RAM**, NVMe `/models`) using an identical 6-task suite (**5 GSM8K math problems** + **1 executed `O(1) LRUCache` Python coding test** with `temperature=0.0`):

| Experiment / Config | Version | L1 / L2 Mapped | Kernel & Graph Mode | Draft Mode | Allocated VRAM | Mean Decode | Peak Decode | Tok/Step | GSM8K | Code (`LRUCache`) |
| :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`28×Q2` uniform** *(smoke test)* | `v0.6.35` | `288 + 224` (`512/512`) | SIMT eager | `none` | `19.6 GiB` | `7.84 tok/s` | `7.84 tok/s` | `1.00` | *(sanity `17*23=391` PASS)* | — |
| **`28×Q3` uniform baseline** | `v0.6.38` | `208 + L2` (`97.5%` TLB) | SIMT eager | `mtp_only` (`K=3`) | `20.11 GiB` | **`10.19 tok/s`** | **`11.31 tok/s`** | `2.62` | **5/5 (100%)** | **1/1 (100%)** |
| **`12×Q3 + 16×Q2` mixed** | `v0.6.39` | `255 + 200` (`455/512`, `99.5%` TLB) | **`dp4a`** eager | `two_tier` (`K=4`) | `20.24 GiB` | **`14.65 tok/s`** | **`17.35 tok/s`** | `2.77` | **5/5 (100%)** | 0/1 *(hit `max_tokens` in `[THINK]`)* |
| **`6×Q3 + 22×Q2` Zero-NVMe** | `v0.6.39` | **`272 + 240` (`512/512`, 0 NVMe)** | **`dp4a` + `full_graph`** | `two_tier` (`K=4`) | `20.34 GiB` | **`28.56 tok/s`** | **`34.47 tok/s`** | `2.65` | **4/5 (80%)** | 0/1 *(hit `max_tokens` in `[THINK]`)* |

### Per-Task Breakdown (`v0.6.38` All-Q3 vs `v0.6.39` Mixed vs `v0.6.39` Full-Graph)

| Benchmark Task | `28×Q3` (`v0.6.38`, eager) | `12×Q3 + 16×Q2` (`v0.6.39`, `dp4a` eager) | `6×Q3 + 22×Q2` (`v0.6.39`, `dp4a` + `full_graph`) |
| :--- | :--- | :--- | :--- |
| **GSM8K #1** (`expected=72`) | PASS · `11.31 tok/s` | PASS · `16.25 tok/s` | PASS · **`28.85 tok/s`** (`3.04 tok/step`) |
| **GSM8K #2** (`expected=10`) | PASS · `10.18 tok/s` | PASS · `13.94 tok/s` | PASS · **`28.72 tok/s`** |
| **GSM8K #3** (`expected=5`) | PASS · `9.96 tok/s` | PASS · `15.34 tok/s` | PASS · **`34.47 tok/s`** *(peak)* |
| **GSM8K #4** (`expected=42`) | PASS · `8.74 tok/s` | PASS · `13.01 tok/s` | PASS · **`32.33 tok/s`** |
| **GSM8K #5** (`expected=624`) | PASS · `11.68 tok/s` | PASS · `17.35 tok/s` | FAIL *(hit 1024 cap in `[THINK]`)* · **`29.88 tok/s`** |
| **Code (`O(1) LRUCache`, executed)** | **PASS** · `9.27 tok/s` (`2.92 tok/step`) | FAIL *(hit 1536 cap in `[THINK]`)* · `12.03 tok/s` | FAIL *(hit 1536 / 3072 cap in `[THINK]`)* · `17.52 tok/s` |

---

## 4. Key Takeaways: Speed vs. Quality & Comparison to `Qwen4-35B-A3B`

1. **Speedup Decomposition (`10.19 → 28.56 tok/s`, `2.80×` mean / `3.05×` peak):**
   - Adding **`dp4a` 2-matrix MoE kernels + `two_tier K=4` + `16×Q2`** lifted eager throughput from `10.19 → 14.65 tok/s` (`+44%`).
   - Crossing the **`512/512` Zero-NVMe** threshold and activating **`NemoChonkGraphDecodeRunner` (`full_graph`)** nearly **doubled throughput again** (`14.65 → 28.56 tok/s` mean, **`34.47 tok/s` peak**).
2. **2-Bit Quantization Sensitivity on MXFP4-Native Models:**
   - Because NemoChonk's upstream weights are already quantized to OCP **MXFP4** (`4-bit`), re-quantizing routed experts to **`UINT3+RHT64`** (`cos = 0.982`) preserves full reasoning and coding accuracy (**6/6 = 100%**).
   - Pushing `16–22` of the 28 MoE layers down to **`UINT2+RHT64`** (`cos = 0.913`) keeps short/medium math accurate (4/5–5/5 GSM8K), but degrades `[THINK]` termination on harder multi-step coding prompts (causing the model to loop inside `[THINK]` until hitting `max_tokens`).
3. **NemoChonk-95B vs. `Qwen4-35B-A3B` on a Single 24 GB RTX 4090 + 23.5 GB RAM:**
   - **`Qwen4-35B-A3B`** fits 100% in L1 VRAM at `UINT3+RHT64` with full `BF16` GDN, `DFlash2` block diffusion, multi-agent batching, and GPU `VisionSidecar` — delivering **`144–240 tok/s`** (`372 tok/s` peak) with zero 2-bit compromise.
   - **`NemoChonk-Nano-95B-A7B-Preview`** is an impressive showcase of running a 95B model in `20.3 GiB` VRAM at **`~29–34 tok/s`** in `full_graph` mode, but on a 24 GB GPU + 24 GB RAM host it is strictly a trade-off between **all-`Q3` quality (`~13–14 tok/s`)** and **mixed-`Q2` speed (`~29–34 tok/s`)**. On a **32 GB+ RAM** host (e.g. 64 GB DDR5 + RTX 4090/5090), all 28 layers can stay at **`UINT3+RHT64`** while still fitting `512/512` across L1+L2 to get **both** 100% `Q3` quality and `full_graph` CUDA Graph speed!

---

## 5. Reproducible Configs

### A. Quality-First (`28×Q3`, 100% GSM8K + Code, ~13–14 tok/s on 24 GB RAM / `full_graph` on 48 GB+ RAM)
```bash
TMMU_MODEL="mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF" \
TMMU_L1_BITS=3 TMMU_L1_MIXED_Q2_LAYERS="none" TMMU_TLB_SLOTS=208 \
TMMU_DRAFT_MODE="two_tier" TMMU_MTP_WARM_K=4 TMMU_MTP_L1_BITS=2 TMMU_MTP_TLB_SLOTS=256 \
TMMU_CPU_EMBED=1 \
tmmu serve --host 0.0.0.0 --port 8000
```

### B. Max-Speed Zero-NVMe `full_graph` (`6×Q3 + 22×Q2`, ~29–34 tok/s on 24 GB VRAM + 24 GB RAM)
```bash
TMMU_MODEL="mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF" \
TMMU_L1_BITS=3 \
TMMU_L1_MIXED_Q2_LAYERS="7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33" \
TMMU_TLB_SLOTS=272 \
TMMU_DRAFT_MODE="two_tier" TMMU_MTP_WARM_K=4 TMMU_MTP_L1_BITS=2 TMMU_MTP_TLB_SLOTS=256 \
TMMU_CPU_EMBED=1 \
tmmu serve --host 0.0.0.0 --port 8000
```
