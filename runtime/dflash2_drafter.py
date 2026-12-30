"""CUDA-Graphed DFlash / DFlash2 Block-Diffusion Speculative Drafter for TensorMMU.

Implements the official `DFlashDraftModel` and `DFlash2DraftModel` (`z-lab/dflash`, `incoai/*-DFlash2`,
`RadixArk/*-Dflash2`) parallel block-diffusion speculative decoding architecture with zero FlashInfer/Triton
dependencies (Linux & Windows `sm_80+` NVRTC CUDA C++):

  1. **Target-Layer Context Caching (`O(1)` Per-Step Overhead):**
     Projects verified auxiliary target hidden states (`target_layer_ids`, e.g. `[19, 23, 27, 31, 35]` on
     `Qwen4-35B-A3B`) through `hidden_norm(fc(aux_hidden))` and pre-populates the 5-layer static sliding-window
     (`W = 2048`) KV cache. Because context KV projection is strictly token-wise, decoupling `commit_target_context`
     from `draft_block` makes every draft pass fixed-shape (`[1, block_size, hidden_size]`), enabling **1 single
     `torch.cuda.CUDAGraph` replay** regardless of how many tokens were accepted on the previous step (`1..8`).
  2. **Fused NVRTC `GroupedDynamicCausalConv` (`attention_conv` & `mlp_conv`):**
     Replaces 60+ Python slice/pad/addcmul launches across the 10 sublayer convolutions with single-launch
     register-accumulated NVRTC kernels (`~1.5 us/launch`).
  3. **Fused 2-Stage NVRTC Large-Vocab Top-K + `CandidateSelector` Path Walk:**
     Eliminates PyTorch's slow `torch.topk([7, 248320], 16)` bottleneck without requiring FlashInfer, finding
     exact global Top-K unary candidates and walking the low-rank bilinear transition lattice on GPU in `~0.05 ms`
     with zero intermediate CPU syncs.
  4. **Precision-First Default (`BF16` Backbone & `BF16` KV Cache, Optional `INT8` Backbone):**
     Runs weights and static KV cache in native `BF16` by default (`~750 MiB` VRAM on `Qwen4-35B-A3B-DFlash2`,
     or `~510 MiB` VRAM with `TMMU_DFLASH_CPU_CODEBOOK=1` Zero-Copy pinned RAM codebooks), with optional
     `TMMU_DFLASH_DTYPE=int8` backbone compression.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from runtime.cuda_graph_decode import static_kv_write_and_gqa_decode_cuda
from runtime.gpu_page_tlb import SharedQuantLUTPool
from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS
from runtime.qwen3_next_kernels import nvm_rmsnorm_bf16_cuda
from runtime.quant_linear_phase_c import PhaseCQuantLinear

# Known default DFlash2 companion checkpoints on Hugging Face Hub
DEFAULT_DFLASH2_COMPANIONS: Dict[str, str] = {
    "qwen/qwen4-35b-a3b": "incoai/Qwen4-35B-A3B-DFlash2",
    "qwen4-35b-a3b": "incoai/Qwen4-35B-A3B-DFlash2",
    "qwen/qwen3.8-27b": "z-lab/Qwen3.8-27B-DFlash2",
    "qwen3.8-27b": "z-lab/Qwen3.8-27B-DFlash2",
}


def resolve_default_dflash_repo(source_model: str, cartridge_dir: str = "") -> Optional[str]:
    """Resolves explicit `TMMU_DFLASH_MODEL`, local `<cartridge_dir>/dflash2`, or known companion HF repo."""
    env_spec = os.environ.get("TMMU_DFLASH_MODEL", "").strip()
    if env_spec:
        return env_spec
    if cartridge_dir:
        for sub in ("dflash2", "dflash"):
            cand = os.path.join(cartridge_dir, sub)
            if os.path.isfile(os.path.join(cand, "config.json")) and os.path.isfile(
                os.path.join(cand, "model.safetensors")
            ):
                return cand
    norm_src = str(source_model or "").strip().rstrip("/\\").lower()
    if norm_src in DEFAULT_DFLASH2_COMPANIONS:
        return DEFAULT_DFLASH2_COMPANIONS[norm_src]
    base = norm_src.split("/")[-1]
    for suf in (".tmmu", ".nvm", "-nvm-moe", "-tmmu"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return DEFAULT_DFLASH2_COMPANIONS.get(base)


def contract_target_layer_hidden(
    hidden_states: torch.Tensor,
    hc_count: int,
    target_hidden_size: int,
    hc_tap_mode: str = "post_next_hc_mix",
    next_hc_module: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Contracts a target layer output (`[B, T, D]` or 4-stream `[B, T, hc * D]`) to `[B, T, D]`."""
    if int(hidden_states.shape[-1]) == int(target_hidden_size):
        return hidden_states
    expected_wide = int(hc_count) * int(target_hidden_size)
    if int(hc_count) > 1 and int(hidden_states.shape[-1]) == expected_wide:
        if hc_tap_mode == "post_next_hc_mix" and next_hc_module is not None:
            out = next_hc_module(hidden_states)
            return out[0] if isinstance(out, tuple) else out
        # Optional `layer_output_mean` fallback: raw mean across HC streams in native dtype
        return hidden_states.unflatten(-1, (int(hc_count), int(target_hidden_size))).mean(dim=-2)
    raise ValueError(
        f"Unexpected target hidden shape {tuple(hidden_states.shape)} "
        f"(expected last dim {target_hidden_size} or {expected_wide})."
    )


_DFLASH2_CUDA_SRC = r"""
typedef unsigned short bf16_t;

__device__ __forceinline__ float bf16_to_f32(bf16_t u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    unsigned int x = __float_as_uint(f);
    if ((x & 0x7fffffffU) > 0x7f800000U) return (bf16_t)0x7fc0U;
    unsigned int lsb = (x >> 16) & 1U;
    x += 0x7fffU + lsb;
    return (bf16_t)(x >> 16);
}

// 1. Fused Grouped Dynamic Causal Convolution (`K_tap <= 8`, `B == 1`)
//    hidden:  [L, D] bf16
//    dynamic: [L, side_stride_or_K, G] bf16 (contiguous `[L, K, G]` slice or strided `[L, 2, K, G]`)
//    base:    [K, D] bf16 (contiguous slice `base_kernel[side]`)
//    out:     [L, D] bf16
//    Grid: `(D / 256, L, 1)`, Block: `256`
extern "C" __global__ void dflash2_grouped_conv_bf16_kernel(
    const bf16_t* __restrict__ hidden_bf16,
    const bf16_t* __restrict__ dyn_all_bf16, // [L, 2, K, G]
    const bf16_t* __restrict__ base_side_bf16, // [K, D]
    bf16_t* __restrict__ out_bf16,
    int L,
    int D,
    int K,
    int G,
    int group_size,
    int side // 0 for prepare, 1 for finish
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= D || t >= L) return;

    const int g = c / group_size;
    const int max_off = (K < (t + 1)) ? K : (t + 1);
    const long long dyn_t_base = ((long long)t * 2LL + (long long)side) * (long long)(K * G);

    float acc = 0.0f;
    for (int off = 0; off < max_off; ++off) {
        const float val = bf16_to_f32(__ldg(&hidden_bf16[(long long)(t - off) * D + c]));
        const float bk = bf16_to_f32(__ldg(&base_side_bf16[(long long)off * D + c]));
        const float dk = bf16_to_f32(__ldg(&dyn_all_bf16[dyn_t_base + (long long)off * G + g]));
        // Match PyTorch `output = output + kernel * values; output = addcmul(output, dynamic, values)` in FP32
        acc = fmaf(bk, val, acc);
        acc = fmaf(dk, val, acc);
    }
    out_bf16[(long long)t * D + c] = f32_to_bf16(acc);
}

// 2A. Stage 1 Block-Parallel Exact Top-K over Large Vocabulary (`2048` cols per CTA, `top_k <= 32`)
//     Grid: `(num_chunks, N_pos, 1)`, Block: `256`
extern "C" __global__ void dflash2_vocab_topk_stage1_bf16_kernel(
    const bf16_t* __restrict__ logits_bf16,      // [N_pos, V_stride]
    float* __restrict__ part_vals,               // [N_pos, num_chunks, top_k]
    int* __restrict__ part_ids,                  // [N_pos, num_chunks, top_k]
    const unsigned int* __restrict__ step0_bm,   // [n_words] or nullptr (when has_bm_ptr == nullptr or *has_bm_ptr == 0)
    const int* __restrict__ has_bm_ptr,          // [1] int32 flag or nullptr
    int n_bm_words,
    int V_stride,
    int V_valid,
    int num_chunks,
    int top_k,
    float out_mult,
    float softcap // <= 0.0f disables softcapping
) {
    __shared__ float s_val[2048];
    __shared__ float s_wval[8];
    __shared__ int s_widx[8];

    const int chunk = blockIdx.x;
    const int pos = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int v_base = chunk * 2048;
    const long long row_off = (long long)pos * (long long)V_stride;
    const bool apply_bm = (pos == 0) && (step0_bm != nullptr) && (has_bm_ptr != nullptr) && ((*has_bm_ptr) != 0);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int loc = tid + (i << 8);
        const int v_idx = v_base + loc;
        float v = -1e30f;
        if (v_idx < V_valid) {
            bool allowed = true;
            if (apply_bm) {
                const int w = v_idx >> 5;
                allowed = (w < n_bm_words) && (((__ldg(&step0_bm[w]) >> (v_idx & 31)) & 1U) != 0U);
            }
            if (allowed) {
                v = bf16_to_f32(__ldg(&logits_bf16[row_off + v_idx])) * out_mult;
                if (softcap > 0.0f) {
                    v = tanhf(v / softcap) * softcap;
                }
            }
        }
        s_val[loc] = v;
    }
    __syncthreads();

    const long long out_base = ((long long)pos * (long long)num_chunks + (long long)chunk) * (long long)top_k;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_l = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int loc = tid + (i << 8);
            const float v = s_val[loc];
            if (v > best_v || (v == best_v && best_l < 0)) {
                best_v = v;
                best_l = loc;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, best_v, mask);
            const int ol = __shfl_xor_sync(0xffffffffU, best_l, mask);
            if (ov > best_v || (ov == best_v && ol >= 0 && (best_l < 0 || ol < best_l))) {
                best_v = ov;
                best_l = ol;
            }
        }
        if (lane == 0) {
            s_wval[warp] = best_v;
            s_widx[warp] = best_l;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int gl = 0x7fffffff;
            for (int w = 0; w < 8; ++w) {
                const float wv = s_wval[w];
                const int wl = s_widx[w];
                if (wl >= 0 && (wv > gv || (wv == gv && wl < gl))) {
                    gv = wv;
                    gl = wl;
                }
            }
            if (gl >= 2048) gl = 0;
            part_vals[out_base + k] = gv;
            part_ids[out_base + k] = (v_base + gl < V_valid) ? (v_base + gl) : 0;
            s_val[gl] = -1e31f;
        }
        __syncthreads();
    }
}

// 2B. Stage 2 Global Top-K Merge + Low-Rank `CandidateSelector` Path Walk + Repo-Symbol `PLD` Logit Fusion (`Grid: (1,1,1)`, `Block: 256`)
extern "C" __global__ void dflash2_merge_and_select_kernel(
    float* __restrict__ part_vals,               // [N_pos, total_cands] (mutated in-place during merge)
    const int* __restrict__ part_ids,            // [N_pos, total_cands]
    const bf16_t* __restrict__ h_sel_bf16,       // [N_pos, rank] or nullptr (when has_selector == 0)
    const bf16_t* __restrict__ pred_cb_bf16,     // [vocab_size, rank] (GPU or Zero-Copy dev ptr) or nullptr
    const bf16_t* __restrict__ succ_cb_bf16,     // [vocab_size, rank] (GPU or Zero-Copy dev ptr) or nullptr
    const long long* __restrict__ anchor_id_ptr, // [1] int64
    long long* __restrict__ out_draft_ids,       // [N_pos] or [2 * N_pos] int64 (when write_conf != 0)
    const bf16_t* __restrict__ logits_bf16,      // [N_pos, V_stride] for out-of-topK PLD symbol injection
    const int* __restrict__ step0_bm,            // [n_bm_words] or nullptr
    const int* __restrict__ has_bm_ptr,          // [1] or nullptr
    const long long* __restrict__ pld_ctrl_ptr,  // [2 + N_pos]: [pld_len, pld_bonus_milli, hint_0..hint_{N_pos-1}] or nullptr
    int N_pos,
    int total_cands,
    int top_k,
    int rank,
    int vocab_size,
    int has_selector,
    int n_bm_words,
    int V_stride,
    float out_mult,
    float softcap,
    int write_conf
) {
    __shared__ float s_wval[8];
    __shared__ int s_widx[8];
    __shared__ float s_uval[32];
    __shared__ int s_uid[32];
    __shared__ float s_sc[32];
    __shared__ long long s_pred_id;
    __shared__ int s_pld_len;
    __shared__ int s_pld_alive;
    __shared__ float s_pld_bonus;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) {
        long long a_id = *anchor_id_ptr;
        if (a_id < 0 || a_id >= (long long)vocab_size) a_id = 0;
        s_pred_id = a_id;
        int plen = (pld_ctrl_ptr != nullptr) ? (int)pld_ctrl_ptr[0] : 0;
        float pbon = (pld_ctrl_ptr != nullptr) ? ((float)pld_ctrl_ptr[1] * 0.001f) : 0.0f;
        if (plen < 0) plen = 0;
        if (plen > N_pos) plen = N_pos;
        s_pld_len = plen;
        s_pld_bonus = pbon;
        s_pld_alive = (plen > 0 && pbon > 0.0f) ? 1 : 0;
    }
    __syncthreads();

    for (int pos = 0; pos < N_pos; ++pos) {
        float* row_vals = part_vals + (long long)pos * (long long)total_cands;
        const int* row_ids = part_ids + (long long)pos * (long long)total_cands;
        const int eff_k = has_selector ? top_k : 1;

        for (int k = 0; k < eff_k; ++k) {
            float best_v = -1e30f;
            int best_i = -1;
            int best_tok = 0x7fffffff;
            for (int i = tid; i < total_cands; i += 256) {
                const float v = row_vals[i];
                const int tok = row_ids[i];
                if (v > best_v || (v == best_v && tok < best_tok)) {
                    best_v = v;
                    best_i = i;
                    best_tok = tok;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffU, best_v, mask);
                const int oi = __shfl_xor_sync(0xffffffffU, best_i, mask);
                const int ot = __shfl_xor_sync(0xffffffffU, best_tok, mask);
                if (ov > best_v || (ov == best_v && ot < best_tok)) {
                    best_v = ov;
                    best_i = oi;
                    best_tok = ot;
                }
            }
            if (lane == 0) {
                s_wval[warp] = best_v;
                s_widx[warp] = best_i;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = -1e30f;
                int gi = 0;
                int gtok = 0x7fffffff;
                for (int w = 0; w < 8; ++w) {
                    const float wv = s_wval[w];
                    const int wi = s_widx[w];
                    const int wtok = (wi >= 0) ? row_ids[wi] : 0x7fffffff;
                    if (wv > gv || (wv == gv && wtok < gtok)) {
                        gv = wv;
                        gi = wi;
                        gtok = wtok;
                    }
                }
                s_uval[k] = gv;
                s_uid[k] = (gtok < vocab_size && gtok >= 0) ? gtok : 0;
                if (gi >= 0 && gi < total_cands) {
                    row_vals[gi] = -1e31f;
                }
            }
            __syncthreads();
        }

        if (s_pld_alive && pos < s_pld_len) {
            if (tid == 0) {
                const int hint_id = (int)pld_ctrl_ptr[2 + pos];
                bool hint_ok = (hint_id >= 0 && hint_id < vocab_size);
                if (hint_ok && pos == 0 && step0_bm != nullptr && (has_bm_ptr == nullptr || (*has_bm_ptr) != 0)) {
                    const int w = hint_id >> 5;
                    hint_ok = (w < n_bm_words) && (((__ldg(&step0_bm[w]) >> (hint_id & 31)) & 1U) != 0U);
                }
                if (hint_ok) {
                    int found_k = -1;
                    for (int k = 0; k < eff_k; ++k) {
                        if (s_uid[k] == hint_id) {
                            found_k = k;
                            break;
                        }
                    }
                    if (found_k >= 0) {
                        s_uval[found_k] += s_pld_bonus;
                        if (!has_selector && s_uval[found_k] > s_uval[0]) {
                            s_uval[0] = s_uval[found_k];
                            s_uid[0] = hint_id;
                        }
                    } else if (logits_bf16 != nullptr) {
                        float hv = bf16_to_f32(__ldg(&logits_bf16[(long long)pos * (long long)V_stride + hint_id])) * out_mult;
                        if (softcap > 0.0f) {
                            hv = tanhf(hv / softcap) * softcap;
                        }
                        const float boosted = hv + s_pld_bonus;
                        if (has_selector && eff_k > 1) {
                            s_uid[eff_k - 1] = hint_id;
                            s_uval[eff_k - 1] = boosted;
                        } else if (boosted > s_uval[0]) {
                            s_uid[0] = hint_id;
                            s_uval[0] = boosted;
                        }
                    }
                } else {
                    s_pld_alive = 0;
                }
            }
            __syncthreads();
        }

        if (!has_selector) {
            if (tid == 0) {
                const int chosen0 = s_uid[0];
                out_draft_ids[pos] = (long long)chosen0;
                if (write_conf) {
                    out_draft_ids[N_pos + pos] = 1000LL;
                }
                if (s_pld_alive && (pos >= s_pld_len || chosen0 != (int)pld_ctrl_ptr[2 + pos])) {
                    s_pld_alive = 0;
                }
            }
            __syncthreads();
            continue;
        }

        // Compute `score[k] = unary[k] + <pred_cb[pred] * h_sel[pos], succ_cb[cand[k]]>` across `top_k` candidates
        const long long pred_off = s_pred_id * (long long)rank;
        const long long h_off = (long long)pos * (long long)rank;

        float best_score = -1e30f;
        int best_cand = s_uid[0];

        for (int k = 0; k < top_k; ++k) {
            const int cid = s_uid[k];
            const long long succ_off = (long long)cid * (long long)rank;
            float dot = 0.0f;
            for (int r = tid; r < rank; r += 256) {
                const float pv = bf16_to_f32(__ldg(&pred_cb_bf16[pred_off + r]));
                const float hv = bf16_to_f32(__ldg(&h_sel_bf16[h_off + r]));
                const float sv = bf16_to_f32(__ldg(&succ_cb_bf16[succ_off + r]));
                dot = fmaf(pv * hv, sv, dot);
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                dot += __shfl_xor_sync(0xffffffffU, dot, mask);
            }
            if (lane == 0) {
                s_wval[warp] = dot;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += s_wval[w];
                const float sc = s_uval[k] + tot;
                s_sc[k] = sc;
                if (sc > best_score) {
                    best_score = sc;
                    best_cand = cid;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const bool pld_hit = (s_pld_alive && pos < s_pld_len && best_cand == (int)pld_ctrl_ptr[2 + pos]);
            if (write_conf) {
                int conf_milli = 1000;
                if (!pld_hit && top_k > 1) {
                    float denom = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        denom += expf(s_sc[k] - best_score);
                    }
                    conf_milli = (int)(1000.0f / fmaxf(denom, 1.0f) + 0.5f);
                    if (conf_milli < 1) conf_milli = 1;
                    else if (conf_milli > 1000) conf_milli = 1000;
                }
                out_draft_ids[N_pos + pos] = (long long)conf_milli;
            }
            s_pred_id = (long long)best_cand;
            out_draft_ids[pos] = (long long)best_cand;
            if (s_pld_alive && !pld_hit) {
                s_pld_alive = 0;
            }
        }
        __syncthreads();
    }
}

// 3. Fused Static KV Commit for Verified Target Context (`1 <= T_ctx <= 8`)
//    Grid: `(H_kv * T_ctx, 1, 1)`, Block: `128`
extern "C" __global__ void dflash2_kv_commit_bf16_kernel(
    const bf16_t* __restrict__ k_new,       // [1, H_kv, T_ctx, D_h] contiguous
    const bf16_t* __restrict__ v_new,       // [1, H_kv, T_ctx, D_h] contiguous
    bf16_t* __restrict__ k_buf,             // [1, H_kv, max_seq, D_h] contiguous
    bf16_t* __restrict__ v_buf,             // [1, H_kv, max_seq, D_h] contiguous
    const long long* __restrict__ pos0_ptr, // [1] GPU int64
    int H_kv,
    int T_ctx,
    int D_h,
    int max_seq
) {
    const int vec_idx = blockIdx.x;
    if (vec_idx >= H_kv * T_ctx) return;
    const int t = vec_idx % T_ctx;
    const int kh = vec_idx / T_ctx;
    const int dst_pos = (int)(*pos0_ptr) + t;
    if (dst_pos < 0 || dst_pos >= max_seq) return;
    const long long src_base = (long long)vec_idx * (long long)D_h;
    const long long dst_base = ((long long)kh * (long long)max_seq + (long long)dst_pos) * (long long)D_h;
    for (int d = threadIdx.x; d < D_h; d += blockDim.x) {
        k_buf[dst_base + d] = k_new[src_base + d];
        v_buf[dst_base + d] = v_new[src_base + d];
    }
}
"""

_DFLASH2_KERNELS: Dict[int, Dict[str, Any]] = {}


def _get_dflash2_kernels(device: torch.device) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _DFLASH2_KERNELS.get(dev_idx)
    if cached is not None:
        return cached
    from torch.cuda._utils import _cuda_load_module
    from runtime.nvrtc_utils import compile_nvrtc_binary

    names = [
        "dflash2_grouped_conv_bf16_kernel",
        "dflash2_vocab_topk_stage1_bf16_kernel",
        "dflash2_merge_and_select_kernel",
        "dflash2_kv_commit_bf16_kernel",
    ]
    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(dev_idx, _DFLASH2_CUDA_SRC, b"dflash2_kernels.cu", use_fast_math=False)
        kd = _cuda_load_module(mod_bin, names)
        kd["libcuda"] = libcuda
    _DFLASH2_KERNELS[dev_idx] = kd
    return kd


def _rotate_half_neox(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_neox_rope(
    x: torch.Tensor,  # [B, H, L, head_dim]
    cos: torch.Tensor,  # [B, L, rot_dim]
    sin: torch.Tensor,  # [B, L, rot_dim]
) -> torch.Tensor:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    rot_dim = int(cos.shape[-1])
    if rot_dim < int(x.shape[-1]):
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        return torch.cat(((x_rot * cos_u) + (_rotate_half_neox(x_rot) * sin_u), x_pass), dim=-1)
    return (x * cos_u) + (_rotate_half_neox(x) * sin_u)


class _DFlash2GroupedDynamicConv(nn.Module):
    """Exact 2-tap grouped dynamic causal convolution (`prepare` before sublayer, `finish` after sublayer)."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size
        self.base_kernel = nn.Parameter(
            torch.zeros((2, self.kernel_size, self.hidden_size), device=device, dtype=dtype),
            requires_grad=False,
        )
        self.kernel_projection = nn.Linear(
            self.hidden_size, 2 * self.kernel_size * self.num_groups, bias=False, device=device, dtype=dtype
        )

    def _launch_conv(self, x: torch.Tensor, dyn_all: torch.Tensor, side: int) -> torch.Tensor:
        # Fast NVRTC path for `B == 1`, `D % 256 == 0`, `BF16`
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and int(x.shape[0]) == 1
            and (self.hidden_size & 255) == 0
        ):
            L = int(x.shape[1])
            x_c = x if x.is_contiguous() else x.contiguous()
            dyn_c = dyn_all if dyn_all.is_contiguous() else dyn_all.contiguous()
            base_s = self.base_kernel[side].contiguous()
            out = torch.empty_like(x_c)
            kd = _get_dflash2_kernels(x.device)
            libcuda = kd["libcuda"]
            sh = torch.cuda.current_stream(x.device)._as_parameter_
            p_x = ctypes.c_void_p(x_c.data_ptr())
            p_d = ctypes.c_void_p(dyn_c.data_ptr())
            p_b = ctypes.c_void_p(base_s.data_ptr())
            p_o = ctypes.c_void_p(out.data_ptr())
            c_L = ctypes.c_int(L)
            c_D = ctypes.c_int(self.hidden_size)
            c_K = ctypes.c_int(self.kernel_size)
            c_G = ctypes.c_int(self.num_groups)
            c_gs = ctypes.c_int(self.group_size)
            c_side = ctypes.c_int(int(side))
            args = (ctypes.c_void_p * 10)(
                ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_d), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_b), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_L), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_K), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_G), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_gs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_side), ctypes.c_void_p),
            )
            res = libcuda.cuLaunchKernel(
                kd["dflash2_grouped_conv_bf16_kernel"].func,
                self.hidden_size // 256,
                L,
                1,
                256,
                1,
                1,
                0,
                sh,
                args,
                None,
            )
            if res != 0:
                raise RuntimeError(f"dflash2_grouped_conv_bf16_kernel failed with CUDA error {res}")
            return out

        # Reference PyTorch fallback (CPU / arbitrary shapes)
        B, L, D = x.shape
        blocks = x.view(B, L, self.num_groups, self.group_size)
        dyn_s = dyn_all[:, :, side, :, :].view(B, L, self.kernel_size, self.num_groups, 1)
        base_s = self.base_kernel[side]
        output = torch.zeros_like(blocks)
        for off in range(min(self.kernel_size, L)):
            vals = blocks if off == 0 else F.pad(blocks[:, :-off], (0, 0, 0, 0, off, 0))
            kern = base_s[off].view(1, 1, self.num_groups, self.group_size).to(x.dtype)
            output = output + kern * vals
            output = torch.addcmul(output, dyn_s[:, :, off], vals)
        return output.view(B, L, D)

    def prepare(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = hidden.shape
        dyn_all = self.kernel_projection(hidden).view(B, L, 2, self.kernel_size, self.num_groups)
        return self._launch_conv(hidden, dyn_all, side=0), dyn_all

    def finish(self, hidden: torch.Tensor, dyn_all: torch.Tensor) -> torch.Tensor:
        return self._launch_conv(hidden, dyn_all, side=1)


class _DFlash2Layer(nn.Module):
    """Single GQA + SwiGLU (+ optional `GroupedDynamicCausalConv`) decoder layer for `DFlash` / `DFlash2`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        use_gemma_norm: bool,
        attention_bias: bool,
        is_causal: bool,
        sliding_window: Optional[int],
        conv_kernel_size: Optional[int],
        conv_group_size: Optional[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.w_offset = 1.0 if use_gemma_norm else 0.0
        self.scaling = float(self.head_dim ** -0.5)
        self.is_causal = bool(is_causal)
        self.sliding_window = int(sliding_window) if sliding_window is not None else 0

        init_val = 0.0 if use_gemma_norm else 1.0
        self.in_norm_w = nn.Parameter(torch.full((self.hidden_size,), init_val, device=device, dtype=dtype), requires_grad=False)
        self.post_norm_w = nn.Parameter(torch.full((self.hidden_size,), init_val, device=device, dtype=dtype), requires_grad=False)
        self.q_norm_w = nn.Parameter(torch.full((self.head_dim,), init_val, device=device, dtype=dtype), requires_grad=False)
        self.k_norm_w = nn.Parameter(torch.full((self.head_dim,), init_val, device=device, dtype=dtype), requires_grad=False)

        self.q_proj: nn.Module = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=attention_bias, device=device, dtype=dtype)
        self.k_proj: nn.Module = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=attention_bias, device=device, dtype=dtype)
        self.v_proj: nn.Module = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=attention_bias, device=device, dtype=dtype)
        self.o_proj: nn.Module = nn.Linear(self.num_q_heads * self.head_dim, self.hidden_size, bias=attention_bias, device=device, dtype=dtype)

        self.gate_proj: nn.Module = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj: nn.Module = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj: nn.Module = nn.Linear(self.intermediate_size, self.hidden_size, bias=False, device=device, dtype=dtype)

        # Optional zero-extra-VRAM fused BF16 projections (`qkv`, `kv`, & `gate_up`) populated after weight load
        self._fused_qkv_w: Optional[torch.Tensor] = None
        self._fused_kv_w: Optional[torch.Tensor] = None
        self._fused_gate_up_w: Optional[torch.Tensor] = None

        if conv_kernel_size and conv_group_size:
            self.attention_conv: Optional[_DFlash2GroupedDynamicConv] = _DFlash2GroupedDynamicConv(
                self.hidden_size, int(conv_kernel_size), int(conv_group_size), device=device, dtype=dtype
            )
            self.mlp_conv: Optional[_DFlash2GroupedDynamicConv] = _DFlash2GroupedDynamicConv(
                self.hidden_size, int(conv_kernel_size), int(conv_group_size), device=device, dtype=dtype
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def finalize_weights(self, quant_mode: str = "bf16", lut_pool: Optional[SharedQuantLUTPool] = None) -> None:
        dev_str = str(self.in_norm_w.device)
        dt = self.in_norm_w.dtype
        if quant_mode in ("int8", "fp8"):
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                lin = getattr(self, attr)
                if isinstance(lin, nn.Linear):
                    ql = PhaseCQuantLinear.from_linear(
                        lin, quant_mode=quant_mode, target_device=dev_str, scale_dtype=dt, lut_pool=lut_pool
                    )
                    setattr(self, attr, ql)
            return

        # Native BF16 precision mode: fuse `[q; k; v]` and `[gate; up]` into contiguous BF16 slabs (`0 B` extra VRAM!)
        if (
            isinstance(self.q_proj, nn.Linear)
            and isinstance(self.k_proj, nn.Linear)
            and isinstance(self.v_proj, nn.Linear)
            and self.q_proj.bias is None
            and self.k_proj.bias is None
            and self.v_proj.bias is None
        ):
            dq = int(self.q_proj.out_features)
            dk = int(self.k_proj.out_features)
            fused_qkv = torch.cat([self.q_proj.weight.data, self.k_proj.weight.data, self.v_proj.weight.data], dim=0).contiguous()
            self.q_proj.weight = nn.Parameter(fused_qkv[:dq], requires_grad=False)
            self.k_proj.weight = nn.Parameter(fused_qkv[dq : dq + dk], requires_grad=False)
            self.v_proj.weight = nn.Parameter(fused_qkv[dq + dk :], requires_grad=False)
            self._fused_qkv_w = fused_qkv
            self._fused_kv_w = fused_qkv[dq:]

        if isinstance(self.gate_proj, nn.Linear) and isinstance(self.up_proj, nn.Linear):
            di = int(self.gate_proj.out_features)
            fused_gu = torch.cat([self.gate_proj.weight.data, self.up_proj.weight.data], dim=0).contiguous()
            self.gate_proj.weight = nn.Parameter(fused_gu[:di], requires_grad=False)
            self.up_proj.weight = nn.Parameter(fused_gu[di:], requires_grad=False)
            self._fused_gate_up_w = fused_gu

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
            return nvm_rmsnorm_bf16_cuda(x, w, eps=self.rms_norm_eps, w_offset=self.w_offset, use_rsqrt=True)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        scale = (self.w_offset + w.float()) if self.w_offset != 0.0 else w.float()
        return (xf * scale).to(x.dtype)

    def project_context_kv(
        self,
        th_proj: torch.Tensor,  # [1, T_ctx, D]
        cos_ctx: torch.Tensor,  # [1, T_ctx, rot_dim]
        sin_ctx: torch.Tensor,  # [1, T_ctx, rot_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = th_proj.shape
        dk = self.num_kv_heads * self.head_dim
        if self._fused_kv_w is not None:
            kv_raw = F.linear(th_proj, self._fused_kv_w)
            k_raw, v_raw = torch.split(kv_raw, (dk, dk), dim=-1)
        else:
            k_raw = self.k_proj(th_proj)
            v_raw = self.v_proj(th_proj)
        k_ctx = k_raw.view(B, T, self.num_kv_heads, self.head_dim)
        v_ctx = v_raw.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        k_ctx = self._rmsnorm(k_ctx, self.k_norm_w).transpose(1, 2)
        k_ctx = _apply_neox_rope(k_ctx, cos_ctx, sin_ctx).contiguous()
        return k_ctx, v_ctx

    def forward_block(
        self,
        hidden_states: torch.Tensor,  # [1, M_blk, D]
        cos_blk: torch.Tensor,  # [1, M_blk, rot_dim]
        sin_blk: torch.Tensor,  # [1, M_blk, rot_dim]
        k_buf: torch.Tensor,  # [1, H_kv, max_seq, head_dim]
        v_buf: torch.Tensor,  # [1, H_kv, max_seq, head_dim]
        past_len_gpu_i32: torch.Tensor,  # [1] int32
    ) -> torch.Tensor:
        residual = hidden_states
        h = self._rmsnorm(hidden_states, self.in_norm_w)
        attn_dyn: Optional[torch.Tensor] = None
        if self.attention_conv is not None:
            h, attn_dyn = self.attention_conv.prepare(h)

        B, M, _ = h.shape
        dq = self.num_q_heads * self.head_dim
        dk = self.num_kv_heads * self.head_dim
        if self._fused_qkv_w is not None:
            qkv = F.linear(h, self._fused_qkv_w)
            q_raw, k_raw, v_raw = torch.split(qkv, (dq, dk, dk), dim=-1)
        else:
            q_raw = self.q_proj(h)
            k_raw = self.k_proj(h)
            v_raw = self.v_proj(h)

        q = self._rmsnorm(q_raw.view(B, M, self.num_q_heads, self.head_dim), self.q_norm_w).transpose(1, 2)
        k_noise = self._rmsnorm(k_raw.view(B, M, self.num_kv_heads, self.head_dim), self.k_norm_w).transpose(1, 2)
        v_noise = v_raw.view(B, M, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_neox_rope(q, cos_blk, sin_blk).contiguous()
        k_noise = _apply_neox_rope(k_noise, cos_blk, sin_blk).contiguous()
        v_noise = v_noise.contiguous()

        if h.is_cuda and h.dtype == torch.bfloat16 and M <= MAX_FUSED_DECODE_TOKENS:
            attn_out = static_kv_write_and_gqa_decode_cuda(
                query_states=q,
                key_states=k_noise,
                value_states=v_noise,
                k_buf=k_buf,
                v_buf=v_buf,
                past_len_gpu_i32=past_len_gpu_i32,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                is_causal=self.is_causal,
            ).reshape(B, M, dq)
        else:
            # Eager fallback (CPU or bidirectional DFlash v1 `is_causal == False`)
            plen = int(past_len_gpu_i32.item())
            k_buf[:, :, plen : plen + M, :].copy_(k_noise)
            v_buf[:, :, plen : plen + M, :].copy_(v_noise)
            end_k = plen + M
            start_k = max(0, end_k - self.sliding_window - M) if self.sliding_window > 0 else 0
            k_vis = k_buf[:, :, start_k:end_k, :]
            v_vis = v_buf[:, :, start_k:end_k, :]
            n_rep = self.num_q_heads // self.num_kv_heads
            if n_rep > 1:
                k_vis = k_vis[:, :, None, :, :].expand(B, self.num_kv_heads, n_rep, end_k - start_k, self.head_dim).reshape(B, self.num_q_heads, end_k - start_k, self.head_dim)
                v_vis = v_vis[:, :, None, :, :].expand(B, self.num_kv_heads, n_rep, end_k - start_k, self.head_dim).reshape(B, self.num_q_heads, end_k - start_k, self.head_dim)
            q_pos = torch.arange(plen, plen + M, device=h.device)[:, None]
            k_pos = torch.arange(start_k, end_k, device=h.device)[None, :]
            vis = torch.ones((M, end_k - start_k), dtype=torch.bool, device=h.device)
            if self.is_causal:
                vis &= k_pos <= q_pos
            if self.sliding_window > 0:
                vis &= (q_pos - k_pos) < self.sliding_window
                if not self.is_causal:
                    vis &= (k_pos - q_pos) < self.sliding_window
            attn_out = F.scaled_dot_product_attention(q, k_vis, v_vis, attn_mask=vis[None, None], scale=self.scaling)
            attn_out = attn_out.transpose(1, 2).reshape(B, M, dq)

        h = self.o_proj(attn_out)
        if self.attention_conv is not None and attn_dyn is not None:
            h = self.attention_conv.finish(h, attn_dyn)
        residual = residual + h

        h = self._rmsnorm(residual, self.post_norm_w)
        mlp_dyn: Optional[torch.Tensor] = None
        if self.mlp_conv is not None:
            h, mlp_dyn = self.mlp_conv.prepare(h)

        if self._fused_gate_up_w is not None:
            gu = F.linear(h, self._fused_gate_up_w)
            g_part, u_part = torch.split(gu, (self.intermediate_size, self.intermediate_size), dim=-1)
            mlp_out = self.down_proj(F.silu(g_part) * u_part)
        else:
            mlp_out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

        if self.mlp_conv is not None and mlp_dyn is not None:
            mlp_out = self.mlp_conv.finish(mlp_out, mlp_dyn)
        return residual + mlp_out


class DFlash2DraftModule(nn.Module):
    """CUDA-Graphed DFlash / DFlash2 parallel block-diffusion speculative drafter."""

    def __init__(
        self,
        raw_config: Dict[str, Any],
        main_model: nn.Module,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        source_id: str = "",
    ) -> None:
        super().__init__()
        self.raw_config = dict(raw_config)
        self.source_id = str(source_id)
        self.device = torch.device(device)
        self.dtype = dtype

        df_cfg = raw_config.get("dflash_config") or {}

        def _val(key: str, default: Any = None) -> Any:
            return df_cfg.get(key, raw_config.get(key, default))

        self.hidden_size = int(raw_config.get("hidden_size", 2048))
        self.intermediate_size = int(raw_config.get("intermediate_size", 6144))
        self.num_layers = int(raw_config.get("num_hidden_layers", 5))
        self.num_q_heads = int(raw_config.get("num_attention_heads", 16))
        self.num_kv_heads = int(raw_config.get("num_key_value_heads", 2))
        self.head_dim = int(raw_config.get("head_dim") or (self.hidden_size // self.num_q_heads))
        self.vocab_size = int(raw_config.get("draft_vocab_size") or raw_config.get("vocab_size", 248320))
        self.rms_norm_eps = float(raw_config.get("rms_norm_eps", 1e-6))
        self.use_gemma_norm = bool(raw_config.get("use_gemma_norm", False))
        self.w_offset = 1.0 if self.use_gemma_norm else 0.0
        self.attention_bias = bool(raw_config.get("attention_bias", False))

        env_bs = os.environ.get("TMMU_DFLASH_BLOCK_SIZE", "").strip()
        raw_bs = int(env_bs) if env_bs else int(_val("block_size", 8))
        self.block_size = max(2, min(MAX_FUSED_DECODE_TOKENS, raw_bs))
        self.max_draft_tokens = self.block_size - 1
        self.mask_token_id = int(_val("mask_token_id", 0))
        self.input_embedding_scale = float(_val("input_embedding_scale", 1.0) or 1.0)
        self.output_multiplier = float(_val("output_multiplier", 1.0) or 1.0)
        softcap_raw = _val("final_logit_softcapping", None)
        self.final_logit_softcap = float(softcap_raw) if (softcap_raw is not None and float(softcap_raw) > 0.0) else 0.0

        t_layers = _val("target_layer_ids", None)
        if not t_layers:
            raise ValueError("DFlash2 config missing `target_layer_ids`.")
        self.target_layer_ids: List[int] = [int(x) for x in t_layers]
        self.hc_tap_mode = str(
            os.environ.get("TMMU_DFLASH_HC_TAP", "").strip()
            or _val("hidden_source", None)
            or "post_next_hc_mix"
        )

        self.conv_kernel_size = _val("conv_kernel_size", None)
        self.conv_group_size = _val("conv_group_size", None)
        self.selector_rank = int(_val("selector_rank", 0) or 0)
        self.selector_top_k = int(_val("selector_top_k", 0) or 0)
        self.has_selector = self.selector_rank > 0 and self.selector_top_k > 0

        rope_params = raw_config.get("rope_parameters") or raw_config.get("rope_scaling") or {}
        self.rope_theta = float(rope_params.get("rope_theta", raw_config.get("rope_theta", 10000000.0)))
        self.partial_rotary_factor = float(
            rope_params.get("partial_rotary_factor", raw_config.get("partial_rotary_factor", 1.0))
        )
        self.rot_dim = int(self.head_dim * self.partial_rotary_factor)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32, device=self.device) / float(self.rot_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        layer_types = raw_config.get("layer_types") or ["sliding_attention"] * self.num_layers
        raw_is_causal = raw_config.get("is_causal", None)
        raw_sw = raw_config.get("sliding_window", 2048)
        use_sw = bool(raw_config.get("use_sliding_window", raw_sw is not None))
        self.max_sliding_window = int(raw_sw) if (use_sw and raw_sw is not None) else 0

        self.layers = nn.ModuleList()
        for idx in range(self.num_layers):
            lt = layer_types[idx] if idx < len(layer_types) else "full_attention"
            is_c = (lt == "sliding_attention") if raw_is_causal is None else bool(raw_is_causal)
            sw = int(raw_sw) if (use_sw and raw_sw is not None and lt == "sliding_attention") else None
            self.layers.append(
                _DFlash2Layer(
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    num_q_heads=self.num_q_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    rms_norm_eps=self.rms_norm_eps,
                    use_gemma_norm=self.use_gemma_norm,
                    attention_bias=self.attention_bias,
                    is_causal=is_c,
                    sliding_window=sw,
                    conv_kernel_size=self.conv_kernel_size,
                    conv_group_size=self.conv_group_size,
                    device=self.device,
                    dtype=self.dtype,
                )
            )

        init_val = 0.0 if self.use_gemma_norm else 1.0
        self.fc = nn.Linear(
            len(self.target_layer_ids) * self.hidden_size,
            self.hidden_size,
            bias=False,
            device=self.device,
            dtype=self.dtype,
        )
        self.hidden_norm_w = nn.Parameter(
            torch.full((self.hidden_size,), init_val, device=self.device, dtype=self.dtype), requires_grad=False
        )
        self.norm_w = nn.Parameter(
            torch.full((self.hidden_size,), init_val, device=self.device, dtype=self.dtype), requires_grad=False
        )

        self.selector_hidden_proj: Optional[nn.Linear] = (
            nn.Linear(self.hidden_size, self.selector_rank, bias=False, device=self.device, dtype=self.dtype)
            if self.has_selector
            else None
        )
        # Codebooks (`2 x [vocab_size, selector_rank]` = ~242.5 MiB BF16 on 248K vocab):
        # Kept either in GPU VRAM (default) or Zero-Copy pinned DDR5 (`TMMU_DFLASH_CPU_CODEBOOK=1`, `0 B` VRAM!)
        self._pred_cb_gpu: Optional[torch.Tensor] = None
        self._succ_cb_gpu: Optional[torch.Tensor] = None
        self._pred_cb_zc: Any = None
        self._succ_cb_zc: Any = None
        self._pred_cb_dev_ptr: int = 0
        self._succ_cb_dev_ptr: int = 0
        self._pred_cb_cpu: Optional[torch.Tensor] = None
        self._succ_cb_cpu: Optional[torch.Tensor] = None

        self._refs: Dict[str, Any] = {"main_model": main_model}
        self._mask_embed_gpu: Optional[torch.Tensor] = None

        # Static 5-layer KV buffers (`[1, H_kv, max_seq_cap, head_dim]`, ~5.0 MiB / 1K tokens)
        self.k_bufs: List[torch.Tensor] = []
        self.v_bufs: List[torch.Tensor] = []
        self.max_seq_cap: int = 0
        self.cur_seq_len: int = 0

        # CUDA Graph state for multi-width block drafting (`B_eff in {4, 6, 8, 10, 12}`) and `O(1)` context KV commit (`1..block_size`)
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_pool: Any = None
        self._width_plans: Dict[int, Dict[str, Any]] = {}
        self._commit_plans: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._stat_noise_emb: Optional[torch.Tensor] = None
        self._stat_pos_ids: Optional[torch.Tensor] = None
        self._stat_past_len_i32: Optional[torch.Tensor] = None
        self._stat_anchor_i64: Optional[torch.Tensor] = None
        self._stat_ctrl_pin: Optional[torch.Tensor] = None
        self._stat_ctrl_gpu: Optional[torch.Tensor] = None
        self._stat_pld_ctrl_gpu: Optional[torch.Tensor] = None
        self._stat_part_vals: Optional[torch.Tensor] = None
        self._stat_part_ids: Optional[torch.Tensor] = None
        self._stat_out_ids_gpu: Optional[torch.Tensor] = None
        self._stat_out_ids_pin: Optional[torch.Tensor] = None
        self._stat_step0_bm_i32: Optional[torch.Tensor] = None
        self._stat_has_bm_i32: Optional[torch.Tensor] = None
        self._bm_was_active: bool = False
        self.survival_gate_enabled: bool = os.environ.get("TMMU_DFLASH_SURVIVAL_GATE", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self.survival_min_cum: float = float(os.environ.get("TMMU_DFLASH_MIN_SURVIVAL", "0.0025"))
        self.survival_min_tok_milli: int = int(
            round(float(os.environ.get("TMMU_DFLASH_MIN_TOK_PROB", "0.080")) * 1000.0)
        )
        self._done_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if (torch.cuda.is_available() and self.device.type == "cuda") else None
        )

    def _get_embed_tokens(self) -> nn.Module:
        m = self._refs["main_model"]
        if hasattr(m, "model") and hasattr(m.model, "embed_tokens"):
            return m.model.embed_tokens
        if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "embed_tokens"):
            return m.model.language_model.embed_tokens
        return m.get_input_embeddings()

    def _get_lm_head(self) -> nn.Module:
        m = self._refs["main_model"]
        return m.lm_head if hasattr(m, "lm_head") else m.get_output_embeddings()

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
            return nvm_rmsnorm_bf16_cuda(x, w, eps=self.rms_norm_eps, w_offset=self.w_offset, use_rsqrt=True)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        scale = (self.w_offset + w.float()) if self.w_offset != 0.0 else w.float()
        return (xf * scale).to(x.dtype)

    def _compute_rope(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _bind_codebook(self, name: str, t_cpu: torch.Tensor, offload_zc: bool) -> None:
        t_bf = t_cpu.to(dtype=torch.bfloat16).contiguous()
        if offload_zc and self.device.type == "cuda" and torch.cuda.is_available():
            try:
                from runtime.moe_tlb_kernels import PinnedZeroCopyBuffer

                nb = int(t_bf.numel() * t_bf.element_size())
                zc = PinnedZeroCopyBuffer(1, nb, self.device)
                if zc.tensor is not None and zc.dev_ptr != 0:
                    zc.tensor.view(-1).copy_(t_bf.view(torch.uint8).view(-1))
                    view_bf = zc.tensor.view(torch.bfloat16).reshape(t_bf.shape)
                    if name == "pred":
                        self._pred_cb_zc = zc
                        self._pred_cb_dev_ptr = int(zc.dev_ptr)
                        self._pred_cb_cpu = view_bf
                    else:
                        self._succ_cb_zc = zc
                        self._succ_cb_dev_ptr = int(zc.dev_ptr)
                        self._succ_cb_cpu = view_bf
                    return
            except Exception:
                pass
        t_gpu = t_bf.to(device=self.device, non_blocking=True).contiguous()
        if name == "pred":
            self._pred_cb_gpu = t_gpu
            self._pred_cb_dev_ptr = int(t_gpu.data_ptr()) if t_gpu.is_cuda else 0
            self._pred_cb_cpu = t_gpu if not t_gpu.is_cuda else None
        else:
            self._succ_cb_gpu = t_gpu
            self._succ_cb_dev_ptr = int(t_gpu.data_ptr()) if t_gpu.is_cuda else 0
            self._succ_cb_cpu = t_gpu if not t_gpu.is_cuda else None

    @classmethod
    @torch.no_grad()
    def load_pretrained(
        cls,
        model_id_or_path: str,
        main_model: nn.Module,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> "DFlash2DraftModule":
        from decompiler.nvm_serializer import SafetensorShardReader, resolve_hf_snapshot_dir

        snap_dir = resolve_hf_snapshot_dir(model_id_or_path)
        with open(os.path.join(snap_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)

        dev = torch.device(device)
        mod = cls(raw_config=cfg, main_model=main_model, device=dev, dtype=dtype, source_id=model_id_or_path)
        reader = SafetensorShardReader(snap_dir)
        raw_keys = set(reader.keys())
        pfx = "model." if ("model.fc.weight" in raw_keys and "fc.weight" not in raw_keys) else ""

        def _get(k: str) -> torch.Tensor:
            return reader.get_tensor(pfx + k, device="cpu", dtype=dtype)

        def _has(k: str) -> bool:
            return (pfx + k) in raw_keys

        mod.fc.weight.copy_(_get("fc.weight").to(device=dev, non_blocking=True))
        mod.hidden_norm_w.copy_(_get("hidden_norm.weight").to(device=dev, non_blocking=True))
        mod.norm_w.copy_(_get("norm.weight").to(device=dev, non_blocking=True))

        for idx in range(mod.num_layers):
            lyr: _DFlash2Layer = mod.layers[idx]  # type: ignore[assignment]
            lp = f"layers.{idx}"
            lyr.in_norm_w.copy_(_get(f"{lp}.input_layernorm.weight").to(device=dev, non_blocking=True))
            lyr.post_norm_w.copy_(_get(f"{lp}.post_attention_layernorm.weight").to(device=dev, non_blocking=True))
            lyr.q_norm_w.copy_(_get(f"{lp}.self_attn.q_norm.weight").to(device=dev, non_blocking=True))
            lyr.k_norm_w.copy_(_get(f"{lp}.self_attn.k_norm.weight").to(device=dev, non_blocking=True))

            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(lyr, proj)
                lin.weight.copy_(_get(f"{lp}.self_attn.{proj}.weight").to(device=dev, non_blocking=True))
                if lin.bias is not None and _has(f"{lp}.self_attn.{proj}.bias"):
                    lin.bias.copy_(_get(f"{lp}.self_attn.{proj}.bias").to(device=dev, non_blocking=True))

            for mproj in ("gate_proj", "up_proj", "down_proj"):
                mlin = getattr(lyr, mproj)
                mlin.weight.copy_(_get(f"{lp}.mlp.{mproj}.weight").to(device=dev, non_blocking=True))

            if lyr.attention_conv is not None and _has(f"{lp}.attention_conv.base_kernel"):
                lyr.attention_conv.base_kernel.copy_(
                    _get(f"{lp}.attention_conv.base_kernel").to(device=dev, non_blocking=True)
                )
                lyr.attention_conv.kernel_projection.weight.copy_(
                    _get(f"{lp}.attention_conv.kernel_projection.weight").to(device=dev, non_blocking=True)
                )
            if lyr.mlp_conv is not None and _has(f"{lp}.mlp_conv.base_kernel"):
                lyr.mlp_conv.base_kernel.copy_(_get(f"{lp}.mlp_conv.base_kernel").to(device=dev, non_blocking=True))
                lyr.mlp_conv.kernel_projection.weight.copy_(
                    _get(f"{lp}.mlp_conv.kernel_projection.weight").to(device=dev, non_blocking=True)
                )

        if mod.has_selector and mod.selector_hidden_proj is not None:
            mod.selector_hidden_proj.weight.copy_(
                _get("candidate_selector.hidden_projection.weight").to(device=dev, non_blocking=True)
            )
            offload_cb_raw = os.environ.get("TMMU_DFLASH_CPU_CODEBOOK", "auto").strip().lower()
            if offload_cb_raw in ("1", "true", "yes", "on"):
                offload_cb = True
            elif offload_cb_raw in ("0", "false", "no", "off"):
                offload_cb = False
            else:
                # Auto: keep on GPU when >= 1.8 GiB VRAM is free, else Zero-Copy pinned RAM (`0 B` VRAM!)
                free_b = torch.cuda.mem_get_info(dev)[0] if (dev.type == "cuda" and torch.cuda.is_available()) else 0
                offload_cb = dev.type == "cuda" and int(free_b) < int(1.8 * (1024 ** 3))

            pred_key = (
                "candidate_selector.predecessor_codebook"
                if _has("candidate_selector.predecessor_codebook")
                else "candidate_selector.predecessor_codebook.weight"
            )
            succ_key = (
                "candidate_selector.successor_codebook"
                if _has("candidate_selector.successor_codebook")
                else "candidate_selector.successor_codebook.weight"
            )
            mod._bind_codebook("pred", _get(pred_key), offload_zc=offload_cb)
            mod._bind_codebook("succ", _get(succ_key), offload_zc=offload_cb)

        dflash_dt = os.environ.get("TMMU_DFLASH_DTYPE", "bf16").strip().lower()
        if dflash_dt in ("fp8", "e4m3", "float8"):
            q_mode = "fp8"
        elif dflash_dt in ("int8", "i8", "8"):
            q_mode = "int8"
        else:
            q_mode = "bf16"
        for idx in range(mod.num_layers):
            mod.layers[idx].finalize_weights(quant_mode=q_mode, lut_pool=lut_pool)  # type: ignore[operator]

        mod.eval()
        return mod

    def set_block_size(self, new_block_size: int) -> int:
        """Hot-switches parallel block-diffusion width (`2 <= block_size <= 16`) and invalidates the draft CUDA Graph."""
        clamped = max(2, min(MAX_FUSED_DECODE_TOKENS, int(new_block_size)))
        if clamped != self.block_size:
            self.block_size = clamped
            self.max_draft_tokens = clamped - 1
            self._graph = None
            self._width_plans.clear()
        return self.block_size

    def invalidate_graph(self) -> None:
        self._graph = None
        self._width_plans.clear()
        self._commit_plans.clear()

    def release(self) -> None:
        self.invalidate_graph()
        self.k_bufs.clear()
        self.v_bufs.clear()
        self.max_seq_cap = 0
        self.cur_seq_len = 0
        self._pred_cb_gpu = None
        self._succ_cb_gpu = None
        self._pred_cb_zc = None
        self._succ_cb_zc = None
        self._pred_cb_dev_ptr = 0
        self._succ_cb_dev_ptr = 0

    def ensure_kv_capacity(self, needed_seq_len: int) -> None:
        """Allocates or grows DFlash2's 5-layer static BF16 KV buffers (`~5.0 MiB / 1K tokens`)."""
        req = max(4096, ((int(needed_seq_len) + 1024 + 511) // 512) * 512)
        if self.k_bufs and self.max_seq_cap >= req:
            return
        self.invalidate_graph()
        valid = min(self.cur_seq_len, self.max_seq_cap)
        keep_start = max(0, valid - self.max_sliding_window) if self.max_sliding_window > 0 else 0
        new_ks: List[torch.Tensor] = []
        new_vs: List[torch.Tensor] = []
        for idx in range(self.num_layers):
            nk = torch.zeros((1, self.num_kv_heads, req, self.head_dim), dtype=self.dtype, device=self.device)
            nv = torch.zeros((1, self.num_kv_heads, req, self.head_dim), dtype=self.dtype, device=self.device)
            if idx < len(self.k_bufs) and valid > keep_start:
                nk[:, :, keep_start:valid, :].copy_(self.k_bufs[idx][:, :, keep_start:valid, :])
                nv[:, :, keep_start:valid, :].copy_(self.v_bufs[idx][:, :, keep_start:valid, :])
            new_ks.append(nk)
            new_vs.append(nv)
        self.k_bufs = new_ks
        self.v_bufs = new_vs
        self.max_seq_cap = req

    def snapshot_kv_cpu(self, upto_len: Optional[int] = None) -> Optional[Tuple[int, int, torch.Tensor, torch.Tensor]]:
        """Snapshots at most the trailing `sliding_window` (`<= 2048` tokens = `<= 10 MiB`) into CPU RAM."""
        if not self.k_bufs:
            return None
        L = self.cur_seq_len if upto_len is None else min(int(upto_len), self.cur_seq_len)
        if L <= 0:
            return None
        s0 = max(0, L - self.max_sliding_window) if self.max_sliding_window > 0 else 0
        k_stack = torch.stack([kb[:, :, s0:L, :].detach().to("cpu", copy=True) for kb in self.k_bufs], dim=0)
        v_stack = torch.stack([vb[:, :, s0:L, :].detach().to("cpu", copy=True) for vb in self.v_bufs], dim=0)
        return (s0, L, k_stack, v_stack)

    def prepare_streaming_prefill(
        self,
        total_prompt_len: int,
        start_offset: int = 0,
        kv_cpu_snap: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        self.ensure_kv_capacity(int(total_prompt_len) + 2048)
        if start_offset > 0 and kv_cpu_snap is not None:
            s0, L_snap, k_st, v_st = kv_cpu_snap
            eff_end = min(int(start_offset), int(L_snap))
            if eff_end > s0:
                keep = eff_end - s0
                for idx in range(self.num_layers):
                    self.k_bufs[idx][:, :, s0:eff_end, :].copy_(k_st[idx, :, :, :keep, :].to(self.device, non_blocking=True))
                    self.v_bufs[idx][:, :, s0:eff_end, :].copy_(v_st[idx, :, :, :keep, :].to(self.device, non_blocking=True))
            self.cur_seq_len = int(start_offset)
        else:
            self.cur_seq_len = 0

    def _launch_kv_commit_cuda(
        self,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos0_gpu_i64: torch.Tensor,
        T_ctx: int,
    ) -> None:
        kd = _get_dflash2_kernels(self.device)
        libcuda = kd["libcuda"]
        sh = torch.cuda.current_stream(self.device)._as_parameter_
        p_kn = ctypes.c_void_p(k_ctx.data_ptr())
        p_vn = ctypes.c_void_p(v_ctx.data_ptr())
        p_kb = ctypes.c_void_p(k_buf.data_ptr())
        p_vb = ctypes.c_void_p(v_buf.data_ptr())
        p_p0 = ctypes.c_void_p(pos0_gpu_i64.data_ptr())
        c_hk = ctypes.c_int(self.num_kv_heads)
        c_tc = ctypes.c_int(int(T_ctx))
        c_dh = ctypes.c_int(self.head_dim)
        c_ms = ctypes.c_int(self.max_seq_cap)
        args = (ctypes.c_void_p * 9)(
            ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_p0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_hk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_tc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dh), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ms), ctypes.c_void_p),
        )
        rc = libcuda.cuLaunchKernel(
            kd["dflash2_kv_commit_bf16_kernel"].func,
            self.num_kv_heads * int(T_ctx),
            1,
            1,
            128,
            1,
            1,
            0,
            sh,
            args,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"dflash2_kv_commit_bf16_kernel failed with CUDA error {rc}")

    def _capture_commit_graph(self, T_ctx: int) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        aux_dim = len(self.target_layer_ids) * self.hidden_size
        aux_buf = torch.zeros((1, T_ctx, aux_dim), dtype=self.dtype, device=self.device)
        ctrl_pin = torch.zeros((1 + T_ctx,), dtype=torch.long, device="cpu").pin_memory()
        ctrl_gpu = torch.zeros((1 + T_ctx,), dtype=torch.long, device=self.device)

        safe_past = min(int(self.cur_seq_len), max(0, self.max_seq_cap - T_ctx - 1))
        kv_snaps = [
            (
                self.k_bufs[i][:, :, safe_past : safe_past + T_ctx, :].clone(),
                self.v_bufs[i][:, :, safe_past : safe_past + T_ctx, :].clone(),
            )
            for i in range(self.num_layers)
        ]
        ctrl_gpu[0] = safe_past
        ctrl_gpu[1:].copy_(torch.arange(safe_past, safe_past + T_ctx, dtype=torch.long, device=self.device))
        _get_dflash2_kernels(self.device)

        def _run_commit() -> None:
            th_proj = self._rmsnorm(self.fc(aux_buf), self.hidden_norm_w)
            pos_ids = ctrl_gpu[1:].unsqueeze(0)
            cos_ctx, sin_ctx = self._compute_rope(pos_ids)
            pos0_view = ctrl_gpu[:1]
            for idx in range(self.num_layers):
                lyr: _DFlash2Layer = self.layers[idx]  # type: ignore[assignment]
                k_ctx, v_ctx = lyr.project_context_kv(th_proj, cos_ctx, sin_ctx)
                self._launch_kv_commit_cuda(k_ctx, v_ctx, self.k_bufs[idx], self.v_bufs[idx], pos0_view, T_ctx)

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            _run_commit()
        cap_stream.synchronize()

        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        torch.cuda.synchronize(self.device)
        g_c = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_c, pool=self._graph_pool, stream=cap_stream, capture_error_mode="thread_local"):
                _run_commit()
        except RuntimeError:
            # Stale CUDA graph pool handle (e.g. PyTorch CUDACachingAllocator use_count==0 after cache trim);
            # retry with a fresh private pool handle so capture never crashes live requests.
            torch.cuda.synchronize(self.device)
            g_c = torch.cuda.CUDAGraph()
            fresh_pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(g_c, pool=fresh_pool, stream=cap_stream, capture_error_mode="thread_local"):
                _run_commit()
            if not self._commit_plans and not getattr(self, "_draft_plans", {}):
                self._graph_pool = fresh_pool
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

        for i, (ks, vs) in enumerate(kv_snaps):
            self.k_bufs[i][:, :, safe_past : safe_past + T_ctx, :].copy_(ks)
            self.v_bufs[i][:, :, safe_past : safe_past + T_ctx, :].copy_(vs)

        plan = (g_c, aux_buf, ctrl_pin, ctrl_gpu)
        self._commit_plans[T_ctx] = plan
        return plan

    @torch.no_grad()
    def commit_target_context(
        self,
        aux_hidden_cat: torch.Tensor,  # [1, T_ctx, len(target_layer_ids) * hidden_size]
        start_pos: Optional[int] = None,
    ) -> None:
        """Projects `T_ctx` verified target auxiliary hidden states into DFlash2's 5-layer KV cache."""
        T_ctx = int(aux_hidden_cat.shape[1])
        if T_ctx <= 0:
            return
        pos0 = self.cur_seq_len if start_pos is None else int(start_pos)
        self.ensure_kv_capacity(pos0 + T_ctx + self.block_size + 16)

        aux_gpu = (
            aux_hidden_cat
            if (aux_hidden_cat.device == self.device and aux_hidden_cat.dtype == self.dtype)
            else aux_hidden_cat.to(device=self.device, dtype=self.dtype)
        )

        # Fast zero-sync CUDA Graph path for decode steps (`1 <= T_ctx <= block_size`)
        if (
            1 <= T_ctx <= self.block_size
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.dtype == torch.bfloat16
        ):
            c_plan = self._commit_plans.get(T_ctx)
            if c_plan is None:
                try:
                    c_plan = self._capture_commit_graph(T_ctx)
                except RuntimeError as exc:
                    print(
                        f"[DFlash2] Warning: commit graph capture failed for T_ctx={T_ctx} ({exc}); "
                        "falling back to eager commit.",
                        flush=True,
                    )
                    c_plan = None
            if c_plan is not None:
                g_c, aux_buf, ctrl_pin, ctrl_gpu = c_plan
                aux_buf.copy_(aux_gpu)
                pkt = [pos0, *[pos0 + j for j in range(T_ctx)]]
                ctrl_pin.copy_(torch.tensor(pkt, dtype=torch.long))
                ctrl_gpu.copy_(ctrl_pin, non_blocking=True)
                g_c.replay()
                self.cur_seq_len = max(self.cur_seq_len, pos0 + T_ctx)
                return

        th_proj = self._rmsnorm(self.fc(aux_gpu), self.hidden_norm_w)
        pos_ids = torch.arange(pos0, pos0 + T_ctx, dtype=torch.long, device=self.device).unsqueeze(0)
        cos_ctx, sin_ctx = self._compute_rope(pos_ids)

        for idx in range(self.num_layers):
            lyr: _DFlash2Layer = self.layers[idx]  # type: ignore[assignment]
            k_ctx, v_ctx = lyr.project_context_kv(th_proj, cos_ctx, sin_ctx)
            self.k_bufs[idx][:, :, pos0 : pos0 + T_ctx, :].copy_(k_ctx)
            self.v_bufs[idx][:, :, pos0 : pos0 + T_ctx, :].copy_(v_ctx)

        self.cur_seq_len = max(self.cur_seq_len, pos0 + T_ctx)

    def _lookup_embed_row_into(self, tok_id: int, dst_1x1xd: torch.Tensor) -> None:
        emb = self._get_embed_tokens()
        if hasattr(emb, "lookup_into_gpu"):
            emb.lookup_into_gpu([int(tok_id)], dst_1x1xd)
        else:
            tid_t = torch.tensor([[int(tok_id)]], dtype=torch.long, device=self.device)
            dst_1x1xd.copy_(emb(tid_t).to(dtype=self.dtype))
        if self.input_embedding_scale != 1.0:
            dst_1x1xd.mul_(self.input_embedding_scale)

    def _ensure_mask_embed(self) -> torch.Tensor:
        if self._mask_embed_gpu is None:
            buf = torch.empty((1, 1, self.hidden_size), dtype=self.dtype, device=self.device)
            self._lookup_embed_row_into(self.mask_token_id, buf)
            self._mask_embed_gpu = buf
        return self._mask_embed_gpu

    def _select_candidates_cuda_or_torch(
        self,
        draft_hidden: torch.Tensor,  # [1, K_draft, D]
        logits: torch.Tensor,  # [1, K_draft, V_stride]
        anchor_id_gpu_i64: torch.Tensor,  # [1] int64
        out_ids_gpu_i64: torch.Tensor,  # [K_draft] int64
        step0_bm_gpu_i32: Optional[torch.Tensor] = None,
        has_bm_gpu_i32: Optional[torch.Tensor] = None,
        pld_ctrl_gpu_i64: Optional[torch.Tensor] = None,
    ) -> None:
        K_draft = int(draft_hidden.shape[1])
        V_stride = int(logits.shape[-1])
        V_valid = min(V_stride, self.vocab_size)
        eff_top_k = self.selector_top_k if self.has_selector else 1

        if (
            draft_hidden.is_cuda
            and logits.dtype == torch.bfloat16
            and eff_top_k <= 32
            and (not self.has_selector or (self._pred_cb_dev_ptr != 0 and self._succ_cb_dev_ptr != 0))
        ):
            num_chunks = (V_valid + 2047) // 2048
            total_cands = num_chunks * eff_top_k
            if (
                self._stat_part_vals is None
                or int(self._stat_part_vals.shape[0]) < K_draft
                or int(self._stat_part_vals.shape[1]) != total_cands
            ):
                cap_k = max(K_draft, self.max_draft_tokens)
                self._stat_part_vals = torch.empty((cap_k, total_cands), dtype=torch.float32, device=self.device)
                self._stat_part_ids = torch.empty((cap_k, total_cands), dtype=torch.int32, device=self.device)

            h_sel: Optional[torch.Tensor] = None
            if self.has_selector and self.selector_hidden_proj is not None:
                h_sel = self.selector_hidden_proj(draft_hidden).contiguous()

            logits_c = logits[0] if logits[0].is_contiguous() else logits[0].contiguous()
            kd = _get_dflash2_kernels(self.device)
            libcuda = kd["libcuda"]
            sh = torch.cuda.current_stream(self.device)._as_parameter_

            p_log = ctypes.c_void_p(logits_c.data_ptr())
            p_pv = ctypes.c_void_p(self._stat_part_vals.data_ptr())
            assert self._stat_part_ids is not None
            p_pi = ctypes.c_void_p(self._stat_part_ids.data_ptr())
            p_bm = ctypes.c_void_p(step0_bm_gpu_i32.data_ptr() if step0_bm_gpu_i32 is not None else 0)
            p_hbm = ctypes.c_void_p(has_bm_gpu_i32.data_ptr() if has_bm_gpu_i32 is not None else 0)
            c_nbm = ctypes.c_int(int(step0_bm_gpu_i32.numel()) if step0_bm_gpu_i32 is not None else 0)
            c_vs = ctypes.c_int(V_stride)
            c_vv = ctypes.c_int(V_valid)
            c_nc = ctypes.c_int(num_chunks)
            c_tk = ctypes.c_int(eff_top_k)
            c_om = ctypes.c_float(self.output_multiplier)
            c_sc = ctypes.c_float(self.final_logit_softcap)
            args1 = (ctypes.c_void_p * 12)(
                ctypes.cast(ctypes.byref(p_log), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_bm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_hbm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nbm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_vs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_vv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_tk), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_om), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
            )
            r1 = libcuda.cuLaunchKernel(
                kd["dflash2_vocab_topk_stage1_bf16_kernel"].func,
                num_chunks,
                K_draft,
                1,
                256,
                1,
                1,
                0,
                sh,
                args1,
                None,
            )
            if r1 != 0:
                raise RuntimeError(f"dflash2_vocab_topk_stage1_bf16_kernel failed with CUDA error {r1}")

            p_hs = ctypes.c_void_p(h_sel.data_ptr() if h_sel is not None else 0)
            p_pcb = ctypes.c_void_p(self._pred_cb_dev_ptr if self.has_selector else 0)
            p_scb = ctypes.c_void_p(self._succ_cb_dev_ptr if self.has_selector else 0)
            p_anc = ctypes.c_void_p(anchor_id_gpu_i64.data_ptr())
            p_out = ctypes.c_void_p(out_ids_gpu_i64.data_ptr())
            p_pld = ctypes.c_void_p(pld_ctrl_gpu_i64.data_ptr() if pld_ctrl_gpu_i64 is not None else 0)
            c_np = ctypes.c_int(K_draft)
            c_tc = ctypes.c_int(total_cands)
            c_rk = ctypes.c_int(self.selector_rank)
            c_voc = ctypes.c_int(self.vocab_size)
            c_has = ctypes.c_int(1 if self.has_selector else 0)
            c_wconf = ctypes.c_int(1 if int(out_ids_gpu_i64.numel()) >= 2 * K_draft else 0)
            args2 = (ctypes.c_void_p * 22)(
                ctypes.cast(ctypes.byref(p_pv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_hs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pcb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_scb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_anc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_log), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_bm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_hbm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pld), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_np), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_tc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_tk), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_rk), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_voc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_has), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nbm), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_vs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_om), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_wconf), ctypes.c_void_p),
            )
            r2 = libcuda.cuLaunchKernel(
                kd["dflash2_merge_and_select_kernel"].func,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                sh,
                args2,
                None,
            )
            if r2 != 0:
                raise RuntimeError(f"dflash2_merge_and_select_kernel failed with CUDA error {r2}")
            return

        # PyTorch reference fallback (CPU / non-BF16)
        lg = logits[:, :, :V_valid].float() * self.output_multiplier
        if self.final_logit_softcap > 0.0:
            lg = torch.tanh(lg / self.final_logit_softcap) * self.final_logit_softcap
        bm_active = step0_bm_gpu_i32 is not None and (has_bm_gpu_i32 is None or int(has_bm_gpu_i32.item()) != 0)
        if bm_active and step0_bm_gpu_i32 is not None:
            from runtime.grammar_bitmask import apply_vocab_bitmask_cuda

            apply_vocab_bitmask_cuda(lg[:, :1, :], step0_bm_gpu_i32, vocab_size=V_valid)
        pld_len = int(pld_ctrl_gpu_i64[0].item()) if (pld_ctrl_gpu_i64 is not None and pld_ctrl_gpu_i64.numel() >= 2) else 0
        pld_bonus = (
            float(pld_ctrl_gpu_i64[1].item()) * 0.001
            if (pld_ctrl_gpu_i64 is not None and pld_ctrl_gpu_i64.numel() >= 2)
            else 0.0
        )
        pld_alive = pld_len > 0 and pld_bonus > 0.0
        if not self.has_selector or self.selector_hidden_proj is None:
            chosen_no_sel: List[int] = []
            for pos in range(K_draft):
                row_lg = lg[0, pos]
                best_id = int(row_lg.argmax(dim=-1).item())
                best_val = float(row_lg[best_id].item())
                if pld_alive and pos < pld_len and pld_ctrl_gpu_i64 is not None:
                    hid = int(pld_ctrl_gpu_i64[2 + pos].item())
                    hok = 0 <= hid < V_valid
                    if hok and pos == 0 and bm_active and step0_bm_gpu_i32 is not None:
                        w = hid >> 5
                        hok = w < int(step0_bm_gpu_i32.numel()) and (((int(step0_bm_gpu_i32[w].item()) >> (hid & 31)) & 1) != 0)
                    if hok:
                        h_boost = float(row_lg[hid].item()) + pld_bonus
                        if h_boost > best_val or hid == best_id:
                            best_id = hid
                    else:
                        pld_alive = False
                chosen_no_sel.append(best_id)
                if pld_alive and (pos >= pld_len or pld_ctrl_gpu_i64 is None or best_id != int(pld_ctrl_gpu_i64[2 + pos].item())):
                    pld_alive = False
            out_ids_gpu_i64[:K_draft].copy_(torch.tensor(chosen_no_sel, dtype=torch.long, device=self.device))
            if int(out_ids_gpu_i64.numel()) >= 2 * K_draft:
                out_ids_gpu_i64[K_draft : 2 * K_draft].fill_(1000)
            return
        unary, cands = torch.topk(lg, self.selector_top_k, dim=-1)
        h_p = self.selector_hidden_proj(draft_hidden).float()
        pred_tbl = self._pred_cb_gpu if self._pred_cb_gpu is not None else self._pred_cb_cpu
        succ_tbl = self._succ_cb_gpu if self._succ_cb_gpu is not None else self._succ_cb_cpu
        assert pred_tbl is not None and succ_tbl is not None
        pred_id = int(anchor_id_gpu_i64.item())
        chosen: List[int] = []
        confs: List[int] = []
        for pos in range(K_draft):
            u_pos = unary[0, pos].clone()
            c_pos = cands[0, pos].clone()
            if pld_alive and pos < pld_len and pld_ctrl_gpu_i64 is not None:
                hid = int(pld_ctrl_gpu_i64[2 + pos].item())
                hok = 0 <= hid < V_valid
                if hok and pos == 0 and bm_active and step0_bm_gpu_i32 is not None:
                    w = hid >> 5
                    hok = w < int(step0_bm_gpu_i32.numel()) and (((int(step0_bm_gpu_i32[w].item()) >> (hid & 31)) & 1) != 0)
                if hok:
                    matches = (c_pos == hid).nonzero(as_tuple=False)
                    if matches.numel() > 0:
                        u_pos[int(matches[0].item())] += pld_bonus
                    elif self.selector_top_k > 1:
                        c_pos[-1] = hid
                        u_pos[-1] = float(lg[0, pos, hid].item()) + pld_bonus
                else:
                    pld_alive = False
            pv = pred_tbl[pred_id].to(device=h_p.device, dtype=torch.float32)
            sv = succ_tbl[c_pos.to(succ_tbl.device)].to(device=h_p.device, dtype=torch.float32)
            sc = u_pos + torch.mv(sv, pv * h_p[0, pos])
            best_idx = int(sc.argmax(dim=-1).item())
            pred_id = int(c_pos[best_idx].item())
            chosen.append(pred_id)
            pld_hit = bool(
                pld_alive and pos < pld_len and pld_ctrl_gpu_i64 is not None and pred_id == int(pld_ctrl_gpu_i64[2 + pos].item())
            )
            if pld_hit or self.selector_top_k <= 1:
                confs.append(1000)
            else:
                p_win = float(torch.softmax(sc, dim=-1)[best_idx].item())
                confs.append(max(1, min(1000, int(round(p_win * 1000.0)))))
            if pld_alive and not pld_hit:
                pld_alive = False
        out_ids_gpu_i64[:K_draft].copy_(torch.tensor(chosen, dtype=torch.long, device=self.device))
        if int(out_ids_gpu_i64.numel()) >= 2 * K_draft:
            out_ids_gpu_i64[K_draft : 2 * K_draft].copy_(torch.tensor(confs, dtype=torch.long, device=self.device))

    def _ensure_shared_draft_statics(self) -> None:
        if self._stat_past_len_i32 is None:
            self._stat_past_len_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self._stat_anchor_i64 = torch.zeros((1,), dtype=torch.long, device=self.device)
            n_bm_words = (self.vocab_size + 31) // 32
            self._stat_step0_bm_i32 = torch.zeros((n_bm_words,), dtype=torch.int32, device=self.device)
            self._stat_has_bm_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self._bm_was_active = False

        lm_head = self._get_lm_head()
        out_f = int(getattr(lm_head, "out_features", self.vocab_size))
        v_valid = min(out_f, self.vocab_size)
        eff_k = self.selector_top_k if self.has_selector else 1
        n_chunks = (v_valid + 2047) // 2048
        total_cands = n_chunks * eff_k
        max_k = max(1, self.max_draft_tokens)
        if (
            self._stat_part_vals is None
            or int(self._stat_part_vals.shape[0]) < max_k
            or int(self._stat_part_vals.shape[1]) != total_cands
        ):
            self._stat_part_vals = torch.empty((max_k, total_cands), dtype=torch.float32, device=self.device)
            self._stat_part_ids = torch.empty((max_k, total_cands), dtype=torch.int32, device=self.device)

    def _run_width_plan_forward(self, plan: Dict[str, Any]) -> None:
        assert self._stat_past_len_i32 is not None and self._stat_anchor_i64 is not None
        B_eff = int(plan["B_eff"])
        noise_emb: torch.Tensor = plan["noise_emb"]
        pos_ids: torch.Tensor = plan["pos_ids"]
        ctrl_gpu: torch.Tensor = plan["ctrl_gpu"]
        pld_ctrl_gpu: torch.Tensor = plan["pld_ctrl_gpu"]
        out_ids_gpu: torch.Tensor = plan["out_ids_gpu"]
        out_ids_pin: torch.Tensor = plan["out_ids_pin"]

        self._stat_past_len_i32.copy_(ctrl_gpu[:1].to(torch.int32))
        self._stat_anchor_i64.copy_(ctrl_gpu[1:2])
        pos_ids[0].copy_(ctrl_gpu[2 : 2 + B_eff])

        emb = self._get_embed_tokens()
        if not hasattr(emb, "lookup_into_gpu"):
            anc_emb = emb(self._stat_anchor_i64.view(1, 1)).to(dtype=self.dtype)
            if self.input_embedding_scale != 1.0:
                anc_emb = anc_emb * self.input_embedding_scale
            noise_emb[:, :1, :].copy_(anc_emb)

        h = noise_emb
        cos_blk, sin_blk = self._compute_rope(pos_ids)
        for idx in range(self.num_layers):
            lyr: _DFlash2Layer = self.layers[idx]  # type: ignore[assignment]
            h = lyr.forward_block(
                hidden_states=h,
                cos_blk=cos_blk,
                sin_blk=sin_blk,
                k_buf=self.k_bufs[idx],
                v_buf=self.v_bufs[idx],
                past_len_gpu_i32=self._stat_past_len_i32,
            )
        h_draft = self._rmsnorm(h[:, 1:, :], self.norm_w)
        lm_head = self._get_lm_head()
        logits = lm_head(h_draft)
        self._select_candidates_cuda_or_torch(
            draft_hidden=h_draft,
            logits=logits,
            anchor_id_gpu_i64=self._stat_anchor_i64,
            out_ids_gpu_i64=out_ids_gpu[: 2 * (B_eff - 1)],
            step0_bm_gpu_i32=self._stat_step0_bm_i32,
            has_bm_gpu_i32=self._stat_has_bm_i32,
            pld_ctrl_gpu_i64=pld_ctrl_gpu,
        )
        # Capture top-5 position-0 candidates for optional root-branch tree verification (0 extra syncs!)
        K_e = B_eff - 1
        top5_p0 = torch.topk(logits[0, 0].float(), k=min(5, int(logits.shape[-1]))).indices
        out_ids_gpu[2 * K_e : 2 * K_e + int(top5_p0.numel())].copy_(top5_p0)
        out_ids_pin.copy_(out_ids_gpu, non_blocking=True)

    def _capture_draft_graph_for_width(self, B_eff: int) -> Dict[str, Any]:
        B_eff = max(2, min(self.block_size, int(B_eff)))
        K_eff = B_eff - 1
        mask_emb = self._ensure_mask_embed()
        self._ensure_shared_draft_statics()

        noise_emb = mask_emb.expand(1, B_eff, self.hidden_size).clone().contiguous()
        pos_ids = torch.arange(B_eff, dtype=torch.long, device=self.device).unsqueeze(0)
        n_ctrl = 2 + B_eff + 2 + K_eff
        ctrl_pin = torch.zeros((n_ctrl,), dtype=torch.long, device="cpu").pin_memory()
        ctrl_gpu = torch.zeros((n_ctrl,), dtype=torch.long, device=self.device)
        pld_ctrl_gpu = ctrl_gpu[2 + B_eff :]
        # `[id_0 .. id_{K_eff-1}, conf_milli_0 .. conf_milli_{K_eff-1}, pos0_top5[0..4]]` in 1 single pinned D2H buffer!
        out_ids_gpu = torch.zeros((2 * K_eff + 5,), dtype=torch.long, device=self.device)
        out_ids_pin = torch.zeros((2 * K_eff + 5,), dtype=torch.long, device="cpu").pin_memory()

        plan: Dict[str, Any] = {
            "B_eff": B_eff,
            "K_eff": K_eff,
            "noise_emb": noise_emb,
            "pos_ids": pos_ids,
            "ctrl_pin": ctrl_pin,
            "ctrl_gpu": ctrl_gpu,
            "pld_ctrl_gpu": pld_ctrl_gpu,
            "out_ids_gpu": out_ids_gpu,
            "out_ids_pin": out_ids_pin,
            "graph": None,
        }

        safe_past = min(int(self.cur_seq_len), max(0, self.max_seq_cap - B_eff - 1))
        kv_snaps = [
            (
                self.k_bufs[i][:, :, safe_past : safe_past + B_eff, :].clone(),
                self.v_bufs[i][:, :, safe_past : safe_past + B_eff, :].clone(),
            )
            for i in range(self.num_layers)
        ]

        ctrl_gpu[0] = safe_past
        ctrl_gpu[1] = 1
        ctrl_gpu[2 : 2 + B_eff].copy_(
            torch.arange(safe_past, safe_past + B_eff, dtype=torch.long, device=self.device)
        )

        lm_head = self._get_lm_head()
        _get_dflash2_kernels(self.device)
        if hasattr(lm_head, "_bound_ready") and not getattr(lm_head, "_bound_ready", False):
            lm_head._init_cuda_launcher()

        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            self._run_width_plan_forward(plan)
        cap_stream.synchronize()

        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, pool=self._graph_pool, stream=cap_stream, capture_error_mode="thread_local"):
                self._run_width_plan_forward(plan)
        except RuntimeError:
            torch.cuda.synchronize(self.device)
            cap_stream = torch.cuda.Stream(device=self.device)
            cap_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(cap_stream):
                self._run_width_plan_forward(plan)
            cap_stream.synchronize()
            g = torch.cuda.CUDAGraph()
            fresh_pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(g, pool=fresh_pool, stream=cap_stream, capture_error_mode="thread_local"):
                self._run_width_plan_forward(plan)
            if not self._width_plans and not getattr(self, "_commit_plans", {}):
                self._graph_pool = fresh_pool
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

        for i, (ks, vs) in enumerate(kv_snaps):
            self.k_bufs[i][:, :, safe_past : safe_past + B_eff, :].copy_(ks)
            self.v_bufs[i][:, :, safe_past : safe_past + B_eff, :].copy_(vs)

        plan["graph"] = g
        self._width_plans[B_eff] = plan
        if B_eff == self.block_size:
            self._graph = g
            self._stat_noise_emb = noise_emb
            self._stat_pos_ids = pos_ids
            self._stat_ctrl_pin = ctrl_pin
            self._stat_ctrl_gpu = ctrl_gpu
            self._stat_pld_ctrl_gpu = pld_ctrl_gpu
            self._stat_out_ids_gpu = out_ids_gpu
            self._stat_out_ids_pin = out_ids_pin
        return plan

    def _capture_draft_graph(self) -> None:
        self._capture_draft_graph_for_width(self.block_size)

    def _apply_survival_tail_gate(
        self,
        ids: List[int],
        confs_milli: List[int],
        k_req: int,
    ) -> List[int]:
        """Prunes doomed low-survival tail draft tokens (snapping to warm target ladder widths `{5, 7, 9, 11}`)."""
        if k_req <= 5 or len(ids) <= 5 or len(confs_milli) < k_req:
            return ids[:k_req]
        min_cum = self.survival_min_cum
        min_tok = self.survival_min_tok_milli
        if min_cum <= 0.0 and min_tok <= 0:
            return ids[:k_req]
        cum_p = 1.0
        raw_keep = k_req
        for j in range(k_req):
            cm = int(confs_milli[j])
            cum_p *= max(0.001, min(1.0, float(cm) * 0.001))
            if j >= 5 and (cm < min_tok or cum_p < min_cum):
                raw_keep = j
                break
        if raw_keep >= k_req:
            return ids[:k_req]
        # Snap UP to even target block-width ladder `{6, 8, 10, 12}` -> `k_keep in {5, 7, 9, 11}` (0 new target graphs!)
        k_keep = min(k_req, max(5, ((raw_keep + 1) // 2) * 2 - 1))
        return ids[:k_keep]

    @torch.no_grad()
    def draft_block(
        self,
        anchor_tok_id: int,
        max_draft_tokens: Optional[int] = None,
        use_cuda_graph: bool = True,
        step0_bitmask_gpu: Optional[torch.Tensor] = None,
        pld_hint_ids: Optional[Sequence[int]] = None,
        pld_logit_bonus: float = 0.0,
        enable_survival_gate: bool = False,
    ) -> List[int]:
        """Drafts up to `block_size - 1` parallel continuation tokens in 1 width-matched CUDA-Graphed forward pass."""
        k_req = self.max_draft_tokens if max_draft_tokens is None else min(int(max_draft_tokens), self.max_draft_tokens)
        if k_req <= 0:
            return []

        is_all_causal = all(getattr(lyr, "is_causal", True) for lyr in self.layers)
        if is_all_causal:
            # Snap causal DFlash2 graph width tightly to `{4, 6, 8, 10, 12}` (`K_eff in {3, 5, 7, 9, 11}`) instead of always running `block_size=12`!
            k_bucket = min(self.max_draft_tokens, max(3, ((k_req + 1) // 2) * 2 - 1))
            B_eff = min(self.block_size, k_bucket + 1)
        else:
            B_eff = self.block_size
        K_eff = B_eff - 1

        self.ensure_kv_capacity(self.cur_seq_len + self.block_size + 16)
        mask_emb = self._ensure_mask_embed()

        pld_slice: List[int] = (
            [int(x) for x in pld_hint_ids[:K_eff]] if (pld_hint_ids and pld_logit_bonus > 0.0) else []
        )
        pld_len = len(pld_slice)
        pld_bonus_milli = int(round(float(pld_logit_bonus) * 1000.0)) if pld_len > 0 else 0

        can_graph = (
            use_cuda_graph
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.dtype == torch.bfloat16
        )
        if can_graph:
            plan = self._width_plans.get(B_eff)
            if plan is None:
                plan = self._capture_draft_graph_for_width(B_eff)
            assert self._done_event is not None
            assert self._stat_step0_bm_i32 is not None and self._stat_has_bm_i32 is not None

            if step0_bitmask_gpu is not None:
                bm_flat = step0_bitmask_gpu.view(-1)
                n_cp = min(int(self._stat_step0_bm_i32.numel()), int(bm_flat.numel()))
                if n_cp < int(self._stat_step0_bm_i32.numel()):
                    self._stat_step0_bm_i32.zero_()
                self._stat_step0_bm_i32[:n_cp].copy_(bm_flat[:n_cp].to(device=self.device, dtype=torch.int32))
                self._stat_has_bm_i32.fill_(1)
                self._bm_was_active = True
            elif self._bm_was_active:
                self._stat_has_bm_i32.zero_()
                self._bm_was_active = False

            noise_emb: torch.Tensor = plan["noise_emb"]
            ctrl_pin: torch.Tensor = plan["ctrl_pin"]
            ctrl_gpu: torch.Tensor = plan["ctrl_gpu"]
            out_ids_pin: torch.Tensor = plan["out_ids_pin"]
            g_w: torch.cuda.CUDAGraph = plan["graph"]

            if hasattr(self._get_embed_tokens(), "lookup_into_gpu"):
                self._lookup_embed_row_into(int(anchor_tok_id), noise_emb[:, :1, :])
            plen = int(self.cur_seq_len)
            padded_hints = pld_slice + [-1] * (K_eff - pld_len)
            pkt = [plen, int(anchor_tok_id), *[plen + j for j in range(B_eff)], pld_len, pld_bonus_milli, *padded_hints]
            ctrl_pin.copy_(torch.tensor(pkt, dtype=torch.long))
            ctrl_gpu.copy_(ctrl_pin, non_blocking=True)

            g_w.replay()
            self._done_event.record(torch.cuda.current_stream(self.device))
            self._done_event.synchronize()
            raw_out = [int(x) for x in out_ids_pin.tolist()]
            self._last_pos0_alts = raw_out[2 * K_eff : 2 * K_eff + 5]
            ids_out = raw_out[:k_req]
            if enable_survival_gate:
                return self._apply_survival_tail_gate(ids_out, raw_out[K_eff : K_eff + k_req], k_req)
            return ids_out

        # Eager execution path (CPU / bidirectional DFlash v1 / unit tests)
        B_eag = (k_req + 1) if is_all_causal else self.block_size
        K_eag = B_eag - 1
        noise = mask_emb.expand(1, B_eag, self.hidden_size).clone()
        self._lookup_embed_row_into(int(anchor_tok_id), noise[:, :1, :])
        plen = int(self.cur_seq_len)
        pos_ids = torch.arange(plen, plen + B_eag, dtype=torch.long, device=self.device).unsqueeze(0)
        past_i32 = torch.tensor([plen], dtype=torch.int32, device=self.device)
        cos_blk, sin_blk = self._compute_rope(pos_ids)
        h = noise
        for idx in range(self.num_layers):
            lyr: _DFlash2Layer = self.layers[idx]  # type: ignore[assignment]
            h = lyr.forward_block(h, cos_blk, sin_blk, self.k_bufs[idx], self.v_bufs[idx], past_i32)
        h_draft = self._rmsnorm(h[:, 1:, :], self.norm_w)
        logits = self._get_lm_head()(h_draft)
        anc_gpu = torch.tensor([int(anchor_tok_id)], dtype=torch.long, device=self.device)
        out_gpu = torch.empty((2 * K_eag,), dtype=torch.long, device=self.device)
        bm_eager = (
            step0_bitmask_gpu.view(-1).to(device=self.device, dtype=torch.int32)
            if step0_bitmask_gpu is not None
            else None
        )
        pld_eag_slice = pld_slice[:K_eag]
        pld_eag_len = len(pld_eag_slice)
        pld_eager = (
            torch.tensor(
                [pld_eag_len, pld_bonus_milli, *(pld_eag_slice + [-1] * (K_eag - pld_eag_len))],
                dtype=torch.long,
                device=self.device,
            )
            if pld_eag_len > 0
            else None
        )
        self._select_candidates_cuda_or_torch(
            h_draft, logits, anc_gpu, out_gpu, step0_bm_gpu_i32=bm_eager, pld_ctrl_gpu_i64=pld_eager
        )
        self._last_pos0_alts = [int(x) for x in torch.topk(logits[0, 0].float(), k=min(5, int(logits.shape[-1]))).indices.tolist()]
        raw_eag = [int(x) for x in out_gpu.tolist()]
        ids_eag = raw_eag[:k_req]
        if enable_survival_gate:
            return self._apply_survival_tail_gate(ids_eag, raw_eag[K_eag : K_eag + k_req], k_req)
        return ids_eag
