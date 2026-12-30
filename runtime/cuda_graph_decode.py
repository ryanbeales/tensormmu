"""Phase H1: Static-KV NVRTC Flash-Decoding + Full-Model & Piecewise Layer-Fused CUDA Graphs.

Eliminates the ~70-76 ms/token Windows WDDM Python/ATen/`ctypes` kernel launch wall on both
`Gemma-4-26B-A4B` and `Qwen3-Next-80B-A3B`:
  1. `static_kv_write_bf16_kernel` + `static_gqa_decode_split_kernel` / `reduce_kernel`:
     Zero-allocation static KV cache + Split-K online-softmax GQA Flash-Decoding (`D <= 512`,
     `1 <= M <= 8`, causal + sliding-window + custom `scaling`).
  2. Contiguous multi-layer GDN state slabs (`conv_slab`, `rec_slab`, `step_conv_slab`, `step_rec_slab`)
     with 1-launch speculative `O(1)` rollback across all 36 `Qwen3-Next` linear-attention layers.
  3. Automatic dual-mode CUDA Graph capture per token count `M` (`1 <= M <= 8`) in a shared memory pool:
     - `full_graph` (when `all_experts_mapped == True` or `core_only`, e.g. `Gemma-4-26B` L1+L2):
       1 single `CUDAGraph.replay()` per step for the entire 30-layer model + `lm_head` + `argmax`,
       with 0 intermediate CPU syncs!
     - `piecewise_graph` (when L3 `nvme_mmap` misses can occur, e.g. `Qwen3-Next-80B` `vm_paged`):
       Layer-fused graphs (`SharedMLP_l` overlapped on GPU with CPU pinned D2H check + `22.9 GB/s`
       pinned burst DMA, followed by fused `MoE_l + PreMoE_{l+1}`), cutting ~2,500 Python launches
       down to `2*L + 1` ~2.5-microsecond graph replays while preserving 100% `0.0-ulp` parity!
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from decompiler.hooks import resolve_decoder_layers
from runtime.moe_expert_tlb import MAX_FUSED_DECODE_TOKENS, SparseMoETLBExperts
from runtime.vmm_kv_cache import (
    DEFAULT_VMM_VIRTUAL_SEQ_CAP,
    CuVMMHeadedSlab,
    query_cuda_vmm_support,
)

NUM_KV_SPLITS = 64

_CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
_CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109
_CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
_CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
_CU_ACCESS_PROPERTY_NORMAL = 0
_CU_ACCESS_PROPERTY_STREAMING = 1
_CU_ACCESS_PROPERTY_PERSISTING = 2


class _CUaccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CUstreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CUaccessPolicyWindow),
        ("_pad", ctypes.c_byte * 64),
    ]


def configure_l2_persisting_window(
    device: torch.device,
    target_tensor: Optional[torch.Tensor],
    stream: Optional[torch.cuda.Stream] = None,
) -> int:
    """Pins `target_tensor` (e.g. 60 MiB FP32 GatedDeltaNet `rec_slab`) inside the GPU's on-die L2 SRAM (`~5 TB/s`).

    Pairs with PTX `ld.global.cs` (`L2::evict_first`) on streaming MoE expert pages so multi-GB per-step expert reads
    never evict recurrent state matrices across layers/steps. Returns pinned L2 byte capacity (`0` if unsupported/off).
    """
    if (
        target_tensor is None
        or not target_tensor.is_cuda
        or target_tensor.numel() <= 0
        or os.environ.get("TMMU_L2_PERSIST_GDN", "1").strip().lower() in ("0", "false", "no", "off")
    ):
        return 0
    try:
        from torch.cuda._utils import _get_gpu_runtime_library

        dev_idx = 0 if device.index is None else int(device.index)
        with torch.cuda.device(dev_idx):
            libcuda = _get_gpu_runtime_library()
            max_l2 = ctypes.c_int(0)
            rc0 = libcuda.cuDeviceGetAttribute(
                ctypes.byref(max_l2), _CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev_idx
            )
            if rc0 != 0 or max_l2.value <= 0:
                return 0
            max_win = ctypes.c_int(0)
            libcuda.cuDeviceGetAttribute(
                ctypes.byref(max_win), _CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, dev_idx
            )
            slab_bytes = int(target_tensor.numel() * target_tensor.element_size())
            win_bytes = min(slab_bytes, max_win.value) if max_win.value > 0 else slab_bytes
            if win_bytes <= 0:
                return 0
            persist_bytes = min(int(max_l2.value), win_bytes)
            libcuda.cuCtxSetLimit(_CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ctypes.c_size_t(int(max_l2.value)))

            eff_stream = stream if stream is not None else torch.cuda.current_stream(device)
            stream_h = getattr(eff_stream, "_as_parameter_", None) or ctypes.c_void_p(int(eff_stream.cuda_stream))
            attr = _CUstreamAttrValue()
            attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(target_tensor.data_ptr()))
            attr.accessPolicyWindow.num_bytes = ctypes.c_size_t(win_bytes)
            attr.accessPolicyWindow.hitRatio = max(0.01, min(1.0, float(persist_bytes) / float(win_bytes)))
            attr.accessPolicyWindow.hitProp = _CU_ACCESS_PROPERTY_PERSISTING
            attr.accessPolicyWindow.missProp = _CU_ACCESS_PROPERTY_STREAMING
            rc1 = libcuda.cuStreamSetAttribute(stream_h, _CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ctypes.byref(attr))
            return persist_bytes if rc1 == 0 else 0
    except Exception:
        return 0


def reset_l2_persisting_window(device: torch.device, stream: Optional[torch.cuda.Stream] = None) -> None:
    """Clears stream L2 access policy window and releases context persisting L2 reservation."""
    if not torch.cuda.is_available() or device.type != "cuda":
        return
    try:
        from torch.cuda._utils import _get_gpu_runtime_library

        dev_idx = 0 if device.index is None else int(device.index)
        with torch.cuda.device(dev_idx):
            libcuda = _get_gpu_runtime_library()
            eff_stream = stream if stream is not None else torch.cuda.current_stream(device)
            stream_h = getattr(eff_stream, "_as_parameter_", None) or ctypes.c_void_p(int(eff_stream.cuda_stream))
            attr = _CUstreamAttrValue()
            attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(0)
            attr.accessPolicyWindow.num_bytes = ctypes.c_size_t(0)
            attr.accessPolicyWindow.hitRatio = 0.0
            attr.accessPolicyWindow.hitProp = _CU_ACCESS_PROPERTY_NORMAL
            attr.accessPolicyWindow.missProp = _CU_ACCESS_PROPERTY_NORMAL
            libcuda.cuStreamSetAttribute(stream_h, _CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ctypes.byref(attr))
            if hasattr(libcuda, "cuCtxResetPersistingL2Cache"):
                libcuda.cuCtxResetPersistingL2Cache()
    except Exception:
        pass


def get_kv_cache_dtype() -> str:
    """Returns active GPU KV cache dtype: `'int8'` (default, ~2x savings), `'int4'` (`WHT32` ~3.6x savings), or `'bf16'`."""
    raw = os.environ.get("TMMU_KV_CACHE_DTYPE", "int8").strip().lower()
    if raw in ("bf16", "bfloat16", "fp16", "float16"):
        return "bf16"
    if raw in ("int4", "i4", "4", "int4_wht", "wht4"):
        return "int4"
    return "int8"

_STATIC_ATTN_CUDA_SRC = r"""
typedef unsigned short bf16_t;

__device__ __forceinline__ float bf16_to_f32(bf16_t u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    unsigned int x = __float_as_uint(f);
    unsigned int lsb = (x >> 16) & 1U;
    x += 0x7FFFU + lsb;
    return (bf16_t)(x >> 16);
}

extern "C" __global__ void static_kv_write_bf16_kernel(
    const bf16_t* __restrict__ k_new,     // [1, H_kv, M, D] contiguous
    const bf16_t* __restrict__ v_new,     // [1, H_kv, M, D] contiguous
    bf16_t* __restrict__ k_buf,           // [1, H_kv, max_seq, D] contiguous
    bf16_t* __restrict__ v_buf,           // [1, H_kv, max_seq, D] contiguous
    const int* __restrict__ past_len_ptr, // [1] GPU int32
    int H_kv,
    int M,
    int D,
    int max_seq
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = H_kv * M * D;
    if (idx >= total) return;

    const int d = idx % D;
    const int rem = idx / D;
    const int m = rem % M;
    const int kh = rem / M;

    const int dst_pos = (*past_len_ptr) + m;
    if (dst_pos < 0 || dst_pos >= max_seq) return;

    const long long dst_off = ((long long)kh * (long long)max_seq + (long long)dst_pos) * (long long)D + d;
    k_buf[dst_off] = k_new[idx];
    v_buf[dst_off] = v_new[idx];
}

// Split-K Online-Softmax GQA Flash-Decoding (`D <= 512`, `D % 32 == 0`, `1 <= M <= 8`)
// Grid: `(M * H_q, NUM_SPLITS, 1)`, Block: `128` (4 warps of 32 lanes)
extern "C" __global__ void static_gqa_decode_split_kernel(
    const bf16_t* __restrict__ q_bf16,      // [1, H_q, M, D] contiguous
    const bf16_t* __restrict__ k_buf,       // [1, H_kv, max_seq, D] contiguous
    const bf16_t* __restrict__ v_buf,       // [1, H_kv, max_seq, D] contiguous
    const int* __restrict__ past_len_ptr,   // [1] GPU int32
    float* __restrict__ partial_lse,        // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,        // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int sliding_window,
    float scaling,
    int is_causal,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;          // 0 .. M * H_q - 1
    const int split_id = blockIdx.y;        // 0 .. num_splits - 1
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;            // 0 .. 127
    const int lane = tid & 31;
    const int warp_id = tid >> 5;           // 0 .. 3
    const int e_per_lane = D >> 5;          // D / 32 <= 16

    const int past_len = *past_len_ptr;
    const int tree_main_len = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tree_main_len > 0 && m >= tree_main_len);
    const int q_pos = is_tree_alt ? (past_len + 1) : (past_len + m);
    int end_k = is_tree_alt ? (past_len + 2) : (is_causal ? (q_pos + 1) : (past_len + M));
    int start_k = 0;
    if (sliding_window > 0) {
        if (q_pos - sliding_window + 1 > 0) {
            start_k = q_pos - sliding_window + 1;
        }
        if (!is_causal && (q_pos + sliding_window) < end_k) {
            end_k = q_pos + sliding_window;
        }
    }
    const int total_k = end_k - start_k;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_begin = start_k + split_id * chunk;
    const int k_end = (k_begin + chunk < end_k) ? (k_begin + chunk) : end_k;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || k_begin >= k_end) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    // Load scaled query slice into registers (`q_bf16` layout: `[1, H_q, M, D]`)
    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling;
        } else {
            q_reg[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D;
    for (int kp = k_begin + warp_id; kp < k_end; kp += 4) {
        const int kp_eff = (is_tree_alt && kp == past_len + 1) ? (past_len + m) : kp;
        const long long kp_base = kv_head_base + (long long)kp_eff * (long long)D;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float kv = bf16_to_f32(__ldg(&k_buf[kp_base + lane + (i << 5)]));
                dot += q_reg[i] * kv;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float vv = bf16_to_f32(__ldg(&v_buf[kp_base + lane + (i << 5)]));
                acc_w[i] = acc_w[i] * exp_old + exp_cur * vv;
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}

extern "C" __global__ void static_gqa_decode_reduce_kernel(
    const float* __restrict__ partial_lse,  // [M * H_q, NUM_SPLITS]
    const float* __restrict__ partial_out,  // [M * H_q, NUM_SPLITS, D]
    bf16_t* __restrict__ out_bf16,          // [1, M, H_q, D] contiguous
    int total_qm,
    int D,
    int num_splits
) {
    const int qm_idx = blockIdx.x;
    if (qm_idx >= total_qm) return;
    const int tid = threadIdx.x;

    __shared__ float s_w[128];
    __shared__ float s_inv_sum;

    if (tid == 0) {
        const float* lse_row = partial_lse + qm_idx * num_splits;
        float mx = -1e30f;
        for (int s = 0; s < num_splits; ++s) {
            float v = lse_row[s];
            if (v > mx) mx = v;
        }
        float sum_w = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float v = lse_row[s];
            float w = (v > -1e29f) ? expf(v - mx) : 0.0f;
            s_w[s] = w;
            sum_w += w;
        }
        s_inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    }
    __syncthreads();

    const float inv_sum = s_inv_sum;
    const long long p_base = (long long)qm_idx * (long long)num_splits * (long long)D;
    const long long o_base = (long long)qm_idx * (long long)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w = s_w[s];
            if (w > 0.0f) {
                acc += w * partial_out[p_base + (long long)s * (long long)D + d];
            }
        }
        out_bf16[o_base + d] = f32_to_bf16(acc * inv_sum);
    }
}

// Symmetric per-(head, token) INT8 KV write (`D <= 512`, `D % 32 == 0`)
// Grid: `(H_kv * M, 1, 1)`, Block: `32` (1 warp per `(kh, m)` vector)
extern "C" __global__ void static_kv_write_int8_kernel(
    const bf16_t* __restrict__ k_new,     // [1, H_kv, M, D] contiguous
    const bf16_t* __restrict__ v_new,     // [1, H_kv, M, D] contiguous
    signed char* __restrict__ k_buf,      // [1, H_kv, max_seq, D] contiguous int8
    signed char* __restrict__ v_buf,      // [1, H_kv, max_seq, D] contiguous int8
    float* __restrict__ k_scale,          // [1, H_kv, max_seq] contiguous fp32
    float* __restrict__ v_scale,          // [1, H_kv, max_seq] contiguous fp32
    const int* __restrict__ past_len_ptr, // [1] GPU int32
    int H_kv,
    int M,
    int D,
    int max_seq
) {
    const int vec_idx = blockIdx.x;
    if (vec_idx >= H_kv * M) return;
    const int lane = threadIdx.x;
    const int m = vec_idx % M;
    const int kh = vec_idx / M;

    const int dst_pos = (*past_len_ptr) + m;
    if (dst_pos < 0 || dst_pos >= max_seq) return;

    const int e_per_lane = D >> 5;
    const long long src_base = (long long)vec_idx * (long long)D;
    const long long dst_base = ((long long)kh * (long long)max_seq + (long long)dst_pos) * (long long)D;

    float k_vals[16];
    float v_vals[16];
    float k_amax = 0.0f;
    float v_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            int d = lane + (i << 5);
            float kv = bf16_to_f32(k_new[src_base + d]);
            float vv = bf16_to_f32(v_new[src_base + d]);
            k_vals[i] = kv;
            v_vals[i] = vv;
            float ak = fabsf(kv);
            float av = fabsf(vv);
            if (ak > k_amax) k_amax = ak;
            if (av > v_amax) v_amax = av;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ok = __shfl_xor_sync(0xffffffffu, k_amax, mask);
        float ov = __shfl_xor_sync(0xffffffffu, v_amax, mask);
        if (ok > k_amax) k_amax = ok;
        if (ov > v_amax) v_amax = ov;
    }

    const float k_sc = fmaxf(k_amax * (1.0f / 127.0f), 1e-8f);
    const float v_sc = fmaxf(v_amax * (1.0f / 127.0f), 1e-8f);
    const float k_inv = 1.0f / k_sc;
    const float v_inv = 1.0f / v_sc;

    if (lane == 0) {
        const long long sc_off = (long long)kh * (long long)max_seq + (long long)dst_pos;
        k_scale[sc_off] = k_sc;
        v_scale[sc_off] = v_sc;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            int d = lane + (i << 5);
            int qk = __float2int_rn(fminf(fmaxf(k_vals[i] * k_inv, -127.0f), 127.0f));
            int qv = __float2int_rn(fminf(fmaxf(v_vals[i] * v_inv, -127.0f), 127.0f));
            k_buf[dst_base + d] = (signed char)qk;
            v_buf[dst_base + d] = (signed char)qv;
        }
    }
}

// Split-K Online-Softmax GQA Flash-Decoding with on-the-fly INT8 KV dequantization
// Grid: `(M * H_q, NUM_SPLITS, 1)`, Block: `128` (4 warps of 32 lanes)
extern "C" __global__ void static_gqa_decode_split_int8_kernel(
    const bf16_t* __restrict__ q_bf16,      // [1, H_q, M, D] contiguous
    const signed char* __restrict__ k_buf,  // [1, H_kv, max_seq, D] contiguous int8
    const signed char* __restrict__ v_buf,  // [1, H_kv, max_seq, D] contiguous int8
    const float* __restrict__ k_scale,      // [1, H_kv, max_seq] contiguous fp32
    const float* __restrict__ v_scale,      // [1, H_kv, max_seq] contiguous fp32
    const int* __restrict__ past_len_ptr,   // [1] GPU int32
    float* __restrict__ partial_lse,        // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,        // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int sliding_window,
    float scaling,
    int is_causal,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int e_per_lane = D >> 5;

    const int past_len = *past_len_ptr;
    const int tree_main_len = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tree_main_len > 0 && m >= tree_main_len);
    const int q_pos = is_tree_alt ? (past_len + 1) : (past_len + m);
    int end_k = is_tree_alt ? (past_len + 2) : (is_causal ? (q_pos + 1) : (past_len + M));
    int start_k = 0;
    if (sliding_window > 0) {
        if (q_pos - sliding_window + 1 > 0) {
            start_k = q_pos - sliding_window + 1;
        }
        if (!is_causal && (q_pos + sliding_window) < end_k) {
            end_k = q_pos + sliding_window;
        }
    }
    const int total_k = end_k - start_k;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_begin = start_k + split_id * chunk;
    const int k_end = (k_begin + chunk < end_k) ? (k_begin + chunk) : end_k;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || k_begin >= k_end) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling;
        } else {
            q_reg[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D;
    const long long sc_head_base = (long long)kh * (long long)max_seq;
    for (int kp = k_begin + warp_id; kp < k_end; kp += 4) {
        const int kp_eff = (is_tree_alt && kp == past_len + 1) ? (past_len + m) : kp;
        const long long kp_base = kv_head_base + (long long)kp_eff * (long long)D;
        const float ks = __ldg(&k_scale[sc_head_base + kp_eff]);
        const float vs = __ldg(&v_scale[sc_head_base + kp_eff]);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float kv = (float)(__ldg(&k_buf[kp_base + lane + (i << 5)]));
                dot += q_reg[i] * kv;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }
        dot *= ks;

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        const float exp_cur_v = exp_cur * vs;
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float vv = (float)(__ldg(&v_buf[kp_base + lane + (i << 5)]));
                acc_w[i] = acc_w[i] * exp_old + exp_cur_v * vv;
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}

// QSA (`Qwen4MoeTextQSAIndexer`) fused query RMSNorm+RoPE + block-compression update (`D_idx <= 256`, `D_idx % 32 == 0`)
// Grid: `(M * H_idx + 1, 1, 1)`, Block: `32` (1 warp per block)
extern "C" __global__ void qsa_prep_and_update_blocks_kernel(
    const bf16_t* __restrict__ qk_bf16,   // [1, M, (H_idx + 1) * D_idx] contiguous
    const bf16_t* __restrict__ cos_bf16,  // [1, M, rope_dim] contiguous
    const bf16_t* __restrict__ sin_bf16,  // [1, M, rope_dim] contiguous
    const bf16_t* __restrict__ q_ln_w,    // [D_idx] contiguous
    const bf16_t* __restrict__ k_ln_w,    // [D_idx] contiguous
    bf16_t* __restrict__ q_rot_out,       // [M, H_idx, D_idx] contiguous
    bf16_t* __restrict__ tail_row,        // [C, state_dim] contiguous
    bf16_t* __restrict__ step_window,     // [C + MAX_M, state_dim] contiguous
    bf16_t* __restrict__ block_keys,      // [max_blocks, D_idx] contiguous
    const int* __restrict__ past_len_ptr, // [1] GPU int32
    int M,
    int H_idx,
    int D_idx,
    int rope_dim,
    int C,
    int max_blocks,
    float q_eps,
    float k_eps
) {
    __shared__ float s_vec[256];
    const int lane = threadIdx.x;
    const int bid = blockIdx.x;
    const int qk_stride = (H_idx + 1) * D_idx;
    const int half_rope = rope_dim >> 1;

    if (bid < M * H_idx) {
        const int m = bid / H_idx;
        const int h = bid % H_idx;
        const bf16_t* q_src = qk_bf16 + (long long)m * qk_stride + (long long)h * D_idx;

        float sq_sum = 0.0f;
        for (int d = lane; d < D_idx; d += 32) {
            float xv = bf16_to_f32(q_src[d]);
            sq_sum += xv * xv;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, mask);
        }
        const float inv_rms = rsqrtf(sq_sum / (float)D_idx + q_eps);
        for (int d = lane; d < D_idx; d += 32) {
            float xn = bf16_to_f32(q_src[d]) * inv_rms * (1.0f + bf16_to_f32(q_ln_w[d]));
            s_vec[d] = bf16_to_f32(f32_to_bf16(xn));
        }
        __syncwarp();

        const bf16_t* cos_ptr = cos_bf16 + (long long)m * rope_dim;
        const bf16_t* sin_ptr = sin_bf16 + (long long)m * rope_dim;
        bf16_t* dst_ptr = q_rot_out + ((long long)m * H_idx + h) * D_idx;
        for (int d = lane; d < D_idx; d += 32) {
            float out_v;
            if (d < half_rope) {
                float p1 = bf16_to_f32(f32_to_bf16(s_vec[d] * bf16_to_f32(cos_ptr[d])));
                float p2 = bf16_to_f32(f32_to_bf16((-s_vec[d + half_rope]) * bf16_to_f32(sin_ptr[d])));
                out_v = p1 + p2;
            } else if (d < rope_dim) {
                float p1 = bf16_to_f32(f32_to_bf16(s_vec[d] * bf16_to_f32(cos_ptr[d])));
                float p2 = bf16_to_f32(f32_to_bf16(s_vec[d - half_rope] * bf16_to_f32(sin_ptr[d])));
                out_v = p1 + p2;
            } else {
                out_v = s_vec[d];
            }
            dst_ptr[d] = f32_to_bf16(out_v);
        }
        return;
    }

    if (bid == M * H_idx) {
        const int past_len = *past_len_ptr;
        const int tail_len = past_len % C;
        const int base_block = past_len / C;
        const int state_dim = D_idx + 2 * rope_dim;

        for (int s = 0; s < tail_len; ++s) {
            const long long row_off = (long long)s * state_dim;
            for (int col = lane; col < state_dim; col += 32) {
                step_window[row_off + col] = tail_row[row_off + col];
            }
        }
        for (int m = 0; m < M; ++m) {
            const long long dst_off = (long long)(tail_len + m) * state_dim;
            const bf16_t* k_src = qk_bf16 + (long long)m * qk_stride + (long long)H_idx * D_idx;
            const bf16_t* c_src = cos_bf16 + (long long)m * rope_dim;
            const bf16_t* s_src = sin_bf16 + (long long)m * rope_dim;
            for (int d = lane; d < D_idx; d += 32) {
                step_window[dst_off + d] = k_src[d];
            }
            for (int r = lane; r < rope_dim; r += 32) {
                step_window[dst_off + D_idx + r] = c_src[r];
                step_window[dst_off + D_idx + rope_dim + r] = s_src[r];
            }
        }
        __syncwarp();

        const int total_items = tail_len + M;
        const int n_new_blocks = total_items / C;
        const float inv_c = 1.0f / (float)C;

        for (int g = 0; g < n_new_blocks; ++g) {
            const int blk_idx = base_block + g;
            if (blk_idx >= 0 && blk_idx < max_blocks) {
                float sq_sum = 0.0f;
                for (int d = lane; d < D_idx; d += 32) {
                    float acc = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        acc += bf16_to_f32(step_window[(long long)(g * C + c) * state_dim + d]);
                    }
                    float km = bf16_to_f32(f32_to_bf16(acc * inv_c));
                    s_vec[d] = km;
                    sq_sum += km * km;
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, mask);
                }
                const float inv_rms = rsqrtf(sq_sum / (float)D_idx + k_eps);
                for (int d = lane; d < D_idx; d += 32) {
                    float kn = s_vec[d] * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]));
                    s_vec[d] = bf16_to_f32(f32_to_bf16(kn));
                }
                __syncwarp();

                const bf16_t* c_g0 = step_window + (long long)(g * C) * state_dim + D_idx;
                const bf16_t* s_g0 = c_g0 + rope_dim;
                bf16_t* bk_dst = block_keys + (long long)blk_idx * D_idx;
                for (int d = lane; d < D_idx; d += 32) {
                    float out_v;
                    if (d < half_rope) {
                        float p1 = bf16_to_f32(f32_to_bf16(s_vec[d] * bf16_to_f32(c_g0[d])));
                        float p2 = bf16_to_f32(f32_to_bf16((-s_vec[d + half_rope]) * bf16_to_f32(s_g0[d])));
                        out_v = p1 + p2;
                    } else if (d < rope_dim) {
                        float p1 = bf16_to_f32(f32_to_bf16(s_vec[d] * bf16_to_f32(c_g0[d])));
                        float p2 = bf16_to_f32(f32_to_bf16(s_vec[d - half_rope] * bf16_to_f32(s_g0[d])));
                        out_v = p1 + p2;
                    } else {
                        out_v = s_vec[d];
                    }
                    bk_dst[d] = f32_to_bf16(out_v);
                }
                __syncwarp();
            }
        }

        if (M == 1) {
            const int new_tail_len = total_items % C;
            const int start_slot = n_new_blocks * C;
            for (int s = 0; s < C; ++s) {
                const long long dst_off = (long long)s * state_dim;
                if (s < new_tail_len) {
                    const long long src_off = (long long)(start_slot + s) * state_dim;
                    for (int col = lane; col < state_dim; col += 32) {
                        tail_row[dst_off + col] = step_window[src_off + col];
                    }
                } else {
                    for (int col = lane; col < state_dim; col += 32) {
                        tail_row[dst_off + col] = (bf16_t)0;
                    }
                }
            }
        }
    }
}

// QSA compressed-block ReLU scoring (`D_idx <= 256`, `D_idx % 32 == 0`)
// Grid: `((max_blocks + 3) / 4, 1, 1)`, Block: `128` (4 warps, 1 block key per warp shared across M queries)
extern "C" __global__ void qsa_score_blocks_kernel(
    const bf16_t* __restrict__ q_rot_bf16, // [M, H_idx, D_idx] contiguous
    const bf16_t* __restrict__ block_keys, // [max_blocks, D_idx] contiguous
    const int* __restrict__ past_len_ptr,  // [1] GPU int32
    float* __restrict__ scores_out,        // [M, max_blocks] contiguous
    int M,
    int H_idx,
    int D_idx,
    int C,
    int max_blocks,
    float inv_sqrt_d,
    const int* __restrict__ tree_main_len_ptr
) {
    __shared__ float s_q[32][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int total_mh = M * H_idx;
    const bool use_smem = (total_mh <= 32 && D_idx <= 256);

    if (use_smem) {
        const int total_q = total_mh * D_idx;
        for (int idx = tid; idx < total_q; idx += 128) {
            const int mh = idx / D_idx;
            const int d = idx % D_idx;
            s_q[mh][d] = bf16_to_f32(q_rot_bf16[idx]);
        }
    }
    __syncthreads();

    const int b = blockIdx.x * 4 + warp_id;
    if (b >= max_blocks) return;

    const float neg_inf = __int_as_float(0xff800000u);
    const int past_len = *past_len_ptr;
    const int max_complete = (past_len + M) / C;
    if (b >= max_complete) {
        if (lane == 0) {
            for (int m = 0; m < M; ++m) {
                scores_out[(long long)m * max_blocks + b] = neg_inf;
            }
        }
        return;
    }

    const int e_per_lane = D_idx >> 5;
    const bf16_t* bk_ptr = block_keys + (long long)b * D_idx;
    float kf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < e_per_lane) {
            kf[i] = bf16_to_f32(__ldg(&bk_ptr[lane + (i << 5)]));
        } else {
            kf[i] = 0.0f;
        }
    }

    const int tml = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    for (int m = 0; m < M; ++m) {
        const int complete_m = (tml > 0 && m >= tml) ? (past_len / C) : ((past_len + m + 1) / C);
        if (b >= complete_m) {
            if (lane == 0) {
                scores_out[(long long)m * max_blocks + b] = neg_inf;
            }
            continue;
        }
        float sum_relu = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int mh = m * H_idx + h;
            float dot = 0.0f;
            if (use_smem) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < e_per_lane) {
                        dot += s_q[mh][lane + (i << 5)] * kf[i];
                    }
                }
            } else {
                const bf16_t* qr = q_rot_bf16 + (long long)mh * D_idx;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < e_per_lane) {
                        dot += bf16_to_f32(__ldg(&qr[lane + (i << 5)])) * kf[i];
                    }
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, mask);
            }
            if (dot > 0.0f) {
                sum_relu += dot;
            }
        }
        if (lane == 0) {
            scores_out[(long long)m * max_blocks + b] = sum_relu * inv_sqrt_d;
        }
    }
}

// QSA Sparse Split-K Online-Softmax GQA Flash-Decoding (`BF16` KV cache)
// Attends ONLY to `K_grp` selected `C`-token blocks + up to `C - 1` incomplete tail tokens!
extern "C" __global__ void static_qsa_gqa_decode_split_kernel(
    const bf16_t* __restrict__ q_bf16,        // [1, H_q, M, D] contiguous
    const bf16_t* __restrict__ k_buf,         // [1, H_kv, max_seq, D] contiguous
    const bf16_t* __restrict__ v_buf,         // [1, H_kv, max_seq, D] contiguous
    const long long* __restrict__ top_groups, // [M, K_grp] contiguous int64
    const float* __restrict__ top_vals,       // [M, K_grp] contiguous fp32
    const int* __restrict__ past_len_ptr,     // [1] GPU int32
    float* __restrict__ partial_lse,          // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,          // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int C,
    int K_grp,
    float scaling,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int e_per_lane = D >> 5;

    const int past_len = *past_len_ptr;
    const int tml = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tml > 0 && m >= tml);
    const int end_k = is_tree_alt ? (past_len + 2) : (past_len + m + 1);
    const int complete_groups = is_tree_alt ? (past_len / C) : (end_k / C);
    const int tail_start = complete_groups * C;
    const int tail_len = end_k - tail_start;
    const int grp_tokens = K_grp * C;
    const int total_v = grp_tokens + tail_len;
    const int chunk = (total_v + num_splits - 1) / num_splits;
    const int v_begin = split_id * chunk;
    const int v_end = (v_begin + chunk < total_v) ? (v_begin + chunk) : total_v;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || v_begin >= v_end || end_k <= 0) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling;
        } else {
            q_reg[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D;
    const long long tg_row_base = (long long)m * (long long)K_grp;
    for (int v = v_begin + warp_id; v < v_end; v += 4) {
        int kp;
        if (v < grp_tokens) {
            const int j = v / C;
            const int c_off = v % C;
            const float tv = __ldg(&top_vals[tg_row_base + j]);
            const long long g = __ldg(&top_groups[tg_row_base + j]);
            if (g < 0 || g >= (long long)complete_groups || !(tv > -1e29f)) {
                continue;
            }
            kp = (int)g * C + c_off;
        } else {
            kp = tail_start + (v - grp_tokens);
        }
        if (is_tree_alt && kp == past_len + 1) {
            kp = past_len + m;
        }
        if (kp < 0 || kp >= max_seq) continue;

        const long long kp_base = kv_head_base + (long long)kp * (long long)D;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float kv = bf16_to_f32(__ldg(&k_buf[kp_base + lane + (i << 5)]));
                dot += q_reg[i] * kv;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float vv = bf16_to_f32(__ldg(&v_buf[kp_base + lane + (i << 5)]));
                acc_w[i] = acc_w[i] * exp_old + exp_cur * vv;
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}

// QSA Sparse Split-K Online-Softmax GQA Flash-Decoding with on-the-fly INT8 KV dequantization
extern "C" __global__ void static_qsa_gqa_decode_split_int8_kernel(
    const bf16_t* __restrict__ q_bf16,        // [1, H_q, M, D] contiguous
    const signed char* __restrict__ k_buf,    // [1, H_kv, max_seq, D] contiguous int8
    const signed char* __restrict__ v_buf,    // [1, H_kv, max_seq, D] contiguous int8
    const float* __restrict__ k_scale,        // [1, H_kv, max_seq] contiguous fp32
    const float* __restrict__ v_scale,        // [1, H_kv, max_seq] contiguous fp32
    const long long* __restrict__ top_groups, // [M, K_grp] contiguous int64
    const float* __restrict__ top_vals,       // [M, K_grp] contiguous fp32
    const int* __restrict__ past_len_ptr,     // [1] GPU int32
    float* __restrict__ partial_lse,          // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,          // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int C,
    int K_grp,
    float scaling,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int e_per_lane = D >> 5;

    const int past_len = *past_len_ptr;
    const int tml = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tml > 0 && m >= tml);
    const int end_k = is_tree_alt ? (past_len + 2) : (past_len + m + 1);
    const int complete_groups = is_tree_alt ? (past_len / C) : (end_k / C);
    const int tail_start = complete_groups * C;
    const int tail_len = end_k - tail_start;
    const int grp_tokens = K_grp * C;
    const int total_v = grp_tokens + tail_len;
    const int chunk = (total_v + num_splits - 1) / num_splits;
    const int v_begin = split_id * chunk;
    const int v_end = (v_begin + chunk < total_v) ? (v_begin + chunk) : total_v;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || v_begin >= v_end || end_k <= 0) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling;
        } else {
            q_reg[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D;
    const long long sc_head_base = (long long)kh * (long long)max_seq;
    const long long tg_row_base = (long long)m * (long long)K_grp;
    for (int v = v_begin + warp_id; v < v_end; v += 4) {
        int kp;
        if (v < grp_tokens) {
            const int j = v / C;
            const int c_off = v % C;
            const float tv = __ldg(&top_vals[tg_row_base + j]);
            const long long g = __ldg(&top_groups[tg_row_base + j]);
            if (g < 0 || g >= (long long)complete_groups || !(tv > -1e29f)) {
                continue;
            }
            kp = (int)g * C + c_off;
        } else {
            kp = tail_start + (v - grp_tokens);
        }
        if (is_tree_alt && kp == past_len + 1) {
            kp = past_len + m;
        }
        if (kp < 0 || kp >= max_seq) continue;

        const long long kp_base = kv_head_base + (long long)kp * (long long)D;
        const float ks = __ldg(&k_scale[sc_head_base + kp]);
        const float vs = __ldg(&v_scale[sc_head_base + kp]);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float kv = (float)(__ldg(&k_buf[kp_base + lane + (i << 5)]));
                dot += q_reg[i] * kv;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }
        dot *= ks;

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        const float exp_cur_v = exp_cur * vs;
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < e_per_lane) {
                float vv = (float)(__ldg(&v_buf[kp_base + lane + (i << 5)]));
                acc_w[i] = acc_w[i] * exp_old + exp_cur_v * vv;
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}

// =============================================================================
// Orthogonal In-Register Warp Walsh-Hadamard (`WHT32`) INT4 KV Cache Kernels
// Eliminates channel-wise RoPE outliers in registers (`0` shared memory, `0` WHT ops
// inside the `O(past_len)` inner KV loop!) with per-32-group BF16 scales (~3.56x smaller than BF16).
// =============================================================================
__device__ __forceinline__ float rht32_sign_flip(float v, int lane, int blk_idx) {
    // Deterministic per-(block, lane) Rademacher `+-1` sign diagonal (`S^2 == I`) for full incoherence (`RHT32`)
    const unsigned int h = ((unsigned int)lane ^ ((unsigned int)blk_idx * 0x9E3779B9u)) * 0x85EBCA6Bu;
    const unsigned int sign_bit = (h ^ (h >> 16)) & 0x80000000u;
    return __uint_as_float(__float_as_uint(v) ^ sign_bit);
}

__device__ __forceinline__ float warp_wht32(float v, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (other - v) : (v + other);
    }
    return v * 0.17677669529663689f; // 1 / sqrt(32)
}

__device__ __forceinline__ float warp_rht32_fwd(float v, int lane, int blk_idx) {
    return warp_wht32(rht32_sign_flip(v, lane, blk_idx), lane);
}

__device__ __forceinline__ float warp_rht32_inv(float v, int lane, int blk_idx) {
    return rht32_sign_flip(warp_wht32(v, lane), lane, blk_idx);
}

// Grid: `(H_kv * M, 1, 1)`, Block: `32` (`D <= 512`, `D % 64 == 0`)
extern "C" __global__ void static_kv_write_int4_wht_kernel(
    const bf16_t* __restrict__ k_new,     // [1, H_kv, M, D] contiguous
    const bf16_t* __restrict__ v_new,     // [1, H_kv, M, D] contiguous
    unsigned char* __restrict__ k_buf,    // [1, H_kv, max_seq, D / 2] contiguous uint8
    unsigned char* __restrict__ v_buf,    // [1, H_kv, max_seq, D / 2] contiguous uint8
    bf16_t* __restrict__ k_scale,         // [1, H_kv, max_seq, D / 32] contiguous bf16
    bf16_t* __restrict__ v_scale,         // [1, H_kv, max_seq, D / 32] contiguous bf16
    const int* __restrict__ past_len_ptr, // [1] GPU int32
    int H_kv,
    int M,
    int D,
    int max_seq
) {
    const int vec_idx = blockIdx.x;
    if (vec_idx >= H_kv * M) return;
    const int lane = threadIdx.x;
    const int m = vec_idx % M;
    const int kh = vec_idx / M;

    const int dst_pos = (*past_len_ptr) + m;
    if (dst_pos < 0 || dst_pos >= max_seq) return;

    const int e_per_lane = D >> 5;
    const int n_pairs = D >> 6;
    const int D_half = D >> 1;
    const long long src_base = (long long)vec_idx * (long long)D;
    const long long dst_base = ((long long)kh * (long long)max_seq + (long long)dst_pos) * (long long)D_half;
    const long long sc_base = ((long long)kh * (long long)max_seq + (long long)dst_pos) * (long long)e_per_lane;

    unsigned char qk_reg[16];
    unsigned char qv_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            const int d = lane + (i << 5);
            float kv = warp_rht32_fwd(bf16_to_f32(k_new[src_base + d]), lane, i);
            float vv = warp_rht32_fwd(bf16_to_f32(v_new[src_base + d]), lane, i);
            float ak = fabsf(kv);
            float av = fabsf(vv);
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ok = __shfl_xor_sync(0xffffffffu, ak, mask);
                float ov = __shfl_xor_sync(0xffffffffu, av, mask);
                if (ok > ak) ak = ok;
                if (ov > av) av = ov;
            }
            // Full 16-level symmetric mid-riser `((q - 7.5f) * sc, q in 0..15)` + 3-point in-register warp MSE search!
            bf16_t best_ks_bf = f32_to_bf16(fmaxf(ak * (1.0f / 7.5f), 1e-8f));
            bf16_t best_vs_bf = f32_to_bf16(fmaxf(av * (1.0f / 7.5f), 1e-8f));
            float best_ke = 1e30f;
            float best_ve = 1e30f;
            int best_qk = 8;
            int best_qv = 8;
            const float alphas[3] = {0.86f, 0.93f, 1.00f};
            #pragma unroll
            for (int a_i = 0; a_i < 3; ++a_i) {
                const bf16_t cand_ks_bf = f32_to_bf16(fmaxf(ak * alphas[a_i] * (1.0f / 7.5f), 1e-8f));
                const float ks_f = fmaxf(bf16_to_f32(cand_ks_bf), 1e-8f);
                int qk_c = __float2int_rn(fminf(fmaxf(kv / ks_f + 7.5f, 0.0f), 15.0f));
                float dk = ((float)qk_c - 7.5f) * ks_f - kv;
                float ke = dk * dk;

                const bf16_t cand_vs_bf = f32_to_bf16(fmaxf(av * alphas[a_i] * (1.0f / 7.5f), 1e-8f));
                const float vs_f = fmaxf(bf16_to_f32(cand_vs_bf), 1e-8f);
                int qv_c = __float2int_rn(fminf(fmaxf(vv / vs_f + 7.5f, 0.0f), 15.0f));
                float dv = ((float)qv_c - 7.5f) * vs_f - vv;
                float ve = dv * dv;

                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    ke += __shfl_xor_sync(0xffffffffu, ke, mask);
                    ve += __shfl_xor_sync(0xffffffffu, ve, mask);
                }
                if (ke < best_ke) {
                    best_ke = ke;
                    best_ks_bf = cand_ks_bf;
                    best_qk = qk_c;
                }
                if (ve < best_ve) {
                    best_ve = ve;
                    best_vs_bf = cand_vs_bf;
                    best_qv = qv_c;
                }
            }
            if (lane == 0) {
                k_scale[sc_base + i] = best_ks_bf;
                v_scale[sc_base + i] = best_vs_bf;
            }
            qk_reg[i] = (unsigned char)best_qk;
            qv_reg[i] = (unsigned char)best_qv;
        } else {
            qk_reg[i] = 8u;
            qv_reg[i] = 8u;
        }
    }

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p < n_pairs) {
            k_buf[dst_base + (p << 5) + lane] = (unsigned char)((qk_reg[p << 1] & 0x0Fu) | ((qk_reg[(p << 1) + 1] & 0x0Fu) << 4));
            v_buf[dst_base + (p << 5) + lane] = (unsigned char)((qv_reg[p << 1] & 0x0Fu) | ((qv_reg[(p << 1) + 1] & 0x0Fu) << 4));
        }
    }
}

// Dequantizes `INT4-WHT32` `(q_u8 [1, H_kv, L, D/2], scale_bf16 [1, H_kv, L, D/32])` -> `out_bf16 [1, H_kv, L, D]`
extern "C" __global__ void dequant_kv_int4_wht_bf16_kernel(
    const unsigned char* __restrict__ q_buf,
    const bf16_t* __restrict__ sc_buf,
    bf16_t* __restrict__ out_bf16,
    int total_vecs,
    int D
) {
    const int vec_idx = blockIdx.x;
    if (vec_idx >= total_vecs) return;
    const int lane = threadIdx.x;
    const int e_per_lane = D >> 5;
    const int n_pairs = D >> 6;
    const int D_half = D >> 1;

    const long long q_base = (long long)vec_idx * (long long)D_half;
    const long long s_base = (long long)vec_idx * (long long)e_per_lane;
    const long long o_base = (long long)vec_idx * (long long)D;

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (p < n_pairs) {
            const unsigned char qb = __ldg(&q_buf[q_base + (p << 5) + lane]);
            const float s0 = bf16_to_f32(__ldg(&sc_buf[s_base + (p << 1)]));
            const float s1 = bf16_to_f32(__ldg(&sc_buf[s_base + (p << 1) + 1]));
            float v0 = warp_rht32_inv(((float)(qb & 0x0Fu) - 7.5f) * s0, lane, p << 1);
            float v1 = warp_rht32_inv(((float)(qb >> 4) - 7.5f) * s1, lane, (p << 1) + 1);
            out_bf16[o_base + ((p << 1) << 5) + lane] = f32_to_bf16(v0);
            out_bf16[o_base + (((p << 1) + 1) << 5) + lane] = f32_to_bf16(v1);
        }
    }
}

// Split-K Online-Softmax GQA Flash-Decoding in `WHT32` Hadamard Domain (`INT4` KV)
extern "C" __global__ void static_gqa_decode_split_int4_wht_kernel(
    const bf16_t* __restrict__ q_bf16,       // [1, H_q, M, D] contiguous
    const unsigned char* __restrict__ k_buf, // [1, H_kv, max_seq, D / 2] contiguous uint8
    const unsigned char* __restrict__ v_buf, // [1, H_kv, max_seq, D / 2] contiguous uint8
    const bf16_t* __restrict__ k_scale,      // [1, H_kv, max_seq, D / 32] contiguous bf16
    const bf16_t* __restrict__ v_scale,      // [1, H_kv, max_seq, D / 32] contiguous bf16
    const int* __restrict__ past_len_ptr,    // [1] GPU int32
    float* __restrict__ partial_lse,         // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,         // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int sliding_window,
    float scaling,
    int is_causal,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int e_per_lane = D >> 5;
    const int n_pairs = D >> 6;
    const int D_half = D >> 1;

    const int past_len = *past_len_ptr;
    const int tree_main_len = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tree_main_len > 0 && m >= tree_main_len);
    const int q_pos = is_tree_alt ? (past_len + 1) : (past_len + m);
    int end_k = is_tree_alt ? (past_len + 2) : (is_causal ? (q_pos + 1) : (past_len + M));
    int start_k = 0;
    if (sliding_window > 0) {
        if (q_pos - sliding_window + 1 > 0) {
            start_k = q_pos - sliding_window + 1;
        }
        if (!is_causal && (q_pos + sliding_window) < end_k) {
            end_k = q_pos + sliding_window;
        }
    }
    const int total_k = end_k - start_k;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_begin = start_k + split_id * chunk;
    const int k_end = (k_begin + chunk < end_k) ? (k_begin + chunk) : end_k;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || k_begin >= k_end) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    // Rotate query once into WHT32 space (`<H q, H k> == <q, k>`)
    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = warp_rht32_fwd(bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling, lane, i);
        } else {
            q_reg[i] = 0.0f;
        }
    }

    // Pre-multiply q_reg by -7.5f sum? Even better: keep q_reg[i] and fold -7.5f via 1 uniform scale FMA!
    float q_neg75_sum[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            float qs = q_reg[i];
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                qs += __shfl_xor_sync(0xffffffffu, qs, mask);
            }
            q_neg75_sum[i] = (-7.5f / 32.0f) * qs;
        } else {
            q_neg75_sum[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float vs_acc[16];
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vs_acc[i] = 0.0f;
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D_half;
    const long long sc_head_base = (long long)kh * (long long)max_seq * (long long)e_per_lane;
    for (int kp = k_begin + warp_id; kp < k_end; kp += 4) {
        const int kp_eff = (is_tree_alt && kp == past_len + 1) ? (past_len + m) : kp;
        const long long kp_base = kv_head_base + (long long)kp_eff * (long long)D_half;
        const unsigned int* ks_u32 = reinterpret_cast<const unsigned int*>(k_scale + sc_head_base + (long long)kp_eff * (long long)e_per_lane);
        const unsigned int* vs_u32 = reinterpret_cast<const unsigned int*>(v_scale + sc_head_base + (long long)kp_eff * (long long)e_per_lane);
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < n_pairs) {
                const unsigned char kb = __ldg(&k_buf[kp_base + (p << 5) + lane]);
                const unsigned int ksp = __ldg(&ks_u32[p]);
                const float ks0 = bf16_to_f32((bf16_t)(ksp & 0xFFFFu));
                const float ks1 = bf16_to_f32((bf16_t)(ksp >> 16));
                dot = fmaf(ks0, fmaf(q_reg[p << 1], (float)(kb & 0x0Fu), q_neg75_sum[p << 1]), dot);
                dot = fmaf(ks1, fmaf(q_reg[(p << 1) + 1], (float)(kb >> 4), q_neg75_sum[(p << 1) + 1]), dot);
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < n_pairs) {
                const unsigned char vb = __ldg(&v_buf[kp_base + (p << 5) + lane]);
                const unsigned int vsp = __ldg(&vs_u32[p]);
                const float vs0 = bf16_to_f32((bf16_t)(vsp & 0xFFFFu)) * exp_cur;
                const float vs1 = bf16_to_f32((bf16_t)(vsp >> 16)) * exp_cur;
                vs_acc[p << 1] = fmaf(1.0f, vs0, vs_acc[p << 1] * exp_old);
                vs_acc[(p << 1) + 1] = fmaf(1.0f, vs1, vs_acc[(p << 1) + 1] * exp_old);
                acc_w[p << 1] = fmaf(vs0, (float)(vb & 0x0Fu), acc_w[p << 1] * exp_old);
                acc_w[(p << 1) + 1] = fmaf(vs1, (float)(vb >> 4), acc_w[(p << 1) + 1] * exp_old);
            }
        }
        m_w = m_new;
    }

    // Subtract deferred 7.5 zero-point once per split and inverse-RHT32 back into native value space!
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            acc_w[i] = warp_rht32_inv(acc_w[i] - 7.5f * vs_acc[i], lane, i);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}

// QSA Sparse Split-K Online-Softmax GQA Flash-Decoding in `WHT32` Hadamard Domain (`INT4` KV)
extern "C" __global__ void static_qsa_gqa_decode_split_int4_wht_kernel(
    const bf16_t* __restrict__ q_bf16,        // [1, H_q, M, D] contiguous
    const unsigned char* __restrict__ k_buf,  // [1, H_kv, max_seq, D / 2] contiguous uint8
    const unsigned char* __restrict__ v_buf,  // [1, H_kv, max_seq, D / 2] contiguous uint8
    const bf16_t* __restrict__ k_scale,       // [1, H_kv, max_seq, D / 32] contiguous bf16
    const bf16_t* __restrict__ v_scale,       // [1, H_kv, max_seq, D / 32] contiguous bf16
    const long long* __restrict__ top_groups, // [M, K_grp] contiguous int64
    const float* __restrict__ top_vals,       // [M, K_grp] contiguous fp32
    const int* __restrict__ past_len_ptr,     // [1] GPU int32
    float* __restrict__ partial_lse,          // [M * H_q, NUM_SPLITS]
    float* __restrict__ partial_out,          // [M * H_q, NUM_SPLITS, D]
    int H_q,
    int H_kv,
    int M,
    int D,
    int max_seq,
    int num_splits,
    int C,
    int K_grp,
    float scaling,
    const int* __restrict__ tree_main_len_ptr
) {
    const int qm_idx = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = qm_idx / H_q;
    const int qh = qm_idx % H_q;
    const int n_rep = H_q / H_kv;
    const int kh = qh / n_rep;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int e_per_lane = D >> 5;
    const int n_pairs = D >> 6;
    const int D_half = D >> 1;

    const int past_len = *past_len_ptr;
    const int tml = (tree_main_len_ptr != nullptr) ? (*tree_main_len_ptr) : 0;
    const bool is_tree_alt = (tml > 0 && m >= tml);
    const int end_k = is_tree_alt ? (past_len + 2) : (past_len + m + 1);
    const int complete_groups = is_tree_alt ? (past_len / C) : (end_k / C);
    const int tail_start = complete_groups * C;
    const int tail_len = end_k - tail_start;
    const int grp_tokens = K_grp * C;
    const int total_v = grp_tokens + tail_len;
    const int chunk = (total_v + num_splits - 1) / num_splits;
    const int v_begin = split_id * chunk;
    const int v_end = (v_begin + chunk < total_v) ? (v_begin + chunk) : total_v;

    const int split_linear = qm_idx * num_splits + split_id;
    if (chunk <= 0 || v_begin >= v_end || end_k <= 0) {
        if (tid == 0) {
            partial_lse[split_linear] = -1e30f;
        }
        return;
    }

    float q_reg[16];
    const long long q_base = ((long long)qh * (long long)M + (long long)m) * (long long)D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            q_reg[i] = warp_rht32_fwd(bf16_to_f32(q_bf16[q_base + lane + (i << 5)]) * scaling, lane, i);
        } else {
            q_reg[i] = 0.0f;
        }
    }

    float q_neg75_sum[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            float qs = q_reg[i];
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                qs += __shfl_xor_sync(0xffffffffu, qs, mask);
            }
            q_neg75_sum[i] = (-7.5f / 32.0f) * qs;
        } else {
            q_neg75_sum[i] = 0.0f;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float vs_acc[16];
    float acc_w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vs_acc[i] = 0.0f;
        acc_w[i] = 0.0f;
    }

    const long long kv_head_base = (long long)kh * (long long)max_seq * (long long)D_half;
    const long long sc_head_base = (long long)kh * (long long)max_seq * (long long)e_per_lane;
    const long long tg_row_base = (long long)m * (long long)K_grp;
    for (int v = v_begin + warp_id; v < v_end; v += 4) {
        int kp;
        if (v < grp_tokens) {
            const int j = v / C;
            const int c_off = v % C;
            const float tv = __ldg(&top_vals[tg_row_base + j]);
            const long long g = __ldg(&top_groups[tg_row_base + j]);
            if (g < 0 || g >= (long long)complete_groups || !(tv > -1e29f)) {
                continue;
            }
            kp = (int)g * C + c_off;
        } else {
            kp = tail_start + (v - grp_tokens);
        }
        if (is_tree_alt && kp == past_len + 1) {
            kp = past_len + m;
        }
        if (kp < 0 || kp >= max_seq) continue;

        const long long kp_base = kv_head_base + (long long)kp * (long long)D_half;
        const unsigned int* ks_u32 = reinterpret_cast<const unsigned int*>(k_scale + sc_head_base + (long long)kp * (long long)e_per_lane);
        const unsigned int* vs_u32 = reinterpret_cast<const unsigned int*>(v_scale + sc_head_base + (long long)kp * (long long)e_per_lane);
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < n_pairs) {
                const unsigned char kb = __ldg(&k_buf[kp_base + (p << 5) + lane]);
                const unsigned int ksp = __ldg(&ks_u32[p]);
                const float ks0 = bf16_to_f32((bf16_t)(ksp & 0xFFFFu));
                const float ks1 = bf16_to_f32((bf16_t)(ksp >> 16));
                dot = fmaf(ks0, fmaf(q_reg[p << 1], (float)(kb & 0x0Fu), q_neg75_sum[p << 1]), dot);
                dot = fmaf(ks1, fmaf(q_reg[(p << 1) + 1], (float)(kb >> 4), q_neg75_sum[(p << 1) + 1]), dot);
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        }

        const float m_new = fmaxf(m_w, dot);
        const float exp_old = (m_w <= -1e29f) ? 0.0f : expf(m_w - m_new);
        const float exp_cur = expf(dot - m_new);
        l_w = l_w * exp_old + exp_cur;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            if (p < n_pairs) {
                const unsigned char vb = __ldg(&v_buf[kp_base + (p << 5) + lane]);
                const unsigned int vsp = __ldg(&vs_u32[p]);
                const float vs0 = bf16_to_f32((bf16_t)(vsp & 0xFFFFu)) * exp_cur;
                const float vs1 = bf16_to_f32((bf16_t)(vsp >> 16)) * exp_cur;
                vs_acc[p << 1] = fmaf(1.0f, vs0, vs_acc[p << 1] * exp_old);
                vs_acc[(p << 1) + 1] = fmaf(1.0f, vs1, vs_acc[(p << 1) + 1] * exp_old);
                acc_w[p << 1] = fmaf(vs0, (float)(vb & 0x0Fu), acc_w[p << 1] * exp_old);
                acc_w[(p << 1) + 1] = fmaf(vs1, (float)(vb >> 4), acc_w[(p << 1) + 1] * exp_old);
            }
        }
        m_w = m_new;
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            acc_w[i] = warp_rht32_inv(acc_w[i] - 7.5f * vs_acc[i], lane, i);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][512];
    __shared__ float s_m_blk;
    __shared__ float s_w[4];
    __shared__ float s_inv_l;

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < e_per_lane) {
            s_acc[warp_id][lane + (i << 5)] = acc_w[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_blk) {
                m_blk = s_m[w];
            }
        }
        s_m_blk = m_blk;
        if (m_blk <= -1e29f) {
            partial_lse[split_linear] = -1e30f;
            s_inv_l = 0.0f;
            for (int w = 0; w < 4; ++w) s_w[w] = 0.0f;
        } else {
            float l_tot = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_blk) : 0.0f;
                s_w[w] = sc;
                l_tot += s_l[w] * sc;
            }
            partial_lse[split_linear] = m_blk + logf(fmaxf(l_tot, 1e-30f));
            s_inv_l = 1.0f / fmaxf(l_tot, 1e-30f);
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l > 0.0f) {
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
        const long long out_base = (long long)split_linear * (long long)D;
        for (int d = tid; d < D; d += 128) {
            float sum_v = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
            partial_out[out_base + d] = sum_v * inv_l;
        }
    }
}
"""

_COMPILED_STATIC_ATTN: Dict[int, Dict[str, Any]] = {}
_STATIC_ATTN_WS: Dict[int, Dict[str, torch.Tensor]] = {}


def _get_static_attn_kernels(device: torch.device) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx in _COMPILED_STATIC_ATTN:
        return _COMPILED_STATIC_ATTN[dev_idx]

    from torch.cuda._utils import _cuda_load_module
    from runtime.nvrtc_utils import compile_nvrtc_binary

    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(
            dev_idx, _STATIC_ATTN_CUDA_SRC, b"static_attn_decode.cu", use_fast_math=False
        )

        kd = _cuda_load_module(
            mod_bin,
            [
                "static_kv_write_bf16_kernel",
                "static_gqa_decode_split_kernel",
                "static_gqa_decode_reduce_kernel",
                "static_kv_write_int8_kernel",
                "static_gqa_decode_split_int8_kernel",
                "qsa_prep_and_update_blocks_kernel",
                "qsa_score_blocks_kernel",
                "static_qsa_gqa_decode_split_kernel",
                "static_qsa_gqa_decode_split_int8_kernel",
                "static_kv_write_int4_wht_kernel",
                "dequant_kv_int4_wht_bf16_kernel",
                "static_gqa_decode_split_int4_wht_kernel",
                "static_qsa_gqa_decode_split_int4_wht_kernel",
            ],
        )
        kd["libcuda"] = libcuda

    _COMPILED_STATIC_ATTN[dev_idx] = kd
    return kd


def _get_static_attn_workspace(device: torch.device, max_qm: int = 256, max_d: int = 512) -> Dict[str, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    ws = _STATIC_ATTN_WS.get(dev_idx)
    if (
        ws is not None
        and int(ws["lse"].shape[0]) >= max_qm
        and int(ws["out"].shape[2]) >= max_d
    ):
        return ws
    q_cap = max(256, int(max_qm))
    d_cap = max(512, int(max_d))
    ws = {
        "lse": torch.empty((q_cap, NUM_KV_SPLITS), dtype=torch.float32, device=device),
        "out": torch.empty((q_cap, NUM_KV_SPLITS, d_cap), dtype=torch.float32, device=device),
    }
    _STATIC_ATTN_WS[dev_idx] = ws
    return ws


def write_kv_pair_int4_wht_cuda(
    k_src_bf16: torch.Tensor,
    v_src_bf16: torch.Tensor,
    k_buf_u8: torch.Tensor,
    v_buf_u8: torch.Tensor,
    k_scale_bf16: torch.Tensor,
    v_scale_bf16: torch.Tensor,
    start_pos: int = 0,
) -> None:
    """Zero-allocation NVRTC `WHT32` INT4 quantization of `(k_src_bf16, v_src_bf16)` `[1, H_kv, L, D]` into KV buffers."""
    dev = k_buf_u8.device
    k_c = k_src_bf16.to(device=dev, dtype=torch.bfloat16).contiguous()
    v_c = v_src_bf16.to(device=dev, dtype=torch.bfloat16).contiguous()
    _, H_kv, L, D = k_c.shape
    if L <= 0:
        return
    assert D <= 512 and (D % 64) == 0, f"INT4-WHT KV requires D <= 512 and D % 64 == 0, got D={D}"
    max_seq = int(k_buf_u8.shape[2])
    past_gpu = torch.tensor([int(start_pos)], dtype=torch.int32, device=dev)
    kd = _get_static_attn_kernels(dev)
    libcuda = kd["libcuda"]
    stream_h = torch.cuda.current_stream(dev)._as_parameter_

    p_kn = ctypes.c_void_p(k_c.data_ptr())
    p_vn = ctypes.c_void_p(v_c.data_ptr())
    p_kb = ctypes.c_void_p(k_buf_u8.data_ptr())
    p_vb = ctypes.c_void_p(v_buf_u8.data_ptr())
    p_ks = ctypes.c_void_p(k_scale_bf16.data_ptr())
    p_vs = ctypes.c_void_p(v_scale_bf16.data_ptr())
    p_pl = ctypes.c_void_p(past_gpu.data_ptr())
    c_Hkv = ctypes.c_int(H_kv)
    c_L = ctypes.c_int(L)
    c_D = ctypes.c_int(D)
    c_mseq = ctypes.c_int(max_seq)
    args = (ctypes.c_void_p * 11)(
        ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_ks), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_vs), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_L), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
    )
    rc = libcuda.cuLaunchKernel(
        kd["static_kv_write_int4_wht_kernel"].func,
        H_kv * L, 1, 1,
        32, 1, 1,
        0,
        stream_h,
        args,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"static_kv_write_int4_wht_kernel batch write failed with CUDA error {rc}")


def dequantize_kv_int4_wht_cuda(
    q_u8: torch.Tensor,
    scale_bf16: torch.Tensor,
    target_dev: torch.device,
    orig_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantizes `INT4-WHT32` `(q_u8 [B, H_kv, L, D/2], scale_bf16 [B, H_kv, L, D/32])` back to `[B, H_kv, L, D]`."""
    q_g = q_u8.to(device=target_dev, dtype=torch.uint8).contiguous()
    s_g = scale_bf16.to(device=target_dev, dtype=torch.bfloat16).contiguous()
    B, H_kv, L, D_half = q_g.shape
    D = D_half * 2
    total_vecs = B * H_kv * L
    out_bf = torch.empty((B, H_kv, L, D), dtype=torch.bfloat16, device=target_dev)
    if total_vecs <= 0:
        return out_bf.to(dtype=orig_dtype)
    kd = _get_static_attn_kernels(target_dev)
    libcuda = kd["libcuda"]
    stream_h = torch.cuda.current_stream(target_dev)._as_parameter_
    p_q = ctypes.c_void_p(q_g.data_ptr())
    p_s = ctypes.c_void_p(s_g.data_ptr())
    p_o = ctypes.c_void_p(out_bf.data_ptr())
    c_tv = ctypes.c_int(total_vecs)
    c_d = ctypes.c_int(D)
    args = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_tv), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
    )
    rc = libcuda.cuLaunchKernel(
        kd["dequant_kv_int4_wht_bf16_kernel"].func,
        total_vecs, 1, 1,
        32, 1, 1,
        0,
        stream_h,
        args,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"dequant_kv_int4_wht_bf16_kernel failed with CUDA error {rc}")
    return out_bf if orig_dtype == torch.bfloat16 else out_bf.to(dtype=orig_dtype)


def static_kv_write_and_gqa_decode_cuda(
    query_states: torch.Tensor,
    key_states: Optional[torch.Tensor],
    value_states: Optional[torch.Tensor],
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    past_len_gpu_i32: torch.Tensor,
    scaling: float,
    sliding_window: int = 0,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    skip_kv_write: bool = False,
    is_causal: bool = True,
    tree_main_len_gpu_i32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Writes `(key_states, value_states)` into `(k_buf, v_buf)` (unless `skip_kv_write=True`) and computes GQA `[1, M, H_q, D]`.

    When `k_buf.dtype == torch.int8` (and `k_scale`/`v_scale` FP32 buffers are provided), quantizes
    new KV vectors symmetrically per `(head, token)` into INT8 and dequantizes on-the-fly during Split-K GQA.
    """
    dev = query_states.device
    q_c = query_states if query_states.is_contiguous() else query_states.contiguous()

    _, H_q, M, D = q_c.shape
    H_kv = int(k_buf.shape[1])
    max_seq = int(k_buf.shape[2])
    total_qm = M * H_q
    use_int8 = (k_buf.dtype == torch.int8)
    use_int4 = (k_buf.dtype == torch.uint8)

    ws = _get_static_attn_workspace(dev, max_qm=total_qm, max_d=D)
    kd = _get_static_attn_kernels(dev)
    libcuda = kd["libcuda"]
    stream_h = torch.cuda.current_stream(dev)._as_parameter_

    p_kb = ctypes.c_void_p(k_buf.data_ptr())
    p_vb = ctypes.c_void_p(v_buf.data_ptr())
    p_pl = ctypes.c_void_p(past_len_gpu_i32.data_ptr())
    c_Hkv = ctypes.c_int(H_kv)
    c_M = ctypes.c_int(M)
    c_D = ctypes.c_int(D)
    c_mseq = ctypes.c_int(max_seq)
    if use_int8 or use_int4:
        assert k_scale is not None and v_scale is not None
        p_ks = ctypes.c_void_p(k_scale.data_ptr())
        p_vs = ctypes.c_void_p(v_scale.data_ptr())

    # 1. Write new KV positions `[past_len .. past_len + M - 1]` (skipped for Gemma 4 shared-KV layers)
    if not skip_kv_write:
        assert key_states is not None and value_states is not None
        k_c = key_states if key_states.is_contiguous() else key_states.contiguous()
        v_c = value_states if value_states.is_contiguous() else value_states.contiguous()
        p_kn = ctypes.c_void_p(k_c.data_ptr())
        p_vn = ctypes.c_void_p(v_c.data_ptr())
        if use_int8 or use_int4:
            w_args = (ctypes.c_void_p * 11)(
                ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_ks), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_vs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            )
            wk_name = "static_kv_write_int4_wht_kernel" if use_int4 else "static_kv_write_int8_kernel"
            res = libcuda.cuLaunchKernel(
                kd[wk_name].func,
                H_kv * M, 1, 1,
                32, 1, 1,
                0,
                stream_h,
                w_args,
                None,
            )
            if res != 0:
                raise RuntimeError(f"{wk_name} failed with CUDA error {res}")
        else:
            w_args = (ctypes.c_void_p * 9)(
                ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            )
            tot_kv = H_kv * M * D
            res = libcuda.cuLaunchKernel(
                kd["static_kv_write_bf16_kernel"].func,
                (tot_kv + 255) // 256, 1, 1,
                256, 1, 1,
                0,
                stream_h,
                w_args,
                None,
            )
            if res != 0:
                raise RuntimeError(f"static_kv_write_bf16_kernel failed with CUDA error {res}")

    # 2. Split-K Online-Softmax GQA
    p_q = ctypes.c_void_p(q_c.data_ptr())
    p_lse = ctypes.c_void_p(ws["lse"].data_ptr())
    p_pout = ctypes.c_void_p(ws["out"].data_ptr())
    c_Hq = ctypes.c_int(H_q)
    c_splits = ctypes.c_int(NUM_KV_SPLITS)
    c_sw = ctypes.c_int(int(sliding_window) if sliding_window else 0)
    c_sc = ctypes.c_float(float(scaling))
    c_ic = ctypes.c_int(1 if is_causal else 0)
    p_tml = ctypes.c_void_p(tree_main_len_gpu_i32.data_ptr() if tree_main_len_gpu_i32 is not None else 0)

    if use_int8 or use_int4:
        s_args = (ctypes.c_void_p * 18)(
            ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_ks), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sw), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ic), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tml), ctypes.c_void_p),
        )
        sk_name = "static_gqa_decode_split_int4_wht_kernel" if use_int4 else "static_gqa_decode_split_int8_kernel"
        res = libcuda.cuLaunchKernel(
            kd[sk_name].func,
            total_qm, NUM_KV_SPLITS, 1,
            128, 1, 1,
            0,
            stream_h,
            s_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"{sk_name} failed with CUDA error {res}")
    else:
        s_args = (ctypes.c_void_p * 16)(
            ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sw), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ic), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tml), ctypes.c_void_p),
        )
        res = libcuda.cuLaunchKernel(
            kd["static_gqa_decode_split_kernel"].func,
            total_qm, NUM_KV_SPLITS, 1,
            128, 1, 1,
            0,
            stream_h,
            s_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"static_gqa_decode_split_kernel failed with CUDA error {res}")

    # 3. Reduce splits -> `[1, M, H_q, D]` BF16
    out_bf16 = torch.empty((1, M, H_q, D), dtype=torch.bfloat16, device=dev)
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_tqm = ctypes.c_int(total_qm)
    r_args = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_tqm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
    )
    res = libcuda.cuLaunchKernel(
        kd["static_gqa_decode_reduce_kernel"].func,
        total_qm, 1, 1,
        256, 1, 1,
        0,
        stream_h,
        r_args,
        None,
    )
    if res != 0:
        raise RuntimeError(f"static_gqa_decode_reduce_kernel failed with CUDA error {res}")

    return out_bf16


_QSA_ATTN_WS: Dict[int, Dict[str, Any]] = {}


def _get_qsa_attn_workspace(
    device: torch.device,
    max_blocks: int,
    M: int,
    H_idx: int,
    D_idx: int,
    K_grp: int,
) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    ws = _QSA_ATTN_WS.get(dev_idx)
    m_cap = max(MAX_FUSED_DECODE_TOKENS, int(M))
    h_cap = max(8, int(H_idx))
    d_cap = max(128, int(D_idx))
    b_cap = max(512, int(max_blocks))
    if (
        ws is None
        or int(ws["q_rot"].shape[0]) < m_cap
        or int(ws["q_rot"].shape[1]) < h_cap
        or int(ws["q_rot"].shape[2]) < d_cap
    ):
        ws = {
            "q_rot": torch.empty((m_cap, h_cap, d_cap), dtype=torch.bfloat16, device=device),
            "scores": {},
            "topk": {},
        }
        _QSA_ATTN_WS[dev_idx] = ws

    sc_key = (int(M), int(max_blocks))
    if sc_key not in ws["scores"]:
        ws["scores"][sc_key] = torch.empty((int(M), int(max_blocks)), dtype=torch.float32, device=device)

    tk_key = (int(M), int(K_grp))
    if tk_key not in ws["topk"]:
        ws["topk"][tk_key] = (
            torch.empty((int(M), int(K_grp)), dtype=torch.float32, device=device),
            torch.empty((int(M), int(K_grp)), dtype=torch.int64, device=device),
        )
    return ws


def static_qsa_kv_write_and_gqa_decode_cuda(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    qk_indexer_proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_ln_weight: torch.Tensor,
    k_ln_weight: torch.Tensor,
    q_ln_eps: float,
    k_ln_eps: float,
    qsa_block_keys: torch.Tensor,
    qsa_tail_row: torch.Tensor,
    qsa_step_window_row: torch.Tensor,
    index_n_heads: int,
    index_head_dim: int,
    compress_ratio: int,
    token_budget: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    past_len_gpu_i32: torch.Tensor,
    scaling: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    tree_main_len_gpu_i32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUDA-Graph-safe QSA (`Qwen4MoeTextQSAIndexer`) sparse KV write + top-2048 block selection + Split-K GQA."""
    dev = query_states.device
    q_c = query_states if query_states.is_contiguous() else query_states.contiguous()
    k_c = key_states if key_states.is_contiguous() else key_states.contiguous()
    v_c = value_states if value_states.is_contiguous() else value_states.contiguous()
    qk_c = qk_indexer_proj if qk_indexer_proj.is_contiguous() else qk_indexer_proj.contiguous()
    cos_c = cos if cos.is_contiguous() else cos.contiguous()
    sin_c = sin if sin.is_contiguous() else sin.contiguous()

    _, H_q, M, D = q_c.shape
    H_kv = int(k_c.shape[1])
    max_seq = int(k_buf.shape[2])
    total_qm = M * H_q
    use_int8 = (k_buf.dtype == torch.int8)
    use_int4 = (k_buf.dtype == torch.uint8)

    H_idx = int(index_n_heads)
    D_idx = int(index_head_dim)
    C = int(compress_ratio)
    rope_dim = int(cos_c.shape[-1])
    max_blocks = int(qsa_block_keys.shape[0])
    K_grp = min(max(1, int(token_budget) // C), max_blocks)

    ws = _get_static_attn_workspace(dev, max_qm=total_qm, max_d=D)
    qsa_ws = _get_qsa_attn_workspace(dev, max_blocks=max_blocks, M=M, H_idx=H_idx, D_idx=D_idx, K_grp=K_grp)
    scores_buf: torch.Tensor = qsa_ws["scores"][(M, max_blocks)]
    top_vals_buf, top_groups_buf = qsa_ws["topk"][(M, K_grp)]
    q_rot_buf: torch.Tensor = qsa_ws["q_rot"]

    kd = _get_static_attn_kernels(dev)
    libcuda = kd["libcuda"]
    stream_h = torch.cuda.current_stream(dev)._as_parameter_

    # 1. Write new KV positions `[past_len .. past_len + M - 1]`
    p_kn = ctypes.c_void_p(k_c.data_ptr())
    p_vn = ctypes.c_void_p(v_c.data_ptr())
    p_kb = ctypes.c_void_p(k_buf.data_ptr())
    p_vb = ctypes.c_void_p(v_buf.data_ptr())
    p_pl = ctypes.c_void_p(past_len_gpu_i32.data_ptr())
    c_Hkv = ctypes.c_int(H_kv)
    c_M = ctypes.c_int(M)
    c_D = ctypes.c_int(D)
    c_mseq = ctypes.c_int(max_seq)

    if use_int8 or use_int4:
        assert k_scale is not None and v_scale is not None
        p_ks = ctypes.c_void_p(k_scale.data_ptr())
        p_vs = ctypes.c_void_p(v_scale.data_ptr())
        w_args = (ctypes.c_void_p * 11)(
            ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_ks), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
        )
        qwk_name = "static_kv_write_int4_wht_kernel" if use_int4 else "static_kv_write_int8_kernel"
        res = libcuda.cuLaunchKernel(
            kd[qwk_name].func,
            H_kv * M, 1, 1,
            32, 1, 1,
            0,
            stream_h,
            w_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"{qwk_name} failed with CUDA error {res}")
    else:
        w_args = (ctypes.c_void_p * 9)(
            ctypes.cast(ctypes.byref(p_kn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
        )
        tot_kv = H_kv * M * D
        res = libcuda.cuLaunchKernel(
            kd["static_kv_write_bf16_kernel"].func,
            (tot_kv + 255) // 256, 1, 1,
            256, 1, 1,
            0,
            stream_h,
            w_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"static_kv_write_bf16_kernel failed with CUDA error {res}")

    # 2. Fused QSA query RMSNorm+RoPE + compressed 4-token block pooling & tail update
    p_qk = ctypes.c_void_p(qk_c.data_ptr())
    p_cos = ctypes.c_void_p(cos_c.data_ptr())
    p_sin = ctypes.c_void_p(sin_c.data_ptr())
    p_qln = ctypes.c_void_p(q_ln_weight.data_ptr())
    p_kln = ctypes.c_void_p(k_ln_weight.data_ptr())
    p_qrot = ctypes.c_void_p(q_rot_buf.data_ptr())
    p_tail = ctypes.c_void_p(qsa_tail_row.data_ptr())
    p_swin = ctypes.c_void_p(qsa_step_window_row.data_ptr())
    p_bkeys = ctypes.c_void_p(qsa_block_keys.data_ptr())
    c_Hidx = ctypes.c_int(H_idx)
    c_Didx = ctypes.c_int(D_idx)
    c_roped = ctypes.c_int(rope_dim)
    c_C = ctypes.c_int(C)
    c_mblk = ctypes.c_int(max_blocks)
    c_qeps = ctypes.c_float(float(q_ln_eps))
    c_keps = ctypes.c_float(float(k_ln_eps))

    prep_args = (ctypes.c_void_p * 18)(
        ctypes.cast(ctypes.byref(p_qk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cos), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sin), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_qln), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_kln), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_qrot), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_tail), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_swin), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_bkeys), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_Hidx), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_Didx), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_roped), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_C), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_mblk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_qeps), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_keps), ctypes.c_void_p),
    )
    res = libcuda.cuLaunchKernel(
        kd["qsa_prep_and_update_blocks_kernel"].func,
        M * H_idx + 1, 1, 1,
        32, 1, 1,
        0,
        stream_h,
        prep_args,
        None,
    )
    if res != 0:
        raise RuntimeError(f"qsa_prep_and_update_blocks_kernel failed with CUDA error {res}")

    # 3. Score all completed compressed blocks (`sum_h relu(q_h . k_blk) / sqrt(D_idx)`) + top-K group selection
    p_scores = ctypes.c_void_p(scores_buf.data_ptr())
    c_isqrtd = ctypes.c_float(float(1.0 / math.sqrt(D_idx)))
    p_tml = ctypes.c_void_p(tree_main_len_gpu_i32.data_ptr() if tree_main_len_gpu_i32 is not None else 0)
    sc_args = (ctypes.c_void_p * 11)(
        ctypes.cast(ctypes.byref(p_qrot), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_bkeys), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_scores), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_Hidx), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_Didx), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_C), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_mblk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_isqrtd), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_tml), ctypes.c_void_p),
    )
    res = libcuda.cuLaunchKernel(
        kd["qsa_score_blocks_kernel"].func,
        (max_blocks + 3) // 4, 1, 1,
        128, 1, 1,
        0,
        stream_h,
        sc_args,
        None,
    )
    if res != 0:
        raise RuntimeError(f"qsa_score_blocks_kernel failed with CUDA error {res}")

    torch.topk(scores_buf, k=K_grp, dim=-1, out=(top_vals_buf, top_groups_buf))

    # 4. Sparse Split-K Online-Softmax GQA over `K_grp * C` selected tokens + incomplete tail
    p_q = ctypes.c_void_p(q_c.data_ptr())
    p_tgrp = ctypes.c_void_p(top_groups_buf.data_ptr())
    p_tval = ctypes.c_void_p(top_vals_buf.data_ptr())
    p_lse = ctypes.c_void_p(ws["lse"].data_ptr())
    p_pout = ctypes.c_void_p(ws["out"].data_ptr())
    c_Hq = ctypes.c_int(H_q)
    c_splits = ctypes.c_int(NUM_KV_SPLITS)
    c_Kgrp = ctypes.c_int(K_grp)
    c_sc = ctypes.c_float(float(scaling))

    if use_int8 or use_int4:
        s_args = (ctypes.c_void_p * 20)(
            ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_ks), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tgrp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tval), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_C), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Kgrp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tml), ctypes.c_void_p),
        )
        qsk_name = "static_qsa_gqa_decode_split_int4_wht_kernel" if use_int4 else "static_qsa_gqa_decode_split_int8_kernel"
        res = libcuda.cuLaunchKernel(
            kd[qsk_name].func,
            total_qm, NUM_KV_SPLITS, 1,
            128, 1, 1,
            0,
            stream_h,
            s_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"{qsk_name} failed with CUDA error {res}")
    else:
        s_args = (ctypes.c_void_p * 18)(
            ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_kb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_vb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tgrp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tval), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Hkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_mseq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_C), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_Kgrp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tml), ctypes.c_void_p),
        )
        res = libcuda.cuLaunchKernel(
            kd["static_qsa_gqa_decode_split_kernel"].func,
            total_qm, NUM_KV_SPLITS, 1,
            128, 1, 1,
            0,
            stream_h,
            s_args,
            None,
        )
        if res != 0:
            raise RuntimeError(f"static_qsa_gqa_decode_split_kernel failed with CUDA error {res}")

    # 5. Reduce splits -> `[1, M, H_q, D]` BF16
    out_bf16 = torch.empty((1, M, H_q, D), dtype=torch.bfloat16, device=dev)
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_tqm = ctypes.c_int(total_qm)
    r_args = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_lse), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pout), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_tqm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_splits), ctypes.c_void_p),
    )
    res = libcuda.cuLaunchKernel(
        kd["static_gqa_decode_reduce_kernel"].func,
        total_qm, 1, 1,
        256, 1, 1,
        0,
        stream_h,
        r_args,
        None,
    )
    if res != 0:
        raise RuntimeError(f"static_gqa_decode_reduce_kernel failed with CUDA error {res}")

    return out_bf16


class _StaticGDNCacheLayerView:
    """Zero-overhead static view compatible with `_fast_gdn_forward` during CUDA Graph capture."""

    def __init__(
        self,
        conv_row: torch.Tensor,
        rec_row: torch.Tensor,
        step_conv_row: torch.Tensor,
        step_rec_row: torch.Tensor,
        conv_kernel_size: int = 4,
    ) -> None:
        self.conv_states = {0: conv_row}
        self.recurrent_states = {0: rec_row}
        self.is_conv_states_initialized = {0: True}
        self.is_recurrent_states_initialized = {0: True}
        self.has_previous_state = {0: True}
        self.conv_kernel_size = {0: conv_kernel_size}
        self._nvm_step_conv_states = step_conv_row
        self._nvm_step_conv_len = 0
        self._nvm_step_recurrent_states = step_rec_row
        self._nvm_step_recurrent_len = 0
        self.record_past = False

    def update_recurrent_state(self, state: torch.Tensor, state_idx: int = 0, **kwargs: Any) -> torch.Tensor:
        if state is not self.recurrent_states[state_idx]:
            self.recurrent_states[state_idx].copy_(state)
        return self.recurrent_states[state_idx]


class _StaticGDNCacheProxy:
    """Minimal cache proxy providing static pointers to `_fast_gdn_forward` inside CUDA Graphs."""

    def __init__(self, layers_map: Dict[int, _StaticGDNCacheLayerView]) -> None:
        self.layers = layers_map
        self.record_past_flag = False

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        return self.layers[layer_idx].conv_states[state_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        return self.layers[layer_idx].recurrent_states[state_idx]

    def is_recording_past(self, layer_idx: int) -> bool:
        return self.record_past_flag

    def update_recurrent_state(self, state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        return self.layers[layer_idx].update_recurrent_state(state, state_idx=state_idx)


def _resolve_text_backbone(model: nn.Module) -> Optional[nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model"):
        return model.model
    return None


class _CapturedGraphPlan:
    """Holds either a `full_graph` or a `piecewise_graph` bundle for a fixed decode length `M`."""

    def __init__(self, M: int, mode: str) -> None:
        self.M = int(M)
        self.mode = mode  # "full_graph" or "piecewise_graph"
        self.input_ids_gpu: Optional[torch.Tensor] = None
        self.tok_embed_gpu: Optional[torch.Tensor] = None
        self.pos_ids_gpu: Optional[torch.Tensor] = None
        self.ple_embed_gpu: Optional[torch.Tensor] = None
        self.gemma4_ple_tok_gpu: Optional[torch.Tensor] = None
        self.last_hidden_gpu: Optional[torch.Tensor] = None
        self.last_pre_mixer_gpu: Optional[torch.Tensor] = None
        self.aux_hidden_gpu: Optional[torch.Tensor] = None
        self.logits_gpu: Optional[torch.Tensor] = None
        self.pred_ids_gpu: Optional[torch.Tensor] = None
        self.pred_ids_pinned_cpu: Optional[torch.Tensor] = None

        # Full-model graph
        self.full_graph: Optional[torch.cuda.CUDAGraph] = None

        # Piecewise layer-fused graphs (`len == R` MoE layers)
        self.entry_graph: Optional[torch.cuda.CUDAGraph] = None
        self.shared_graphs: List[torch.cuda.CUDAGraph] = []
        self.moe_and_next_graphs: List[torch.cuda.CUDAGraph] = []
        self.moe_layer_indices: List[int] = []
        self.topk_idx_bufs: List[torch.Tensor] = []
        self.topk_w_bufs: List[torch.Tensor] = []
        self.d2h_numels: List[Tuple[int, int]] = []  # (n_cur, n_la) per MoE layer


class CUDAGraphDecodeRunner:
    """Manages static KV/GDN state buffers and Full/Piecewise CUDA Graphs for `Gemma-4` & `Qwen3-Next`."""

    def __init__(
        self,
        model: nn.Module,
        moe_experts_by_layer: Optional[Dict[int, Any]] = None,
    ) -> None:
        self.model = model
        self.moe_experts_by_layer: Dict[int, SparseMoETLBExperts] = {
            int(k): v
            for k, v in (moe_experts_by_layer or {}).items()
            if isinstance(v, SparseMoETLBExperts)
        }
        self.text_model = _resolve_text_backbone(model)
        self.layers = resolve_decoder_layers(model)
        self.num_layers = len(self.layers)

        first_param = next(model.parameters(), None)
        first_buf = next(model.buffers(), None)
        ref_t = first_param if (first_param is not None and first_param.device.type == "cuda") else first_buf
        self.device = ref_t.device if (ref_t is not None and ref_t.device.type == "cuda") else torch.device("cpu")

        self.arch_kind = self._detect_arch_kind()
        self.gemma4_ple_dim: int = (
            int(getattr(self.text_model, "hidden_size_per_layer_input", 0) or 0)
            if (self.arch_kind == "gemma4" and self.text_model is not None)
            else 0
        )
        # Map Gemma 4 KV-shared layers (`is_kv_shared_layer=True`) to their last non-shared source layer of the same type
        self.kv_shared_src_layer: Dict[int, int] = {}
        if self.arch_kind == "gemma4" and self.text_model is not None:
            last_kv_src_by_type: Dict[str, int] = {}
            l_types = getattr(getattr(self.text_model, "config", None), "layer_types", None) or []
            for i in range(self.num_layers):
                sa = getattr(self.layers[i], "self_attn", None)
                if sa is None:
                    continue
                lt = str(getattr(sa, "layer_type", l_types[i] if i < len(l_types) else "sliding_attention"))
                if getattr(sa, "is_kv_shared_layer", False):
                    if lt in last_kv_src_by_type:
                        self.kv_shared_src_layer[i] = last_kv_src_by_type[lt]
                else:
                    last_kv_src_by_type[lt] = i
        self.is_supported = self._check_supported()

        text_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        self.hidden_size = int(text_cfg.hidden_size)
        self.hc_count = int(getattr(text_cfg, "hc_count", 1) or 1) if self.arch_kind == "qwen4_exp" else 1
        self.stream_hidden_size = self.hidden_size * self.hc_count
        self.final_logit_softcap: Optional[float] = (
            float(text_cfg.final_logit_softcapping)
            if getattr(text_cfg, "final_logit_softcapping", None) is not None
            else None
        )

        # Static KV & GDN state slabs (allocated lazily on `bind_prefill_cache`, grown on demand)
        self.kv_cache_dtype: str = get_kv_cache_dtype()
        self.use_int8_kv: bool = self.kv_cache_dtype == "int8"
        self.use_int4_kv: bool = self.kv_cache_dtype == "int4"
        vmm_ok, _ = query_cuda_vmm_support(self.device) if self.is_supported else (False, 0)
        self.vmm_enabled: bool = bool(vmm_ok)
        self.virtual_seq_cap: int = 0
        self.max_seq_cap: int = 0
        self.requested_max_total_len: int = 0
        self.cur_seq_len: int = 0
        self.k_bufs: Dict[int, torch.Tensor] = {}
        self.v_bufs: Dict[int, torch.Tensor] = {}
        self.k_scales: Dict[int, torch.Tensor] = {}
        self.v_scales: Dict[int, torch.Tensor] = {}
        self._k_vmm_slabs: Dict[int, CuVMMHeadedSlab] = {}
        self._v_vmm_slabs: Dict[int, CuVMMHeadedSlab] = {}

        self.gdn_layer_indices: List[int] = []
        self.conv_slab: Optional[torch.Tensor] = None
        self.step_conv_slab: Optional[torch.Tensor] = None
        self.rec_slab: Optional[torch.Tensor] = None
        self.step_rec_slab: Optional[torch.Tensor] = None
        self.gdn_cache_proxy: Optional[_StaticGDNCacheProxy] = None

        # Qwen4Exp Layer-1 N-gram PLE static conv state & CPU token history
        self.ple_layer_idx: Optional[int] = None
        self.ple_conv_state: Optional[torch.Tensor] = None
        self.ple_step_conv_buf: Optional[torch.Tensor] = None
        self.ple_token_history: Optional[torch.Tensor] = None
        self._last_step_tokens: List[int] = []
        self._active_ple_embed_gpu: Optional[torch.Tensor] = None
        # M-RoPE offset for multimodal prompts (`position_id = kv_pos + rope_delta`; `0` for text-only)
        self.rope_delta: int = 0

        # Static QSA (`Qwen4MoeTextQSAIndexer`) compressed block keys & tail slabs
        self.qsa_layer_pos: Dict[int, int] = {}
        self.qsa_block_keys: Dict[int, torch.Tensor] = {}
        self.qsa_tail_slab: Optional[torch.Tensor] = None
        self.qsa_step_window_slab: Optional[torch.Tensor] = None
        self.max_qsa_blocks: int = 0
        self.qsa_compress_ratio: int = 4
        self.qsa_n_heads: int = 4
        self.qsa_head_dim: int = 128
        self.qsa_rope_dim: int = 64
        self.qsa_token_budget: int = 2048

        # Tiny pinned -> GPU step control packet (`past_len_i32` + `input_ids_i64` + `pos_ids_i64`)
        self._past_len_gpu: Optional[torch.Tensor] = None
        self._ctrl_pinned_i64: Optional[torch.Tensor] = None
        self._ctrl_gpu_i64: Optional[torch.Tensor] = None
        self._sync_event: Optional[torch.cuda.Event] = None
        self._done_event: Optional[torch.cuda.Event] = None

        self._graph_pool: Any = None
        self._plans_by_m: Dict[int, _CapturedGraphPlan] = {}
        self._captured_sig: Optional[Tuple[Any, ...]] = None

        # Optional auxiliary target-layer hidden capture for DFlash / DFlash2 block-diffusion drafting
        self.aux_capture_layer_ids: Tuple[int, ...] = ()
        self.aux_hc_tap_mode: str = "post_next_hc_mix"
        self.last_aux_hidden_gpu: Optional[torch.Tensor] = None
        self._pkv_skeleton_cpu: Any = None

        if self.is_supported:
            self._init_control_buffers()

    def _detect_arch_kind(self) -> str:
        if self.num_layers == 0 or self.text_model is None:
            return "unsupported"
        cls0 = self.layers[0].__class__.__name__
        if cls0 == "Qwen3NextDecoderLayer":
            return "qwen3_next"
        if cls0 in ("Qwen4ExpTextDecoderLayer", "Qwen4MoeTextDecoderLayer"):
            return "qwen4_exp"
        if cls0 == "Gemma4TextDecoderLayer":
            return "gemma4"
        return "unsupported"

    def _check_supported(self) -> bool:
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return False
        if self.arch_kind not in ("qwen3_next", "qwen4_exp", "gemma4") or self.text_model is None:
            return False
        if self.arch_kind != "gemma4" and int(getattr(self.text_model, "hidden_size_per_layer_input", 0) or 0) != 0:
            return False
        for i in range(self.num_layers):
            lyr = self.layers[i]
            if hasattr(lyr, "self_attn") and lyr.self_attn is not None:
                if getattr(lyr.self_attn, "is_kv_shared_layer", False) and i not in self.kv_shared_src_layer:
                    return False
                if int(lyr.self_attn.head_dim) > 512 or int(lyr.self_attn.head_dim) % 32 != 0:
                    return False
            if self.arch_kind == "gemma4" and getattr(lyr, "enable_moe_block", False):
                if not isinstance(lyr.experts, SparseMoETLBExperts):
                    return False
            if self.arch_kind in ("qwen3_next", "qwen4_exp") and hasattr(lyr.mlp, "experts"):
                if not isinstance(lyr.mlp.experts, SparseMoETLBExperts):
                    return False
        return True

    def _init_control_buffers(self) -> None:
        self._past_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._tree_main_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        # 2 + 2 * MAX_FUSED_DECODE_TOKENS int64 entries: `[past_len, tree_main_len, tok_0..tok_{M-1}, pos_0..pos_{M-1}]`
        n_ctrl = 2 + 2 * MAX_FUSED_DECODE_TOKENS
        self._ctrl_pinned_i64 = torch.zeros((n_ctrl,), dtype=torch.int64, device="cpu").pin_memory()
        self._ctrl_gpu_i64 = torch.zeros((n_ctrl,), dtype=torch.int64, device=self.device)
        self._sync_event = torch.cuda.Event()
        self._done_event = torch.cuda.Event()
        _get_static_attn_kernels(self.device)
        _get_static_attn_workspace(self.device, max_qm=MAX_FUSED_DECODE_TOKENS * 32, max_d=512)

    def _is_compressed_qsa_layer(self, idx: int) -> bool:
        sa = getattr(self.layers[idx], "self_attn", None)
        idxr = getattr(sa, "indexer", None) if sa is not None else None
        return (
            idxr is not None
            and hasattr(idxr, "index_qk_proj")
            and hasattr(idxr, "compress_ratio")
            and hasattr(idxr, "q_layernorm")
            and hasattr(idxr, "k_layernorm")
            and int(getattr(idxr, "index_kv_heads", 1)) == 1
            and int(getattr(idxr, "compress_ratio", 0)) >= 2
            and int(getattr(idxr, "index_head_dim", 128)) <= 256
            and int(getattr(idxr, "index_head_dim", 128)) % 32 == 0
        )

    def _current_layout_signature(self) -> Tuple[Any, ...]:
        moe_sig = tuple(
            (
                idx,
                m.mode,
                m.tlb_strategy,
                m.tlb_cache.layout_version,
                m.tlb_cache.all_experts_mapped,
                m.has_active_lookahead(1),
            )
            for idx, m in sorted(self.moe_experts_by_layer.items())
        )
        eff_kv_stride_cap = self.virtual_seq_cap if (self.vmm_enabled and self.virtual_seq_cap > 0) else self.max_seq_cap
        return (eff_kv_stride_cap, self.max_qsa_blocks, moe_sig, self.aux_capture_layer_ids, self.aux_hc_tap_mode)

    def configure_aux_hidden_capture(
        self,
        layer_ids: Sequence[int],
        hc_tap_mode: str = "post_next_hc_mix",
    ) -> None:
        """Configures zero-overhead in-graph capture of intermediate target decoder layer outputs (e.g. for DFlash2)."""
        norm_ids = tuple(int(x) for x in layer_ids)
        for lid in norm_ids:
            if lid < 0 or lid >= self.num_layers:
                raise ValueError(f"aux_capture_layer_ids index {lid} out of range [0, {self.num_layers}).")
        norm_mode = str(hc_tap_mode or "post_next_hc_mix")
        if norm_ids != self.aux_capture_layer_ids or norm_mode != self.aux_hc_tap_mode:
            self.aux_capture_layer_ids = norm_ids
            self.aux_hc_tap_mode = norm_mode
            self.last_aux_hidden_gpu = None
            self.invalidate_graphs()

    def _can_reuse_post_next_hc_in_graph(self, target_lid: int) -> bool:
        """Returns True when `target_lid`'s `post_next_hc_mix` tap is already computed by layer `target_lid + 1` (or final mixer)."""
        if not (self.arch_kind == "qwen4_exp" and self.hc_count > 1 and self.aux_hc_tap_mode == "post_next_hc_mix"):
            return False
        if target_lid + 1 < self.num_layers:
            next_lyr = self.layers[target_lid + 1]
            return getattr(next_lyr, "ple", None) is None and getattr(next_lyr, "attn_hyper_connection", None) is not None
        return self.text_model is not None and getattr(self.text_model, "hyper_connection_mixer", None) is not None

    def _record_aux_layer_output(
        self,
        layer_idx: int,
        h_post_layer: torch.Tensor,
        plan: _CapturedGraphPlan,
    ) -> None:
        if plan.aux_hidden_gpu is None or not self.aux_capture_layer_ids:
            return
        for slot_idx, target_lid in enumerate(self.aux_capture_layer_ids):
            if target_lid == layer_idx:
                if self._can_reuse_post_next_hc_in_graph(target_lid):
                    continue
                from runtime.dflash2_drafter import contract_target_layer_hidden

                next_hc = None
                if self.arch_kind == "qwen4_exp" and self.hc_count > 1 and self.aux_hc_tap_mode == "post_next_hc_mix":
                    if layer_idx + 1 < self.num_layers:
                        next_hc = getattr(self.layers[layer_idx + 1], "attn_hyper_connection", None)
                    elif self.text_model is not None:
                        next_hc = getattr(self.text_model, "hyper_connection_mixer", None)
                h_c = contract_target_layer_hidden(
                    h_post_layer,
                    hc_count=self.hc_count,
                    target_hidden_size=self.hidden_size,
                    hc_tap_mode=self.aux_hc_tap_mode,
                    next_hc_module=next_hc,
                )
                d0 = slot_idx * self.hidden_size
                plan.aux_hidden_gpu[:, :, d0 : d0 + self.hidden_size].copy_(h_c)

    @property
    def active_graph_mode(self) -> str:
        if not self.is_supported:
            return "disabled"
        if not self.moe_experts_by_layer:
            return "full_graph"
        first = next(iter(self.moe_experts_by_layer.values()))
        if first.mode == "core_only" or all(m.tlb_cache.all_experts_mapped for m in self.moe_experts_by_layer.values()):
            return "full_graph"
        return "piecewise_graph"

    def invalidate_graphs(self) -> None:
        self._plans_by_m.clear()
        self._captured_sig = None

    def _release_vmm_slabs(self) -> None:
        self.k_bufs.clear()
        self.v_bufs.clear()
        for sl in self._k_vmm_slabs.values():
            sl.release()
        for sl in self._v_vmm_slabs.values():
            sl.release()
        self._k_vmm_slabs.clear()
        self._v_vmm_slabs.clear()
        self.virtual_seq_cap = 0

    def trim_physical_kv(self, keep_tokens: int = 0) -> int:
        """Unmaps physical `2 MiB` VMM KV pages above `keep_tokens` while keeping virtual addresses & CUDA Graphs intact."""
        if not self.vmm_enabled or not self._k_vmm_slabs:
            return 0
        freed = 0
        new_mapped: Optional[int] = None
        for idx, k_sl in self._k_vmm_slabs.items():
            freed += k_sl.trim_to_tokens(keep_tokens)
            v_sl = self._v_vmm_slabs.get(idx)
            if v_sl is not None:
                freed += v_sl.trim_to_tokens(keep_tokens)
            cap_i = k_sl.mapped_seq_cap
            new_mapped = cap_i if new_mapped is None else min(new_mapped, cap_i)
        self.max_seq_cap = int(new_mapped or 0)
        return freed

    def allocated_kv_physical_bytes(self) -> int:
        """Returns true physical GPU VRAM currently backing KV buffers, scales, and QSA block keys."""
        if self.vmm_enabled and self._k_vmm_slabs:
            vmm_b = sum(s.mapped_physical_bytes for s in self._k_vmm_slabs.values()) + sum(
                s.mapped_physical_bytes for s in self._v_vmm_slabs.values()
            )
            aux_b = sum(
                int(t.numel() * t.element_size())
                for t in (*self.k_scales.values(), *self.v_scales.values(), *self.qsa_block_keys.values())
            )
            return int(vmm_b + aux_b)
        return sum(
            int(t.numel() * t.element_size())
            for t in (
                *self.k_bufs.values(),
                *self.v_bufs.values(),
                *self.k_scales.values(),
                *self.v_scales.values(),
                *self.qsa_block_keys.values(),
            )
        )

    def release(self) -> None:
        self.invalidate_graphs()
        reset_l2_persisting_window(self.device)
        self._release_vmm_slabs()
        self.k_scales.clear()
        self.v_scales.clear()
        self.conv_slab = None
        self.step_conv_slab = None
        self.rec_slab = None
        self.step_rec_slab = None
        self.gdn_cache_proxy = None
        self.ple_layer_idx = None
        self.ple_conv_state = None
        self.ple_step_conv_buf = None
        self.ple_token_history = None
        self.qsa_layer_pos.clear()
        self.qsa_block_keys.clear()
        self.qsa_tail_slab = None
        self.qsa_step_window_slab = None
        self.max_qsa_blocks = 0
        self.last_aux_hidden_gpu = None
        self._pkv_skeleton_cpu = None
        self._graph_pool = None
        self.max_seq_cap = 0
        self.requested_max_total_len = 0

    def _kv_bytes_per_token(self) -> int:
        if self.k_bufs:
            total_alloc = 0
            for idx, k_t in self.k_bufs.items():
                total_alloc += 2 * int(k_t.shape[1]) * int(k_t.shape[3]) * int(k_t.element_size())
                if idx in self.k_scales:
                    ks_t = self.k_scales[idx]
                    n_sc_per_tok = int(ks_t.shape[3]) if ks_t.ndim == 4 else 1
                    total_alloc += 2 * int(ks_t.shape[1]) * n_sc_per_tok * int(ks_t.element_size())
            for bk_t in self.qsa_block_keys.values():
                total_alloc += max(
                    1,
                    (int(bk_t.shape[1]) * int(bk_t.element_size()) + max(1, self.qsa_compress_ratio) - 1)
                    // max(1, self.qsa_compress_ratio),
                )
            return max(1, total_alloc)

        total = 0
        for idx in range(self.num_layers):
            if idx in self.kv_shared_src_layer:
                continue
            lyr = self.layers[idx]
            sa = getattr(lyr, "self_attn", None)
            if sa is not None:
                d_h = int(getattr(sa, "head_dim", 256))
                h_kv_attr = getattr(sa, "num_key_value_heads", None)
                if h_kv_attr is None:
                    k_proj = getattr(sa, "k_proj", None)
                    out_f = getattr(k_proj, "out_features", None) if k_proj is not None else None
                    if out_f is not None and d_h > 0:
                        h_kv_attr = max(1, int(out_f) // d_h)
                    else:
                        try:
                            h_kv_attr = getattr(sa.config, "num_key_value_heads", 2)
                        except Exception:
                            h_kv_attr = 2
                if self.use_int4_kv and (d_h % 64) == 0:
                    total += 2 * int(h_kv_attr) * ((d_h // 2) + (d_h // 32) * 2)  # K + V in uint8[D/2] + bf16[D/32]
                elif self.use_int8_kv or self.use_int4_kv:
                    total += 2 * int(h_kv_attr) * (d_h + 4)  # K + V in int8 + fp32 scale per head
                else:
                    total += 2 * int(h_kv_attr) * d_h * 2  # K + V in bf16
                if self._is_compressed_qsa_layer(idx):
                    c_rat = max(1, int(sa.indexer.compress_ratio))
                    total += (int(sa.indexer.index_head_dim) * 2 + c_rat - 1) // c_rat
        return max(1, total)

    def _safe_allocatable_seq_cap(self, desired_cap: int, min_cap: int) -> int:
        """Clamps `desired_cap` against free GPU VRAM (leaving >= 512 MiB headroom for graph capture)."""
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return desired_cap
        try:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            cur_kv_b = self.allocated_kv_physical_bytes()
            usable_b = max(0, int(free_b) + cur_kv_b - 512 * (1024 ** 2))
            max_by_vram = (usable_b // self._kv_bytes_per_token() // 512) * 512
            if max_by_vram <= 0:
                return min_cap
            return max(min_cap, min(desired_cap, int(max_by_vram)))
        except Exception:
            return desired_cap

    def grow_kv_capacity_if_needed(self, M: int) -> bool:
        """Grows static KV buffers one layer at a time (`O(1)` temp VRAM) when `max_tokens=32768` replies exceed 4K."""
        needed = int(self.cur_seq_len) + int(M) + 16
        if needed <= self.max_seq_cap:
            return True
        if self.requested_max_total_len > 0 and self.max_seq_cap >= self.requested_max_total_len:
            return False

        upper = max(needed, self.requested_max_total_len)
        doubled = max(needed, self.max_seq_cap * 2)
        desired = min(((upper + 511) // 512) * 512, ((doubled + 511) // 512) * 512)
        min_needed_cap = ((needed + 511) // 512) * 512
        new_cap = self._safe_allocatable_seq_cap(desired, min_needed_cap)
        if new_cap <= self.max_seq_cap or not self.k_bufs:
            return False
        # Final VRAM check before allocating
        if torch.cuda.is_available() and self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(self.device)
            delta_b = (new_cap - self.max_seq_cap) * self._kv_bytes_per_token()
            if delta_b + 384 * (1024 ** 2) > int(free_b):
                return False

        # Hardware CUDA VMM zero-recapture fast path (`0` pointer changes, `0` memcpy, `0` graph invalidation!)
        if self.vmm_enabled and self._k_vmm_slabs and new_cap <= self.virtual_seq_cap:
            can_qsa_stay = True
            if self.qsa_block_keys:
                c_rat = max(1, int(self.qsa_compress_ratio))
                req_blks = (new_cap + c_rat - 1) // c_rat + 4
                can_qsa_stay = req_blks <= int(self.max_qsa_blocks)
            if can_qsa_stay:
                mapped_min: Optional[int] = None
                for idx, k_sl in self._k_vmm_slabs.items():
                    v_sl = self._v_vmm_slabs[idx]
                    if not k_sl.ensure_mapped_tokens(new_cap) or not v_sl.ensure_mapped_tokens(new_cap):
                        return False
                    layer_cap = min(k_sl.mapped_seq_cap, v_sl.mapped_seq_cap)
                    mapped_min = layer_cap if mapped_min is None else min(mapped_min, layer_cap)
                self.max_seq_cap = int(mapped_min or new_cap)
                return self.cur_seq_len + int(M) < self.max_seq_cap

        self.invalidate_graphs()
        if self.vmm_enabled and self._k_vmm_slabs and new_cap <= self.virtual_seq_cap:
            # Only QSA compressed block keys needed expansion (`< 2 MiB`); map VMM KV slabs in-place without copying KV!
            mapped_min2: Optional[int] = None
            for idx, k_sl in self._k_vmm_slabs.items():
                v_sl = self._v_vmm_slabs[idx]
                if not k_sl.ensure_mapped_tokens(new_cap) or not v_sl.ensure_mapped_tokens(new_cap):
                    return False
                layer_cap2 = min(k_sl.mapped_seq_cap, v_sl.mapped_seq_cap)
                mapped_min2 = layer_cap2 if mapped_min2 is None else min(mapped_min2, layer_cap2)
            valid = min(int(self.cur_seq_len), int(self.max_seq_cap))
            if self.qsa_block_keys:
                c_rat = max(1, int(self.qsa_compress_ratio))
                new_max_blks = (max(new_cap, self.requested_max_total_len) + c_rat - 1) // c_rat + 4
                valid_blks = min(valid // c_rat, int(self.max_qsa_blocks))
                for idx in list(self.qsa_block_keys.keys()):
                    old_bk = self.qsa_block_keys[idx]
                    new_bk = torch.zeros((new_max_blks, int(old_bk.shape[1])), dtype=old_bk.dtype, device=self.device)
                    if valid_blks > 0:
                        new_bk[:valid_blks].copy_(old_bk[:valid_blks])
                    self.qsa_block_keys[idx] = new_bk
                    del old_bk
                self.max_qsa_blocks = new_max_blks
            self.max_seq_cap = int(mapped_min2 or new_cap)
            return self.cur_seq_len + int(M) < self.max_seq_cap

        if self._k_vmm_slabs:
            # Extremely rare virtual ceiling overflow (`> 256K` tokens): fall through after copying out or re-binding
            self.vmm_enabled = False
            valid_vmm = min(int(self.cur_seq_len), int(self.max_seq_cap))
            for idx in list(self._k_vmm_slabs.keys()):
                old_k_vmm = self.k_bufs[idx]
                _, h_kv, _, d_h = old_k_vmm.shape
                nk = torch.zeros((1, h_kv, new_cap, d_h), dtype=old_k_vmm.dtype, device=self.device)
                if valid_vmm > 0:
                    nk[:, :, :valid_vmm, :].copy_(old_k_vmm[:, :, :valid_vmm, :])
                self._k_vmm_slabs[idx].release()
                self.k_bufs[idx] = nk

                old_v_vmm = self.v_bufs[idx]
                nv = torch.zeros((1, h_kv, new_cap, d_h), dtype=old_v_vmm.dtype, device=self.device)
                if valid_vmm > 0:
                    nv[:, :, :valid_vmm, :].copy_(old_v_vmm[:, :, :valid_vmm, :])
                self._v_vmm_slabs[idx].release()
                self.v_bufs[idx] = nv
            self._k_vmm_slabs.clear()
            self._v_vmm_slabs.clear()
            self.virtual_seq_cap = 0
            for idx in list(self.k_scales.keys()):
                if int(self.k_scales[idx].shape[2]) < new_cap:
                    old_ks = self.k_scales[idx]
                    ks_shape = (
                        (1, int(old_ks.shape[1]), new_cap, int(old_ks.shape[3]))
                        if old_ks.ndim == 4
                        else (1, int(old_ks.shape[1]), new_cap)
                    )
                    nks = torch.ones(ks_shape, dtype=old_ks.dtype, device=self.device)
                    if valid_vmm > 0:
                        nks[:, :, :valid_vmm].copy_(old_ks[:, :, :valid_vmm])
                    self.k_scales[idx] = nks
                    old_vs = self.v_scales[idx]
                    nvs = torch.ones(ks_shape, dtype=old_vs.dtype, device=self.device)
                    if valid_vmm > 0:
                        nvs[:, :, :valid_vmm].copy_(old_vs[:, :, :valid_vmm])
                    self.v_scales[idx] = nvs
            self.max_seq_cap = new_cap
            return self.cur_seq_len + int(M) < self.max_seq_cap

        valid = min(int(self.cur_seq_len), int(self.max_seq_cap))
        for idx in list(self.k_bufs.keys()):
            old_k = self.k_bufs[idx]
            _, h_kv, _, d_h = old_k.shape
            new_k = torch.zeros((1, h_kv, new_cap, d_h), dtype=old_k.dtype, device=self.device)
            if valid > 0:
                new_k[:, :, :valid, :].copy_(old_k[:, :, :valid, :])
            self.k_bufs[idx] = new_k
            del old_k

            old_v = self.v_bufs[idx]
            new_v = torch.zeros((1, h_kv, new_cap, d_h), dtype=old_v.dtype, device=self.device)
            if valid > 0:
                new_v[:, :, :valid, :].copy_(old_v[:, :, :valid, :])
            self.v_bufs[idx] = new_v
            del old_v

            if idx in self.k_scales:
                old_ks = self.k_scales[idx]
                ks_shape2 = (
                    (1, h_kv, new_cap, int(old_ks.shape[3]))
                    if old_ks.ndim == 4
                    else (1, h_kv, new_cap)
                )
                new_ks = torch.ones(ks_shape2, dtype=old_ks.dtype, device=self.device)
                if valid > 0:
                    new_ks[:, :, :valid].copy_(old_ks[:, :, :valid])
                self.k_bufs[idx] = self.k_bufs[idx]
                self.k_scales[idx] = new_ks
                del old_ks

                old_vs = self.v_scales[idx]
                new_vs = torch.ones(ks_shape2, dtype=old_vs.dtype, device=self.device)
                if valid > 0:
                    new_vs[:, :, :valid].copy_(old_vs[:, :, :valid])
                self.v_scales[idx] = new_vs
                del old_vs

        if self.qsa_block_keys:
            c_rat = max(1, int(self.qsa_compress_ratio))
            new_max_blks = (new_cap + c_rat - 1) // c_rat + 4
            valid_blks = min(valid // c_rat, int(self.max_qsa_blocks))
            for idx in list(self.qsa_block_keys.keys()):
                old_bk = self.qsa_block_keys[idx]
                new_bk = torch.zeros((new_max_blks, int(old_bk.shape[1])), dtype=old_bk.dtype, device=self.device)
                if valid_blks > 0:
                    new_bk[:valid_blks].copy_(old_bk[:valid_blks])
                self.qsa_block_keys[idx] = new_bk
                del old_bk
            self.max_qsa_blocks = new_max_blks

        self.max_seq_cap = new_cap
        return self.cur_seq_len + int(M) < self.max_seq_cap

    def bind_prefill_cache(
        self,
        past_key_values: Any,
        seq_len: int,
        max_total_len: int,
        min_init_cap: int = 4096,
        evict_source: bool = False,
        rope_delta: int = 0,
    ) -> bool:
        """Copies prefill `DynamicCache` into static CUDA-Graph buffers (`O(1)` reuse + dynamic growth up to 32K+)."""
        self.rope_delta = int(rope_delta)
        if not self.is_supported or past_key_values is None:
            return False

        pkv_layers = getattr(past_key_values, "layers", None)
        req_pkv_layers = max((i for i in range(self.num_layers) if i not in self.kv_shared_src_layer), default=-1) + 1
        if pkv_layers is None or len(pkv_layers) < req_pkv_layers:
            return False
        for idx in range(self.num_layers):
            if idx in self.kv_shared_src_layer:
                continue
            lyr = self.layers[idx]
            if hasattr(lyr, "self_attn") and lyr.self_attn is not None:
                k_chk = getattr(pkv_layers[idx], "keys", None)
                v_chk = getattr(pkv_layers[idx], "values", None)
                if k_chk is None or v_chk is None or k_chk.numel() == 0:
                    return False

        max_cap = max(2048, ((int(max_total_len) + 511) // 512) * 512)
        self.requested_max_total_len = max_cap
        # Allocate compact initial window (`seq_len + 2048`, min `min_init_cap`) so `max_tokens=32768` doesn't waste VRAM upfront!
        eff_min_init = max(4096, ((int(min_init_cap) + 511) // 512) * 512)
        init_target = min(max_cap, max(eff_min_init, ((int(seq_len) + 2048 + 511) // 512) * 512))
        min_req = ((int(seq_len) + 64 + 511) // 512) * 512
        req_cap = self._safe_allocatable_seq_cap(init_target, min_req)

        if self.vmm_enabled:
            target_virt = max(DEFAULT_VMM_VIRTUAL_SEQ_CAP, max_cap, req_cap)
            need_vmm_reset = (not self._k_vmm_slabs) or (target_virt > self.virtual_seq_cap)
            if need_vmm_reset:
                self.invalidate_graphs()
                self._release_vmm_slabs()
                self.k_scales.clear()
                self.v_scales.clear()
                self.qsa_block_keys.clear()
                self.max_qsa_blocks = 0
                self.max_seq_cap = 0
        else:
            need_realloc = req_cap > self.max_seq_cap
            if need_realloc:
                self.invalidate_graphs()
                self.k_bufs.clear()
                self.v_bufs.clear()
                self.k_scales.clear()
                self.v_scales.clear()
                self.qsa_block_keys.clear()
                self.max_qsa_blocks = 0
                self.max_seq_cap = req_cap

        # Phase A: Collect layer metadata and allocate/map ALL KV slabs BEFORE mutating `past_key_values`.
        # If VMM mapping or VRAM allocation fails on a later layer, `past_key_values` remains 100% intact
        # for eager decode fallback (preventing `keys=None` with `is_initialized=True` crashes).
        attn_specs: List[Tuple[int, int, int, int, bool, bool]] = []
        gdn_indices: List[int] = []
        for idx in range(self.num_layers):
            if idx in self.kv_shared_src_layer:
                continue
            lyr = self.layers[idx]
            c_layer = pkv_layers[idx]
            if hasattr(lyr, "self_attn") and lyr.self_attn is not None:
                k_src = getattr(c_layer, "keys", None)
                v_src = getattr(c_layer, "values", None)
                assert k_src is not None and v_src is not None
                _, H_kv, L_kept, D = k_src.shape
                layer_int4 = self.use_int4_kv and (D <= 512) and ((D % 64) == 0)
                layer_int8 = self.use_int8_kv or (self.use_int4_kv and not layer_int4)
                attn_specs.append((idx, int(H_kv), int(L_kept), int(D), bool(layer_int4), bool(layer_int8)))
            elif hasattr(lyr, "linear_attn") and lyr.linear_attn is not None:
                gdn_indices.append(idx)

        mapped_caps: List[int] = []
        if self.vmm_enabled:
            target_virt = max(DEFAULT_VMM_VIRTUAL_SEQ_CAP, max_cap, req_cap)
            for idx, H_kv, _L_kept, D, layer_int4, layer_int8 in attn_specs:
                if idx not in self._k_vmm_slabs:
                    kv_dtype = torch.uint8 if layer_int4 else (torch.int8 if layer_int8 else torch.bfloat16)
                    kv_dim = (D // 2) if layer_int4 else D
                    kv_fill = 136.0 if layer_int4 else 0.0  # 0x88 -> both nibbles = 8 -> exact 0.0f
                    k_sl = CuVMMHeadedSlab(self.device, H_kv, target_virt, kv_dim, kv_dtype, fill_value=kv_fill)
                    v_sl = CuVMMHeadedSlab(self.device, H_kv, target_virt, kv_dim, kv_dtype, fill_value=kv_fill)
                    self._k_vmm_slabs[idx] = k_sl
                    self._v_vmm_slabs[idx] = v_sl
                    assert k_sl.tensor is not None and v_sl.tensor is not None
                    self.k_bufs[idx] = k_sl.tensor
                    self.v_bufs[idx] = v_sl.tensor
                    self.virtual_seq_cap = k_sl.virtual_seq_cap
                    if layer_int4:
                        self.k_scales[idx] = torch.zeros(
                            (1, H_kv, self.virtual_seq_cap, D // 32), dtype=torch.bfloat16, device=self.device
                        )
                        self.v_scales[idx] = torch.zeros(
                            (1, H_kv, self.virtual_seq_cap, D // 32), dtype=torch.bfloat16, device=self.device
                        )
                    elif layer_int8:
                        self.k_scales[idx] = torch.ones(
                            (1, H_kv, self.virtual_seq_cap), dtype=torch.float32, device=self.device
                        )
                        self.v_scales[idx] = torch.ones(
                            (1, H_kv, self.virtual_seq_cap), dtype=torch.float32, device=self.device
                        )

            map_target = req_cap
            map_ok = True
            for idx, _H_kv, _L_kept, _D, _l4, _l8 in attn_specs:
                k_sl = self._k_vmm_slabs[idx]
                v_sl = self._v_vmm_slabs[idx]
                if not k_sl.ensure_mapped_tokens(map_target) or not v_sl.ensure_mapped_tokens(map_target):
                    map_ok = False
                    break
            if not map_ok and min_req < map_target:
                # Retry mapping all layers at the tighter `min_req` ceiling before giving up on CUDA Graph decode
                map_ok = True
                for idx, _H_kv, _L_kept, _D, _l4, _l8 in attn_specs:
                    k_sl = self._k_vmm_slabs[idx]
                    v_sl = self._v_vmm_slabs[idx]
                    if not k_sl.ensure_mapped_tokens(min_req) or not v_sl.ensure_mapped_tokens(min_req):
                        map_ok = False
                        break
            if not map_ok:
                return False
            for idx, _H_kv, _L_kept, _D, _l4, _l8 in attn_specs:
                mapped_caps.append(min(self._k_vmm_slabs[idx].mapped_seq_cap, self._v_vmm_slabs[idx].mapped_seq_cap))
        else:
            for idx, H_kv, _L_kept, D, layer_int4, layer_int8 in attn_specs:
                if idx not in self.k_bufs:
                    kv_dtype = torch.uint8 if layer_int4 else (torch.int8 if layer_int8 else torch.bfloat16)
                    kv_dim = (D // 2) if layer_int4 else D
                    if layer_int4:
                        self.k_bufs[idx] = torch.full(
                            (1, H_kv, self.max_seq_cap, kv_dim), 0x88, dtype=torch.uint8, device=self.device
                        )
                        self.v_bufs[idx] = torch.full(
                            (1, H_kv, self.max_seq_cap, kv_dim), 0x88, dtype=torch.uint8, device=self.device
                        )
                        self.k_scales[idx] = torch.ones(
                            (1, H_kv, self.max_seq_cap, D // 32), dtype=torch.bfloat16, device=self.device
                        )
                        self.v_scales[idx] = torch.ones(
                            (1, H_kv, self.max_seq_cap, D // 32), dtype=torch.bfloat16, device=self.device
                        )
                    else:
                        self.k_bufs[idx] = torch.zeros(
                            (1, H_kv, self.max_seq_cap, kv_dim), dtype=kv_dtype, device=self.device
                        )
                        self.v_bufs[idx] = torch.zeros(
                            (1, H_kv, self.max_seq_cap, kv_dim), dtype=kv_dtype, device=self.device
                        )
                        if layer_int8:
                            self.k_scales[idx] = torch.ones(
                                (1, H_kv, self.max_seq_cap), dtype=torch.float32, device=self.device
                            )
                            self.v_scales[idx] = torch.ones(
                                (1, H_kv, self.max_seq_cap), dtype=torch.float32, device=self.device
                            )

        # Phase B: Copy prefill KV into the already-allocated static slabs (leaving `past_key_values` intact until Phase C)
        for idx, _H_kv, L_kept, _D, layer_int4, layer_int8 in attn_specs:
            c_layer = pkv_layers[idx]
            k_src = c_layer.keys
            v_src = c_layer.values
            assert k_src is not None and v_src is not None
            start_pos = max(0, int(seq_len) - int(L_kept))
            end_pos = start_pos + int(L_kept)
            if layer_int4:
                write_kv_pair_int4_wht_cuda(
                    k_src_bf16=k_src,
                    v_src_bf16=v_src,
                    k_buf_u8=self.k_bufs[idx],
                    v_buf_u8=self.v_bufs[idx],
                    k_scale_bf16=self.k_scales[idx],
                    v_scale_bf16=self.v_scales[idx],
                    start_pos=start_pos,
                )
            elif layer_int8:
                k_f = k_src.float()
                k_sc = (k_f.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
                k_q = torch.round(k_f / k_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                self.k_bufs[idx][:, :, start_pos:end_pos, :].copy_(k_q)
                self.k_scales[idx][:, :, start_pos:end_pos].copy_(k_sc)
                del k_f, k_sc, k_q

                v_f = v_src.float()
                v_sc = (v_f.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
                v_q = torch.round(v_f / v_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                self.v_bufs[idx][:, :, start_pos:end_pos, :].copy_(v_q)
                self.v_scales[idx][:, :, start_pos:end_pos].copy_(v_sc)
                del v_f, v_sc, v_q
            else:
                self.k_bufs[idx][:, :, start_pos:end_pos, :].copy_(k_src)
                self.v_bufs[idx][:, :, start_pos:end_pos, :].copy_(v_src)

        if self.vmm_enabled and mapped_caps:
            self.max_seq_cap = min(mapped_caps)

        if gdn_indices:
            n_gdn = len(gdn_indices)
            g0 = self.layers[gdn_indices[0]].linear_attn
            conv_dim = int(g0.conv_dim)
            ck = int(g0.conv_kernel_size)
            H_v = int(g0.num_v_heads)
            K_d = int(g0.head_k_dim)
            V_d = int(g0.head_v_dim)
            step_w = ck + MAX_FUSED_DECODE_TOKENS + 4

            if (
                self.conv_slab is None
                or int(self.conv_slab.shape[0]) != n_gdn
                or int(self.conv_slab.shape[2]) != conv_dim
            ):
                self.invalidate_graphs()
                self.conv_slab = torch.zeros((n_gdn, 1, conv_dim, ck), dtype=torch.bfloat16, device=self.device)
                self.step_conv_slab = torch.zeros(
                    (n_gdn, 1, conv_dim, step_w), dtype=torch.bfloat16, device=self.device
                )
                self.rec_slab = torch.zeros((n_gdn, 1, H_v, K_d, V_d), dtype=torch.float32, device=self.device)
                init_rec_slots = min(8, MAX_FUSED_DECODE_TOKENS)
                self.step_rec_slab = torch.zeros(
                    (n_gdn, init_rec_slots, 1, H_v, K_d, V_d),
                    dtype=torch.float32,
                    device=self.device,
                )
                configure_l2_persisting_window(self.device, self.rec_slab)
                views: Dict[int, _StaticGDNCacheLayerView] = {}
                for g_pos, l_idx in enumerate(gdn_indices):
                    views[l_idx] = _StaticGDNCacheLayerView(
                        conv_row=self.conv_slab[g_pos],
                        rec_row=self.rec_slab[g_pos],
                        step_conv_row=self.step_conv_slab[g_pos],
                        step_rec_row=self.step_rec_slab[g_pos],
                        conv_kernel_size=ck,
                    )
                self.gdn_cache_proxy = _StaticGDNCacheProxy(views)
                self.gdn_layer_indices = gdn_indices

            for g_pos, l_idx in enumerate(gdn_indices):
                c_layer = pkv_layers[l_idx]
                cs = c_layer.conv_states.get(0)
                rs = c_layer.recurrent_states.get(0)
                if cs is not None:
                    self.conv_slab[g_pos].copy_(cs)
                else:
                    self.conv_slab[g_pos].zero_()
                if rs is not None:
                    self.rec_slab[g_pos].copy_(rs)
                else:
                    self.rec_slab[g_pos].zero_()

        # Bind Qwen4Exp Layer-1 N-gram PLE static conv state (state_idx=1) & token history (state_idx=2)
        if self.arch_kind == "qwen4_exp":
            for idx in range(self.num_layers):
                ple_mod = getattr(self.layers[idx], "ple", None)
                if ple_mod is None:
                    continue
                self.ple_layer_idx = idx
                c_layer = pkv_layers[idx]
                s_len = int(ple_mod.short_conv_state_len)
                hc_h = int(self.stream_hidden_size)
                if self.ple_conv_state is None or tuple(self.ple_conv_state.shape) != (1, hc_h, s_len):
                    self.invalidate_graphs()
                    self.ple_conv_state = torch.zeros((1, hc_h, s_len), dtype=torch.bfloat16, device=self.device)
                    self.ple_step_conv_buf = torch.zeros(
                        (1, hc_h, s_len + MAX_FUSED_DECODE_TOKENS + 4), dtype=torch.bfloat16, device=self.device
                    )
                cs1 = c_layer.conv_states.get(1)
                if cs1 is not None:
                    if int(cs1.shape[-1]) >= s_len:
                        self.ple_conv_state.copy_(cs1[..., -s_len:])
                    else:
                        self.ple_conv_state.zero_()
                        self.ple_conv_state[..., -int(cs1.shape[-1]) :].copy_(cs1)
                else:
                    self.ple_conv_state.zero_()

                cs2 = c_layer.conv_states.get(2)
                ctx_len = int(ple_mod.ple_embedding.context_len)
                eos_id = int(ple_mod.ple_embedding.eos_token_id)
                if cs2 is not None:
                    self.ple_token_history = cs2.detach().to(device="cpu", dtype=torch.long).clone()
                else:
                    self.ple_token_history = torch.full((1, ctx_len), eos_id, dtype=torch.long, device="cpu")
                break

        # Bind QSA (`Qwen4MoeTextQSAIndexer`) compressed block keys + incomplete group tails
        qsa_indices = [idx for idx in range(self.num_layers) if self._is_compressed_qsa_layer(idx)]
        if qsa_indices:
            idxr0 = self.layers[qsa_indices[0]].self_attn.indexer
            c_rat = int(idxr0.compress_ratio)
            h_idx = int(idxr0.index_n_heads)
            d_idx = int(idxr0.index_head_dim)
            budget = int(idxr0.token_budget)

            c_layer0 = pkv_layers[qsa_indices[0]]
            tail_dict0 = getattr(c_layer0, "compression_tails", None)
            tail0 = tail_dict0.get("indexer") if isinstance(tail_dict0, dict) else None
            if tail0 is not None and int(tail0.shape[-1]) > d_idx:
                rope_dim = (int(tail0.shape[-1]) - d_idx) // 2
            else:
                dummy_h = torch.zeros((1, 1, self.hidden_size), dtype=torch.bfloat16, device=self.device)
                dummy_p = torch.zeros((1, 1), dtype=torch.long, device=self.device)
                cos_tmp, _ = self._compute_rotary(dummy_h, dummy_p)
                rope_dim = int(cos_tmp.shape[-1])

            self.qsa_compress_ratio = c_rat
            self.qsa_n_heads = h_idx
            self.qsa_head_dim = d_idx
            self.qsa_rope_dim = rope_dim
            self.qsa_token_budget = budget

            eff_qsa_seq_cap = max(self.max_seq_cap, max_cap) if self.vmm_enabled else self.max_seq_cap
            req_blks = (eff_qsa_seq_cap + c_rat - 1) // c_rat + 4
            if self.max_qsa_blocks < req_blks or len(self.qsa_block_keys) != len(qsa_indices):
                self.invalidate_graphs()
                self.qsa_block_keys.clear()
                self.max_qsa_blocks = req_blks
                for l_idx in qsa_indices:
                    self.qsa_block_keys[l_idx] = torch.zeros(
                        (req_blks, d_idx), dtype=torch.bfloat16, device=self.device
                    )

            state_dim = d_idx + 2 * rope_dim
            n_qsa = len(qsa_indices)
            win_len = c_rat + MAX_FUSED_DECODE_TOKENS
            if self.qsa_tail_slab is None or tuple(self.qsa_tail_slab.shape) != (n_qsa, c_rat, state_dim):
                self.invalidate_graphs()
                self.qsa_tail_slab = torch.zeros((n_qsa, c_rat, state_dim), dtype=torch.bfloat16, device=self.device)
                self.qsa_step_window_slab = torch.zeros(
                    (n_qsa, win_len, state_dim), dtype=torch.bfloat16, device=self.device
                )
                self.qsa_layer_pos = {l_idx: q_pos for q_pos, l_idx in enumerate(qsa_indices)}

            n_complete = int(seq_len) // c_rat
            tail_len = int(seq_len) % c_rat
            for q_pos, l_idx in enumerate(qsa_indices):
                c_layer = pkv_layers[l_idx]
                comp_dict = getattr(c_layer, "compressed_states", None)
                tail_dict = getattr(c_layer, "compression_tails", None)
                comp_src = comp_dict.get("indexer") if isinstance(comp_dict, dict) else None
                tail_src = tail_dict.get("indexer") if isinstance(tail_dict, dict) else None
                if n_complete > 0 and comp_src is not None:
                    n_copy = min(n_complete, int(comp_src.shape[1]), self.max_qsa_blocks)
                    self.qsa_block_keys[l_idx][:n_copy].copy_(comp_src[0, :n_copy])
                self.qsa_tail_slab[q_pos].zero_()
                if tail_len > 0 and tail_src is not None:
                    self.qsa_tail_slab[q_pos, :tail_len].copy_(tail_src[0, :tail_len])

        self.cur_seq_len = int(seq_len)
        self._pkv_skeleton_cpu = self._build_pkv_skeleton_cpu(past_key_values)

        # Phase C: Commit `evict_source` only after all allocations and copies succeed so failed binds never corrupt `pkv`
        if evict_source:
            for idx, _H_kv, _L_kept, _D, _l4, _l8 in attn_specs:
                c_layer = pkv_layers[idx]
                c_layer.keys = None
                c_layer.values = None
                if hasattr(c_layer, "is_initialized"):
                    c_layer.is_initialized = False
            for l_idx in qsa_indices:
                comp_dict = getattr(pkv_layers[l_idx], "compressed_states", None)
                if isinstance(comp_dict, dict) and "indexer" in comp_dict:
                    comp_dict["indexer"] = None

        return True

    @staticmethod
    def _build_pkv_skeleton_cpu(past_key_values: Any) -> Any:
        """Captures a `< 4 KB` tensor-free CPU metadata skeleton of `past_key_values` for post-decode Radix export."""
        from runtime.radix_prefix_cache import clone_cache_tree_to_device

        cls = type(past_key_values)
        skel = cls.__new__(cls)
        skel_dict: Dict[str, Any] = {}
        for k, v in past_key_values.__dict__.items():
            if k in ("config", "_config"):
                skel_dict[k] = v
            elif k == "layers" and isinstance(v, list):
                out_layers: List[Any] = []
                for lyr_c in v:
                    l_cls = type(lyr_c)
                    l_copy = l_cls.__new__(l_cls)
                    l_d: Dict[str, Any] = {}
                    for lk, lv in lyr_c.__dict__.items():
                        if lk in (
                            "keys",
                            "values",
                            "indexer_keys",
                            "indexer_position_ids",
                            "_nvm_step_conv_states",
                            "_nvm_step_recurrent_states",
                        ):
                            l_d[lk] = None
                        elif lk == "is_initialized":
                            l_d[lk] = False
                        elif lk in ("conv_states", "recurrent_states") and isinstance(lv, dict):
                            l_d[lk] = {sk: None for sk in lv.keys()}
                        elif lk in ("compressed_states", "compression_tails") and isinstance(lv, dict):
                            l_d[lk] = {}
                        elif lk == "compression_history" and isinstance(lv, list):
                            l_d[lk] = []
                        else:
                            l_d[lk] = clone_cache_tree_to_device(lv, torch.device("cpu"), quantize_kv=False)
                    l_copy.__dict__ = l_d
                    out_layers.append(l_copy)
                skel_dict[k] = out_layers
            else:
                skel_dict[k] = clone_cache_tree_to_device(v, torch.device("cpu"), quantize_kv=False)
        skel.__dict__ = skel_dict
        return skel

    def can_export_cache_to_cpu(self) -> bool:
        """True when all static slabs needed to reconstruct an exact HF `DynamicCache` at `cur_seq_len` are present."""
        if self._pkv_skeleton_cpu is None or self.cur_seq_len <= 0 or not self.k_bufs:
            return False
        skel_layers = getattr(self._pkv_skeleton_cpu, "layers", None)
        req_pkv_layers = max((i for i in range(self.num_layers) if i not in self.kv_shared_src_layer), default=-1) + 1
        if not skel_layers or len(skel_layers) < req_pkv_layers:
            return False
        for l_idx in range(min(self.num_layers, len(skel_layers))):
            if hasattr(skel_layers[l_idx], "indexer_keys") and not isinstance(
                getattr(skel_layers[l_idx], "compressed_states", None), dict
            ):
                # Uncompressed `DynamicIndexedLayer` (`indexer_keys` not retained during compressed QSA decode)
                return False
        return True

    @torch.no_grad()
    def export_cache_to_cpu(self) -> Any:
        """Exports the live post-decode hybrid cache (`KV` + `GDN` + `QSA` + `PLE`) at `cur_seq_len` to CPU RAM."""
        if not self.can_export_cache_to_cpu():
            return None
        from runtime.radix_prefix_cache import (
            _QuantizedINT4WHTKVTensor,
            _QuantizedKVTensor,
            clone_cache_tree_to_device,
            quantize_kv_to_device,
        )

        cpu_dev = torch.device("cpu")
        L = int(self.cur_seq_len)
        out_pkv = clone_cache_tree_to_device(self._pkv_skeleton_cpu, cpu_dev, quantize_kv=False)
        out_layers = out_pkv.layers

        for idx, k_buf in self.k_bufs.items():
            v_buf = self.v_bufs[idx]
            c_layer = out_layers[idx]
            sw = getattr(c_layer, "sliding_window", None)
            if sw not in (None, 0) and int(sw) > 0:
                # HF `DynamicSlidingWindowLayer` retains at most `sliding_window - 1` cached tokens
                # (`self.keys = full[:, :, -sw + 1 :, :]`) and `get_mask_sizes(q)` sizes the mask to `(sw - 1) + q`
                # whenever `cumulative_length >= sw`. Exporting `sw` tokens instead of `sw - 1` causes an off-by-one
                # SDPA/eager mask shape mismatch (`sw + q` vs `sw - 1 + q`, e.g. 550 vs 549 on Gemma-4-E4B sw=512).
                max_sw_cached = max(0, int(sw) - 1) if int(sw) > 1 else int(sw)
                s0 = max(0, L - max_sw_cached)
                if hasattr(c_layer, "cumulative_length"):
                    c_layer.cumulative_length = L
            else:
                s0 = 0
            k_sub = k_buf[:, :, s0:L, :]
            v_sub = v_buf[:, :, s0:L, :]
            if idx in self.k_scales:
                ks = self.k_scales[idx]
                vs = self.v_scales[idx]
                if ks.ndim == 4:
                    c_layer.keys = _QuantizedINT4WHTKVTensor(
                        k_sub.to(cpu_dev, copy=True), ks[:, :, s0:L, :].to(cpu_dev, copy=True), torch.bfloat16
                    )
                    c_layer.values = _QuantizedINT4WHTKVTensor(
                        v_sub.to(cpu_dev, copy=True), vs[:, :, s0:L, :].to(cpu_dev, copy=True), torch.bfloat16
                    )
                else:
                    c_layer.keys = _QuantizedKVTensor(
                        k_sub.to(cpu_dev, copy=True), ks[:, :, s0:L].to(cpu_dev, copy=True), torch.bfloat16
                    )
                    c_layer.values = _QuantizedKVTensor(
                        v_sub.to(cpu_dev, copy=True), vs[:, :, s0:L].to(cpu_dev, copy=True), torch.bfloat16
                    )
            elif get_kv_cache_dtype() in ("int8", "int4"):
                c_layer.keys = quantize_kv_to_device(k_sub, cpu_dev)
                c_layer.values = quantize_kv_to_device(v_sub, cpu_dev)
            else:
                c_layer.keys = k_sub.to(cpu_dev, copy=True)
                c_layer.values = v_sub.to(cpu_dev, copy=True)
            if hasattr(c_layer, "is_initialized"):
                c_layer.is_initialized = True

        if self.gdn_layer_indices and self.conv_slab is not None and self.rec_slab is not None:
            for g_pos, l_idx in enumerate(self.gdn_layer_indices):
                c_layer = out_layers[l_idx]
                c_layer.conv_states[0] = self.conv_slab[g_pos].to(cpu_dev, copy=True)
                c_layer.recurrent_states[0] = self.rec_slab[g_pos].to(cpu_dev, copy=True)
                if hasattr(c_layer, "is_conv_states_initialized"):
                    c_layer.is_conv_states_initialized[0] = True
                if hasattr(c_layer, "is_recurrent_states_initialized"):
                    c_layer.is_recurrent_states_initialized[0] = True
                if hasattr(c_layer, "has_previous_state"):
                    c_layer.has_previous_state[0] = True
                if hasattr(c_layer, "record_past"):
                    c_layer.record_past = False

        if self.ple_layer_idx is not None and self.ple_conv_state is not None:
            c_layer = out_layers[self.ple_layer_idx]
            c_layer.conv_states[1] = self.ple_conv_state.to(cpu_dev, copy=True)
            if hasattr(c_layer, "is_conv_states_initialized"):
                c_layer.is_conv_states_initialized[1] = True
            if hasattr(c_layer, "has_previous_state"):
                c_layer.has_previous_state[1] = True
            if self.ple_token_history is not None:
                c_layer.conv_states[2] = self.ple_token_history.to(cpu_dev, copy=True)
                if hasattr(c_layer, "is_conv_states_initialized"):
                    c_layer.is_conv_states_initialized[2] = True
                if hasattr(c_layer, "has_previous_state"):
                    c_layer.has_previous_state[2] = True

        if self.qsa_layer_pos:
            c_rat = max(1, int(self.qsa_compress_ratio))
            n_complete = L // c_rat
            tail_len = L % c_rat
            state_dim = int(self.qsa_head_dim + 2 * self.qsa_rope_dim)
            for l_idx, q_pos in self.qsa_layer_pos.items():
                c_layer = out_layers[l_idx]
                comp_dict = getattr(c_layer, "compressed_states", None)
                tail_dict = getattr(c_layer, "compression_tails", None)
                if isinstance(comp_dict, dict):
                    if n_complete > 0 and l_idx in self.qsa_block_keys:
                        comp_dict["indexer"] = self.qsa_block_keys[l_idx][:n_complete].unsqueeze(0).to(cpu_dev, copy=True)
                    else:
                        comp_dict.pop("indexer", None)
                if isinstance(tail_dict, dict):
                    tail_cpu = torch.zeros((1, c_rat, state_dim), dtype=torch.bfloat16, device=cpu_dev)
                    if tail_len > 0 and self.qsa_tail_slab is not None:
                        tail_cpu[0, :tail_len].copy_(self.qsa_tail_slab[q_pos, :tail_len].to(cpu_dev))
                    tail_dict["indexer"] = tail_cpu

        if hasattr(out_pkv, "_seen_tokens"):
            out_pkv._seen_tokens = L
        return out_pkv

    def _compute_rotary(self, hidden_states: torch.Tensor, pos_ids: torch.Tensor) -> Any:
        assert self.text_model is not None
        if self.arch_kind == "qwen3_next":
            return self.text_model.rotary_emb(hidden_states, pos_ids)
        if self.arch_kind == "qwen4_exp":
            pos_ids_3d = pos_ids.unsqueeze(0).expand(3, -1, -1)
            return self.text_model.rotary_emb(hidden_states, pos_ids_3d)
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        rot = self.text_model.rotary_emb
        pos_f = pos_ids.unsqueeze(-1).float()
        for l_type in self.text_model.unique_layer_types:
            inv_freq = getattr(rot, f"{l_type}_inv_freq", None)
            if inv_freq is not None:
                attn_sc = float(getattr(rot, f"{l_type}_attention_scaling", 1.0))
                freqs = pos_f * inv_freq.to(device=hidden_states.device, dtype=torch.float32)
                emb = torch.cat((freqs, freqs), dim=-1)
                pos_embs[l_type] = (
                    (emb.cos() * attn_sc).to(dtype=hidden_states.dtype),
                    (emb.sin() * attn_sc).to(dtype=hidden_states.dtype),
                )
            else:
                pos_embs[l_type] = rot(hidden_states, pos_ids, l_type)
        return pos_embs

    def _forward_attention_block(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        pos_embeddings: Any,
        M: int,
        plan: Optional[_CapturedGraphPlan] = None,
    ) -> torch.Tensor:
        """Executes Layer `layer_idx`'s exact Norm + Attention/GDN + PostNorm + Residual on static buffers."""
        assert self._past_len_gpu is not None
        lyr = self.layers[layer_idx]

        if self.arch_kind == "qwen4_exp":
            ple_mod = getattr(lyr, "ple", None)
            if ple_mod is not None and self._active_ple_embed_gpu is not None and self.ple_conv_state is not None and self.ple_step_conv_buf is not None:
                embeddings = self._active_ple_embed_gpu
                key_normed = ple_mod.norm_key(ple_mod.key_proj(embeddings)).unflatten(-1, (ple_mod.hc_count, ple_mod.hidden_size))
                value = ple_mod.value_proj(embeddings)
                query_normed = ple_mod.norm_query(hidden_states).unflatten(-1, (ple_mod.hc_count, ple_mod.hidden_size))
                gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (ple_mod.hidden_size ** 0.5)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
                gated_value_normed = ple_mod.norm_conv(gated_value.flatten(-2))
                gated_value = gated_value.flatten(-2)

                s_len = int(ple_mod.short_conv_state_len)
                self.ple_step_conv_buf[:, :, :s_len].copy_(self.ple_conv_state)
                self.ple_step_conv_buf[:, :, s_len : s_len + M].copy_(gated_value_normed.transpose(1, 2))
                conv_out = F.silu(ple_mod.conv1d(self.ple_step_conv_buf[:, :, : s_len + M])).transpose(1, 2)
                if M > 1 and self._tree_main_len_gpu is not None:
                    w_c = ple_mod.conv1d.weight.squeeze(1).float()
                    b_c = ple_mod.conv1d.bias
                    k_c = int(w_c.shape[-1])
                    d_c = int(ple_mod.conv1d.dilation[0]) if isinstance(ple_mod.conv1d.dilation, tuple) else int(ple_mod.conv1d.dilation)
                    alt_pre = (self.ple_step_conv_buf[:, :, 1 : 1 + s_len : d_c].float() * w_c[:, : k_c - 1].unsqueeze(0)).sum(dim=-1, keepdim=True)
                    if b_c is not None:
                        alt_pre = alt_pre + b_c.float().view(1, -1, 1)
                    alt_lin = (
                        alt_pre + self.ple_step_conv_buf[:, :, s_len : s_len + M].float() * w_c[:, k_c - 1 : k_c].unsqueeze(0)
                    ).to(conv_out.dtype)
                    alt_conv = F.silu(alt_lin).transpose(1, 2)
                    m_idx = torch.arange(M, device=self.device, dtype=torch.int32).view(1, M, 1)
                    is_alt = (self._tree_main_len_gpu > 0) & (m_idx >= self._tree_main_len_gpu)
                    conv_out = torch.where(is_alt, alt_conv, conv_out)
                if M == 1:
                    self.ple_conv_state.copy_(self.ple_step_conv_buf[:, :, 1 : 1 + s_len])
                hidden_states = hidden_states + gated_value + conv_out

            x_in, hyper_in, inj_w = lyr.attn_hyper_connection(hidden_states)
            if (
                plan is not None
                and plan.aux_hidden_gpu is not None
                and ple_mod is None
                and layer_idx > 0
                and self.hc_count > 1
                and self.aux_hc_tap_mode == "post_next_hc_mix"
            ):
                prev_lid = layer_idx - 1
                for slot_idx, target_lid in enumerate(self.aux_capture_layer_ids):
                    if target_lid == prev_lid:
                        d0 = slot_idx * self.hidden_size
                        plan.aux_hidden_gpu[:, :, d0 : d0 + self.hidden_size].copy_(x_in)
            if lyr.layer_type == "linear_attention":
                assert self.gdn_cache_proxy is not None
                self.gdn_cache_proxy.record_past_flag = M > 1
                self.gdn_cache_proxy.tree_main_len_gpu = self._tree_main_len_gpu
                attn_out = lyr.linear_attn(
                    hidden_states=x_in,
                    cache=self.gdn_cache_proxy,
                    attention_mask=None,
                )
            else:
                import importlib

                sa = lyr.self_attn
                qwen4_rope = getattr(importlib.import_module(sa.__module__), "apply_rotary_pos_emb")
                in_shape = x_in.shape[:-1]
                h_shape = (*in_shape, -1, sa.head_dim)
                q_states, gate = torch.chunk(
                    sa.q_proj(x_in).view(*in_shape, -1, sa.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*in_shape, -1)
                q_states = sa.q_norm(q_states.view(h_shape)).transpose(1, 2)
                k_states = sa.k_norm(sa.k_proj(x_in).view(h_shape)).transpose(1, 2)
                v_states = sa.v_proj(x_in).view(h_shape).transpose(1, 2)
                cos, sin = pos_embeddings
                q_states, k_states = qwen4_rope(q_states, k_states, cos, sin)

                if (
                    layer_idx in self.qsa_block_keys
                    and self.qsa_tail_slab is not None
                    and self.qsa_step_window_slab is not None
                ):
                    idxr = sa.indexer
                    qk_proj = idxr.index_qk_proj(x_in)
                    q_pos = self.qsa_layer_pos[layer_idx]
                    attn_raw = static_qsa_kv_write_and_gqa_decode_cuda(
                        query_states=q_states,
                        key_states=k_states,
                        value_states=v_states,
                        qk_indexer_proj=qk_proj,
                        cos=cos,
                        sin=sin,
                        q_ln_weight=idxr.q_layernorm.weight,
                        k_ln_weight=idxr.k_layernorm.weight,
                        q_ln_eps=float(getattr(idxr.q_layernorm, "eps", 1e-6)),
                        k_ln_eps=float(getattr(idxr.k_layernorm, "eps", 1e-6)),
                        qsa_block_keys=self.qsa_block_keys[layer_idx],
                        qsa_tail_row=self.qsa_tail_slab[q_pos],
                        qsa_step_window_row=self.qsa_step_window_slab[q_pos],
                        index_n_heads=int(idxr.index_n_heads),
                        index_head_dim=int(idxr.index_head_dim),
                        compress_ratio=int(idxr.compress_ratio),
                        token_budget=int(idxr.token_budget),
                        k_buf=self.k_bufs[layer_idx],
                        v_buf=self.v_bufs[layer_idx],
                        past_len_gpu_i32=self._past_len_gpu,
                        scaling=float(sa.scaling),
                        k_scale=self.k_scales.get(layer_idx),
                        v_scale=self.v_scales.get(layer_idx),
                        tree_main_len_gpu_i32=self._tree_main_len_gpu,
                    )
                else:
                    attn_raw = static_kv_write_and_gqa_decode_cuda(
                        query_states=q_states,
                        key_states=k_states,
                        value_states=v_states,
                        k_buf=self.k_bufs[layer_idx],
                        v_buf=self.v_bufs[layer_idx],
                        past_len_gpu_i32=self._past_len_gpu,
                        scaling=float(sa.scaling),
                        sliding_window=0,
                        k_scale=self.k_scales.get(layer_idx),
                        v_scale=self.v_scales.get(layer_idx),
                        tree_main_len_gpu_i32=self._tree_main_len_gpu,
                    )
                attn_raw = attn_raw.reshape(*in_shape, -1)
                attn_out = sa.o_proj(attn_raw * torch.sigmoid(gate))
            from runtime.qwen4_hc_kernels import qwen4_hc_residual_inject_cuda

            return qwen4_hc_residual_inject_cuda(hyper_in, attn_out, inj_w)

        residual = hidden_states
        normed = lyr.input_layernorm(hidden_states)

        if self.arch_kind == "qwen3_next":
            if lyr.block_type == "linear_attn" or lyr.block_type == "linear_attention":
                assert self.gdn_cache_proxy is not None
                self.gdn_cache_proxy.record_past_flag = M > 1
                self.gdn_cache_proxy.tree_main_len_gpu = self._tree_main_len_gpu
                attn_out = lyr.linear_attn(
                    hidden_states=normed,
                    cache_params=self.gdn_cache_proxy,
                    attention_mask=None,
                )
            else:
                from transformers.models.qwen3_next.modeling_qwen3_next import apply_rotary_pos_emb as qwen_rope

                sa = lyr.self_attn
                in_shape = normed.shape[:-1]
                h_shape = (*in_shape, -1, sa.head_dim)
                q_states, gate = torch.chunk(
                    sa.q_proj(normed).view(*in_shape, -1, sa.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*in_shape, -1)
                q_states = sa.q_norm(q_states.view(h_shape)).transpose(1, 2)
                k_states = sa.k_norm(sa.k_proj(normed).view(h_shape)).transpose(1, 2)
                v_states = sa.v_proj(normed).view(h_shape).transpose(1, 2)
                cos, sin = pos_embeddings
                q_states, k_states = qwen_rope(q_states, k_states, cos, sin)

                attn_raw = static_kv_write_and_gqa_decode_cuda(
                    query_states=q_states,
                    key_states=k_states,
                    value_states=v_states,
                    k_buf=self.k_bufs[layer_idx],
                    v_buf=self.v_bufs[layer_idx],
                    past_len_gpu_i32=self._past_len_gpu,
                    scaling=float(sa.scaling),
                    sliding_window=0,
                    k_scale=self.k_scales.get(layer_idx),
                    v_scale=self.v_scales.get(layer_idx),
                    tree_main_len_gpu_i32=self._tree_main_len_gpu,
                )
                attn_raw = attn_raw.reshape(*in_shape, -1)
                attn_out = sa.o_proj(attn_raw * torch.sigmoid(gate))
            return residual + attn_out

        # Gemma-4 Attention (supports both standard and `is_kv_shared_layer` layers!)
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as gemma4_rope

        sa = lyr.self_attn
        l_type = self.text_model.config.layer_types[layer_idx]  # type: ignore[union-attr]
        cos, sin = pos_embeddings[l_type]
        in_shape = normed.shape[:-1]
        h_shape = (*in_shape, -1, sa.head_dim)

        q_states = sa.q_proj(normed).view(h_shape)
        q_states = sa.q_norm(q_states)
        q_states = gemma4_rope(q_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        sw = int(sa.sliding_window) if sa.sliding_window is not None else 0
        if layer_idx in self.kv_shared_src_layer:
            kv_src = self.kv_shared_src_layer[layer_idx]
            attn_raw = static_kv_write_and_gqa_decode_cuda(
                query_states=q_states,
                key_states=None,
                value_states=None,
                k_buf=self.k_bufs[kv_src],
                v_buf=self.v_bufs[kv_src],
                past_len_gpu_i32=self._past_len_gpu,
                scaling=float(sa.scaling),
                sliding_window=sw,
                k_scale=self.k_scales.get(kv_src),
                v_scale=self.v_scales.get(kv_src),
                skip_kv_write=True,
                tree_main_len_gpu_i32=self._tree_main_len_gpu,
            )
        else:
            k_raw = sa.k_proj(normed).view(h_shape)
            v_raw = sa.v_proj(normed).view(h_shape) if sa.v_proj is not None else k_raw
            k_states = gemma4_rope(sa.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v_states = sa.v_norm(v_raw).transpose(1, 2)

            attn_raw = static_kv_write_and_gqa_decode_cuda(
                query_states=q_states,
                key_states=k_states,
                value_states=v_states,
                k_buf=self.k_bufs[layer_idx],
                v_buf=self.v_bufs[layer_idx],
                past_len_gpu_i32=self._past_len_gpu,
                scaling=float(sa.scaling),
                sliding_window=sw,
                k_scale=self.k_scales.get(layer_idx),
                v_scale=self.v_scales.get(layer_idx),
                tree_main_len_gpu_i32=self._tree_main_len_gpu,
            )
        attn_out = sa.o_proj(attn_raw.reshape(*in_shape, -1))
        attn_out = lyr.post_attention_layernorm(attn_out)
        return residual + attn_out

    def _forward_ffn_full_graph(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        per_layer_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Executes Layer `layer_idx`'s FFN/MoE block inside a zero-sync `full_graph`."""
        lyr = self.layers[layer_idx]
        if self.arch_kind == "qwen4_exp":
            x_moe, hyper_in, inj_w = lyr.mlp_hyper_connection(hidden_states)
            moe_blk = lyr.mlp
            if hasattr(moe_blk, "experts") and isinstance(moe_blk.experts, SparseMoETLBExperts):
                bsz, seq_len, h_dim = x_moe.shape
                h_flat = x_moe.view(-1, h_dim)
                _, top_k_w, top_k_idx = moe_blk.gate(h_flat)
                sh_out = moe_blk.shared_expert(h_flat)
                if getattr(moe_blk, "shared_expert_gate", None) is not None:
                    sh_out = torch.sigmoid(moe_blk.shared_expert_gate(h_flat)) * sh_out
                if moe_blk.experts.mode == "core_only":
                    mlp_out = sh_out.view(bsz, seq_len, h_dim)
                else:
                    exp_out = self._launch_moe_direct(moe_blk.experts, h_flat, top_k_idx, top_k_w)
                    mlp_out = (exp_out + sh_out).view(bsz, seq_len, h_dim)
            else:
                mlp_out = moe_blk(x_moe)
            from runtime.qwen4_hc_kernels import qwen4_hc_residual_inject_cuda

            return qwen4_hc_residual_inject_cuda(hyper_in, mlp_out, inj_w)

        if self.arch_kind == "qwen3_next":
            residual = hidden_states
            h_norm = lyr.post_attention_layernorm(hidden_states)
            moe_blk = lyr.mlp
            if hasattr(moe_blk, "experts") and isinstance(moe_blk.experts, SparseMoETLBExperts):
                bsz, seq_len, h_dim = h_norm.shape
                h_flat = h_norm.view(-1, h_dim)
                _, top_k_w, top_k_idx = moe_blk.gate(h_flat)
                sh_out = moe_blk.shared_expert(h_flat)
                if getattr(moe_blk, "shared_expert_gate", None) is not None:
                    sh_out = torch.sigmoid(moe_blk.shared_expert_gate(h_flat)) * sh_out
                if moe_blk.experts.mode == "core_only":
                    ffn_out = sh_out.view(bsz, seq_len, h_dim)
                else:
                    exp_out = self._launch_moe_direct(moe_blk.experts, h_flat, top_k_idx, top_k_w)
                    ffn_out = (exp_out + sh_out).view(bsz, seq_len, h_dim)
            else:
                ffn_out = moe_blk(h_norm)
            return residual + ffn_out

        # Gemma-4 FFN / MoE
        residual = hidden_states
        h_mlp = lyr.mlp(lyr.pre_feedforward_layernorm(residual))
        if getattr(lyr, "enable_moe_block", False):
            h_1 = lyr.post_feedforward_layernorm_1(h_mlp)
            h_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_w, top_k_idx = lyr.router(h_flat)
            if lyr.experts.mode == "core_only":
                h_2 = lyr.post_feedforward_layernorm_2(torch.zeros_like(residual))
            else:
                h_in2 = lyr.pre_feedforward_layernorm_2(h_flat)
                exp_out = self._launch_moe_direct(lyr.experts, h_in2, top_k_idx, top_k_w)
                h_2 = lyr.post_feedforward_layernorm_2(exp_out.view(residual.shape))
            h_comb = h_1 + h_2
        else:
            h_comb = h_mlp
        hidden_out = residual + lyr.post_feedforward_layernorm(h_comb)
        if self.gemma4_ple_dim > 0 and per_layer_input is not None:
            res_p = hidden_out
            hp = lyr.per_layer_input_gate(hidden_out)
            hp = lyr.act_fn(hp) * per_layer_input
            hp = lyr.per_layer_projection(hp)
            hp = lyr.post_per_layer_input_norm(hp)
            hidden_out = res_p + hp
        return hidden_out * lyr.layer_scalar

    @staticmethod
    def _launch_moe_direct(
        moe_mod: SparseMoETLBExperts,
        x_flat_bf16: torch.Tensor,
        top_k_idx: torch.Tensor,
        top_k_w: torch.Tensor,
    ) -> torch.Tensor:
        assert moe_mod._cuda_launcher is not None
        if getattr(moe_mod, "tail_drop_weight", 0.0) > 0.0:
            top_k_idx, top_k_w = moe_mod.prune_tail_routes(top_k_idx, top_k_w)
        x_bf = x_flat_bf16 if x_flat_bf16.is_contiguous() else x_flat_bf16.contiguous()
        idx_i64 = top_k_idx if (top_k_idx.dtype == torch.int64 and top_k_idx.is_contiguous()) else top_k_idx.to(torch.int64).contiguous()
        w_f32 = top_k_w if (top_k_w.dtype == torch.float32 and top_k_w.is_contiguous()) else top_k_w.float().contiguous()
        out_bf = torch.empty((int(x_bf.shape[0]), moe_mod.d_model), dtype=torch.bfloat16, device=x_bf.device)
        moe_mod._cuda_launcher.launch(
            x_bf16=x_bf,
            top_k_idx_i64=idx_i64,
            top_k_w_f32=w_f32,
            tlb_pages=moe_mod.tlb_cache.tlb_pages,
            expert_to_slot=moe_mod.tlb_cache.gpu_expert_to_slot,
            out_bf16=out_bf,
            l2_zero_copy_dev_ptr=moe_mod.tlb_cache.l2_zero_copy_dev_ptr,
            l2_wina_dev_ptr=moe_mod.tlb_cache.l2_wina_dev_ptr,
            wina_keep_ratio=moe_mod.tlb_cache.wina_keep_ratio,
            l1_is_wina_q3=(getattr(moe_mod.tlb_cache, "l1_bits", 4) == 3),
            l1_is_rht64=bool(getattr(moe_mod.tlb_cache, "rht64_enabled", False)),
            l1_is_wina_q2=(getattr(moe_mod.tlb_cache, "l1_bits", 4) == 2),
            l2_sketch_A_ptr=(moe_mod.tlb_cache.l2_sketch_A.data_ptr() if getattr(moe_mod.tlb_cache, "l2_sketch_A", None) is not None else 0),
            l2_sketch_B_ptr=(moe_mod.tlb_cache.l2_sketch_B.data_ptr() if getattr(moe_mod.tlb_cache, "l2_sketch_B", None) is not None else 0),
            l2_sketch_dn_ptr=(moe_mod.tlb_cache.l2_sketch_dn.data_ptr() if getattr(moe_mod.tlb_cache, "l2_sketch_dn", None) is not None else 0),
            l2_sketch_rank=int(getattr(moe_mod.tlb_cache, "l2_sketch_rank", 0) or 0),
        )
        return out_bf

    def _apply_final_head(self, hidden_states: torch.Tensor, plan: _CapturedGraphPlan) -> None:
        assert self.text_model is not None
        assert plan.last_hidden_gpu is not None
        assert plan.pred_ids_gpu is not None
        assert plan.pred_ids_pinned_cpu is not None

        if self.arch_kind == "qwen4_exp":
            if plan.last_pre_mixer_gpu is not None:
                plan.last_pre_mixer_gpu.copy_(hidden_states)
            normed_h = self.text_model.hyper_connection_mixer(hidden_states)
            if (
                plan.aux_hidden_gpu is not None
                and self.hc_count > 1
                and self.aux_hc_tap_mode == "post_next_hc_mix"
            ):
                last_lid = self.num_layers - 1
                for slot_idx, target_lid in enumerate(self.aux_capture_layer_ids):
                    if target_lid == last_lid:
                        d0 = slot_idx * self.hidden_size
                        plan.aux_hidden_gpu[:, :, d0 : d0 + self.hidden_size].copy_(normed_h)
        else:
            normed_h = self.text_model.norm(hidden_states)
        plan.last_hidden_gpu.copy_(normed_h)
        logits = self.model.lm_head(normed_h)
        if self.final_logit_softcap is not None:
            logits = torch.tanh(logits / self.final_logit_softcap) * self.final_logit_softcap
        plan.logits_gpu = logits
        pred_ids = logits[0].argmax(dim=-1)
        plan.pred_ids_gpu.copy_(pred_ids)
        plan.pred_ids_pinned_cpu.copy_(plan.pred_ids_gpu, non_blocking=True)

    def _write_step_inputs(
        self,
        plan: _CapturedGraphPlan,
        step_tokens: List[int],
        past_len: int,
        tree_main_len: int = 0,
    ) -> None:
        assert self._ctrl_pinned_i64 is not None and self._ctrl_gpu_i64 is not None
        assert self._past_len_gpu is not None
        assert plan.input_ids_gpu is not None and plan.pos_ids_gpu is not None
        M = plan.M
        n_used = 2 + 2 * M
        pos_base = int(past_len) + int(self.rope_delta)
        tml = int(tree_main_len) if (tree_main_len and 0 < tree_main_len < M) else 0
        pos_list = [pos_base + j if (tml == 0 or j < tml) else (pos_base + 1) for j in range(M)]
        pkt = [int(past_len), tml] + [int(t) for t in step_tokens] + pos_list
        self._ctrl_pinned_i64[:n_used].copy_(torch.tensor(pkt, dtype=torch.int64))
        self._ctrl_gpu_i64[:n_used].copy_(self._ctrl_pinned_i64[:n_used], non_blocking=True)
        self._past_len_gpu.copy_(self._ctrl_gpu_i64[:1].to(torch.int32))
        if self._tree_main_len_gpu is not None:
            self._tree_main_len_gpu.copy_(self._ctrl_gpu_i64[1:2].to(torch.int32))
        plan.input_ids_gpu[0].copy_(self._ctrl_gpu_i64[2 : 2 + M])
        plan.pos_ids_gpu[0].copy_(self._ctrl_gpu_i64[2 + M : 2 + 2 * M])
        self._last_step_tokens = [int(t) for t in step_tokens]

        # Precompute CPU-offloaded `embed_tokens` lookup (`~0.005 ms`) before CUDA Graph replay!
        if plan.tok_embed_gpu is not None:
            embed_mod = self.model.get_input_embeddings()
            embed_mod.lookup_into_gpu(self._last_step_tokens, plan.tok_embed_gpu)

        # Precompute Gemma-4 E4B/E2B offloaded Per-Layer Embeddings (`embed_tokens_per_layer`) before CUDA Graph replay!
        if self.arch_kind == "gemma4" and self.gemma4_ple_dim > 0 and plan.gemma4_ple_tok_gpu is not None:
            ple_mod = getattr(self.text_model, "embed_tokens_per_layer", None)
            if ple_mod is not None:
                ids_cpu = torch.tensor([self._last_step_tokens], dtype=torch.long, device=self.device)
                ple_raw = ple_mod(ids_cpu).reshape(1, M, self.num_layers, self.gemma4_ple_dim)
                plan.gemma4_ple_tok_gpu.copy_(ple_raw.to(device=self.device, dtype=torch.bfloat16), non_blocking=True)

        # Precompute Layer-1 NVMe-mmap N-gram PLE lookup on CPU (`~0.03 ms`) before CUDA Graph replay!
        if self.arch_kind == "qwen4_exp" and self.ple_layer_idx is not None and plan.ple_embed_gpu is not None:
            ple_emb_mod = self.layers[self.ple_layer_idx].ple.ple_embedding
            ids_dev = ple_emb_mod.layer_multipliers.device
            hist = self.ple_token_history.to(ids_dev) if self.ple_token_history is not None else None

            class _ReadOnlyPleHistCache:
                def __init__(self_c, h_t: Optional[torch.Tensor]) -> None:
                    self_c._h = h_t

                def get_conv_state(self_c, _l_idx: int, state_idx: int = 2):
                    return self_c._h

                def update_conv_state(self_c, x, _l_idx: int, state_idx: int = 2, conv_kernel_size: int = 2):
                    return x

            if tree_main_len > 0 and tree_main_len < M:
                ids_main = torch.tensor([self._last_step_tokens[:tree_main_len]], dtype=torch.long, device=ids_dev)
                emb_main = ple_emb_mod(ids_main, _ReadOnlyPleHistCache(hist))
                tok0 = int(self._last_step_tokens[0])
                ctx_len = int(ple_emb_mod.context_len)
                prev_list = hist[0].tolist() if hist is not None else [int(ple_emb_mod.eos_token_id)] * ctx_len
                alt_hist = torch.tensor([(prev_list + [tok0])[-ctx_len:]], dtype=torch.long, device=ids_dev)
                alt_embs = [
                    ple_emb_mod(
                        torch.tensor([[int(t_alt)]], dtype=torch.long, device=ids_dev),
                        _ReadOnlyPleHistCache(alt_hist),
                    )
                    for t_alt in self._last_step_tokens[tree_main_len:]
                ]
                emb_out = torch.cat([emb_main, *alt_embs], dim=1)
            else:
                ids_t = torch.tensor([self._last_step_tokens], dtype=torch.long, device=ids_dev)
                emb_out = ple_emb_mod(ids_t, _ReadOnlyPleHistCache(hist))
            plan.ple_embed_gpu.copy_(emb_out.to(device=self.device, dtype=torch.bfloat16), non_blocking=True)
            self._active_ple_embed_gpu = plan.ple_embed_gpu

    def _ensure_step_rec_slots(self, M: int) -> None:
        """Lazily expands `step_rec_slab` above 8 token slots only when `M > 8` is captured (`0 B` extra VRAM at `M <= 8`)."""
        if (
            self.step_rec_slab is None
            or int(M) <= int(self.step_rec_slab.shape[1])
            or self.gdn_cache_proxy is None
        ):
            return
        n_gdn, old_slots, b_sz, h_v, k_d, v_d = self.step_rec_slab.shape
        tier_cap = 12 if int(M) <= 12 else MAX_FUSED_DECODE_TOKENS
        new_slots = max(int(M), min(MAX_FUSED_DECODE_TOKENS, tier_cap))
        for m_key in [k for k in list(self._plans_by_m.keys()) if k > 1]:
            del self._plans_by_m[m_key]
        self.step_rec_slab = None
        self.step_rec_slab = torch.zeros(
            (n_gdn, new_slots, b_sz, h_v, k_d, v_d),
            dtype=torch.float32,
            device=self.device,
        )
        for g_pos, l_idx in enumerate(self.gdn_layer_indices):
            self.gdn_cache_proxy.layers[l_idx]._nvm_step_recurrent_states = self.step_rec_slab[g_pos]

    def _capture_plan(self, M: int) -> _CapturedGraphPlan:
        """Captures `full_graph` or `piecewise_graph` for decode length `M`, preserving KV/GDN states!"""
        assert self.text_model is not None
        if M > 1:
            self._ensure_step_rec_slots(M)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        mode = self.active_graph_mode
        plan = _CapturedGraphPlan(M=M, mode=mode)
        plan.input_ids_gpu = torch.zeros((1, M), dtype=torch.long, device=self.device)
        embed_fn_check = self.model.get_input_embeddings()
        if hasattr(embed_fn_check, "lookup_into_gpu"):
            plan.tok_embed_gpu = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        plan.pos_ids_gpu = torch.arange(M, dtype=torch.long, device=self.device).unsqueeze(0)
        if self.arch_kind == "qwen4_exp" and self.ple_layer_idx is not None:
            ple_dim = int(self.layers[self.ple_layer_idx].ple.key_proj.in_features)
            plan.ple_embed_gpu = torch.zeros((1, M, ple_dim), dtype=torch.bfloat16, device=self.device)
            self._active_ple_embed_gpu = plan.ple_embed_gpu
        if self.arch_kind == "gemma4" and self.gemma4_ple_dim > 0:
            ple_mod_chk = getattr(self.text_model, "embed_tokens_per_layer", None)
            if ple_mod_chk is not None and not isinstance(ple_mod_chk, nn.Embedding):
                plan.gemma4_ple_tok_gpu = torch.zeros(
                    (1, M, self.num_layers, self.gemma4_ple_dim), dtype=torch.bfloat16, device=self.device
                )
        plan.last_hidden_gpu = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        if self.arch_kind == "qwen4_exp":
            plan.last_pre_mixer_gpu = torch.zeros((1, M, self.stream_hidden_size), dtype=torch.bfloat16, device=self.device)
        if self.aux_capture_layer_ids:
            plan.aux_hidden_gpu = torch.zeros(
                (1, M, len(self.aux_capture_layer_ids) * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        plan.pred_ids_gpu = torch.zeros((M,), dtype=torch.long, device=self.device)
        plan.pred_ids_pinned_cpu = torch.zeros((M,), dtype=torch.long, device="cpu").pin_memory()

        # Snapshot mutable states at `cur_seq_len .. cur_seq_len + M - 1` so warmup + capture is 100% side-effect free!
        saved_past = int(self.cur_seq_len)
        safe_past = min(saved_past, max(0, self.max_seq_cap - M - 1))
        kv_snap: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        kv_scale_snap: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in self.k_bufs:
            kv_snap[idx] = (
                self.k_bufs[idx][:, :, safe_past : safe_past + M, :].clone(),
                self.v_bufs[idx][:, :, safe_past : safe_past + M, :].clone(),
            )
            if idx in self.k_scales:
                kv_scale_snap[idx] = (
                    self.k_scales[idx][:, :, safe_past : safe_past + M].clone(),
                    self.v_scales[idx][:, :, safe_past : safe_past + M].clone(),
                )
        conv_snap = self.conv_slab.clone() if self.conv_slab is not None else None
        rec_snap = self.rec_slab.clone() if self.rec_slab is not None else None
        ple_conv_snap = self.ple_conv_state.clone() if self.ple_conv_state is not None else None
        qsa_tail_snap = self.qsa_tail_slab.clone() if self.qsa_tail_slab is not None else None
        qsa_blk_snap: Dict[int, Tuple[int, int, torch.Tensor]] = {}
        if self.qsa_block_keys:
            c_rat = max(1, int(self.qsa_compress_ratio))
            k_grp = min(max(1, int(self.qsa_token_budget) // c_rat), int(self.max_qsa_blocks))
            _get_qsa_attn_workspace(
                self.device,
                max_blocks=int(self.max_qsa_blocks),
                M=M,
                H_idx=int(self.qsa_n_heads),
                D_idx=int(self.qsa_head_dim),
                K_grp=k_grp,
            )
            b0 = safe_past // c_rat
            b_span = ((c_rat + M) // c_rat) + 2
            for idx, bk in self.qsa_block_keys.items():
                b1 = min(int(bk.shape[0]), b0 + b_span)
                qsa_blk_snap[idx] = (b0, b1, bk[b0:b1].clone())

        self._write_step_inputs(plan, [1] * M, safe_past)
        embed_fn = self.model.get_input_embeddings()

        # Ensure all NVRTC launchers are bound/compiled BEFORE entering `torch.cuda.graph(...)` capture
        for moe_m in self.moe_experts_by_layer.values():
            if moe_m._cuda_launcher is not None and moe_m.mode != "core_only":
                moe_m._cuda_launcher._rebind(moe_m.tlb_cache.tlb_pages, moe_m.tlb_cache.gpu_expert_to_slot)

        capture_stream = torch.cuda.Stream(device=self.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.device))
        if self.rec_slab is not None:
            configure_l2_persisting_window(self.device, self.rec_slab, stream=capture_stream)
            configure_l2_persisting_window(self.device, self.rec_slab)

        if mode == "full_graph":
            def _run_full() -> None:
                h = plan.tok_embed_gpu if plan.tok_embed_gpu is not None else embed_fn(plan.input_ids_gpu)
                gemma4_ple_all: Optional[torch.Tensor] = None
                if self.arch_kind == "gemma4" and self.gemma4_ple_dim > 0:
                    ple_tok = (
                        plan.gemma4_ple_tok_gpu
                        if plan.gemma4_ple_tok_gpu is not None
                        else self.text_model.get_per_layer_inputs(plan.input_ids_gpu)
                    )
                    gemma4_ple_all = self.text_model.project_per_layer_inputs(h, ple_tok)
                pos_emb = self._compute_rotary(h, plan.pos_ids_gpu)
                if self.arch_kind == "qwen4_exp" and self.hc_count > 1:
                    h = h.repeat(1, 1, self.hc_count)
                for l_i in range(self.num_layers):
                    h = self._forward_attention_block(l_i, h, pos_emb, M, plan)
                    pli = gemma4_ple_all[:, :, l_i, :] if gemma4_ple_all is not None else None
                    h = self._forward_ffn_full_graph(l_i, h, per_layer_input=pli)
                    self._record_aux_layer_output(l_i, h, plan)
                self._apply_final_head(h, plan)

            with torch.cuda.stream(capture_stream):
                _run_full()
            capture_stream.synchronize()

            g_full = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(
                    g_full,
                    pool=self._graph_pool,
                    stream=capture_stream,
                    capture_error_mode="thread_local",
                ):
                    _run_full()
            except RuntimeError:
                # Recover cleanly if the shared graph pool handle was invalidated or left recording
                # by an aborted prior capture (`beginAllocateToPool: already recording to mempool_id`).
                torch.cuda.synchronize(self.device)
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    _run_full()
                capture_stream.synchronize()
                fresh_pool = torch.cuda.graph_pool_handle()
                g_full = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    g_full,
                    pool=fresh_pool,
                    stream=capture_stream,
                    capture_error_mode="thread_local",
                ):
                    _run_full()
                if not self._plans:
                    self._graph_pool = fresh_pool
            plan.full_graph = g_full

        else:
            # Piecewise Layer-Fused Capture (`entry_graph` + `R` x `(shared_graph, moe_and_next_graph)`)
            moe_indices = sorted(self.moe_experts_by_layer.keys())
            R = len(moe_indices)
            plan.moe_layer_indices = moe_indices

            # Static inter-graph handoff buffers
            h_res_buf = torch.zeros((1, M, self.stream_hidden_size), dtype=torch.bfloat16, device=self.device)
            inj_w_buf = (
                torch.zeros((1, M, self.hc_count), dtype=torch.bfloat16, device=self.device)
                if self.arch_kind == "qwen4_exp"
                else None
            )
            moe_in_buf = torch.zeros((M, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            shared_out_buf = torch.zeros((M, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            pos_emb_holder: List[Any] = [None]

            for r_i, l_idx in enumerate(moe_indices):
                moe_m = self.moe_experts_by_layer[l_idx]
                k_top = int(
                    self.layers[l_idx].mlp.gate.top_k
                    if self.arch_kind in ("qwen3_next", "qwen4_exp")
                    else self.layers[l_idx].router.config.top_k_experts
                )
                plan.topk_idx_bufs.append(torch.zeros((M, k_top), dtype=torch.int64, device=self.device))
                plan.topk_w_bufs.append(torch.zeros((M, k_top), dtype=torch.float32, device=self.device))

            def _emit_pre_moe_router(r_idx: int, h_cur: torch.Tensor) -> None:
                l_idx = moe_indices[r_idx]
                lyr = self.layers[l_idx]
                moe_m = self.moe_experts_by_layer[l_idx]
                h_after_attn = self._forward_attention_block(l_idx, h_cur, pos_emb_holder[0], M, plan)

                if self.arch_kind == "qwen4_exp":
                    assert inj_w_buf is not None
                    x_moe, hyper_in, inj_w = lyr.mlp_hyper_connection(h_after_attn)
                    h_res_buf.copy_(hyper_in)
                    inj_w_buf.copy_(inj_w)
                    moe_in_buf.copy_(x_moe.view(M, self.hidden_size))
                    _, rw, sel_idx = lyr.mlp.gate(moe_in_buf)
                    router_in = moe_in_buf
                elif self.arch_kind == "qwen3_next":
                    h_res_buf.copy_(h_after_attn)
                    h_norm = lyr.post_attention_layernorm(h_res_buf)
                    h_flat = h_norm.view(M, self.hidden_size)
                    moe_in_buf.copy_(h_flat)
                    _, rw, sel_idx = lyr.mlp.gate(moe_in_buf)
                    router_in = moe_in_buf
                else:
                    h_res_buf.copy_(h_after_attn)
                    h_flat = h_res_buf.view(M, self.hidden_size)
                    _, rw, sel_idx = lyr.router(h_flat)
                    router_in = h_flat

                if getattr(moe_m, "tail_drop_weight", 0.0) > 0.0:
                    sel_idx, rw = moe_m.prune_tail_routes(sel_idx, rw)
                if moe_m.cold_drop_weight > 0.0:
                    sel_idx, rw = moe_m.prune_cold_l3_routes(sel_idx, rw)

                plan.topk_idx_bufs[r_idx].copy_(sel_idx)
                plan.topk_w_bufs[r_idx].copy_(rw.float())

                # Enqueue async pinned D2H of routed (+ optional lookahead) indices at the tail of this graph!
                n_cur = int(plan.topk_idx_bufs[r_idx].numel())
                n_la = 0
                tlb = moe_m.tlb_cache
                if moe_m.has_active_lookahead(M):
                    la_pred = moe_m.compute_lookahead_indices(router_in)
                    if la_pred is not None and la_pred.numel() > 0:
                        f_la = la_pred.reshape(-1)
                        n_la = int(f_la.numel())
                        tot = n_cur + n_la
                        if tlb._d2h_idx_gpu is not None and tot <= int(tlb._d2h_idx_gpu.numel()):
                            tlb._d2h_idx_gpu[:n_cur].copy_(plan.topk_idx_bufs[r_idx].reshape(-1))
                            tlb._d2h_idx_gpu[n_cur:tot].copy_(f_la)
                            tlb._d2h_pinned_cpu[:tot].copy_(tlb._d2h_idx_gpu[:tot], non_blocking=True)
                        else:
                            n_la = 0
                            tlb._d2h_pinned_cpu[:n_cur].copy_(plan.topk_idx_bufs[r_idx].reshape(-1), non_blocking=True)
                    else:
                        tlb._d2h_pinned_cpu[:n_cur].copy_(plan.topk_idx_bufs[r_idx].reshape(-1), non_blocking=True)
                else:
                    tlb._d2h_pinned_cpu[:n_cur].copy_(plan.topk_idx_bufs[r_idx].reshape(-1), non_blocking=True)
                plan.d2h_numels[r_idx] = (n_cur, n_la)

            plan.d2h_numels = [(0, 0)] * R

            def _run_entry() -> None:
                h = plan.tok_embed_gpu if plan.tok_embed_gpu is not None else embed_fn(plan.input_ids_gpu)
                pos_emb_holder[0] = self._compute_rotary(h, plan.pos_ids_gpu)
                if self.arch_kind == "qwen4_exp" and self.hc_count > 1:
                    h = h.repeat(1, 1, self.hc_count)
                for pre_l in range(0, moe_indices[0]):
                    h = self._forward_attention_block(pre_l, h, pos_emb_holder[0], M, plan)
                    h = self._forward_ffn_full_graph(pre_l, h)
                    self._record_aux_layer_output(pre_l, h, plan)
                _emit_pre_moe_router(0, h)

            def _make_shared_fn(r_idx: int):
                l_idx = moe_indices[r_idx]
                lyr = self.layers[l_idx]

                def _fn() -> None:
                    if self.arch_kind in ("qwen3_next", "qwen4_exp"):
                        moe_blk = lyr.mlp
                        sh = moe_blk.shared_expert(moe_in_buf)
                        if getattr(moe_blk, "shared_expert_gate", None) is not None:
                            sh = torch.sigmoid(moe_blk.shared_expert_gate(moe_in_buf)) * sh
                        shared_out_buf.copy_(sh)
                    else:
                        h_mlp = lyr.mlp(lyr.pre_feedforward_layernorm(h_res_buf))
                        h_1 = lyr.post_feedforward_layernorm_1(h_mlp)
                        shared_out_buf.copy_(h_1.view(M, self.hidden_size))
                        moe_in_buf.copy_(lyr.pre_feedforward_layernorm_2(h_res_buf.view(M, self.hidden_size)))

                return _fn

            def _make_moe_and_next_fn(r_idx: int):
                l_idx = moe_indices[r_idx]
                lyr = self.layers[l_idx]
                moe_m = self.moe_experts_by_layer[l_idx]
                next_moe_l = moe_indices[r_idx + 1] if (r_idx + 1 < R) else self.num_layers

                def _fn() -> None:
                    exp_out = self._launch_moe_direct(
                        moe_m, moe_in_buf, plan.topk_idx_bufs[r_idx], plan.topk_w_bufs[r_idx]
                    )
                    if self.arch_kind == "qwen4_exp":
                        from runtime.qwen4_hc_kernels import qwen4_hc_residual_inject_cuda

                        assert inj_w_buf is not None
                        mlp_out = (exp_out + shared_out_buf).view(1, M, self.hidden_size)
                        h = qwen4_hc_residual_inject_cuda(h_res_buf, mlp_out, inj_w_buf)
                    elif self.arch_kind == "qwen3_next":
                        h = h_res_buf + (exp_out + shared_out_buf).view(1, M, self.hidden_size)
                    else:
                        h_2 = lyr.post_feedforward_layernorm_2(exp_out.view(1, M, self.hidden_size))
                        h_comb = shared_out_buf.view(1, M, self.hidden_size) + h_2
                        h = (h_res_buf + lyr.post_feedforward_layernorm(h_comb)) * lyr.layer_scalar

                    self._record_aux_layer_output(l_idx, h, plan)

                    for mid_l in range(l_idx + 1, next_moe_l):
                        h = self._forward_attention_block(mid_l, h, pos_emb_holder[0], M, plan)
                        h = self._forward_ffn_full_graph(mid_l, h)
                        self._record_aux_layer_output(mid_l, h, plan)

                    if r_idx + 1 < R:
                        _emit_pre_moe_router(r_idx + 1, h)
                    else:
                        self._apply_final_head(h, plan)

                return _fn

            shared_fns = [_make_shared_fn(r_i) for r_i in range(R)]
            moe_next_fns = [_make_moe_and_next_fn(r_i) for r_i in range(R)]

            # Warmup pass on `capture_stream` (populates `pos_emb_holder[0]` and binds all kernel args)
            with torch.cuda.stream(capture_stream):
                _run_entry()
                for r_i in range(R):
                    shared_fns[r_i]()
                    moe_next_fns[r_i]()
            capture_stream.synchronize()

            def _capture_piecewise(pool_handle: Any, cap_s: torch.cuda.Stream) -> Tuple[torch.cuda.CUDAGraph, List[torch.cuda.CUDAGraph], List[torch.cuda.CUDAGraph]]:
                ge = torch.cuda.CUDAGraph()
                with torch.cuda.graph(ge, pool=pool_handle, stream=cap_s, capture_error_mode="thread_local"):
                    _run_entry()
                sh_list: List[torch.cuda.CUDAGraph] = []
                mn_list: List[torch.cuda.CUDAGraph] = []
                for r_i in range(R):
                    g_sh = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_sh, pool=pool_handle, stream=cap_s, capture_error_mode="thread_local"):
                        shared_fns[r_i]()
                    sh_list.append(g_sh)

                    g_mn = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_mn, pool=pool_handle, stream=cap_s, capture_error_mode="thread_local"):
                        moe_next_fns[r_i]()
                    mn_list.append(g_mn)
                return ge, sh_list, mn_list

            try:
                g_entry, sh_graphs, mn_graphs = _capture_piecewise(self._graph_pool, capture_stream)
            except RuntimeError:
                torch.cuda.synchronize(self.device)
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    _run_entry()
                    for r_i in range(R):
                        shared_fns[r_i]()
                        moe_next_fns[r_i]()
                capture_stream.synchronize()
                fresh_pool = torch.cuda.graph_pool_handle()
                g_entry, sh_graphs, mn_graphs = _capture_piecewise(fresh_pool, capture_stream)
                if not self._plans:
                    self._graph_pool = fresh_pool
            plan.entry_graph = g_entry
            plan.shared_graphs.extend(sh_graphs)
            plan.moe_and_next_graphs.extend(mn_graphs)

        torch.cuda.current_stream(self.device).wait_stream(capture_stream)

        # Restore exact pre-capture KV & GDN states!
        for idx, (ks, vs) in kv_snap.items():
            self.k_bufs[idx][:, :, safe_past : safe_past + M, :].copy_(ks)
            self.v_bufs[idx][:, :, safe_past : safe_past + M, :].copy_(vs)
        for idx, (ksc, vsc) in kv_scale_snap.items():
            self.k_scales[idx][:, :, safe_past : safe_past + M].copy_(ksc)
            self.v_scales[idx][:, :, safe_past : safe_past + M].copy_(vsc)
        if conv_snap is not None and self.conv_slab is not None:
            self.conv_slab.copy_(conv_snap)
        if rec_snap is not None and self.rec_slab is not None:
            self.rec_slab.copy_(rec_snap)
        if ple_conv_snap is not None and self.ple_conv_state is not None:
            self.ple_conv_state.copy_(ple_conv_snap)
        if qsa_tail_snap is not None and self.qsa_tail_slab is not None:
            self.qsa_tail_slab.copy_(qsa_tail_snap)
        for idx, (b0, b1, bk_saved) in qsa_blk_snap.items():
            self.qsa_block_keys[idx][b0:b1].copy_(bk_saved)
        self.cur_seq_len = saved_past

        self._plans_by_m[M] = plan
        return plan

    def can_run_step(self, M: int) -> bool:
        if not self.is_supported or not (1 <= int(M) <= MAX_FUSED_DECODE_TOKENS):
            return False
        if self.cur_seq_len + int(M) >= self.max_seq_cap:
            if not self.grow_kv_capacity_if_needed(int(M)):
                return False
        if self.active_graph_mode == "piecewise_graph":
            # Ensure L1 TLB has capacity for worst-case single-step unmapped unique experts (`M * K`)
            l_idx0, first = next(iter(self.moe_experts_by_layer.items()))
            k_top = int(
                self.layers[l_idx0].mlp.gate.top_k
                if self.arch_kind in ("qwen3_next", "qwen4_exp")
                else self.layers[l_idx0].router.config.top_k_experts
            )
            if first.tlb_cache.tlb_slots < int(M) * k_top and not first.tlb_cache.all_experts_mapped:
                return False
        return True

    @torch.no_grad()
    def ensure_captured(self, m_values: List[int]) -> None:
        """Pre-captures CUDA Graph plans for `m_values` if not already cached (side-effect free on KV/GDN/TLB)."""
        if not self.is_supported or self.max_seq_cap <= 0:
            return
        sig = self._current_layout_signature()
        if self._captured_sig != sig:
            self.invalidate_graphs()
            self._captured_sig = sig
        valid_ms = [int(m_val) for m_val in m_values if self.can_run_step(int(m_val))]
        max_m = max(valid_ms, default=1)
        if max_m > 1:
            self._ensure_step_rec_slots(max_m)
        for m_int in valid_ms:
            if m_int not in self._plans_by_m:
                self._capture_plan(m_int)

    @torch.no_grad()
    def copy_kv_slot(self, src_pos: int, dst_pos: int) -> None:
        """Copies 1 verified KV slot (`src_pos -> dst_pos`) across all KV layers when a tree-alt branch wins."""
        if src_pos == dst_pos:
            return
        for idx, kb in self.k_bufs.items():
            kb[:, :, dst_pos, :].copy_(kb[:, :, src_pos, :])
            vb = self.v_bufs[idx]
            vb[:, :, dst_pos, :].copy_(vb[:, :, src_pos, :])
            ks = self.k_scales.get(idx)
            if ks is not None:
                ks[:, :, dst_pos].copy_(ks[:, :, src_pos])
            vs = self.v_scales.get(idx)
            if vs is not None:
                vs[:, :, dst_pos].copy_(vs[:, :, src_pos])

    @torch.no_grad()
    def copy_aux_slot(self, src_slot: int, dst_slot: int) -> None:
        """Copies 1 auxiliary hidden slot (`src_slot -> dst_slot`) in `last_aux_hidden_gpu` for DFlash commit."""
        if self.last_aux_hidden_gpu is not None and src_slot != dst_slot:
            self.last_aux_hidden_gpu[:, dst_slot, :].copy_(self.last_aux_hidden_gpu[:, src_slot, :])

    @torch.no_grad()
    def copy_gdn_slot(self, src_slot: int, dst_slot: int) -> None:
        """Copies 1 verified GDN + PLE + QSA state snapshot (`src_slot -> dst_slot`) on a hybrid root-branch tree hit."""
        if src_slot == dst_slot:
            return
        if (
            self.step_rec_slab is not None
            and src_slot < int(self.step_rec_slab.shape[1])
            and dst_slot < int(self.step_rec_slab.shape[1])
        ):
            self.step_rec_slab[:, dst_slot].copy_(self.step_rec_slab[:, src_slot])
        if self.step_conv_slab is not None and self.conv_slab is not None:
            ck = int(self.conv_slab.shape[-1])
            if (ck + src_slot) < int(self.step_conv_slab.shape[-1]) and (ck + dst_slot) < int(self.step_conv_slab.shape[-1]):
                self.step_conv_slab[..., ck + dst_slot].copy_(self.step_conv_slab[..., ck + src_slot])
        elif self.gdn_cache_proxy is not None:
            for lyr in self.gdn_cache_proxy.layers:
                rb = getattr(lyr, "_nvm_step_recurrent_states", None)
                if rb is not None and src_slot < int(rb.shape[0]) and dst_slot < int(rb.shape[0]):
                    rb[dst_slot].copy_(rb[src_slot])
                cb = getattr(lyr, "_nvm_step_conv_states", None)
                if cb is not None and (4 + src_slot) < int(cb.shape[-1]) and (4 + dst_slot) < int(cb.shape[-1]):
                    cb[..., 4 + dst_slot].copy_(cb[..., 4 + src_slot])

        # Qwen4Exp PLE conv state + token history fixup for rescued alt token
        if self.arch_kind == "qwen4_exp":
            if self.ple_conv_state is not None and self.ple_step_conv_buf is not None:
                s_len = int(self.ple_conv_state.shape[-1])
                if (s_len + src_slot) < int(self.ple_step_conv_buf.shape[-1]) and (s_len + dst_slot) < int(self.ple_step_conv_buf.shape[-1]):
                    self.ple_step_conv_buf[..., s_len + dst_slot].copy_(self.ple_step_conv_buf[..., s_len + src_slot])
            if self._last_step_tokens and src_slot < len(self._last_step_tokens) and dst_slot < len(self._last_step_tokens):
                self._last_step_tokens[dst_slot] = self._last_step_tokens[src_slot]
            # Qwen4Exp QSA step window + completed-block key fixup
            if self.qsa_step_window_slab is not None and self.qsa_layer_pos:
                c_rat = max(1, int(self.qsa_compress_ratio))
                tail_len = int(self.cur_seq_len) % c_rat
                w_src = tail_len + src_slot
                w_dst = tail_len + dst_slot
                if w_src < int(self.qsa_step_window_slab.shape[1]) and w_dst < int(self.qsa_step_window_slab.shape[1]):
                    self.qsa_step_window_slab[:, w_dst, :].copy_(self.qsa_step_window_slab[:, w_src, :])
                    if tail_len + dst_slot + 1 == c_rat:
                        blk_idx = int(self.cur_seq_len) // c_rat
                        d_idx = int(self.qsa_head_dim)
                        r_dim = int(self.qsa_rope_dim)
                        half_r = r_dim // 2
                        for l_idx, q_pos in self.qsa_layer_pos.items():
                            if l_idx in self.qsa_block_keys and blk_idx < int(self.qsa_block_keys[l_idx].shape[0]):
                                idxr = self.layers[l_idx].self_attn.indexer
                                win = self.qsa_step_window_slab[q_pos, :c_rat]
                                k_mean = win[:, :d_idx].float().mean(dim=0).to(torch.bfloat16)
                                k_norm = idxr.k_layernorm(k_mean.view(1, 1, d_idx)).view(d_idx).float()
                                c0 = win[0, d_idx : d_idx + r_dim].float()
                                s0 = win[0, d_idx + r_dim : d_idx + 2 * r_dim].float()
                                k_rot = k_norm.clone()
                                k_rot[:half_r] = k_norm[:half_r] * c0[:half_r] - k_norm[half_r:r_dim] * s0[:half_r]
                                k_rot[half_r:r_dim] = k_norm[half_r:r_dim] * c0[half_r:r_dim] + k_norm[:half_r] * s0[half_r:r_dim]
                                self.qsa_block_keys[l_idx][blk_idx].copy_(k_rot.to(torch.bfloat16))

    @torch.no_grad()
    def step(
        self,
        step_tokens: List[int],
        return_logits: bool = False,
        tree_main_len: int = 0,
    ) -> Tuple[List[int], torch.Tensor, Optional[torch.Tensor]]:
        """Executes 1 decode/speculative step (`1 <= M <= 16`) via Full or Piecewise CUDA Graphs.

        Returns `(pred_ids_list, last_hidden_gpu [1, M, D], logits_gpu_or_None)`.
        Call `finalize_step(M, valid_kv_added)` after verifying drafted tokens!
        """
        M = len(step_tokens)
        sig = self._current_layout_signature()
        if self._captured_sig != sig:
            self.invalidate_graphs()
            self._captured_sig = sig

        plan = self._plans_by_m.get(M)
        if plan is None:
            plan = self._capture_plan(M)

        self._write_step_inputs(plan, step_tokens, self.cur_seq_len, tree_main_len=tree_main_len)
        comp_stream = torch.cuda.current_stream(self.device)
        assert self._sync_event is not None and self._done_event is not None
        assert plan.pred_ids_pinned_cpu is not None and plan.last_hidden_gpu is not None

        if plan.mode == "full_graph":
            assert plan.full_graph is not None
            for moe_m in self.moe_experts_by_layer.values():
                if moe_m.mode != "core_only":
                    moe_m.tlb_cache._page_hits += M
                    moe_m.tlb_cache._all_hit_fastpaths += 1
            plan.full_graph.replay()
            self._done_event.record(comp_stream)
            self._done_event.synchronize()
            self.last_aux_hidden_gpu = plan.aux_hidden_gpu
            preds = plan.pred_ids_pinned_cpu.tolist()
            h_ret = plan.last_pre_mixer_gpu if (self.arch_kind == "qwen4_exp" and plan.last_pre_mixer_gpu is not None) else plan.last_hidden_gpu
            return preds, h_ret, (plan.logits_gpu if return_logits else None)

        # Piecewise Layer-Fused Graph Execution (`SharedMLP_r` GPU overlapped with CPU TLB + 22.9 GB/s DMA!)
        assert plan.entry_graph is not None
        R = len(plan.moe_layer_indices)
        plan.entry_graph.replay()

        for r_i in range(R):
            l_idx = plan.moe_layer_indices[r_i]
            moe_m = self.moe_experts_by_layer[l_idx]
            tlb = moe_m.tlb_cache

            # 1. Record D2H completion point from `entry_graph` / `moe_and_next_graphs[r_i - 1]`
            self._sync_event.record(comp_stream)

            # 2. Immediately launch `shared_graphs[r_i]` so GPU runs `SharedMLP` while CPU checks TLB!
            plan.shared_graphs[r_i].replay()

            # 3. Wait ONLY for the 80-byte pinned D2H index transfer (NOT for `shared_graphs[r_i]`)!
            self._sync_event.synchronize()
            n_cur, n_la = plan.d2h_numels[r_i]
            if n_la > 0:
                combined = tlb._d2h_pinned_cpu[: n_cur + n_la].tolist()
                cur_flat = combined[:n_cur]
                next_la = [int(x) for x in combined[n_cur:] if int(x) >= 0]
                if next_la and moe_m.tlb_strategy == "lookahead_overlap":
                    moe_m._queued_lookahead_experts = next_la
            else:
                cur_flat = tlb._d2h_pinned_cpu[:n_cur].tolist()

            # 4. Stage any L3 `nvme_mmap` misses onto `dma_stream` via 32-slot pinned ring while GPU finishes `SharedMLP`!
            tlb.stage_synced_topk(plan.topk_idx_bufs[r_i], cur_flat)
            tlb._serviced_topk_ptr = 0
            tlb._serviced_topk_numel = 0
            had_dma = False
            if tlb._dma_in_flight and tlb._dma_event is not None:
                comp_stream.wait_event(tlb._dma_event)
                tlb._dma_in_flight = False
                had_dma = True

            # 5. Replay fused `MoE_r + PreMoE_{r+1}` (or `MoE_{R-1} + norm + lm_head + argmax`)!
            plan.moe_and_next_graphs[r_i].replay()
            if had_dma or moe_m._queued_lookahead_experts:
                tlb.record_compute_read(comp_stream)
            moe_m._dispatch_queued_lookahead()

        self._done_event.record(comp_stream)
        self._done_event.synchronize()
        self.last_aux_hidden_gpu = plan.aux_hidden_gpu
        preds = plan.pred_ids_pinned_cpu.tolist()
        h_ret = plan.last_pre_mixer_gpu if (self.arch_kind == "qwen4_exp" and plan.last_pre_mixer_gpu is not None) else plan.last_hidden_gpu
        return preds, h_ret, (plan.logits_gpu if return_logits else None)

    @torch.no_grad()
    def finalize_step(self, total_step_tokens: int, valid_kv_added: int) -> None:
        """Advances `cur_seq_len` and rolls back/commits GDN & PLE states in `O(1)` (1-2 CUDA copies across all layers)."""
        M = int(total_step_tokens)
        v_add = int(valid_kv_added)
        if M > 1 and self.conv_slab is not None and self.step_conv_slab is not None:
            ck = int(self.conv_slab.shape[-1])
            self.conv_slab.copy_(self.step_conv_slab[..., v_add : v_add + ck])
            if v_add < M and v_add >= 1 and self.rec_slab is not None and self.step_rec_slab is not None:
                self.rec_slab.copy_(self.step_rec_slab[:, v_add - 1])
        if self.arch_kind == "qwen4_exp":
            if M > 1 and self.ple_conv_state is not None and self.ple_step_conv_buf is not None:
                s_len = int(self.ple_conv_state.shape[-1])
                self.ple_conv_state.copy_(self.ple_step_conv_buf[..., v_add : v_add + s_len])
            if M > 1 and self.qsa_tail_slab is not None and self.qsa_step_window_slab is not None:
                c_rat = max(1, int(self.qsa_compress_ratio))
                tot_valid = (int(self.cur_seq_len) % c_rat) + v_add
                start_slot = (tot_valid // c_rat) * c_rat
                new_tail_len = tot_valid % c_rat
                self.qsa_tail_slab.zero_()
                if new_tail_len > 0:
                    self.qsa_tail_slab[:, :new_tail_len, :].copy_(
                        self.qsa_step_window_slab[:, start_slot : start_slot + new_tail_len, :]
                    )
            if self.ple_token_history is not None and v_add > 0 and self._last_step_tokens:
                ctx_len = int(self.ple_token_history.shape[-1])
                accepted = self._last_step_tokens[:v_add]
                prev = self.ple_token_history[0].tolist()
                new_hist = (prev + accepted)[-ctx_len:]
                self.ple_token_history[0].copy_(torch.tensor(new_hist, dtype=torch.long, device="cpu"))
        self.cur_seq_len += v_add
