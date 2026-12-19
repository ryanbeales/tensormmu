"""Fast NVRTC CUDA Kernels & Model Patches for Mistral 5 / NemoChonk (`NemoChonk-Nano-95B-A7B-Preview`).

Provides:
  1. `dequantize_mxfp4_gpu`: Vectorized OCP MXFP4 (E2M1 nibbles + UE8M0 block-32 scales) dequantizer.
  2. `nemochonk_gdp_recurrent_cuda`: Single-launch register-resident NVRTC CUDA C++ kernel for
     Gated DeltaProduct (`GDP`, `P` Householder updates per token) + L2 Q/K norm + Mamba2 gated
     per-head RMSNorm, eliminating Python loops during both prefill and decode.
  3. 2-Matrix Non-Gated (`clamped_relu2`) MoE NVRTC CUDA C++ kernels supporting `UINT4`, `UINT3+RHT64`,
     and `UINT2+RHT64` across both L1 GPU VRAM (`slot >= 0`) and L2 Zero-Copy Pinned Host RAM (`slot <= -2`).
  4. `install_nemochonk_patches(model)`: Attaches `NemoChonkRoutedExpertsWrapper` to `NemoChonkShortcutMoE`
     (so `SparseMoETLBExperts` and `compile_streaming_moe_to_nvm` plug in seamlessly) and installs
     the fused GDP CUDA kernel on all `NemoChonkGDP` layers.
"""

from __future__ import annotations

import ctypes
import types
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from runtime.nvrtc_utils import compile_nvrtc_binary

_MXFP4_E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_MXFP4_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


@torch.no_grad()
def dequantize_mxfp4_gpu(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantizes OCP MXFP4 (`uint8 [..., N, K // 2]` + `uint8 [..., N, K // 32]`) to `out_dtype`."""
    dev = weight.device
    lut = _MXFP4_LUT_CACHE.get(dev)
    if lut is None:
        lut = torch.tensor(_MXFP4_E2M1_LUT, dtype=torch.float32, device=dev)
        _MXFP4_LUT_CACHE[dev] = lut
    lo = lut[(weight & 0x0F).long()]
    hi = lut[((weight >> 4) & 0x0F).long()]
    *prefix, n_out, k_half = weight.shape
    k_in = k_half * 2
    vals = torch.stack((lo, hi), dim=-1).reshape(*prefix, n_out, k_in // 32, 32)
    scale_f32 = torch.exp2(weight_scale.to(torch.float32) - 127.0).unsqueeze(-1)
    return (vals * scale_f32).reshape(*prefix, n_out, k_in).to(out_dtype)


class NemoChonkClampedRelu2(nn.Module):
    """Activation marker module for NemoChonk's `relu(c * tanh(x / c))^2` (`act_kind = 3`)."""

    def __init__(self, clamp_scale: float = 16.0) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.clamp_scale * torch.tanh(x.float() / self.clamp_scale)
        return F.relu(c).pow(2).to(x.dtype)


class NemoChonkRoutedExpertsWrapper(nn.Module):
    """Wraps `NemoChonkShortcutMoE`'s MXFP4 buffers behind a `SparseMoETLBExperts`-compatible interface."""

    def __init__(self, parent_moe: nn.Module) -> None:
        super().__init__()
        self.num_experts = int(getattr(parent_moe, "num_experts", 512))
        self.d_model = int(getattr(parent_moe, "expert_latent_dim", 768))
        self.d_ffn = int(getattr(parent_moe, "expert_hidden_dim", 4096))
        self.clamp_scale = float(getattr(parent_moe, "clamp_scale", 16.0))
        self.act_fn = NemoChonkClampedRelu2(self.clamp_scale)
        self.is_gated = False
        # Store non-submodule reference to parent MoE for fallback MXFP4 execution
        self.__dict__["_parent_moe_ref"] = parent_moe

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        parent = self.__dict__["_parent_moe_ref"]
        dtype = hidden_states.dtype
        z_in = hidden_states.reshape(-1, self.d_model)
        flat_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        flat_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        z_out = torch.zeros_like(z_in, dtype=torch.float32)
        for eid in torch.unique(flat_idx).tolist():
            tok_pos, slot_pos = torch.where(flat_idx == eid)
            w1 = dequantize_mxfp4_gpu(parent.experts_w1_weight[eid], parent.experts_w1_scale[eid], dtype)
            w2 = dequantize_mxfp4_gpu(parent.experts_w2_weight[eid], parent.experts_w2_scale[eid], dtype)
            h = self.act_fn(F.linear(z_in[tok_pos], w1))
            out = F.linear(h, w2).float() * flat_w[tok_pos, slot_pos].unsqueeze(-1)
            z_out.index_add_(0, tok_pos, out)
        return z_out.to(dtype)


# ---------------------------------------------------------------------------
# Self-Contained NVRTC CUDA C++ Kernels (Zero CUDA Toolkit Header Includes)
# ---------------------------------------------------------------------------

_NEMOCHONK_CUDA_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned char uint8_t;

__device__ __forceinline__ float bf16_to_f32(bf16_t u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    unsigned int x = __float_as_uint(f);
    if ((x & 0x7fffffffU) > 0x7f800000U) return (bf16_t)0x7fc0U;
    unsigned int lsb = (x >> 16) & 1U;
    x += 0x7FFFU + lsb;
    return (bf16_t)(x >> 16);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

__device__ __forceinline__ float clamped_relu2_f32(float x) {
    float c = 16.0f * tanhf(x * 0.0625f);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ unsigned int ld_cs_u32(const unsigned int* p) {
    unsigned int v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ bf16_t ld_cs_bf16(const bf16_t* p) {
    unsigned short v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return (bf16_t)v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

#define RHT64_SIGN_MASK 0x9E3779B97F4A7C15ULL

__device__ __forceinline__ float rht64_sign(int k) {
    return ((RHT64_SIGN_MASK >> (k & 63)) & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void rht64_wht_warp_2elem(float& v0, float& v1, int lane) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffU, v0, step);
        float o1 = __shfl_xor_sync(0xffffffffU, v1, step);
        int bit = (lane & step) != 0;
        v0 = bit ? (o0 - v0) : (v0 + o0);
        v1 = bit ? (o1 - v1) : (v1 + o1);
    }
}

__device__ __forceinline__ void rht64_fwd_warp_2elem(float& v0, float& v1, int lane) {
    v0 *= rht64_sign(lane << 1);
    v1 *= rht64_sign((lane << 1) + 1);
    rht64_wht_warp_2elem(v0, v1, lane);
    v0 *= 0.125f;
    v1 *= 0.125f;
}

__device__ __forceinline__ float rht64_fwd_smem64(float val, int tid, float* s_w) {
    val *= rht64_sign(tid);
    s_w[tid] = val;
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 64; stride <<= 1) {
        float peer = s_w[tid ^ stride];
        float nv = (tid & stride) ? (peer - val) : (val + peer);
        __syncthreads();
        val = nv;
        s_w[tid] = val;
        __syncthreads();
    }
    val *= 0.125f;
    s_w[tid] = val;
    __syncthreads();
    return val;
}

// =========================================================================
// 1. Fused Gated DeltaProduct (GDP) Recurrent + Mamba2 Gated RMSNorm Kernel
//    State layout: [B, H, Dv, Dk] in FP32 (matching modeling_nemochonk.py)
//    Grid: (B * H,), Block: (128,)  (requires Dk <= 128, Dv <= 128)
// =========================================================================
extern "C" __global__ void nemochonk_gdp_recurrent_kernel(
    const bf16_t* __restrict__ q_bf16,        // [B, S, H, Dk]
    const bf16_t* __restrict__ k_bf16,        // [B, S, H, P, Dk]
    const bf16_t* __restrict__ v_bf16,        // [B, S, H, P, Dv]
    const bf16_t* __restrict__ z_bf16,        // [B, S, H, Dv]
    const bf16_t* __restrict__ a_bf16,        // [B, S, H]
    const bf16_t* __restrict__ b_bf16,        // [B, S, H, P]
    const bf16_t* __restrict__ A_log_bf16,    // [H]
    const bf16_t* __restrict__ dt_bias_bf16,  // [H]
    const bf16_t* __restrict__ o_norm_bf16,   // [H * Dv]
    float* __restrict__ state_f32,            // [B, H, Dv, Dk] (in-place read/write)
    float* __restrict__ step_states_f32,      // [S, B, H, Dv, Dk] or nullptr (speculative rollback)
    bf16_t* __restrict__ out_bf16,            // [B, S, H, Dv]
    int B,
    int S,
    int H,
    int P,
    int Dk,
    int Dv,
    int has_init_state,
    int has_decay_lb,
    float decay_lb,
    float rms_norm_eps
) {
    const int bh = blockIdx.x;
    if (bh >= B * H) return;
    const int b = bh / H;
    const int h = bh % H;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ float s_decay;

    // Each thread tid < Dv holds row `tid` of `state[tid, 0..Dk-1]` in registers!
    float s_row[128];
    const long long state_base = (long long)bh * (long long)(Dv * Dk);
    if (tid < Dv) {
        if (has_init_state) {
            const long long row_off = state_base + (long long)tid * Dk;
            for (int d = 0; d < Dk; ++d) {
                s_row[d] = state_f32[row_off + d];
            }
        } else {
            for (int d = 0; d < Dk; ++d) {
                s_row[d] = 0.0f;
            }
        }
    }

    const float neg_exp_A = -expf(bf16_to_f32(A_log_bf16[h]));
    const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    const float inv_sqrt_dk = rsqrtf((float)Dk);
    const float onorm_w = (tid < Dv) ? bf16_to_f32(o_norm_bf16[h * Dv + tid]) : 1.0f;

    for (int t = 0; t < S; ++t) {
        const long long bth = ((long long)b * S + t) * H + h;

        // Compute scalar decay for this (b, t, h)
        if (tid == 0) {
            float a_val = bf16_to_f32(a_bf16[bth]);
            float g = neg_exp_A * softplus_f32(a_val + dt_b);
            if (has_decay_lb && g < decay_lb) g = decay_lb;
            s_decay = expf(g);
        }
        __syncthreads();
        const float dec = s_decay;

        if (tid < Dv) {
            for (int d = 0; d < Dk; ++d) {
                s_row[d] *= dec;
            }
        }

        // Apply P sequential Householder updates
        for (int p = 0; p < P; ++p) {
            const long long bthp = bth * P + p;
            float kv = (tid < Dk) ? bf16_to_f32(k_bf16[bthp * Dk + tid]) : 0.0f;
            float ksq = warp_sum(kv * kv);
            if (lane == 0) s_red[warp] = ksq;
            __syncthreads();
            if (tid == 0) {
                float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                s_inv = rsqrtf(tot + 1e-6f);
            }
            __syncthreads();
            if (tid < Dk) {
                s_k[tid] = kv * s_inv;
            }
            __syncthreads();

            if (tid < Dv) {
                float bt = 1.0f / (1.0f + __expf(-bf16_to_f32(b_bf16[bthp])));
                float vt = bf16_to_f32(v_bf16[bthp * Dv + tid]);
                float pred = 0.0f;
                for (int d = 0; d < Dk; ++d) {
                    pred = fmaf(s_row[d], s_k[d], pred);
                }
                float delta = (vt - pred) * bt;
                for (int d = 0; d < Dk; ++d) {
                    s_row[d] = fmaf(delta, s_k[d], s_row[d]);
                }
            }
            __syncthreads();
        }

        // Load and L2-normalize q, scale by Dk^-0.5
        float qv = (tid < Dk) ? bf16_to_f32(q_bf16[bth * Dk + tid]) : 0.0f;
        float qsq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = qsq;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_inv = rsqrtf(tot + 1e-6f) * inv_sqrt_dk;
        }
        __syncthreads();
        if (tid < Dk) {
            s_q[tid] = qv * s_inv;
        }
        __syncthreads();

        // Compute o_t = state @ q_t and Mamba2 gated per-head RMSNorm
        float u_val = 0.0f;
        if (tid < Dv) {
            float o_t = 0.0f;
            for (int d = 0; d < Dk; ++d) {
                o_t = fmaf(s_row[d], s_q[d], o_t);
            }
            float z_val = bf16_to_f32(z_bf16[bth * Dv + tid]);
            u_val = o_t * silu_f32(z_val);
        }
        float usq = warp_sum(u_val * u_val);
        if (lane == 0) s_red[warp] = usq;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_inv = rsqrtf(tot / (float)Dv + rms_norm_eps);
        }
        __syncthreads();

        if (tid < Dv) {
            out_bf16[bth * Dv + tid] = f32_to_bf16(u_val * s_inv * onorm_w);
            if (step_states_f32 != nullptr) {
                const long long step_row_off = ((long long)t * (long long)(B * H) + (long long)bh) * (long long)(Dv * Dk) + (long long)tid * Dk;
                for (int d = 0; d < Dk; ++d) {
                    step_states_f32[step_row_off + d] = s_row[d];
                }
            }
        }
        __syncthreads();
    }

    if (tid < Dv) {
        const long long row_off = state_base + (long long)tid * Dk;
        for (int d = 0; d < Dk; ++d) {
            state_f32[row_off + d] = s_row[d];
        }
    }
}

// =========================================================================
// 2. 2-Matrix Non-Gated MoE Kernels (`w1 [d_ffn, d_model]`, `w2 [d_model, d_ffn]`)
//    Supports `UINT4`, `UINT3+RHT64`, and `UINT2+RHT64` in BOTH L1 VRAM and L2 Zero-Copy RAM!
// =========================================================================

#define MAX_M 16
#define TILE_K 512

__device__ __forceinline__ float extract_q3_val(unsigned int w0, unsigned int w1, unsigned int w2, int ii, float mn, float sc) {
    unsigned int q;
    if (ii < 10) q = (w0 >> (ii * 3)) & 7U;
    else if (ii == 10) q = ((w0 >> 30) & 3U) | ((w1 & 1U) << 2);
    else if (ii < 21) q = (w1 >> (1 + (ii - 11) * 3)) & 7U;
    else if (ii == 21) q = ((w1 >> 31) & 1U) | ((w2 & 3U) << 1);
    else q = (w2 >> (2 + (ii - 22) * 3)) & 7U;
    return (float)q * sc + mn;
}

// 2a. UINT4 2-Matrix Up + Clamped ReLU^2 Kernel (pairs with existing moe_uint4_down_accum_kernel!)
extern "C" __global__ void moe_2mat_u4_up_act_kernel(
    const bf16_t* __restrict__ x_bf16,        // [T, d_model]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const uint8_t* __restrict__ l2_pages,     // [l2_slots, page_bytes] or nullptr
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_model,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int group_size,
    int page_bytes,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    __shared__ float s_x[MAX_M][TILE_K];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    const int slot = active_slots[u];
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);

    const uint8_t* w1_q4 = page + off_gu_q4;
    const bf16_t* w1_wmin = (const bf16_t*)(page + off_gu_wmin);
    const bf16_t* w1_scale = (const bf16_t*)(page + off_gu_scale);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int total_pairs = d_pad_half;
    const int total_u32 = total_pairs >> 2;

    for (int k0 = 0; k0 < d_model; k0 += TILE_K) {
        const int tile_len = (k0 + TILE_K <= d_model) ? TILE_K : (d_model - k0);
        for (int m = 0; m < m_cnt; ++m) {
            const int tok = active_tok_ids[u * MAX_M + m];
            const bf16_t* x_row = x_bf16 + (size_t)tok * (size_t)d_model + k0;
            for (int kk = tid; kk < tile_len; kk += blockDim.x) {
                s_x[m][kk] = bf16_to_f32(x_row[kk]);
            }
            for (int kk = tile_len + tid; kk < ((tile_len + 7) & ~7); kk += blockDim.x) {
                s_x[m][kk] = 0.0f;
            }
        }
        __syncthreads();

        if (row < d_ffn) {
            const unsigned int* row_q4 = (const unsigned int*)(w1_q4 + (size_t)row * (size_t)d_pad_half);
            const bf16_t* row_mn = w1_wmin + (size_t)row * (size_t)n_groups_d;
            const bf16_t* row_sc = w1_scale + (size_t)row * (size_t)n_groups_d;

            const int u32_start = k0 >> 3;
            const int u32_end = ((k0 + tile_len + 7) >> 3);
            const int u32_lim = (u32_end < total_u32) ? u32_end : total_u32;

            for (int idx = u32_start + lane; idx < u32_lim; idx += 32) {
                const int k_abs = idx << 3;
                const int k_loc = k_abs - k0;
                const int g = k_abs / group_size;
                const float mn = bf16_to_f32(ld_cs_bf16(row_mn + g));
                const float sc = bf16_to_f32(ld_cs_bf16(row_sc + g));
                const unsigned int p = ld_cs_u32(row_q4 + idx);
                const float w0 = (float)((p >>  0) & 0x0FU) * sc + mn;
                const float w1 = (float)((p >>  4) & 0x0FU) * sc + mn;
                const float w2 = (float)((p >>  8) & 0x0FU) * sc + mn;
                const float w3 = (float)((p >> 12) & 0x0FU) * sc + mn;
                const float w4 = (float)((p >> 16) & 0x0FU) * sc + mn;
                const float w5 = (float)((p >> 20) & 0x0FU) * sc + mn;
                const float w6 = (float)((p >> 24) & 0x0FU) * sc + mn;
                const float w7 = (float)((p >> 28) & 0x0FU) * sc + mn;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        const float* sx = &s_x[m][k_loc];
                        acc[m] += w0 * sx[0] + w1 * sx[1] + w2 * sx[2] + w3 * sx[3]
                                + w4 * sx[4] + w5 * sx[5] + w6 * sx[6] + w7 * sx[7];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        for (int m = 0; m < m_cnt; ++m) {
            float val = warp_sum(acc[m]);
            if (lane == 0) {
                inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + row] = clamped_relu2_f32(val);
            }
        }
    }
}

// 2b. Repack 2-Matrix UINT4 page -> 2-Matrix UINT3+RHT64 page (w1 rows + column-major w2)
extern "C" __global__ void moe_2mat_repack_u4_w1_to_q3_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_q3_page,
    int d_model,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int row_bytes,
    int use_rht64
) {
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    if (row >= d_ffn || g >= n_groups_d) return;
    const int tid = threadIdx.x; // 0..63

    __shared__ float s_w[64];
    __shared__ float s_min;
    __shared__ float s_sc;
    __shared__ unsigned int s_q[64];

    const uint8_t* q4_base = src_u4_page + off_gu_q4 + (size_t)row * (size_t)d_pad_half + g * 32;
    const bf16_t* mn_base = (const bf16_t*)(src_u4_page + off_gu_wmin);
    const bf16_t* sc_base = (const bf16_t*)(src_u4_page + off_gu_scale);

    const float mn0 = bf16_to_f32(mn_base[(size_t)row * (size_t)n_groups_d + g]);
    const float sc0 = bf16_to_f32(sc_base[(size_t)row * (size_t)n_groups_d + g]);
    const uint8_t pb = q4_base[tid >> 1];
    const float q4 = (float)((tid & 1) ? ((pb >> 4) & 0x0F) : (pb & 0x0F));
    float w = q4 * sc0 + mn0;

    if (use_rht64) {
        w = rht64_fwd_smem64(w, tid, s_w);
    } else {
        s_w[tid] = w;
        __syncthreads();
    }

    if (tid == 0) {
        float mn = s_w[0], mx = s_w[0];
        for (int i = 1; i < 64; ++i) {
            if (s_w[i] < mn) mn = s_w[i];
            if (s_w[i] > mx) mx = s_w[i];
        }
        float sc = (mx - mn) * (1.0f / 7.0f);
        if (sc < 1e-8f) sc = 1e-8f;
        s_min = bf16_to_f32(f32_to_bf16(mn));
        s_sc = bf16_to_f32(f32_to_bf16(sc));
    }
    __syncthreads();

    int qi = __float2int_rn((w - s_min) / s_sc);
    if (qi < 0) qi = 0;
    if (qi > 7) qi = 7;
    s_q[tid] = (unsigned int)qi;
    __syncthreads();

    uint8_t* dst_row = dst_q3_page + (size_t)row * (size_t)row_bytes;
    if (tid < 6) {
        int half = tid / 3;
        int w_idx = tid % 3;
        const unsigned int* qh = s_q + half * 32;
        unsigned int packed = 0U;
        if (w_idx == 0) {
            for (int i = 0; i < 10; ++i) packed |= (qh[i] << (i * 3));
            packed |= ((qh[10] & 0x3U) << 30);
        } else if (w_idx == 1) {
            packed |= ((qh[10] >> 2) & 0x1U);
            for (int i = 0; i < 10; ++i) packed |= (qh[11 + i] << (1 + i * 3));
            packed |= ((qh[21] & 0x1U) << 31);
        } else {
            packed |= ((qh[21] >> 1) & 0x3U);
            for (int i = 0; i < 10; ++i) packed |= (qh[22 + i] << (2 + i * 3));
        }
        ((unsigned int*)(dst_row + g * 24))[tid] = packed;
    } else if (tid == 6) {
        bf16_t* ms = (bf16_t*)(dst_row + n_groups_d * 24 + g * 4);
        ms[0] = f32_to_bf16(s_min);
        ms[1] = f32_to_bf16(s_sc);
    }
}

extern "C" __global__ void moe_2mat_repack_u4_w2_to_q3_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_q3_page,
    int d_model,
    int d_ffn,
    int i_pad_half,
    int n_groups_i,
    int n_groups_d,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale,
    int off_slabs,
    int row_bytes,
    int use_rht64
) {
    const int j = blockIdx.x;
    const int g = blockIdx.y;
    if (j >= d_ffn || g >= n_groups_d) return;
    const int tid = threadIdx.x; // 0..63
    const int r = g * 64 + tid;

    __shared__ float s_w[64];
    __shared__ float s_min;
    __shared__ float s_sc;
    __shared__ unsigned int s_q[64];

    const uint8_t* dn_q4 = src_u4_page + off_dn_q4;
    const bf16_t* dn_mn = (const bf16_t*)(src_u4_page + off_dn_wmin);
    const bf16_t* dn_sc = (const bf16_t*)(src_u4_page + off_dn_scale);

    float w = 0.0f;
    if (r < d_model) {
        const int gi = j >> 6;
        const float mn0 = bf16_to_f32(dn_mn[(size_t)r * (size_t)n_groups_i + gi]);
        const float sc0 = bf16_to_f32(dn_sc[(size_t)r * (size_t)n_groups_i + gi]);
        const uint8_t pb = dn_q4[(size_t)r * (size_t)i_pad_half + (j >> 1)];
        const float q4 = (float)((j & 1) ? ((pb >> 4) & 0x0F) : (pb & 0x0F));
        w = q4 * sc0 + mn0;
    }

    if (use_rht64) {
        w = rht64_fwd_smem64(w, tid, s_w);
    } else {
        s_w[tid] = w;
        __syncthreads();
    }

    if (tid == 0) {
        float mn = s_w[0], mx = s_w[0];
        for (int i = 1; i < 64; ++i) {
            if (s_w[i] < mn) mn = s_w[i];
            if (s_w[i] > mx) mx = s_w[i];
        }
        float sc = (mx - mn) * (1.0f / 7.0f);
        if (sc < 1e-8f) sc = 1e-8f;
        s_min = bf16_to_f32(f32_to_bf16(mn));
        s_sc = bf16_to_f32(f32_to_bf16(sc));
    }
    __syncthreads();

    int qi = __float2int_rn((w - s_min) / s_sc);
    if (qi < 0) qi = 0;
    if (qi > 7) qi = 7;
    s_q[tid] = (unsigned int)qi;
    __syncthreads();

    uint8_t* dst_row = dst_q3_page + off_slabs + (size_t)j * (size_t)row_bytes;
    if (tid < 6) {
        int half = tid / 3;
        int w_idx = tid % 3;
        const unsigned int* qh = s_q + half * 32;
        unsigned int packed = 0U;
        if (w_idx == 0) {
            for (int i = 0; i < 10; ++i) packed |= (qh[i] << (i * 3));
            packed |= ((qh[10] & 0x3U) << 30);
        } else if (w_idx == 1) {
            packed |= ((qh[10] >> 2) & 0x1U);
            for (int i = 0; i < 10; ++i) packed |= (qh[11 + i] << (1 + i * 3));
            packed |= ((qh[21] & 0x1U) << 31);
        } else {
            packed |= ((qh[21] >> 1) & 0x3U);
            for (int i = 0; i < 10; ++i) packed |= (qh[22 + i] << (2 + i * 3));
        }
        ((unsigned int*)(dst_row + g * 24))[tid] = packed;
    } else if (tid == 6) {
        bf16_t* ms = (bf16_t*)(dst_row + n_groups_d * 24 + g * 4);
        ms[0] = f32_to_bf16(s_min);
        ms[1] = f32_to_bf16(s_sc);
    }
}

// 2c. Repack 2-Matrix UINT4 page -> 2-Matrix UINT2+RHT64 page
extern "C" __global__ void moe_2mat_repack_u4_w1_to_q2_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_q2_page,
    int d_model,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int row_bytes,
    int use_rht64
) {
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    if (row >= d_ffn || g >= n_groups_d) return;
    const int tid = threadIdx.x; // 0..63

    __shared__ float s_w[64];
    __shared__ float s_min;
    __shared__ float s_sc;
    __shared__ unsigned int s_q[64];

    const uint8_t* q4_base = src_u4_page + off_gu_q4 + (size_t)row * (size_t)d_pad_half + g * 32;
    const bf16_t* mn_base = (const bf16_t*)(src_u4_page + off_gu_wmin);
    const bf16_t* sc_base = (const bf16_t*)(src_u4_page + off_gu_scale);

    const float mn0 = bf16_to_f32(mn_base[(size_t)row * (size_t)n_groups_d + g]);
    const float sc0 = bf16_to_f32(sc_base[(size_t)row * (size_t)n_groups_d + g]);
    const uint8_t pb = q4_base[tid >> 1];
    const float q4 = (float)((tid & 1) ? ((pb >> 4) & 0x0F) : (pb & 0x0F));
    float w = q4 * sc0 + mn0;

    if (use_rht64) {
        w = rht64_fwd_smem64(w, tid, s_w);
    } else {
        s_w[tid] = w;
        __syncthreads();
    }

    if (tid == 0) {
        float mn = s_w[0], mx = s_w[0];
        for (int i = 1; i < 64; ++i) {
            if (s_w[i] < mn) mn = s_w[i];
            if (s_w[i] > mx) mx = s_w[i];
        }
        float sc = (mx - mn) * (1.0f / 3.0f);
        if (sc < 1e-8f) sc = 1e-8f;
        s_min = bf16_to_f32(f32_to_bf16(mn));
        s_sc = bf16_to_f32(f32_to_bf16(sc));
    }
    __syncthreads();

    int qi = __float2int_rn((w - s_min) / s_sc);
    if (qi < 0) qi = 0;
    if (qi > 3) qi = 3;
    s_q[tid] = (unsigned int)qi;
    __syncthreads();

    uint8_t* dst_row = dst_q2_page + (size_t)row * (size_t)row_bytes;
    if (tid < 4) {
        const unsigned int* qh = s_q + tid * 16;
        unsigned int packed = 0U;
        for (int i = 0; i < 16; ++i) packed |= (qh[i] << (i * 2));
        ((unsigned int*)(dst_row + g * 16))[tid] = packed;
    } else if (tid == 4) {
        bf16_t* ms = (bf16_t*)(dst_row + n_groups_d * 16 + g * 4);
        ms[0] = f32_to_bf16(s_min);
        ms[1] = f32_to_bf16(s_sc);
    }
}

extern "C" __global__ void moe_2mat_repack_u4_w2_to_q2_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_q2_page,
    int d_model,
    int d_ffn,
    int i_pad_half,
    int n_groups_i,
    int n_groups_d,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale,
    int off_slabs,
    int row_bytes,
    int use_rht64
) {
    const int j = blockIdx.x;
    const int g = blockIdx.y;
    if (j >= d_ffn || g >= n_groups_d) return;
    const int tid = threadIdx.x; // 0..63
    const int r = g * 64 + tid;

    __shared__ float s_w[64];
    __shared__ float s_min;
    __shared__ float s_sc;
    __shared__ unsigned int s_q[64];

    const uint8_t* dn_q4 = src_u4_page + off_dn_q4;
    const bf16_t* dn_mn = (const bf16_t*)(src_u4_page + off_dn_wmin);
    const bf16_t* dn_sc = (const bf16_t*)(src_u4_page + off_dn_scale);

    float w = 0.0f;
    if (r < d_model) {
        const int gi = j >> 6;
        const float mn0 = bf16_to_f32(dn_mn[(size_t)r * (size_t)n_groups_i + gi]);
        const float sc0 = bf16_to_f32(dn_sc[(size_t)r * (size_t)n_groups_i + gi]);
        const uint8_t pb = dn_q4[(size_t)r * (size_t)i_pad_half + (j >> 1)];
        const float q4 = (float)((j & 1) ? ((pb >> 4) & 0x0F) : (pb & 0x0F));
        w = q4 * sc0 + mn0;
    }

    if (use_rht64) {
        w = rht64_fwd_smem64(w, tid, s_w);
    } else {
        s_w[tid] = w;
        __syncthreads();
    }

    if (tid == 0) {
        float mn = s_w[0], mx = s_w[0];
        for (int i = 1; i < 64; ++i) {
            if (s_w[i] < mn) mn = s_w[i];
            if (s_w[i] > mx) mx = s_w[i];
        }
        float sc = (mx - mn) * (1.0f / 3.0f);
        if (sc < 1e-8f) sc = 1e-8f;
        s_min = bf16_to_f32(f32_to_bf16(mn));
        s_sc = bf16_to_f32(f32_to_bf16(sc));
    }
    __syncthreads();

    int qi = __float2int_rn((w - s_min) / s_sc);
    if (qi < 0) qi = 0;
    if (qi > 3) qi = 3;
    s_q[tid] = (unsigned int)qi;
    __syncthreads();

    uint8_t* dst_row = dst_q2_page + off_slabs + (size_t)j * (size_t)row_bytes;
    if (tid < 4) {
        const unsigned int* qh = s_q + tid * 16;
        unsigned int packed = 0U;
        for (int i = 0; i < 16; ++i) packed |= (qh[i] << (i * 2));
        ((unsigned int*)(dst_row + g * 16))[tid] = packed;
    } else if (tid == 4) {
        bf16_t* ms = (bf16_t*)(dst_row + n_groups_d * 16 + g * 4);
        ms[0] = f32_to_bf16(s_min);
        ms[1] = f32_to_bf16(s_sc);
    }
}

// 2d. 2-Matrix UINT3+RHT64 Up + Clamped ReLU^2 * weight Kernel (L1 VRAM + L2 Zero-Copy RAM!)
extern "C" __global__ void moe_2mat_q3_up_act_kernel(
    const bf16_t* __restrict__ x_bf16,        // [T, d_model]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, l1_page_bytes]
    const uint8_t* __restrict__ l2_pages,     // [l2_slots, l2_page_bytes] or nullptr
    const float* __restrict__ top_k_weights,  // [T * K]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ active_pair_ids,  // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int use_rht64
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    __shared__ float s_x[MAX_M][TILE_K];
    __shared__ float s_w[MAX_M];

    if (tid < m_cnt) {
        s_w[tid] = top_k_weights[active_pair_ids[u * MAX_M + tid]];
    }

    const int slot = active_slots[u];
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Load & optional RHT64-rotate x_bf16 into s_x (d_model <= TILE_K for NemoChonk 768!)
    for (int g0 = 0; g0 < n_groups_d; g0 += (TILE_K / 64)) {
        const int g_end = (g0 + (TILE_K / 64) < n_groups_d) ? (g0 + (TILE_K / 64)) : n_groups_d;
        const int g_cnt = g_end - g0;

        for (int idx = warp; idx < m_cnt * g_cnt; idx += 8) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const int g = g0 + g_loc;
            const int tok = active_tok_ids[u * MAX_M + m];
            const bf16_t* xr = x_bf16 + (size_t)tok * (size_t)d_model + g * 64;
            float v0 = bf16_to_f32(xr[lane << 1]);
            float v1 = bf16_to_f32(xr[(lane << 1) + 1]);
            if (use_rht64) {
                rht64_fwd_warp_2elem(v0, v1, lane);
            }
            s_x[m][g_loc * 64 + (lane << 1)] = v0;
            s_x[m][g_loc * 64 + (lane << 1) + 1] = v1;
        }
        __syncthreads();

        if (row < d_ffn) {
            const uint8_t* r_ptr = page + (size_t)row * (size_t)row_bytes;
            const bf16_t* ms_base = (const bf16_t*)(r_ptr + n_groups_d * 24);
            for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
                const int g = g0 + g_loc;
                const unsigned int* qp = (const unsigned int*)(r_ptr + g * 24);
                unsigned int w0 = ld_cs_u32(qp + (lane >> 4) * 3 + 0);
                unsigned int w1 = ld_cs_u32(qp + (lane >> 4) * 3 + 1);
                unsigned int w2 = ld_cs_u32(qp + (lane >> 4) * 3 + 2);
                const float mn = bf16_to_f32(ld_cs_bf16(ms_base + g * 2 + 0));
                const float sc = bf16_to_f32(ld_cs_bf16(ms_base + g * 2 + 1));

                const int hlane = lane & 15;
                const int i0 = hlane * 2;
                const int i1 = i0 + 1;
                const float fw0 = extract_q3_val(w0, w1, w2, i0, mn, sc);
                const float fw1 = extract_q3_val(w0, w1, w2, i1, mn, sc);
                const int k_off = g_loc * 64 + (lane >> 4) * 32 + i0;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        acc[m] = fmaf(fw0, s_x[m][k_off], acc[m]);
                        acc[m] = fmaf(fw1, s_x[m][k_off + 1], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        for (int m = 0; m < m_cnt; ++m) {
            float gv = warp_sum(acc[m]);
            if (lane == 0) {
                inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + row] = clamped_relu2_f32(gv) * s_w[m];
            }
        }
    }
}

// 2e. 2-Matrix UINT2+RHT64 Up + Clamped ReLU^2 * weight Kernel (L1 VRAM + L2 Zero-Copy RAM!)
extern "C" __global__ void moe_2mat_q2_up_act_kernel(
    const bf16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ tlb_pages,
    const uint8_t* __restrict__ l2_pages,
    const float* __restrict__ top_k_weights,
    const int* __restrict__ active_slots,
    const int* __restrict__ active_counts,
    const int* __restrict__ active_tok_ids,
    const int* __restrict__ active_pair_ids,
    const int* __restrict__ num_unique_ptr,
    float* __restrict__ inter_f32,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int use_rht64
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    __shared__ float s_x[MAX_M][TILE_K];
    __shared__ float s_w[MAX_M];

    if (tid < m_cnt) {
        s_w[tid] = top_k_weights[active_pair_ids[u * MAX_M + tid]];
    }

    const int slot = active_slots[u];
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int g0 = 0; g0 < n_groups_d; g0 += (TILE_K / 64)) {
        const int g_end = (g0 + (TILE_K / 64) < n_groups_d) ? (g0 + (TILE_K / 64)) : n_groups_d;
        const int g_cnt = g_end - g0;

        for (int idx = warp; idx < m_cnt * g_cnt; idx += 8) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const int g = g0 + g_loc;
            const int tok = active_tok_ids[u * MAX_M + m];
            const bf16_t* xr = x_bf16 + (size_t)tok * (size_t)d_model + g * 64;
            float v0 = bf16_to_f32(xr[lane << 1]);
            float v1 = bf16_to_f32(xr[(lane << 1) + 1]);
            if (use_rht64) {
                rht64_fwd_warp_2elem(v0, v1, lane);
            }
            s_x[m][g_loc * 64 + (lane << 1)] = v0;
            s_x[m][g_loc * 64 + (lane << 1) + 1] = v1;
        }
        __syncthreads();

        if (row < d_ffn) {
            const uint8_t* r_ptr = page + (size_t)row * (size_t)row_bytes;
            const bf16_t* ms_base = (const bf16_t*)(r_ptr + n_groups_d * 16);
            for (int g_loc = 0; g_loc < g_cnt; ++g_loc) {
                const int g = g0 + g_loc;
                const unsigned int* qp = (const unsigned int*)(r_ptr + g * 16);
                unsigned int w_word = ld_cs_u32(qp + (lane >> 3));
                const float mn = bf16_to_f32(ld_cs_bf16(ms_base + g * 2 + 0));
                const float sc = bf16_to_f32(ld_cs_bf16(ms_base + g * 2 + 1));

                const int sub = (lane & 7) * 2;
                const float fw0 = (float)((w_word >> (sub * 2)) & 3U) * sc + mn;
                const float fw1 = (float)((w_word >> ((sub + 1) * 2)) & 3U) * sc + mn;
                const int k_off = g_loc * 64 + (lane << 1);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        acc[m] = fmaf(fw0, s_x[m][k_off], acc[m]);
                        acc[m] = fmaf(fw1, s_x[m][k_off + 1], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        for (int m = 0; m < m_cnt; ++m) {
            float gv = warp_sum(acc[m]);
            if (lane == 0) {
                inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + row] = clamped_relu2_f32(gv) * s_w[m];
            }
        }
    }
}

// 2f. 2-Matrix UINT3+RHT64 Down Gather Kernel (L1 VRAM + L2 Zero-Copy RAM!)
#define DN_SPLIT_WARPS 8

extern "C" __global__ void moe_2mat_q3_down_gather_kernel(
    const float* __restrict__ inter_f32,
    const uint8_t* __restrict__ tlb_pages,
    const uint8_t* __restrict__ l2_pages,
    const int* __restrict__ active_slots,
    const int* __restrict__ active_counts,
    const int* __restrict__ active_pair_ids,
    const int* __restrict__ num_unique_ptr,
    float* __restrict__ partial_f32,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int off_slabs
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    const int g = blockIdx.x;
    if (g >= n_groups_d) return;

    __shared__ float s_red[DN_SPLIT_WARPS][MAX_M][64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot = active_slots[u];
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* dn_base0 = page + off_slabs;
    const int q3_off = g * 24;
    const int ms_off = n_groups_d * 24 + g * 4;
    const float* coeff_base = inter_f32 + (size_t)(u * MAX_M) * (size_t)d_ffn;

    const int chunk_j = (d_ffn + DN_SPLIT_WARPS - 1) / DN_SPLIT_WARPS;
    const int j_start = warp * chunk_j;
    const int j_end = (j_start + chunk_j < d_ffn) ? (j_start + chunk_j) : d_ffn;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int i0 = hlane * 2;
    const int i1 = i0 + 1;

    for (int j = j_start; j < j_end; ++j) {
        const uint8_t* dn_j = dn_base0 + (size_t)j * (size_t)row_bytes;
        const unsigned int* qp = (const unsigned int*)(dn_j + q3_off);
        unsigned int w0 = ld_cs_u32(qp + half * 3 + 0);
        unsigned int w1 = ld_cs_u32(qp + half * 3 + 1);
        unsigned int w2 = ld_cs_u32(qp + half * 3 + 2);
        const bf16_t* ms = (const bf16_t*)(dn_j + ms_off);
        const float mn = bf16_to_f32(ld_cs_bf16(ms + 0));
        const float sc = bf16_to_f32(ld_cs_bf16(ms + 1));

        const float fw0 = extract_q3_val(w0, w1, w2, i0, mn, sc);
        const float fw1 = extract_q3_val(w0, w1, w2, i1, mn, sc);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                float c = coeff_base[(size_t)m * (size_t)d_ffn + j];
                acc0[m] = fmaf(c, fw0, acc0[m]);
                acc1[m] = fmaf(c, fw1, acc1[m]);
            }
        }
    }

    for (int m = 0; m < m_cnt; ++m) {
        s_red[warp][m][half * 32 + i0] = acc0[m];
        s_red[warp][m][half * 32 + i1] = acc1[m];
    }
    __syncthreads();

    for (int m = warp; m < m_cnt; m += DN_SPLIT_WARPS) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < DN_SPLIT_WARPS; ++w) {
            sum0 += s_red[w][m][lane << 1];
            sum1 += s_red[w][m][(lane << 1) + 1];
        }
        const int pair_id = active_pair_ids[u * MAX_M + m];
        float* dst = partial_f32 + (size_t)pair_id * (size_t)d_model + g * 64;
        dst[lane << 1] = sum0;
        dst[(lane << 1) + 1] = sum1;
    }
}

// 2g. 2-Matrix UINT2+RHT64 Down Gather Kernel (L1 VRAM + L2 Zero-Copy RAM!)
extern "C" __global__ void moe_2mat_q2_down_gather_kernel(
    const float* __restrict__ inter_f32,
    const uint8_t* __restrict__ tlb_pages,
    const uint8_t* __restrict__ l2_pages,
    const int* __restrict__ active_slots,
    const int* __restrict__ active_counts,
    const int* __restrict__ active_pair_ids,
    const int* __restrict__ num_unique_ptr,
    float* __restrict__ partial_f32,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int off_slabs
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    const int g = blockIdx.x;
    if (g >= n_groups_d) return;

    __shared__ float s_red[DN_SPLIT_WARPS][MAX_M][64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot = active_slots[u];
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* dn_base0 = page + off_slabs;
    const int q2_off = g * 16;
    const int ms_off = n_groups_d * 16 + g * 4;
    const float* coeff_base = inter_f32 + (size_t)(u * MAX_M) * (size_t)d_ffn;

    const int chunk_j = (d_ffn + DN_SPLIT_WARPS - 1) / DN_SPLIT_WARPS;
    const int j_start = warp * chunk_j;
    const int j_end = (j_start + chunk_j < d_ffn) ? (j_start + chunk_j) : d_ffn;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int sub = (lane & 7) * 2;
    for (int j = j_start; j < j_end; ++j) {
        const uint8_t* dn_j = dn_base0 + (size_t)j * (size_t)row_bytes;
        const unsigned int* qp = (const unsigned int*)(dn_j + q2_off);
        unsigned int w_word = ld_cs_u32(qp + (lane >> 3));
        const bf16_t* ms = (const bf16_t*)(dn_j + ms_off);
        const float mn = bf16_to_f32(ld_cs_bf16(ms + 0));
        const float sc = bf16_to_f32(ld_cs_bf16(ms + 1));

        const float fw0 = (float)((w_word >> (sub * 2)) & 3U) * sc + mn;
        const float fw1 = (float)((w_word >> ((sub + 1) * 2)) & 3U) * sc + mn;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                float c = coeff_base[(size_t)m * (size_t)d_ffn + j];
                acc0[m] = fmaf(c, fw0, acc0[m]);
                acc1[m] = fmaf(c, fw1, acc1[m]);
            }
        }
    }

    for (int m = 0; m < m_cnt; ++m) {
        s_red[warp][m][lane << 1] = acc0[m];
        s_red[warp][m][(lane << 1) + 1] = acc1[m];
    }
    __syncthreads();

    for (int m = warp; m < m_cnt; m += DN_SPLIT_WARPS) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < DN_SPLIT_WARPS; ++w) {
            sum0 += s_red[w][m][lane << 1];
            sum1 += s_red[w][m][(lane << 1) + 1];
        }
        const int pair_id = active_pair_ids[u * MAX_M + m];
        float* dst = partial_f32 + (size_t)pair_id * (size_t)d_model + g * 64;
        dst[lane << 1] = sum0;
        dst[(lane << 1) + 1] = sum1;
    }
}
__device__ __forceinline__ int dp4a_u8_s8(unsigned int a_u8x4, unsigned int b_s8x4, int acc) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8x4), "r"(b_s8x4), "r"(acc));
    return out;
}

__device__ __forceinline__ float half_warp_sum16(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffU, v, offset);
    }
    return v;
}

__device__ __forceinline__ void unpack_q3_half32_to_u8x4(
    unsigned int w0,
    unsigned int w1,
    unsigned int w2,
    uint2 out_u2[4]
) {
    unsigned int u[8];
    u[0] = ((w0 >>  0) & 7U) | (((w0 >>  3) & 7U) << 8) | (((w0 >>  6) & 7U) << 16) | (((w0 >>  9) & 7U) << 24);
    u[1] = ((w0 >> 12) & 7U) | (((w0 >> 15) & 7U) << 8) | (((w0 >> 18) & 7U) << 16) | (((w0 >> 21) & 7U) << 24);
    unsigned int q10 = ((w0 >> 30) & 3U) | ((w1 & 1U) << 2);
    u[2] = ((w0 >> 24) & 7U) | (((w0 >> 27) & 7U) << 8) | (q10 << 16) | (((w1 >> 1) & 7U) << 24);
    u[3] = ((w1 >>  4) & 7U) | (((w1 >>  7) & 7U) << 8) | (((w1 >> 10) & 7U) << 16) | (((w1 >> 13) & 7U) << 24);
    u[4] = ((w1 >> 16) & 7U) | (((w1 >> 19) & 7U) << 8) | (((w1 >> 22) & 7U) << 16) | (((w1 >> 25) & 7U) << 24);
    unsigned int q21 = ((w1 >> 31) & 1U) | ((w2 & 3U) << 1);
    u[5] = ((w1 >> 28) & 7U) | (q21 << 8) | (((w2 >> 2) & 7U) << 16) | (((w2 >> 5) & 7U) << 24);
    u[6] = ((w2 >>  8) & 7U) | (((w2 >> 11) & 7U) << 8) | (((w2 >> 14) & 7U) << 16) | (((w2 >> 17) & 7U) << 24);
    u[7] = ((w2 >> 20) & 7U) | (((w2 >> 23) & 7U) << 8) | (((w2 >> 26) & 7U) << 16) | (((w2 >> 29) & 7U) << 24);
    out_u2[0] = make_uint2(u[0], u[1]);
    out_u2[1] = make_uint2(u[2], u[3]);
    out_u2[2] = make_uint2(u[4], u[5]);
    out_u2[3] = make_uint2(u[6], u[7]);
}

__device__ __forceinline__ uint2 unpack_q2_8_to_u8x4(unsigned int w16) {
    unsigned int lo = ((w16 >> 0) & 3U) | (((w16 >> 2) & 3U) << 8) | (((w16 >> 4) & 3U) << 16) | (((w16 >> 6) & 3U) << 24);
    unsigned int hi = ((w16 >> 8) & 3U) | (((w16 >> 10) & 3U) << 8) | (((w16 >> 12) & 3U) << 16) | (((w16 >> 14) & 3U) << 24);
    return make_uint2(lo, hi);
}

#define TILE_DP4A_GROUPS 16

// 2h. W3A8-dp4a 2-Matrix Up + Clamped ReLU^2 * weight Kernel (2 rows/warp, L1 VRAM + L2 Zero-Copy RAM!)
extern "C" __global__ void moe_2mat_q3_dp4a_up_act_kernel(
    const uint2* __restrict__ x_q8_nat,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_sum,
    const uint8_t* __restrict__ tlb_pages,
    const uint8_t* __restrict__ l2_pages,
    const float* __restrict__ top_k_weights,
    const int* __restrict__ active_slots,
    const int* __restrict__ active_counts,
    const int* __restrict__ active_tok_ids,
    const int* __restrict__ active_pair_ids,
    const int* __restrict__ num_unique_ptr,
    float* __restrict__ inter_f32,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;
    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    __shared__ uint2 s_xq8[MAX_M][8][TILE_DP4A_GROUPS];
    __shared__ float s_xsc[MAX_M][TILE_DP4A_GROUPS];
    __shared__ float s_xsum[MAX_M][TILE_DP4A_GROUPS];
    __shared__ int s_toks[MAX_M];
    __shared__ float s_w[MAX_M];

    const int tid = threadIdx.x;
    const int half_warp = tid >> 4;   // 0..15 (16 rows per 256-thread block!)
    const int gt = tid & 15;          // group index 0..15 within tile
    const int row = blockIdx.x * (blockDim.x >> 4) + half_warp;

    if (tid < m_cnt) {
        s_toks[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&top_k_weights[active_pair_ids[u * MAX_M + tid]]);
    }
    __syncthreads();

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* w_ptr = (row < d_ffn) ? (page + (size_t)row * (size_t)row_bytes) : nullptr;
    const unsigned int* w_u32 = (const unsigned int*)w_ptr;
    const unsigned int* w_ms = (row < d_ffn) ? (const unsigned int*)(w_ptr + n_groups_d * 24) : nullptr;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int base_g = 0; base_g < n_groups_d; base_g += TILE_DP4A_GROUPS) {
        const int g_cnt = (base_g + TILE_DP4A_GROUPS <= n_groups_d) ? TILE_DP4A_GROUPS : (n_groups_d - base_g);
        const int g8 = g_cnt << 3;
        const int total_u2 = m_cnt * g8;
        for (int idx = tid; idx < total_u2; idx += blockDim.x) {
            const int m = idx / g8;
            const int rem = idx - m * g8;
            const int g_loc = rem >> 3;
            const int p = rem & 7;
            const size_t g_abs = (size_t)s_toks[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xq8[m][p][g_loc ^ ((p << 1) & 15)] = __ldg(&x_q8_nat[(g_abs << 3) + (size_t)p]);
        }
        const int total_mg = m_cnt * g_cnt;
        for (int idx = tid; idx < total_mg; idx += blockDim.x) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const size_t g_abs = (size_t)s_toks[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xsc[m][g_loc] = __ldg(&x_scale[g_abs]);
            s_xsum[m][g_loc] = __ldg(&x_sum[g_abs]);
        }
        __syncthreads();

        if (row < d_ffn && gt < g_cnt) {
            const int g = base_g + gt;
            const unsigned int wm = ld_cs_u32(&w_ms[g]);
            const float mn = bf16_to_f32((bf16_t)(wm & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(wm >> 16));
            const unsigned int* wq = w_u32 + g * 6;
            const unsigned int words[6] = {
                ld_cs_u32(wq + 0), ld_cs_u32(wq + 1), ld_cs_u32(wq + 2),
                ld_cs_u32(wq + 3), ld_cs_u32(wq + 4), ld_cs_u32(wq + 5)
            };

            int idot[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) idot[m] = 0;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint2 qw_vec[4];
                unpack_q3_half32_to_u8x4(words[h * 3 + 0], words[h * 3 + 1], words[h * 3 + 2], qw_vec);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int p = (h << 2) + sub;
                            const uint2 xv = s_xq8[m][p][gt ^ ((p << 1) & 15)];
                            idot[m] = dp4a_u8_s8(qw_vec[sub].x, xv.x, idot[m]);
                            idot[m] = dp4a_u8_s8(qw_vec[sub].y, xv.y, idot[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    acc[m] += (float)idot[m] * (sc * s_xsc[m][gt]) + mn * s_xsum[m][gt];
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                float gv = half_warp_sum16(acc[m]);
                if (gt == 0) {
                    inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + row] = clamped_relu2_f32(gv) * s_w[m];
                }
            }
        }
    }
}

// 2i. W2A8-dp4a 2-Matrix Up + Clamped ReLU^2 * weight Kernel (2 rows/warp, L1 VRAM + L2 Zero-Copy RAM!)
extern "C" __global__ void moe_2mat_q2_dp4a_up_act_kernel(
    const uint2* __restrict__ x_q8_nat,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_sum,
    const uint8_t* __restrict__ tlb_pages,
    const uint8_t* __restrict__ l2_pages,
    const float* __restrict__ top_k_weights,
    const int* __restrict__ active_slots,
    const int* __restrict__ active_counts,
    const int* __restrict__ active_tok_ids,
    const int* __restrict__ active_pair_ids,
    const int* __restrict__ num_unique_ptr,
    float* __restrict__ inter_f32,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;
    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    __shared__ uint2 s_xq8[MAX_M][8][TILE_DP4A_GROUPS];
    __shared__ float s_xsc[MAX_M][TILE_DP4A_GROUPS];
    __shared__ float s_xsum[MAX_M][TILE_DP4A_GROUPS];
    __shared__ int s_toks[MAX_M];
    __shared__ float s_w[MAX_M];

    const int tid = threadIdx.x;
    const int half_warp = tid >> 4;
    const int gt = tid & 15;
    const int row = blockIdx.x * (blockDim.x >> 4) + half_warp;

    if (tid < m_cnt) {
        s_toks[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&top_k_weights[active_pair_ids[u * MAX_M + tid]]);
    }
    __syncthreads();

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* w_ptr = (row < d_ffn) ? (page + (size_t)row * (size_t)row_bytes) : nullptr;
    const unsigned int* w_u32 = (const unsigned int*)w_ptr;
    const unsigned int* w_ms = (row < d_ffn) ? (const unsigned int*)(w_ptr + n_groups_d * 16) : nullptr;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int base_g = 0; base_g < n_groups_d; base_g += TILE_DP4A_GROUPS) {
        const int g_cnt = (base_g + TILE_DP4A_GROUPS <= n_groups_d) ? TILE_DP4A_GROUPS : (n_groups_d - base_g);
        const int g8 = g_cnt << 3;
        const int total_u2 = m_cnt * g8;
        for (int idx = tid; idx < total_u2; idx += blockDim.x) {
            const int m = idx / g8;
            const int rem = idx - m * g8;
            const int g_loc = rem >> 3;
            const int p = rem & 7;
            const size_t g_abs = (size_t)s_toks[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xq8[m][p][g_loc ^ ((p << 1) & 15)] = __ldg(&x_q8_nat[(g_abs << 3) + (size_t)p]);
        }
        const int total_mg = m_cnt * g_cnt;
        for (int idx = tid; idx < total_mg; idx += blockDim.x) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const size_t g_abs = (size_t)s_toks[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xsc[m][g_loc] = __ldg(&x_scale[g_abs]);
            s_xsum[m][g_loc] = __ldg(&x_sum[g_abs]);
        }
        __syncthreads();

        if (row < d_ffn && gt < g_cnt) {
            const int g = base_g + gt;
            const unsigned int wm = ld_cs_u32(&w_ms[g]);
            const float mn = bf16_to_f32((bf16_t)(wm & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(wm >> 16));
            const unsigned int* wq = w_u32 + g * 4;

            int idot[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) idot[m] = 0;

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const unsigned int ww = ld_cs_u32(wq + wi);
                const uint2 q_lo = unpack_q2_8_to_u8x4(ww & 0xFFFFU);
                const uint2 q_hi = unpack_q2_8_to_u8x4(ww >> 16);
                const int p0 = wi * 2;
                const int p1 = wi * 2 + 1;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        const uint2 xv0 = s_xq8[m][p0][gt ^ ((p0 << 1) & 15)];
                        const uint2 xv1 = s_xq8[m][p1][gt ^ ((p1 << 1) & 15)];
                        idot[m] = dp4a_u8_s8(q_lo.x, xv0.x, idot[m]);
                        idot[m] = dp4a_u8_s8(q_lo.y, xv0.y, idot[m]);
                        idot[m] = dp4a_u8_s8(q_hi.x, xv1.x, idot[m]);
                        idot[m] = dp4a_u8_s8(q_hi.y, xv1.y, idot[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    acc[m] += (float)idot[m] * (sc * s_xsc[m][gt]) + mn * s_xsum[m][gt];
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                float gv = half_warp_sum16(acc[m]);
                if (gt == 0) {
                    inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + row] = clamped_relu2_f32(gv) * s_w[m];
                }
            }
        }
    }
}
"""

_KERNEL_NAMES = (
    "nemochonk_gdp_recurrent_kernel",
    "moe_2mat_u4_up_act_kernel",
    "moe_2mat_repack_u4_w1_to_q3_kernel",
    "moe_2mat_repack_u4_w2_to_q3_kernel",
    "moe_2mat_repack_u4_w1_to_q2_kernel",
    "moe_2mat_repack_u4_w2_to_q2_kernel",
    "moe_2mat_q3_up_act_kernel",
    "moe_2mat_q2_up_act_kernel",
    "moe_2mat_q3_down_gather_kernel",
    "moe_2mat_q2_down_gather_kernel",
    "moe_2mat_q3_dp4a_up_act_kernel",
    "moe_2mat_q2_dp4a_up_act_kernel",
)

_COMPILED_CACHE: Dict[int, Tuple[Any, Dict[str, Any]]] = {}


def _get_nemochonk_kernels(device: torch.device) -> Tuple[Any, Dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _COMPILED_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    from torch.cuda._utils import _cuda_load_module

    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(
            dev_idx, _NEMOCHONK_CUDA_SRC, b"nemochonk_kernels.cu", use_fast_math=True
        )
        kdict = _cuda_load_module(mod_bin, list(_KERNEL_NAMES))
        _COMPILED_CACHE[dev_idx] = (libcuda, kdict)
    return libcuda, kdict


def _launch(cu: Any, fn_obj: Any, grid: Tuple[int, int, int], block: Tuple[int, int, int], args: list, stream_h: Any) -> None:
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    res = cu.cuLaunchKernel(
        fn_obj.func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        0,
        stream_h,
        arr,
        None,
    )
    if res != 0:
        raise RuntimeError(f"cuLaunchKernel failed with CUDA error code {res}.")


@torch.no_grad()
def nemochonk_gdp_recurrent_cuda(
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    z_bf16: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    A_log_bf16: torch.Tensor,
    dt_bias_bf16: torch.Tensor,
    o_norm_bf16: torch.Tensor,
    state_f32: torch.Tensor,
    has_init_state: bool,
    decay_lower_bound: Optional[float],
    rms_norm_eps: float,
    step_states_f32: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Runs fused GDP recurrent update + Mamba2 gated per-head RMSNorm in 1 CUDA kernel launch."""
    B, S, H, Dk = q_bf16.shape
    P = int(k_bf16.shape[3])
    Dv = int(v_bf16.shape[4])
    q_c = q_bf16.contiguous()
    k_c = k_bf16.contiguous()
    v_c = v_bf16.contiguous()
    z_c = z_bf16.contiguous()
    a_c = a_bf16.contiguous()
    b_c = b_bf16.contiguous()
    A_c = A_log_bf16.to(torch.bfloat16).contiguous()
    dt_c = dt_bias_bf16.to(torch.bfloat16).contiguous()
    on_c = o_norm_bf16.to(torch.bfloat16).contiguous()
    out = torch.empty((B, S, H, Dv), dtype=torch.bfloat16, device=q_c.device)

    cu, funcs = _get_nemochonk_kernels(q_c.device)
    stream = torch.cuda.current_stream(q_c.device)._as_parameter_
    args = [
        ctypes.c_uint64(q_c.data_ptr()),
        ctypes.c_uint64(k_c.data_ptr()),
        ctypes.c_uint64(v_c.data_ptr()),
        ctypes.c_uint64(z_c.data_ptr()),
        ctypes.c_uint64(a_c.data_ptr()),
        ctypes.c_uint64(b_c.data_ptr()),
        ctypes.c_uint64(A_c.data_ptr()),
        ctypes.c_uint64(dt_c.data_ptr()),
        ctypes.c_uint64(on_c.data_ptr()),
        ctypes.c_uint64(state_f32.data_ptr()),
        ctypes.c_uint64(step_states_f32.data_ptr() if step_states_f32 is not None else 0),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(B),
        ctypes.c_int32(S),
        ctypes.c_int32(H),
        ctypes.c_int32(P),
        ctypes.c_int32(Dk),
        ctypes.c_int32(Dv),
        ctypes.c_int32(1 if has_init_state else 0),
        ctypes.c_int32(1 if decay_lower_bound is not None else 0),
        ctypes.c_float(float(decay_lower_bound) if decay_lower_bound is not None else 0.0),
        ctypes.c_float(float(rms_norm_eps)),
    ]
    _launch(cu, funcs["nemochonk_gdp_recurrent_kernel"], (B * H, 1, 1), (128, 1, 1), args, stream)
    return out


@torch.no_grad()
def launch_repack_2mat_u4_to_q3_cuda(
    src_u4_page: torch.Tensor,
    dst_q3_page: torch.Tensor,
    layout: Any,
    wina_layout: Any,
    use_rht64: bool = True,
) -> None:
    cu, funcs = _get_nemochonk_kernels(src_u4_page.device)
    stream = torch.cuda.current_stream(src_u4_page.device)._as_parameter_
    rht_i = 1 if use_rht64 else 0
    args_w1 = [
        ctypes.c_uint64(src_u4_page.data_ptr()),
        ctypes.c_uint64(dst_q3_page.data_ptr()),
        ctypes.c_int32(layout.d_model),
        ctypes.c_int32(layout.d_ffn),
        ctypes.c_int32(layout.d_pad_half),
        ctypes.c_int32(layout.n_groups_d),
        ctypes.c_int32(layout.off_gu_q4),
        ctypes.c_int32(layout.off_gu_wmin),
        ctypes.c_int32(layout.off_gu_scale),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(rht_i),
    ]
    _launch(
        cu, funcs["moe_2mat_repack_u4_w1_to_q3_kernel"],
        (layout.d_ffn, layout.n_groups_d, 1), (64, 1, 1), args_w1, stream,
    )
    args_w2 = [
        ctypes.c_uint64(src_u4_page.data_ptr()),
        ctypes.c_uint64(dst_q3_page.data_ptr()),
        ctypes.c_int32(layout.d_model),
        ctypes.c_int32(layout.d_ffn),
        ctypes.c_int32(layout.i_pad_half),
        ctypes.c_int32(layout.n_groups_i),
        ctypes.c_int32(layout.n_groups_d),
        ctypes.c_int32(layout.off_dn_q4),
        ctypes.c_int32(layout.off_dn_wmin),
        ctypes.c_int32(layout.off_dn_scale),
        ctypes.c_int32(wina_layout.off_slabs),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(rht_i),
    ]
    _launch(
        cu, funcs["moe_2mat_repack_u4_w2_to_q3_kernel"],
        (layout.d_ffn, layout.n_groups_d, 1), (64, 1, 1), args_w2, stream,
    )


@torch.no_grad()
def launch_repack_2mat_u4_to_q2_cuda(
    src_u4_page: torch.Tensor,
    dst_q2_page: torch.Tensor,
    layout: Any,
    wina_layout: Any,
    use_rht64: bool = True,
) -> None:
    cu, funcs = _get_nemochonk_kernels(src_u4_page.device)
    stream = torch.cuda.current_stream(src_u4_page.device)._as_parameter_
    rht_i = 1 if use_rht64 else 0
    args_w1 = [
        ctypes.c_uint64(src_u4_page.data_ptr()),
        ctypes.c_uint64(dst_q2_page.data_ptr()),
        ctypes.c_int32(layout.d_model),
        ctypes.c_int32(layout.d_ffn),
        ctypes.c_int32(layout.d_pad_half),
        ctypes.c_int32(layout.n_groups_d),
        ctypes.c_int32(layout.off_gu_q4),
        ctypes.c_int32(layout.off_gu_wmin),
        ctypes.c_int32(layout.off_gu_scale),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(rht_i),
    ]
    _launch(
        cu, funcs["moe_2mat_repack_u4_w1_to_q2_kernel"],
        (layout.d_ffn, layout.n_groups_d, 1), (64, 1, 1), args_w1, stream,
    )
    args_w2 = [
        ctypes.c_uint64(src_u4_page.data_ptr()),
        ctypes.c_uint64(dst_q2_page.data_ptr()),
        ctypes.c_int32(layout.d_model),
        ctypes.c_int32(layout.d_ffn),
        ctypes.c_int32(layout.i_pad_half),
        ctypes.c_int32(layout.n_groups_i),
        ctypes.c_int32(layout.n_groups_d),
        ctypes.c_int32(layout.off_dn_q4),
        ctypes.c_int32(layout.off_dn_wmin),
        ctypes.c_int32(layout.off_dn_scale),
        ctypes.c_int32(wina_layout.off_slabs),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(rht_i),
    ]
    _launch(
        cu, funcs["moe_2mat_repack_u4_w2_to_q2_kernel"],
        (layout.d_ffn, layout.n_groups_d, 1), (64, 1, 1), args_w2, stream,
    )


@torch.no_grad()
def launch_2mat_u4_up_act_cuda(
    x_bf16: torch.Tensor,
    tlb_pages: torch.Tensor,
    l2_dev_ptr: int,
    active_slots: torch.Tensor,
    active_counts: torch.Tensor,
    active_tok_ids: torch.Tensor,
    num_unique_ptr: torch.Tensor,
    inter_f32: torch.Tensor,
    layout: Any,
    max_unique: int,
) -> None:
    cu, funcs = _get_nemochonk_kernels(x_bf16.device)
    stream = torch.cuda.current_stream(x_bf16.device)._as_parameter_
    grid_x = (layout.d_ffn + 7) // 8
    args = [
        ctypes.c_uint64(x_bf16.data_ptr()),
        ctypes.c_uint64(tlb_pages.data_ptr()),
        ctypes.c_uint64(int(l2_dev_ptr)),
        ctypes.c_uint64(active_slots.data_ptr()),
        ctypes.c_uint64(active_counts.data_ptr()),
        ctypes.c_uint64(active_tok_ids.data_ptr()),
        ctypes.c_uint64(num_unique_ptr.data_ptr()),
        ctypes.c_uint64(inter_f32.data_ptr()),
        ctypes.c_int32(layout.d_model),
        ctypes.c_int32(layout.d_ffn),
        ctypes.c_int32(layout.d_pad_half),
        ctypes.c_int32(layout.n_groups_d),
        ctypes.c_int32(layout.group_size),
        ctypes.c_int32(layout.page_bytes),
        ctypes.c_int32(layout.off_gu_q4),
        ctypes.c_int32(layout.off_gu_wmin),
        ctypes.c_int32(layout.off_gu_scale),
    ]
    _launch(cu, funcs["moe_2mat_u4_up_act_kernel"], (grid_x, max_unique, 1), (256, 1, 1), args, stream)


@torch.no_grad()
def launch_2mat_q3_or_q2_forward_cuda(
    bits: int,
    x_bf16: torch.Tensor,
    tlb_pages: torch.Tensor,
    l2_dev_ptr: int,
    top_k_weights: torch.Tensor,
    active_slots: torch.Tensor,
    active_counts: torch.Tensor,
    active_tok_ids: torch.Tensor,
    active_pair_ids: torch.Tensor,
    num_unique_ptr: torch.Tensor,
    inter_f32: torch.Tensor,
    partial_f32: torch.Tensor,
    wina_layout: Any,
    max_unique: int,
    use_rht64: bool = True,
) -> None:
    cu, funcs = _get_nemochonk_kernels(x_bf16.device)
    stream = torch.cuda.current_stream(x_bf16.device)._as_parameter_
    up_fn = funcs["moe_2mat_q2_up_act_kernel" if bits == 2 else "moe_2mat_q3_up_act_kernel"]
    dn_fn = funcs["moe_2mat_q2_down_gather_kernel" if bits == 2 else "moe_2mat_q3_down_gather_kernel"]

    grid_x_up = (wina_layout.d_ffn + 7) // 8
    args_up = [
        ctypes.c_uint64(x_bf16.data_ptr()),
        ctypes.c_uint64(tlb_pages.data_ptr()),
        ctypes.c_uint64(int(l2_dev_ptr)),
        ctypes.c_uint64(top_k_weights.data_ptr()),
        ctypes.c_uint64(active_slots.data_ptr()),
        ctypes.c_uint64(active_counts.data_ptr()),
        ctypes.c_uint64(active_tok_ids.data_ptr()),
        ctypes.c_uint64(active_pair_ids.data_ptr()),
        ctypes.c_uint64(num_unique_ptr.data_ptr()),
        ctypes.c_uint64(inter_f32.data_ptr()),
        ctypes.c_int32(wina_layout.d_model),
        ctypes.c_int32(wina_layout.d_ffn),
        ctypes.c_int32(wina_layout.n_groups_d),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(wina_layout.page_bytes),
        ctypes.c_int32(1 if use_rht64 else 0),
    ]
    _launch(cu, up_fn, (grid_x_up, max_unique, 1), (256, 1, 1), args_up, stream)

    args_dn = [
        ctypes.c_uint64(inter_f32.data_ptr()),
        ctypes.c_uint64(tlb_pages.data_ptr()),
        ctypes.c_uint64(int(l2_dev_ptr)),
        ctypes.c_uint64(active_slots.data_ptr()),
        ctypes.c_uint64(active_counts.data_ptr()),
        ctypes.c_uint64(active_pair_ids.data_ptr()),
        ctypes.c_uint64(num_unique_ptr.data_ptr()),
        ctypes.c_uint64(partial_f32.data_ptr()),
        ctypes.c_int32(wina_layout.d_model),
        ctypes.c_int32(wina_layout.d_ffn),
        ctypes.c_int32(wina_layout.n_groups_d),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(wina_layout.page_bytes),
        ctypes.c_int32(wina_layout.off_slabs),
    ]
    _launch(cu, dn_fn, (wina_layout.n_groups_d, max_unique, 1), (256, 1, 1), args_dn, stream)


@torch.no_grad()
def launch_2mat_q3_or_q2_dp4a_forward_cuda(
    bits: int,
    x_q8_nat: torch.Tensor,
    x_scale: torch.Tensor,
    x_sum: torch.Tensor,
    tlb_pages: torch.Tensor,
    l2_dev_ptr: int,
    top_k_weights: torch.Tensor,
    active_slots: torch.Tensor,
    active_counts: torch.Tensor,
    active_tok_ids: torch.Tensor,
    active_pair_ids: torch.Tensor,
    num_unique_ptr: torch.Tensor,
    inter_f32: torch.Tensor,
    partial_f32: torch.Tensor,
    wina_layout: Any,
    max_unique: int,
) -> None:
    """Runs hardware `dp4a` INT8-act 2-matrix up+clamped_relu2 (16 rows/block) + down_gather across L1/L2."""
    cu, funcs = _get_nemochonk_kernels(tlb_pages.device)
    stream = torch.cuda.current_stream(tlb_pages.device)._as_parameter_
    up_fn = funcs["moe_2mat_q2_dp4a_up_act_kernel" if bits == 2 else "moe_2mat_q3_dp4a_up_act_kernel"]
    dn_fn = funcs["moe_2mat_q2_down_gather_kernel" if bits == 2 else "moe_2mat_q3_down_gather_kernel"]

    grid_x_up = (wina_layout.d_ffn + 15) // 16
    args_up = [
        ctypes.c_uint64(x_q8_nat.data_ptr()),
        ctypes.c_uint64(x_scale.data_ptr()),
        ctypes.c_uint64(x_sum.data_ptr()),
        ctypes.c_uint64(tlb_pages.data_ptr()),
        ctypes.c_uint64(int(l2_dev_ptr)),
        ctypes.c_uint64(top_k_weights.data_ptr()),
        ctypes.c_uint64(active_slots.data_ptr()),
        ctypes.c_uint64(active_counts.data_ptr()),
        ctypes.c_uint64(active_tok_ids.data_ptr()),
        ctypes.c_uint64(active_pair_ids.data_ptr()),
        ctypes.c_uint64(num_unique_ptr.data_ptr()),
        ctypes.c_uint64(inter_f32.data_ptr()),
        ctypes.c_int32(wina_layout.d_ffn),
        ctypes.c_int32(wina_layout.n_groups_d),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(wina_layout.page_bytes),
    ]
    _launch(cu, up_fn, (grid_x_up, max_unique, 1), (256, 1, 1), args_up, stream)

    args_dn = [
        ctypes.c_uint64(inter_f32.data_ptr()),
        ctypes.c_uint64(tlb_pages.data_ptr()),
        ctypes.c_uint64(int(l2_dev_ptr)),
        ctypes.c_uint64(active_slots.data_ptr()),
        ctypes.c_uint64(active_counts.data_ptr()),
        ctypes.c_uint64(active_pair_ids.data_ptr()),
        ctypes.c_uint64(num_unique_ptr.data_ptr()),
        ctypes.c_uint64(partial_f32.data_ptr()),
        ctypes.c_int32(wina_layout.d_model),
        ctypes.c_int32(wina_layout.d_ffn),
        ctypes.c_int32(wina_layout.n_groups_d),
        ctypes.c_int32(wina_layout.row_bytes),
        ctypes.c_int32(wina_layout.page_bytes),
        ctypes.c_int32(wina_layout.off_slabs),
    ]
    _launch(cu, dn_fn, (wina_layout.n_groups_d, max_unique, 1), (256, 1, 1), args_dn, stream)


# ---------------------------------------------------------------------------
# Model Patches (`NemoChonkShortcutMoE` + `NemoChonkGDP`)
# ---------------------------------------------------------------------------

def _patched_nemochonk_shortcut_moe_forward(
    self: nn.Module,
    streams_pre: torch.Tensor,
    x_shared: torch.Tensor,
) -> torch.Tensor:
    x_sc = self.shortcut_moe_pre_norm(self.shortcut_moe_reader(streams_pre))
    bsz, seq_len, _ = x_sc.shape
    dtype = x_sc.dtype

    router_logits = F.linear(x_sc.float(), self.gate.weight.float())
    router_scores = torch.sigmoid(router_logits)

    if self.router_bias_space == "score":
        sel_scores = router_scores + self.router_biases.float()
    elif self.router_bias_space == "logit":
        sel_scores = router_logits + self.router_biases.float()
    else:
        raise ValueError(f"Unsupported router_bias_space: {self.router_bias_space!r}")

    topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices  # [B, T, K]
    topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * self.routed_scale

    z_in = self.routed_expert_down_proj(x_sc).reshape(-1, self.expert_latent_dim)
    flat_idx = topk_idx.reshape(-1, self.top_k)
    flat_w = topk_w.reshape(-1, self.top_k)

    z_out = self.experts(z_in, flat_idx, flat_w)
    z_out = self.routed_expert_norm(z_out.to(dtype).view(bsz, seq_len, self.expert_latent_dim))
    u_routed = self.routed_expert_up_proj(z_out)

    c_sh = self.clamp_scale * torch.tanh(self.shared_w1(x_shared).float() / self.clamp_scale)
    u_shared = self.shared_w2(F.relu(c_sh).pow(2).to(dtype))
    return u_routed + u_shared


def _patched_nemochonk_gdp_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    past_key_values: Optional[Any] = None,
) -> torch.Tensor:
    if not hidden_states.is_cuda or self.qk_head_dim > 128 or self.v_head_dim > 128:
        return self._orig_gdp_forward(hidden_states, past_key_values=past_key_values)

    bsz, seq_len, _ = hidden_states.shape
    q0 = self.q_proj(hidden_states)
    k0 = self.k_proj(hidden_states)
    v0 = self.v_proj(hidden_states)
    z = self.o_gate_proj(hidden_states)
    a = self.decay_proj(hidden_states)
    b = self.beta_proj(hidden_states)

    record_spec = bool(
        past_key_values is not None
        and seq_len > 1
        and getattr(past_key_values, "_nemochonk_record_spec", False)
    )
    if record_spec:
        # Snapshot pre-step conv window + current chunk so rollback restores exact conv_states[layer_idx]
        pad_len = self.conv_kernel_size - 1
        qkv_cat = torch.cat([q0, k0, v0], dim=-1).transpose(1, 2)  # [B, d_tot, seq_len]
        prev_cs = past_key_values.conv_states[self.layer_idx]
        if prev_cs is None:
            prev_cs = qkv_cat.new_zeros((bsz, qkv_cat.shape[1], pad_len))
        x_full_snap = torch.cat([prev_cs, qkv_cat], dim=-1).contiguous()
        if not hasattr(past_key_values, "_step_conv_xfull") or past_key_values._step_conv_xfull is None:
            past_key_values._step_conv_xfull = [None] * past_key_values.num_layers
        past_key_values._step_conv_xfull[self.layer_idx] = x_full_snap

    q_tilde, k_tilde, v_tilde = self._causal_conv1d_silu(q0, k0, v0, past_key_values)

    H = self.n_heads
    P = self.num_householder
    Dk = self.qk_head_dim
    Dv = self.v_head_dim

    q_bf = q_tilde.view(bsz, seq_len, H, Dk).to(torch.bfloat16)
    k_bf = k_tilde.view(bsz, seq_len, H, P, Dk).to(torch.bfloat16)
    v_bf = v_tilde.view(bsz, seq_len, H, P, Dv).to(torch.bfloat16)
    z_bf = z.view(bsz, seq_len, H, Dv).to(torch.bfloat16)
    a_bf = a.view(bsz, seq_len, H).to(torch.bfloat16)
    b_bf = b.view(bsz, seq_len, H, P).to(torch.bfloat16)

    has_init = past_key_values is not None and past_key_values.recur_states[self.layer_idx] is not None
    if has_init:
        state = past_key_values.recur_states[self.layer_idx]
        if state.dtype != torch.float32 or not state.is_contiguous():
            state = state.float().contiguous()
    else:
        state = torch.empty((bsz, H, Dv, Dk), dtype=torch.float32, device=hidden_states.device)

    step_states = (
        torch.empty((seq_len, bsz, H, Dv, Dk), dtype=torch.float32, device=hidden_states.device)
        if record_spec
        else None
    )

    u_bf = nemochonk_gdp_recurrent_cuda(
        q_bf, k_bf, v_bf, z_bf, a_bf, b_bf,
        self.A_log, self.dt_bias, self.o_norm,
        state,
        has_init_state=has_init,
        decay_lower_bound=self.decay_lower_bound,
        rms_norm_eps=self.rms_norm_eps,
        step_states_f32=step_states,
    )
    if past_key_values is not None:
        past_key_values.recur_states[self.layer_idx] = state
        if record_spec:
            if not hasattr(past_key_values, "_step_recur_states") or past_key_values._step_recur_states is None:
                past_key_values._step_recur_states = [None] * past_key_values.num_layers
            past_key_values._step_recur_states[self.layer_idx] = step_states

    return self.o_proj(u_bf.reshape(bsz, seq_len, self.d_o).to(hidden_states.dtype))


def _patched_nemochonk_causal_lm_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    tc = getattr(getattr(self, "config", None), "text_config", None)
    if tc is not None and getattr(tc, "unemb_logits_in_fp32", False) and not hasattr(self.lm_head, "weight"):
        tc.unemb_logits_in_fp32 = False
        try:
            out = self._orig_nemochonk_forward(*args, **kwargs)
        finally:
            tc.unemb_logits_in_fp32 = True
        if hasattr(out, "logits") and out.logits is not None and out.logits.dtype != torch.float32:
            out.logits = out.logits.float()
        return out
    return self._orig_nemochonk_forward(*args, **kwargs)


def install_nemochonk_patches(model: nn.Module) -> int:
    """Patches `NemoChonkForConditionalGeneration`, `NemoChonkShortcutMoE`, and `NemoChonkGDP`."""
    patched = 0
    if model.__class__.__name__ == "NemoChonkForConditionalGeneration" and not getattr(
        model, "_tmmu_lm_head_patched", False
    ):
        model._orig_nemochonk_forward = model.forward
        model.forward = types.MethodType(_patched_nemochonk_causal_lm_forward, model)
        model._tmmu_lm_head_patched = True
        patched += 1
    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if cls_name == "NemoChonkShortcutMoE":
            if not hasattr(mod, "experts") or mod.experts is None:
                mod.experts = NemoChonkRoutedExpertsWrapper(mod)
            if not getattr(mod, "_tmmu_nemochonk_patched", False):
                mod.forward = types.MethodType(_patched_nemochonk_shortcut_moe_forward, mod)
                mod._tmmu_nemochonk_patched = True
            patched += 1
        elif cls_name == "NemoChonkGDP":
            if not getattr(mod, "_tmmu_gdp_patched", False):
                mod._orig_gdp_forward = mod.forward
                mod.forward = types.MethodType(_patched_nemochonk_gdp_forward, mod)
                mod._tmmu_gdp_patched = True
            patched += 1
    return patched
