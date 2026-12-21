"""Phase F, G & H Runtime: Register-Fused NVRTC CUDA C++ Kernels for Zero-Skeleton Sparse MoE Virtual Memory.

Executes routed `UINT4` group-wise experts directly out of:
  - **L1 GPU VRAM TLB** (`slot >= 0` -> `tlb_pages + slot * page_bytes`, `1,008 GB/s` HBM), AND
  - **L2 Zero-Copy Pinned Host DDR5** (`slot <= -2` -> `l2_pages + (-2 - slot) * page_bytes`, direct PCIe 4.0 x16
    `cuMemHostGetDevicePointer_v2` reads with `0` VRAM footprint, `0` DMA copy, and `0` L1 eviction!),
with zero unpacked BF16 HBM allocations, Unique-Expert Multi-Token Amortization (`1 <= T <= 8`), and
Bit-Exact Multi-Wave Grouped Prefill (`T > 8`, eliminating ~360k Python kernel launches per prompt):
  1. `moe_pack_routes_kernel`: Deterministically groups `(token, k)` router selections by unique active expert `u`
     on GPU and zeroes the FP32 accumulation workspace.
  2. `moe_uint4_gate_up_act_kernel`: Reads each active expert's `gate_up` `UINT4` weights ONCE from L1 VRAM or
     L2 Zero-Copy DDR5 via coalesced 32-bit `__ldg`, evaluating up to `MAX_M = 8` tokens routed to that expert in
     registers and fusing `GeGLU` (`gelu_tanh`) or `SwiGLU` (`silu`).
  3. `moe_uint4_down_accum_kernel`: Reads each active expert's `down_proj` `UINT4` weights ONCE from L1/L2,
     scales by exact FP32 `top_k_weights`, and writes `partial_f32[pair_id, d_model]`.
  4. `moe_f32_to_bf16_kernel`: Deterministically reduces `partial_f32[T, K, d_model]` across `k = 0..K-1` to BF16.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import torch

from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS

MAX_MOE_EXPERTS = 1024
MAX_MOE_TOPK = 16
MAX_ACTIVE_UNIQUE = MAX_FUSED_DECODE_TOKENS * MAX_MOE_TOPK  # 128 work-items per wave
OS_PAGE_ALIGN_BYTES = 4096
SUBTENSOR_ALIGN_BYTES = 256

DMA_STAGE_RING_SLOTS = 32
PREFILL_STAGE_SLOTS = 32
PREFILL_MAX_CHUNK_TOKENS = 4096


def _align_up(val: int, align: int) -> int:
    return (int(val) + align - 1) // align * align


@dataclass(frozen=True)
class ContiguousExpertPageLayout:
    """Byte offsets for a single 4KB-aligned contiguous `UINT4` (`group_size`) MoE expert page."""

    d_model: int
    d_ffn: int
    group_size: int
    d_pad: int
    d_pad_half: int
    n_groups_d: int
    i_pad: int
    i_pad_half: int
    n_groups_i: int
    off_gu_q4: int
    bytes_gu_q4: int
    off_dn_q4: int
    bytes_dn_q4: int
    off_gu_wmin: int
    bytes_gu_wmin: int
    off_gu_scale: int
    bytes_gu_scale: int
    off_dn_wmin: int
    bytes_dn_wmin: int
    off_dn_scale: int
    bytes_dn_scale: int
    page_bytes: int
    is_gated: bool = True

    @classmethod
    def compute(
        cls,
        d_model: int,
        d_ffn: int,
        group_size: int = 64,
        is_gated: bool = True,
    ) -> "ContiguousExpertPageLayout":
        if group_size <= 0 or (group_size % 2) != 0:
            raise ValueError(f"group_size must be positive and even, got {group_size}.")
        d_m = int(d_model)
        d_i = int(d_ffn)
        g = int(group_size)
        gated = bool(is_gated)
        n_up_rows = (2 * d_i) if gated else d_i

        d_pad = _align_up(d_m, g)
        d_pad_half = d_pad // 2
        n_groups_d = d_pad // g

        i_pad = _align_up(d_i, g)
        i_pad_half = i_pad // 2
        n_groups_i = i_pad // g

        off_gu_q4 = 0
        bytes_gu_q4 = n_up_rows * d_pad_half

        off_dn_q4 = _align_up(off_gu_q4 + bytes_gu_q4, SUBTENSOR_ALIGN_BYTES)
        bytes_dn_q4 = d_m * i_pad_half

        off_gu_wmin = _align_up(off_dn_q4 + bytes_dn_q4, SUBTENSOR_ALIGN_BYTES)
        bytes_gu_wmin = n_up_rows * n_groups_d * 2  # bf16

        off_gu_scale = _align_up(off_gu_wmin + bytes_gu_wmin, SUBTENSOR_ALIGN_BYTES)
        bytes_gu_scale = n_up_rows * n_groups_d * 2  # bf16

        off_dn_wmin = _align_up(off_gu_scale + bytes_gu_scale, SUBTENSOR_ALIGN_BYTES)
        bytes_dn_wmin = d_m * n_groups_i * 2  # bf16

        off_dn_scale = _align_up(off_dn_wmin + bytes_dn_wmin, SUBTENSOR_ALIGN_BYTES)
        bytes_dn_scale = d_m * n_groups_i * 2  # bf16

        page_bytes = _align_up(off_dn_scale + bytes_dn_scale, OS_PAGE_ALIGN_BYTES)
        return cls(
            d_model=d_m,
            d_ffn=d_i,
            group_size=g,
            d_pad=d_pad,
            d_pad_half=d_pad_half,
            n_groups_d=n_groups_d,
            i_pad=i_pad,
            i_pad_half=i_pad_half,
            n_groups_i=n_groups_i,
            off_gu_q4=off_gu_q4,
            bytes_gu_q4=bytes_gu_q4,
            off_dn_q4=off_dn_q4,
            bytes_dn_q4=bytes_dn_q4,
            off_gu_wmin=off_gu_wmin,
            bytes_gu_wmin=bytes_gu_wmin,
            off_gu_scale=off_gu_scale,
            bytes_gu_scale=bytes_gu_scale,
            off_dn_wmin=off_dn_wmin,
            bytes_dn_wmin=bytes_dn_wmin,
            off_dn_scale=off_dn_scale,
            bytes_dn_scale=bytes_dn_scale,
            page_bytes=page_bytes,
            is_gated=gated,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            out[k] = bool(v) if k == "is_gated" else int(v)
        return out


@dataclass(frozen=True)
class WINAExpertPageLayout:
    """4KB-aligned neuron-major `UINT4-WINA` / `UINT3-WINA` L2 Zero-Copy expert page layout (`gate` + `wina_norms` + `(up_j, down_j)`)."""

    d_model: int
    d_ffn: int
    n_groups_d: int
    row_bytes: int
    slab_bytes: int
    off_gate: int
    off_wina_norm: int
    off_slabs: int
    page_bytes: int
    bits: int = 4
    is_gated: bool = True

    @classmethod
    def compute(cls, d_model: int, d_ffn: int, bits: int = 4, is_gated: bool = True) -> "WINAExpertPageLayout":
        d_m = int(d_model)
        d_i = int(d_ffn)
        b = int(bits)
        b = 2 if b == 2 else (3 if b == 3 else 4)
        gated = bool(is_gated)
        assert d_m % 64 == 0, f"WINAExpertPageLayout requires d_model % 64 == 0, got {d_m}"
        n_groups = d_m // 64
        # Per-row layout:
        #   bits=4: [n_groups * 32 B of UINT4] + [n_groups * 4 B of (wmin_bf16, scale_bf16)] = n_groups * 36 B
        #   bits=3: [n_groups * 24 B of packed UINT3 (32w -> 3 uint32)] + [n_groups * 4 B of (wmin_bf16, scale_bf16)] = n_groups * 28 B
        #   bits=2: [n_groups * 16 B of packed UINT2 (32w -> 2 uint32)] + [n_groups * 4 B of (wmin_bf16, scale_bf16)] = n_groups * 20 B
        bytes_per_grp = 20 if b == 2 else (28 if b == 3 else 36)
        row_align = 128 if gated else 16
        row_b = _align_up(n_groups * bytes_per_grp, row_align)
        slab_b = (2 * row_b) if gated else row_b
        off_gate = 0
        off_wina = _align_up(d_i * row_b, SUBTENSOR_ALIGN_BYTES)
        off_slabs = _align_up(off_wina + (d_i * 2 if gated else 0), SUBTENSOR_ALIGN_BYTES)
        page_b = _align_up(off_slabs + d_i * slab_b, OS_PAGE_ALIGN_BYTES)
        return cls(
            d_model=d_m,
            d_ffn=d_i,
            n_groups_d=n_groups,
            row_bytes=row_b,
            slab_bytes=slab_b,
            off_gate=off_gate,
            off_wina_norm=off_wina,
            off_slabs=off_slabs,
            page_bytes=page_b,
            bits=b,
            is_gated=gated,
        )


MOE_TLB_CUDA_SOURCE = r"""
typedef unsigned short bf16_t;
typedef unsigned char uint8_t;

// Cache-streaming (`ld.global.cs` = L1/L2 evict-first) loads for one-shot MoE expert weight pages.
// Prevents multi-GB per-token MoE page sweeps from evicting GatedDeltaNet `rec_slab`, KV scales, and
// hot activations out of the GPU's 72-96 MiB on-die L2 SRAM!
__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* p) {
    unsigned int v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t)v;
}

__device__ __forceinline__ bf16_t ld_cs_bf16(const bf16_t* p) {
    unsigned short v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return (bf16_t)v;
}

__device__ __forceinline__ unsigned int ld_cs_u32(const unsigned int* p) {
    unsigned int v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Hardware INT8 Tensor/SIMD dot-product accumulate (`4x uint8 * 4x int8 + int32 -> int32`)
__device__ __forceinline__ int dp4a_u8_s8(unsigned int u4_u8, unsigned int s4_i8, int acc) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(u4_u8), "r"(s4_i8), "r"(acc));
    return res;
}

__device__ __forceinline__ float half_warp_sum16_explicit(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ unsigned int pack_q3_4(unsigned int w, int s) {
    return ((w >> s) & 7U)
         | (((w >> (s + 3)) & 7U) << 8)
         | (((w >> (s + 6)) & 7U) << 16)
         | (((w >> (s + 9)) & 7U) << 24);
}

__device__ __forceinline__ void unpack_q3_half32_to_u8x4(
    unsigned int u0,
    unsigned int u1,
    unsigned int u2,
    uint2 out_vec[4]
) {
    const unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
    const unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
    out_vec[0].x = pack_q3_4(u0, 0);
    out_vec[0].y = pack_q3_4(u0, 12);
    out_vec[1].x = ((u0 >> 24) & 7U) | (((u0 >> 27) & 7U) << 8) | (q10 << 16) | (((u1 >> 1) & 7U) << 24);
    out_vec[1].y = pack_q3_4(u1, 4);
    out_vec[2].x = pack_q3_4(u1, 16);
    out_vec[2].y = ((u1 >> 28) & 7U) | (q21 << 8) | (((u2 >> 2) & 7U) << 16) | (((u2 >> 5) & 7U) << 24);
    out_vec[3].x = pack_q3_4(u2, 8);
    out_vec[3].y = pack_q3_4(u2, 20);
}

__device__ __forceinline__ unsigned int pack_q2_4(unsigned int w, int s) {
    return ((w >> s) & 3U)
         | (((w >> (s + 2)) & 3U) << 8)
         | (((w >> (s + 4)) & 3U) << 16)
         | (((w >> (s + 6)) & 3U) << 24);
}

__device__ __forceinline__ void unpack_q2_half32_to_u8x4(
    unsigned int u0,
    unsigned int u1,
    uint2 out_vec[4]
) {
    out_vec[0].x = pack_q2_4(u0, 0);
    out_vec[0].y = pack_q2_4(u0, 8);
    out_vec[1].x = pack_q2_4(u0, 16);
    out_vec[1].y = pack_q2_4(u0, 24);
    out_vec[2].x = pack_q2_4(u1, 0);
    out_vec[2].y = pack_q2_4(u1, 8);
    out_vec[3].x = pack_q2_4(u1, 16);
    out_vec[3].y = pack_q2_4(u1, 24);
}

__device__ __forceinline__ unsigned int extract_q2_lane(
    unsigned int u0,
    unsigned int u1,
    int lane
) {
    return (lane < 16) ? ((u0 >> (lane << 1)) & 3U) : ((u1 >> ((lane - 16) << 1)) & 3U);
}

__device__ __forceinline__ void pack_q2_half32(
    const unsigned char* __restrict__ q32,
    unsigned int* __restrict__ out2
) {
    unsigned int u0 = 0U, u1 = 0U;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        u0 |= ((unsigned int)(q32[i] & 3U)) << (i << 1);
        u1 |= ((unsigned int)(q32[16 + i] & 3U)) << (i << 1);
    }
    out2[0] = u0;
    out2[1] = u1;
}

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

__device__ __forceinline__ float apply_moe_act(float x, int act_kind) {
    if (act_kind == 3) {
        float c = 16.0f * tanhf(x * 0.0625f);
        float r = c > 0.0f ? c : 0.0f;
        return r * r;
    } else if (act_kind == 2) {
        return x / (1.0f + __expf(-x));
    } else if (act_kind == 1) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    } else {
        float x3 = x * x * x;
        float inner = 0.7978845608028654f * (x + 0.044715f * x3);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

#define MAX_M 16
#define MAX_ACTIVE 256
#define MAX_EXPERTS 1024
#define TILE_K 1024

extern "C" __global__ void moe_zero_f32_kernel(
    float* __restrict__ buf,
    int total_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        buf[idx] = 0.0f;
    }
}

extern "C" __global__ void moe_pack_routes_kernel(
    const long long* __restrict__ top_k_index,  // [T * K]
    const float* __restrict__ top_k_weights,    // [T * K]
    const int* __restrict__ expert_to_slot,     // [num_experts]: >=0 L1 VRAM, <=-2 L2 Zero-Copy, -1 unmapped
    int* __restrict__ active_slots,             // [MAX_ACTIVE]
    int* __restrict__ active_counts,            // [MAX_ACTIVE]
    int* __restrict__ active_tok_ids,           // [MAX_ACTIVE * MAX_M]
    int* __restrict__ active_pair_ids,          // [MAX_ACTIVE * MAX_M]
    float* __restrict__ active_weights,         // [MAX_ACTIVE * MAX_M]
    int* __restrict__ num_unique_out,           // [1]
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int T,
    int K,
    int num_experts,
    int d_model
) {
    __shared__ unsigned char s_exp_hit[MAX_EXPERTS];
    __shared__ int s_pair_e[MAX_ACTIVE];
    __shared__ int s_pair_slot[MAX_ACTIVE];
    __shared__ float s_pair_w[MAX_ACTIVE];
    __shared__ unsigned char s_need_zero[MAX_ACTIVE];
    __shared__ int s_num_u;
    __shared__ int s_written_l1;

    const int tid = threadIdx.x;
    const int total_pairs = T * K;
    const int n_exp = (num_experts <= MAX_EXPERTS) ? num_experts : MAX_EXPERTS;
    const int lim = (total_pairs <= MAX_ACTIVE) ? total_pairs : MAX_ACTIVE;

    if (tid == 0) {
        s_num_u = 0;
        s_written_l1 = 0;
    }
    for (int e = tid; e < n_exp; e += blockDim.x) {
        s_exp_hit[e] = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < lim; idx += blockDim.x) {
        const int e = (int)__ldg(&top_k_index[idx]);
        const int slot = (e >= 0 && e < n_exp) ? __ldg(&expert_to_slot[e]) : -1;
        s_pair_e[idx] = e;
        s_pair_slot[idx] = slot;
        s_pair_w[idx] = __ldg(&top_k_weights[idx]);
        s_need_zero[idx] = 1;
        if (slot != -1) {
            s_exp_hit[e] = 1;
        }
    }
    __syncthreads();

    // Parallel across all active experts (`~230` inactive threads exit in 1 cycle!)
    for (int e = tid; e < n_exp; e += blockDim.x) {
        if (!s_exp_hit[e]) continue;
        const int u = atomicAdd(&s_num_u, 1);
        int slot_val = -1;
        int pos = 0;
        int last_t = -1;
        int last_pair = 0;
        float acc_w = 0.0f;
        for (int idx = 0; idx < lim; ++idx) {
            if (s_pair_e[idx] != e) continue;
            slot_val = s_pair_slot[idx];
            if (slot_val == -1) continue;
            const int t = idx / K;
            const float w = s_pair_w[idx];
            if (t == last_t) {
                acc_w += w;
            } else {
                if (last_t >= 0 && pos < MAX_M) {
                    const int dst = u * MAX_M + pos;
                    active_tok_ids[dst] = last_t;
                    active_pair_ids[dst] = last_pair;
                    active_weights[dst] = acc_w;
                    if (slot_val >= 0) {
                        s_need_zero[last_pair] = 0;
                        atomicAdd(&s_written_l1, 1);
                    }
                    pos++;
                }
                if (pos < MAX_M) {
                    last_t = t;
                    last_pair = idx;
                    acc_w = w;
                } else {
                    last_t = -2;
                }
            }
        }
        if (last_t >= 0 && pos < MAX_M) {
            const int dst = u * MAX_M + pos;
            active_tok_ids[dst] = last_t;
            active_pair_ids[dst] = last_pair;
            active_weights[dst] = acc_w;
            if (slot_val >= 0) {
                s_need_zero[last_pair] = 0;
                atomicAdd(&s_written_l1, 1);
            }
            pos++;
        }
        active_slots[u] = slot_val;
        active_counts[u] = pos;
    }
    __syncthreads();

    if (tid == 0) {
        *num_unique_out = s_num_u;
    }
    if (s_written_l1 >= total_pairs) return;
    for (int idx = 0; idx < total_pairs; ++idx) {
        if (idx >= MAX_ACTIVE || s_need_zero[idx]) {
            float* dst_p = partial_f32 + (size_t)idx * (size_t)d_model;
            for (int d = tid; d < d_model; d += blockDim.x) {
                dst_p[d] = 0.0f;
            }
        }
    }
}

extern "C" __global__ void moe_uint4_gate_up_act_kernel(
    const bf16_t* __restrict__ x_in,            // [T, d_model]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (L1 VRAM, slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (L2 Zero-Copy DDR5, slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,     // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ inter_f32,              // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_model,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int group_size,
    int page_bytes,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int act_kind
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    extern __shared__ float s_x[]; // [m_cnt * TILE_K]
    __shared__ int s_tok[MAX_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    if (tid < m_cnt) {
        s_tok[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
    }
    __syncthreads();

    float acc_g[MAX_M];
    float acc_u[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* gu_q4 = page_ptr + off_gu_q4;
    const bf16_t* gu_wmin = (const bf16_t*)(page_ptr + off_gu_wmin);
    const bf16_t* gu_scale = (const bf16_t*)(page_ptr + off_gu_scale);

    const int d_pad = d_pad_half * 2;
    const int g_half = group_size >> 1;
    const int vec4_ok = (((d_pad_half & 3) == 0) && ((g_half & 3) == 0) && (g_half >= 4));
    const int n_tiles = (d_pad + TILE_K - 1) / TILE_K;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int base_k = tile * TILE_K;
        for (int idx = tid; idx < TILE_K; idx += blockDim.x) {
            const int col = base_k + idx;
            for (int m = 0; m < m_cnt; ++m) {
                s_x[m * TILE_K + idx] = (col < d_model)
                    ? bf16_to_f32(__ldg(&x_in[(size_t)s_tok[m] * d_model + col]))
                    : 0.0f;
            }
        }
        __syncthreads();

        if (row < d_ffn) {
            const int base_b = base_k >> 1;
            const int b_lim = ((base_b + (TILE_K >> 1)) < d_pad_half) ? (TILE_K >> 1) : (d_pad_half - base_b);
            const int up_row = d_ffn + row;

            const uint8_t* rp_g = &gu_q4[(size_t)row * d_pad_half + base_b];
            const uint8_t* rp_u = &gu_q4[(size_t)up_row * d_pad_half + base_b];
            const bf16_t* rmn_g = &gu_wmin[(size_t)row * n_groups_d];
            const bf16_t* rsc_g = &gu_scale[(size_t)row * n_groups_d];
            const bf16_t* rmn_u = &gu_wmin[(size_t)up_row * n_groups_d];
            const bf16_t* rsc_u = &gu_scale[(size_t)up_row * n_groups_d];

            if (vec4_ok) {
                int b_l = lane * 4;
                for (; b_l + 3 < b_lim; b_l += 128) {
                    const int grp = (base_b + b_l) / g_half;
                    const unsigned int pg = ld_cs_u32((const unsigned int*)&rp_g[b_l]);
                    const unsigned int pu = ld_cs_u32((const unsigned int*)&rp_u[b_l]);
                    const float sc_g = bf16_to_f32(ld_cs_bf16(&rsc_g[grp]));
                    const float mn_g = bf16_to_f32(ld_cs_bf16(&rmn_g[grp]));
                    const float sc_u = bf16_to_f32(ld_cs_bf16(&rsc_u[grp]));
                    const float mn_u = bf16_to_f32(ld_cs_bf16(&rmn_u[grp]));

                    const float gw0 = (float)((pg >>  0) & 0x0FU) * sc_g + mn_g;
                    const float gw1 = (float)((pg >>  4) & 0x0FU) * sc_g + mn_g;
                    const float gw2 = (float)((pg >>  8) & 0x0FU) * sc_g + mn_g;
                    const float gw3 = (float)((pg >> 12) & 0x0FU) * sc_g + mn_g;
                    const float gw4 = (float)((pg >> 16) & 0x0FU) * sc_g + mn_g;
                    const float gw5 = (float)((pg >> 20) & 0x0FU) * sc_g + mn_g;
                    const float gw6 = (float)((pg >> 24) & 0x0FU) * sc_g + mn_g;
                    const float gw7 = (float)((pg >> 28) & 0x0FU) * sc_g + mn_g;

                    const float uw0 = (float)((pu >>  0) & 0x0FU) * sc_u + mn_u;
                    const float uw1 = (float)((pu >>  4) & 0x0FU) * sc_u + mn_u;
                    const float uw2 = (float)((pu >>  8) & 0x0FU) * sc_u + mn_u;
                    const float uw3 = (float)((pu >> 12) & 0x0FU) * sc_u + mn_u;
                    const float uw4 = (float)((pu >> 16) & 0x0FU) * sc_u + mn_u;
                    const float uw5 = (float)((pu >> 20) & 0x0FU) * sc_u + mn_u;
                    const float uw6 = (float)((pu >> 24) & 0x0FU) * sc_u + mn_u;
                    const float uw7 = (float)((pu >> 28) & 0x0FU) * sc_u + mn_u;

                    const int x_idx = b_l << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            const float* sx = &s_x[m * TILE_K + x_idx];
                            acc_g[m] += gw0 * sx[0] + gw1 * sx[1] + gw2 * sx[2] + gw3 * sx[3]
                                      + gw4 * sx[4] + gw5 * sx[5] + gw6 * sx[6] + gw7 * sx[7];
                            acc_u[m] += uw0 * sx[0] + uw1 * sx[1] + uw2 * sx[2] + uw3 * sx[3]
                                      + uw4 * sx[4] + uw5 * sx[5] + uw6 * sx[6] + uw7 * sx[7];
                        }
                    }
                }
                for (int b_rem = (b_lim & ~3) + lane; b_rem < b_lim; b_rem += 32) {
                    const int grp = (base_b + b_rem) / g_half;
                    const uint8_t pg = ld_cs_u8(&rp_g[b_rem]);
                    const uint8_t pu = ld_cs_u8(&rp_u[b_rem]);
                    const float sc_g = bf16_to_f32(ld_cs_bf16(&rsc_g[grp]));
                    const float mn_g = bf16_to_f32(ld_cs_bf16(&rmn_g[grp]));
                    const float sc_u = bf16_to_f32(ld_cs_bf16(&rsc_u[grp]));
                    const float mn_u = bf16_to_f32(ld_cs_bf16(&rmn_u[grp]));

                    const float gw0 = (float)(pg & 0x0FU) * sc_g + mn_g;
                    const float gw1 = (float)((pg >> 4) & 0x0FU) * sc_g + mn_g;
                    const float uw0 = (float)(pu & 0x0FU) * sc_u + mn_u;
                    const float uw1 = (float)((pu >> 4) & 0x0FU) * sc_u + mn_u;
                    const int x_idx = b_rem << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            const float sx0 = s_x[m * TILE_K + x_idx + 0];
                            const float sx1 = s_x[m * TILE_K + x_idx + 1];
                            acc_g[m] += gw0 * sx0 + gw1 * sx1;
                            acc_u[m] += uw0 * sx0 + uw1 * sx1;
                        }
                    }
                }
            } else {
                for (int b_l = lane; b_l < b_lim; b_l += 32) {
                    const int grp = (base_b + b_l) / g_half;
                    const uint8_t pg = ld_cs_u8(&rp_g[b_l]);
                    const uint8_t pu = ld_cs_u8(&rp_u[b_l]);
                    const float sc_g = bf16_to_f32(ld_cs_bf16(&rsc_g[grp]));
                    const float mn_g = bf16_to_f32(ld_cs_bf16(&rmn_g[grp]));
                    const float sc_u = bf16_to_f32(ld_cs_bf16(&rsc_u[grp]));
                    const float mn_u = bf16_to_f32(ld_cs_bf16(&rmn_u[grp]));

                    const float gw0 = (float)(pg & 0x0FU) * sc_g + mn_g;
                    const float gw1 = (float)((pg >> 4) & 0x0FU) * sc_g + mn_g;
                    const float uw0 = (float)(pu & 0x0FU) * sc_u + mn_u;
                    const float uw1 = (float)((pu >> 4) & 0x0FU) * sc_u + mn_u;
                    const int x_idx = b_l << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            const float sx0 = s_x[m * TILE_K + x_idx + 0];
                            const float sx1 = s_x[m * TILE_K + x_idx + 1];
                            acc_g[m] += gw0 * sx0 + gw1 * sx1;
                            acc_u[m] += uw0 * sx0 + uw1 * sx1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float g_val = warp_sum(acc_g[m]);
                const float u_val = warp_sum(acc_u[m]);
                if (lane == 0) {
                    inter_f32[((size_t)u * MAX_M + m) * d_ffn + row] = apply_moe_act(g_val, act_kind) * u_val;
                }
            }
        }
    }
}

extern "C" __global__ void moe_uint4_down_accum_kernel(
    const float* __restrict__ inter_f32,        // [MAX_ACTIVE * MAX_M * d_ffn]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (L1 VRAM, slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (L2 Zero-Copy DDR5, slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,    // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights,   // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int d_model,
    int d_ffn,
    int i_pad_half,
    int n_groups_i,
    int group_size,
    int page_bytes,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    extern __shared__ float s_z[]; // [m_cnt * TILE_K]
    __shared__ int s_pair[MAX_M];
    __shared__ float s_w[MAX_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    if (tid < m_cnt) {
        s_pair[tid] = __ldg(&active_pair_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    __syncthreads();

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* dn_q4 = page_ptr + off_dn_q4;
    const bf16_t* dn_wmin = (const bf16_t*)(page_ptr + off_dn_wmin);
    const bf16_t* dn_scale = (const bf16_t*)(page_ptr + off_dn_scale);

    const int i_pad = i_pad_half * 2;
    const int g_half = group_size >> 1;
    const int vec4_ok = (((i_pad_half & 3) == 0) && ((g_half & 3) == 0) && (g_half >= 4));
    const int n_tiles = (i_pad + TILE_K - 1) / TILE_K;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int base_k = tile * TILE_K;
        for (int idx = tid; idx < TILE_K; idx += blockDim.x) {
            const int col = base_k + idx;
            for (int m = 0; m < m_cnt; ++m) {
                s_z[m * TILE_K + idx] = (col < d_ffn)
                    ? __ldg(&inter_f32[((size_t)u * MAX_M + m) * d_ffn + col])
                    : 0.0f;
            }
        }
        __syncthreads();

        if (row < d_model) {
            const int base_b = base_k >> 1;
            const int b_lim = ((base_b + (TILE_K >> 1)) < i_pad_half) ? (TILE_K >> 1) : (i_pad_half - base_b);
            const uint8_t* rp = &dn_q4[(size_t)row * i_pad_half + base_b];
            const bf16_t* rmn = &dn_wmin[(size_t)row * n_groups_i];
            const bf16_t* rsc = &dn_scale[(size_t)row * n_groups_i];

            if (vec4_ok) {
                int b_l = lane * 4;
                for (; b_l + 3 < b_lim; b_l += 128) {
                    const int grp = (base_b + b_l) / g_half;
                    const unsigned int p4 = ld_cs_u32((const unsigned int*)&rp[b_l]);
                    const float sc = bf16_to_f32(ld_cs_bf16(&rsc[grp]));
                    const float mn = bf16_to_f32(ld_cs_bf16(&rmn[grp]));

                    const float w0 = (float)((p4 >>  0) & 0x0FU) * sc + mn;
                    const float w1 = (float)((p4 >>  4) & 0x0FU) * sc + mn;
                    const float w2 = (float)((p4 >>  8) & 0x0FU) * sc + mn;
                    const float w3 = (float)((p4 >> 12) & 0x0FU) * sc + mn;
                    const float w4 = (float)((p4 >> 16) & 0x0FU) * sc + mn;
                    const float w5 = (float)((p4 >> 20) & 0x0FU) * sc + mn;
                    const float w6 = (float)((p4 >> 24) & 0x0FU) * sc + mn;
                    const float w7 = (float)((p4 >> 28) & 0x0FU) * sc + mn;
                    const int z_idx = b_l << 1;

                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            const float* sz = &s_z[m * TILE_K + z_idx];
                            acc[m] += w0 * sz[0] + w1 * sz[1] + w2 * sz[2] + w3 * sz[3]
                                    + w4 * sz[4] + w5 * sz[5] + w6 * sz[6] + w7 * sz[7];
                        }
                    }
                }
                for (int b_rem = (b_lim & ~3) + lane; b_rem < b_lim; b_rem += 32) {
                    const int grp = (base_b + b_rem) / g_half;
                    const uint8_t packed = ld_cs_u8(&rp[b_rem]);
                    const float sc = bf16_to_f32(ld_cs_bf16(&rsc[grp]));
                    const float mn = bf16_to_f32(ld_cs_bf16(&rmn[grp]));
                    const float w0 = (float)(packed & 0x0FU) * sc + mn;
                    const float w1 = (float)((packed >> 4) & 0x0FU) * sc + mn;
                    const int z_idx = b_rem << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            acc[m] += w0 * s_z[m * TILE_K + z_idx + 0] + w1 * s_z[m * TILE_K + z_idx + 1];
                        }
                    }
                }
            } else {
                for (int b_l = lane; b_l < b_lim; b_l += 32) {
                    const int grp = (base_b + b_l) / g_half;
                    const uint8_t packed = ld_cs_u8(&rp[b_l]);
                    const float sc = bf16_to_f32(ld_cs_bf16(&rsc[grp]));
                    const float mn = bf16_to_f32(ld_cs_bf16(&rmn[grp]));
                    const float w0 = (float)(packed & 0x0FU) * sc + mn;
                    const float w1 = (float)((packed >> 4) & 0x0FU) * sc + mn;
                    const int z_idx = b_l << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_cnt) {
                            acc[m] += w0 * s_z[m * TILE_K + z_idx + 0] + w1 * s_z[m * TILE_K + z_idx + 1];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_model) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float s = warp_sum(acc[m]);
                if (lane == 0) {
                    partial_f32[(size_t)s_pair[m] * d_model + row] = s * s_w[m];
                }
            }
        }
    }
}

#define RHT64_SIGN_MASK 0x9E3779B97F4A7C15ULL

__device__ __forceinline__ float rht64_sign(int k) {
    return ((RHT64_SIGN_MASK >> (k & 63)) & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void hadamard64_warp_2elem(float& v0, float& v1, int lane) {
    {
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
    #pragma unroll
    for (int lxor = 1; lxor <= 16; lxor <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffU, v0, lxor);
        const float p1 = __shfl_xor_sync(0xffffffffU, v1, lxor);
        if (lane & lxor) {
            v0 = p0 - v0;
            v1 = p1 - v1;
        } else {
            v0 = v0 + p0;
            v1 = v1 + p1;
        }
    }
}

__device__ __forceinline__ void rht64_fwd_warp_2elem(float& v0, float& v1, int lane) {
    v0 *= rht64_sign(lane << 1);
    v1 *= rht64_sign((lane << 1) + 1);
    hadamard64_warp_2elem(v0, v1, lane);
    v0 *= 0.125f;
    v1 *= 0.125f;
}

__device__ __forceinline__ void rht64_inv_warp_2elem(float& v0, float& v1, int lane) {
    hadamard64_warp_2elem(v0, v1, lane);
    v0 *= 0.125f * rht64_sign(lane << 1);
    v1 *= 0.125f * rht64_sign((lane << 1) + 1);
}

__device__ __forceinline__ float rht64_fwd_smem64(float val, int tid, float* s_w) {
    val *= rht64_sign(tid);
    #pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        const float p = __shfl_xor_sync(0xffffffffU, val, st);
        val = (tid & st) ? (p - val) : (val + p);
    }
    s_w[tid] = val;
    __syncthreads();
    const float p32 = s_w[tid ^ 32];
    val = ((tid & 32) ? (p32 - val) : (val + p32)) * 0.125f;
    __syncthreads();
    return val;
}

extern "C" __global__ void moe_f32_to_bf16_kernel(
    const float* __restrict__ partial_f32,  // [T, K, d_model]
    bf16_t* __restrict__ out_bf16,          // [T, d_model]
    int total_elems,
    int K,
    int d_model,
    int use_rht64
) {
    if (use_rht64) {
        const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int idx0 = pair_idx << 1;
        if (idx0 >= total_elems) return;
        const int lane = threadIdx.x & 31;
        const int t = idx0 / d_model;
        const int col0 = idx0 - t * d_model;
        const float* base = partial_f32 + ((size_t)t * (size_t)K) * (size_t)d_model + col0;
        float v0 = 0.0f, v1 = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float2 p = __ldg(reinterpret_cast<const float2*>(base + (size_t)k * (size_t)d_model));
            v0 += p.x;
            v1 += p.y;
        }
        rht64_inv_warp_2elem(v0, v1, lane);
        out_bf16[idx0] = f32_to_bf16(v0);
        out_bf16[idx0 + 1] = f32_to_bf16(v1);
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const int t = idx / d_model;
        const int col = idx - t * d_model;
        const float* base = partial_f32 + ((size_t)t * (size_t)K) * (size_t)d_model + col;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += __ldg(&base[(size_t)k * (size_t)d_model]);
        }
        out_bf16[idx] = f32_to_bf16(acc);
    }
}

// =============================================================================
// UINT4-WINA L2 Zero-Copy Kernels (Gate-First Conditional Neuron-Major Fetch)
// Splits active routes into:
//   - L1 VRAM hits (`slot >= 0`)   -> exact UINT4 `moe_uint4_gate_up_act_kernel` + `moe_uint4_down_accum_kernel`
//   - L2 DDR5 hits (`slot <= -2`)  -> `moe_wina_gate_q4_kernel` -> `moe_wina_select_top_kernel` -> `moe_wina_up_down_q4_kernel`
// Both accumulate into `partial_f32[pair_id, d]` so `moe_f32_to_bf16_kernel` sums L1 + L2 seamlessly!
// 100% Full CUDA Graph safe (`if (a >= *num_l2_ptr) return;` with zero CPU sync!).
// =============================================================================
extern "C" __global__ void moe_pack_routes_wina_kernel(
    const long long* __restrict__ top_k_index,  // [T * K]
    const float* __restrict__ top_k_weights,    // [T * K]
    const int* __restrict__ expert_to_slot,     // [num_experts]: >=0 L1 VRAM, <=-2 L2 WINA, -1 unmapped
    int* __restrict__ active_slots,             // [MAX_ACTIVE] (L1 only)
    int* __restrict__ active_counts,            // [MAX_ACTIVE]
    int* __restrict__ active_tok_ids,           // [MAX_ACTIVE * MAX_M]
    int* __restrict__ active_pair_ids,          // [MAX_ACTIVE * MAX_M]
    float* __restrict__ active_weights,         // [MAX_ACTIVE * MAX_M]
    int* __restrict__ num_unique_out,           // [1] (L1 unique count)
    int* __restrict__ wina_l2_slots,            // [MAX_ACTIVE] (l2_idx = -2 - slot)
    int* __restrict__ wina_l2_tok_ids,          // [MAX_ACTIVE]
    int* __restrict__ wina_l2_pair_ids,         // [MAX_ACTIVE]
    float* __restrict__ wina_l2_weights,        // [MAX_ACTIVE]
    int* __restrict__ wina_num_l2_out,          // [1] (L2 pair count)
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int T,
    int K,
    int num_experts,
    int d_model
) {
    __shared__ unsigned char s_exp_hit[MAX_EXPERTS];
    __shared__ int s_pair_e[MAX_ACTIVE];
    __shared__ int s_pair_slot[MAX_ACTIVE];
    __shared__ float s_pair_w[MAX_ACTIVE];
    __shared__ unsigned char s_need_zero[MAX_ACTIVE];
    __shared__ int s_num_u;
    __shared__ int s_num_l2;
    __shared__ int s_written_l1;

    const int tid = threadIdx.x;
    const int total_pairs = T * K;
    const int n_exp = (num_experts <= MAX_EXPERTS) ? num_experts : MAX_EXPERTS;
    const int lim = (total_pairs <= MAX_ACTIVE) ? total_pairs : MAX_ACTIVE;

    if (tid == 0) {
        s_num_u = 0;
        s_num_l2 = 0;
        s_written_l1 = 0;
    }
    for (int e = tid; e < n_exp; e += blockDim.x) {
        s_exp_hit[e] = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < lim; idx += blockDim.x) {
        const int e = (int)__ldg(&top_k_index[idx]);
        const int slot = (e >= 0 && e < n_exp) ? __ldg(&expert_to_slot[e]) : -1;
        const float w = __ldg(&top_k_weights[idx]);
        s_pair_e[idx] = e;
        s_pair_slot[idx] = slot;
        s_pair_w[idx] = w;
        s_need_zero[idx] = 1;
        if (slot >= 0) {
            s_exp_hit[e] = 1;
        } else if (slot <= -2) {
            const int l2_pos = atomicAdd(&s_num_l2, 1);
            if (l2_pos < MAX_ACTIVE) {
                wina_l2_slots[l2_pos] = -2 - slot;
                wina_l2_tok_ids[l2_pos] = idx / K;
                wina_l2_pair_ids[l2_pos] = idx;
                wina_l2_weights[l2_pos] = w;
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < n_exp; e += blockDim.x) {
        if (!s_exp_hit[e]) continue;
        const int u = atomicAdd(&s_num_u, 1);
        int slot_val = -1;
        int pos = 0;
        int last_t = -1;
        int last_pair = 0;
        float acc_w = 0.0f;
        for (int idx = 0; idx < lim; ++idx) {
            if (s_pair_e[idx] != e) continue;
            const int sl = s_pair_slot[idx];
            if (sl < 0) continue;
            slot_val = sl;
            const int t = idx / K;
            const float w = s_pair_w[idx];
            if (t == last_t) {
                acc_w += w;
            } else {
                if (last_t >= 0 && pos < MAX_M) {
                    const int dst = u * MAX_M + pos;
                    active_tok_ids[dst] = last_t;
                    active_pair_ids[dst] = last_pair;
                    active_weights[dst] = acc_w;
                    s_need_zero[last_pair] = 0;
                    atomicAdd(&s_written_l1, 1);
                    pos++;
                }
                if (pos < MAX_M) {
                    last_t = t;
                    last_pair = idx;
                    acc_w = w;
                } else {
                    last_t = -2;
                }
            }
        }
        if (last_t >= 0 && pos < MAX_M) {
            const int dst = u * MAX_M + pos;
            active_tok_ids[dst] = last_t;
            active_pair_ids[dst] = last_pair;
            active_weights[dst] = acc_w;
            s_need_zero[last_pair] = 0;
            atomicAdd(&s_written_l1, 1);
            pos++;
        }
        active_slots[u] = slot_val;
        active_counts[u] = pos;
    }
    __syncthreads();

    if (tid == 0) {
        *num_unique_out = s_num_u;
        *wina_num_l2_out = (s_num_l2 <= MAX_ACTIVE) ? s_num_l2 : MAX_ACTIVE;
    }
    if (s_written_l1 >= total_pairs) return;
    for (int idx = 0; idx < total_pairs; ++idx) {
        if (idx >= MAX_ACTIVE || s_need_zero[idx]) {
            float* dst_p = partial_f32 + (size_t)idx * (size_t)d_model;
            for (int d = tid; d < d_model; d += blockDim.x) {
                dst_p[d] = 0.0f;
            }
        }
    }
}

extern "C" __global__ void moe_pack_routes_q3_l1_l2_kernel(
    const long long* __restrict__ top_k_index,  // [T * K]
    const float* __restrict__ top_k_weights,    // [T * K]
    const int* __restrict__ expert_to_slot,     // [num_experts]: >=0 L1 Q3 VRAM, <=-2 L2 Q3 WINA, -1 unmapped
    int* __restrict__ wina_l1_slots,            // [MAX_ACTIVE]
    int* __restrict__ wina_l1_tok_ids,          // [MAX_ACTIVE]
    int* __restrict__ wina_l1_pair_ids,         // [MAX_ACTIVE]
    float* __restrict__ wina_l1_weights,        // [MAX_ACTIVE]
    int* __restrict__ wina_num_l1_out,          // [1]
    int* __restrict__ wina_l2_slots,            // [MAX_ACTIVE]
    int* __restrict__ wina_l2_tok_ids,          // [MAX_ACTIVE]
    int* __restrict__ wina_l2_pair_ids,         // [MAX_ACTIVE]
    float* __restrict__ wina_l2_weights,        // [MAX_ACTIVE]
    int* __restrict__ wina_num_l2_out,          // [1]
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int T,
    int K,
    int num_experts,
    int d_model
) {
    const int tid = threadIdx.x;
    const int total_partial = T * K * d_model;
    for (int i = tid; i < total_partial; i += blockDim.x) {
        partial_f32[i] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int num_l1 = 0;
        int num_l2 = 0;
        const int total_pairs = T * K;
        for (int idx = 0; idx < total_pairs; ++idx) {
            const int t = idx / K;
            const int e = (int)top_k_index[idx];
            if (e < 0 || e >= num_experts) continue;
            const int slot = expert_to_slot[e];
            if (slot == -1) continue;
            const float w = top_k_weights[idx];
            if (slot >= 0) {
                if (num_l1 < MAX_ACTIVE) {
                    wina_l1_slots[num_l1] = slot;
                    wina_l1_tok_ids[num_l1] = t;
                    wina_l1_pair_ids[num_l1] = idx;
                    wina_l1_weights[num_l1] = w;
                    num_l1++;
                }
            } else if (slot <= -2) {
                if (num_l2 < MAX_ACTIVE) {
                    wina_l2_slots[num_l2] = -2 - slot;
                    wina_l2_tok_ids[num_l2] = t;
                    wina_l2_pair_ids[num_l2] = idx;
                    wina_l2_weights[num_l2] = w;
                    num_l2++;
                }
            }
        }
        *wina_num_l1_out = num_l1;
        *wina_num_l2_out = num_l2;
    }
}

__device__ __forceinline__ float wina_dot_q4_grp64_bf16(
    const uint4* __restrict__ q4_u4,
    unsigned int mn_sc_packed,
    const bf16_t* __restrict__ xp
) {
    const float mn = bf16_to_f32((bf16_t)(mn_sc_packed & 0xFFFFU));
    const float sc = bf16_to_f32((bf16_t)(mn_sc_packed >> 16));
    uint4 v0 = ld_cs_u4(&q4_u4[0]);
    uint4 v1 = ld_cs_u4(&q4_u4[1]);
    unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float qdot = 0.0f;
    float xsum = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        unsigned int w = words[wi];
        const bf16_t* xw = xp + (wi << 3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xv = bf16_to_f32(__ldg(&xw[k]));
            xsum += xv;
            qdot += (float)((w >> (k << 2)) & 0x0FU) * xv;
        }
    }
    return qdot * sc + xsum * mn;
}

extern "C" __global__ void moe_wina_gate_q4_kernel(
    const bf16_t* __restrict__ x_in,          // [T, d_model]
    const uint8_t* __restrict__ l2_wina_pages,// [l2_slots, page_bytes]
    const int* __restrict__ wina_l2_slots,    // [MAX_L2]
    const int* __restrict__ wina_l2_tok_ids,  // [MAX_L2]
    const int* __restrict__ wina_num_l2_ptr,  // [1]
    float* __restrict__ gate_act_out,         // [MAX_L2, d_ffn]
    float* __restrict__ wina_score_out,       // [MAX_L2, d_ffn]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int off_gate,
    int off_wina_norm,
    int act_kind
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= d_ffn) return;

    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const uint8_t* page = l2_wina_pages + (size_t)l2_idx * (size_t)page_bytes;
    const uint8_t* row_ptr = page + off_gate + (size_t)row * (size_t)row_bytes;
    const float dn_norm = bf16_to_f32(ld_cs_bf16(&((const bf16_t*)(page + off_wina_norm))[row]));

    const uint4* q4_base = (const uint4*)row_ptr;
    const unsigned int* ms_base = (const unsigned int*)(row_ptr + n_groups_d * 32);
    float acc = 0.0f;
    for (int g = lane; g < n_groups_d; g += 32) {
        acc += wina_dot_q4_grp64_bf16(q4_base + g * 2, ld_cs_u32(&ms_base[g]), xt + (g << 6));
    }

    float g_val = warp_sum(acc);
    if (lane == 0) {
        float ga = apply_moe_act(g_val, act_kind);
        gate_act_out[(size_t)a * (size_t)d_ffn + row] = ga;
        wina_score_out[(size_t)a * (size_t)d_ffn + row] = fabsf(ga) * dn_norm;
    }
}

extern "C" __global__ void moe_wina_select_top_kernel(
    const float* __restrict__ wina_scores,    // [MAX_L2, d_ffn]
    const int* __restrict__ wina_num_l2_ptr,  // [1]
    int* __restrict__ active_neurons,         // [MAX_L2, k_keep]
    int d_ffn,
    int k_keep
) {
    const int a = blockIdx.x;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    __shared__ float s_sc[2048];
    __shared__ float s_lo, s_hi, s_thr;
    __shared__ int s_cnt;

    const float* sc_row = wina_scores + (size_t)a * (size_t)d_ffn;
    float local_max = 0.0f;
    for (int j = tid; j < d_ffn; j += blockDim.x) {
        float v = sc_row[j];
        if (j < 2048) s_sc[j] = v;
        if (v > local_max) local_max = v;
    }
    if (tid == 0) { s_lo = 0.0f; s_hi = 0.0f; }
    __syncthreads();
    atomicMax((int*)&s_hi, __float_as_int(local_max));
    __syncthreads();

    for (int iter = 0; iter < 14; ++iter) {
        if (tid == 0) { s_thr = 0.5f * (s_lo + s_hi); s_cnt = 0; }
        __syncthreads();
        float thr = s_thr;
        int c = 0;
        for (int j = tid; j < d_ffn; j += blockDim.x) {
            float v = (j < 2048) ? s_sc[j] : sc_row[j];
            if (v >= thr) c++;
        }
        if (c > 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0) {
            if (s_cnt > k_keep) s_lo = thr;
            else s_hi = thr;
        }
        __syncthreads();
    }

    if (tid == 0) s_cnt = 0;
    __syncthreads();
    float final_thr = s_hi;
    int* out_row = active_neurons + (size_t)a * (size_t)k_keep;

    for (int j = tid; j < d_ffn; j += blockDim.x) {
        float v = (j < 2048) ? s_sc[j] : sc_row[j];
        if (v >= final_thr) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < k_keep) out_row[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < d_ffn; j += blockDim.x) {
        float v = (j < 2048) ? s_sc[j] : sc_row[j];
        if (v < final_thr && v >= s_lo) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < k_keep) out_row[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < k_keep; j += blockDim.x) {
        if (j >= s_cnt) out_row[j] = j;
    }
}

extern "C" __global__ void moe_wina_up_down_q4_kernel(
    const bf16_t* __restrict__ x_in,          // [T, d_model]
    const uint8_t* __restrict__ l2_wina_pages,// [l2_slots, page_bytes]
    const int* __restrict__ wina_l2_slots,    // [MAX_L2]
    const int* __restrict__ wina_l2_tok_ids,  // [MAX_L2]
    const int* __restrict__ wina_l2_pair_ids, // [MAX_L2]
    const float* __restrict__ wina_l2_weights,// [MAX_L2]
    const int* __restrict__ wina_num_l2_ptr,  // [1]
    const float* __restrict__ gate_act,       // [MAX_L2, d_ffn]
    const int* __restrict__ active_neurons,   // [MAX_L2, k_keep]
    float* __restrict__ partial_f32,          // [T * K * d_model] (each pair has its own row!)
    int d_model,
    int d_ffn,
    int k_keep,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_slabs
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot_k = blockIdx.x * 4 + warp;
    if (slot_k >= k_keep) return;

    const int j = (k_keep < d_ffn) ? active_neurons[(size_t)a * (size_t)k_keep + slot_k] : slot_k;
    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const int pair_id = wina_l2_pair_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const uint8_t* page = l2_wina_pages + (size_t)l2_idx * (size_t)page_bytes;
    const uint8_t* slab = page + off_slabs + (size_t)j * (size_t)slab_bytes;

    const uint4* up_q4 = (const uint4*)slab;
    const unsigned int* up_ms = (const unsigned int*)(slab + n_groups_d * 32);
    float u_acc = 0.0f;
    for (int g = lane; g < n_groups_d; g += 32) {
        u_acc += wina_dot_q4_grp64_bf16(up_q4 + g * 2, ld_cs_u32(&up_ms[g]), xt + (g << 6));
    }

    float u_val = warp_sum(u_acc);
    u_val = __shfl_sync(0xffffffffU, u_val, 0);
    const float coeff = gate_act[(size_t)a * (size_t)d_ffn + j] * u_val * wina_l2_weights[a];

    const uint8_t* dn_ptr = slab + row_bytes;
    const uint4* dn_q4 = (const uint4*)dn_ptr;
    const unsigned int* dn_ms = (const unsigned int*)(dn_ptr + n_groups_d * 32);
    float* dst_row = partial_f32 + (size_t)pair_id * (size_t)d_model;

    for (int g = lane; g < n_groups_d; g += 32) {
        unsigned int mn_sc = ld_cs_u32(&dn_ms[g]);
        const float mn_c = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU)) * coeff;
        const float sc_c = bf16_to_f32((bf16_t)(mn_sc >> 16)) * coeff;
        uint4 v0 = ld_cs_u4(&dn_q4[g * 2]);
        uint4 v1 = ld_cs_u4(&dn_q4[g * 2 + 1]);
        unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float* yp = dst_row + (g << 6);
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            unsigned int w = words[wi];
            float* yw = yp + (wi << 3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                atomicAdd(&yw[k], (float)((w >> (k << 2)) & 0x0FU) * sc_c + mn_c);
            }
        }
    }
}

// =============================================================================
// UINT3-WINA Cold L2 Zero-Copy Kernels (exact 3.0 bits/weight: 32w -> 3 uint32)
// 30% smaller L2 pages than legacy UINT4-WINA -> +43% more experts in Host RAM!
// =============================================================================
__device__ __forceinline__ float wina_dot_q3_grp64_bf16(
    const uint2* __restrict__ q3_g,
    unsigned int mn_sc,
    const bf16_t* __restrict__ xp
) {
    float mn = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU));
    float sc = bf16_to_f32((bf16_t)(mn_sc >> 16));
    uint2 v0 = ld_cs_u2(&q3_g[0]);
    uint2 v1 = ld_cs_u2(&q3_g[1]);
    uint2 v2 = ld_cs_u2(&q3_g[2]);
    unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
    float qdot = 0.0f;
    float xsum = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        unsigned int u0 = w[h * 3 + 0];
        unsigned int u1 = w[h * 3 + 1];
        unsigned int u2 = w[h * 3 + 2];
        const bf16_t* xh = xp + (h << 5);
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            float xv = bf16_to_f32(__ldg(&xh[i]));
            xsum += xv;
            qdot += (float)((u0 >> (i * 3)) & 7U) * xv;
        }
        {
            float xv = bf16_to_f32(__ldg(&xh[10]));
            xsum += xv;
            unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
            qdot += (float)q10 * xv;
        }
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            float xv = bf16_to_f32(__ldg(&xh[11 + i]));
            xsum += xv;
            qdot += (float)((u1 >> (1 + i * 3)) & 7U) * xv;
        }
        {
            float xv = bf16_to_f32(__ldg(&xh[21]));
            xsum += xv;
            unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
            qdot += (float)q21 * xv;
        }
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            float xv = bf16_to_f32(__ldg(&xh[22 + i]));
            xsum += xv;
            qdot += (float)((u2 >> (2 + i * 3)) & 7U) * xv;
        }
    }
    return qdot * sc + xsum * mn;
}

extern "C" __global__ void moe_wina_gate_q3_kernel(
    const bf16_t* __restrict__ x_in,
    const uint8_t* __restrict__ l2_wina_pages,
    const int* __restrict__ wina_l2_slots,
    const int* __restrict__ wina_l2_tok_ids,
    const int* __restrict__ wina_num_l2_ptr,
    float* __restrict__ gate_act_out,
    float* __restrict__ wina_score_out,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int page_bytes,
    int off_gate,
    int off_wina_norm,
    int act_kind
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= d_ffn) return;

    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const uint8_t* page = l2_wina_pages + (size_t)l2_idx * (size_t)page_bytes;
    const uint8_t* row_ptr = page + off_gate + (size_t)row * (size_t)row_bytes;
    const float dn_norm = bf16_to_f32(ld_cs_bf16(&((const bf16_t*)(page + off_wina_norm))[row]));

    const uint2* q3_base = (const uint2*)row_ptr;
    const unsigned int* ms_base = (const unsigned int*)(row_ptr + n_groups_d * 24);
    float acc = 0.0f;
    for (int g = lane; g < n_groups_d; g += 32) {
        acc += wina_dot_q3_grp64_bf16(q3_base + g * 3, ld_cs_u32(&ms_base[g]), xt + (g << 6));
    }

    float g_val = warp_sum(acc);
    if (lane == 0) {
        float ga = apply_moe_act(g_val, act_kind);
        gate_act_out[(size_t)a * (size_t)d_ffn + row] = ga;
        wina_score_out[(size_t)a * (size_t)d_ffn + row] = fabsf(ga) * dn_norm;
    }
}

extern "C" __global__ void moe_wina_up_down_q3_kernel(
    const bf16_t* __restrict__ x_in,
    const uint8_t* __restrict__ l2_wina_pages,
    const int* __restrict__ wina_l2_slots,
    const int* __restrict__ wina_l2_tok_ids,
    const int* __restrict__ wina_l2_pair_ids,
    const float* __restrict__ wina_l2_weights,
    const int* __restrict__ wina_num_l2_ptr,
    const float* __restrict__ gate_act,
    const int* __restrict__ active_neurons,
    float* __restrict__ partial_f32,
    int d_model,
    int d_ffn,
    int k_keep,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_slabs
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot_k = blockIdx.x * 4 + warp;
    if (slot_k >= k_keep) return;

    const int j = (k_keep < d_ffn) ? active_neurons[(size_t)a * (size_t)k_keep + slot_k] : slot_k;
    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const int pair_id = wina_l2_pair_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const uint8_t* page = l2_wina_pages + (size_t)l2_idx * (size_t)page_bytes;
    const uint8_t* slab = page + off_slabs + (size_t)j * (size_t)slab_bytes;

    const uint2* up_q3 = (const uint2*)slab;
    const unsigned int* up_ms = (const unsigned int*)(slab + n_groups_d * 24);
    float u_acc = 0.0f;
    for (int g = lane; g < n_groups_d; g += 32) {
        u_acc += wina_dot_q3_grp64_bf16(up_q3 + g * 3, ld_cs_u32(&up_ms[g]), xt + (g << 6));
    }

    float u_val = warp_sum(u_acc);
    u_val = __shfl_sync(0xffffffffU, u_val, 0);
    const float coeff = gate_act[(size_t)a * (size_t)d_ffn + j] * u_val * wina_l2_weights[a];

    const uint8_t* dn_ptr = slab + row_bytes;
    const uint2* dn_q3 = (const uint2*)dn_ptr;
    const unsigned int* dn_ms = (const unsigned int*)(dn_ptr + n_groups_d * 24);
    float* dst_row = partial_f32 + (size_t)pair_id * (size_t)d_model;

    for (int g = lane; g < n_groups_d; g += 32) {
        unsigned int mn_sc = ld_cs_u32(&dn_ms[g]);
        const float mn_c = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU)) * coeff;
        const float sc_c = bf16_to_f32((bf16_t)(mn_sc >> 16)) * coeff;
        uint2 v0 = ld_cs_u2(&dn_q3[g * 3 + 0]);
        uint2 v1 = ld_cs_u2(&dn_q3[g * 3 + 1]);
        uint2 v2 = ld_cs_u2(&dn_q3[g * 3 + 2]);
        unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
        float* yp = dst_row + (g << 6);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned int u0 = w[h * 3 + 0];
            unsigned int u1 = w[h * 3 + 1];
            unsigned int u2 = w[h * 3 + 2];
            float* yh = yp + (h << 5);
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[i], (float)((u0 >> (i * 3)) & 7U) * sc_c + mn_c);
            }
            {
                unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
                atomicAdd(&yh[10], (float)q10 * sc_c + mn_c);
            }
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[11 + i], (float)((u1 >> (1 + i * 3)) & 7U) * sc_c + mn_c);
            }
            {
                unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
                atomicAdd(&yh[21], (float)q21 * sc_c + mn_c);
            }
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[22 + i], (float)((u2 >> (2 + i * 3)) & 7U) * sc_c + mn_c);
            }
        }
    }
}

// =============================================================================
// In-VRAM Rank-R Gate Sketch L2 WINA Kernels (0 B PCIe for Phase 1 Gate!)
// 1. `moe_wina_gate_sketch_kernel`: scores all d_ffn neurons purely in GPU VRAM
//    via low-rank W_gate ≈ A @ B (rank R=16..32, ~112 KB/expert).
// 2. `moe_wina_gate_up_down_q3_kernel`: streams ONLY the top-k_keep neurons'
//    (gate, up, down) over PCIe, computing 100% exact gate activation on kept
//    neurons while skipping dropped gate_proj rows completely!
// =============================================================================
extern "C" __global__ void moe_wina_gate_sketch_kernel(
    const bf16_t* __restrict__ x_in,             // [T, d_model]
    const bf16_t* __restrict__ l2_sketch_A,      // [l2_slots, d_ffn, R]
    const bf16_t* __restrict__ l2_sketch_B,      // [l2_slots, R, d_model]
    const bf16_t* __restrict__ l2_sketch_dn,     // [l2_slots, d_ffn]
    const int* __restrict__ wina_l2_slots,
    const int* __restrict__ wina_l2_tok_ids,
    const int* __restrict__ wina_num_l2_ptr,
    float* __restrict__ wina_score_out,          // [max_pairs, d_ffn]
    int d_model,
    int d_ffn,
    int sketch_rank,
    int act_kind
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const bf16_t* B_mat = l2_sketch_B + (size_t)l2_idx * (size_t)sketch_rank * (size_t)d_model;

    __shared__ float s_z[64];
    for (int r = warp; r < sketch_rank; r += 8) {
        const bf16_t* br = B_mat + (size_t)r * (size_t)d_model;
        float acc = 0.0f;
        for (int k = lane; k < d_model; k += 32) {
            acc = fmaf(bf16_to_f32(xt[k]), bf16_to_f32(br[k]), acc);
        }
        float z = warp_sum(acc);
        if (lane == 0) s_z[r] = z;
    }
    __syncthreads();

    const bf16_t* A_mat = l2_sketch_A + (size_t)l2_idx * (size_t)d_ffn * (size_t)sketch_rank;
    const bf16_t* dn_n  = l2_sketch_dn + (size_t)l2_idx * (size_t)d_ffn;
    for (int j = tid; j < d_ffn; j += 256) {
        const bf16_t* aj = A_mat + (size_t)j * (size_t)sketch_rank;
        float g_hat = 0.0f;
        for (int r = 0; r < sketch_rank; ++r) {
            g_hat = fmaf(bf16_to_f32(aj[r]), s_z[r], g_hat);
        }
        float ga = apply_moe_act(g_hat, act_kind);
        wina_score_out[(size_t)a * (size_t)d_ffn + j] = fabsf(ga) * bf16_to_f32(dn_n[j]);
    }
}

extern "C" __global__ void moe_wina_gate_up_down_q3_kernel(
    const bf16_t* __restrict__ x_in,
    const uint8_t* __restrict__ l2_wina_pages,
    const int* __restrict__ wina_l2_slots,
    const int* __restrict__ wina_l2_tok_ids,
    const int* __restrict__ wina_l2_pair_ids,
    const float* __restrict__ wina_l2_weights,
    const int* __restrict__ wina_num_l2_ptr,
    const int* __restrict__ active_neurons,
    float* __restrict__ partial_f32,
    int d_model,
    int d_ffn,
    int k_keep,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_gate,
    int off_slabs,
    int act_kind
) {
    const int a = blockIdx.y;
    if (a >= *wina_num_l2_ptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot_k = blockIdx.x * 4 + warp;
    if (slot_k >= k_keep) return;

    const int j = (k_keep < d_ffn) ? active_neurons[(size_t)a * (size_t)k_keep + slot_k] : slot_k;
    const int l2_idx = wina_l2_slots[a];
    const int t = wina_l2_tok_ids[a];
    const int pair_id = wina_l2_pair_ids[a];
    const bf16_t* xt = x_in + (size_t)t * (size_t)d_model;
    const uint8_t* page = l2_wina_pages + (size_t)l2_idx * (size_t)page_bytes;

    // Exact gate_proj[j] + up_proj[j] dot products (ONLY for the k_keep selected neurons!)
    const uint8_t* g_ptr = page + off_gate + (size_t)j * (size_t)row_bytes;
    const uint2* g_q3 = (const uint2*)g_ptr;
    const unsigned int* g_ms = (const unsigned int*)(g_ptr + n_groups_d * 24);

    const uint8_t* slab = page + off_slabs + (size_t)j * (size_t)slab_bytes;
    const uint2* up_q3 = (const uint2*)slab;
    const unsigned int* up_ms = (const unsigned int*)(slab + n_groups_d * 24);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g = lane; g < n_groups_d; g += 32) {
        const bf16_t* xg = xt + (g << 6);
        g_acc += wina_dot_q3_grp64_bf16(g_q3 + g * 3, ld_cs_u32(&g_ms[g]), xg);
        u_acc += wina_dot_q3_grp64_bf16(up_q3 + g * 3, ld_cs_u32(&up_ms[g]), xg);
    }

    float g_val = __shfl_sync(0xffffffffU, warp_sum(g_acc), 0);
    float u_val = __shfl_sync(0xffffffffU, warp_sum(u_acc), 0);
    const float coeff = apply_moe_act(g_val, act_kind) * u_val * wina_l2_weights[a];

    const uint8_t* dn_ptr = slab + row_bytes;
    const uint2* dn_q3 = (const uint2*)dn_ptr;
    const unsigned int* dn_ms = (const unsigned int*)(dn_ptr + n_groups_d * 24);
    float* dst_row = partial_f32 + (size_t)pair_id * (size_t)d_model;

    for (int g = lane; g < n_groups_d; g += 32) {
        unsigned int mn_sc = ld_cs_u32(&dn_ms[g]);
        const float mn_c = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU)) * coeff;
        const float sc_c = bf16_to_f32((bf16_t)(mn_sc >> 16)) * coeff;
        uint2 v0 = ld_cs_u2(&dn_q3[g * 3 + 0]);
        uint2 v1 = ld_cs_u2(&dn_q3[g * 3 + 1]);
        uint2 v2 = ld_cs_u2(&dn_q3[g * 3 + 2]);
        unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
        float* yp = dst_row + (g << 6);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned int u0 = w[h * 3 + 0];
            unsigned int u1 = w[h * 3 + 1];
            unsigned int u2 = w[h * 3 + 2];
            float* yh = yp + (h << 5);
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[i], (float)((u0 >> (i * 3)) & 7U) * sc_c + mn_c);
            }
            {
                unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
                atomicAdd(&yh[10], (float)q10 * sc_c + mn_c);
            }
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[11 + i], (float)((u1 >> (1 + i * 3)) & 7U) * sc_c + mn_c);
            }
            {
                unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
                atomicAdd(&yh[21], (float)q21 * sc_c + mn_c);
            }
            #pragma unroll
            for (int i = 0; i < 10; ++i) {
                atomicAdd(&yh[22 + i], (float)((u2 >> (2 + i * 3)) & 7U) * sc_c + mn_c);
            }
        }
    }
}

// =============================================================================
// Fast Zero-Atomic Deduplicated UINT3 L1 VRAM Kernels
// Eliminates the 512x global atomicAdd storm and per-(token,expert) weight
// reloads of `moe_wina_up_down_q3_kernel` on L1 VRAM hits (~6x faster!).
// Uses the exact existing `WINAExpertPageLayout(bits=3)` page format.
// =============================================================================
__device__ __forceinline__ unsigned int extract_q3_lane(
    unsigned int u0, unsigned int u1, unsigned int u2, int lane
) {
    if (lane < 10) return (u0 >> (lane * 3)) & 7U;
    if (lane == 10) return ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
    if (lane < 21) return (u1 >> (1 + (lane - 11) * 3)) & 7U;
    if (lane == 21) return ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
    return (u2 >> (2 + (lane - 22) * 3)) & 7U;
}

#define TILE_Q3_D 1024
#define TILE_Q3_GROUPS 16

__device__ __forceinline__ float half_warp_sum16(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float q3_dot_grp64_smem(
    const uint2* __restrict__ q3_g,
    const float* __restrict__ sx64
) {
    uint2 v0 = ld_cs_u2(&q3_g[0]);
    uint2 v1 = ld_cs_u2(&q3_g[1]);
    uint2 v2 = ld_cs_u2(&q3_g[2]);
    unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
    float qdot = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        unsigned int u0 = w[h * 3 + 0];
        unsigned int u1 = w[h * 3 + 1];
        unsigned int u2 = w[h * 3 + 2];
        const float* xh = sx64 + (h << 5);
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            qdot = fmaf((float)((u0 >> (i * 3)) & 7U), xh[i], qdot);
        }
        {
            unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
            qdot = fmaf((float)q10, xh[10], qdot);
        }
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            qdot = fmaf((float)((u1 >> (1 + i * 3)) & 7U), xh[11 + i], qdot);
        }
        {
            unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
            qdot = fmaf((float)q21, xh[21], qdot);
        }
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            qdot = fmaf((float)((u2 >> (2 + i * 3)) & 7U), xh[22 + i], qdot);
        }
    }
    return qdot;
}

extern "C" __global__ void moe_q3_l1_gate_up_act_kernel(
    const bf16_t* __restrict__ x_in,          // [T, d_model]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights, // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_gate,
    int off_slabs,
    int act_kind
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    extern __shared__ float s_x[];  // [m_cnt * TILE_Q3_D]
    __shared__ float s_xsum[MAX_M * TILE_Q3_GROUPS];
    __shared__ int s_toks[MAX_M];
    __shared__ float s_w[MAX_M];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int row = blockIdx.x * n_warps + warp;

    if (tid < m_cnt) {
        s_toks[tid] = active_tok_ids[u * MAX_M + tid];
        s_w[tid] = active_weights[u * MAX_M + tid];
    }
    __syncthreads();

    const int slot = active_slots[u];
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const int is_up = (lane >= 16);
    const int gt = lane & 15;
    const uint8_t* w_ptr = (row < d_ffn)
        ? (is_up
            ? (page + off_slabs + (size_t)row * (size_t)slab_bytes)
            : (page + off_gate + (size_t)row * (size_t)row_bytes))
        : nullptr;
    const uint2* w_q3 = (const uint2*)w_ptr;
    const unsigned int* w_ms = (row < d_ffn) ? (const unsigned int*)(w_ptr + n_groups_d * 24) : nullptr;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    for (int base_g = 0; base_g < n_groups_d; base_g += TILE_Q3_GROUPS) {
        const int g_cnt = (base_g + TILE_Q3_GROUPS <= n_groups_d) ? TILE_Q3_GROUPS : (n_groups_d - base_g);
        const int k_cnt = g_cnt << 6;
        const int base_k = base_g << 6;

        for (int idx = tid; idx < k_cnt; idx += blockDim.x) {
            const int col = base_k + idx;
            for (int m = 0; m < m_cnt; ++m) {
                s_x[m * TILE_Q3_D + idx] = bf16_to_f32(__ldg(&x_in[(size_t)s_toks[m] * (size_t)d_model + col]));
            }
        }
        __syncthreads();

        const int total_mg = m_cnt * g_cnt;
        for (int mg = warp; mg < total_mg; mg += n_warps) {
            const int m = mg / g_cnt;
            const int g_loc = mg - m * g_cnt;
            const float* sx_g = &s_x[m * TILE_Q3_D + (g_loc << 6)];
            float psum = sx_g[lane] + sx_g[32 + lane];
            psum = warp_sum(psum);
            if (lane == 0) {
                s_xsum[m * TILE_Q3_GROUPS + g_loc] = psum;
            }
        }
        __syncthreads();

        if (row < d_ffn && gt < g_cnt) {
            const int g = base_g + gt;
            const unsigned int wm = ld_cs_u32(&w_ms[g]);
            const float mn = bf16_to_f32((bf16_t)(wm & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(wm >> 16));
            const uint2* wq = w_q3 + g * 3;
            const uint2 v0 = ld_cs_u2(&wq[0]);
            const uint2 v1 = ld_cs_u2(&wq[1]);
            const uint2 v2 = ld_cs_u2(&wq[2]);
            const unsigned int words[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};

            // Unpack each 32-weight half ONCE in registers and accumulate across unrolled `MAX_M` (zero local-mem spill!)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int u0 = words[h * 3 + 0];
                const unsigned int u1 = words[h * 3 + 1];
                const unsigned int u2 = words[h * 3 + 2];
                float qw[32];
                #pragma unroll
                for (int i = 0; i < 10; ++i) qw[i] = (float)((u0 >> (i * 3)) & 7U);
                qw[10] = (float)(((u0 >> 30) & 3U) | ((u1 & 1U) << 2));
                #pragma unroll
                for (int i = 0; i < 10; ++i) qw[11 + i] = (float)((u1 >> (1 + i * 3)) & 7U);
                qw[21] = (float)(((u1 >> 31) & 1U) | ((u2 & 3U) << 1));
                #pragma unroll
                for (int i = 0; i < 10; ++i) qw[22 + i] = (float)((u2 >> (2 + i * 3)) & 7U);

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        const float* xh = &s_x[m * TILE_Q3_D + (gt << 6) + (h << 5)];
                        float qdot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            qdot = fmaf(qw[i], xh[i], qdot);
                        }
                        acc[m] += qdot * sc;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    acc[m] += s_xsum[m * TILE_Q3_GROUPS + gt] * mn;
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                float hs = half_warp_sum16(acc[m]);
                float gv = __shfl_sync(0xffffffffU, hs, 0);
                float uv = __shfl_sync(0xffffffffU, hs, 16);
                if (lane == 0) {
                    inter_f32[(size_t)(u * MAX_M + m) * (size_t)d_ffn + row] = apply_moe_act(gv, act_kind) * uv * s_w[m];
                }
            }
        }
    }
}

#define Q3_DN_SPLIT_WARPS 8

extern "C" __global__ void moe_q3_l1_down_gather_kernel(
    const float* __restrict__ inter_f32,      // [MAX_ACTIVE * MAX_M * d_ffn]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,  // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ partial_f32,          // [T * K * d_model]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_slabs
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    __shared__ float s_red[Q3_DN_SPLIT_WARPS][MAX_M][64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = blockIdx.x;
    if (g >= n_groups_d) return;

    const int slot = active_slots[u];
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* dn_base0 = page + off_slabs + row_bytes;
    const int q3_off = g * 24;
    const int ms_off = n_groups_d * 24 + g * 4;
    const float* coeff_base = inter_f32 + (size_t)(u * MAX_M) * (size_t)d_ffn;

    // Partition `0 .. d_ffn` across `Q3_DN_SPLIT_WARPS` (8 warps -> 64 neurons/warp on d_ffn=512, 256+ CTAs across 128 SMs!)
    const int chunk_j = (((d_ffn + Q3_DN_SPLIT_WARPS - 1) / Q3_DN_SPLIT_WARPS) + 3) & ~3;
    const int j_start = warp * chunk_j;
    const int j_end = (j_start + chunk_j < d_ffn) ? (j_start + chunk_j) : d_ffn;

    const int sub_n = lane / 7;     // 0..3 for lanes 0..27 (4 neurons loaded in parallel!)
    const int sub_w = lane - sub_n * 7;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    int j = j_start;
    for (; j + 3 < j_end; j += 4) {
        unsigned int loaded = 0U;
        if (lane < 28) {
            const uint8_t* dn_j = dn_base0 + (size_t)(j + sub_n) * (size_t)slab_bytes;
            loaded = (sub_w < 6)
                ? ld_cs_u32((const unsigned int*)(dn_j + q3_off) + sub_w)
                : ld_cs_u32((const unsigned int*)(dn_j + ms_off));
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = k * 7;
            unsigned int u0 = __shfl_sync(0xffffffffU, loaded, b + 0);
            unsigned int u1 = __shfl_sync(0xffffffffU, loaded, b + 1);
            unsigned int u2 = __shfl_sync(0xffffffffU, loaded, b + 2);
            unsigned int u3 = __shfl_sync(0xffffffffU, loaded, b + 3);
            unsigned int u4 = __shfl_sync(0xffffffffU, loaded, b + 4);
            unsigned int u5 = __shfl_sync(0xffffffffU, loaded, b + 5);
            unsigned int mn_sc = __shfl_sync(0xffffffffU, loaded, b + 6);
            float mn = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU));
            float sc = bf16_to_f32((bf16_t)(mn_sc >> 16));
            float w0 = (float)extract_q3_lane(u0, u1, u2, lane) * sc + mn;
            float w1 = (float)extract_q3_lane(u3, u4, u5, lane) * sc + mn;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    const float cm = __ldg(&coeff_base[(size_t)m * (size_t)d_ffn + (j + k)]);
                    acc0[m] = fmaf(w0, cm, acc0[m]);
                    acc1[m] = fmaf(w1, cm, acc1[m]);
                }
            }
        }
    }
    for (; j < j_end; ++j) {
        const uint8_t* dn_j = dn_base0 + (size_t)j * (size_t)slab_bytes;
        unsigned int loaded = 0U;
        if (lane < 6) {
            loaded = ld_cs_u32((const unsigned int*)(dn_j + q3_off) + lane);
        } else if (lane == 6) {
            loaded = ld_cs_u32((const unsigned int*)(dn_j + ms_off));
        }
        unsigned int u0 = __shfl_sync(0xffffffffU, loaded, 0);
        unsigned int u1 = __shfl_sync(0xffffffffU, loaded, 1);
        unsigned int u2 = __shfl_sync(0xffffffffU, loaded, 2);
        unsigned int u3 = __shfl_sync(0xffffffffU, loaded, 3);
        unsigned int u4 = __shfl_sync(0xffffffffU, loaded, 4);
        unsigned int u5 = __shfl_sync(0xffffffffU, loaded, 5);
        unsigned int mn_sc = __shfl_sync(0xffffffffU, loaded, 6);
        float mn = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU));
        float sc = bf16_to_f32((bf16_t)(mn_sc >> 16));
        float w0 = (float)extract_q3_lane(u0, u1, u2, lane) * sc + mn;
        float w1 = (float)extract_q3_lane(u3, u4, u5, lane) * sc + mn;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float cm = __ldg(&coeff_base[(size_t)m * (size_t)d_ffn + j]);
                acc0[m] = fmaf(w0, cm, acc0[m]);
                acc1[m] = fmaf(w1, cm, acc1[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_cnt) {
            s_red[warp][m][lane] = acc0[m];
            s_red[warp][m][32 + lane] = acc1[m];
        }
    }
    __syncthreads();

    for (int m = warp; m < m_cnt; m += Q3_DN_SPLIT_WARPS) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < Q3_DN_SPLIT_WARPS; ++w) {
            s0 += s_red[w][m][lane];
            s1 += s_red[w][m][32 + lane];
        }
        const int pair_id = active_pair_ids[u * MAX_M + m];
        float* dst = partial_f32 + (size_t)pair_id * (size_t)d_model + (g << 6);
        dst[lane] = s0;
        dst[32 + lane] = s1;
    }
}

extern "C" __global__ void moe_q2_l1_down_gather_kernel(
    const float* __restrict__ inter_f32,      // [MAX_ACTIVE * MAX_M * d_ffn]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,  // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ partial_f32,          // [T * K * d_model]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_slabs
) {
    const int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;

    const int m_cnt = active_counts[u];
    if (m_cnt <= 0) return;

    __shared__ float s_red[Q3_DN_SPLIT_WARPS][MAX_M][64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = blockIdx.x;
    if (g >= n_groups_d) return;

    const int slot = active_slots[u];
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* dn_base0 = page + off_slabs + row_bytes;
    const int q2_off = g * 16;
    const int ms_off = n_groups_d * 16 + g * 4;
    const float* coeff_base = inter_f32 + (size_t)(u * MAX_M) * (size_t)d_ffn;

    const int chunk_j = (((d_ffn + Q3_DN_SPLIT_WARPS - 1) / Q3_DN_SPLIT_WARPS) + 3) & ~3;
    const int j_start = warp * chunk_j;
    const int j_end = (j_start + chunk_j < d_ffn) ? (j_start + chunk_j) : d_ffn;

    const int sub_n = lane / 5;     // 0..5 for lanes 0..29 (6 neurons loaded in parallel!)
    const int sub_w = lane - sub_n * 5;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    int j = j_start;
    for (; j + 5 < j_end; j += 6) {
        unsigned int loaded = 0U;
        if (lane < 30) {
            const uint8_t* dn_j = dn_base0 + (size_t)(j + sub_n) * (size_t)slab_bytes;
            loaded = (sub_w < 4)
                ? ld_cs_u32((const unsigned int*)(dn_j + q2_off) + sub_w)
                : ld_cs_u32((const unsigned int*)(dn_j + ms_off));
        }
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int b = k * 5;
            unsigned int u0 = __shfl_sync(0xffffffffU, loaded, b + 0);
            unsigned int u1 = __shfl_sync(0xffffffffU, loaded, b + 1);
            unsigned int u2 = __shfl_sync(0xffffffffU, loaded, b + 2);
            unsigned int u3 = __shfl_sync(0xffffffffU, loaded, b + 3);
            unsigned int mn_sc = __shfl_sync(0xffffffffU, loaded, b + 4);
            float mn = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU));
            float sc = bf16_to_f32((bf16_t)(mn_sc >> 16));
            float w0 = (float)extract_q2_lane(u0, u1, lane) * sc + mn;
            float w1 = (float)extract_q2_lane(u2, u3, lane) * sc + mn;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    const float cm = __ldg(&coeff_base[(size_t)m * (size_t)d_ffn + (j + k)]);
                    acc0[m] = fmaf(w0, cm, acc0[m]);
                    acc1[m] = fmaf(w1, cm, acc1[m]);
                }
            }
        }
    }
    for (; j < j_end; ++j) {
        const uint8_t* dn_j = dn_base0 + (size_t)j * (size_t)slab_bytes;
        unsigned int loaded = 0U;
        if (lane < 4) {
            loaded = ld_cs_u32((const unsigned int*)(dn_j + q2_off) + lane);
        } else if (lane == 4) {
            loaded = ld_cs_u32((const unsigned int*)(dn_j + ms_off));
        }
        unsigned int u0 = __shfl_sync(0xffffffffU, loaded, 0);
        unsigned int u1 = __shfl_sync(0xffffffffU, loaded, 1);
        unsigned int u2 = __shfl_sync(0xffffffffU, loaded, 2);
        unsigned int u3 = __shfl_sync(0xffffffffU, loaded, 3);
        unsigned int mn_sc = __shfl_sync(0xffffffffU, loaded, 4);
        float mn = bf16_to_f32((bf16_t)(mn_sc & 0xFFFFU));
        float sc = bf16_to_f32((bf16_t)(mn_sc >> 16));
        float w0 = (float)extract_q2_lane(u0, u1, lane) * sc + mn;
        float w1 = (float)extract_q2_lane(u2, u3, lane) * sc + mn;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float cm = __ldg(&coeff_base[(size_t)m * (size_t)d_ffn + j]);
                acc0[m] = fmaf(w0, cm, acc0[m]);
                acc1[m] = fmaf(w1, cm, acc1[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_cnt) {
            s_red[warp][m][lane] = acc0[m];
            s_red[warp][m][32 + lane] = acc1[m];
        }
    }
    __syncthreads();

    for (int m = warp; m < m_cnt; m += Q3_DN_SPLIT_WARPS) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < Q3_DN_SPLIT_WARPS; ++w) {
            s0 += s_red[w][m][lane];
            s1 += s_red[w][m][32 + lane];
        }
        const int pair_id = active_pair_ids[u * MAX_M + m];
        float* dst = partial_f32 + (size_t)pair_id * (size_t)d_model + (g << 6);
        dst[lane] = s0;
        dst[32 + lane] = s1;
    }
}

// =============================================================================
// W4A8-dp4a & W3A8-dp4a Multi-Token Speculative MoE Decode Kernels (`sm_80+`)
//   - Per-group-64 dynamic INT8 activation quantization + exact FP32 group sum `x_sum`
//     (zero quantization error on asymmetric `w_min * sum(x)`!)
//   - Even/Odd nibble-aligned `x_q8_eo` (`2` masks + `2` `dp4a.u32.s32` per 8 `UINT4` weights)
//   - XOR-swizzled `[MAX_M][8][16]` `uint2` static SMEM (`9.25 KB` vs `32 KB` FP32 SMEM,
//     ZERO read/write SMEM bank conflicts, 2x-3x higher SM occupancy!)
// =============================================================================
#define TILE_DP4A_GROUPS 16

extern "C" __global__ void moe_quantize_x_int8_grp64_kernel(
    const bf16_t* __restrict__ x_in,      // [T, d_model]
    uint2* __restrict__ x_q8_eo,          // [T, n_groups_d, 8]
    uint2* __restrict__ x_q8_nat,         // [T, n_groups_d, 8]
    float* __restrict__ x_scale,          // [T, n_groups_d]
    float* __restrict__ x_sum,            // [T, n_groups_d]
    int T,
    int d_model,
    int n_groups_d,
    int write_nat,
    int use_rht64
) {
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_tg = T * n_groups_d;
    if (warp_global >= total_tg) return;

    const int t = warp_global / n_groups_d;
    const int g = warp_global - t * n_groups_d;
    const int lane = threadIdx.x & 31;
    const int col0 = (g << 6) + (lane << 1);
    const bf16_t* row_x = x_in + (size_t)t * (size_t)d_model;
    float v0 = (col0 < d_model) ? bf16_to_f32(__ldg(&row_x[col0])) : 0.0f;
    float v1 = (col0 + 1 < d_model) ? bf16_to_f32(__ldg(&row_x[col0 + 1])) : 0.0f;
    if (use_rht64) {
        rht64_fwd_warp_2elem(v0, v1, lane);
    }

    float s = warp_sum(v0 + v1);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
    }

    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v0 * inv_sc);
    int q1 = __float2int_rn(v1 * inv_sc);
    if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
    if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;

    const unsigned int pair_u16 = ((unsigned int)(q0 & 0xFF)) | (((unsigned int)(q1 & 0xFF)) << 8);
    const int base_l = lane & ~3;
    const unsigned int p0 = __shfl_sync(0xffffffffU, pair_u16, base_l + 0);
    const unsigned int p1 = __shfl_sync(0xffffffffU, pair_u16, base_l + 1);
    const unsigned int p2 = __shfl_sync(0xffffffffU, pair_u16, base_l + 2);
    const unsigned int p3 = __shfl_sync(0xffffffffU, pair_u16, base_l + 3);

    if ((lane & 3) == 0) {
        const size_t out_idx = ((size_t)warp_global << 3) + (size_t)(lane >> 2);
        uint2 eo;
        eo.x = (p0 & 0xFFU) | ((p1 & 0xFFU) << 8) | ((p2 & 0xFFU) << 16) | ((p3 & 0xFFU) << 24);
        eo.y = (p0 >> 8) | ((p1 >> 8) << 8) | ((p2 >> 8) << 16) | ((p3 >> 8) << 24);
        x_q8_eo[out_idx] = eo;
        if (write_nat) {
            uint2 nat;
            nat.x = p0 | (p1 << 16);
            nat.y = p2 | (p3 << 16);
            x_q8_nat[out_idx] = nat;
        }
    }
    if (lane == 0) {
        x_scale[warp_global] = sc;
        x_sum[warp_global] = s;
    }
}

extern "C" __global__ void moe_quantize_inter_int8_grp64_kernel(
    const float* __restrict__ inter_f32,   // [MAX_ACTIVE * MAX_M * d_ffn]
    const int* __restrict__ active_counts, // [MAX_ACTIVE]
    const int* __restrict__ num_unique_ptr,// [1]
    uint2* __restrict__ z_q8_eo,           // [MAX_ACTIVE * MAX_M, n_groups_i, 8]
    float* __restrict__ z_scale,           // [MAX_ACTIVE * MAX_M, n_groups_i]
    float* __restrict__ z_sum,             // [MAX_ACTIVE * MAX_M, n_groups_i]
    int d_ffn,
    int n_groups_i
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;
    const int m_cnt = __ldg(&active_counts[u]);
    const int g = blockIdx.x;
    if (g >= n_groups_i) return;

    const int lane = threadIdx.x & 31;
    const int col0 = (g << 6) + (lane << 1);
    for (int m = (threadIdx.x >> 5); m < m_cnt; m += (blockDim.x >> 5)) {
        const size_t um = (size_t)u * MAX_M + (size_t)m;
        const float* src = inter_f32 + um * (size_t)d_ffn;
        const float v0 = (col0 < d_ffn) ? __ldg(&src[col0]) : 0.0f;
        const float v1 = (col0 + 1 < d_ffn) ? __ldg(&src[col0 + 1]) : 0.0f;

        float s = warp_sum(v0 + v1);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
        }

        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int q0 = __float2int_rn(v0 * inv_sc);
        int q1 = __float2int_rn(v1 * inv_sc);
        if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
        if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;

        const unsigned int pair_u16 = ((unsigned int)(q0 & 0xFF)) | (((unsigned int)(q1 & 0xFF)) << 8);
        const int base_l = lane & ~3;
        const unsigned int p0 = __shfl_sync(0xffffffffU, pair_u16, base_l + 0);
        const unsigned int p1 = __shfl_sync(0xffffffffU, pair_u16, base_l + 1);
        const unsigned int p2 = __shfl_sync(0xffffffffU, pair_u16, base_l + 2);
        const unsigned int p3 = __shfl_sync(0xffffffffU, pair_u16, base_l + 3);

        const size_t zg_idx = um * (size_t)n_groups_i + (size_t)g;
        if ((lane & 3) == 0) {
            uint2 eo;
            eo.x = (p0 & 0xFFU) | ((p1 & 0xFFU) << 8) | ((p2 & 0xFFU) << 16) | ((p3 & 0xFFU) << 24);
            eo.y = (p0 >> 8) | ((p1 >> 8) << 8) | ((p2 >> 8) << 16) | ((p3 >> 8) << 24);
            z_q8_eo[(zg_idx << 3) + (size_t)(lane >> 2)] = eo;
        }
        if (lane == 0) {
            z_scale[zg_idx] = sc;
            z_sum[zg_idx] = s;
        }
    }
}

extern "C" __global__ void moe_uint4_dp4a_gate_up_act_kernel(
    const uint2* __restrict__ x_q8_eo,          // [T, n_groups_d, 8]
    const float* __restrict__ x_scale,          // [T, n_groups_d]
    const float* __restrict__ x_sum,            // [T, n_groups_d]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,     // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ inter_f32,              // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int page_bytes,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int act_kind
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    __shared__ uint2 s_xq8_eo[MAX_M][8][TILE_DP4A_GROUPS];
    __shared__ float s_xsc[MAX_M][TILE_DP4A_GROUPS];
    __shared__ float s_xsum[MAX_M][TILE_DP4A_GROUPS];
    __shared__ int s_tok[MAX_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int is_up = (lane >= 16);
    const int gt = lane & 15;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    const int r_idx = is_up ? (d_ffn + row) : row;

    if (tid < m_cnt) {
        s_tok[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
    }
    __syncthreads();

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* gu_q4 = page_ptr + off_gu_q4;
    const bf16_t* gu_wmin = (const bf16_t*)(page_ptr + off_gu_wmin);
    const bf16_t* gu_scale = (const bf16_t*)(page_ptr + off_gu_scale);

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
            const size_t g_abs = (size_t)s_tok[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xq8_eo[m][p][g_loc ^ ((p << 1) & 15)] = __ldg(&x_q8_eo[(g_abs << 3) + (size_t)p]);
        }
        const int total_mg = m_cnt * g_cnt;
        for (int idx = tid; idx < total_mg; idx += blockDim.x) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const size_t g_abs = (size_t)s_tok[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            s_xsc[m][g_loc] = __ldg(&x_scale[g_abs]);
            s_xsum[m][g_loc] = __ldg(&x_sum[g_abs]);
        }
        __syncthreads();

        if (row < d_ffn && gt < g_cnt) {
            const int g = base_g + gt;
            const size_t rg = (size_t)r_idx * (size_t)n_groups_d + (size_t)g;
            const float sc_w = bf16_to_f32(ld_cs_bf16(&gu_scale[rg]));
            const float mn_w = bf16_to_f32(ld_cs_bf16(&gu_wmin[rg]));
            const uint4* wq4 = (const uint4*)(gu_q4 + (size_t)r_idx * (size_t)d_pad_half + (size_t)g * 32);

            int idot[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) idot[m] = 0;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = ld_cs_u4(&wq4[h]);
                uint2 w_eo[4];
                w_eo[0].x = v.x & 0x0F0F0F0FU; w_eo[0].y = (v.x >> 4) & 0x0F0F0F0FU;
                w_eo[1].x = v.y & 0x0F0F0F0FU; w_eo[1].y = (v.y >> 4) & 0x0F0F0F0FU;
                w_eo[2].x = v.z & 0x0F0F0F0FU; w_eo[2].y = (v.z >> 4) & 0x0F0F0F0FU;
                w_eo[3].x = v.w & 0x0F0F0F0FU; w_eo[3].y = (v.w >> 4) & 0x0F0F0F0FU;

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int p = (h << 2) + sub;
                            const uint2 xv = s_xq8_eo[m][p][gt ^ ((p << 1) & 15)];
                            idot[m] = dp4a_u8_s8(w_eo[sub].x, xv.x, idot[m]);
                            idot[m] = dp4a_u8_s8(w_eo[sub].y, xv.y, idot[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    acc[m] += (float)idot[m] * (sc_w * s_xsc[m][gt]) + mn_w * s_xsum[m][gt];
                }
            }
        }
        __syncthreads();
    }

    if (row < d_ffn) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float hs = half_warp_sum16_explicit(acc[m]);
                const float gv = __shfl_sync(0xffffffffU, hs, 0);
                const float uv = __shfl_sync(0xffffffffU, hs, 16);
                if (lane == 0) {
                    inter_f32[((size_t)u * MAX_M + (size_t)m) * (size_t)d_ffn + (size_t)row] = apply_moe_act(gv, act_kind) * uv;
                }
            }
        }
    }
}

extern "C" __global__ void moe_uint4_dp4a_down_accum_kernel(
    const uint2* __restrict__ z_q8_eo,          // [MAX_ACTIVE * MAX_M, n_groups_i, 8]
    const float* __restrict__ z_scale,          // [MAX_ACTIVE * MAX_M, n_groups_i]
    const float* __restrict__ z_sum,            // [MAX_ACTIVE * MAX_M, n_groups_i]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,    // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights,   // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int d_model,
    int i_pad_half,
    int n_groups_i,
    int page_bytes,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    __shared__ uint2 s_zq8_eo[MAX_M][8][TILE_DP4A_GROUPS];
    __shared__ float s_zsc[MAX_M][TILE_DP4A_GROUPS];
    __shared__ float s_zsum[MAX_M][TILE_DP4A_GROUPS];
    __shared__ int s_pair[MAX_M];
    __shared__ float s_w[MAX_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_row = (lane >= 16) ? 1 : 0;
    const int gt = lane & 15;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp_id) * 2;
    const int row = row0 + sub_row;

    if (tid < m_cnt) {
        s_pair[tid] = __ldg(&active_pair_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    __syncthreads();

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* dn_q4 = page_ptr + off_dn_q4;
    const bf16_t* dn_wmin = (const bf16_t*)(page_ptr + off_dn_wmin);
    const bf16_t* dn_scale = (const bf16_t*)(page_ptr + off_dn_scale);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int base_g = 0; base_g < n_groups_i; base_g += TILE_DP4A_GROUPS) {
        const int g_cnt = (base_g + TILE_DP4A_GROUPS <= n_groups_i) ? TILE_DP4A_GROUPS : (n_groups_i - base_g);
        const int g8 = g_cnt << 3;
        const int total_u2 = m_cnt * g8;
        for (int idx = tid; idx < total_u2; idx += blockDim.x) {
            const int m = idx / g8;
            const int rem = idx - m * g8;
            const int g_loc = rem >> 3;
            const int p = rem & 7;
            const size_t g_abs = ((size_t)u * MAX_M + (size_t)m) * (size_t)n_groups_i + (size_t)(base_g + g_loc);
            s_zq8_eo[m][p][g_loc ^ ((p << 1) & 15)] = __ldg(&z_q8_eo[(g_abs << 3) + (size_t)p]);
        }
        const int total_mg = m_cnt * g_cnt;
        for (int idx = tid; idx < total_mg; idx += blockDim.x) {
            const int m = idx / g_cnt;
            const int g_loc = idx - m * g_cnt;
            const size_t g_abs = ((size_t)u * MAX_M + (size_t)m) * (size_t)n_groups_i + (size_t)(base_g + g_loc);
            s_zsc[m][g_loc] = __ldg(&z_scale[g_abs]);
            s_zsum[m][g_loc] = __ldg(&z_sum[g_abs]);
        }
        __syncthreads();

        if (row < d_model && gt < g_cnt) {
            const int g = base_g + gt;
            const size_t rg = (size_t)row * (size_t)n_groups_i + (size_t)g;
            const float sc_w = bf16_to_f32(ld_cs_bf16(&dn_scale[rg]));
            const float mn_w = bf16_to_f32(ld_cs_bf16(&dn_wmin[rg]));
            const uint4* wq4 = (const uint4*)(dn_q4 + (size_t)row * (size_t)i_pad_half + (size_t)g * 32);

            int idot[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) idot[m] = 0;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = ld_cs_u4(&wq4[h]);
                uint2 w_eo[4];
                w_eo[0].x = v.x & 0x0F0F0F0FU; w_eo[0].y = (v.x >> 4) & 0x0F0F0F0FU;
                w_eo[1].x = v.y & 0x0F0F0F0FU; w_eo[1].y = (v.y >> 4) & 0x0F0F0F0FU;
                w_eo[2].x = v.z & 0x0F0F0F0FU; w_eo[2].y = (v.z >> 4) & 0x0F0F0F0FU;
                w_eo[3].x = v.w & 0x0F0F0F0FU; w_eo[3].y = (v.w >> 4) & 0x0F0F0F0FU;

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_cnt) {
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int p = (h << 2) + sub;
                            const uint2 zv = s_zq8_eo[m][p][gt ^ ((p << 1) & 15)];
                            idot[m] = dp4a_u8_s8(w_eo[sub].x, zv.x, idot[m]);
                            idot[m] = dp4a_u8_s8(w_eo[sub].y, zv.y, idot[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    acc[m] += (float)idot[m] * (sc_w * s_zsc[m][gt]) + mn_w * s_zsum[m][gt];
                }
            }
        }
        __syncthreads();
    }

    if (row0 < d_model) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) {
                const float hs = half_warp_sum16_explicit(acc[m]);
                if (gt == 0 && row < d_model) {
                    partial_f32[(size_t)s_pair[m] * (size_t)d_model + (size_t)row] = hs * s_w[m];
                }
            }
        }
    }
}

extern "C" __global__ void moe_q3_l1_dp4a_gate_up_act_kernel(
    const uint2* __restrict__ x_q8_nat,       // [T, n_groups_d, 8]
    const float* __restrict__ x_scale,        // [T, n_groups_d]
    const float* __restrict__ x_sum,          // [T, n_groups_d]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights, // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_gate,
    int off_slabs,
    int act_kind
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int is_up = (lane >= 16);
    const int gt = lane & 15;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;

    if (tid < m_cnt) {
        s_toks[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    __syncthreads();

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* w_ptr = (row < d_ffn)
        ? (is_up
            ? (page + off_slabs + (size_t)row * (size_t)slab_bytes)
            : (page + off_gate + (size_t)row * (size_t)row_bytes))
        : nullptr;
    const uint2* w_q3 = (const uint2*)w_ptr;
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
            const uint2* wq = w_q3 + g * 3;
            const uint2 v0 = ld_cs_u2(&wq[0]);
            const uint2 v1 = ld_cs_u2(&wq[1]);
            const uint2 v2 = ld_cs_u2(&wq[2]);
            const unsigned int words[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};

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
                const float hs = half_warp_sum16_explicit(acc[m]);
                const float gv = __shfl_sync(0xffffffffU, hs, 0);
                const float uv = __shfl_sync(0xffffffffU, hs, 16);
                if (lane == 0) {
                    inter_f32[(size_t)(u * MAX_M + m) * (size_t)d_ffn + row] = apply_moe_act(gv, act_kind) * uv * s_w[m];
                }
            }
        }
    }
}

extern "C" __global__ void moe_q2_l1_dp4a_gate_up_act_kernel(
    const uint2* __restrict__ x_q8_nat,       // [T, n_groups_d, 8]
    const float* __restrict__ x_scale,        // [T, n_groups_d]
    const float* __restrict__ x_sum,          // [T, n_groups_d]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights, // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_gate,
    int off_slabs,
    int act_kind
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int is_up = (lane >= 16);
    const int gt = lane & 15;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;

    if (tid < m_cnt) {
        s_toks[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
        s_w[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    __syncthreads();

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* w_ptr = (row < d_ffn)
        ? (is_up
            ? (page + off_slabs + (size_t)row * (size_t)slab_bytes)
            : (page + off_gate + (size_t)row * (size_t)row_bytes))
        : nullptr;
    const uint4* w_q2 = (const uint4*)w_ptr;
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
            const uint4 v = ld_cs_u4(&w_q2[g]);
            const unsigned int words[4] = {v.x, v.y, v.z, v.w};

            int idot[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) idot[m] = 0;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint2 qw_vec[4];
                unpack_q2_half32_to_u8x4(words[h * 2 + 0], words[h * 2 + 1], qw_vec);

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
                const float hs = half_warp_sum16_explicit(acc[m]);
                const float gv = __shfl_sync(0xffffffffU, hs, 0);
                const float uv = __shfl_sync(0xffffffffU, hs, 16);
                if (lane == 0) {
                    inter_f32[(size_t)(u * MAX_M + m) * (size_t)d_ffn + row] = apply_moe_act(gv, act_kind) * uv * s_w[m];
                }
            }
        }
    }
}

// =============================================================================
// Direct WINA (`UINT3` / `UINT4`) -> `BF16` Dequantization for Tensor-Core `torch.bmm` Prefill!
// Unpacks `gate+up` -> `[num_pages, 2 * d_ffn, d_model]` and `down` -> `[num_pages, d_ffn, d_model]`
// in 1 single zero-SMEM, zero-transpose, zero-min/max kernel (~85 us for 16 experts on RTX 4090).
// =============================================================================
extern "C" __global__ void moe_dequant_wina_to_bf16_kernel(
    const uint8_t* __restrict__ src_wina_pages, // [total_slots, wina_page_bytes]
    const int* __restrict__ src_slot_indices,   // optional [num_pages] slot map or nullptr
    bf16_t* __restrict__ dst_gu_bf16,           // [num_pages, 2 * d_ffn, d_model]
    bf16_t* __restrict__ dst_dn_bf16,           // [num_pages, d_ffn, d_model]
    int num_pages,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int wina_bits,
    int wina_row_bytes,
    int wina_slab_bytes,
    int wina_page_bytes,
    int wina_off_gate,
    int wina_off_slabs,
    int use_rht64
) {
    const int b = blockIdx.y;
    if (b >= num_pages) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_rg = (3 * d_ffn) * n_groups_d;
    if (idx >= total_rg) return;

    const int r = idx / n_groups_d;
    const int gd = idx - r * n_groups_d;

    const int src_slot = (src_slot_indices != nullptr) ? __ldg(&src_slot_indices[b]) : b;
    const uint8_t* w_page = src_wina_pages + (size_t)src_slot * (size_t)wina_page_bytes;
    const uint8_t* w_row;
    bf16_t* dst_row;
    if (r < d_ffn) {
        w_row = w_page + wina_off_gate + (size_t)r * (size_t)wina_row_bytes;
        dst_row = dst_gu_bf16 + ((size_t)b * (size_t)(2 * d_ffn) + (size_t)r) * (size_t)d_model + (size_t)gd * 64;
    } else if (r < 2 * d_ffn) {
        const int j = r - d_ffn;
        w_row = w_page + wina_off_slabs + (size_t)j * (size_t)wina_slab_bytes;
        dst_row = dst_gu_bf16 + ((size_t)b * (size_t)(2 * d_ffn) + (size_t)r) * (size_t)d_model + (size_t)gd * 64;
    } else {
        const int j = r - 2 * d_ffn;
        w_row = w_page + wina_off_slabs + (size_t)j * (size_t)wina_slab_bytes + wina_row_bytes;
        dst_row = dst_dn_bf16 + ((size_t)b * (size_t)d_ffn + (size_t)j) * (size_t)d_model + (size_t)gd * 64;
    }

    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row); // 8 x uint4 = 64 bf16s
    if (wina_bits == 4) {
        const unsigned int ms = __ldg(&((const unsigned int*)(w_row + n_groups_d * 32))[gd]);
        const float mn = bf16_to_f32((bf16_t)(ms & 0xFFFFU));
        const float sc = bf16_to_f32((bf16_t)(ms >> 16));
        const uint4* src_q4 = ((const uint4*)w_row) + gd * 2;
        uint4 v0 = __ldg(&src_q4[0]);
        uint4 v1 = __ldg(&src_q4[1]);
        unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            unsigned int w = words[wi];
            bf16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                out8[k] = f32_to_bf16((float)((w >> (k << 2)) & 0x0FU) * sc + mn);
            }
            dst_vec[wi] = *reinterpret_cast<const uint4*>(out8);
        }
    } else {
        float vals[64];
        if (wina_bits == 2) {
            const unsigned int ms = __ldg(&((const unsigned int*)(w_row + n_groups_d * 16))[gd]);
            const float mn = bf16_to_f32((bf16_t)(ms & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(ms >> 16));
            const uint4 v = __ldg(&((const uint4*)w_row)[gd]);
            unsigned int w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int u = w[wi];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    vals[wi * 16 + i] = (float)((u >> (i << 1)) & 3U) * sc + mn;
                }
            }
        } else {
            const unsigned int ms = __ldg(&((const unsigned int*)(w_row + n_groups_d * 24))[gd]);
            const float mn = bf16_to_f32((bf16_t)(ms & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(ms >> 16));
            const uint2* src_q3 = ((const uint2*)w_row) + gd * 3;
            uint2 v0 = __ldg(&src_q3[0]);
            uint2 v1 = __ldg(&src_q3[1]);
            uint2 v2 = __ldg(&src_q3[2]);
            unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned int u0 = w[h * 3 + 0];
                unsigned int u1 = w[h * 3 + 1];
                unsigned int u2 = w[h * 3 + 2];
                unsigned int q[32];
                #pragma unroll
                for (int i = 0; i < 10; ++i) q[i] = (u0 >> (i * 3)) & 7U;
                q[10] = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
                #pragma unroll
                for (int i = 0; i < 10; ++i) q[11 + i] = (u1 >> (1 + i * 3)) & 7U;
                q[21] = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
                #pragma unroll
                for (int i = 0; i < 10; ++i) q[22 + i] = (u2 >> (2 + i * 3)) & 7U;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    vals[h * 32 + i] = (float)q[i] * sc + mn;
                }
            }
        }
        if (use_rht64) {
            for (int st = 1; st <= 32; st <<= 1) {
                for (int base = 0; base < 64; base += (st << 1)) {
                    for (int j = 0; j < st; ++j) {
                        const float a = vals[base + j];
                        const float b_v = vals[base + j + st];
                        vals[base + j] = a + b_v;
                        vals[base + j + st] = a - b_v;
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                vals[k] *= 0.125f * rht64_sign(k);
            }
        }
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            bf16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                out8[k] = f32_to_bf16(vals[(blk << 3) + k]);
            }
            dst_vec[blk] = *reinterpret_cast<const uint4*>(out8);
        }
    }
}

extern "C" __global__ void moe_tc_act_mul_bf16_kernel(
    const bf16_t* __restrict__ gu_out, // [B_e, M, 2 * d_ffn]
    const float* __restrict__ weights, // [B_e, M]
    bf16_t* __restrict__ act_out,      // [B_e, M, d_ffn]
    int total_bm,
    int d_ffn,
    int act_kind
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = total_bm * d_ffn;
    if (idx >= total) return;
    const int bm = idx / d_ffn;
    const int j = idx - bm * d_ffn;
    const float w = __ldg(&weights[bm]);
    if (w == 0.0f) {
        act_out[idx] = (bf16_t)0;
        return;
    }
    const bf16_t* row = gu_out + (size_t)bm * (size_t)(2 * d_ffn);
    const float g = bf16_to_f32(__ldg(&row[j]));
    const float u = bf16_to_f32(__ldg(&row[d_ffn + j]));
    act_out[idx] = f32_to_bf16(apply_moe_act(g, act_kind) * u * w);
}

// =============================================================================
// High-Bandwidth GPU WINA -> Contiguous UINT4 Page Unpack Kernels for Prefill
// Converts 32 staged `UINT3-WINA` / `UINT4-WINA` L2 pages into `ContiguousExpertPageLayout`
// in ~90 us on GPU so `_run_packed_wave_list` runs register-accumulated 8-token CTAs
// with ZERO global `atomicAdd` contention!
// =============================================================================
extern "C" __global__ void moe_unpack_wina_gu_kernel(
    const uint8_t* __restrict__ src_wina_pages, // [total_slots, wina_page_bytes]
    uint8_t* __restrict__ dst_u4_pages,         // [num_pages, u4_page_bytes]
    const int* __restrict__ src_slot_indices,   // optional [num_pages] slot map or nullptr
    int num_pages,
    int d_ffn,
    int n_groups_d,
    int d_pad_half,
    int wina_bits,
    int wina_row_bytes,
    int wina_slab_bytes,
    int wina_page_bytes,
    int wina_off_gate,
    int wina_off_slabs,
    int u4_page_bytes,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale
) {
    const int b = blockIdx.y;
    if (b >= num_pages) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_rg = (2 * d_ffn) * n_groups_d;
    if (idx >= total_rg) return;

    const int r = idx / n_groups_d;
    const int gd = idx - r * n_groups_d;

    const int src_slot = (src_slot_indices != nullptr) ? __ldg(&src_slot_indices[b]) : b;
    const uint8_t* w_page = src_wina_pages + (size_t)src_slot * (size_t)wina_page_bytes;
    const uint8_t* w_row = (r < d_ffn)
        ? (w_page + wina_off_gate + (size_t)r * (size_t)wina_row_bytes)
        : (w_page + wina_off_slabs + (size_t)(r - d_ffn) * (size_t)wina_slab_bytes);

    uint8_t* d_page = dst_u4_pages + (size_t)b * (size_t)u4_page_bytes;
    uint4* dst_q4 = (uint4*)(d_page + off_gu_q4 + (size_t)r * (size_t)d_pad_half + (size_t)gd * 32);
    bf16_t* dst_mn = ((bf16_t*)(d_page + off_gu_wmin)) + (size_t)r * (size_t)n_groups_d + gd;
    bf16_t* dst_sc = ((bf16_t*)(d_page + off_gu_scale)) + (size_t)r * (size_t)n_groups_d + gd;

    if (wina_bits == 4) {
        const uint4* src_q4 = ((const uint4*)w_row) + gd * 2;
        dst_q4[0] = __ldg(&src_q4[0]);
        dst_q4[1] = __ldg(&src_q4[1]);
        const unsigned int ms = __ldg(&((const unsigned int*)(w_row + n_groups_d * 32))[gd]);
        *dst_mn = (bf16_t)(ms & 0xFFFFU);
        *dst_sc = (bf16_t)(ms >> 16);
    } else {
        const uint2* src_q3 = ((const uint2*)w_row) + gd * 3;
        uint2 v0 = __ldg(&src_q3[0]);
        uint2 v1 = __ldg(&src_q3[1]);
        uint2 v2 = __ldg(&src_q3[2]);
        unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned int u0 = w[h * 3 + 0];
            unsigned int u1 = w[h * 3 + 1];
            unsigned int u2 = w[h * 3 + 2];
            unsigned int q[32];
            #pragma unroll
            for (int i = 0; i < 10; ++i) q[i] = (u0 >> (i * 3)) & 7U;
            q[10] = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
            #pragma unroll
            for (int i = 0; i < 10; ++i) q[11 + i] = (u1 >> (1 + i * 3)) & 7U;
            q[21] = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
            #pragma unroll
            for (int i = 0; i < 10; ++i) q[22 + i] = (u2 >> (2 + i * 3)) & 7U;

            unsigned int out_w[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int base = m << 3;
                out_w[m] = q[base + 0]
                         | (q[base + 1] << 4)
                         | (q[base + 2] << 8)
                         | (q[base + 3] << 12)
                         | (q[base + 4] << 16)
                         | (q[base + 5] << 20)
                         | (q[base + 6] << 24)
                         | (q[base + 7] << 28);
            }
            uint4 pkt = {out_w[0], out_w[1], out_w[2], out_w[3]};
            dst_q4[h] = pkt;
        }
        const unsigned int ms = __ldg(&((const unsigned int*)(w_row + n_groups_d * 24))[gd]);
        *dst_mn = (bf16_t)(ms & 0xFFFFU);
        *dst_sc = (bf16_t)(ms >> 16);
    }
}

extern "C" __global__ void moe_unpack_wina_dn_kernel(
    const uint8_t* __restrict__ src_wina_pages, // [total_slots, wina_page_bytes]
    uint8_t* __restrict__ dst_u4_pages,         // [num_pages, u4_page_bytes]
    const int* __restrict__ src_slot_indices,   // optional [num_pages] slot map or nullptr
    int num_pages,
    int d_model,
    int d_ffn,
    int n_groups_d,
    int n_groups_i,
    int i_pad_half,
    int wina_bits,
    int wina_row_bytes,
    int wina_slab_bytes,
    int wina_page_bytes,
    int wina_off_slabs,
    int u4_page_bytes,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale
) {
    __shared__ float s_tile[64][65];
    const int b = blockIdx.y;
    if (b >= num_pages) return;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_groups_d * n_groups_i) return;

    const int gd = tile_idx / n_groups_i;
    const int gi = tile_idx - gd * n_groups_i;
    const int t = threadIdx.x; // 0..63

    const int src_slot = (src_slot_indices != nullptr) ? __ldg(&src_slot_indices[b]) : b;
    const uint8_t* w_page = src_wina_pages + (size_t)src_slot * (size_t)wina_page_bytes;
    const int j = gi * 64 + t;
    if (j < d_ffn) {
        const uint8_t* dn_row = w_page + wina_off_slabs + (size_t)j * (size_t)wina_slab_bytes + wina_row_bytes;
        if (wina_bits == 4) {
            const unsigned int ms = __ldg(&((const unsigned int*)(dn_row + n_groups_d * 32))[gd]);
            const float mn = bf16_to_f32((bf16_t)(ms & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(ms >> 16));
            const uint4* q4 = ((const uint4*)dn_row) + gd * 2;
            uint4 v0 = __ldg(&q4[0]);
            uint4 v1 = __ldg(&q4[1]);
            unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                unsigned int w = words[wi];
                const int base_d = wi << 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_tile[base_d + k][t] = (float)((w >> (k << 2)) & 0x0FU) * sc + mn;
                }
            }
        } else {
            const unsigned int ms = __ldg(&((const unsigned int*)(dn_row + n_groups_d * 24))[gd]);
            const float mn = bf16_to_f32((bf16_t)(ms & 0xFFFFU));
            const float sc = bf16_to_f32((bf16_t)(ms >> 16));
            const uint2* q3 = ((const uint2*)dn_row) + gd * 3;
            uint2 v0 = __ldg(&q3[0]);
            uint2 v1 = __ldg(&q3[1]);
            uint2 v2 = __ldg(&q3[2]);
            unsigned int w[6] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned int u0 = w[h * 3 + 0];
                unsigned int u1 = w[h * 3 + 1];
                unsigned int u2 = w[h * 3 + 2];
                const int bh = h << 5;
                #pragma unroll
                for (int i = 0; i < 10; ++i) {
                    s_tile[bh + i][t] = (float)((u0 >> (i * 3)) & 7U) * sc + mn;
                }
                {
                    unsigned int q10 = ((u0 >> 30) & 3U) | ((u1 & 1U) << 2);
                    s_tile[bh + 10][t] = (float)q10 * sc + mn;
                }
                #pragma unroll
                for (int i = 0; i < 10; ++i) {
                    s_tile[bh + 11 + i][t] = (float)((u1 >> (1 + i * 3)) & 7U) * sc + mn;
                }
                {
                    unsigned int q21 = ((u1 >> 31) & 1U) | ((u2 & 3U) << 1);
                    s_tile[bh + 21][t] = (float)q21 * sc + mn;
                }
                #pragma unroll
                for (int i = 0; i < 10; ++i) {
                    s_tile[bh + 22 + i][t] = (float)((u2 >> (2 + i * 3)) & 7U) * sc + mn;
                }
            }
        }
    } else {
        #pragma unroll
        for (int d_loc = 0; d_loc < 64; ++d_loc) {
            s_tile[d_loc][t] = 0.0f;
        }
    }
    __syncthreads();

    const int d = gd * 64 + t;
    if (d < d_model) {
        const int rem = d_ffn - gi * 64;
        const int valid_k = (rem >= 64) ? 64 : ((rem > 0) ? rem : 0);
        float wmin = (valid_k > 0) ? s_tile[t][0] : 0.0f;
        float wmax = wmin;
        for (int k = 1; k < valid_k; ++k) {
            float v = s_tile[t][k];
            if (v < wmin) wmin = v;
            if (v > wmax) wmax = v;
        }
        const bf16_t mn_bf = f32_to_bf16(wmin);
        const bf16_t sc_bf = f32_to_bf16(fmaxf((wmax - wmin) * (1.0f / 15.0f), 1e-8f));
        const float mn_f = bf16_to_f32(mn_bf);
        const float inv_sc = 1.0f / fmaxf(bf16_to_f32(sc_bf), 1e-8f);

        unsigned int out_w[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int bk = m << 3;
            unsigned int word = 0U;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int kk = bk + sub;
                unsigned int q = 0U;
                if (kk < valid_k) {
                    int qi = __float2int_rn((s_tile[t][kk] - mn_f) * inv_sc);
                    if (qi < 0) qi = 0;
                    else if (qi > 15) qi = 15;
                    q = (unsigned int)qi;
                }
                word |= (q << (sub << 2));
            }
            out_w[m] = word;
        }
        uint8_t* d_page = dst_u4_pages + (size_t)b * (size_t)u4_page_bytes;
        uint4* dst_dn_q4 = (uint4*)(d_page + off_dn_q4 + (size_t)d * (size_t)i_pad_half + (size_t)gi * 32);
        uint4 pkt0 = {out_w[0], out_w[1], out_w[2], out_w[3]};
        uint4 pkt1 = {out_w[4], out_w[5], out_w[6], out_w[7]};
        dst_dn_q4[0] = pkt0;
        dst_dn_q4[1] = pkt1;
        ((bf16_t*)(d_page + off_dn_wmin))[(size_t)d * (size_t)n_groups_i + gi] = mn_bf;
        ((bf16_t*)(d_page + off_dn_scale))[(size_t)d * (size_t)n_groups_i + gi] = sc_bf;
    }
}

// =============================================================================
// Fused Zero-Sync GPU Repack: `ContiguousExpertPageLayout` (INT4, gs=64)
//   -> `WINAExpertPageLayout(bits=3)` (`~8 us` on RTX 4090, 0 Python ops!)
// =============================================================================
__device__ __forceinline__ void pack_q3_half32(
    const unsigned char* __restrict__ q32,
    unsigned int* __restrict__ out3
) {
    unsigned int u0 = 0U, u1 = 0U, u2 = 0U;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        u0 |= ((unsigned int)q32[i]) << (i * 3);
        u1 |= ((unsigned int)q32[11 + i]) << (1 + i * 3);
        u2 |= ((unsigned int)q32[22 + i]) << (2 + i * 3);
    }
    u0 |= ((unsigned int)(q32[10] & 3U)) << 30;
    u1 |= ((unsigned int)(q32[10] >> 2)) | (((unsigned int)(q32[21] & 1U)) << 31);
    u2 |= ((unsigned int)(q32[21] >> 1));
    out3[0] = u0;
    out3[1] = u1;
    out3[2] = u2;
}

extern "C" __global__ void moe_repack_u4_gu_to_wina_q3_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_wina_page,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int off_gate,
    int off_slabs,
    int row_bytes,
    int slab_bytes,
    int use_rht64
) {
    // Grid: (n_groups_d, 2 * d_ffn), Block: 64 threads (1 weight per thread)
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (g >= n_groups_d || r >= 2 * d_ffn) return;

    const bf16_t mn4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_gu_wmin))[(size_t)r * (size_t)n_groups_d + g]);
    const bf16_t sc4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_gu_scale))[(size_t)r * (size_t)n_groups_d + g]);
    const float mn4 = bf16_to_f32(mn4_bf);
    const float sc4 = bf16_to_f32(sc4_bf);

    const uint8_t packed = __ldg(&src_u4_page[off_gu_q4 + (size_t)r * (size_t)d_pad_half + (size_t)g * 32 + (tid >> 1)]);
    const unsigned int nib = (tid & 1) ? ((packed >> 4) & 0x0FU) : (packed & 0x0FU);
    float val = (float)nib * sc4 + mn4;

    __shared__ float s_w[64];
    __shared__ unsigned char s_q[64];
    if (use_rht64) {
        val = rht64_fwd_smem64(val, tid, s_w);
    }
    s_w[tid] = val;
    __syncthreads();

    float wmin = s_w[0], wmax = s_w[0];
    if (tid == 0) {
        #pragma unroll
        for (int k = 1; k < 64; ++k) {
            float v = s_w[k];
            if (v < wmin) wmin = v;
            if (v > wmax) wmax = v;
        }
        s_w[0] = wmin;
        s_w[1] = wmax;
    }
    __syncthreads();
    wmin = s_w[0];
    wmax = s_w[1];

    const bf16_t mn3_bf = f32_to_bf16(wmin);
    const float sc3_raw = fmaxf((wmax - wmin) / 7.0f, 1e-8f);
    const bf16_t sc3_bf = f32_to_bf16(sc3_raw);
    const float mn3 = bf16_to_f32(mn3_bf);
    const float inv_sc3 = 1.0f / fmaxf(bf16_to_f32(sc3_bf), 1e-8f);

    int qi = __float2int_rn((val - mn3) * inv_sc3);
    if (qi < 0) qi = 0;
    else if (qi > 7) qi = 7;
    s_q[tid] = (unsigned char)qi;
    __syncthreads();

    uint8_t* dst_row = (r < d_ffn)
        ? (dst_wina_page + off_gate + (size_t)r * (size_t)row_bytes)
        : (dst_wina_page + off_slabs + (size_t)(r - d_ffn) * (size_t)slab_bytes);

    if (tid < 2) {
        unsigned int out3[3];
        pack_q3_half32(s_q + tid * 32, out3);
        unsigned int* dst_u32 = (unsigned int*)(dst_row + (size_t)g * 24 + (size_t)tid * 12);
        dst_u32[0] = out3[0];
        dst_u32[1] = out3[1];
        dst_u32[2] = out3[2];
    }
    if (tid == 0) {
        unsigned int ms = ((unsigned int)mn3_bf) | (((unsigned int)sc3_bf) << 16);
        ((unsigned int*)(dst_row + (size_t)n_groups_d * 24))[g] = ms;
    }
}

extern "C" __global__ void moe_repack_u4_dn_to_wina_q3_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_wina_page,
    int d_model,
    int d_ffn,
    int i_pad_half,
    int n_groups_i,
    int n_groups_d,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale,
    int off_wina_norm,
    int off_slabs,
    int row_bytes,
    int slab_bytes,
    int use_rht64
) {
    // Grid: (d_ffn,), Block: 64 threads -> column j of down_proj becomes row j of down_col!
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= d_ffn) return;

    const int gi = j >> 6;
    const int j_byte = j >> 1;
    const int j_hi = j & 1;

    uint8_t* dst_dn_row = dst_wina_page + off_slabs + (size_t)j * (size_t)slab_bytes + row_bytes;
    __shared__ float s_w[64];
    __shared__ unsigned char s_q[64];
    float local_norm_sq = 0.0f;

    for (int g = 0; g < n_groups_d; ++g) {
        const int d = g * 64 + tid;
        float val = 0.0f;
        if (d < d_model) {
            const bf16_t mn4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_dn_wmin))[(size_t)d * (size_t)n_groups_i + gi]);
            const bf16_t sc4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_dn_scale))[(size_t)d * (size_t)n_groups_i + gi]);
            const uint8_t packed = __ldg(&src_u4_page[off_dn_q4 + (size_t)d * (size_t)i_pad_half + j_byte]);
            const unsigned int nib = j_hi ? ((packed >> 4) & 0x0FU) : (packed & 0x0FU);
            val = (float)nib * bf16_to_f32(sc4_bf) + bf16_to_f32(mn4_bf);
        }
        local_norm_sq += val * val;
        if (use_rht64) {
            val = rht64_fwd_smem64(val, tid, s_w);
        }
        s_w[tid] = val;
        __syncthreads();

        float wmin = s_w[0], wmax = s_w[0];
        if (tid == 0) {
            #pragma unroll
            for (int k = 1; k < 64; ++k) {
                float v = s_w[k];
                if (v < wmin) wmin = v;
                if (v > wmax) wmax = v;
            }
            s_w[0] = wmin;
            s_w[1] = wmax;
        }
        __syncthreads();
        wmin = s_w[0];
        wmax = s_w[1];

        const bf16_t mn3_bf = f32_to_bf16(wmin);
        const float sc3_raw = fmaxf((wmax - wmin) / 7.0f, 1e-8f);
        const bf16_t sc3_bf = f32_to_bf16(sc3_raw);
        const float mn3 = bf16_to_f32(mn3_bf);
        const float inv_sc3 = 1.0f / fmaxf(bf16_to_f32(sc3_bf), 1e-8f);

        int qi = __float2int_rn((val - mn3) * inv_sc3);
        if (qi < 0) qi = 0;
        else if (qi > 7) qi = 7;
        s_q[tid] = (unsigned char)qi;
        __syncthreads();

        if (tid < 2) {
            unsigned int out3[3];
            pack_q3_half32(s_q + tid * 32, out3);
            unsigned int* dst_u32 = (unsigned int*)(dst_dn_row + (size_t)g * 24 + (size_t)tid * 12);
            dst_u32[0] = out3[0];
            dst_u32[1] = out3[1];
            dst_u32[2] = out3[2];
        }
        if (tid == 0) {
            unsigned int ms = ((unsigned int)mn3_bf) | (((unsigned int)sc3_bf) << 16);
            ((unsigned int*)(dst_dn_row + (size_t)n_groups_d * 24))[g] = ms;
        }
        __syncthreads();
    }

    s_w[tid] = local_norm_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 64; ++k) tot += s_w[k];
        ((bf16_t*)(dst_wina_page + off_wina_norm))[j] = f32_to_bf16(sqrtf(tot));
    }
}

extern "C" __global__ void moe_repack_u4_gu_to_wina_q2_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_wina_page,
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int off_gate,
    int off_slabs,
    int row_bytes,
    int slab_bytes,
    int use_rht64
) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (g >= n_groups_d || r >= 2 * d_ffn) return;

    const bf16_t mn4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_gu_wmin))[(size_t)r * (size_t)n_groups_d + g]);
    const bf16_t sc4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_gu_scale))[(size_t)r * (size_t)n_groups_d + g]);
    const float mn4 = bf16_to_f32(mn4_bf);
    const float sc4 = bf16_to_f32(sc4_bf);

    const uint8_t packed = __ldg(&src_u4_page[off_gu_q4 + (size_t)r * (size_t)d_pad_half + (size_t)g * 32 + (tid >> 1)]);
    const unsigned int nib = (tid & 1) ? ((packed >> 4) & 0x0FU) : (packed & 0x0FU);
    float val = (float)nib * sc4 + mn4;

    __shared__ float s_w[64];
    __shared__ unsigned char s_q[64];
    if (use_rht64) {
        val = rht64_fwd_smem64(val, tid, s_w);
    }
    s_w[tid] = val;
    __syncthreads();

    float wmin = s_w[0], wmax = s_w[0];
    if (tid == 0) {
        #pragma unroll
        for (int k = 1; k < 64; ++k) {
            float v = s_w[k];
            if (v < wmin) wmin = v;
            if (v > wmax) wmax = v;
        }
        s_w[0] = wmin;
        s_w[1] = wmax;
    }
    __syncthreads();
    wmin = s_w[0];
    wmax = s_w[1];

    const bf16_t mn2_bf = f32_to_bf16(wmin);
    const float sc2_raw = fmaxf((wmax - wmin) / 3.0f, 1e-8f);
    const bf16_t sc2_bf = f32_to_bf16(sc2_raw);
    const float mn2 = bf16_to_f32(mn2_bf);
    const float inv_sc2 = 1.0f / fmaxf(bf16_to_f32(sc2_bf), 1e-8f);

    int qi = __float2int_rn((val - mn2) * inv_sc2);
    if (qi < 0) qi = 0;
    else if (qi > 3) qi = 3;
    s_q[tid] = (unsigned char)qi;
    __syncthreads();

    uint8_t* dst_row = (r < d_ffn)
        ? (dst_wina_page + off_gate + (size_t)r * (size_t)row_bytes)
        : (dst_wina_page + off_slabs + (size_t)(r - d_ffn) * (size_t)slab_bytes);

    if (tid < 2) {
        unsigned int out2[2];
        pack_q2_half32(s_q + tid * 32, out2);
        unsigned int* dst_u32 = (unsigned int*)(dst_row + (size_t)g * 16 + (size_t)tid * 8);
        dst_u32[0] = out2[0];
        dst_u32[1] = out2[1];
    }
    if (tid == 0) {
        unsigned int ms = ((unsigned int)mn2_bf) | (((unsigned int)sc2_bf) << 16);
        ((unsigned int*)(dst_row + (size_t)n_groups_d * 16))[g] = ms;
    }
}

extern "C" __global__ void moe_repack_u4_dn_to_wina_q2_kernel(
    const uint8_t* __restrict__ src_u4_page,
    uint8_t* __restrict__ dst_wina_page,
    int d_model,
    int d_ffn,
    int i_pad_half,
    int n_groups_i,
    int n_groups_d,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale,
    int off_wina_norm,
    int off_slabs,
    int row_bytes,
    int slab_bytes,
    int use_rht64
) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= d_ffn) return;

    const int gi = j >> 6;
    const int j_byte = j >> 1;
    const int j_hi = j & 1;

    uint8_t* dst_dn_row = dst_wina_page + off_slabs + (size_t)j * (size_t)slab_bytes + row_bytes;
    __shared__ float s_w[64];
    __shared__ unsigned char s_q[64];
    float local_norm_sq = 0.0f;

    for (int g = 0; g < n_groups_d; ++g) {
        const int d = g * 64 + tid;
        float val = 0.0f;
        if (d < d_model) {
            const bf16_t mn4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_dn_wmin))[(size_t)d * (size_t)n_groups_i + gi]);
            const bf16_t sc4_bf = __ldg(&((const bf16_t*)(src_u4_page + off_dn_scale))[(size_t)d * (size_t)n_groups_i + gi]);
            const uint8_t packed = __ldg(&src_u4_page[off_dn_q4 + (size_t)d * (size_t)i_pad_half + j_byte]);
            const unsigned int nib = j_hi ? ((packed >> 4) & 0x0FU) : (packed & 0x0FU);
            val = (float)nib * bf16_to_f32(sc4_bf) + bf16_to_f32(mn4_bf);
        }
        local_norm_sq += val * val;
        if (use_rht64) {
            val = rht64_fwd_smem64(val, tid, s_w);
        }
        s_w[tid] = val;
        __syncthreads();

        float wmin = s_w[0], wmax = s_w[0];
        if (tid == 0) {
            #pragma unroll
            for (int k = 1; k < 64; ++k) {
                float v = s_w[k];
                if (v < wmin) wmin = v;
                if (v > wmax) wmax = v;
            }
            s_w[0] = wmin;
            s_w[1] = wmax;
        }
        __syncthreads();
        wmin = s_w[0];
        wmax = s_w[1];

        const bf16_t mn2_bf = f32_to_bf16(wmin);
        const float sc2_raw = fmaxf((wmax - wmin) / 3.0f, 1e-8f);
        const bf16_t sc2_bf = f32_to_bf16(sc2_raw);
        const float mn2 = bf16_to_f32(mn2_bf);
        const float inv_sc2 = 1.0f / fmaxf(bf16_to_f32(sc2_bf), 1e-8f);

        int qi = __float2int_rn((val - mn2) * inv_sc2);
        if (qi < 0) qi = 0;
        else if (qi > 3) qi = 3;
        s_q[tid] = (unsigned char)qi;
        __syncthreads();

        if (tid < 2) {
            unsigned int out2[2];
            pack_q2_half32(s_q + tid * 32, out2);
            unsigned int* dst_u32 = (unsigned int*)(dst_dn_row + (size_t)g * 16 + (size_t)tid * 8);
            dst_u32[0] = out2[0];
            dst_u32[1] = out2[1];
        }
        if (tid == 0) {
            unsigned int ms = ((unsigned int)mn2_bf) | (((unsigned int)sc2_bf) << 16);
            ((unsigned int*)(dst_dn_row + (size_t)n_groups_d * 16))[g] = ms;
        }
        __syncthreads();
    }

    s_w[tid] = local_norm_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 64; ++k) tot += s_w[k];
        ((bf16_t*)(dst_wina_page + off_wina_norm))[j] = f32_to_bf16(sqrtf(tot));
    }
}

// =============================================================================
// INT8 Tensor-Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`sm_80+`,
// 660 TOPS on Ada RTX 4090 vs 82 TOPS CUDA-core `dp4a`) Sparse-MoE Kernels for
// BOTH `W3A8` (`UINT3` L1 `gate_up` + `down_proj`) and `W4A8` (`UINT4` `gate_up` + `down_proj`).
// =============================================================================
__device__ __forceinline__ unsigned int u4_to_s8_sub8(unsigned int u) {
    return (u ^ 0x08080808U) | (((~u) & 0x08080808U) * 30U);
}

__device__ __forceinline__ unsigned int u3_to_s8_sub4(unsigned int u) {
    return (u ^ 0x04040404U) | (((~u) & 0x04040404U) * 62U);
}

__device__ __forceinline__ int dp4a_s8_sum4(unsigned int x_s8x4, int acc) {
#if __CUDA_ARCH__ >= 610
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x_s8x4), "r"(0x01010101), "r"(acc));
    return r;
#else
    acc += (int)((signed char)(x_s8x4 & 0xFFU));
    acc += (int)((signed char)((x_s8x4 >> 8) & 0xFFU));
    acc += (int)((signed char)((x_s8x4 >> 16) & 0xFFU));
    acc += (int)((signed char)((x_s8x4 >> 24) & 0xFFU));
    return acc;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int c0, int c1, int c2, int c3
) {
#if __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// 1. W3A8 Tensor-Core `down_proj` (`Grid: (n_groups_d, max_u, 1)`, `Block: 128` = 4 warps, 2-barrier race-free pipeline, 0 atomics!)
extern "C" __global__ void moe_q3_l1_mma_down_kernel(
    const float* __restrict__ inter_f32,      // [MAX_ACTIVE * MAX_M * d_ffn]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,  // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ partial_f32,          // [T * K * d_model]
    int d_model,
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_slabs,
    float l1_down_skip_thresh
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    const int g = blockIdx.x;
    if (g >= n_groups_d) return;

    __shared__ alignas(16) signed char s_w[64][36];
    __shared__ float s_sc[32];
    __shared__ float s_mn_adj[32];
    __shared__ unsigned int s_b_u32[MAX_M][8];
    __shared__ float s_csc[MAX_M];
    __shared__ float s_bias[MAX_M];
    __shared__ int s_tile_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_sub = tid >> 2;   // 0..31 neuron in 32-neuron tile
    const int t_sub = tid & 3;    // 0..3 sub-lane per neuron
    const int base4 = lane & ~3;

    for (int idx = m_cnt * 8 + tid; idx < MAX_M * 8; idx += 128) {
        (&s_b_u32[0][0])[idx] = 0U;
    }
    if (tid < MAX_M && tid >= m_cnt) {
        s_csc[tid] = 0.0f;
        s_bias[tid] = 0.0f;
    }

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* dn_base0 = page + off_slabs + row_bytes;
    const int q3_off = g * 24;
    const int ms_off = n_groups_d * 24 + g * 4;
    const float* coeff_base = inter_f32 + (size_t)(u * MAX_M) * (size_t)d_ffn;

    float acc0_r0 = 0.0f, acc0_r1 = 0.0f, acc0_c1_r0 = 0.0f, acc0_c1_r1 = 0.0f;
    float acc1_r0 = 0.0f, acc1_r1 = 0.0f, acc1_c1_r0 = 0.0f, acc1_c1_r1 = 0.0f;

    for (int j0 = 0; j0 < d_ffn; j0 += 32) {
        if (l1_down_skip_thresh > 0.0f) {
            if (tid == 0) s_tile_active = 0;
            __syncthreads();
            const int jj_chk = j0 + lane;
            int my_act = 0;
            if (jj_chk < d_ffn) {
                for (int m = warp; m < m_cnt; m += 4) {
                    if (fabsf(__ldg(&coeff_base[(size_t)m * (size_t)d_ffn + jj_chk])) >= l1_down_skip_thresh) {
                        my_act = 1;
                        break;
                    }
                }
            }
            if (__any_sync(0xffffffffU, my_act) && lane == 0) {
                atomicOr(&s_tile_active, 1);
            }
            __syncthreads();
            if (!s_tile_active) continue;
        }
        const int j = j0 + n_sub;
        uint2 my_u2 = {0U, 0U};
        unsigned int my_ms = 0U;
        if (j < d_ffn) {
            const uint8_t* dn_j = dn_base0 + (size_t)j * (size_t)slab_bytes;
            if (t_sub < 3) {
                my_u2 = ld_cs_u2(((const uint2*)(dn_j + q3_off)) + t_sub);
            } else {
                my_ms = ld_cs_u32((const unsigned int*)(dn_j + ms_off));
            }
        }
        const unsigned int w_a = __shfl_sync(0xffffffffU, my_u2.x, base4 + ((t_sub < 2) ? 0 : 1));
        const unsigned int w_b = __shfl_sync(0xffffffffU, my_u2.y, base4 + ((t_sub < 2) ? 0 : 2));
        const unsigned int w_c = __shfl_sync(0xffffffffU, my_u2.x, base4 + ((t_sub < 2) ? 1 : 2));
        const unsigned int w_d = __shfl_sync(0xffffffffU, my_u2.y, base4 + 1);
        const unsigned int u_h0 = (t_sub < 2) ? w_a : w_d;
        const unsigned int u_h1 = (t_sub < 2) ? w_b : w_c;
        const unsigned int u_h2 = (t_sub < 2) ? w_c : w_b;

        // Disjoint write set before Barrier #1: ONLY `{s_sc, s_mn_adj}` (never read during Phase B `mma`!)
        if (t_sub == 3) {
            if (j < d_ffn) {
                const float mn = bf16_to_f32((bf16_t)(my_ms & 0xFFFFU));
                const float sc = bf16_to_f32((bf16_t)(my_ms >> 16));
                s_sc[n_sub] = sc;
                s_mn_adj[n_sub] = mn + 4.0f * sc;
            } else {
                s_sc[n_sub] = 0.0f;
                s_mn_adj[n_sub] = 0.0f;
            }
        }
        uint2 qw_vec[4];
        unpack_q3_half32_to_u8x4(u_h0, u_h1, u_h2, qw_vec);
        __syncthreads();

        // Phase A: Read `{s_sc, s_mn_adj}`, Write `{s_w, s_b_u32, s_csc, s_bias}`
        if (j < d_ffn) {
            const int vec_start = (t_sub & 1) << 1;
            const int c_base = t_sub << 4;
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                const unsigned int sx = u3_to_s8_sub4(qw_vec[vec_start + vi].x);
                const unsigned int sy = u3_to_s8_sub4(qw_vec[vec_start + vi].y);
                const int c0 = c_base + (vi << 3);
                s_w[c0 + 0][n_sub] = (signed char)(sx & 0xFFU);
                s_w[c0 + 1][n_sub] = (signed char)((sx >> 8) & 0xFFU);
                s_w[c0 + 2][n_sub] = (signed char)((sx >> 16) & 0xFFU);
                s_w[c0 + 3][n_sub] = (signed char)((sx >> 24) & 0xFFU);
                s_w[c0 + 4][n_sub] = (signed char)(sy & 0xFFU);
                s_w[c0 + 5][n_sub] = (signed char)((sy >> 8) & 0xFFU);
                s_w[c0 + 6][n_sub] = (signed char)((sy >> 16) & 0xFFU);
                s_w[c0 + 7][n_sub] = (signed char)((sy >> 24) & 0xFFU);
            }
        } else {
            const int c_base = t_sub << 4;
            #pragma unroll
            for (int ci = 0; ci < 16; ++ci) {
                s_w[c_base + ci][n_sub] = 0;
            }
        }

        const int jj = j0 + lane;
        const float sc_l = s_sc[lane];
        const float mn_l = s_mn_adj[lane];
        for (int m = warp; m < m_cnt; m += 4) {
            const float cm = (jj < d_ffn) ? __ldg(&coeff_base[(size_t)m * (size_t)d_ffn + jj]) : 0.0f;
            const float b_sum = warp_sum(cm * mn_l);
            const float c_tilde = cm * sc_l;
            float amax = fabsf(c_tilde);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
            }
            const float csc = amax * (1.0f / 127.0f);
            const float inv_csc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(c_tilde * inv_csc);
            if (qi < -127) qi = -127; else if (qi > 127) qi = 127;
            const unsigned int qu8 = (unsigned int)(qi & 0xFF);
            const unsigned int b0 = __shfl_sync(0xffffffffU, qu8, base4 + 0);
            const unsigned int b1 = __shfl_sync(0xffffffffU, qu8, base4 + 1);
            const unsigned int b2 = __shfl_sync(0xffffffffU, qu8, base4 + 2);
            const unsigned int b3 = __shfl_sync(0xffffffffU, qu8, base4 + 3);
            if ((lane & 3) == 0) {
                s_b_u32[m][lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (lane == 0) {
                s_csc[m] = csc;
                s_bias[m] = b_sum;
            }
        }
        __syncthreads();

        // Phase B: Disjoint Read `{s_w, s_b_u32, s_csc, s_bias}` -> 0 tail barrier before next tile's DRAM loads!
        const int gid = lane >> 2;
        const int sub = lane & 3;
        const int row_base = warp << 4;
        const unsigned int* r0_u32 = reinterpret_cast<const unsigned int*>(&s_w[row_base + gid][0]);
        const unsigned int* r1_u32 = reinterpret_cast<const unsigned int*>(&s_w[row_base + gid + 8][0]);
        const unsigned int a0 = r0_u32[sub];
        const unsigned int a1 = r1_u32[sub];
        const unsigned int a2 = r0_u32[4 + sub];
        const unsigned int a3 = r1_u32[4 + sub];

        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        mma_m16n8k32_s8(
            d0, d1, d2, d3,
            a0, a1, a2, a3,
            s_b_u32[gid][sub], s_b_u32[gid][4 + sub],
            0, 0, 0, 0
        );
        const float sc0 = s_csc[sub * 2], bi0 = s_bias[sub * 2];
        const float sc1 = s_csc[sub * 2 + 1], bi1 = s_bias[sub * 2 + 1];
        acc0_r0 = fmaf((float)d0, sc0, acc0_r0 + bi0);
        acc0_r1 = fmaf((float)d2, sc0, acc0_r1 + bi0);
        acc0_c1_r0 = fmaf((float)d1, sc1, acc0_c1_r0 + bi1);
        acc0_c1_r1 = fmaf((float)d3, sc1, acc0_c1_r1 + bi1);

        if (m_cnt > 8) {
            int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            mma_m16n8k32_s8(
                e0, e1, e2, e3,
                a0, a1, a2, a3,
                s_b_u32[8 + gid][sub], s_b_u32[8 + gid][4 + sub],
                0, 0, 0, 0
            );
            const float sc2 = s_csc[8 + sub * 2], bi2 = s_bias[8 + sub * 2];
            const float sc3 = s_csc[8 + sub * 2 + 1], bi3 = s_bias[8 + sub * 2 + 1];
            acc1_r0 = fmaf((float)e0, sc2, acc1_r0 + bi2);
            acc1_r1 = fmaf((float)e2, sc2, acc1_r1 + bi2);
            acc1_c1_r0 = fmaf((float)e1, sc3, acc1_c1_r0 + bi3);
            acc1_c1_r1 = fmaf((float)e3, sc3, acc1_c1_r1 + bi3);
        }
    }

    const int gid = lane >> 2;
    const int sub = lane & 3;
    const int col0 = (g << 6) + (warp << 4) + gid;
    const int col1 = col0 + 8;
    const int m0 = sub * 2;
    const int m1 = m0 + 1;
    if (m0 < m_cnt) {
        float* dst = partial_f32 + (size_t)__ldg(&active_pair_ids[u * MAX_M + m0]) * (size_t)d_model;
        if (col0 < d_model) dst[col0] = acc0_r0;
        if (col1 < d_model) dst[col1] = acc0_r1;
    }
    if (m1 < m_cnt) {
        float* dst = partial_f32 + (size_t)__ldg(&active_pair_ids[u * MAX_M + m1]) * (size_t)d_model;
        if (col0 < d_model) dst[col0] = acc0_c1_r0;
        if (col1 < d_model) dst[col1] = acc0_c1_r1;
    }
    if (m_cnt > 8) {
        const int m2 = 8 + m0;
        const int m3 = 8 + m1;
        if (m2 < m_cnt) {
            float* dst = partial_f32 + (size_t)__ldg(&active_pair_ids[u * MAX_M + m2]) * (size_t)d_model;
            if (col0 < d_model) dst[col0] = acc1_r0;
            if (col1 < d_model) dst[col1] = acc1_r1;
        }
        if (m3 < m_cnt) {
            float* dst = partial_f32 + (size_t)__ldg(&active_pair_ids[u * MAX_M + m3]) * (size_t)d_model;
            if (col0 < d_model) dst[col0] = acc1_c1_r0;
            if (col1 < d_model) dst[col1] = acc1_c1_r1;
        }
    }
}

// 2. W3A8 Tensor-Core `gate_up + act` (`Grid: ((d_ffn + 7) // 8, max_u, 1)`, `Block: 128` = 4 Split-K warps)
extern "C" __global__ void moe_q3_l1_mma_gate_up_act_kernel(
    const uint2* __restrict__ x_q8_nat,       // [T, n_groups_d, 8]
    const float* __restrict__ x_scale,        // [T, n_groups_d]
    const float* __restrict__ x_sum,          // [T, n_groups_d]
    const uint8_t* __restrict__ tlb_pages,    // [tlb_slots, page_bytes]
    const int* __restrict__ active_slots,     // [MAX_ACTIVE]
    const int* __restrict__ active_counts,    // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,   // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights, // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,   // [1]
    float* __restrict__ inter_f32,            // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_ffn,
    int n_groups_d,
    int row_bytes,
    int slab_bytes,
    int page_bytes,
    int off_gate,
    int off_slabs,
    int act_kind
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    __shared__ unsigned int s_w_u32[4][16][17];
    __shared__ float s_wsc[4][16];
    __shared__ float s_wmn[4][16];
    __shared__ union {
        unsigned int xq8[4][MAX_M][16];
        float red[4][16][MAX_M];
    } s_buf;
    __shared__ float s_xsc[4][MAX_M];
    __shared__ float s_xsum[4][MAX_M];
    __shared__ int s_xqsum[4][MAX_M];
    __shared__ int s_toks[MAX_M];
    __shared__ float s_rw[MAX_M];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 8;

    if (tid < m_cnt) {
        s_toks[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
        s_rw[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    for (int idx = tid; idx < 4 * MAX_M * 16; idx += 128) {
        (&s_buf.xq8[0][0][0])[idx] = 0U;
    }
    for (int idx = tid; idx < 4 * MAX_M; idx += 128) {
        (&s_xsc[0][0])[idx] = 0.0f;
        (&s_xsum[0][0])[idx] = 0.0f;
        (&s_xqsum[0][0])[idx] = 0;
    }
    __syncthreads();

    const int slot = __ldg(&active_slots[u]);
    const uint8_t* page = tlb_pages + (size_t)slot * (size_t)page_bytes;

    float acc0_r0 = 0.0f, acc0_r1 = 0.0f, acc0_c1_r0 = 0.0f, acc0_c1_r1 = 0.0f;
    float acc1_r0 = 0.0f, acc1_r1 = 0.0f, acc1_c1_r0 = 0.0f, acc1_c1_r1 = 0.0f;

    const int row_loc = lane >> 1; // 0..15 (`0..7` = gate, `8..15` = up)
    const int h_load = lane & 1;   // 0..1 (`cols 0..31` vs `cols 32..63`)
    const int neuron = row_base + (row_loc & 7);
    const uint8_t* my_row_ptr = (neuron < d_ffn)
        ? ((row_loc >= 8)
            ? (page + off_slabs + (size_t)neuron * (size_t)slab_bytes)
            : (page + off_gate + (size_t)neuron * (size_t)row_bytes))
        : nullptr;

    for (int base_g = 0; base_g < n_groups_d; base_g += 4) {
        const int g_cnt = (base_g + 4 <= n_groups_d) ? 4 : (n_groups_d - base_g);
        const int total_pairs = g_cnt * m_cnt;
        const int p = tid & 7;
        for (int pair_idx = (tid >> 3); pair_idx < total_pairs; pair_idx += 16) {
            const int g_loc = pair_idx / m_cnt;
            const int m = pair_idx - g_loc * m_cnt;
            const size_t g_abs = (size_t)s_toks[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            const uint2 xv = __ldg(&x_q8_nat[(g_abs << 3) + (size_t)p]);
            s_buf.xq8[g_loc][m][p * 2 + 0] = xv.x;
            s_buf.xq8[g_loc][m][p * 2 + 1] = xv.y;
            int psum = dp4a_s8_sum4(xv.y, dp4a_s8_sum4(xv.x, 0));
            const unsigned int sub8_mask = 0xFFU << (lane & 24);
            psum += __shfl_xor_sync(sub8_mask, psum, 4);
            psum += __shfl_xor_sync(sub8_mask, psum, 2);
            psum += __shfl_xor_sync(sub8_mask, psum, 1);
            if (p == 0) {
                s_xqsum[g_loc][m] = psum;
                s_xsc[g_loc][m] = __ldg(&x_scale[g_abs]);
                s_xsum[g_loc][m] = __ldg(&x_sum[g_abs]);
            }
        }
        __syncthreads();

        const int g = base_g + warp;
        if (g < n_groups_d) {
            if (my_row_ptr != nullptr) {
                const unsigned int* w32 = ((const unsigned int*)(my_row_ptr + g * 24)) + h_load * 3;
                const unsigned int u0 = ld_cs_u32(&w32[0]);
                const unsigned int u1 = ld_cs_u32(&w32[1]);
                const unsigned int u2 = ld_cs_u32(&w32[2]);
                uint2 qw_vec[4];
                unpack_q3_half32_to_u8x4(u0, u1, u2, qw_vec);
                #pragma unroll
                for (int sub_i = 0; sub_i < 4; ++sub_i) {
                    s_w_u32[warp][row_loc][h_load * 8 + sub_i * 2 + 0] = u3_to_s8_sub4(qw_vec[sub_i].x);
                    s_w_u32[warp][row_loc][h_load * 8 + sub_i * 2 + 1] = u3_to_s8_sub4(qw_vec[sub_i].y);
                }
                if (h_load == 0) {
                    const unsigned int wm = ld_cs_u32(&((const unsigned int*)(my_row_ptr + n_groups_d * 24))[g]);
                    s_wmn[warp][row_loc] = bf16_to_f32((bf16_t)(wm & 0xFFFFU));
                    s_wsc[warp][row_loc] = bf16_to_f32((bf16_t)(wm >> 16));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_w_u32[warp][row_loc][h_load * 8 + i] = 0U;
                if (h_load == 0) {
                    s_wmn[warp][row_loc] = 0.0f;
                    s_wsc[warp][row_loc] = 0.0f;
                }
            }
            __syncwarp();

            const int gid = lane >> 2;
            const int sub = lane & 3;
            const unsigned int a0_0 = s_w_u32[warp][gid][sub];
            const unsigned int a1_0 = s_w_u32[warp][gid + 8][sub];
            const unsigned int a2_0 = s_w_u32[warp][gid][4 + sub];
            const unsigned int a3_0 = s_w_u32[warp][gid + 8][4 + sub];
            const unsigned int a0_1 = s_w_u32[warp][gid][8 + sub];
            const unsigned int a1_1 = s_w_u32[warp][gid + 8][8 + sub];
            const unsigned int a2_1 = s_w_u32[warp][gid][12 + sub];
            const unsigned int a3_1 = s_w_u32[warp][gid + 8][12 + sub];

            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, s_buf.xq8[warp][gid][sub], s_buf.xq8[warp][gid][4 + sub], 0, 0, 0, 0);
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, s_buf.xq8[warp][gid][8 + sub], s_buf.xq8[warp][gid][12 + sub], d0, d1, d2, d3);

            const int qs0 = s_xqsum[warp][sub * 2] * 4;
            const int qs1 = s_xqsum[warp][sub * 2 + 1] * 4;
            const float wsc_g = s_wsc[warp][gid], wmn_g = s_wmn[warp][gid];
            const float wsc_u = s_wsc[warp][gid + 8], wmn_u = s_wmn[warp][gid + 8];
            const float xsc0 = s_xsc[warp][sub * 2], xsm0 = s_xsum[warp][sub * 2];
            const float xsc1 = s_xsc[warp][sub * 2 + 1], xsm1 = s_xsum[warp][sub * 2 + 1];

            acc0_r0 += (float)(d0 + qs0) * (wsc_g * xsc0) + wmn_g * xsm0;
            acc0_r1 += (float)(d2 + qs0) * (wsc_u * xsc0) + wmn_u * xsm0;
            acc0_c1_r0 += (float)(d1 + qs1) * (wsc_g * xsc1) + wmn_g * xsm1;
            acc0_c1_r1 += (float)(d3 + qs1) * (wsc_u * xsc1) + wmn_u * xsm1;

            if (m_cnt > 8) {
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, s_buf.xq8[warp][8 + gid][sub], s_buf.xq8[warp][8 + gid][4 + sub], 0, 0, 0, 0);
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, s_buf.xq8[warp][8 + gid][8 + sub], s_buf.xq8[warp][8 + gid][12 + sub], e0, e1, e2, e3);
                const int qs2 = s_xqsum[warp][8 + sub * 2] * 4;
                const int qs3 = s_xqsum[warp][8 + sub * 2 + 1] * 4;
                const float xsc2 = s_xsc[warp][8 + sub * 2], xsm2 = s_xsum[warp][8 + sub * 2];
                const float xsc3 = s_xsc[warp][8 + sub * 2 + 1], xsm3 = s_xsum[warp][8 + sub * 2 + 1];
                acc1_r0 += (float)(e0 + qs2) * (wsc_g * xsc2) + wmn_g * xsm2;
                acc1_r1 += (float)(e2 + qs2) * (wsc_u * xsc2) + wmn_u * xsm2;
                acc1_c1_r0 += (float)(e1 + qs3) * (wsc_g * xsc3) + wmn_g * xsm3;
                acc1_c1_r1 += (float)(e3 + qs3) * (wsc_u * xsc3) + wmn_u * xsm3;
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int sub = lane & 3;
    s_buf.red[warp][gid][sub * 2] = acc0_r0;
    s_buf.red[warp][gid][sub * 2 + 1] = acc0_c1_r0;
    s_buf.red[warp][gid + 8][sub * 2] = acc0_r1;
    s_buf.red[warp][gid + 8][sub * 2 + 1] = acc0_c1_r1;
    if (m_cnt > 8) {
        s_buf.red[warp][gid][8 + sub * 2] = acc1_r0;
        s_buf.red[warp][gid][8 + sub * 2 + 1] = acc1_c1_r0;
        s_buf.red[warp][gid + 8][8 + sub * 2] = acc1_r1;
        s_buf.red[warp][gid + 8][8 + sub * 2 + 1] = acc1_c1_r1;
    }
    __syncthreads();

    const int m_out = tid >> 3;
    const int n_loc = tid & 7;
    const int row_out = row_base + n_loc;
    if (m_out < m_cnt && row_out < d_ffn) {
        const float gv = s_buf.red[0][n_loc][m_out] + s_buf.red[1][n_loc][m_out] + s_buf.red[2][n_loc][m_out] + s_buf.red[3][n_loc][m_out];
        const float uv = s_buf.red[0][8 + n_loc][m_out] + s_buf.red[1][8 + n_loc][m_out] + s_buf.red[2][8 + n_loc][m_out] + s_buf.red[3][8 + n_loc][m_out];
        inter_f32[(size_t)(u * MAX_M + m_out) * (size_t)d_ffn + (size_t)row_out] = apply_moe_act(gv, act_kind) * uv * s_rw[m_out];
    }
}

// 3. W4A8 Tensor-Core `gate_up + act` (`Grid: ((d_ffn + 7) // 8, max_u, 1)`, `Block: 128` = 4 Split-K warps)
extern "C" __global__ void moe_uint4_mma_gate_up_act_kernel(
    const uint2* __restrict__ x_q8_eo,          // [T, n_groups_d, 8]
    const float* __restrict__ x_scale,          // [T, n_groups_d]
    const float* __restrict__ x_sum,            // [T, n_groups_d]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_tok_ids,     // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ inter_f32,              // [MAX_ACTIVE * MAX_M * d_ffn]
    int d_ffn,
    int d_pad_half,
    int n_groups_d,
    int page_bytes,
    int off_gu_q4,
    int off_gu_wmin,
    int off_gu_scale,
    int act_kind
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    __shared__ unsigned int s_w_u32[4][16][17];
    __shared__ float s_wsc[4][16];
    __shared__ float s_wmn[4][16];
    __shared__ union {
        unsigned int xq8[4][MAX_M][16];
        float red[4][16][MAX_M];
    } s_buf;
    __shared__ float s_xsc[4][MAX_M];
    __shared__ float s_xsum[4][MAX_M];
    __shared__ int s_xqsum[4][MAX_M];
    __shared__ int s_tok[MAX_M];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 8;

    if (tid < m_cnt) {
        s_tok[tid] = __ldg(&active_tok_ids[u * MAX_M + tid]);
    }
    for (int idx = tid; idx < 4 * MAX_M * 16; idx += 128) {
        (&s_buf.xq8[0][0][0])[idx] = 0U;
    }
    for (int idx = tid; idx < 4 * MAX_M; idx += 128) {
        (&s_xsc[0][0])[idx] = 0.0f;
        (&s_xsum[0][0])[idx] = 0.0f;
        (&s_xqsum[0][0])[idx] = 0;
    }
    __syncthreads();

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* gu_q4 = page_ptr + off_gu_q4;
    const bf16_t* gu_wmin = (const bf16_t*)(page_ptr + off_gu_wmin);
    const bf16_t* gu_scale = (const bf16_t*)(page_ptr + off_gu_scale);

    float acc0_r0 = 0.0f, acc0_r1 = 0.0f, acc0_c1_r0 = 0.0f, acc0_c1_r1 = 0.0f;
    float acc1_r0 = 0.0f, acc1_r1 = 0.0f, acc1_c1_r0 = 0.0f, acc1_c1_r1 = 0.0f;

    const int row_loc = lane >> 1; // 0..15 (`0..7` = gate, `8..15` = up)
    const int h_load = lane & 1;   // 0..1
    const int neuron = row_base + (row_loc & 7);
    const int r_abs = (row_loc >= 8) ? (d_ffn + neuron) : neuron;

    for (int base_g = 0; base_g < n_groups_d; base_g += 4) {
        const int g_cnt = (base_g + 4 <= n_groups_d) ? 4 : (n_groups_d - base_g);
        const int total_pairs = g_cnt * m_cnt;
        const int p = tid & 7;
        for (int pair_idx = (tid >> 3); pair_idx < total_pairs; pair_idx += 16) {
            const int g_loc = pair_idx / m_cnt;
            const int m = pair_idx - g_loc * m_cnt;
            const size_t g_abs = (size_t)s_tok[m] * (size_t)n_groups_d + (size_t)(base_g + g_loc);
            const uint2 xv = __ldg(&x_q8_eo[(g_abs << 3) + (size_t)p]);
            s_buf.xq8[g_loc][m][p * 2 + 0] = xv.x;
            s_buf.xq8[g_loc][m][p * 2 + 1] = xv.y;
            int psum = dp4a_s8_sum4(xv.y, dp4a_s8_sum4(xv.x, 0));
            const unsigned int sub8_mask = 0xFFU << (lane & 24);
            psum += __shfl_xor_sync(sub8_mask, psum, 4);
            psum += __shfl_xor_sync(sub8_mask, psum, 2);
            psum += __shfl_xor_sync(sub8_mask, psum, 1);
            if (p == 0) {
                s_xqsum[g_loc][m] = psum;
                s_xsc[g_loc][m] = __ldg(&x_scale[g_abs]);
                s_xsum[g_loc][m] = __ldg(&x_sum[g_abs]);
            }
        }
        __syncthreads();

        const int g = base_g + warp;
        if (g < n_groups_d) {
            if (neuron < d_ffn) {
                const uint4* wq4 = (const uint4*)(gu_q4 + (size_t)r_abs * (size_t)d_pad_half + (size_t)g * 32);
                const uint4 v = ld_cs_u4(&wq4[h_load]);
                s_w_u32[warp][row_loc][h_load * 8 + 0] = u4_to_s8_sub8(v.x & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 1] = u4_to_s8_sub8((v.x >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 2] = u4_to_s8_sub8(v.y & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 3] = u4_to_s8_sub8((v.y >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 4] = u4_to_s8_sub8(v.z & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 5] = u4_to_s8_sub8((v.z >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 6] = u4_to_s8_sub8(v.w & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 7] = u4_to_s8_sub8((v.w >> 4) & 0x0F0F0F0FU);
                if (h_load == 0) {
                    const size_t rg = (size_t)r_abs * (size_t)n_groups_d + (size_t)g;
                    s_wsc[warp][row_loc] = bf16_to_f32(ld_cs_bf16(&gu_scale[rg]));
                    s_wmn[warp][row_loc] = bf16_to_f32(ld_cs_bf16(&gu_wmin[rg]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_w_u32[warp][row_loc][h_load * 8 + i] = 0U;
                if (h_load == 0) {
                    s_wsc[warp][row_loc] = 0.0f;
                    s_wmn[warp][row_loc] = 0.0f;
                }
            }
            __syncwarp();

            const int gid = lane >> 2;
            const int sub = lane & 3;
            const unsigned int a0_0 = s_w_u32[warp][gid][sub];
            const unsigned int a1_0 = s_w_u32[warp][gid + 8][sub];
            const unsigned int a2_0 = s_w_u32[warp][gid][4 + sub];
            const unsigned int a3_0 = s_w_u32[warp][gid + 8][4 + sub];
            const unsigned int a0_1 = s_w_u32[warp][gid][8 + sub];
            const unsigned int a1_1 = s_w_u32[warp][gid + 8][8 + sub];
            const unsigned int a2_1 = s_w_u32[warp][gid][12 + sub];
            const unsigned int a3_1 = s_w_u32[warp][gid + 8][12 + sub];

            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, s_buf.xq8[warp][gid][sub], s_buf.xq8[warp][gid][4 + sub], 0, 0, 0, 0);
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, s_buf.xq8[warp][gid][8 + sub], s_buf.xq8[warp][gid][12 + sub], d0, d1, d2, d3);

            const int qs0 = s_xqsum[warp][sub * 2] * 8;
            const int qs1 = s_xqsum[warp][sub * 2 + 1] * 8;
            const float wsc_g = s_wsc[warp][gid], wmn_g = s_wmn[warp][gid];
            const float wsc_u = s_wsc[warp][gid + 8], wmn_u = s_wmn[warp][gid + 8];
            const float xsc0 = s_xsc[warp][sub * 2], xsm0 = s_xsum[warp][sub * 2];
            const float xsc1 = s_xsc[warp][sub * 2 + 1], xsm1 = s_xsum[warp][sub * 2 + 1];

            acc0_r0 += (float)(d0 + qs0) * (wsc_g * xsc0) + wmn_g * xsm0;
            acc0_r1 += (float)(d2 + qs0) * (wsc_u * xsc0) + wmn_u * xsm0;
            acc0_c1_r0 += (float)(d1 + qs1) * (wsc_g * xsc1) + wmn_g * xsm1;
            acc0_c1_r1 += (float)(d3 + qs1) * (wsc_u * xsc1) + wmn_u * xsm1;

            if (m_cnt > 8) {
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, s_buf.xq8[warp][8 + gid][sub], s_buf.xq8[warp][8 + gid][4 + sub], 0, 0, 0, 0);
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, s_buf.xq8[warp][8 + gid][8 + sub], s_buf.xq8[warp][8 + gid][12 + sub], e0, e1, e2, e3);
                const int qs2 = s_xqsum[warp][8 + sub * 2] * 8;
                const int qs3 = s_xqsum[warp][8 + sub * 2 + 1] * 8;
                const float xsc2 = s_xsc[warp][8 + sub * 2], xsm2 = s_xsum[warp][8 + sub * 2];
                const float xsc3 = s_xsc[warp][8 + sub * 2 + 1], xsm3 = s_xsum[warp][8 + sub * 2 + 1];
                acc1_r0 += (float)(e0 + qs2) * (wsc_g * xsc2) + wmn_g * xsm2;
                acc1_r1 += (float)(e2 + qs2) * (wsc_u * xsc2) + wmn_u * xsm2;
                acc1_c1_r0 += (float)(e1 + qs3) * (wsc_g * xsc3) + wmn_g * xsm3;
                acc1_c1_r1 += (float)(e3 + qs3) * (wsc_u * xsc3) + wmn_u * xsm3;
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int sub = lane & 3;
    s_buf.red[warp][gid][sub * 2] = acc0_r0;
    s_buf.red[warp][gid][sub * 2 + 1] = acc0_c1_r0;
    s_buf.red[warp][gid + 8][sub * 2] = acc0_r1;
    s_buf.red[warp][gid + 8][sub * 2 + 1] = acc0_c1_r1;
    if (m_cnt > 8) {
        s_buf.red[warp][gid][8 + sub * 2] = acc1_r0;
        s_buf.red[warp][gid][8 + sub * 2 + 1] = acc1_c1_r0;
        s_buf.red[warp][gid + 8][8 + sub * 2] = acc1_r1;
        s_buf.red[warp][gid + 8][8 + sub * 2 + 1] = acc1_c1_r1;
    }
    __syncthreads();

    const int m_out = tid >> 3;
    const int n_loc = tid & 7;
    const int row_out = row_base + n_loc;
    if (m_out < m_cnt && row_out < d_ffn) {
        const float gv = s_buf.red[0][n_loc][m_out] + s_buf.red[1][n_loc][m_out] + s_buf.red[2][n_loc][m_out] + s_buf.red[3][n_loc][m_out];
        const float uv = s_buf.red[0][8 + n_loc][m_out] + s_buf.red[1][8 + n_loc][m_out] + s_buf.red[2][8 + n_loc][m_out] + s_buf.red[3][8 + n_loc][m_out];
        inter_f32[((size_t)u * MAX_M + (size_t)m_out) * (size_t)d_ffn + (size_t)row_out] = apply_moe_act(gv, act_kind) * uv;
    }
}

// 4. W4A8 Tensor-Core `down_proj` (`Grid: ((d_model + 15) // 16, max_u, 1)`, `Block: 128` = 4 Split-K warps)
extern "C" __global__ void moe_uint4_mma_down_accum_kernel(
    const uint2* __restrict__ z_q8_eo,          // [MAX_ACTIVE * MAX_M, n_groups_i, 8]
    const float* __restrict__ z_scale,          // [MAX_ACTIVE * MAX_M, n_groups_i]
    const float* __restrict__ z_sum,            // [MAX_ACTIVE * MAX_M, n_groups_i]
    const uint8_t* __restrict__ tlb_pages,      // [tlb_slots, page_bytes] (slot >= 0)
    const uint8_t* __restrict__ l2_pages,       // [l2_slots, page_bytes]  (slot <= -2)
    const int* __restrict__ active_slots,       // [MAX_ACTIVE]
    const int* __restrict__ active_counts,      // [MAX_ACTIVE]
    const int* __restrict__ active_pair_ids,    // [MAX_ACTIVE * MAX_M]
    const float* __restrict__ active_weights,   // [MAX_ACTIVE * MAX_M]
    const int* __restrict__ num_unique_ptr,     // [1]
    float* __restrict__ partial_f32,            // [T * K * d_model]
    int d_model,
    int i_pad_half,
    int n_groups_i,
    int page_bytes,
    int off_dn_q4,
    int off_dn_wmin,
    int off_dn_scale
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int slot = __ldg(&active_slots[u]);
    const int m_cnt = __ldg(&active_counts[u]);
    if (slot == -1 || m_cnt <= 0) return;
    if (slot < -1 && l2_pages == nullptr) return;

    __shared__ unsigned int s_w_u32[4][16][17];
    __shared__ float s_wsc[4][16];
    __shared__ float s_wmn[4][16];
    __shared__ union {
        unsigned int zq8[4][MAX_M][16];
        float red[4][16][MAX_M];
    } s_buf;
    __shared__ float s_zsc[4][MAX_M];
    __shared__ float s_zsum[4][MAX_M];
    __shared__ int s_zqsum[4][MAX_M];
    __shared__ int s_pair[MAX_M];
    __shared__ float s_rw[MAX_M];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;

    if (tid < m_cnt) {
        s_pair[tid] = __ldg(&active_pair_ids[u * MAX_M + tid]);
        s_rw[tid] = __ldg(&active_weights[u * MAX_M + tid]);
    }
    for (int idx = tid; idx < 4 * MAX_M * 16; idx += 128) {
        (&s_buf.zq8[0][0][0])[idx] = 0U;
    }
    for (int idx = tid; idx < 4 * MAX_M; idx += 128) {
        (&s_zsc[0][0])[idx] = 0.0f;
        (&s_zsum[0][0])[idx] = 0.0f;
        (&s_zqsum[0][0])[idx] = 0;
    }
    __syncthreads();

    const uint8_t* page_ptr = (slot >= 0)
        ? (tlb_pages + (size_t)slot * (size_t)page_bytes)
        : (l2_pages + (size_t)(-2 - slot) * (size_t)page_bytes);
    const uint8_t* dn_q4 = page_ptr + off_dn_q4;
    const bf16_t* dn_wmin = (const bf16_t*)(page_ptr + off_dn_wmin);
    const bf16_t* dn_scale = (const bf16_t*)(page_ptr + off_dn_scale);

    float acc0_r0 = 0.0f, acc0_r1 = 0.0f, acc0_c1_r0 = 0.0f, acc0_c1_r1 = 0.0f;
    float acc1_r0 = 0.0f, acc1_r1 = 0.0f, acc1_c1_r0 = 0.0f, acc1_c1_r1 = 0.0f;

    const int row_loc = lane >> 1; // 0..15
    const int h_load = lane & 1;   // 0..1
    const int r_abs = row_base + row_loc;

    for (int base_g = 0; base_g < n_groups_i; base_g += 4) {
        const int g_cnt = (base_g + 4 <= n_groups_i) ? 4 : (n_groups_i - base_g);
        const int total_pairs = g_cnt * m_cnt;
        const int p = tid & 7;
        for (int pair_idx = (tid >> 3); pair_idx < total_pairs; pair_idx += 16) {
            const int g_loc = pair_idx / m_cnt;
            const int m = pair_idx - g_loc * m_cnt;
            const size_t g_abs = ((size_t)u * MAX_M + (size_t)m) * (size_t)n_groups_i + (size_t)(base_g + g_loc);
            const uint2 zv = __ldg(&z_q8_eo[(g_abs << 3) + (size_t)p]);
            s_buf.zq8[g_loc][m][p * 2 + 0] = zv.x;
            s_buf.zq8[g_loc][m][p * 2 + 1] = zv.y;
            int psum = dp4a_s8_sum4(zv.y, dp4a_s8_sum4(zv.x, 0));
            const unsigned int sub8_mask = 0xFFU << (lane & 24);
            psum += __shfl_xor_sync(sub8_mask, psum, 4);
            psum += __shfl_xor_sync(sub8_mask, psum, 2);
            psum += __shfl_xor_sync(sub8_mask, psum, 1);
            if (p == 0) {
                s_zqsum[g_loc][m] = psum;
                s_zsc[g_loc][m] = __ldg(&z_scale[g_abs]);
                s_zsum[g_loc][m] = __ldg(&z_sum[g_abs]);
            }
        }
        __syncthreads();

        const int g = base_g + warp;
        if (g < n_groups_i) {
            if (r_abs < d_model) {
                const uint4* wq4 = (const uint4*)(dn_q4 + (size_t)r_abs * (size_t)i_pad_half + (size_t)g * 32);
                const uint4 v = ld_cs_u4(&wq4[h_load]);
                s_w_u32[warp][row_loc][h_load * 8 + 0] = u4_to_s8_sub8(v.x & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 1] = u4_to_s8_sub8((v.x >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 2] = u4_to_s8_sub8(v.y & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 3] = u4_to_s8_sub8((v.y >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 4] = u4_to_s8_sub8(v.z & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 5] = u4_to_s8_sub8((v.z >> 4) & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 6] = u4_to_s8_sub8(v.w & 0x0F0F0F0FU);
                s_w_u32[warp][row_loc][h_load * 8 + 7] = u4_to_s8_sub8((v.w >> 4) & 0x0F0F0F0FU);
                if (h_load == 0) {
                    const size_t rg = (size_t)r_abs * (size_t)n_groups_i + (size_t)g;
                    s_wsc[warp][row_loc] = bf16_to_f32(ld_cs_bf16(&dn_scale[rg]));
                    s_wmn[warp][row_loc] = bf16_to_f32(ld_cs_bf16(&dn_wmin[rg]));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_w_u32[warp][row_loc][h_load * 8 + i] = 0U;
                if (h_load == 0) {
                    s_wsc[warp][row_loc] = 0.0f;
                    s_wmn[warp][row_loc] = 0.0f;
                }
            }
            __syncwarp();

            const int gid = lane >> 2;
            const int sub = lane & 3;
            const unsigned int a0_0 = s_w_u32[warp][gid][sub];
            const unsigned int a1_0 = s_w_u32[warp][gid + 8][sub];
            const unsigned int a2_0 = s_w_u32[warp][gid][4 + sub];
            const unsigned int a3_0 = s_w_u32[warp][gid + 8][4 + sub];
            const unsigned int a0_1 = s_w_u32[warp][gid][8 + sub];
            const unsigned int a1_1 = s_w_u32[warp][gid + 8][8 + sub];
            const unsigned int a2_1 = s_w_u32[warp][gid][12 + sub];
            const unsigned int a3_1 = s_w_u32[warp][gid + 8][12 + sub];

            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, s_buf.zq8[warp][gid][sub], s_buf.zq8[warp][gid][4 + sub], 0, 0, 0, 0);
            mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, s_buf.zq8[warp][gid][8 + sub], s_buf.zq8[warp][gid][12 + sub], d0, d1, d2, d3);

            const int qs0 = s_zqsum[warp][sub * 2] * 8;
            const int qs1 = s_zqsum[warp][sub * 2 + 1] * 8;
            const float wsc0 = s_wsc[warp][gid], wmn0 = s_wmn[warp][gid];
            const float wsc1 = s_wsc[warp][gid + 8], wmn1 = s_wmn[warp][gid + 8];
            const float zsc0 = s_zsc[warp][sub * 2], zsm0 = s_zsum[warp][sub * 2];
            const float zsc1 = s_zsc[warp][sub * 2 + 1], zsm1 = s_zsum[warp][sub * 2 + 1];

            acc0_r0 += (float)(d0 + qs0) * (wsc0 * zsc0) + wmn0 * zsm0;
            acc0_r1 += (float)(d2 + qs0) * (wsc1 * zsc0) + wmn1 * zsm0;
            acc0_c1_r0 += (float)(d1 + qs1) * (wsc0 * zsc1) + wmn0 * zsm1;
            acc0_c1_r1 += (float)(d3 + qs1) * (wsc1 * zsc1) + wmn1 * zsm1;

            if (m_cnt > 8) {
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, s_buf.zq8[warp][8 + gid][sub], s_buf.zq8[warp][8 + gid][4 + sub], 0, 0, 0, 0);
                mma_m16n8k32_s8(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, s_buf.zq8[warp][8 + gid][8 + sub], s_buf.zq8[warp][8 + gid][12 + sub], e0, e1, e2, e3);
                const int qs2 = s_zqsum[warp][8 + sub * 2] * 8;
                const int qs3 = s_zqsum[warp][8 + sub * 2 + 1] * 8;
                const float zsc2 = s_zsc[warp][8 + sub * 2], zsm2 = s_zsum[warp][8 + sub * 2];
                const float zsc3 = s_zsc[warp][8 + sub * 2 + 1], zsm3 = s_zsum[warp][8 + sub * 2 + 1];
                acc1_r0 += (float)(e0 + qs2) * (wsc0 * zsc2) + wmn0 * zsm2;
                acc1_r1 += (float)(e2 + qs2) * (wsc1 * zsc2) + wmn1 * zsm2;
                acc1_c1_r0 += (float)(e1 + qs3) * (wsc0 * zsc3) + wmn0 * zsm3;
                acc1_c1_r1 += (float)(e3 + qs3) * (wsc1 * zsc3) + wmn1 * zsm3;
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int sub = lane & 3;
    s_buf.red[warp][gid][sub * 2] = acc0_r0;
    s_buf.red[warp][gid][sub * 2 + 1] = acc0_c1_r0;
    s_buf.red[warp][gid + 8][sub * 2] = acc0_r1;
    s_buf.red[warp][gid + 8][sub * 2 + 1] = acc0_c1_r1;
    if (m_cnt > 8) {
        s_buf.red[warp][gid][8 + sub * 2] = acc1_r0;
        s_buf.red[warp][gid][8 + sub * 2 + 1] = acc1_c1_r0;
        s_buf.red[warp][gid + 8][8 + sub * 2] = acc1_r1;
        s_buf.red[warp][gid + 8][8 + sub * 2 + 1] = acc1_c1_r1;
    }
    __syncthreads();

    for (int idx = tid; idx < m_cnt * 16; idx += 128) {
        const int m_out = idx >> 4;
        const int r_loc = idx & 15;
        const int row_out = row_base + r_loc;
        if (row_out < d_model) {
            const float tot = s_buf.red[0][r_loc][m_out] + s_buf.red[1][r_loc][m_out] + s_buf.red[2][r_loc][m_out] + s_buf.red[3][r_loc][m_out];
            partial_f32[(size_t)s_pair[m_out] * (size_t)d_model + (size_t)row_out] = tot * s_rw[m_out];
        }
    }
}
"""

_MOE_KERNELS_BY_DEVICE: Dict[int, Dict[str, Any]] = {}


def get_or_compile_moe_tlb_kernels(device: torch.device) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx in _MOE_KERNELS_BY_DEVICE:
        return _MOE_KERNELS_BY_DEVICE[dev_idx]

    from torch.cuda._utils import _cuda_load_module
    from runtime.nvrtc_utils import compile_nvrtc_binary

    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(
            dev_idx, MOE_TLB_CUDA_SOURCE, b"moe_tlb_kernels.cu", use_fast_math=True
        )

        names = [
            "moe_zero_f32_kernel",
            "moe_pack_routes_kernel",
            "moe_uint4_gate_up_act_kernel",
            "moe_uint4_down_accum_kernel",
            "moe_f32_to_bf16_kernel",
            "moe_pack_routes_wina_kernel",
            "moe_pack_routes_q3_l1_l2_kernel",
            "moe_wina_gate_q4_kernel",
            "moe_wina_select_top_kernel",
            "moe_wina_up_down_q4_kernel",
            "moe_wina_gate_q3_kernel",
            "moe_wina_up_down_q3_kernel",
            "moe_wina_gate_sketch_kernel",
            "moe_wina_gate_up_down_q3_kernel",
            "moe_q3_l1_gate_up_act_kernel",
            "moe_q3_l1_down_gather_kernel",
            "moe_unpack_wina_gu_kernel",
            "moe_unpack_wina_dn_kernel",
            "moe_dequant_wina_to_bf16_kernel",
            "moe_tc_act_mul_bf16_kernel",
            "moe_repack_u4_gu_to_wina_q3_kernel",
            "moe_repack_u4_dn_to_wina_q3_kernel",
            "moe_repack_u4_gu_to_wina_q2_kernel",
            "moe_repack_u4_dn_to_wina_q2_kernel",
            "moe_quantize_x_int8_grp64_kernel",
            "moe_quantize_inter_int8_grp64_kernel",
            "moe_uint4_dp4a_gate_up_act_kernel",
            "moe_uint4_dp4a_down_accum_kernel",
            "moe_q3_l1_dp4a_gate_up_act_kernel",
            "moe_q2_l1_dp4a_gate_up_act_kernel",
            "moe_q2_l1_down_gather_kernel",
            "moe_q3_l1_mma_down_kernel",
            "moe_q3_l1_mma_gate_up_act_kernel",
            "moe_uint4_mma_gate_up_act_kernel",
            "moe_uint4_mma_down_accum_kernel",
        ]
        kd = _cuda_load_module(mod_bin, names)
        kd["moe_uint4_gate_up_act_kernel"].set_shared_memory_config(65536)
        kd["moe_uint4_down_accum_kernel"].set_shared_memory_config(65536)
        kd["moe_q3_l1_gate_up_act_kernel"].set_shared_memory_config(65536)
        kd["libcuda"] = libcuda

    _MOE_KERNELS_BY_DEVICE[dev_idx] = kd
    return kd


class PinnedZeroCopyBuffer:
    """Exact-byte `cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP)` host buffer without PyTorch power-of-2 slab waste."""

    def __init__(self, rows: int, cols: int, device: torch.device) -> None:
        import numpy as np

        self._libcuda = None
        self._host_ptr: int = 0
        self.dev_ptr: int = 0
        self.tensor: Optional[torch.Tensor] = None
        self.nbytes: int = int(rows) * int(cols)
        if self.nbytes <= 0:
            self.tensor = torch.empty((int(rows), int(cols)), dtype=torch.uint8, device="cpu")
            return

        dev_idx = 0 if device.index is None else int(device.index)
        kd = get_or_compile_moe_tlb_kernels(device)
        libcuda = kd["libcuda"]
        fn_alloc = getattr(libcuda, "cuMemHostAlloc")
        fn_alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        fn_alloc.restype = ctypes.c_int
        fn_free = getattr(libcuda, "cuMemFreeHost")
        fn_free.argtypes = [ctypes.c_void_p]
        fn_free.restype = ctypes.c_int
        fn_dptr = getattr(libcuda, "cuMemHostGetDevicePointer_v2", None) or getattr(libcuda, "cuMemHostGetDevicePointer")
        fn_dptr.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        fn_dptr.restype = ctypes.c_int

        with torch.cuda.device(dev_idx):
            hptr = ctypes.c_void_p(0)
            res = fn_alloc(ctypes.byref(hptr), ctypes.c_size_t(self.nbytes), ctypes.c_uint(0x02))
            if res != 0 or not hptr.value:
                raise RuntimeError(f"cuMemHostAlloc({self.nbytes}) failed with CUDA driver error {res}")
            dptr = ctypes.c_uint64(0)
            res2 = fn_dptr(ctypes.byref(dptr), hptr, ctypes.c_uint(0))
            if res2 != 0 or not dptr.value:
                fn_free(hptr)
                raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed with CUDA driver error {res2}")

        self._libcuda = libcuda
        self._fn_free = fn_free
        self._host_ptr = int(hptr.value)
        self.dev_ptr = int(dptr.value)
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * self.nbytes).from_address(self._host_ptr))
        self.tensor = torch.from_numpy(arr).view(int(rows), int(cols))

    def release(self) -> None:
        self.tensor = None
        self.dev_ptr = 0
        if self._host_ptr and self._libcuda is not None:
            ptr = self._host_ptr
            self._host_ptr = 0
            try:
                self._fn_free(ctypes.c_void_p(ptr))
            except Exception:
                pass

    def __del__(self) -> None:
        self.release()


def alloc_zero_copy_host_buffer(rows: int, cols: int, device: torch.device) -> PinnedZeroCopyBuffer:
    """Allocates an exact-byte device-mapped pinned host buffer (`0%` CachingHostAllocator slab waste)."""
    return PinnedZeroCopyBuffer(rows=rows, cols=cols, device=device)


def get_zero_copy_device_ptr(pinned_host_tensor: torch.Tensor, device: torch.device) -> int:
    """Maps a `pin_memory=True` host tensor into the GPU's 64-bit UVA address space (`cuMemHostGetDevicePointer_v2`)."""
    if pinned_host_tensor.numel() == 0:
        return 0
    if not pinned_host_tensor.is_pinned():
        raise ValueError("get_zero_copy_device_ptr requires a pinned CPU tensor (is_pinned() == True).")
    dev_idx = 0 if device.index is None else int(device.index)
    kd = get_or_compile_moe_tlb_kernels(device)
    libcuda = kd["libcuda"]
    fn = getattr(libcuda, "cuMemHostGetDevicePointer_v2", None) or getattr(libcuda, "cuMemHostGetDevicePointer")
    with torch.cuda.device(dev_idx):
        dev_ptr = ctypes.c_uint64(0)
        res = fn(ctypes.byref(dev_ptr), ctypes.c_void_p(pinned_host_tensor.data_ptr()), ctypes.c_uint(0))
        if res != 0:
            raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed with CUDA driver error {res}")
        return int(dev_ptr.value)


def query_available_system_ram_bytes() -> Tuple[int, int]:
    """Returns `(avail_phys_bytes, total_phys_bytes)` on Windows or Linux."""
    try:
        if hasattr(ctypes, "windll"):
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys), int(st.ullTotalPhys)
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            vals: Dict[str, int] = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    vals[parts[0].strip()] = int(parts[1].strip().split()[0]) * 1024
            host_avail = vals.get("MemAvailable", 0)
            host_total = vals.get("MemTotal", 0)

            # Respect Docker / Kubernetes cgroup v2 & v1 container memory limits on Linux/AWS
            cg_limit = 0
            cg_used = 0
            try:
                if os.path.isfile("/sys/fs/cgroup/memory.max"):
                    raw_max = open("/sys/fs/cgroup/memory.max", "r", encoding="utf-8").read().strip()
                    if raw_max.isdigit():
                        cg_limit = int(raw_max)
                        if os.path.isfile("/sys/fs/cgroup/memory.current"):
                            cg_used = int(open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8").read().strip())
                elif os.path.isfile("/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                    raw_v1 = int(
                        open("/sys/fs/cgroup/memory/memory.limit_in_bytes", "r", encoding="utf-8").read().strip()
                    )
                    if 0 < raw_v1 < (1 << 60):
                        cg_limit = raw_v1
                        if os.path.isfile("/sys/fs/cgroup/memory/memory.usage_in_bytes"):
                            cg_used = int(
                                open("/sys/fs/cgroup/memory/memory.usage_in_bytes", "r", encoding="utf-8").read().strip()
                            )
            except Exception:
                cg_limit = 0

            if 0 < cg_limit < host_total:
                cg_avail = max(0, cg_limit - cg_used)
                return min(host_avail, cg_avail), cg_limit
            return host_avail, host_total
    except Exception:
        return 0, 0


class SharedMoEWorkspace:
    """Reusable per-GPU workspace + Pinned DMA Staging Ring shared across all MoE layers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        # Pack all 6 int32 route-descriptor arrays into one contiguous GPU buffer so multi-wave prefill
        # can upload an entire 128-item wave in ONE 14 KB async H2D DMA transfer!
        # Layout in int32 elements:
        #   [0 .. 128):            active_slots    (128)
        #   [128 .. 256):          active_counts   (128)
        #   [256 .. 1280):         active_tok_ids  (1024)
        #   [1280 .. 2304):        active_pair_ids (1024)
        #   [2304 .. 2305):        num_unique      (1)
        # Total = 2305 int32s (9,220 B) + active_weights 1024 float32s (4,096 B)
        n_tp = MAX_ACTIVE_UNIQUE * MAX_FUSED_DECODE_TOKENS
        route_int_len = 2 * MAX_ACTIVE_UNIQUE + 2 * n_tp + 4
        self._route_int_buf = torch.zeros((route_int_len,), dtype=torch.int32, device=device)
        self.active_slots = self._route_int_buf[0:MAX_ACTIVE_UNIQUE]
        self.active_counts = self._route_int_buf[MAX_ACTIVE_UNIQUE : 2 * MAX_ACTIVE_UNIQUE]
        self.active_tok_ids = self._route_int_buf[2 * MAX_ACTIVE_UNIQUE : 2 * MAX_ACTIVE_UNIQUE + n_tp]
        self.active_pair_ids = self._route_int_buf[2 * MAX_ACTIVE_UNIQUE + n_tp : 2 * MAX_ACTIVE_UNIQUE + 2 * n_tp]
        self.num_unique = self._route_int_buf[2 * MAX_ACTIVE_UNIQUE + 2 * n_tp : 2 * MAX_ACTIVE_UNIQUE + 2 * n_tp + 1]
        self.active_weights = torch.zeros((n_tp,), dtype=torch.float32, device=device)

        self.pinned_route_int = torch.zeros((route_int_len,), dtype=torch.int32, device="cpu")
        self.pinned_route_w = torch.zeros((n_tp,), dtype=torch.float32, device="cpu")
        if torch.cuda.is_available() and device.type == "cuda":
            try:
                self.pinned_route_int = self.pinned_route_int.pin_memory()
                self.pinned_route_w = self.pinned_route_w.pin_memory()
            except Exception:
                pass

        self.max_d_model: int = 0
        self.max_d_ffn: int = 0
        self.max_page_bytes: int = 0
        self.inter_f32 = torch.empty((0,), dtype=torch.float32, device=device)
        self.out_f32 = torch.empty((0,), dtype=torch.float32, device=device)
        self.prefill_page_stage = torch.empty((0,), dtype=torch.uint8, device=device)
        self.prefill_wina_stage = torch.empty((0,), dtype=torch.uint8, device=device)
        self.prefill_out_f32 = torch.empty((0,), dtype=torch.float32, device=device)
        self.prefill_tc_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=device)
        self.repack_u4_scratch = torch.empty((0,), dtype=torch.uint8, device=device)

        # Compact GPU scratch buffers for `UINT4-WINA` / `UINT3-WINA` L1 & L2 Zero-Copy conditional fetch (< 1.5 MiB)
        self.wina_l1_slots = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l1_tok_ids = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l1_pair_ids = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l1_weights = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.float32, device=device)
        self.wina_num_l1 = torch.zeros((1,), dtype=torch.int32, device=device)
        self.wina_l2_slots = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l2_tok_ids = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l2_pair_ids = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.int32, device=device)
        self.wina_l2_weights = torch.zeros((MAX_ACTIVE_UNIQUE,), dtype=torch.float32, device=device)
        self.wina_num_l2 = torch.zeros((1,), dtype=torch.int32, device=device)
        self.wina_gate_act = torch.empty((0,), dtype=torch.float32, device=device)
        self.wina_scores = torch.empty((0,), dtype=torch.float32, device=device)
        self.wina_active_neurons = torch.empty((0,), dtype=torch.int32, device=device)

        # Compact static W4A8/W3A8 `dp4a` activation quantization buffers (< 1.8 MiB)
        self.x_q8_eo_buf = torch.empty((0,), dtype=torch.uint8, device=device)
        self.x_q8_nat_buf = torch.empty((0,), dtype=torch.uint8, device=device)
        self.x_scale_buf = torch.empty((0,), dtype=torch.float32, device=device)
        self.x_sum_buf = torch.empty((0,), dtype=torch.float32, device=device)
        self.inter_q8_eo_buf = torch.empty((0,), dtype=torch.uint8, device=device)
        self.inter_scale_buf = torch.empty((0,), dtype=torch.float32, device=device)
        self.inter_sum_buf = torch.empty((0,), dtype=torch.float32, device=device)

        # Shared 32-slot pinned host DMA staging ring (~56 MB on 80B) eliminating blocking pageable mmap copies!
        self.pinned_dma_stage = torch.empty((0, 0), dtype=torch.uint8, device="cpu")
        self._dma_ring_cursor: int = 0
        is_cuda = torch.cuda.is_available() and device.type == "cuda"
        self._slot_events: List[Optional[torch.cuda.Event]] = [
            torch.cuda.Event() if is_cuda else None for _ in range(DMA_STAGE_RING_SLOTS)
        ]
        self._slot_recorded: List[bool] = [False] * DMA_STAGE_RING_SLOTS
        self.version: int = 0

    def ensure_capacity(self, d_model: int, d_ffn: int, page_bytes: int = 0) -> None:
        changed = False
        if d_ffn > self.max_d_ffn:
            self.max_d_ffn = int(d_ffn)
            max_n_groups_i = (self.max_d_ffn + 63) // 64
            max_n_tiles32 = (self.max_d_ffn + 31) // 32
            n_um = MAX_ACTIVE_UNIQUE * MAX_FUSED_DECODE_TOKENS
            self.inter_f32 = torch.zeros(
                (n_um * self.max_d_ffn,),
                dtype=torch.float32,
                device=self.device,
            )
            self.inter_q8_eo_buf = torch.zeros((n_um * max_n_tiles32 * 32,), dtype=torch.uint8, device=self.device)
            self.inter_scale_buf = torch.zeros((n_um * max_n_tiles32,), dtype=torch.float32, device=self.device)
            self.inter_sum_buf = torch.zeros((n_um * max_n_groups_i,), dtype=torch.float32, device=self.device)
            self.wina_gate_act = torch.zeros((MAX_ACTIVE_UNIQUE * self.max_d_ffn,), dtype=torch.float32, device=self.device)
            self.wina_scores = torch.zeros((MAX_ACTIVE_UNIQUE * self.max_d_ffn,), dtype=torch.float32, device=self.device)
            self.wina_active_neurons = torch.zeros((MAX_ACTIVE_UNIQUE * self.max_d_ffn,), dtype=torch.int32, device=self.device)
            changed = True
        if d_model > self.max_d_model:
            self.max_d_model = int(d_model)
            max_n_groups_d = (self.max_d_model + 63) // 64
            self.out_f32 = torch.zeros(
                (MAX_FUSED_DECODE_TOKENS * MAX_MOE_TOPK * self.max_d_model,),
                dtype=torch.float32,
                device=self.device,
            )
            self.x_q8_eo_buf = torch.zeros(
                (MAX_FUSED_DECODE_TOKENS * max_n_groups_d * 64,), dtype=torch.uint8, device=self.device
            )
            self.x_q8_nat_buf = torch.zeros(
                (MAX_FUSED_DECODE_TOKENS * max_n_groups_d * 64,), dtype=torch.uint8, device=self.device
            )
            self.x_scale_buf = torch.zeros(
                (MAX_FUSED_DECODE_TOKENS * max_n_groups_d,), dtype=torch.float32, device=self.device
            )
            self.x_sum_buf = torch.zeros(
                (MAX_FUSED_DECODE_TOKENS * max_n_groups_d,), dtype=torch.float32, device=self.device
            )
            changed = True
        if page_bytes > self.max_page_bytes:
            self.max_page_bytes = int(page_bytes)
            self.repack_u4_scratch = torch.empty((self.max_page_bytes,), dtype=torch.uint8, device=self.device)
            stage_cpu = torch.empty((DMA_STAGE_RING_SLOTS, self.max_page_bytes), dtype=torch.uint8, device="cpu")
            if torch.cuda.is_available() and self.device.type == "cuda":
                try:
                    stage_cpu = stage_cpu.pin_memory()
                except Exception:
                    pass
            self.pinned_dma_stage = stage_cpu
            self._dma_ring_cursor = 0
            self._slot_recorded = [False] * DMA_STAGE_RING_SLOTS
            if int(self.prefill_page_stage.numel()) < self.max_page_bytes:
                self.prefill_page_stage = torch.empty((self.max_page_bytes,), dtype=torch.uint8, device=self.device)
        if changed:
            self.version += 1

    def ensure_prefill_capacity(self, chunk_tokens: int, top_k: int, extra_page_bytes: int = 0) -> None:
        need_out = int(chunk_tokens) * int(top_k) * int(self.max_d_model)
        if need_out > int(self.prefill_out_f32.numel()):
            self.prefill_out_f32 = torch.empty((need_out,), dtype=torch.float32, device=self.device)
        need_stage = PREFILL_STAGE_SLOTS * int(self.max_page_bytes)
        if need_stage > int(self.prefill_page_stage.numel()):
            self.prefill_page_stage = torch.empty((need_stage,), dtype=torch.uint8, device=self.device)
        if int(extra_page_bytes) > 0:
            need_wina = PREFILL_STAGE_SLOTS * int(extra_page_bytes)
            if need_wina > int(self.prefill_wina_stage.numel()):
                self.prefill_wina_stage = torch.empty((need_wina,), dtype=torch.uint8, device=self.device)

    def acquire_pinned_stage_slot(self, page_bytes: int) -> Tuple[int, torch.Tensor]:
        """Returns `(slot_idx, pinned_slice)` from the 32-slot ring, waiting if `slot_idx` H2D is still in flight."""
        idx = self._dma_ring_cursor
        if self._slot_recorded[idx] and self._slot_events[idx] is not None:
            self._slot_events[idx].synchronize()
            self._slot_recorded[idx] = False
        buf = self.pinned_dma_stage[idx, :page_bytes]
        self._dma_ring_cursor = (idx + 1) % DMA_STAGE_RING_SLOTS
        return idx, buf

    def record_stage_slot(self, slot_idx: int, stream: Optional[torch.cuda.Stream]) -> None:
        ev = self._slot_events[slot_idx]
        if ev is not None and stream is not None and not torch.cuda.is_current_stream_capturing():
            ev.record(stream)
            self._slot_recorded[slot_idx] = True

    def total_vram_bytes(self) -> int:
        total = 0
        for buf in (
            self._route_int_buf,
            self.active_weights,
            self.inter_f32,
            self.out_f32,
            self.prefill_page_stage,
            self.prefill_out_f32,
            self.x_q8_eo_buf,
            self.x_q8_nat_buf,
            self.x_scale_buf,
            self.x_sum_buf,
            self.inter_q8_eo_buf,
            self.inter_scale_buf,
            self.inter_sum_buf,
        ):
            total += int(buf.numel() * buf.element_size())
        return total


_MOE_WS_BY_DEVICE: Dict[int, SharedMoEWorkspace] = {}


def get_shared_moe_workspace(device: torch.device) -> SharedMoEWorkspace:
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx not in _MOE_WS_BY_DEVICE:
        _MOE_WS_BY_DEVICE[dev_idx] = SharedMoEWorkspace(device)
    return _MOE_WS_BY_DEVICE[dev_idx]


class MoETLBLayerLauncher:
    """Zero-allocation `ctypes` launcher binding a layer's `SparseMoETLBExperts` to `SharedMoEWorkspace`."""

    def __init__(
        self,
        device: torch.device,
        num_experts: int,
        layout: ContiguousExpertPageLayout,
        act_kind: int,
        wina_layout: Optional[WINAExpertPageLayout] = None,
        l2_wina_layout: Optional[WINAExpertPageLayout] = None,
    ) -> None:
        self.device = device
        self.num_experts = int(num_experts)
        self.layout = layout
        self.act_kind = int(act_kind)

        self._ws = get_shared_moe_workspace(device)
        self._ws.ensure_capacity(layout.d_model, layout.d_ffn, layout.page_bytes)
        self._bound_ws_version: int = -1
        self._bound_tlb_ptr: int = -1

        self._x_ptr = ctypes.c_void_p(0)
        self._topk_idx_ptr = ctypes.c_void_p(0)
        self._topk_w_ptr = ctypes.c_void_p(0)
        self._exp_to_slot_ptr = ctypes.c_void_p(0)
        self._tlb_ptr = ctypes.c_void_p(0)
        self._l2_ptr = ctypes.c_void_p(0)
        self._l2_wina_ptr = ctypes.c_void_p(0)
        self._partial_ptr = ctypes.c_void_p(0)
        self._out_bf16_ptr = ctypes.c_void_p(0)
        self._T = ctypes.c_int(1)
        self._K = ctypes.c_int(8)
        self._total_elems = ctypes.c_int(layout.d_model)
        self._zero_elems = ctypes.c_int(layout.d_model)
        self._wina_k_keep = ctypes.c_int(max(1, layout.d_ffn // 2))
        default_wina_bits = 3 if os.environ.get("TMMU_L2_WINA_BITS", "4").strip() == "3" else 4
        self.wina_layout: Optional[WINAExpertPageLayout] = (
            wina_layout
            if wina_layout is not None
            else (
                WINAExpertPageLayout.compute(layout.d_model, layout.d_ffn, bits=default_wina_bits)
                if (layout.d_model % 64 == 0)
                else None
            )
        )
        self.l2_wina_layout: Optional[WINAExpertPageLayout] = (
            l2_wina_layout if l2_wina_layout is not None else self.wina_layout
        )

        self._grid_gu_x = (layout.d_ffn + 3) // 4
        self._grid_dn_x = (layout.d_model + 3) // 4
        self._grid_gu_dp4a_x = (layout.d_ffn + 7) // 8
        self._grid_dn_dp4a_x = (layout.d_model + 15) // 16
        self._dp4a_write_nat = ctypes.c_int(0)
        self._use_rht64 = ctypes.c_int(0)
        self.dp4a_enabled: bool = os.environ.get("TMMU_MOE_DP4A", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        self.dp4a_min_m: int = max(1, int(os.environ.get("TMMU_MOE_DP4A_MIN_M", "1")))
        dev_major = torch.cuda.get_device_capability(device)[0] if (device.type == "cuda" and torch.cuda.is_available()) else 0
        self.mma_enabled: bool = (dev_major >= 8) and os.environ.get("TMMU_MOE_MMA", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        self.mma_min_m: int = max(1, int(os.environ.get("TMMU_MOE_MMA_MIN_M", "1")))
        self.q3_gu_mma_enabled: bool = os.environ.get("TMMU_MOE_Q3_GU_MMA", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        self._refs: List[Any] = []
        self._args_zero: Any = None
        self._args_pack: Any = None
        self._args_pack_wina: Any = None
        self._args_gu: Any = None
        self._args_dn: Any = None
        self._args_ep: Any = None
        self._args_quant_x: Any = None
        self._args_quant_inter: Any = None
        self._args_gu_dp4a: Any = None
        self._args_dn_dp4a: Any = None
        self._args_l1_q3_gu_dp4a: Any = None
        self._args_wina_gate: Any = None
        self._args_wina_sel: Any = None
        self._args_wina_ud: Any = None
        self._args_wina_sketch_gate: Any = None
        self._args_wina_gud: Any = None
        self._l2_sketch_A_ptr = ctypes.c_void_p(0)
        self._l2_sketch_B_ptr = ctypes.c_void_p(0)
        self._l2_sketch_dn_ptr = ctypes.c_void_p(0)
        self._l2_sketch_rank = ctypes.c_int(0)
        try:
            _l1_skip = max(0.0, float(os.environ.get("TMMU_L1_DOWN_SKIP_THRESH", "0.0").strip() or "0.0"))
        except ValueError:
            _l1_skip = 0.0
        self._l1_down_skip_thresh_default = _l1_skip
        self._l1_down_skip_thresh = ctypes.c_float(_l1_skip)
        self._kd: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_c_args(spec: List[Any], refs_sink: List[Any]) -> Any:
        arr = (ctypes.c_void_p * len(spec))()
        for i, item in enumerate(spec):
            if isinstance(item, torch.Tensor):
                p = ctypes.c_void_p(item.data_ptr())
                refs_sink.append(p)
                arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
            elif isinstance(item, (ctypes.c_void_p, ctypes.c_int, ctypes.c_float)):
                refs_sink.append(item)
                arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
            elif isinstance(item, int):
                ci = ctypes.c_int(item)
                refs_sink.append(ci)
                arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(item)}")
        return arr

    def _rebind(self, tlb_pages: torch.Tensor, expert_to_slot: torch.Tensor) -> None:
        self._ws.ensure_capacity(self.layout.d_model, self.layout.d_ffn, self.layout.page_bytes)
        self._kd = get_or_compile_moe_tlb_kernels(self.device)
        self._tlb_ptr.value = tlb_pages.data_ptr()
        self._exp_to_slot_ptr.value = expert_to_slot.data_ptr()
        self._partial_ptr.value = self._ws.out_f32.data_ptr()

        lay = self.layout
        refs: List[Any] = []
        self._args_zero = self._build_c_args([self._partial_ptr, self._zero_elems], refs)
        self._args_pack = self._build_c_args(
            [
                self._topk_idx_ptr,
                self._topk_w_ptr,
                self._exp_to_slot_ptr,
                self._ws.active_slots,
                self._ws.active_counts,
                self._ws.active_tok_ids,
                self._ws.active_pair_ids,
                self._ws.active_weights,
                self._ws.num_unique,
                self._partial_ptr,
                self._T,
                self._K,
                self.num_experts,
                lay.d_model,
            ],
            refs,
        )
        self._args_gu = self._build_c_args(
            [
                self._x_ptr,
                self._tlb_ptr,
                self._l2_ptr,
                self._ws.active_slots,
                self._ws.active_counts,
                self._ws.active_tok_ids,
                self._ws.num_unique,
                self._ws.inter_f32,
                lay.d_model,
                lay.d_ffn,
                lay.d_pad_half,
                lay.n_groups_d,
                lay.group_size,
                lay.page_bytes,
                lay.off_gu_q4,
                lay.off_gu_wmin,
                lay.off_gu_scale,
                self.act_kind,
            ],
            refs,
        )
        self._args_dn = self._build_c_args(
            [
                self._ws.inter_f32,
                self._tlb_ptr,
                self._l2_ptr,
                self._ws.active_slots,
                self._ws.active_counts,
                self._ws.active_pair_ids,
                self._ws.active_weights,
                self._ws.num_unique,
                self._partial_ptr,
                lay.d_model,
                lay.d_ffn,
                lay.i_pad_half,
                lay.n_groups_i,
                lay.group_size,
                lay.page_bytes,
                lay.off_dn_q4,
                lay.off_dn_wmin,
                lay.off_dn_scale,
            ],
            refs,
        )
        self._args_ep = self._build_c_args(
            [
                self._partial_ptr,
                self._out_bf16_ptr,
                self._total_elems,
                self._K,
                lay.d_model,
                self._use_rht64,
            ],
            refs,
        )
        self._args_quant_x = self._build_c_args(
            [
                self._x_ptr,
                self._ws.x_q8_eo_buf,
                self._ws.x_q8_nat_buf,
                self._ws.x_scale_buf,
                self._ws.x_sum_buf,
                self._T,
                lay.d_model,
                lay.n_groups_d,
                self._dp4a_write_nat,
                self._use_rht64,
            ],
            refs,
        )
        self._args_quant_inter = self._build_c_args(
            [
                self._ws.inter_f32,
                self._ws.active_counts,
                self._ws.num_unique,
                self._ws.inter_q8_eo_buf,
                self._ws.inter_scale_buf,
                self._ws.inter_sum_buf,
                lay.d_ffn,
                lay.n_groups_i,
            ],
            refs,
        )
        self._args_gu_dp4a = self._build_c_args(
            [
                self._ws.x_q8_eo_buf,
                self._ws.x_scale_buf,
                self._ws.x_sum_buf,
                self._tlb_ptr,
                self._l2_ptr,
                self._ws.active_slots,
                self._ws.active_counts,
                self._ws.active_tok_ids,
                self._ws.num_unique,
                self._ws.inter_f32,
                lay.d_ffn,
                lay.d_pad_half,
                lay.n_groups_d,
                lay.page_bytes,
                lay.off_gu_q4,
                lay.off_gu_wmin,
                lay.off_gu_scale,
                self.act_kind,
            ],
            refs,
        )
        self._args_dn_dp4a = self._build_c_args(
            [
                self._ws.inter_q8_eo_buf,
                self._ws.inter_scale_buf,
                self._ws.inter_sum_buf,
                self._tlb_ptr,
                self._l2_ptr,
                self._ws.active_slots,
                self._ws.active_counts,
                self._ws.active_pair_ids,
                self._ws.active_weights,
                self._ws.num_unique,
                self._partial_ptr,
                lay.d_model,
                lay.i_pad_half,
                lay.n_groups_i,
                lay.page_bytes,
                lay.off_dn_q4,
                lay.off_dn_wmin,
                lay.off_dn_scale,
            ],
            refs,
        )
        if self.wina_layout is not None:
            wl = self.wina_layout
            self._args_pack_wina = self._build_c_args(
                [
                    self._topk_idx_ptr,
                    self._topk_w_ptr,
                    self._exp_to_slot_ptr,
                    self._ws.active_slots,
                    self._ws.active_counts,
                    self._ws.active_tok_ids,
                    self._ws.active_pair_ids,
                    self._ws.active_weights,
                    self._ws.num_unique,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_l2_pair_ids,
                    self._ws.wina_l2_weights,
                    self._ws.wina_num_l2,
                    self._partial_ptr,
                    self._T,
                    self._K,
                    self.num_experts,
                    lay.d_model,
                ],
                refs,
            )
            l2_wl = self.l2_wina_layout if self.l2_wina_layout is not None else wl
            self._args_wina_gate = self._build_c_args(
                [
                    self._x_ptr,
                    self._l2_wina_ptr,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_num_l2,
                    self._ws.wina_gate_act,
                    self._ws.wina_scores,
                    l2_wl.d_model,
                    l2_wl.d_ffn,
                    l2_wl.n_groups_d,
                    l2_wl.row_bytes,
                    l2_wl.page_bytes,
                    l2_wl.off_gate,
                    l2_wl.off_wina_norm,
                    self.act_kind,
                ],
                refs,
            )
            self._args_wina_sel = self._build_c_args(
                [
                    self._ws.wina_scores,
                    self._ws.wina_num_l2,
                    self._ws.wina_active_neurons,
                    l2_wl.d_ffn,
                    self._wina_k_keep,
                ],
                refs,
            )
            self._args_wina_ud = self._build_c_args(
                [
                    self._x_ptr,
                    self._l2_wina_ptr,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_l2_pair_ids,
                    self._ws.wina_l2_weights,
                    self._ws.wina_num_l2,
                    self._ws.wina_gate_act,
                    self._ws.wina_active_neurons,
                    self._partial_ptr,
                    l2_wl.d_model,
                    l2_wl.d_ffn,
                    self._wina_k_keep,
                    l2_wl.n_groups_d,
                    l2_wl.row_bytes,
                    l2_wl.slab_bytes,
                    l2_wl.page_bytes,
                    l2_wl.off_slabs,
                ],
                refs,
            )
            self._args_wina_sketch_gate = self._build_c_args(
                [
                    self._x_ptr,
                    self._l2_sketch_A_ptr,
                    self._l2_sketch_B_ptr,
                    self._l2_sketch_dn_ptr,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_num_l2,
                    self._ws.wina_scores,
                    l2_wl.d_model,
                    l2_wl.d_ffn,
                    self._l2_sketch_rank,
                    self.act_kind,
                ],
                refs,
            )
            self._args_wina_gud = self._build_c_args(
                [
                    self._x_ptr,
                    self._l2_wina_ptr,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_l2_pair_ids,
                    self._ws.wina_l2_weights,
                    self._ws.wina_num_l2,
                    self._ws.wina_active_neurons,
                    self._partial_ptr,
                    l2_wl.d_model,
                    l2_wl.d_ffn,
                    self._wina_k_keep,
                    l2_wl.n_groups_d,
                    l2_wl.row_bytes,
                    l2_wl.slab_bytes,
                    l2_wl.page_bytes,
                    l2_wl.off_gate,
                    l2_wl.off_slabs,
                    self.act_kind,
                ],
                refs,
            )
            self._args_pack_q3_l1_l2 = self._build_c_args(
                [
                    self._topk_idx_ptr,
                    self._topk_w_ptr,
                    self._exp_to_slot_ptr,
                    self._ws.wina_l1_slots,
                    self._ws.wina_l1_tok_ids,
                    self._ws.wina_l1_pair_ids,
                    self._ws.wina_l1_weights,
                    self._ws.wina_num_l1,
                    self._ws.wina_l2_slots,
                    self._ws.wina_l2_tok_ids,
                    self._ws.wina_l2_pair_ids,
                    self._ws.wina_l2_weights,
                    self._ws.wina_num_l2,
                    self._partial_ptr,
                    self._T,
                    self._K,
                    self.num_experts,
                    lay.d_model,
                ],
                refs,
            )
            self._args_l1_wina_gate = self._build_c_args(
                [
                    self._x_ptr,
                    self._tlb_ptr,
                    self._ws.wina_l1_slots,
                    self._ws.wina_l1_tok_ids,
                    self._ws.wina_num_l1,
                    self._ws.wina_gate_act,
                    self._ws.wina_scores,
                    wl.d_model,
                    wl.d_ffn,
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.page_bytes,
                    wl.off_gate,
                    wl.off_wina_norm,
                    self.act_kind,
                ],
                refs,
            )
            self._args_l1_wina_ud = self._build_c_args(
                [
                    self._x_ptr,
                    self._tlb_ptr,
                    self._ws.wina_l1_slots,
                    self._ws.wina_l1_tok_ids,
                    self._ws.wina_l1_pair_ids,
                    self._ws.wina_l1_weights,
                    self._ws.wina_num_l1,
                    self._ws.wina_gate_act,
                    self._ws.wina_active_neurons,
                    self._partial_ptr,
                    wl.d_model,
                    wl.d_ffn,
                    wl.d_ffn,  # k_keep == d_ffn (100% of neurons in L1, zero pruning!)
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.slab_bytes,
                    wl.page_bytes,
                    wl.off_slabs,
                ],
                refs,
            )
            self._args_l1_q3_gu = self._build_c_args(
                [
                    self._x_ptr,
                    self._tlb_ptr,
                    self._ws.active_slots,
                    self._ws.active_counts,
                    self._ws.active_tok_ids,
                    self._ws.active_weights,
                    self._ws.num_unique,
                    self._ws.inter_f32,
                    wl.d_model,
                    wl.d_ffn,
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.slab_bytes,
                    wl.page_bytes,
                    wl.off_gate,
                    wl.off_slabs,
                    self.act_kind,
                ],
                refs,
            )
            self._args_l1_q3_dn = self._build_c_args(
                [
                    self._ws.inter_f32,
                    self._tlb_ptr,
                    self._ws.active_slots,
                    self._ws.active_counts,
                    self._ws.active_pair_ids,
                    self._ws.num_unique,
                    self._partial_ptr,
                    wl.d_model,
                    wl.d_ffn,
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.slab_bytes,
                    wl.page_bytes,
                    wl.off_slabs,
                ],
                refs,
            )
            self._args_l1_q3_dn_mma = self._build_c_args(
                [
                    self._ws.inter_f32,
                    self._tlb_ptr,
                    self._ws.active_slots,
                    self._ws.active_counts,
                    self._ws.active_pair_ids,
                    self._ws.num_unique,
                    self._partial_ptr,
                    wl.d_model,
                    wl.d_ffn,
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.slab_bytes,
                    wl.page_bytes,
                    wl.off_slabs,
                    self._l1_down_skip_thresh,
                ],
                refs,
            )
            self._args_l1_q3_gu_dp4a = self._build_c_args(
                [
                    self._ws.x_q8_nat_buf,
                    self._ws.x_scale_buf,
                    self._ws.x_sum_buf,
                    self._tlb_ptr,
                    self._ws.active_slots,
                    self._ws.active_counts,
                    self._ws.active_tok_ids,
                    self._ws.active_weights,
                    self._ws.num_unique,
                    self._ws.inter_f32,
                    wl.d_ffn,
                    wl.n_groups_d,
                    wl.row_bytes,
                    wl.slab_bytes,
                    wl.page_bytes,
                    wl.off_gate,
                    wl.off_slabs,
                    self.act_kind,
                ],
                refs,
            )
        self._refs = refs
        self._bound_ws_version = self._ws.version
        self._bound_tlb_ptr = tlb_pages.data_ptr()

    def launch(
        self,
        x_bf16: torch.Tensor,
        top_k_idx_i64: torch.Tensor,
        top_k_w_f32: torch.Tensor,
        tlb_pages: torch.Tensor,
        expert_to_slot: torch.Tensor,
        out_bf16: torch.Tensor,
        l2_zero_copy_dev_ptr: int = 0,
        l2_wina_dev_ptr: int = 0,
        wina_keep_ratio: float = 1.0,
        l1_is_wina_q3: bool = False,
        l1_is_rht64: bool = False,
        l1_is_wina_q2: bool = False,
        l2_sketch_A_ptr: int = 0,
        l2_sketch_B_ptr: int = 0,
        l2_sketch_dn_ptr: int = 0,
        l2_sketch_rank: int = 0,
        l1_down_skip_thresh: Optional[float] = None,
    ) -> None:
        T = int(x_bf16.shape[0])
        K = int(top_k_idx_i64.shape[1])
        if (
            self._kd is None
            or self._bound_ws_version != self._ws.version
            or self._bound_tlb_ptr != tlb_pages.data_ptr()
        ):
            self._rebind(tlb_pages, expert_to_slot)

        assert self._kd is not None
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_

        self._x_ptr.value = x_bf16.data_ptr()
        self._topk_idx_ptr.value = top_k_idx_i64.data_ptr()
        self._topk_w_ptr.value = top_k_w_f32.data_ptr()
        self._exp_to_slot_ptr.value = expert_to_slot.data_ptr()
        self._tlb_ptr.value = tlb_pages.data_ptr()
        self._l2_ptr.value = int(l2_zero_copy_dev_ptr)
        self._l2_wina_ptr.value = int(l2_wina_dev_ptr)
        self._l2_sketch_A_ptr.value = int(l2_sketch_A_ptr)
        self._l2_sketch_B_ptr.value = int(l2_sketch_B_ptr)
        self._l2_sketch_dn_ptr.value = int(l2_sketch_dn_ptr)
        self._l2_sketch_rank.value = int(l2_sketch_rank)
        self._l1_down_skip_thresh.value = float(
            self._l1_down_skip_thresh_default if l1_down_skip_thresh is None else l1_down_skip_thresh
        )
        use_l2_sketch = (
            int(l2_sketch_rank) > 0
            and int(l2_sketch_A_ptr) != 0
            and int(l2_sketch_B_ptr) != 0
            and int(l2_sketch_dn_ptr) != 0
        )
        self._partial_ptr.value = self._ws.out_f32.data_ptr()
        self._out_bf16_ptr.value = out_bf16.data_ptr()
        self._T.value = T
        self._K.value = K
        tot_el = T * self.layout.d_model
        self._total_elems.value = tot_el

        max_u = min(self.num_experts, T * K, MAX_ACTIVE_UNIQUE)
        smem_bytes = min(T, MAX_FUSED_DECODE_TOKENS) * 1024 * 4

        if not self.layout.is_gated:
            from runtime.nemochonk_kernels import (
                launch_2mat_q3_or_q2_dp4a_forward_cuda,
                launch_2mat_q3_or_q2_forward_cuda,
                launch_2mat_u4_up_act_cuda,
            )

            r0 = libcuda.cuLaunchKernel(
                self._kd["moe_pack_routes_kernel"].func,
                1, 1, 1, 256, 1, 1, 0, stream_h, self._args_pack, None,
            )
            if r0 != 0:
                raise RuntimeError(f"MoE 2-mat pack_routes failed: r0={r0}")
            if (l1_is_wina_q3 or l1_is_wina_q2) and self.wina_layout is not None:
                bits = 2 if l1_is_wina_q2 else 3
                eff_rht = 1 if l1_is_rht64 else 0
                self._use_rht64.value = eff_rht
                l2_ptr_eff = int(l2_wina_dev_ptr) if int(l2_wina_dev_ptr) != 0 else int(l2_zero_copy_dev_ptr)
                use_dp4a_2mat = (
                    self.dp4a_enabled
                    and (T >= self.dp4a_min_m)
                    and (T <= MAX_FUSED_DECODE_TOKENS)
                    and (self.layout.group_size == 64)
                    and (self._args_quant_x is not None)
                )
                if use_dp4a_2mat:
                    self._dp4a_write_nat.value = 1
                    grid_qx = (T * self.layout.n_groups_d + 3) // 4
                    rqx = libcuda.cuLaunchKernel(
                        self._kd["moe_quantize_x_int8_grp64_kernel"].func,
                        grid_qx, 1, 1, 128, 1, 1, 0, stream_h, self._args_quant_x, None,
                    )
                    if rqx != 0:
                        raise RuntimeError(f"MoE 2-mat quantize_x failed: rqx={rqx}")
                    launch_2mat_q3_or_q2_dp4a_forward_cuda(
                        bits=bits,
                        x_q8_nat=self._ws.x_q8_nat_buf,
                        x_scale=self._ws.x_scale_buf,
                        x_sum=self._ws.x_sum_buf,
                        tlb_pages=tlb_pages,
                        l2_dev_ptr=l2_ptr_eff,
                        top_k_weights=top_k_w_f32,
                        active_slots=self._ws.active_slots,
                        active_counts=self._ws.active_counts,
                        active_tok_ids=self._ws.active_tok_ids,
                        active_pair_ids=self._ws.active_pair_ids,
                        num_unique_ptr=self._ws.num_unique,
                        inter_f32=self._ws.inter_f32,
                        partial_f32=self._ws.out_f32,
                        wina_layout=self.wina_layout,
                        max_unique=max_u,
                    )
                else:
                    launch_2mat_q3_or_q2_forward_cuda(
                        bits=bits,
                        x_bf16=x_bf16,
                        tlb_pages=tlb_pages,
                        l2_dev_ptr=l2_ptr_eff,
                        top_k_weights=top_k_w_f32,
                        active_slots=self._ws.active_slots,
                        active_counts=self._ws.active_counts,
                        active_tok_ids=self._ws.active_tok_ids,
                        active_pair_ids=self._ws.active_pair_ids,
                        num_unique_ptr=self._ws.num_unique,
                        inter_f32=self._ws.inter_f32,
                        partial_f32=self._ws.out_f32,
                        wina_layout=self.wina_layout,
                        max_unique=max_u,
                        use_rht64=bool(eff_rht),
                    )
                grid_ep = (((tot_el >> 1) + 255) // 256) if eff_rht else ((tot_el + 255) // 256)
            else:
                self._use_rht64.value = 0
                launch_2mat_u4_up_act_cuda(
                    x_bf16=x_bf16,
                    tlb_pages=tlb_pages,
                    l2_dev_ptr=int(l2_zero_copy_dev_ptr),
                    active_slots=self._ws.active_slots,
                    active_counts=self._ws.active_counts,
                    active_tok_ids=self._ws.active_tok_ids,
                    num_unique_ptr=self._ws.num_unique,
                    inter_f32=self._ws.inter_f32,
                    layout=self.layout,
                    max_unique=max_u,
                )
                r2 = libcuda.cuLaunchKernel(
                    self._kd["moe_uint4_down_accum_kernel"].func,
                    self._grid_dn_x, max_u, 1, 128, 1, 1, smem_bytes, stream_h, self._args_dn, None,
                )
                if r2 != 0:
                    raise RuntimeError(f"MoE 2-mat uint4 down_accum failed: r2={r2}")
                grid_ep = (tot_el + 255) // 256
            r3 = libcuda.cuLaunchKernel(
                self._kd["moe_f32_to_bf16_kernel"].func,
                grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
            )
            if r3 != 0:
                raise RuntimeError(f"MoE 2-mat epilogue failed: r3={r3}")
            return
        use_dp4a = (
            self.dp4a_enabled
            and (T >= self.dp4a_min_m)
            and (T <= MAX_FUSED_DECODE_TOKENS)
            and (self.layout.group_size == 64)
        )
        use_mma = use_dp4a and self.mma_enabled and (T >= self.mma_min_m)
        use_q3_dn_mma = (T <= MAX_FUSED_DECODE_TOKENS) and self.mma_enabled
        grid_qx = (T * self.layout.n_groups_d + 3) // 4
        eff_rht64 = 1 if (
            l1_is_rht64
            and (
                (l1_is_wina_q3 and self.wina_layout is not None and self.wina_layout.bits == 3)
                or (l1_is_wina_q2 and self.wina_layout is not None and self.wina_layout.bits == 2)
            )
            and use_dp4a
            and self._args_l1_q3_gu_dp4a is not None
            and l2_wina_dev_ptr == 0
        ) else 0
        self._use_rht64.value = eff_rht64

        if l1_is_wina_q2 and self.wina_layout is not None and self.wina_layout.bits == 2:
            max_pairs = min(T * K, MAX_ACTIVE_UNIQUE)
            r0 = libcuda.cuLaunchKernel(
                self._kd["moe_pack_routes_wina_kernel"].func,
                1, 1, 1, 256, 1, 1, 0, stream_h, self._args_pack_wina, None,
            )
            self._dp4a_write_nat.value = 1
            rqx = libcuda.cuLaunchKernel(
                self._kd["moe_quantize_x_int8_grp64_kernel"].func,
                grid_qx, 1, 1, 128, 1, 1, 0, stream_h, self._args_quant_x, None,
            )
            rl1_g = libcuda.cuLaunchKernel(
                self._kd["moe_q2_l1_dp4a_gate_up_act_kernel"].func,
                (self.wina_layout.d_ffn + 7) // 8, max_u, 1, 256, 1, 1, 0, stream_h, self._args_l1_q3_gu_dp4a, None,
            )
            rl1_u = libcuda.cuLaunchKernel(
                self._kd["moe_q2_l1_down_gather_kernel"].func,
                self.wina_layout.n_groups_d, max_u, 1, 256, 1, 1, 0, stream_h, self._args_l1_q3_dn, None,
            )
            rw0 = rw1 = rw2 = 0
            if l2_wina_dev_ptr != 0:
                l2_wl = self.l2_wina_layout if self.l2_wina_layout is not None else self.wina_layout
                l2_is_q3 = l2_wl.bits == 3
                k_keep = max(1, min(self.layout.d_ffn, int(round(self.layout.d_ffn * float(wina_keep_ratio)))))
                self._wina_k_keep.value = k_keep
                if use_l2_sketch and l2_is_q3 and k_keep < self.layout.d_ffn:
                    rw0 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_sketch_kernel"].func,
                        1, max_pairs, 1, 256, 1, 1, 0, stream_h, self._args_wina_sketch_gate, None,
                    )
                    rw1 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_select_top_kernel"].func,
                        max_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                    )
                    rw2 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_up_down_q3_kernel"].func,
                        (k_keep + 3) // 4, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gud, None,
                    )
                else:
                    rw0 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_q3_kernel" if l2_is_q3 else "moe_wina_gate_q4_kernel"].func,
                        self._grid_gu_x, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gate, None,
                    )
                    if k_keep < self.layout.d_ffn:
                        rw1 = libcuda.cuLaunchKernel(
                            self._kd["moe_wina_select_top_kernel"].func,
                            max_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                        )
                    rw2 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_up_down_q3_kernel" if l2_is_q3 else "moe_wina_up_down_q4_kernel"].func,
                        (k_keep + 3) // 4, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_ud, None,
                    )
            grid_ep = (((tot_el >> 1) + 255) // 256) if eff_rht64 else ((tot_el + 255) // 256)
            r3 = libcuda.cuLaunchKernel(
                self._kd["moe_f32_to_bf16_kernel"].func,
                grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
            )
            if (r0 | rqx | rl1_g | rl1_u | rw0 | rw1 | rw2 | r3) != 0:
                raise RuntimeError(
                    f"MoE INT2-L1 kernel launch failed: r=({r0},{rqx},{rl1_g},{rl1_u},{rw0},{rw1},{rw2},{r3})"
                )
            return

        if l1_is_wina_q3 and self.wina_layout is not None and self.wina_layout.bits == 3:
            max_pairs = min(T * K, MAX_ACTIVE_UNIQUE)
            r0 = libcuda.cuLaunchKernel(
                self._kd["moe_pack_routes_wina_kernel"].func,
                1, 1, 1, 256, 1, 1, 0, stream_h, self._args_pack_wina, None,
            )
            rqx = 0
            if use_dp4a and self._args_l1_q3_gu_dp4a is not None:
                self._dp4a_write_nat.value = 1
                rqx = libcuda.cuLaunchKernel(
                    self._kd["moe_quantize_x_int8_grp64_kernel"].func,
                    grid_qx, 1, 1, 128, 1, 1, 0, stream_h, self._args_quant_x, None,
                )
                if use_mma and self.q3_gu_mma_enabled:
                    rl1_g = libcuda.cuLaunchKernel(
                        self._kd["moe_q3_l1_mma_gate_up_act_kernel"].func,
                        (self.wina_layout.d_ffn + 7) // 8, max_u, 1, 128, 1, 1, 0, stream_h, self._args_l1_q3_gu_dp4a, None,
                    )
                else:
                    rl1_g = libcuda.cuLaunchKernel(
                        self._kd["moe_q3_l1_dp4a_gate_up_act_kernel"].func,
                        (self.wina_layout.d_ffn + 7) // 8, max_u, 1, 256, 1, 1, 0, stream_h, self._args_l1_q3_gu_dp4a, None,
                    )
            else:
                # L1 VRAM hits (`slot >= 0`) run SMEM-cached + 8-warp Split-K zero-atomic UINT3 kernels
                rl1_g = libcuda.cuLaunchKernel(
                    self._kd["moe_q3_l1_gate_up_act_kernel"].func,
                    (self.wina_layout.d_ffn + 7) // 8, max_u, 1, 256, 1, 1, smem_bytes, stream_h, self._args_l1_q3_gu, None,
                )
            rqi_q3 = 0
            if use_q3_dn_mma:
                rl1_u = libcuda.cuLaunchKernel(
                    self._kd["moe_q3_l1_mma_down_kernel"].func,
                    self.wina_layout.n_groups_d, max_u, 1, 128, 1, 1, 0, stream_h, self._args_l1_q3_dn_mma, None,
                )
            else:
                rl1_u = libcuda.cuLaunchKernel(
                    self._kd["moe_q3_l1_down_gather_kernel"].func,
                    self.wina_layout.n_groups_d, max_u, 1, 256, 1, 1, 0, stream_h, self._args_l1_q3_dn, None,
                )
            rw0 = rw1 = rw2 = 0
            if l2_wina_dev_ptr != 0:
                l2_wl = self.l2_wina_layout if self.l2_wina_layout is not None else self.wina_layout
                l2_is_q3 = l2_wl.bits == 3
                k_keep = max(1, min(self.layout.d_ffn, int(round(self.layout.d_ffn * float(wina_keep_ratio)))))
                self._wina_k_keep.value = k_keep
                if use_l2_sketch and l2_is_q3 and k_keep < self.layout.d_ffn:
                    rw0 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_sketch_kernel"].func,
                        1, max_pairs, 1, 256, 1, 1, 0, stream_h, self._args_wina_sketch_gate, None,
                    )
                    rw1 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_select_top_kernel"].func,
                        max_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                    )
                    rw2 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_up_down_q3_kernel"].func,
                        (k_keep + 3) // 4, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gud, None,
                    )
                else:
                    rw0 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_gate_q3_kernel" if l2_is_q3 else "moe_wina_gate_q4_kernel"].func,
                        self._grid_gu_x, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gate, None,
                    )
                    if k_keep < self.layout.d_ffn:
                        rw1 = libcuda.cuLaunchKernel(
                            self._kd["moe_wina_select_top_kernel"].func,
                            max_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                        )
                    rw2 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_up_down_q3_kernel" if l2_is_q3 else "moe_wina_up_down_q4_kernel"].func,
                        (k_keep + 3) // 4, max_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_ud, None,
                    )
            grid_ep = (((tot_el >> 1) + 255) // 256) if eff_rht64 else ((tot_el + 255) // 256)
            r3 = libcuda.cuLaunchKernel(
                self._kd["moe_f32_to_bf16_kernel"].func,
                grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
            )
            if (r0 | rqx | rl1_g | rqi_q3 | rl1_u | rw0 | rw1 | rw2 | r3) != 0:
                raise RuntimeError(
                    f"MoE INT3-L1 kernel launch failed: r=({r0},{rqx},{rl1_g},{rqi_q3},{rl1_u},{rw0},{rw1},{rw2},{r3})"
                )
            return

        use_wina = (
            l2_wina_dev_ptr != 0
            and self.wina_layout is not None
            and self._args_pack_wina is not None
            and (0.0 < float(wina_keep_ratio) < 1.0 or l2_zero_copy_dev_ptr == 0)
        )

        if use_wina:
            k_keep = max(1, min(self.layout.d_ffn, int(round(self.layout.d_ffn * float(wina_keep_ratio)))))
            self._wina_k_keep.value = k_keep
            max_l2_pairs = min(T * K, MAX_ACTIVE_UNIQUE)

            r0 = libcuda.cuLaunchKernel(
                self._kd["moe_pack_routes_wina_kernel"].func,
                1, 1, 1, 256, 1, 1, 0, stream_h, self._args_pack_wina, None,
            )
            rqx = rqi = 0
            if use_dp4a:
                self._dp4a_write_nat.value = 0
                rqx = libcuda.cuLaunchKernel(
                    self._kd["moe_quantize_x_int8_grp64_kernel"].func,
                    grid_qx, 1, 1, 128, 1, 1, 0, stream_h, self._args_quant_x, None,
                )
                gu_fn = self._kd["moe_uint4_mma_gate_up_act_kernel" if use_mma else "moe_uint4_dp4a_gate_up_act_kernel"].func
                dn_fn = self._kd["moe_uint4_mma_down_accum_kernel" if use_mma else "moe_uint4_dp4a_down_accum_kernel"].func
                blk_gu_dn = 128 if use_mma else 256
                r1 = libcuda.cuLaunchKernel(
                    gu_fn,
                    self._grid_gu_dp4a_x, max_u, 1, blk_gu_dn, 1, 1, 0, stream_h, self._args_gu_dp4a, None,
                )
                rqi = libcuda.cuLaunchKernel(
                    self._kd["moe_quantize_inter_int8_grp64_kernel"].func,
                    self.layout.n_groups_i, max_u, 1, 128, 1, 1, 0, stream_h, self._args_quant_inter, None,
                )
                r2 = libcuda.cuLaunchKernel(
                    dn_fn,
                    self._grid_dn_dp4a_x, max_u, 1, blk_gu_dn, 1, 1, 0, stream_h, self._args_dn_dp4a, None,
                )
            else:
                # L1 VRAM hits (`slot >= 0`) run exact UINT4 kernels
                r1 = libcuda.cuLaunchKernel(
                    self._kd["moe_uint4_gate_up_act_kernel"].func,
                    self._grid_gu_x, max_u, 1, 128, 1, 1, smem_bytes, stream_h, self._args_gu, None,
                )
                r2 = libcuda.cuLaunchKernel(
                    self._kd["moe_uint4_down_accum_kernel"].func,
                    self._grid_dn_x, max_u, 1, 128, 1, 1, smem_bytes, stream_h, self._args_dn, None,
                )
            # L2 Zero-Copy hits (`slot <= -2`) run Gate-First `UINT4-WINA` or `UINT3-WINA` conditional fetch
            is_q3 = self.wina_layout.bits == 3
            if use_l2_sketch and is_q3 and k_keep < self.layout.d_ffn:
                rw0 = libcuda.cuLaunchKernel(
                    self._kd["moe_wina_gate_sketch_kernel"].func,
                    1, max_l2_pairs, 1, 256, 1, 1, 0, stream_h, self._args_wina_sketch_gate, None,
                )
                rw1 = libcuda.cuLaunchKernel(
                    self._kd["moe_wina_select_top_kernel"].func,
                    max_l2_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                )
                rw2 = libcuda.cuLaunchKernel(
                    self._kd["moe_wina_gate_up_down_q3_kernel"].func,
                    (k_keep + 3) // 4, max_l2_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gud, None,
                )
            else:
                gate_k_name = "moe_wina_gate_q3_kernel" if is_q3 else "moe_wina_gate_q4_kernel"
                ud_k_name = "moe_wina_up_down_q3_kernel" if is_q3 else "moe_wina_up_down_q4_kernel"
                rw0 = libcuda.cuLaunchKernel(
                    self._kd[gate_k_name].func,
                    self._grid_gu_x, max_l2_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_gate, None,
                )
                rw1 = 0
                if k_keep < self.layout.d_ffn:
                    rw1 = libcuda.cuLaunchKernel(
                        self._kd["moe_wina_select_top_kernel"].func,
                        max_l2_pairs, 1, 1, 256, 1, 1, 0, stream_h, self._args_wina_sel, None,
                    )
                rw2 = libcuda.cuLaunchKernel(
                    self._kd[ud_k_name].func,
                    (k_keep + 3) // 4, max_l2_pairs, 1, 128, 1, 1, 0, stream_h, self._args_wina_ud, None,
                )
            grid_ep = (((tot_el >> 1) + 255) // 256) if eff_rht64 else ((tot_el + 255) // 256)
            r3 = libcuda.cuLaunchKernel(
                self._kd["moe_f32_to_bf16_kernel"].func,
                grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
            )
            if (r0 | rqx | r1 | rqi | r2 | rw0 | rw1 | rw2 | r3) != 0:
                raise RuntimeError(
                    f"MoE WINA kernel launch failed: r=({r0},{rqx},{r1},{rqi},{r2},{rw0},{rw1},{rw2},{r3})"
                )
            return

        r0 = libcuda.cuLaunchKernel(
            self._kd["moe_pack_routes_kernel"].func,
            1, 1, 1, 256, 1, 1, 0, stream_h, self._args_pack, None,
        )
        rqx = rqi = 0
        if use_dp4a:
            self._dp4a_write_nat.value = 0
            rqx = libcuda.cuLaunchKernel(
                self._kd["moe_quantize_x_int8_grp64_kernel"].func,
                grid_qx, 1, 1, 128, 1, 1, 0, stream_h, self._args_quant_x, None,
            )
            gu_fn = self._kd["moe_uint4_mma_gate_up_act_kernel" if use_mma else "moe_uint4_dp4a_gate_up_act_kernel"].func
            dn_fn = self._kd["moe_uint4_mma_down_accum_kernel" if use_mma else "moe_uint4_dp4a_down_accum_kernel"].func
            blk_gu_dn = 128 if use_mma else 256
            r1 = libcuda.cuLaunchKernel(
                gu_fn,
                self._grid_gu_dp4a_x, max_u, 1, blk_gu_dn, 1, 1, 0, stream_h, self._args_gu_dp4a, None,
            )
            rqi = libcuda.cuLaunchKernel(
                self._kd["moe_quantize_inter_int8_grp64_kernel"].func,
                self.layout.n_groups_i, max_u, 1, 128, 1, 1, 0, stream_h, self._args_quant_inter, None,
            )
            r2 = libcuda.cuLaunchKernel(
                dn_fn,
                self._grid_dn_dp4a_x, max_u, 1, blk_gu_dn, 1, 1, 0, stream_h, self._args_dn_dp4a, None,
            )
        else:
            r1 = libcuda.cuLaunchKernel(
                self._kd["moe_uint4_gate_up_act_kernel"].func,
                self._grid_gu_x, max_u, 1, 128, 1, 1, smem_bytes, stream_h, self._args_gu, None,
            )
            r2 = libcuda.cuLaunchKernel(
                self._kd["moe_uint4_down_accum_kernel"].func,
                self._grid_dn_x, max_u, 1, 128, 1, 1, smem_bytes, stream_h, self._args_dn, None,
            )
        grid_ep = (tot_el + 255) // 256
        r3 = libcuda.cuLaunchKernel(
            self._kd["moe_f32_to_bf16_kernel"].func,
            grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
        )
        if (r0 | rqx | r1 | rqi | r2 | r3) != 0:
            raise RuntimeError(f"MoE TLB kernel launch failed: r=({r0}, {rqx}, {r1}, {rqi}, {r2}, {r3})")

    def launch_wave_items(
        self,
        x_bf16: torch.Tensor,
        tlb_pages_ptr: int,
        l2_zero_copy_dev_ptr: int,
        partial_f32_ptr: int,
        num_items: int,
        max_m_in_wave: int,
    ) -> None:
        """Launches `moe_uint4_gate_up_act_kernel` + `moe_uint4_down_accum_kernel` for a pre-packed wave (`<= 128`)."""
        if num_items <= 0:
            return
        assert self._kd is not None
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_

        self._x_ptr.value = x_bf16.data_ptr()
        self._tlb_ptr.value = int(tlb_pages_ptr)
        self._l2_ptr.value = int(l2_zero_copy_dev_ptr)
        self._partial_ptr.value = int(partial_f32_ptr)
        smem_bytes = max(1, min(int(max_m_in_wave), MAX_FUSED_DECODE_TOKENS)) * 1024 * 4

        if not self.layout.is_gated:
            from runtime.nemochonk_kernels import launch_2mat_u4_up_act_cuda

            tlb_dummy = torch.empty((0,), dtype=torch.uint8, device=self.device)
            # Launch 2-matrix up_act directly using raw pointers via wrapper tensor view
            # Note: launch_wave_items passes tlb_pages_ptr; construct direct ctypes call
            from runtime.nemochonk_kernels import _get_nemochonk_kernels, _launch

            cu, funcs = _get_nemochonk_kernels(self.device)
            grid_x = (self.layout.d_ffn + 7) // 8
            args_up = [
                ctypes.c_uint64(x_bf16.data_ptr()),
                ctypes.c_uint64(int(tlb_pages_ptr)),
                ctypes.c_uint64(int(l2_zero_copy_dev_ptr)),
                ctypes.c_uint64(self._ws.active_slots.data_ptr()),
                ctypes.c_uint64(self._ws.active_counts.data_ptr()),
                ctypes.c_uint64(self._ws.active_tok_ids.data_ptr()),
                ctypes.c_uint64(self._ws.num_unique.data_ptr()),
                ctypes.c_uint64(self._ws.inter_f32.data_ptr()),
                ctypes.c_int32(self.layout.d_model),
                ctypes.c_int32(self.layout.d_ffn),
                ctypes.c_int32(self.layout.d_pad_half),
                ctypes.c_int32(self.layout.n_groups_d),
                ctypes.c_int32(self.layout.group_size),
                ctypes.c_int32(self.layout.page_bytes),
                ctypes.c_int32(self.layout.off_gu_q4),
                ctypes.c_int32(self.layout.off_gu_wmin),
                ctypes.c_int32(self.layout.off_gu_scale),
            ]
            _launch(cu, funcs["moe_2mat_u4_up_act_kernel"], (grid_x, int(num_items), 1), (256, 1, 1), args_up, stream_h)
            r2 = libcuda.cuLaunchKernel(
                self._kd["moe_uint4_down_accum_kernel"].func,
                self._grid_dn_x, int(num_items), 1, 128, 1, 1, smem_bytes, stream_h, self._args_dn, None,
            )
            if r2 != 0:
                raise RuntimeError(f"MoE 2-mat wave down_accum failed: r2={r2}")
            return

        r1 = libcuda.cuLaunchKernel(
            self._kd["moe_uint4_gate_up_act_kernel"].func,
            self._grid_gu_x, int(num_items), 1, 128, 1, 1, smem_bytes, stream_h, self._args_gu, None,
        )
        r2 = libcuda.cuLaunchKernel(
            self._kd["moe_uint4_down_accum_kernel"].func,
            self._grid_dn_x, int(num_items), 1, 128, 1, 1, smem_bytes, stream_h, self._args_dn, None,
        )
        if (r1 | r2) != 0:
            raise RuntimeError(f"MoE wave kernel launch failed: r=({r1}, {r2})")

    def launch_wina_wave_pairs(
        self,
        x_bf16: torch.Tensor,
        wina_pages_ptr: int,
        partial_f32_ptr: int,
        slots_list: List[int],
        tok_ids_list: List[int],
        pair_ids_list: List[int],
        weights_list: List[float],
    ) -> None:
        """Executes up to `128` `(slot, tok_id, pair_id, weight)` routes against VRAM-staged or Zero-Copy WINA pages (`k_keep = d_ffn`)."""
        n_p = len(slots_list)
        if n_p <= 0 or self.wina_layout is None:
            return
        assert self._kd is not None and n_p <= MAX_ACTIVE_UNIQUE
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_
        wl = self.wina_layout

        self._ws.wina_l2_slots[:n_p].copy_(torch.tensor(slots_list, dtype=torch.int32))
        self._ws.wina_l2_tok_ids[:n_p].copy_(torch.tensor(tok_ids_list, dtype=torch.int32))
        self._ws.wina_l2_pair_ids[:n_p].copy_(torch.tensor(pair_ids_list, dtype=torch.int32))
        self._ws.wina_l2_weights[:n_p].copy_(torch.tensor(weights_list, dtype=torch.float32))
        self._ws.wina_num_l2.fill_(n_p)

        self._x_ptr.value = x_bf16.data_ptr()
        self._l2_wina_ptr.value = int(wina_pages_ptr)
        self._partial_ptr.value = int(partial_f32_ptr)
        self._wina_k_keep.value = wl.d_ffn

        is_q3 = wl.bits == 3
        gate_k_name = "moe_wina_gate_q3_kernel" if is_q3 else "moe_wina_gate_q4_kernel"
        ud_k_name = "moe_wina_up_down_q3_kernel" if is_q3 else "moe_wina_up_down_q4_kernel"
        rw0 = libcuda.cuLaunchKernel(
            self._kd[gate_k_name].func,
            self._grid_gu_x, n_p, 1, 128, 1, 1, 0, stream_h, self._args_wina_gate, None,
        )
        rw2 = libcuda.cuLaunchKernel(
            self._kd[ud_k_name].func,
            (wl.d_ffn + 3) // 4, n_p, 1, 128, 1, 1, 0, stream_h, self._args_wina_ud, None,
        )
        if (rw0 | rw2) != 0:
            raise RuntimeError(f"MoE WINA prefill wave launch failed: r=({rw0}, {rw2})")

    def launch_unpack_wina_pages(
        self,
        wina_src_ptr: int,
        u4_dst_ptr: int,
        num_pages: int,
        src_slots: Optional[List[int]] = None,
    ) -> None:
        """Unpacks `num_pages` staged or direct-L1 `UINT3/4-WINA` pages into `ContiguousExpertPageLayout` on GPU in ~90 us."""
        n_pg = int(num_pages)
        if n_pg <= 0 or self.wina_layout is None:
            return
        assert self._kd is not None and self.layout.group_size == 64
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_
        wl = self.wina_layout
        lay = self.layout

        slot_ptr_val = 0
        if src_slots is not None:
            self._ws.wina_l2_slots[:n_pg].copy_(torch.tensor(src_slots, dtype=torch.int32), non_blocking=True)
            slot_ptr_val = int(self._ws.wina_l2_slots.data_ptr())

        refs_gu: List[Any] = []
        args_gu = self._build_c_args(
            [
                ctypes.c_void_p(int(wina_src_ptr)),
                ctypes.c_void_p(int(u4_dst_ptr)),
                ctypes.c_void_p(slot_ptr_val),
                n_pg,
                lay.d_ffn,
                wl.n_groups_d,
                lay.d_pad_half,
                wl.bits,
                wl.row_bytes,
                wl.slab_bytes,
                wl.page_bytes,
                wl.off_gate,
                wl.off_slabs,
                lay.page_bytes,
                lay.off_gu_q4,
                lay.off_gu_wmin,
                lay.off_gu_scale,
            ],
            refs_gu,
        )
        total_rg = (2 * lay.d_ffn) * wl.n_groups_d
        grid_gu = (total_rg + 127) // 128
        r0 = libcuda.cuLaunchKernel(
            self._kd["moe_unpack_wina_gu_kernel"].func,
            grid_gu, n_pg, 1, 128, 1, 1, 0, stream_h, args_gu, None,
        )

        refs_dn: List[Any] = []
        args_dn = self._build_c_args(
            [
                ctypes.c_void_p(int(wina_src_ptr)),
                ctypes.c_void_p(int(u4_dst_ptr)),
                ctypes.c_void_p(slot_ptr_val),
                n_pg,
                lay.d_model,
                lay.d_ffn,
                wl.n_groups_d,
                lay.n_groups_i,
                lay.i_pad_half,
                wl.bits,
                wl.row_bytes,
                wl.slab_bytes,
                wl.page_bytes,
                wl.off_slabs,
                lay.page_bytes,
                lay.off_dn_q4,
                lay.off_dn_wmin,
                lay.off_dn_scale,
            ],
            refs_dn,
        )
        grid_dn = wl.n_groups_d * lay.n_groups_i
        r1 = libcuda.cuLaunchKernel(
            self._kd["moe_unpack_wina_dn_kernel"].func,
            grid_dn, n_pg, 1, 64, 1, 1, 0, stream_h, args_dn, None,
        )
        if (r0 | r1) != 0:
            raise RuntimeError(f"moe_unpack_wina_pages failed: r=({r0}, {r1})")

    def launch_dequant_wina_to_bf16(
        self,
        wina_src_ptr: int,
        gu_bf16_ptr: int,
        dn_bf16_ptr: int,
        num_pages: int,
        src_slots: Optional[List[int]] = None,
        src_slots_gpu_ptr: int = 0,
        use_rht64: bool = False,
        wina_layout_override: Optional[WINAExpertPageLayout] = None,
    ) -> None:
        """Dequantizes `num_pages` WINA (`UINT2`/`UINT3`/`UINT4`) pages directly into `BF16` `[B_e, 2*d_ffn, d_model]` & `[B_e, d_ffn, d_model]`."""
        n_pg = int(num_pages)
        wl = wina_layout_override if wina_layout_override is not None else self.wina_layout
        if n_pg <= 0 or wl is None:
            return
        assert self._kd is not None and self.layout.group_size == 64
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_
        lay = self.layout

        slot_ptr_val = int(src_slots_gpu_ptr)
        if slot_ptr_val == 0 and src_slots is not None:
            self._ws.pinned_route_int[:n_pg].copy_(torch.tensor(src_slots, dtype=torch.int32))
            self._ws.wina_l2_slots[:n_pg].copy_(self._ws.pinned_route_int[:n_pg], non_blocking=True)
            slot_ptr_val = int(self._ws.wina_l2_slots.data_ptr())

        refs_dq: List[Any] = []
        args_dq = self._build_c_args(
            [
                ctypes.c_void_p(int(wina_src_ptr)),
                ctypes.c_void_p(slot_ptr_val),
                ctypes.c_void_p(int(gu_bf16_ptr)),
                ctypes.c_void_p(int(dn_bf16_ptr)),
                n_pg,
                lay.d_model,
                lay.d_ffn,
                wl.n_groups_d,
                wl.bits,
                wl.row_bytes,
                wl.slab_bytes,
                wl.page_bytes,
                wl.off_gate,
                wl.off_slabs,
                1 if (use_rht64 and wl.bits in (2, 3)) else 0,
            ],
            refs_dq,
        )
        total_rg = (3 * lay.d_ffn) * wl.n_groups_d
        grid_dq = (total_rg + 127) // 128
        rdq = libcuda.cuLaunchKernel(
            self._kd["moe_dequant_wina_to_bf16_kernel"].func,
            grid_dq, n_pg, 1, 128, 1, 1, 0, stream_h, args_dq, None,
        )
        if rdq != 0:
            raise RuntimeError(f"moe_dequant_wina_to_bf16_kernel failed: r={rdq}")

    def launch_tc_act_mul_bf16(
        self,
        gu_out: torch.Tensor,
        w_2d: torch.Tensor,
        act_out: torch.Tensor,
    ) -> None:
        """Fuses `(act_fn(gate) * up * router_w).to(bf16)` in 1 NVRTC launch for Tensor-Core prefill."""
        assert self._kd is not None
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_
        total_bm = int(w_2d.numel())
        d_ffn = self.layout.d_ffn
        total = total_bm * d_ffn
        if total <= 0:
            return
        refs_a: List[Any] = []
        args_a = self._build_c_args([gu_out, w_2d, act_out, total_bm, d_ffn, self.act_kind], refs_a)
        grid_a = (total + 255) // 256
        ra = libcuda.cuLaunchKernel(
            self._kd["moe_tc_act_mul_bf16_kernel"].func,
            grid_a, 1, 1, 256, 1, 1, 0, stream_h, args_a, None,
        )
        if ra != 0:
            raise RuntimeError(f"moe_tc_act_mul_bf16_kernel failed: r={ra}")

    def launch_zero_and_epilogue(
        self,
        partial_f32_ptr: int,
        out_bf16: Optional[torch.Tensor],
        T_chunk: int,
        K: int,
        mode: str,
    ) -> None:
        """Executes `zero` (`partial_f32`) or `epilogue` (`partial_f32 -> out_bf16`) for grouped prefill."""
        assert self._kd is not None
        libcuda = self._kd["libcuda"]
        stream_h = torch.cuda.current_stream(self.device)._as_parameter_
        self._partial_ptr.value = int(partial_f32_ptr)
        if mode == "zero":
            n_zero = int(T_chunk) * int(K) * self.layout.d_model
            self._zero_elems.value = n_zero
            grid_z = (n_zero + 255) // 256
            rz = libcuda.cuLaunchKernel(
                self._kd["moe_zero_f32_kernel"].func,
                grid_z, 1, 1, 256, 1, 1, 0, stream_h, self._args_zero, None,
            )
            if rz != 0:
                raise RuntimeError(f"moe_zero_f32_kernel failed: {rz}")
        else:
            assert out_bf16 is not None
            tot_el = int(T_chunk) * self.layout.d_model
            self._out_bf16_ptr.value = out_bf16.data_ptr()
            self._total_elems.value = tot_el
            self._K.value = int(K)
            self._use_rht64.value = 0
            grid_ep = (tot_el + 255) // 256
            re = libcuda.cuLaunchKernel(
                self._kd["moe_f32_to_bf16_kernel"].func,
                grid_ep, 1, 1, 256, 1, 1, 0, stream_h, self._args_ep, None,
            )
            if re != 0:
                raise RuntimeError(f"moe_f32_to_bf16_kernel failed: {re}")


def launch_repack_u4_page_to_wina_q3_cuda(
    src_u4_gpu: torch.Tensor,
    dst_wina_gpu: torch.Tensor,
    layout: ContiguousExpertPageLayout,
    wina_layout: WINAExpertPageLayout,
    stream: Optional[torch.cuda.Stream] = None,
    use_rht64: bool = False,
) -> None:
    """Zero-alloc fused CUDA repack from `ContiguousExpertPageLayout` (INT4, gs=64) -> `WINAExpertPageLayout(bits=3)` (`~8 us`)."""
    assert layout.group_size == 64 and wina_layout.bits == 3
    dev = dst_wina_gpu.device
    kd = get_or_compile_moe_tlb_kernels(dev)
    libcuda = kd["libcuda"]
    eff_s = stream if stream is not None else torch.cuda.current_stream(dev)
    stream_h = eff_s._as_parameter_

    p_src = ctypes.c_void_p(int(src_u4_gpu.data_ptr()))
    p_dst = ctypes.c_void_p(int(dst_wina_gpu.data_ptr()))

    c_dffn = ctypes.c_int(layout.d_ffn)
    c_dph = ctypes.c_int(layout.d_pad_half)
    c_ngd = ctypes.c_int(wina_layout.n_groups_d)
    c_ogq = ctypes.c_int(layout.off_gu_q4)
    c_ogm = ctypes.c_int(layout.off_gu_wmin)
    c_ogs = ctypes.c_int(layout.off_gu_scale)
    c_ogate = ctypes.c_int(wina_layout.off_gate)
    c_oslab = ctypes.c_int(wina_layout.off_slabs)
    c_rowb = ctypes.c_int(wina_layout.row_bytes)
    c_slabb = ctypes.c_int(wina_layout.slab_bytes)
    c_rht = ctypes.c_int(1 if use_rht64 else 0)

    args_gu = (ctypes.c_void_p * 13)(
        ctypes.cast(ctypes.byref(p_src), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dph), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngd), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogq), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogs), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogate), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oslab), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rowb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_slabb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rht), ctypes.c_void_p),
    )
    r0 = libcuda.cuLaunchKernel(
        kd["moe_repack_u4_gu_to_wina_q3_kernel"].func,
        wina_layout.n_groups_d, 2 * layout.d_ffn, 1, 64, 1, 1, 0, stream_h, args_gu, None,
    )

    c_dm = ctypes.c_int(layout.d_model)
    c_iph = ctypes.c_int(layout.i_pad_half)
    c_ngi = ctypes.c_int(layout.n_groups_i)
    c_odq = ctypes.c_int(layout.off_dn_q4)
    c_odm = ctypes.c_int(layout.off_dn_wmin)
    c_ods = ctypes.c_int(layout.off_dn_scale)
    c_own = ctypes.c_int(wina_layout.off_wina_norm)

    args_dn = (ctypes.c_void_p * 15)(
        ctypes.cast(ctypes.byref(p_src), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_iph), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngi), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngd), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_odq), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_odm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ods), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_own), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oslab), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rowb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_slabb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rht), ctypes.c_void_p),
    )
    r1 = libcuda.cuLaunchKernel(
        kd["moe_repack_u4_dn_to_wina_q3_kernel"].func,
        layout.d_ffn, 1, 1, 64, 1, 1, 0, stream_h, args_dn, None,
    )
    if (r0 | r1) != 0:
        raise RuntimeError(f"launch_repack_u4_page_to_wina_q3_cuda failed: r=({r0}, {r1})")


def launch_repack_u4_page_to_wina_q2_cuda(
    src_u4_gpu: torch.Tensor,
    dst_wina_gpu: torch.Tensor,
    layout: ContiguousExpertPageLayout,
    wina_layout: WINAExpertPageLayout,
    stream: Optional[torch.cuda.Stream] = None,
    use_rht64: bool = False,
) -> None:
    """Zero-alloc fused CUDA repack from `ContiguousExpertPageLayout` (INT4, gs=64) -> `WINAExpertPageLayout(bits=2)` (`~7 us`)."""
    assert layout.group_size == 64 and wina_layout.bits == 2
    dev = dst_wina_gpu.device
    kd = get_or_compile_moe_tlb_kernels(dev)
    libcuda = kd["libcuda"]
    eff_s = stream if stream is not None else torch.cuda.current_stream(dev)
    stream_h = eff_s._as_parameter_

    p_src = ctypes.c_void_p(int(src_u4_gpu.data_ptr()))
    p_dst = ctypes.c_void_p(int(dst_wina_gpu.data_ptr()))

    c_dffn = ctypes.c_int(layout.d_ffn)
    c_dph = ctypes.c_int(layout.d_pad_half)
    c_ngd = ctypes.c_int(wina_layout.n_groups_d)
    c_ogq = ctypes.c_int(layout.off_gu_q4)
    c_ogm = ctypes.c_int(layout.off_gu_wmin)
    c_ogs = ctypes.c_int(layout.off_gu_scale)
    c_ogate = ctypes.c_int(wina_layout.off_gate)
    c_oslab = ctypes.c_int(wina_layout.off_slabs)
    c_rowb = ctypes.c_int(wina_layout.row_bytes)
    c_slabb = ctypes.c_int(wina_layout.slab_bytes)
    c_rht = ctypes.c_int(1 if use_rht64 else 0)

    args_gu = (ctypes.c_void_p * 13)(
        ctypes.cast(ctypes.byref(p_src), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dph), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngd), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogq), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogs), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ogate), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oslab), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rowb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_slabb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rht), ctypes.c_void_p),
    )
    r0 = libcuda.cuLaunchKernel(
        kd["moe_repack_u4_gu_to_wina_q2_kernel"].func,
        wina_layout.n_groups_d, 2 * layout.d_ffn, 1, 64, 1, 1, 0, stream_h, args_gu, None,
    )

    c_dm = ctypes.c_int(layout.d_model)
    c_iph = ctypes.c_int(layout.i_pad_half)
    c_ngi = ctypes.c_int(layout.n_groups_i)
    c_odq = ctypes.c_int(layout.off_dn_q4)
    c_odm = ctypes.c_int(layout.off_dn_wmin)
    c_ods = ctypes.c_int(layout.off_dn_scale)
    c_own = ctypes.c_int(wina_layout.off_wina_norm)

    args_dn = (ctypes.c_void_p * 15)(
        ctypes.cast(ctypes.byref(p_src), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_iph), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngi), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ngd), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_odq), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_odm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ods), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_own), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oslab), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rowb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_slabb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_rht), ctypes.c_void_p),
    )
    r1 = libcuda.cuLaunchKernel(
        kd["moe_repack_u4_dn_to_wina_q2_kernel"].func,
        layout.d_ffn, 1, 1, 64, 1, 1, 0, stream_h, args_dn, None,
    )
    if (r0 | r1) != 0:
        raise RuntimeError(f"launch_repack_u4_page_to_wina_q2_cuda failed: r=({r0}, {r1})")


from runtime.sm120_nvfp4_kernels import (  # noqa: E402, F401
    NVFP4ExpertPageLayout,
    NVFP4MoEDispatcher,
    pack_expert_to_nvfp4_page,
)
