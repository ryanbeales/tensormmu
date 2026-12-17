"""Phase C2 Register-Fused Quantized Linear (`INT8` Row-Wise & `INT4` Group-Wise) for Attention & Boundary Projections.

Provides a drop-in `nn.Module` replacement for `nn.Linear` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, etc.)
backed by NVRTC-compiled CUDA C++ kernels for `1 <= M <= 8` decode (zero unpacked BF16 HBM writes) and
Tensor Core GEMM for `M > 8` prefill. Crucial for keeping 32B-70B Self-Attention inside a 24 GB GPU budget.
"""

import ctypes
import os
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from runtime.gpu_page_tlb import (
    SharedQuantLUTPool,
    quantize_and_pack_uint4_group,
    quantize_int8_rowwise,
)
from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS

QUANT_LINEAR_CUDA_SOURCE = r"""
typedef unsigned short bf16_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;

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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

#define MAX_M 16
#define TILE_D 1024

extern "C" __global__ void phase_c_linear_int8_kernel(
    const bf16_t* __restrict__ x_in,      // [M, d_in]
    const int8_t* __restrict__ q_weight,  // [d_out, d_in]
    const bf16_t* __restrict__ row_scale, // [d_out]
    const bf16_t* __restrict__ bias,      // [d_out] or nullptr (has_bias == 0)
    bf16_t* __restrict__ out_bf16,        // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
    extern __shared__ float s_x[]; // [M * TILE_D]
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int aligned4 = ((d_in & 3) == 0);
    const int n_tiles = (d_in + TILE_D - 1) / TILE_D;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int base_k = tile * TILE_D;
        const int k_lim = (base_k + TILE_D < d_in) ? TILE_D : (d_in - base_k);

        for (int idx = tid; idx < k_lim; idx += blockDim.x) {
            const int col = base_k + idx;
            for (int m = 0; m < M; ++m) {
                s_x[m * TILE_D + idx] = bf16_to_f32(__ldg(&x_in[m * d_in + col]));
            }
        }
        __syncthreads();

        if (row < d_out) {
            const int8_t* rw = &q_weight[(size_t)row * d_in + base_k];
            int idx = lane * 4;
            if (aligned4) {
                for (; idx + 3 < k_lim; idx += 128) {
                    const int p4 = __ldg((const int*)&rw[idx]);
                    const float w0 = (float)((int8_t)(p4 & 0xFF));
                    const float w1 = (float)((int8_t)((p4 >> 8) & 0xFF));
                    const float w2 = (float)((int8_t)((p4 >> 16) & 0xFF));
                    const float w3 = (float)((int8_t)((p4 >> 24) & 0xFF));
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float* sx = &s_x[m * TILE_D + idx];
                            acc[m] += w0 * sx[0] + w1 * sx[1] + w2 * sx[2] + w3 * sx[3];
                        }
                    }
                }
            } else {
                for (; idx + 3 < k_lim; idx += 128) {
                    const float w0 = (float)__ldg(&rw[idx + 0]);
                    const float w1 = (float)__ldg(&rw[idx + 1]);
                    const float w2 = (float)__ldg(&rw[idx + 2]);
                    const float w3 = (float)__ldg(&rw[idx + 3]);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float* sx = &s_x[m * TILE_D + idx];
                            acc[m] += w0 * sx[0] + w1 * sx[1] + w2 * sx[2] + w3 * sx[3];
                        }
                    }
                }
            }
            for (int k = (k_lim & ~3) + lane; k < k_lim; k += 32) {
                float fw = (float)__ldg(&rw[k]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        acc[m] += fw * s_x[m * TILE_D + k];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_out) {
        const float sc = bf16_to_f32(__ldg(&row_scale[row]));
        const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = warp_sum(acc[m]);
                if (lane == 0) {
                    out_bf16[m * d_out + row] = f32_to_bf16(s * sc + b_val);
                }
            }
        }
    }
}

__device__ __forceinline__ float dot4_i8_bf16x2(int p4, unsigned int x01, unsigned int x23) {
    float w0 = (float)((int8_t)(p4 & 0xFF));
    float w1 = (float)((int8_t)((p4 >> 8) & 0xFF));
    float w2 = (float)((int8_t)((p4 >> 16) & 0xFF));
    float w3 = (float)((int8_t)((p4 >> 24) & 0xFF));
    float f0 = bf16_to_f32((bf16_t)(x01 & 0xFFFFU));
    float f1 = bf16_to_f32((bf16_t)(x01 >> 16));
    float f2 = bf16_to_f32((bf16_t)(x23 & 0xFFFFU));
    float f3 = bf16_to_f32((bf16_t)(x23 >> 16));
    return fmaf(w0, f0, fmaf(w1, f1, fmaf(w2, f2, w3 * f3)));
}

extern "C" __global__ void phase_c_linear_int8_vec16_kernel(
    const bf16_t* __restrict__ x_in,      // [M, d_in] (d_in % 16 == 0)
    const int8_t* __restrict__ q_weight,  // [d_out, d_in]
    const bf16_t* __restrict__ row_scale, // [d_out]
    const bf16_t* __restrict__ bias,      // [d_out] or nullptr (has_bias == 0)
    bf16_t* __restrict__ out_bf16,        // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= d_out) return;

    const int4* rw16 = (const int4*)(q_weight + (size_t)row * (size_t)d_in);
    const int n_vec16 = d_in >> 4;
    const uint4* x_u4 = (const uint4*)x_in;
    const int x_stride_u4 = d_in >> 3;  // 8 bf16 per uint4

    if (M == 1) {
        float acc = 0.0f;
        for (int v = lane; v < n_vec16; v += 32) {
            int4 qw = __ldg(&rw16[v]);
            uint4 xv0 = __ldg(&x_u4[v * 2]);
            uint4 xv1 = __ldg(&x_u4[v * 2 + 1]);
            acc += dot4_i8_bf16x2(qw.x, xv0.x, xv0.y);
            acc += dot4_i8_bf16x2(qw.y, xv0.z, xv0.w);
            acc += dot4_i8_bf16x2(qw.z, xv1.x, xv1.y);
            acc += dot4_i8_bf16x2(qw.w, xv1.z, xv1.w);
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            const float sc = bf16_to_f32(__ldg(&row_scale[row]));
            const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
            out_bf16[row] = f32_to_bf16(s * sc + b_val);
        }
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int v = lane; v < n_vec16; v += 32) {
        int4 qw = __ldg(&rw16[v]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xm = x_u4 + (size_t)m * (size_t)x_stride_u4;
                uint4 xv0 = __ldg(&xm[v * 2]);
                uint4 xv1 = __ldg(&xm[v * 2 + 1]);
                acc[m] += dot4_i8_bf16x2(qw.x, xv0.x, xv0.y);
                acc[m] += dot4_i8_bf16x2(qw.y, xv0.z, xv0.w);
                acc[m] += dot4_i8_bf16x2(qw.z, xv1.x, xv1.y);
                acc[m] += dot4_i8_bf16x2(qw.w, xv1.z, xv1.w);
            }
        }
    }

    const float sc = bf16_to_f32(__ldg(&row_scale[row]));
    const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                out_bf16[(size_t)m * (size_t)d_out + row] = f32_to_bf16(s * sc + b_val);
            }
        }
    }
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

extern "C" __global__ void quantize_bf16_to_int8_tile512_kernel(
    const bf16_t* __restrict__ x_in,   // [M, d_in] (d_in % 512 == 0)
    int8_t* __restrict__ x_q8_out,     // [M, d_in]
    float* __restrict__ x_scale_out,   // [M, n_tiles512]
    int d_in,
    int n_tiles512
) {
    // Grid: (n_tiles512, M), Block: 128 (4 warps; each thread handles 4 bf16 values = 512 cols)
    __shared__ float s_wmax[4];
    __shared__ float s_inv;

    const int tile = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const unsigned int* x_u2 = (const unsigned int*)(x_in + (size_t)m * (size_t)d_in + (tile << 9));
    unsigned int p0 = __ldg(&x_u2[tid * 2 + 0]);
    unsigned int p1 = __ldg(&x_u2[tid * 2 + 1]);
    float f0 = bf16_to_f32((bf16_t)(p0 & 0xFFFFU));
    float f1 = bf16_to_f32((bf16_t)(p0 >> 16));
    float f2 = bf16_to_f32((bf16_t)(p1 & 0xFFFFU));
    float f3 = bf16_to_f32((bf16_t)(p1 >> 16));

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffU, amax, off));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();

    if (tid == 0) {
        float m01 = fmaxf(s_wmax[0], s_wmax[1]);
        float m23 = fmaxf(s_wmax[2], s_wmax[3]);
        float tmax = fmaxf(m01, m23);
        float sc = (tmax > 1e-12f) ? (tmax * (1.0f / 127.0f)) : 1.0f;
        x_scale_out[m * n_tiles512 + tile] = (tmax > 1e-12f) ? sc : 0.0f;
        s_inv = (tmax > 1e-12f) ? (127.0f / tmax) : 0.0f;
    }
    __syncthreads();

    const float inv = s_inv;
    int q0 = max(-127, min(127, __float2int_rn(f0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv)));
    unsigned int packed4 = ((unsigned int)(q0 & 0xFF))
                         | (((unsigned int)(q1 & 0xFF)) << 8)
                         | (((unsigned int)(q2 & 0xFF)) << 16)
                         | (((unsigned int)(q3 & 0xFF)) << 24);
    unsigned int* dst_u4 = (unsigned int*)(x_q8_out + (size_t)m * (size_t)d_in + (tile << 9));
    dst_u4[tid] = packed4;
}

extern "C" __global__ void phase_c_linear_int8_dp4a_kernel(
    const int8_t* __restrict__ x_q8,      // [M, d_in] (d_in % 512 == 0)
    const float* __restrict__ x_scale,    // [M, n_tiles512]
    const int8_t* __restrict__ q_weight,  // [d_out, d_in]
    const bf16_t* __restrict__ row_scale, // [d_out]
    const bf16_t* __restrict__ bias,      // [d_out] or nullptr (has_bias == 0)
    bf16_t* __restrict__ out_bf16,        // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= d_out) return;

    const int4* rw16 = (const int4*)(q_weight + (size_t)row * (size_t)d_in);
    const int4* xq16 = (const int4*)x_q8;
    const int n_tiles512 = d_in >> 9;
    const int x_stride_v16 = d_in >> 4;

    if (M == 1) {
        float acc = 0.0f;
        for (int t = 0; t < n_tiles512; ++t) {
            const int v = (t << 5) + lane;
            int4 qw = __ldg(&rw16[v]);
            int4 xv = __ldg(&xq16[v]);
            int d16 = dp4a_s8(qw.x, xv.x, dp4a_s8(qw.y, xv.y, dp4a_s8(qw.z, xv.z, dp4a_s8(qw.w, xv.w, 0))));
            acc = fmaf((float)d16, __ldg(&x_scale[t]), acc);
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            const float sc = bf16_to_f32(__ldg(&row_scale[row]));
            const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
            out_bf16[row] = f32_to_bf16(s * sc + b_val);
        }
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int t = 0; t < n_tiles512; ++t) {
        const int v = (t << 5) + lane;
        int4 qw = __ldg(&rw16[v]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int4 xv = __ldg(&xq16[(size_t)m * (size_t)x_stride_v16 + v]);
                int d16 = dp4a_s8(qw.x, xv.x, dp4a_s8(qw.y, xv.y, dp4a_s8(qw.z, xv.z, dp4a_s8(qw.w, xv.w, 0))));
                acc[m] = fmaf((float)d16, __ldg(&x_scale[m * n_tiles512 + t]), acc[m]);
            }
        }
    }

    const float sc = bf16_to_f32(__ldg(&row_scale[row]));
    const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                out_bf16[(size_t)m * (size_t)d_out + row] = f32_to_bf16(s * sc + b_val);
            }
        }
    }
}

extern "C" __global__ void phase_c_linear_int8_mma_kernel(
    const int8_t* __restrict__ x_q8,       // [M, d_in] (d_in % 512 == 0)
    const float* __restrict__ x_scale,     // [M, n_tiles512]
    const int8_t* __restrict__ q_weight,   // [d_out, d_in] (d_out % 16 == 0)
    const bf16_t* __restrict__ row_scale,  // [d_out]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    bf16_t* __restrict__ out_bf16,         // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
#if __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3

    // 16 output rows per warp (`rows_per_cta = (blockDim.x / 32) * 16 = blockDim.x >> 1`)
    const int row_base = blockIdx.x * (blockDim.x >> 1) + (warp_id << 4);
    if (row_base >= d_out) return;

    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;
    const int m0 = (sub << 1) + 0;
    const int m1 = (sub << 1) + 1;
    const int m2 = 8 + m0;
    const int m3 = 8 + m1;
    const int n_tiles512 = d_in >> 9;

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    const int8_t* w_r0_base = q_weight + (size_t)r0 * (size_t)d_in;
    const int8_t* w_r1_base = q_weight + (size_t)r1 * (size_t)d_in;
    const int8_t* x_g0_base = (gid < M) ? (x_q8 + (size_t)gid * (size_t)d_in) : nullptr;
    const int8_t* x_g1_base = (gid + 8 < M) ? (x_q8 + (size_t)(gid + 8) * (size_t)d_in) : nullptr;

    for (int t = 0; t < n_tiles512; ++t) {
        const int tile_col = t << 9;
        int t0_0 = 0, t0_1 = 0, t0_2 = 0, t0_3 = 0;
        int t1_0 = 0, t1_1 = 0, t1_2 = 0, t1_3 = 0;

        #pragma unroll 4
        for (int s = 0; s < 16; ++s) {
            const int col_k = tile_col + (s << 5);
            const unsigned int* w0_u32 = (const unsigned int*)(w_r0_base + col_k);
            const unsigned int* w1_u32 = (const unsigned int*)(w_r1_base + col_k);
            unsigned int a0 = __ldg(&w0_u32[sub]);
            unsigned int a1 = __ldg(&w1_u32[sub]);
            unsigned int a2 = __ldg(&w0_u32[4 + sub]);
            unsigned int a3 = __ldg(&w1_u32[4 + sub]);

            unsigned int b0 = 0U, b1 = 0U;
            if (x_g0_base != nullptr) {
                const unsigned int* xb0 = (const unsigned int*)(x_g0_base + col_k);
                b0 = __ldg(&xb0[sub]);
                b1 = __ldg(&xb0[4 + sub]);
            }
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(t0_0), "+r"(t0_1), "+r"(t0_2), "+r"(t0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );

            if (M > 8) {
                unsigned int b2 = 0U, b3 = 0U;
                if (x_g1_base != nullptr) {
                    const unsigned int* xb1 = (const unsigned int*)(x_g1_base + col_k);
                    b2 = __ldg(&xb1[sub]);
                    b3 = __ldg(&xb1[4 + sub]);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(t1_0), "+r"(t1_1), "+r"(t1_2), "+r"(t1_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                );
            }
        }

        const float sc_m0 = (m0 < M) ? __ldg(&x_scale[m0 * n_tiles512 + t]) : 0.0f;
        const float sc_m1 = (m1 < M) ? __ldg(&x_scale[m1 * n_tiles512 + t]) : 0.0f;
        acc0_0 = fmaf((float)t0_0, sc_m0, acc0_0);
        acc0_1 = fmaf((float)t0_1, sc_m1, acc0_1);
        acc0_2 = fmaf((float)t0_2, sc_m0, acc0_2);
        acc0_3 = fmaf((float)t0_3, sc_m1, acc0_3);

        if (M > 8) {
            const float sc_m2 = (m2 < M) ? __ldg(&x_scale[m2 * n_tiles512 + t]) : 0.0f;
            const float sc_m3 = (m3 < M) ? __ldg(&x_scale[m3 * n_tiles512 + t]) : 0.0f;
            acc1_0 = fmaf((float)t1_0, sc_m2, acc1_0);
            acc1_1 = fmaf((float)t1_1, sc_m3, acc1_1);
            acc1_2 = fmaf((float)t1_2, sc_m2, acc1_2);
            acc1_3 = fmaf((float)t1_3, sc_m3, acc1_3);
        }
    }

    const float rs0 = bf16_to_f32(__ldg(&row_scale[r0]));
    const float rs1 = bf16_to_f32(__ldg(&row_scale[r1]));
    const float bv0 = has_bias ? bf16_to_f32(__ldg(&bias[r0])) : 0.0f;
    const float bv1 = has_bias ? bf16_to_f32(__ldg(&bias[r1])) : 0.0f;

    if (m0 < M) {
        out_bf16[(size_t)m0 * (size_t)d_out + r0] = f32_to_bf16(acc0_0 * rs0 + bv0);
        out_bf16[(size_t)m0 * (size_t)d_out + r1] = f32_to_bf16(acc0_2 * rs1 + bv1);
    }
    if (m1 < M) {
        out_bf16[(size_t)m1 * (size_t)d_out + r0] = f32_to_bf16(acc0_1 * rs0 + bv0);
        out_bf16[(size_t)m1 * (size_t)d_out + r1] = f32_to_bf16(acc0_3 * rs1 + bv1);
    }
    if (m2 < M) {
        out_bf16[(size_t)m2 * (size_t)d_out + r0] = f32_to_bf16(acc1_0 * rs0 + bv0);
        out_bf16[(size_t)m2 * (size_t)d_out + r1] = f32_to_bf16(acc1_2 * rs1 + bv1);
    }
    if (m3 < M) {
        out_bf16[(size_t)m3 * (size_t)d_out + r0] = f32_to_bf16(acc1_1 * rs0 + bv0);
        out_bf16[(size_t)m3 * (size_t)d_out + r1] = f32_to_bf16(acc1_3 * rs1 + bv1);
    }
#endif
}

extern "C" __global__ void phase_c_linear_uint4_kernel(
    const bf16_t* __restrict__ x_in,       // [M, d_in]
    const uint8_t* __restrict__ p_u8,      // [d_out, d_pad_half]
    const bf16_t* __restrict__ wmin,       // [d_out, n_groups]
    const bf16_t* __restrict__ scale,      // [d_out, n_groups]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    bf16_t* __restrict__ out_bf16,         // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int d_pad_half,
    int n_groups,
    int group_size,
    int has_bias
) {
    extern __shared__ float s_x[]; // [M * TILE_D]
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int d_pad = d_pad_half * 2;
    const int g_half = group_size >> 1;
    const int vec4_ok = (((d_pad_half & 3) == 0) && ((g_half & 3) == 0) && (g_half >= 4));
    const int n_tiles = (d_pad + TILE_D - 1) / TILE_D;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int base_k = tile * TILE_D;
        for (int idx = tid; idx < TILE_D; idx += blockDim.x) {
            const int col = base_k + idx;
            for (int m = 0; m < M; ++m) {
                s_x[m * TILE_D + idx] = (col < d_in) ? bf16_to_f32(__ldg(&x_in[m * d_in + col])) : 0.0f;
            }
        }
        __syncthreads();

        if (row < d_out) {
            const int base_b = base_k >> 1;
            const int b_lim = ((base_b + (TILE_D >> 1)) < d_pad_half) ? (TILE_D >> 1) : (d_pad_half - base_b);
            const uint8_t* rp = &p_u8[(size_t)row * d_pad_half + base_b];
            const bf16_t* rmn = &wmin[(size_t)row * n_groups];
            const bf16_t* rsc = &scale[(size_t)row * n_groups];

            if (vec4_ok) {
                int b_l = lane * 4;
                for (; b_l + 3 < b_lim; b_l += 128) {
                    const int grp = (base_b + b_l) / g_half;
                    const unsigned int p4 = __ldg((const unsigned int*)&rp[b_l]);
                    const float sc = bf16_to_f32(__ldg(&rsc[grp]));
                    const float mn = bf16_to_f32(__ldg(&rmn[grp]));

                    const float w0 = (float)((p4 >>  0) & 0x0FU) * sc + mn;
                    const float w1 = (float)((p4 >>  4) & 0x0FU) * sc + mn;
                    const float w2 = (float)((p4 >>  8) & 0x0FU) * sc + mn;
                    const float w3 = (float)((p4 >> 12) & 0x0FU) * sc + mn;
                    const float w4 = (float)((p4 >> 16) & 0x0FU) * sc + mn;
                    const float w5 = (float)((p4 >> 20) & 0x0FU) * sc + mn;
                    const float w6 = (float)((p4 >> 24) & 0x0FU) * sc + mn;
                    const float w7 = (float)((p4 >> 28) & 0x0FU) * sc + mn;
                    const int x_idx = b_l << 1;

                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float* sx = &s_x[m * TILE_D + x_idx];
                            acc[m] += w0 * sx[0] + w1 * sx[1] + w2 * sx[2] + w3 * sx[3]
                                    + w4 * sx[4] + w5 * sx[5] + w6 * sx[6] + w7 * sx[7];
                        }
                    }
                }
                for (int b_rem = (b_lim & ~3) + lane; b_rem < b_lim; b_rem += 32) {
                    const int grp = (base_b + b_rem) / g_half;
                    const uint8_t packed = __ldg(&rp[b_rem]);
                    const float sc = bf16_to_f32(__ldg(&rsc[grp]));
                    const float mn = bf16_to_f32(__ldg(&rmn[grp]));
                    const float w0 = (float)(packed & 0x0FU) * sc + mn;
                    const float w1 = (float)((packed >> 4) & 0x0FU) * sc + mn;
                    const int x_idx = b_rem << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            acc[m] += w0 * s_x[m * TILE_D + x_idx + 0] + w1 * s_x[m * TILE_D + x_idx + 1];
                        }
                    }
                }
            } else {
                for (int b_l = lane; b_l < b_lim; b_l += 32) {
                    const int b_global = base_b + b_l;
                    const int grp = b_global / g_half;
                    const uint8_t packed = __ldg(&rp[b_l]);
                    const float sc = bf16_to_f32(__ldg(&rsc[grp]));
                    const float mn = bf16_to_f32(__ldg(&rmn[grp]));

                    const float w0 = (float)(packed & 0x0FU) * sc + mn;
                    const float w1 = (float)((packed >> 4) & 0x0FU) * sc + mn;
                    const int x_idx = b_l << 1;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            acc[m] += w0 * s_x[m * TILE_D + x_idx + 0] + w1 * s_x[m * TILE_D + x_idx + 1];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d_out) {
        const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = warp_sum(acc[m]);
                if (lane == 0) {
                    out_bf16[m * d_out + row] = f32_to_bf16(s + b_val);
                }
            }
        }
    }
}

extern "C" __global__ void phase_c_linear_uint4_vec16_kernel(
    const bf16_t* __restrict__ x_in,       // [M, d_in] (d_in % 64 == 0, group_size == 64)
    const uint8_t* __restrict__ p_u8,      // [d_out, d_in / 2]
    const bf16_t* __restrict__ wmin,       // [d_out, d_in / 64]
    const bf16_t* __restrict__ scale,      // [d_out, d_in / 64]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    bf16_t* __restrict__ out_bf16,         // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= d_out) return;

    const int n_vec16 = d_in >> 5;   // each uint4 = 16 bytes = 32 INT4 weights = half of a 64-weight group
    const int n_groups = d_in >> 6;
    const uint4* rp16 = (const uint4*)(p_u8 + (size_t)row * (size_t)(d_in >> 1));
    const bf16_t* rmn = wmin + (size_t)row * (size_t)n_groups;
    const bf16_t* rsc = scale + (size_t)row * (size_t)n_groups;

    if (M == 1) {
        const uint4* x16 = (const uint4*)x_in; // each uint4 = 8 bf16 values
        float acc = 0.0f;
        for (int v = lane; v < n_vec16; v += 32) {
            const uint4 pv = __ldg(&rp16[v]);
            const int grp = v >> 1;
            const float sc = bf16_to_f32(__ldg(&rsc[grp]));
            const float mn = bf16_to_f32(__ldg(&rmn[grp]));

            const unsigned int words[4] = {pv.x, pv.y, pv.z, pv.w};
            float dot_q = 0.0f;
            float sum_x = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 xv = __ldg(&x16[v * 4 + w]);
                const unsigned int pw = words[w];
                const float x0 = bf16_to_f32((bf16_t)(xv.x & 0xFFFFU));
                const float x1 = bf16_to_f32((bf16_t)(xv.x >> 16));
                const float x2 = bf16_to_f32((bf16_t)(xv.y & 0xFFFFU));
                const float x3 = bf16_to_f32((bf16_t)(xv.y >> 16));
                const float x4 = bf16_to_f32((bf16_t)(xv.z & 0xFFFFU));
                const float x5 = bf16_to_f32((bf16_t)(xv.z >> 16));
                const float x6 = bf16_to_f32((bf16_t)(xv.w & 0xFFFFU));
                const float x7 = bf16_to_f32((bf16_t)(xv.w >> 16));
                dot_q += (float)((pw >>  0) & 0x0FU) * x0
                       + (float)((pw >>  4) & 0x0FU) * x1
                       + (float)((pw >>  8) & 0x0FU) * x2
                       + (float)((pw >> 12) & 0x0FU) * x3
                       + (float)((pw >> 16) & 0x0FU) * x4
                       + (float)((pw >> 20) & 0x0FU) * x5
                       + (float)((pw >> 24) & 0x0FU) * x6
                       + (float)((pw >> 28) & 0x0FU) * x7;
                sum_x += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
            }
            acc += sc * dot_q + mn * sum_x;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
            out_bf16[row] = f32_to_bf16(acc + b_val);
        }
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int x_vec_stride = d_in >> 3; // number of uint4 (8 bf16) per row of x_in
    for (int v = lane; v < n_vec16; v += 32) {
        const uint4 pv = __ldg(&rp16[v]);
        const int grp = v >> 1;
        const float sc = bf16_to_f32(__ldg(&rsc[grp]));
        const float mn = bf16_to_f32(__ldg(&rmn[grp]));
        const unsigned int words[4] = {pv.x, pv.y, pv.z, pv.w};

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xm = (const uint4*)x_in + (size_t)m * (size_t)x_vec_stride + (size_t)(v * 4);
                float dot_q = 0.0f;
                float sum_x = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint4 xv = __ldg(&xm[w]);
                    const unsigned int pw = words[w];
                    const float x0 = bf16_to_f32((bf16_t)(xv.x & 0xFFFFU));
                    const float x1 = bf16_to_f32((bf16_t)(xv.x >> 16));
                    const float x2 = bf16_to_f32((bf16_t)(xv.y & 0xFFFFU));
                    const float x3 = bf16_to_f32((bf16_t)(xv.y >> 16));
                    const float x4 = bf16_to_f32((bf16_t)(xv.z & 0xFFFFU));
                    const float x5 = bf16_to_f32((bf16_t)(xv.z >> 16));
                    const float x6 = bf16_to_f32((bf16_t)(xv.w & 0xFFFFU));
                    const float x7 = bf16_to_f32((bf16_t)(xv.w >> 16));
                    dot_q += (float)((pw >>  0) & 0x0FU) * x0
                           + (float)((pw >>  4) & 0x0FU) * x1
                           + (float)((pw >>  8) & 0x0FU) * x2
                           + (float)((pw >> 12) & 0x0FU) * x3
                           + (float)((pw >> 16) & 0x0FU) * x4
                           + (float)((pw >> 20) & 0x0FU) * x5
                           + (float)((pw >> 24) & 0x0FU) * x6
                           + (float)((pw >> 28) & 0x0FU) * x7;
                    sum_x += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                }
                acc[m] += sc * dot_q + mn * sum_x;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) acc[m] = warp_sum(acc[m]);
    }
    if (lane == 0) {
        const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                out_bf16[m * d_out + row] = f32_to_bf16(acc[m] + b_val);
            }
        }
    }
}

// =============================================================================
// Ada / Hopper (`sm_89+`) Native `FP8` (`e4m3fn`) Row-Scaled Kernels
//   - `M == 1`: Single-launch `uint4` (16 FP8 weights/load) `cvt.rn.f16x2.e4m3x2` GEMV
//   - `2 <= M <= 16`: Tile-512 dynamic FP8 activation quantize + 0-SMEM, 0-shuffle
//     `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` Tensor-Core GEMM (`660 TFLOPS`)
//   - `M > 16` Prefill: Row-wise BF16->FP8 quantize + `torch._scaled_mm` + BF16 scale epilogue
//   - Includes exact IEEE bit-shift software fallback for `sm_80..86` Ampere GPUs!
// =============================================================================

__device__ __forceinline__ float e4m3_byte_to_f32_sw(unsigned int b) {
    const unsigned int sgn = (b & 0x80U) << 24;
    const unsigned int exp = (b >> 3) & 0x0FU;
    const unsigned int mant = b & 0x07U;
    if (exp == 0U) {
        float mag = (float)mant * 0.001953125f;
        return (sgn != 0U) ? -mag : mag;
    }
    if (exp == 15U && mant == 7U) return 0.0f;
    return __uint_as_float(sgn | ((exp + 120U) << 23) | (mant << 20));
}

__device__ __forceinline__ unsigned int f32_to_e4m3_byte_sw(float v) {
    if (!(v == v)) return 0U;
    const unsigned int sgn = (v < 0.0f) ? 0x80U : 0x00U;
    const float av = fabsf(v);
    if (av >= 448.0f) return sgn | 0x7EU;
    if (av < 0.0009765625f) return sgn;
    if (av < 0.015625f) {
        unsigned int m = (unsigned int)__float2int_rn(av * 512.0f);
        return (m >= 8U) ? (sgn | 0x08U) : (sgn | m);
    }
    const unsigned int bits = __float_as_uint(av);
    int e = ((int)((bits >> 23) & 0xFFU)) - 120;
    const unsigned int m23 = bits & 0x7FFFFFU;
    unsigned int m3 = (m23 + 0x80000U) >> 20;
    if (m3 >= 8U) { m3 = 0U; e += 1; }
    if (e >= 15 && m3 >= 7U) { e = 15; m3 = 6U; }
    if (e > 15) { e = 15; m3 = 6U; }
    if (e <= 0) return sgn;
    return sgn | ((unsigned int)e << 3) | (m3 & 7U);
}

__device__ __forceinline__ void unpack_e4m3x2_to_f32x2(unsigned short packed, float &a, float &b) {
#if __CUDA_ARCH__ >= 890
    unsigned int f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(packed));
    unsigned short lo = (unsigned short)(f16x2 & 0xFFFFU);
    unsigned short hi = (unsigned short)(f16x2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
#else
    a = e4m3_byte_to_f32_sw((unsigned int)(packed & 0xFFU));
    b = e4m3_byte_to_f32_sw((unsigned int)(packed >> 8));
#endif
}

__device__ __forceinline__ unsigned short pack_f32x2_to_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
    unsigned short res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
#else
    return (unsigned short)(f32_to_e4m3_byte_sw(a) | (f32_to_e4m3_byte_sw(b) << 8));
#endif
}

__device__ __forceinline__ float dot4_e4m3_bf16x2(unsigned int w4, unsigned int x01, unsigned int x23) {
    float w0, w1, w2, w3;
    unpack_e4m3x2_to_f32x2((unsigned short)(w4 & 0xFFFFU), w0, w1);
    unpack_e4m3x2_to_f32x2((unsigned short)(w4 >> 16), w2, w3);
    float s = 0.0f;
    s = fmaf(w0, bf16_to_f32((bf16_t)(x01 & 0xFFFFU)), s);
    s = fmaf(w1, bf16_to_f32((bf16_t)(x01 >> 16)), s);
    s = fmaf(w2, bf16_to_f32((bf16_t)(x23 & 0xFFFFU)), s);
    s = fmaf(w3, bf16_to_f32((bf16_t)(x23 >> 16)), s);
    return s;
}

extern "C" __global__ void phase_c_linear_fp8_vec16_kernel(
    const bf16_t* __restrict__ x_in,       // [M, d_in]
    const uint8_t* __restrict__ q_weight,  // [d_out, d_in] e4m3fn bytes
    const bf16_t* __restrict__ row_scale,  // [d_out]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    bf16_t* __restrict__ out_bf16,         // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= d_out) return;

    const uint8_t* row_ptr = q_weight + (size_t)row * (size_t)d_in;
    if ((d_in & 15) != 0) {
        float acc_s[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc_s[m] = 0.0f;
        for (int c = lane; c < d_in; c += 32) {
            const float wv = e4m3_byte_to_f32_sw((unsigned int)__ldg(&row_ptr[c]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    acc_s[m] = fmaf(wv, bf16_to_f32(__ldg(&x_in[(size_t)m * (size_t)d_in + c])), acc_s[m]);
                }
            }
        }
        const float sc = bf16_to_f32(__ldg(&row_scale[row]));
        const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = warp_sum(acc_s[m]);
                if (lane == 0) out_bf16[(size_t)m * (size_t)d_out + row] = f32_to_bf16(s * sc + b_val);
            }
        }
        return;
    }

    const uint4* rw16 = (const uint4*)row_ptr;
    const int n_vec16 = d_in >> 4;
    const uint4* x_u4 = (const uint4*)x_in;
    const int x_stride_u4 = d_in >> 3;

    if (M == 1) {
        float acc = 0.0f;
        for (int v = lane; v < n_vec16; v += 32) {
            uint4 qw = __ldg(&rw16[v]);
            uint4 xv0 = __ldg(&x_u4[v * 2]);
            uint4 xv1 = __ldg(&x_u4[v * 2 + 1]);
            acc += dot4_e4m3_bf16x2(qw.x, xv0.x, xv0.y);
            acc += dot4_e4m3_bf16x2(qw.y, xv0.z, xv0.w);
            acc += dot4_e4m3_bf16x2(qw.z, xv1.x, xv1.y);
            acc += dot4_e4m3_bf16x2(qw.w, xv1.z, xv1.w);
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            const float sc = bf16_to_f32(__ldg(&row_scale[row]));
            const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
            out_bf16[row] = f32_to_bf16(s * sc + b_val);
        }
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int v = lane; v < n_vec16; v += 32) {
        uint4 qw = __ldg(&rw16[v]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xm = x_u4 + (size_t)m * (size_t)x_stride_u4;
                uint4 xv0 = __ldg(&xm[v * 2]);
                uint4 xv1 = __ldg(&xm[v * 2 + 1]);
                acc[m] += dot4_e4m3_bf16x2(qw.x, xv0.x, xv0.y);
                acc[m] += dot4_e4m3_bf16x2(qw.y, xv0.z, xv0.w);
                acc[m] += dot4_e4m3_bf16x2(qw.z, xv1.x, xv1.y);
                acc[m] += dot4_e4m3_bf16x2(qw.w, xv1.z, xv1.w);
            }
        }
    }

    const float sc = bf16_to_f32(__ldg(&row_scale[row]));
    const float b_val = has_bias ? bf16_to_f32(__ldg(&bias[row])) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                out_bf16[(size_t)m * (size_t)d_out + row] = f32_to_bf16(s * sc + b_val);
            }
        }
    }
}

extern "C" __global__ void quantize_bf16_to_fp8_tile512_kernel(
    const bf16_t* __restrict__ x_in,    // [M, d_in] (d_in % 512 == 0)
    uint8_t* __restrict__ x_fp8_out,    // [M, d_in] e4m3fn bytes
    float* __restrict__ x_scale_out,    // [M, n_tiles512]
    int d_in,
    int n_tiles512
) {
    __shared__ float s_wmax[4];
    __shared__ float s_inv;

    const int tile = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const unsigned int* x_u2 = (const unsigned int*)(x_in + (size_t)m * (size_t)d_in + (tile << 9));
    unsigned int p0 = __ldg(&x_u2[tid * 2 + 0]);
    unsigned int p1 = __ldg(&x_u2[tid * 2 + 1]);
    float f0 = bf16_to_f32((bf16_t)(p0 & 0xFFFFU));
    float f1 = bf16_to_f32((bf16_t)(p0 >> 16));
    float f2 = bf16_to_f32((bf16_t)(p1 & 0xFFFFU));
    float f3 = bf16_to_f32((bf16_t)(p1 >> 16));

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffU, amax, off));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();

    if (tid == 0) {
        float tmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float sc = (tmax > 1e-12f) ? (tmax * (1.0f / 448.0f)) : 1.0f;
        x_scale_out[m * n_tiles512 + tile] = (tmax > 1e-12f) ? sc : 0.0f;
        s_inv = (tmax > 1e-12f) ? (448.0f / tmax) : 0.0f;
    }
    __syncthreads();

    const float inv = s_inv;
    unsigned short lo16 = pack_f32x2_to_e4m3x2(f0 * inv, f1 * inv);
    unsigned short hi16 = pack_f32x2_to_e4m3x2(f2 * inv, f3 * inv);
    unsigned int* dst_u32 = (unsigned int*)(x_fp8_out + (size_t)m * (size_t)d_in + (tile << 9));
    dst_u32[tid] = ((unsigned int)lo16) | (((unsigned int)hi16) << 16);
}

extern "C" __global__ void phase_c_linear_fp8_mma_kernel(
    const uint8_t* __restrict__ x_fp8,     // [M, d_in] (d_in % 512 == 0)
    const float* __restrict__ x_scale,     // [M, n_tiles512]
    const uint8_t* __restrict__ q_weight,  // [d_out, d_in] (d_out % 16 == 0)
    const bf16_t* __restrict__ row_scale,  // [d_out]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    bf16_t* __restrict__ out_bf16,         // [M, d_out]
    int M,
    int d_in,
    int d_out,
    int has_bias
) {
#if __CUDA_ARCH__ >= 890
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3

    const int row_base = (blockIdx.x << 7) + (warp_id << 4);
    if (row_base >= d_out) return;

    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;
    const int m0 = (sub << 1) + 0;
    const int m1 = (sub << 1) + 1;
    const int m2 = 8 + m0;
    const int m3 = 8 + m1;
    const int n_tiles512 = d_in >> 9;

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    const uint8_t* w_r0_base = q_weight + (size_t)r0 * (size_t)d_in;
    const uint8_t* w_r1_base = q_weight + (size_t)r1 * (size_t)d_in;
    const uint8_t* x_g0_base = (gid < M) ? (x_fp8 + (size_t)gid * (size_t)d_in) : nullptr;
    const uint8_t* x_g1_base = (gid + 8 < M) ? (x_fp8 + (size_t)(gid + 8) * (size_t)d_in) : nullptr;

    for (int t = 0; t < n_tiles512; ++t) {
        const int tile_col = t << 9;
        float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
        float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;

        #pragma unroll 4
        for (int s = 0; s < 16; ++s) {
            const int col_k = tile_col + (s << 5);
            const unsigned int* w0_u32 = (const unsigned int*)(w_r0_base + col_k);
            const unsigned int* w1_u32 = (const unsigned int*)(w_r1_base + col_k);
            unsigned int a0 = __ldg(&w0_u32[sub]);
            unsigned int a1 = __ldg(&w1_u32[sub]);
            unsigned int a2 = __ldg(&w0_u32[4 + sub]);
            unsigned int a3 = __ldg(&w1_u32[4 + sub]);

            unsigned int b0 = 0U, b1 = 0U;
            if (x_g0_base != nullptr) {
                const unsigned int* xb0 = (const unsigned int*)(x_g0_base + col_k);
                b0 = __ldg(&xb0[sub]);
                b1 = __ldg(&xb0[4 + sub]);
            }
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0_0), "+f"(t0_1), "+f"(t0_2), "+f"(t0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );

            if (M > 8) {
                unsigned int b2 = 0U, b3 = 0U;
                if (x_g1_base != nullptr) {
                    const unsigned int* xb1 = (const unsigned int*)(x_g1_base + col_k);
                    b2 = __ldg(&xb1[sub]);
                    b3 = __ldg(&xb1[4 + sub]);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t1_0), "+f"(t1_1), "+f"(t1_2), "+f"(t1_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                );
            }
        }

        const float sc_m0 = (m0 < M) ? __ldg(&x_scale[m0 * n_tiles512 + t]) : 0.0f;
        const float sc_m1 = (m1 < M) ? __ldg(&x_scale[m1 * n_tiles512 + t]) : 0.0f;
        acc0_0 = fmaf(t0_0, sc_m0, acc0_0);
        acc0_1 = fmaf(t0_1, sc_m1, acc0_1);
        acc0_2 = fmaf(t0_2, sc_m0, acc0_2);
        acc0_3 = fmaf(t0_3, sc_m1, acc0_3);

        if (M > 8) {
            const float sc_m2 = (m2 < M) ? __ldg(&x_scale[m2 * n_tiles512 + t]) : 0.0f;
            const float sc_m3 = (m3 < M) ? __ldg(&x_scale[m3 * n_tiles512 + t]) : 0.0f;
            acc1_0 = fmaf(t1_0, sc_m2, acc1_0);
            acc1_1 = fmaf(t1_1, sc_m3, acc1_1);
            acc1_2 = fmaf(t1_2, sc_m2, acc1_2);
            acc1_3 = fmaf(t1_3, sc_m3, acc1_3);
        }
    }

    const float rs0 = bf16_to_f32(__ldg(&row_scale[r0]));
    const float rs1 = bf16_to_f32(__ldg(&row_scale[r1]));
    const float bv0 = has_bias ? bf16_to_f32(__ldg(&bias[r0])) : 0.0f;
    const float bv1 = has_bias ? bf16_to_f32(__ldg(&bias[r1])) : 0.0f;

    if (m0 < M) {
        out_bf16[(size_t)m0 * (size_t)d_out + r0] = f32_to_bf16(acc0_0 * rs0 + bv0);
        out_bf16[(size_t)m0 * (size_t)d_out + r1] = f32_to_bf16(acc0_2 * rs1 + bv1);
    }
    if (m1 < M) {
        out_bf16[(size_t)m1 * (size_t)d_out + r0] = f32_to_bf16(acc0_1 * rs0 + bv0);
        out_bf16[(size_t)m1 * (size_t)d_out + r1] = f32_to_bf16(acc0_3 * rs1 + bv1);
    }
    if (m2 < M) {
        out_bf16[(size_t)m2 * (size_t)d_out + r0] = f32_to_bf16(acc1_0 * rs0 + bv0);
        out_bf16[(size_t)m2 * (size_t)d_out + r1] = f32_to_bf16(acc1_2 * rs1 + bv1);
    }
    if (m3 < M) {
        out_bf16[(size_t)m3 * (size_t)d_out + r0] = f32_to_bf16(acc1_1 * rs0 + bv0);
        out_bf16[(size_t)m3 * (size_t)d_out + r1] = f32_to_bf16(acc1_3 * rs1 + bv1);
    }
#endif
}

extern "C" __global__ void quantize_bf16_to_fp8_rowwise_kernel(
    const bf16_t* __restrict__ x_in,   // [M, d_in] (d_in % 8 == 0)
    uint8_t* __restrict__ x_fp8_out,   // [M, d_in]
    float* __restrict__ x_scale_out,   // [M]
    int d_in
) {
    __shared__ float s_wmax[8];
    __shared__ float s_inv;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* row_u4 = (const uint4*)(x_in + (size_t)m * (size_t)d_in);
    const int n_vec8 = d_in >> 3;

    float amax = 0.0f;
    for (int i = tid; i < n_vec8; i += blockDim.x) {
        uint4 v = __ldg(&row_u4[i]);
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.x & 0xFFFFU))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.x >> 16))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.y & 0xFFFFU))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.y >> 16))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.z & 0xFFFFU))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.z >> 16))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.w & 0xFFFFU))));
        amax = fmaxf(amax, fabsf(bf16_to_f32((bf16_t)(v.w >> 16))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffU, amax, off));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();

    if (tid == 0) {
        float rmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_wmax[w]);
        float sc = (rmax > 1e-12f) ? (rmax * (1.0f / 448.0f)) : 1.0f;
        x_scale_out[m] = (rmax > 1e-12f) ? sc : 0.0f;
        s_inv = (rmax > 1e-12f) ? (448.0f / rmax) : 0.0f;
    }
    __syncthreads();

    const float inv = s_inv;
    uint2* dst_u2 = (uint2*)(x_fp8_out + (size_t)m * (size_t)d_in);
    for (int i = tid; i < n_vec8; i += blockDim.x) {
        uint4 v = __ldg(&row_u4[i]);
        unsigned short p0 = pack_f32x2_to_e4m3x2(bf16_to_f32((bf16_t)(v.x & 0xFFFFU)) * inv, bf16_to_f32((bf16_t)(v.x >> 16)) * inv);
        unsigned short p1 = pack_f32x2_to_e4m3x2(bf16_to_f32((bf16_t)(v.y & 0xFFFFU)) * inv, bf16_to_f32((bf16_t)(v.y >> 16)) * inv);
        unsigned short p2 = pack_f32x2_to_e4m3x2(bf16_to_f32((bf16_t)(v.z & 0xFFFFU)) * inv, bf16_to_f32((bf16_t)(v.z >> 16)) * inv);
        unsigned short p3 = pack_f32x2_to_e4m3x2(bf16_to_f32((bf16_t)(v.w & 0xFFFFU)) * inv, bf16_to_f32((bf16_t)(v.w >> 16)) * inv);
        uint2 out8;
        out8.x = ((unsigned int)p0) | (((unsigned int)p1) << 16);
        out8.y = ((unsigned int)p2) | (((unsigned int)p3) << 16);
        dst_u2[i] = out8;
    }
}

extern "C" __global__ void scale_fp8_mm_epilogue_bf16_kernel(
    const bf16_t* __restrict__ src_bf16,   // [M_pad, d_out]
    bf16_t* __restrict__ dst_bf16,         // [M, d_out] (may alias src_bf16!)
    const float* __restrict__ x_scale,     // [M]
    const bf16_t* __restrict__ row_scale,  // [d_out]
    const bf16_t* __restrict__ bias,       // [d_out] or nullptr
    int d_out,
    int has_bias
) {
    const int m = blockIdx.y;
    const float xs = __ldg(&x_scale[m]);
    if ((d_out & 7) == 0) {
        const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int n_vec8 = d_out >> 3;
        if (c8 >= n_vec8) return;
        const size_t off8 = ((size_t)m * (size_t)n_vec8) + (size_t)c8;
        const uint4 raw = ((const uint4*)src_bf16)[off8];
        const uint4 ws = __ldg(&((const uint4*)row_scale)[c8]);
        const uint4 bv = has_bias ? __ldg(&((const uint4*)bias)[c8]) : make_uint4(0U, 0U, 0U, 0U);

        unsigned int r_w[4] = {raw.x, raw.y, raw.z, raw.w};
        unsigned int s_w[4] = {ws.x, ws.y, ws.z, ws.w};
        unsigned int b_w[4] = {bv.x, bv.y, bv.z, bv.w};
        unsigned int o_w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0 = bf16_to_f32((bf16_t)(r_w[i] & 0xFFFFU)) * (xs * bf16_to_f32((bf16_t)(s_w[i] & 0xFFFFU)));
            float v1 = bf16_to_f32((bf16_t)(r_w[i] >> 16)) * (xs * bf16_to_f32((bf16_t)(s_w[i] >> 16)));
            if (has_bias) {
                v0 += bf16_to_f32((bf16_t)(b_w[i] & 0xFFFFU));
                v1 += bf16_to_f32((bf16_t)(b_w[i] >> 16));
            }
            o_w[i] = ((unsigned int)f32_to_bf16(v0)) | (((unsigned int)f32_to_bf16(v1)) << 16);
        }
        ((uint4*)dst_bf16)[off8] = make_uint4(o_w[0], o_w[1], o_w[2], o_w[3]);
        return;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_out) return;
    const float ws = bf16_to_f32(__ldg(&row_scale[c]));
    const float bv = has_bias ? bf16_to_f32(__ldg(&bias[c])) : 0.0f;
    const size_t idx = (size_t)m * (size_t)d_out + (size_t)c;
    dst_bf16[idx] = f32_to_bf16(bf16_to_f32(src_bf16[idx]) * (xs * ws) + bv);
}
"""

_QLIN_KERNELS_BY_DEVICE: Dict[int, Dict[str, Any]] = {}


def get_or_compile_quant_linear_kernels(device: torch.device) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx in _QLIN_KERNELS_BY_DEVICE:
        return _QLIN_KERNELS_BY_DEVICE[dev_idx]

    from torch.cuda._utils import _cuda_load_module
    from runtime.nvrtc_utils import compile_nvrtc_binary

    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(
            dev_idx, QUANT_LINEAR_CUDA_SOURCE, b"quant_linear.cu", use_fast_math=True
        )

        names = [
            "phase_c_linear_int8_kernel",
            "phase_c_linear_int8_vec16_kernel",
            "quantize_bf16_to_int8_tile512_kernel",
            "phase_c_linear_int8_dp4a_kernel",
            "phase_c_linear_int8_mma_kernel",
            "phase_c_linear_uint4_kernel",
            "phase_c_linear_uint4_vec16_kernel",
            "phase_c_linear_fp8_vec16_kernel",
            "quantize_bf16_to_fp8_tile512_kernel",
            "phase_c_linear_fp8_mma_kernel",
            "quantize_bf16_to_fp8_rowwise_kernel",
            "scale_fp8_mm_epilogue_bf16_kernel",
        ]
        kd = _cuda_load_module(mod_bin, names)
        kd["phase_c_linear_int8_kernel"].set_shared_memory_config(65536)
        kd["phase_c_linear_uint4_kernel"].set_shared_memory_config(65536)
        kd["libcuda"] = libcuda
        cap_maj, cap_min = torch.cuda.get_device_capability(dev_idx)
        kd["has_sm80_mma"] = bool(cap_maj >= 8)
        kd["has_sm89_fp8"] = bool((cap_maj > 8) or (cap_maj == 8 and cap_min >= 9))
        kd["one_f32"] = torch.ones((1,), dtype=torch.float32, device=f"cuda:{dev_idx}")
        # Static per-device scratch workspace for 100% CUDA-Graph-safe dynamic INT8 / FP8 activation quantization
        kd["dp4a_xq"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 16384), dtype=torch.int8, device=f"cuda:{dev_idx}")
        kd["dp4a_xs"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 32), dtype=torch.float32, device=f"cuda:{dev_idx}")
        kd["fp8_xq"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 16384), dtype=torch.uint8, device=f"cuda:{dev_idx}")
        kd["fp8_xs"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 32), dtype=torch.float32, device=f"cuda:{dev_idx}")

    _QLIN_KERNELS_BY_DEVICE[dev_idx] = kd
    return kd


@torch.no_grad()
def quantize_fp8_rowwise(
    weight_f32: torch.Tensor,
    target_device: str = "cuda:0",
    scale_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-wise symmetric `FP8` (`e4m3fn`, stored as `uint8` bytes + `[out_features, 1]` `scale_dtype` scale)."""
    w = weight_f32.to(device=target_device, dtype=torch.float32)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    sc = (amax * (1.0 / 448.0)).to(dtype=scale_dtype).contiguous()
    eff_sc = sc.float().clamp(min=1e-12)
    q_u8 = (w / eff_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return q_u8, sc


class PhaseCQuantLinear(nn.Module):
    """Hardware-packed `INT8` or `UINT4 (g=64)` Linear layer with register-fused NVRTC decode."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quant_mode: str,
        q_weight: torch.Tensor,
        scale: torch.Tensor,
        wmin: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 64,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> None:
        super().__init__()
        if quant_mode not in ("int8", "int4", "fp8"):
            raise ValueError(f"Unsupported quant_mode '{quant_mode}'.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quant_mode = quant_mode
        self.group_size = int(group_size)
        self.lut_pool = lut_pool

        self.register_buffer("q_weight", q_weight.contiguous(), persistent=True)
        self.register_buffer("scale", scale.contiguous(), persistent=True)
        if wmin is not None:
            self.register_buffer("wmin", wmin.contiguous(), persistent=True)
        else:
            self.wmin = None
        if bias is not None:
            self.register_buffer("bias", bias.contiguous(), persistent=True)
        else:
            self.bias = None

        self.d_pad = int(q_weight.shape[1] * 2) if quant_mode == "int4" else self.in_features
        self.pad_len = self.d_pad - self.in_features

        self._bound_ready: bool = False
        self._x_ptr = ctypes.c_void_p(0)
        self._out_ptr = ctypes.c_void_p(0)
        self._M = ctypes.c_int(1)
        self._refs: List[Any] = []
        self._c_args: Any = None
        self._q_args: Any = None
        self._q_func: Any = None
        self._kernel_func: Any = None
        self._libcuda: Any = None
        self._use_int8_dp4a = (
            self.quant_mode == "int8"
            and (self.in_features & 511) == 0
            and self.in_features <= 16384
            and (self.in_features * self.out_features) >= 1_048_576
        )
        self._use_int8_mma = False
        self._use_fp8_mma = False
        self._use_int8_vec16 = (self.quant_mode in ("int8", "fp8") and (self.in_features & 15) == 0)
        self._use_uint4_vec16 = (
            self.quant_mode == "int4"
            and self.group_size == 64
            and (self.in_features & 63) == 0
            and self.pad_len == 0
        )
        self._v16_grid_x = (self.out_features + 7) // 8
        self._v16_block_x = 256 if (self._use_int8_dp4a or self._use_int8_vec16 or self._use_uint4_vec16 or self.quant_mode == "fp8") else 128
        self._block_x = self._v16_block_x
        self._grid_x = (self.out_features + 7) // 8 if (self._use_int8_dp4a or self._use_int8_vec16 or self._use_uint4_vec16 or self.quant_mode == "fp8") else (self.out_features + 3) // 4
        self._n_tiles512 = self.in_features >> 9

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        quant_mode: str = "int8",
        group_size: int = 64,
        target_device: str = "cuda:0",
        scale_dtype: torch.dtype = torch.bfloat16,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> "PhaseCQuantLinear":
        w_fp32 = linear.weight.detach().to(device=target_device, dtype=torch.float32)
        bias_bf = (
            linear.bias.detach().to(device=target_device, dtype=scale_dtype).contiguous()
            if linear.bias is not None
            else None
        )
        if quant_mode == "fp8":
            q_fp8, sc_bf = quantize_fp8_rowwise(w_fp32, target_device=target_device, scale_dtype=scale_dtype)
            del w_fp32
            return cls(
                in_features=linear.in_features,
                out_features=linear.out_features,
                quant_mode="fp8",
                q_weight=q_fp8,
                scale=sc_bf,
                wmin=None,
                bias=bias_bf,
                group_size=group_size,
                lut_pool=lut_pool,
            )
        elif quant_mode == "int8":
            q_i8, sc_bf = quantize_int8_rowwise(w_fp32, s_in=None, target_device=target_device, scale_dtype=scale_dtype)
            del w_fp32
            return cls(
                in_features=linear.in_features,
                out_features=linear.out_features,
                quant_mode="int8",
                q_weight=q_i8,
                scale=sc_bf,
                wmin=None,
                bias=bias_bf,
                group_size=group_size,
                lut_pool=lut_pool,
            )
        else:
            p_u8, mn_bf, sc_bf, _ = quantize_and_pack_uint4_group(
                w_fp32, s_in=None, group_size=group_size, target_device=target_device, scale_dtype=scale_dtype
            )
            del w_fp32
            return cls(
                in_features=linear.in_features,
                out_features=linear.out_features,
                quant_mode="int4",
                q_weight=p_u8,
                scale=sc_bf,
                wmin=mn_bf,
                bias=bias_bf,
                group_size=group_size,
                lut_pool=lut_pool,
            )

    @classmethod
    @torch.no_grad()
    def from_linear_int8_chunked(
        cls,
        linear: nn.Linear,
        target_device: str = "cuda:0",
        scale_dtype: torch.dtype = torch.bfloat16,
        chunk_rows: int = 16384,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> "PhaseCQuantLinear":
        """Low-VRAM chunked row-wise INT8 quantization for huge vocab projections (`lm_head`)."""
        dev = torch.device(target_device)
        out_f, in_f = int(linear.out_features), int(linear.in_features)
        q_i8 = torch.empty((out_f, in_f), dtype=torch.int8, device=dev)
        sc_bf = torch.empty((out_f, 1), dtype=scale_dtype, device=dev)
        w_src = linear.weight.detach()
        for r0 in range(0, out_f, chunk_rows):
            r1 = min(out_f, r0 + chunk_rows)
            w_blk = w_src[r0:r1].to(device=dev, dtype=torch.float32)
            sc_blk = (w_blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(scale_dtype)
            q_blk = torch.clamp(torch.round(w_blk / sc_blk.float()), -127.0, 127.0).to(torch.int8)
            q_i8[r0:r1].copy_(q_blk)
            sc_bf[r0:r1].copy_(sc_blk)
            del w_blk, sc_blk, q_blk
        bias_bf = (
            linear.bias.detach().to(device=dev, dtype=scale_dtype).contiguous()
            if linear.bias is not None
            else None
        )
        return cls(
            in_features=in_f,
            out_features=out_f,
            quant_mode="int8",
            q_weight=q_i8,
            scale=sc_bf,
            wmin=None,
            bias=bias_bf,
            group_size=64,
            lut_pool=lut_pool,
        )

    @classmethod
    @torch.no_grad()
    def from_weight_fp8_chunked(
        cls,
        w_src: torch.Tensor,
        target_device: str = "cuda:0",
        scale_dtype: torch.dtype = torch.bfloat16,
        bias: Optional[torch.Tensor] = None,
        chunk_rows: int = 16384,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> "PhaseCQuantLinear":
        """Low-VRAM chunked row-wise `FP8` (`e4m3fn`) quantization for huge vocab projections (`lm_head`)."""
        dev = torch.device(target_device)
        out_f, in_f = int(w_src.shape[0]), int(w_src.shape[1])
        q_u8 = torch.empty((out_f, in_f), dtype=torch.uint8, device=dev)
        sc_bf = torch.empty((out_f, 1), dtype=scale_dtype, device=dev)
        for r0 in range(0, out_f, chunk_rows):
            r1 = min(out_f, r0 + chunk_rows)
            w_blk = w_src[r0:r1].to(device=dev, dtype=torch.float32)
            amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            sc_blk = (amax * (1.0 / 448.0)).to(dtype=scale_dtype)
            q_blk = (w_blk / sc_blk.float().clamp(min=1e-12)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
            q_u8[r0:r1].copy_(q_blk)
            sc_bf[r0:r1].copy_(sc_blk)
            del w_blk, amax, sc_blk, q_blk
        bias_bf = bias.detach().to(device=dev, dtype=scale_dtype).contiguous() if bias is not None else None
        return cls(
            in_features=in_f,
            out_features=out_f,
            quant_mode="fp8",
            q_weight=q_u8,
            scale=sc_bf,
            wmin=None,
            bias=bias_bf,
            group_size=64,
            lut_pool=lut_pool,
        )

    @classmethod
    @torch.no_grad()
    def from_int8_to_int4(
        cls,
        q_weight_i8: torch.Tensor,
        scale: torch.Tensor,
        in_features: int,
        out_features: int,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 64,
        target_device: str = "cuda:0",
        scale_dtype: torch.dtype = torch.bfloat16,
        lut_pool: Optional[SharedQuantLUTPool] = None,
    ) -> "PhaseCQuantLinear":
        """Re-quantizes a stored `INT8` `PhaseCQuantLinear` weight to `UINT4 (g=64)` (`uint4_vec16`) at load time."""
        dev = torch.device(target_device)
        w_fp32 = q_weight_i8.to(device=dev, dtype=torch.float32) * scale.to(device=dev, dtype=torch.float32)
        p_u8, mn_bf, sc_bf, _ = quantize_and_pack_uint4_group(
            w_fp32, s_in=None, group_size=group_size, target_device=target_device, scale_dtype=scale_dtype
        )
        del w_fp32
        bias_bf = bias.detach().to(device=dev, dtype=scale_dtype).contiguous() if bias is not None else None
        return cls(
            in_features=int(in_features),
            out_features=int(out_features),
            quant_mode="int4",
            q_weight=p_u8,
            scale=sc_bf,
            wmin=mn_bf,
            bias=bias_bf,
            group_size=group_size,
            lut_pool=lut_pool,
        )

    def vram_bytes(self) -> int:
        total = int(self.q_weight.numel() * self.q_weight.element_size() + self.scale.numel() * self.scale.element_size())
        if self.wmin is not None:
            total += int(self.wmin.numel() * self.wmin.element_size())
        if self.bias is not None:
            total += int(self.bias.numel() * self.bias.element_size())
        return total

    def _init_cuda_launcher(self) -> None:
        kd = get_or_compile_quant_linear_kernels(self.q_weight.device)
        self._libcuda = kd["libcuda"]
        has_bias = 1 if self.bias is not None else 0
        bias_ptr_val = self.bias.data_ptr() if self.bias is not None else 0

        refs: List[Any] = []
        if self.quant_mode == "fp8":
            self._use_fp8_mma = bool(
                kd.get("has_sm89_fp8", False)
                and (self.in_features & 511) == 0
                and (self.out_features & 15) == 0
                and self.in_features <= 16384
            )
            self._v16_func = kd["phase_c_linear_fp8_vec16_kernel"].func
            self._v16_grid_x = (self.out_features + 7) // 8
            if self._use_fp8_mma:
                self._q_func = kd["quantize_bf16_to_fp8_tile512_kernel"].func
                self._kernel_func = kd["phase_c_linear_fp8_mma_kernel"].func
                self._grid_x = (self.out_features + 127) // 128
                q_spec = [
                    self._x_ptr,
                    kd["fp8_xq"],
                    kd["fp8_xs"],
                    self.in_features,
                    self._n_tiles512,
                ]
                q_arr = (ctypes.c_void_p * len(q_spec))()
                for i, item in enumerate(q_spec):
                    if isinstance(item, torch.Tensor):
                        p = ctypes.c_void_p(item.data_ptr())
                        refs.append(p)
                        q_arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
                    elif isinstance(item, (ctypes.c_void_p, ctypes.c_int)):
                        refs.append(item)
                        q_arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
                    elif isinstance(item, int):
                        ci = ctypes.c_int(item)
                        refs.append(ci)
                        q_arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
                self._q_args = q_arr
                v16_spec = [
                    self._x_ptr,
                    self.q_weight,
                    self.scale,
                    ctypes.c_void_p(bias_ptr_val),
                    self._out_ptr,
                    self._M,
                    self.in_features,
                    self.out_features,
                    has_bias,
                ]
                v16_arr = (ctypes.c_void_p * len(v16_spec))()
                for i, item in enumerate(v16_spec):
                    if isinstance(item, torch.Tensor):
                        p = ctypes.c_void_p(item.data_ptr())
                        refs.append(p)
                        v16_arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
                    elif isinstance(item, (ctypes.c_void_p, ctypes.c_int)):
                        refs.append(item)
                        v16_arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
                    elif isinstance(item, int):
                        ci = ctypes.c_int(item)
                        refs.append(ci)
                        v16_arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
                self._v16_args = v16_arr
                spec = [
                    kd["fp8_xq"],
                    kd["fp8_xs"],
                    self.q_weight,
                    self.scale,
                    ctypes.c_void_p(bias_ptr_val),
                    self._out_ptr,
                    self._M,
                    self.in_features,
                    self.out_features,
                    has_bias,
                ]
            else:
                self._kernel_func = kd["phase_c_linear_fp8_vec16_kernel"].func
                self._grid_x = (self.out_features + 7) // 8
                spec = [
                    self._x_ptr,
                    self.q_weight,
                    self.scale,
                    ctypes.c_void_p(bias_ptr_val),
                    self._out_ptr,
                    self._M,
                    self.in_features,
                    self.out_features,
                    has_bias,
                ]
        elif self.quant_mode == "int8" and self._use_int8_dp4a:
            self._use_int8_mma = bool(
                kd.get("has_sm80_mma", False)
                and (self.out_features & 15) == 0
                and os.environ.get("TMMU_ENABLE_INT8_MMA", "").strip() == "1"
            )
            self._q_func = kd["quantize_bf16_to_int8_tile512_kernel"].func
            if self._use_int8_mma:
                self._kernel_func = kd["phase_c_linear_int8_mma_kernel"].func
                if self.out_features <= 4096:
                    self._block_x = 64   # 2 warps = 32 rows/CTA -> saturates 128 SMs even on 512..4096 out_features!
                    self._grid_x = (self.out_features + 31) // 32
                else:
                    self._block_x = 256  # 8 warps = 128 rows/CTA
                    self._grid_x = (self.out_features + 127) // 128
            else:
                self._kernel_func = kd["phase_c_linear_int8_dp4a_kernel"].func
                self._block_x = 256
                self._grid_x = (self.out_features + 7) // 8
            self._v16_func = kd["phase_c_linear_int8_vec16_kernel"].func
            q_spec = [
                self._x_ptr,
                kd["dp4a_xq"],
                kd["dp4a_xs"],
                self.in_features,
                self._n_tiles512,
            ]
            q_arr = (ctypes.c_void_p * len(q_spec))()
            for i, item in enumerate(q_spec):
                if isinstance(item, torch.Tensor):
                    p = ctypes.c_void_p(item.data_ptr())
                    refs.append(p)
                    q_arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
                elif isinstance(item, (ctypes.c_void_p, ctypes.c_int)):
                    refs.append(item)
                    q_arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
                elif isinstance(item, int):
                    ci = ctypes.c_int(item)
                    refs.append(ci)
                    q_arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
            self._q_args = q_arr
            v16_spec = [
                self._x_ptr,
                self.q_weight,
                self.scale,
                ctypes.c_void_p(bias_ptr_val),
                self._out_ptr,
                self._M,
                self.in_features,
                self.out_features,
                has_bias,
            ]
            v16_arr = (ctypes.c_void_p * len(v16_spec))()
            for i, item in enumerate(v16_spec):
                if isinstance(item, torch.Tensor):
                    p = ctypes.c_void_p(item.data_ptr())
                    refs.append(p)
                    v16_arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
                elif isinstance(item, (ctypes.c_void_p, ctypes.c_int)):
                    refs.append(item)
                    v16_arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
                elif isinstance(item, int):
                    ci = ctypes.c_int(item)
                    refs.append(ci)
                    v16_arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
            self._v16_args = v16_arr
            spec = [
                kd["dp4a_xq"],
                kd["dp4a_xs"],
                self.q_weight,
                self.scale,
                ctypes.c_void_p(bias_ptr_val),
                self._out_ptr,
                self._M,
                self.in_features,
                self.out_features,
                has_bias,
            ]
        elif self.quant_mode == "int8":
            self._kernel_func = (
                kd["phase_c_linear_int8_vec16_kernel"].func
                if self._use_int8_vec16
                else kd["phase_c_linear_int8_kernel"].func
            )
            spec = [
                self._x_ptr,
                self.q_weight,
                self.scale,
                ctypes.c_void_p(bias_ptr_val),
                self._out_ptr,
                self._M,
                self.in_features,
                self.out_features,
                has_bias,
            ]
        elif self.quant_mode == "int4" and self._use_uint4_vec16:
            assert self.wmin is not None
            self._kernel_func = kd["phase_c_linear_uint4_vec16_kernel"].func
            spec = [
                self._x_ptr,
                self.q_weight,
                self.wmin,
                self.scale,
                ctypes.c_void_p(bias_ptr_val),
                self._out_ptr,
                self._M,
                self.in_features,
                self.out_features,
                has_bias,
            ]
        else:
            assert self.wmin is not None
            self._kernel_func = kd["phase_c_linear_uint4_kernel"].func
            spec = [
                self._x_ptr,
                self.q_weight,
                self.wmin,
                self.scale,
                ctypes.c_void_p(bias_ptr_val),
                self._out_ptr,
                self._M,
                self.in_features,
                self.out_features,
                int(self.q_weight.shape[1]),
                int(self.wmin.shape[1]),
                self.group_size,
                has_bias,
            ]

        arr = (ctypes.c_void_p * len(spec))()
        for i, item in enumerate(spec):
            if isinstance(item, torch.Tensor):
                p = ctypes.c_void_p(item.data_ptr())
                refs.append(p)
                arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
            elif isinstance(item, (ctypes.c_void_p, ctypes.c_int)):
                refs.append(item)
                arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
            elif isinstance(item, int):
                ci = ctypes.c_int(item)
                refs.append(ci)
                arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
        self._refs = refs
        self._c_args = arr
        self._bound_ready = True

    def _forward_fp8_scaled_mm(self, flat_x: torch.Tensor, M: int, orig_shape: Tuple[int, ...], orig_dtype: torch.dtype) -> torch.Tensor:
        kd = get_or_compile_quant_linear_kernels(flat_x.device)
        libcuda = kd["libcuda"]
        sh = torch.cuda.current_stream(flat_x.device)._as_parameter_
        x_bf = flat_x.contiguous() if flat_x.dtype == torch.bfloat16 else flat_x.to(torch.bfloat16).contiguous()

        m_pad = (M + 15) & ~15
        if m_pad == 16 and self.in_features <= 16384:
            xq_pad_u8 = kd["fp8_xq"].view(-1)[: 16 * self.in_features].view(16, self.in_features)
            xs_f32 = kd["fp8_xs"][:, 0]
        else:
            req_el = m_pad * self.in_features
            pf_xq = kd.get("fp8_pf_xq")
            pf_xs = kd.get("fp8_pf_xs")
            if pf_xq is None or int(pf_xq.numel()) < req_el:
                pf_xq = torch.empty((max(req_el, 4096 * self.in_features),), dtype=torch.uint8, device=x_bf.device)
                kd["fp8_pf_xq"] = pf_xq
            if pf_xs is None or int(pf_xs.numel()) < m_pad:
                pf_xs = torch.empty((max(m_pad, 4096),), dtype=torch.float32, device=x_bf.device)
                kd["fp8_pf_xs"] = pf_xs
            xq_pad_u8 = pf_xq[:req_el].view(m_pad, self.in_features)
            xs_f32 = pf_xs[:m_pad]

        px, pq, ps, cd = (
            ctypes.c_void_p(x_bf.data_ptr()),
            ctypes.c_void_p(xq_pad_u8.data_ptr()),
            ctypes.c_void_p(xs_f32.data_ptr()),
            ctypes.c_int(self.in_features),
        )
        q_args = (ctypes.c_void_p * 4)(
            ctypes.cast(ctypes.byref(px), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(pq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(ps), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(cd), ctypes.c_void_p),
        )
        rq = libcuda.cuLaunchKernel(
            kd["quantize_bf16_to_fp8_rowwise_kernel"].func, M, 1, 1, 256, 1, 1, 0, sh, q_args, None
        )
        if rq != 0:
            raise RuntimeError(f"quantize_bf16_to_fp8_rowwise_kernel failed with CUDA error {rq}")

        y_pad_bf = torch._scaled_mm(
            xq_pad_u8.view(torch.float8_e4m3fn),
            self.q_weight.view(torch.float8_e4m3fn).t(),
            scale_a=kd["one_f32"],
            scale_b=kd["one_f32"],
            out_dtype=torch.bfloat16,
        )
        out_bf = y_pad_bf if M == m_pad else y_pad_bf[:M]
        psrc, pdst, prs, pb, cdo, chb = (
            ctypes.c_void_p(y_pad_bf.data_ptr()),
            ctypes.c_void_p(out_bf.data_ptr()),
            ctypes.c_void_p(self.scale.data_ptr()),
            ctypes.c_void_p(self.bias.data_ptr() if self.bias is not None else 0),
            ctypes.c_int(self.out_features),
            ctypes.c_int(1 if self.bias is not None else 0),
        )
        e_args = (ctypes.c_void_p * 7)(
            ctypes.cast(ctypes.byref(psrc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(pdst), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(ps), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(prs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(pb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(cdo), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(chb), ctypes.c_void_p),
        )
        n_units = (self.out_features >> 3) if (self.out_features & 7) == 0 else self.out_features
        re_rc = libcuda.cuLaunchKernel(
            kd["scale_fp8_mm_epilogue_bf16_kernel"].func,
            (n_units + 255) // 256,
            M,
            1,
            256,
            1,
            1,
            0,
            sh,
            e_args,
            None,
        )
        if re_rc != 0:
            raise RuntimeError(f"scale_fp8_mm_epilogue_bf16_kernel failed with CUDA error {re_rc}")
        out = out_bf.view(*orig_shape[:-1], self.out_features)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        flat_x = x.reshape(-1, self.in_features)
        M = int(flat_x.shape[0])

        if (
            self.quant_mode == "fp8"
            and M >= 2
            and flat_x.is_cuda
            and self.scale.dtype == torch.bfloat16
            and hasattr(torch, "_scaled_mm")
            and hasattr(torch, "float8_e4m3fn")
            and (self.in_features & 15) == 0
            and (self.out_features & 15) == 0
        ):
            kd = get_or_compile_quant_linear_kernels(flat_x.device)
            if kd.get("has_sm89_fp8", False):
                return self._forward_fp8_scaled_mm(flat_x, M, orig_shape, orig_dtype)

        if 1 <= M <= MAX_FUSED_DECODE_TOKENS and flat_x.is_cuda and self.scale.dtype == torch.bfloat16:
            if not self._bound_ready:
                self._init_cuda_launcher()
            x_bf = flat_x.contiguous() if flat_x.dtype == torch.bfloat16 else flat_x.to(torch.bfloat16).contiguous()
            out_bf = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=x_bf.device)
            self._x_ptr.value = x_bf.data_ptr()
            self._out_ptr.value = out_bf.data_ptr()
            self._M.value = M
            stream_h = torch.cuda.current_stream(x_bf.device)._as_parameter_
            if (self._use_int8_dp4a or self._use_fp8_mma) and M == 1:
                res = self._libcuda.cuLaunchKernel(
                    self._v16_func, self._v16_grid_x, 1, 1, self._v16_block_x, 1, 1, 0, stream_h, self._v16_args, None
                )
            elif self._use_int8_dp4a or self._use_fp8_mma:
                rq = self._libcuda.cuLaunchKernel(
                    self._q_func, self._n_tiles512, M, 1, 128, 1, 1, 0, stream_h, self._q_args, None
                )
                if rq != 0:
                    raise RuntimeError(f"tile512 activation quantize kernel failed with CUDA error {rq}")
                res = self._libcuda.cuLaunchKernel(
                    self._kernel_func, self._grid_x, 1, 1, self._block_x, 1, 1, 0, stream_h, self._c_args, None
                )
            else:
                smem_b = 0 if (self._use_int8_vec16 or self._use_uint4_vec16 or self.quant_mode == "fp8") else (M * 1024 * 4)
                res = self._libcuda.cuLaunchKernel(
                    self._kernel_func, self._grid_x, 1, 1, self._block_x, 1, 1, smem_b, stream_h, self._c_args, None
                )
            if res != 0:
                raise RuntimeError(f"PhaseCQuantLinear kernel launch failed with CUDA error {res}")
            out = out_bf.view(*orig_shape[:-1], self.out_features)
            return out if out.dtype == orig_dtype else out.to(orig_dtype)

        # Batched Tensor Core path for prompt prefill (`M > 16`)
        dt = self.scale.dtype
        x_dt = flat_x.to(dt)
        if self.quant_mode == "fp8":
            w = self.q_weight.view(torch.float8_e4m3fn).to(dt) * self.scale
            y = x_dt @ w.T
        elif self.quant_mode == "int8":
            w = self.q_weight.to(dt) * self.scale
            y = x_dt @ w.T
        else:
            assert self.wmin is not None and self.lut_pool is not None
            n_grp = self.wmin.shape[1]
            q_bf = F.embedding(self.q_weight.to(torch.int32), self.lut_pool.lut_uint4).view(
                self.out_features, n_grp, self.group_size
            )
            w_pad = (q_bf * self.scale + self.wmin).view(self.out_features, self.d_pad)
            x_p = F.pad(x_dt, (0, self.pad_len), value=0.0) if self.pad_len > 0 else x_dt
            y = x_p @ w_pad.T
        if self.bias is not None:
            y = y + self.bias
        return y.view(*orig_shape[:-1], self.out_features).to(orig_dtype)

    def to_nvfp4(self) -> Any:
        """Load-time zero-recompile repack of this `PhaseCQuantLinear` to Blackwell `sm_120a` `NVFP4Linear`."""
        from runtime.sm120_nvfp4_kernels import NVFP4Linear, quantize_to_nvfp4

        if self.in_features % 64 != 0:
            raise ValueError(f"NVFP4 requires in_features % 64 == 0, got {self.in_features}")
        dt = torch.float32
        if self.quant_mode == "fp8":
            w = self.q_weight.view(torch.float8_e4m3fn).to(dt) * self.scale.to(dt)
        elif self.quant_mode == "int8":
            w = self.q_weight.to(dt) * self.scale.to(dt)
        else:
            assert self.wmin is not None and self.lut_pool is not None
            n_grp = self.wmin.shape[1]
            q_bf = F.embedding(self.q_weight.to(torch.int32), self.lut_pool.lut_uint4).view(
                self.out_features, n_grp, self.group_size
            )
            w = (q_bf.to(dt) * self.scale.to(dt) + self.wmin.to(dt)).view(self.out_features, self.d_pad)[
                :, : self.in_features
            ]
        q_fp4, scales_u8, tscale = quantize_to_nvfp4(w)
        return NVFP4Linear(
            in_features=self.in_features,
            out_features=self.out_features,
            q_fp4=q_fp4,
            scales_ue4m3=scales_u8,
            tensor_scale=tscale,
            bias=self.bias,
        )
