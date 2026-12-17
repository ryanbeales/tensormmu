"""Blackwell (`sm_120a`) Native `NVFP4` (`e2m1` + `ue4m3` Block-16) NVRTC Tensor Core Kernels.

Self-contained NVRTC kernels (zero `#include`s, zero `nvcc`/`cpp_extension` dependencies) targeting
NVIDIA Blackwell (`sm_120a`, PTX 8.7+, CUDA 12.8+) block-scaled Tensor Core instructions:
  - `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
  - `cvt.rn.satfinite.e2m1x2.f32` (8-way register-packed FP32 -> E2M1 activation quantization)
  - `cvt.rn.satfinite.e4m3x2.f32` (hardware UE4M3 block-16 micro-scale conversion)

Includes:
  1. Pure-PyTorch CPU/GPU `quantize_to_nvfp4` / `dequantize_from_nvfp4` reference & load-time repacker
     (`4.50 bpw`: 4-bit `e2m1` weights + 8-bit `ue4m3` scale per 16 elements + FP32 tensor scale).
  2. `NVFP4Linear` (`nvfp4_quant_act_bf16_kernel` + `nvfp4_mma_linear_kernel`) for dense trunk,
     shared MLP, `GatedDeltaNet`, and `lm_head` layers on `sm_120` GPUs.
  3. L1 Sparse-MoE `NVFP4` kernels (`nvfp4_moe_gate_up_act_kernel` + `nvfp4_moe_down_accum_kernel`)
     supporting both SwiGLU (Qwen4) and GeGLU (Gemma 4) inside zero-sync CUDA Graphs.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from runtime.nvrtc_utils import compile_nvrtc_binary, supports_sm120a_nvfp4


# =============================================================================
# Pure-PyTorch NVFP4 (E2M1 + UE4M3 block-16) Quantizer & Dequantizer (CPU/GPU)
# =============================================================================

# Representable positive E2M1 magnitudes (codes 0..7); codes 8..15 are negated.
_E2M1_POS_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints for round-to-nearest-even quantization into codes 0..7.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _float_to_ue4m3_u8(x: torch.Tensor) -> torch.Tensor:
    """Converts non-negative float32 tensor `x` to unsigned FP8 E4M3FN bytes (`uint8`, `0x00..0x7E`)."""
    xc = x.float().clamp(0.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return xc.to(torch.float8_e4m3fn).view(torch.uint8) & 0x7F
    # Pure-math fallback if an older CPU build lacks `float8_e4m3fn`
    out = torch.zeros_like(xc, dtype=torch.uint8)
    nz = xc > 0
    if nz.any():
        v = xc[nz]
        # Normal range: exp in [1..15], bias=7 -> 2^(e-7) * (1 + m/8)
        e_floor = torch.floor(torch.log2(v)).clamp(-9.0, 8.0)
        is_sub = e_floor < -6.0
        code = torch.zeros_like(v, dtype=torch.int32)
        if is_sub.any():
            # Subnormal: m * 2^-9, m in 0..7
            m_sub = torch.round(v[is_sub] * 512.0).clamp(0.0, 7.0).to(torch.int32)
            code[is_sub] = m_sub
        if (~is_sub).any():
            vn = v[~is_sub]
            en = e_floor[~is_sub]
            exp_bits = (en + 7.0).to(torch.int32)
            mant = torch.round((vn / torch.pow(2.0, en) - 1.0) * 8.0).to(torch.int32)
            carry = mant >= 8
            mant = torch.where(carry, torch.zeros_like(mant), mant)
            exp_bits = torch.where(carry, exp_bits + 1, exp_bits)
            raw = ((exp_bits << 3) | (mant & 7)).clamp(0, 0x7E)
            code[~is_sub] = raw
        out[nz] = code.to(torch.uint8)
    return out


def _ue4m3_u8_to_float(u8: torch.Tensor) -> torch.Tensor:
    """Decodes unsigned FP8 E4M3FN bytes (`uint8`, `0x00..0x7E`) to `float32`."""
    clean = u8.to(torch.uint8) & 0x7F
    if hasattr(torch, "float8_e4m3fn"):
        return clean.view(torch.float8_e4m3fn).float()
    exp = ((clean >> 3) & 0x0F).to(torch.float32)
    mant = (clean & 0x07).to(torch.float32)
    sub = mant * (2.0 ** -9)
    norm = (1.0 + mant / 8.0) * torch.pow(2.0, exp - 7.0)
    return torch.where(exp == 0, sub, norm)


def quantize_to_nvfp4(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Quantizes a 2D weight matrix `[D_out, D_in]` (`D_in % 64 == 0`) to NVFP4 (`e2m1` + `ue4m3` block-16).

    Returns:
        `(q_fp4_u8, scales_ue4m3_u8, tensor_scale_f32)` where:
        - `q_fp4_u8`: `[D_out, D_in // 2]` `uint8` (low nibble = even col, high nibble = odd col)
        - `scales_ue4m3_u8`: `[D_out, D_in // 16]` `uint8` (`ue4m3` block-16 scales)
        - `tensor_scale_f32`: `float` global tensor scale
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    d_out, d_in = int(weight.shape[0]), int(weight.shape[1])
    if d_in % 64 != 0:
        raise ValueError(f"NVFP4 requires D_in divisible by 64, got D_in={d_in}")

    dev = weight.device
    wf = weight.detach().float()
    global_amax = float(wf.abs().amax().item()) if wf.numel() > 0 else 0.0
    # Target largest block scale = 256.0 (exact power of 2 in ue4m3, well below 448.0 saturation)
    tensor_scale = (global_amax / (6.0 * 256.0)) if global_amax > 0.0 else 1.0

    blocks = wf.view(d_out, d_in // 16, 16)
    blk_amax = blocks.abs().amax(dim=-1)  # [D_out, D_in // 16]
    s_raw = blk_amax / (6.0 * tensor_scale)
    scales_u8 = _float_to_ue4m3_u8(s_raw)
    s_eff = (_ue4m3_u8_to_float(scales_u8) * tensor_scale).unsqueeze(-1)  # [D_out, D_in // 16, 1]

    safe_s = torch.where(s_eff > 0.0, s_eff, torch.ones_like(s_eff))
    norm_w = torch.where(s_eff > 0.0, blocks / safe_s, torch.zeros_like(blocks))

    sign = (norm_w < 0.0).to(torch.uint8) << 3
    abs_w = norm_w.abs()

    # Round-to-nearest E2M1 magnitude code (0..7)
    mids = torch.tensor(_E2M1_MIDPOINTS, device=dev, dtype=torch.float32)
    mag_code = torch.bucketize(abs_w, mids).to(torch.uint8)
    # Round ties to even (0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6)
    q_nib = (sign | mag_code).view(d_out, d_in)

    lo = q_nib[:, 0::2]
    hi = q_nib[:, 1::2]
    q_packed = (lo | (hi << 4)).contiguous()
    return q_packed, scales_u8.contiguous(), float(tensor_scale)


def dequantize_from_nvfp4(
    q_fp4_u8: torch.Tensor,
    scales_ue4m3_u8: torch.Tensor,
    tensor_scale: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantizes packed NVFP4 `(q_fp4_u8, scales_ue4m3_u8, tensor_scale)` back to `[D_out, D_in]`."""
    d_out, half_in = int(q_fp4_u8.shape[0]), int(q_fp4_u8.shape[1])
    d_in = half_in * 2
    dev = q_fp4_u8.device

    lut = torch.tensor(
        list(_E2M1_POS_VALS) + [-v for v in _E2M1_POS_VALS],
        device=dev,
        dtype=torch.float32,
    )
    lo = (q_fp4_u8 & 0x0F).to(torch.long)
    hi = ((q_fp4_u8 >> 4) & 0x0F).to(torch.long)
    nibs = torch.stack((lo, hi), dim=-1).view(d_out, d_in)
    vals = lut[nibs].view(d_out, d_in // 16, 16)
    scales = (_ue4m3_u8_to_float(scales_ue4m3_u8) * float(tensor_scale)).unsqueeze(-1)
    return (vals * scales).view(d_out, d_in).to(dtype=dtype)


# =============================================================================
# Blackwell `sm_120a` NVRTC CUDA Source (Linear + Sparse MoE NVFP4 Kernels)
# =============================================================================

_SM120_NVFP4_CUDA_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __int_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    unsigned int bits = __float_as_int(f);
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return (uint16_t)(bits >> 16);
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_gelu_tanh(float x) {
    const float k = 0.7978845608028654f; // sqrt(2 / pi)
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x3)));
}

__device__ __forceinline__ float apply_gated_act(float g, int act_type) {
    return (act_type == 1) ? fast_gelu_tanh(g) : fast_silu(g);
}

__device__ __forceinline__ unsigned int cvt_f32x8_to_e2m1x8(
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7
) {
    unsigned int out;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3),
          "f"(a4), "f"(a5), "f"(a6), "f"(a7)
    );
    return out;
}

__device__ __forceinline__ uint8_t cvt_f32_to_ue4m3(float s) {
    unsigned short out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(0.0f), "f"(s));
    return (uint8_t)(out & 0x7FU);
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
    unsigned int e = (u >> 3) & 0x0FU;
    unsigned int m = u & 0x07U;
    if (e == 0U) {
        return (float)m * 0.001953125f; // 2^-9
    }
    unsigned int f32_bits = ((e + 120U) << 23) | (m << 20);
    return __int_as_float((int)f32_bits);
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb
) {
    const unsigned short bid = 0;
    const unsigned short tid_id = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {%12, %13}, "
        "%11, {%12, %13};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb),
          "h"(bid), "h"(tid_id)
    );
}

// -----------------------------------------------------------------------------
// 1. Dynamic BF16 -> NVFP4 Activation Quantizer (1 CTA per row, 256 threads)
//    Produces `x_fp4 [M, D_in/2]`, `x_scales [M, D_in/16]`, `x_row_scale [M]`.
// -----------------------------------------------------------------------------
extern "C" __global__ void nvfp4_quant_act_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ x_row_scale,
    int M,
    int d_in
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const uint16_t* x_row = x_bf16 + (size_t)row * (size_t)d_in;
    const int tid = threadIdx.x;

    // Pass 1: Row amax for per-row tensor_scale (zero host sync!)
    float local_max = 0.0f;
    for (int col = tid; col < d_in; col += blockDim.x) {
        float v = fabsf(bf16_to_f32(__ldg(&x_row[col])));
        local_max = fmaxf(local_max, v);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    __shared__ float s_warp_max[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();

    __shared__ float s_row_scale;
    if (tid == 0) {
        float rmax = 0.0f;
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_warp_max[w]);
        float rsc = (rmax > 0.0f) ? (rmax / (6.0f * 256.0f)) : 1.0f;
        s_row_scale = rsc;
        x_row_scale[row] = rsc;
    }
    __syncthreads();

    const float row_sc = s_row_scale;
    const float inv_6_row_sc = 1.0f / (6.0f * row_sc);
    const int n_blks = d_in >> 4; // 16 elements per block

    uint32_t* out_u32 = (uint32_t*)(x_fp4 + (size_t)row * (size_t)(d_in >> 1));
    uint8_t* out_sc = x_scales + (size_t)row * (size_t)n_blks;

    // Pass 2: Quantize each 16-element block -> 2x uint32_t (16 e2m1 nibbles) + 1 ue4m3 scale
    for (int blk = tid; blk < n_blks; blk += blockDim.x) {
        const int base = blk << 4;
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = bf16_to_f32(__ldg(&x_row[base + i]));
            vals[i] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        uint8_t sc_u8 = cvt_f32_to_ue4m3(bmax * inv_6_row_sc);
        out_sc[blk] = sc_u8;
        float eff_sc = ue4m3_to_f32(sc_u8) * row_sc;
        float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        uint32_t p0 = cvt_f32x8_to_e2m1x8(
            vals[0] * inv_eff, vals[1] * inv_eff, vals[2] * inv_eff, vals[3] * inv_eff,
            vals[4] * inv_eff, vals[5] * inv_eff, vals[6] * inv_eff, vals[7] * inv_eff
        );
        uint32_t p1 = cvt_f32x8_to_e2m1x8(
            vals[8] * inv_eff, vals[9] * inv_eff, vals[10] * inv_eff, vals[11] * inv_eff,
            vals[12] * inv_eff, vals[13] * inv_eff, vals[14] * inv_eff, vals[15] * inv_eff
        );
        out_u32[(blk << 1) + 0] = p0;
        out_u32[(blk << 1) + 1] = p1;
    }
}

// -----------------------------------------------------------------------------
// 1b. Dynamic FP32 -> NVFP4 Activation Quantizer (for MoE `inter_f32` -> `z_fp4`)
// -----------------------------------------------------------------------------
extern "C" __global__ void nvfp4_quant_act_f32_kernel(
    const float* __restrict__ x_f32,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ x_row_scale,
    int M,
    int d_in
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* x_row = x_f32 + (size_t)row * (size_t)d_in;
    const int tid = threadIdx.x;

    float local_max = 0.0f;
    for (int col = tid; col < d_in; col += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__ldg(&x_row[col])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    __shared__ float s_warp_max[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();

    __shared__ float s_row_scale;
    if (tid == 0) {
        float rmax = 0.0f;
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_warp_max[w]);
        float rsc = (rmax > 0.0f) ? (rmax / (6.0f * 256.0f)) : 1.0f;
        s_row_scale = rsc;
        x_row_scale[row] = rsc;
    }
    __syncthreads();

    const float row_sc = s_row_scale;
    const float inv_6_row_sc = 1.0f / (6.0f * row_sc);
    const int n_blks = d_in >> 4;

    uint32_t* out_u32 = (uint32_t*)(x_fp4 + (size_t)row * (size_t)(d_in >> 1));
    uint8_t* out_sc = x_scales + (size_t)row * (size_t)n_blks;

    for (int blk = tid; blk < n_blks; blk += blockDim.x) {
        const int base = blk << 4;
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = __ldg(&x_row[base + i]);
            vals[i] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        uint8_t sc_u8 = cvt_f32_to_ue4m3(bmax * inv_6_row_sc);
        out_sc[blk] = sc_u8;
        float eff_sc = ue4m3_to_f32(sc_u8) * row_sc;
        float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        uint32_t p0 = cvt_f32x8_to_e2m1x8(
            vals[0] * inv_eff, vals[1] * inv_eff, vals[2] * inv_eff, vals[3] * inv_eff,
            vals[4] * inv_eff, vals[5] * inv_eff, vals[6] * inv_eff, vals[7] * inv_eff
        );
        uint32_t p1 = cvt_f32x8_to_e2m1x8(
            vals[8] * inv_eff, vals[9] * inv_eff, vals[10] * inv_eff, vals[11] * inv_eff,
            vals[12] * inv_eff, vals[13] * inv_eff, vals[14] * inv_eff, vals[15] * inv_eff
        );
        out_u32[(blk << 1) + 0] = p0;
        out_u32[(blk << 1) + 1] = p1;
    }
}

// -----------------------------------------------------------------------------
// 2. Blackwell `sm_120a` NVFP4 Tensor-Core Linear (`Y [M, D_out] = X @ W^T`)
//    Grid: `((D_out + 63) / 64, (M + 7) / 8, 1)`, Block: `128` (4 warps, 16 rows/warp)
// -----------------------------------------------------------------------------
extern "C" __global__ void nvfp4_mma_linear_kernel(
    const uint8_t* __restrict__ x_fp4,       // [M, D_in / 2]
    const uint8_t* __restrict__ x_scales,    // [M, D_in / 16]
    const float* __restrict__ x_row_scale,   // [M]
    const uint8_t* __restrict__ w_fp4,       // [D_out, D_in / 2]
    const uint8_t* __restrict__ w_scales,    // [D_out, D_in / 16]
    const uint16_t* __restrict__ bias_bf16,  // optional [D_out] or nullptr
    uint16_t* __restrict__ y_bf16,           // [M, D_out]
    float w_tensor_scale,
    int M,
    int d_in,
    int d_out
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;  // 0..7
    const int sub = lane & 3;   // 0..3

    const int row_base = (blockIdx.x << 6) + (warp << 4);
    const int m_base = blockIdx.y << 3;
    if (row_base >= d_out || m_base >= M) return;

    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;
    const int m_col = m_base + gid;

    const int half_in = d_in >> 1;
    const int n_sblks = d_in >> 4;
    const int n_k64 = d_in >> 6;

    const uint8_t* w0_ptr = (r0 < d_out) ? (w_fp4 + (size_t)r0 * (size_t)half_in) : nullptr;
    const uint8_t* w1_ptr = (r1 < d_out) ? (w_fp4 + (size_t)r1 * (size_t)half_in) : nullptr;
    const uint8_t* ws0_ptr = (r0 < d_out) ? (w_scales + (size_t)r0 * (size_t)n_sblks) : nullptr;
    const uint8_t* ws1_ptr = (r1 < d_out) ? (w_scales + (size_t)r1 * (size_t)n_sblks) : nullptr;

    const uint8_t* x_ptr = (m_col < M) ? (x_fp4 + (size_t)m_col * (size_t)half_in) : nullptr;
    const uint8_t* xs_ptr = (m_col < M) ? (x_scales + (size_t)m_col * (size_t)n_sblks) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    #pragma unroll 4
    for (int kt = 0; kt < n_k64; ++kt) {
        const int byte_off = kt << 5; // 64 fp4 values = 32 bytes = 8 uint32_t
        const int s_off = kt << 2;    // 4 ue4m3 scale bytes per k64 tile

        uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
        if (w0_ptr != nullptr) {
            const uint32_t* w0_u32 = (const uint32_t*)(w0_ptr + byte_off);
            a0 = __ldg(&w0_u32[sub]);
            a2 = __ldg(&w0_u32[4 + sub]);
        }
        if (w1_ptr != nullptr) {
            const uint32_t* w1_u32 = (const uint32_t*)(w1_ptr + byte_off);
            a1 = __ldg(&w1_u32[sub]);
            a3 = __ldg(&w1_u32[4 + sub]);
        }

        uint32_t b0 = 0U, b1 = 0U;
        if (x_ptr != nullptr) {
            const uint32_t* x_u32 = (const uint32_t*)(x_ptr + byte_off);
            b0 = __ldg(&x_u32[sub]);
            b1 = __ldg(&x_u32[4 + sub]);
        }

        const uint8_t* ws_sel = (sub == 0) ? ws0_ptr : ws1_ptr;
        uint32_t sfa = (ws_sel != nullptr) ? __ldg((const uint32_t*)(ws_sel + s_off)) : 0U;
        uint32_t sfb = (xs_ptr != nullptr) ? __ldg((const uint32_t*)(xs_ptr + s_off)) : 0U;

        mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }

    const int m0 = m_base + (sub << 1) + 0;
    const int m1 = m_base + (sub << 1) + 1;
    const float sc0 = (m0 < M) ? (w_tensor_scale * __ldg(&x_row_scale[m0])) : 0.0f;
    const float sc1 = (m1 < M) ? (w_tensor_scale * __ldg(&x_row_scale[m1])) : 0.0f;
    const float b_r0 = (bias_bf16 != nullptr && r0 < d_out) ? bf16_to_f32(__ldg(&bias_bf16[r0])) : 0.0f;
    const float b_r1 = (bias_bf16 != nullptr && r1 < d_out) ? bf16_to_f32(__ldg(&bias_bf16[r1])) : 0.0f;

    if (r0 < d_out) {
        if (m0 < M) y_bf16[(size_t)m0 * (size_t)d_out + (size_t)r0] = f32_to_bf16(d0 * sc0 + b_r0);
        if (m1 < M) y_bf16[(size_t)m1 * (size_t)d_out + (size_t)r0] = f32_to_bf16(d1 * sc1 + b_r0);
    }
    if (r1 < d_out) {
        if (m0 < M) y_bf16[(size_t)m0 * (size_t)d_out + (size_t)r1] = f32_to_bf16(d2 * sc0 + b_r1);
        if (m1 < M) y_bf16[(size_t)m1 * (size_t)d_out + (size_t)r1] = f32_to_bf16(d3 * sc1 + b_r1);
    }
}

// -----------------------------------------------------------------------------
// 3. Blackwell `sm_120a` L1 Sparse-MoE NVFP4 `gate_up_act` Kernel (SwiGLU/GeGLU)
//    Grid: `((d_ffn + 31) / 32, max_u, 1)`, Block: `64` (2 warps = 32 output rows)
//    Handles up to `m_cnt <= 16` tokens per active expert in 2x `n=8` MMA passes!
// -----------------------------------------------------------------------------
extern "C" __global__ void nvfp4_moe_gate_up_act_kernel(
    const uint8_t* __restrict__ x_fp4,         // [T, d_model / 2]
    const uint8_t* __restrict__ x_scales,      // [T, d_model / 16]
    const float* __restrict__ x_row_scale,     // [T]
    const uint8_t* __restrict__ l1_pages,      // [tlb_slots, page_bytes]
    const float* __restrict__ page_tscales,    // [tlb_slots, 3] (gate, up, down tensor_scales)
    const int* __restrict__ active_slots,      // [max_u]
    const int* __restrict__ active_counts,     // [max_u]
    const int* __restrict__ active_pair_ids,   // [max_u * max_m]
    const int* __restrict__ num_unique_ptr,    // [1]
    float* __restrict__ inter_f32,             // [max_u * max_m * d_ffn]
    int d_model,
    int d_ffn,
    int top_k,
    int max_m,
    int act_type,
    int page_bytes,
    int off_gate_q,
    int off_gate_s,
    int off_up_q,
    int off_up_s
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    const int slot = __ldg(&active_slots[u]);
    if (slot < 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int sub = lane & 3;

    const int row_base = (blockIdx.x << 5) + (warp << 4);
    if (row_base >= d_ffn) return;

    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;

    const int half_d = d_model >> 1;
    const int sblks_d = d_model >> 4;
    const int n_k64 = d_model >> 6;

    const uint8_t* page = l1_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* wg_q = page + off_gate_q;
    const uint8_t* wg_s = page + off_gate_s;
    const uint8_t* wu_q = page + off_up_q;
    const uint8_t* wu_s = page + off_up_s;

    const float ts_gate = __ldg(&page_tscales[slot * 3 + 0]);
    const float ts_up = __ldg(&page_tscales[slot * 3 + 1]);

    const int* pairs = active_pair_ids + u * max_m;
    float* out_base = inter_f32 + (size_t)(u * max_m) * (size_t)d_ffn;

    for (int m_off = 0; m_off < m_cnt; m_off += 8) {
        const int m_idx = m_off + gid;
        int tok_id = -1;
        if (m_idx < m_cnt) {
            tok_id = __ldg(&pairs[m_idx]) / top_k;
        }
        const uint8_t* x_ptr = (tok_id >= 0) ? (x_fp4 + (size_t)tok_id * (size_t)half_d) : nullptr;
        const uint8_t* xs_ptr = (tok_id >= 0) ? (x_scales + (size_t)tok_id * (size_t)sblks_d) : nullptr;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        #pragma unroll 4
        for (int kt = 0; kt < n_k64; ++kt) {
            const int byte_off = kt << 5;
            const int s_off = kt << 2;

            uint32_t b0 = 0U, b1 = 0U;
            if (x_ptr != nullptr) {
                const uint32_t* x_u32 = (const uint32_t*)(x_ptr + byte_off);
                b0 = __ldg(&x_u32[sub]);
                b1 = __ldg(&x_u32[4 + sub]);
            }
            uint32_t sfb = (xs_ptr != nullptr) ? __ldg((const uint32_t*)(xs_ptr + s_off)) : 0U;

            // Gate projection
            uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
            if (r0 < d_ffn) {
                const uint32_t* p0 = (const uint32_t*)(wg_q + (size_t)r0 * (size_t)half_d + byte_off);
                a0 = __ldg(&p0[sub]);
                a2 = __ldg(&p0[4 + sub]);
            }
            if (r1 < d_ffn) {
                const uint32_t* p1 = (const uint32_t*)(wg_q + (size_t)r1 * (size_t)half_d + byte_off);
                a1 = __ldg(&p1[sub]);
                a3 = __ldg(&p1[4 + sub]);
            }
            const int r_sel = (sub == 0) ? r0 : r1;
            uint32_t sfa = (r_sel < d_ffn) ? __ldg((const uint32_t*)(wg_s + (size_t)r_sel * (size_t)sblks_d + s_off)) : 0U;
            mma_m16n8k64_nvfp4(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sfa, sfb);

            // Up projection
            a0 = 0U; a1 = 0U; a2 = 0U; a3 = 0U;
            if (r0 < d_ffn) {
                const uint32_t* p0 = (const uint32_t*)(wu_q + (size_t)r0 * (size_t)half_d + byte_off);
                a0 = __ldg(&p0[sub]);
                a2 = __ldg(&p0[4 + sub]);
            }
            if (r1 < d_ffn) {
                const uint32_t* p1 = (const uint32_t*)(wu_q + (size_t)r1 * (size_t)half_d + byte_off);
                a1 = __ldg(&p1[sub]);
                a3 = __ldg(&p1[4 + sub]);
            }
            sfa = (r_sel < d_ffn) ? __ldg((const uint32_t*)(wu_s + (size_t)r_sel * (size_t)sblks_d + s_off)) : 0U;
            mma_m16n8k64_nvfp4(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

        const int m0 = m_off + (sub << 1) + 0;
        const int m1 = m_off + (sub << 1) + 1;
        const float xsc0 = (m0 < m_cnt) ? __ldg(&x_row_scale[__ldg(&pairs[m0]) / top_k]) : 0.0f;
        const float xsc1 = (m1 < m_cnt) ? __ldg(&x_row_scale[__ldg(&pairs[m1]) / top_k]) : 0.0f;

        if (r0 < d_ffn) {
            if (m0 < m_cnt) out_base[(size_t)m0 * (size_t)d_ffn + (size_t)r0] = apply_gated_act(g0 * ts_gate * xsc0, act_type) * (u0 * ts_up * xsc0);
            if (m1 < m_cnt) out_base[(size_t)m1 * (size_t)d_ffn + (size_t)r0] = apply_gated_act(g1 * ts_gate * xsc1, act_type) * (u1 * ts_up * xsc1);
        }
        if (r1 < d_ffn) {
            if (m0 < m_cnt) out_base[(size_t)m0 * (size_t)d_ffn + (size_t)r1] = apply_gated_act(g2 * ts_gate * xsc0, act_type) * (u2 * ts_up * xsc0);
            if (m1 < m_cnt) out_base[(size_t)m1 * (size_t)d_ffn + (size_t)r1] = apply_gated_act(g3 * ts_gate * xsc1, act_type) * (u3 * ts_up * xsc1);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Blackwell `sm_120a` L1 Sparse-MoE NVFP4 `down_proj` Kernel (0 atomics!)
//    Grid: `((d_model + 31) / 32, max_u, 1)`, Block: `64` (2 warps = 32 output rows)
// -----------------------------------------------------------------------------
extern "C" __global__ void nvfp4_moe_down_kernel(
    const uint8_t* __restrict__ z_fp4,         // [max_u * max_m, d_ffn / 2]
    const uint8_t* __restrict__ z_scales,      // [max_u * max_m, d_ffn / 16]
    const float* __restrict__ z_row_scale,     // [max_u * max_m]
    const uint8_t* __restrict__ l1_pages,      // [tlb_slots, page_bytes]
    const float* __restrict__ page_tscales,    // [tlb_slots, 3]
    const int* __restrict__ active_slots,      // [max_u]
    const int* __restrict__ active_counts,     // [max_u]
    const int* __restrict__ active_pair_ids,   // [max_u * max_m]
    const int* __restrict__ num_unique_ptr,    // [1]
    float* __restrict__ partial_f32,           // [T * top_k * d_model]
    int d_model,
    int d_ffn,
    int max_m,
    int page_bytes,
    int off_down_q,
    int off_down_s
) {
    const int u = blockIdx.y;
    if (u >= __ldg(num_unique_ptr)) return;

    const int m_cnt = __ldg(&active_counts[u]);
    if (m_cnt <= 0) return;

    const int slot = __ldg(&active_slots[u]);
    if (slot < 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int sub = lane & 3;

    const int row_base = (blockIdx.x << 5) + (warp << 4);
    if (row_base >= d_model) return;

    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;

    const int half_i = d_ffn >> 1;
    const int sblks_i = d_ffn >> 4;
    const int n_k64 = d_ffn >> 6;

    const uint8_t* page = l1_pages + (size_t)slot * (size_t)page_bytes;
    const uint8_t* wd_q = page + off_down_q;
    const uint8_t* wd_s = page + off_down_s;
    const float ts_down = __ldg(&page_tscales[slot * 3 + 2]);

    const int* pairs = active_pair_ids + u * max_m;

    for (int m_off = 0; m_off < m_cnt; m_off += 8) {
        const int m_idx = m_off + gid;
        const int z_row = u * max_m + m_idx;
        const uint8_t* z_ptr = (m_idx < m_cnt) ? (z_fp4 + (size_t)z_row * (size_t)half_i) : nullptr;
        const uint8_t* zs_ptr = (m_idx < m_cnt) ? (z_scales + (size_t)z_row * (size_t)sblks_i) : nullptr;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 4
        for (int kt = 0; kt < n_k64; ++kt) {
            const int byte_off = kt << 5;
            const int s_off = kt << 2;

            uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
            if (r0 < d_model) {
                const uint32_t* p0 = (const uint32_t*)(wd_q + (size_t)r0 * (size_t)half_i + byte_off);
                a0 = __ldg(&p0[sub]);
                a2 = __ldg(&p0[4 + sub]);
            }
            if (r1 < d_model) {
                const uint32_t* p1 = (const uint32_t*)(wd_q + (size_t)r1 * (size_t)half_i + byte_off);
                a1 = __ldg(&p1[sub]);
                a3 = __ldg(&p1[4 + sub]);
            }
            const int r_sel = (sub == 0) ? r0 : r1;
            uint32_t sfa = (r_sel < d_model) ? __ldg((const uint32_t*)(wd_s + (size_t)r_sel * (size_t)sblks_i + s_off)) : 0U;

            uint32_t b0 = 0U, b1 = 0U;
            if (z_ptr != nullptr) {
                const uint32_t* z_u32 = (const uint32_t*)(z_ptr + byte_off);
                b0 = __ldg(&z_u32[sub]);
                b1 = __ldg(&z_u32[4 + sub]);
            }
            uint32_t sfb = (zs_ptr != nullptr) ? __ldg((const uint32_t*)(zs_ptr + s_off)) : 0U;
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

        const int m0 = m_off + (sub << 1) + 0;
        const int m1 = m_off + (sub << 1) + 1;
        const int pair0 = (m0 < m_cnt) ? __ldg(&pairs[m0]) : -1;
        const int pair1 = (m1 < m_cnt) ? __ldg(&pairs[m1]) : -1;
        const float sc0 = (m0 < m_cnt) ? (ts_down * __ldg(&z_row_scale[u * max_m + m0])) : 0.0f;
        const float sc1 = (m1 < m_cnt) ? (ts_down * __ldg(&z_row_scale[u * max_m + m1])) : 0.0f;

        if (r0 < d_model) {
            if (pair0 >= 0) partial_f32[(size_t)pair0 * (size_t)d_model + (size_t)r0] = d0 * sc0;
            if (pair1 >= 0) partial_f32[(size_t)pair1 * (size_t)d_model + (size_t)r0] = d1 * sc1;
        }
        if (r1 < d_model) {
            if (pair0 >= 0) partial_f32[(size_t)pair0 * (size_t)d_model + (size_t)r1] = d2 * sc0;
            if (pair1 >= 0) partial_f32[(size_t)pair1 * (size_t)d_model + (size_t)r1] = d3 * sc1;
        }
    }
}
"""


_SM120_NVFP4_MODS: Dict[int, Dict[str, Any]] = {}


def compile_sm120_nvfp4_cubin(target_arch: str = "sm_120a") -> bytes:
    """Compiles the `sm_120a` NVFP4 CUDA module to CUBIN/PTX bytes (usable on any host with NVRTC >= 12.8)."""
    out_bin, _ = compile_nvrtc_binary(
        dev_idx=0,
        source=_SM120_NVFP4_CUDA_SRC,
        prog_name=b"sm120_nvfp4_kernels.cu",
        use_fast_math=True,
        use_arch_accelerated=True,
        target_arch_override=target_arch,
    )
    return out_bin


def get_sm120_nvfp4_kernels(device: torch.device) -> Dict[str, Any]:
    """Lazily compiles and caches the `sm_120a` NVFP4 NVRTC kernel module for `device`."""
    dev_idx = int(device.index or 0)
    if dev_idx in _SM120_NVFP4_MODS:
        return _SM120_NVFP4_MODS[dev_idx]

    if not supports_sm120a_nvfp4(dev_idx):
        raise RuntimeError(
            f"Device cuda:{dev_idx} does not support sm_120a NVFP4 kernels (requires Blackwell sm_120+ and NVRTC >= 12.8)."
        )

    from torch.cuda._utils import _cuda_load_module

    out_bin, libcuda = compile_nvrtc_binary(
        dev_idx=dev_idx,
        source=_SM120_NVFP4_CUDA_SRC,
        prog_name=b"sm120_nvfp4_kernels.cu",
        use_fast_math=True,
        use_arch_accelerated=True,
    )
    kernel_names = [
        "nvfp4_quant_act_bf16_kernel",
        "nvfp4_quant_act_f32_kernel",
        "nvfp4_mma_linear_kernel",
        "nvfp4_moe_gate_up_act_kernel",
        "nvfp4_moe_down_kernel",
    ]
    with torch.cuda.device(dev_idx):
        mod = _cuda_load_module(out_bin, kernel_names)
    kd: Dict[str, Any] = dict(mod)
    kd["_libcuda"] = libcuda
    _SM120_NVFP4_MODS[dev_idx] = kd
    return kd


# =============================================================================
# NVFP4 Linear Module & L1 Sparse-MoE Page Layout
# =============================================================================

@dataclass(frozen=True)
class NVFP4ExpertPageLayout:
    """Byte layout of one NVFP4 (`e2m1` + `ue4m3` block-16) Sparse-MoE expert page."""

    d_model: int
    d_ffn: int
    off_gate_q: int
    off_gate_s: int
    off_up_q: int
    off_up_s: int
    off_down_q: int
    off_down_s: int
    page_bytes: int

    @classmethod
    def create(cls, d_model: int, d_ffn: int) -> "NVFP4ExpertPageLayout":
        if d_model % 64 != 0 or d_ffn % 64 != 0:
            raise ValueError(f"NVFP4ExpertPageLayout requires d_model & d_ffn % 64 == 0, got ({d_model}, {d_ffn})")

        def _align256(x: int) -> int:
            return (x + 255) & ~255

        gu_q_bytes = d_ffn * (d_model // 2)
        gu_s_bytes = d_ffn * (d_model // 16)
        dn_q_bytes = d_model * (d_ffn // 2)
        dn_s_bytes = d_model * (d_ffn // 16)

        off_gate_q = 0
        off_gate_s = _align256(off_gate_q + gu_q_bytes)
        off_up_q = _align256(off_gate_s + gu_s_bytes)
        off_up_s = _align256(off_up_q + gu_q_bytes)
        off_down_q = _align256(off_up_s + gu_s_bytes)
        off_down_s = _align256(off_down_q + dn_q_bytes)
        page_bytes = _align256(off_down_s + dn_s_bytes)

        return cls(
            d_model=d_model,
            d_ffn=d_ffn,
            off_gate_q=off_gate_q,
            off_gate_s=off_gate_s,
            off_up_q=off_up_q,
            off_up_s=off_up_s,
            off_down_q=off_down_q,
            off_down_s=off_down_s,
            page_bytes=page_bytes,
        )


def pack_expert_to_nvfp4_page(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    layout: Optional[NVFP4ExpertPageLayout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packs `(w_gate, w_up, w_down)` into a contiguous `[page_bytes]` `uint8` buffer + `[3]` `float32` tensor scales."""
    d_ffn, d_model = int(w_gate.shape[0]), int(w_gate.shape[1])
    lay = layout or NVFP4ExpertPageLayout.create(d_model=d_model, d_ffn=d_ffn)

    gq, gs, gts = quantize_to_nvfp4(w_gate)
    uq, us, uts = quantize_to_nvfp4(w_up)
    dq, ds, dts = quantize_to_nvfp4(w_down)

    page = torch.zeros(lay.page_bytes, dtype=torch.uint8, device=w_gate.device)
    page[lay.off_gate_q : lay.off_gate_q + gq.numel()] = gq.flatten()
    page[lay.off_gate_s : lay.off_gate_s + gs.numel()] = gs.flatten()
    page[lay.off_up_q : lay.off_up_q + uq.numel()] = uq.flatten()
    page[lay.off_up_s : lay.off_up_s + us.numel()] = us.flatten()
    page[lay.off_down_q : lay.off_down_q + dq.numel()] = dq.flatten()
    page[lay.off_down_s : lay.off_down_s + ds.numel()] = ds.flatten()

    tscales = torch.tensor([gts, uts, dts], dtype=torch.float32, device=w_gate.device)
    return page, tscales


class NVFP4MoEDispatcher:
    """Zero-sync CUDA-Graph-safe Blackwell `sm_120a` L1 Sparse-MoE NVFP4 (`m16n8k64`) dispatcher."""

    def __init__(
        self,
        layout: NVFP4ExpertPageLayout,
        top_k: int,
        max_m: int,
        max_active: int,
        act_type: int = 0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.layout = layout
        self.top_k = int(top_k)
        self.max_m = int(max_m)
        self.max_active = int(max_active)
        self.act_type = int(act_type)
        self.device = device or torch.device("cuda:0")

        self._kd = get_sm120_nvfp4_kernels(self.device)
        self._libcuda = self._kd["_libcuda"]

        # Static workspace buffers (CUDA Graph safe, zero per-step allocations)
        self.x_fp4 = torch.empty((self.max_m, layout.d_model // 2), dtype=torch.uint8, device=self.device)
        self.x_scales = torch.empty((self.max_m, layout.d_model // 16), dtype=torch.uint8, device=self.device)
        self.x_row_scale = torch.empty((self.max_m,), dtype=torch.float32, device=self.device)

        n_inter_rows = self.max_active * self.max_m
        self.inter_f32 = torch.empty((n_inter_rows, layout.d_ffn), dtype=torch.float32, device=self.device)
        self.z_fp4 = torch.empty((n_inter_rows, layout.d_ffn // 2), dtype=torch.uint8, device=self.device)
        self.z_scales = torch.empty((n_inter_rows, layout.d_ffn // 16), dtype=torch.uint8, device=self.device)
        self.z_row_scale = torch.empty((n_inter_rows,), dtype=torch.float32, device=self.device)

    def forward_active(
        self,
        x_bf16: torch.Tensor,
        l1_pages: torch.Tensor,
        page_tscales: torch.Tensor,
        active_slots: torch.Tensor,
        active_counts: torch.Tensor,
        active_pair_ids: torch.Tensor,
        num_unique_ptr: torch.Tensor,
        partial_f32: torch.Tensor,
        num_tokens: int,
        max_u: Optional[int] = None,
    ) -> None:
        """Executes `quant(x) -> NVFP4 gate_up_act -> quant(inter) -> NVFP4 down_proj -> partial_f32`."""
        u_grid = min(self.max_active, int(max_u) if max_u is not None else self.max_active)
        stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))
        lay = self.layout

        # 1. Quantize x_bf16 [T, d_model] -> x_fp4
        p_x = ctypes.c_void_p(x_bf16.data_ptr())
        p_xfp4 = ctypes.c_void_p(self.x_fp4.data_ptr())
        p_xsc = ctypes.c_void_p(self.x_scales.data_ptr())
        p_xrsc = ctypes.c_void_p(self.x_row_scale.data_ptr())
        c_t = ctypes.c_int(int(num_tokens))
        c_dm = ctypes.c_int(lay.d_model)
        args_qx = (ctypes.c_void_p * 6)(
            ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_xfp4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_xsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_xrsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dm), ctypes.c_void_p),
        )
        r0 = self._libcuda.cuLaunchKernel(
            self._kd["nvfp4_quant_act_bf16_kernel"].func,
            int(num_tokens), 1, 1, 256, 1, 1, 0, stream_h, args_qx, None,
        )

        # 2. Gate + Up + Activation -> inter_f32
        p_pages = ctypes.c_void_p(l1_pages.data_ptr())
        p_tsc = ctypes.c_void_p(page_tscales.data_ptr())
        p_slots = ctypes.c_void_p(active_slots.data_ptr())
        p_cnts = ctypes.c_void_p(active_counts.data_ptr())
        p_pairs = ctypes.c_void_p(active_pair_ids.data_ptr())
        p_nu = ctypes.c_void_p(num_unique_ptr.data_ptr())
        p_inter = ctypes.c_void_p(self.inter_f32.data_ptr())
        c_dffn = ctypes.c_int(lay.d_ffn)
        c_topk = ctypes.c_int(self.top_k)
        c_maxm = ctypes.c_int(self.max_m)
        c_act = ctypes.c_int(self.act_type)
        c_pb = ctypes.c_int(lay.page_bytes)
        c_ogq = ctypes.c_int(lay.off_gate_q)
        c_ogs = ctypes.c_int(lay.off_gate_s)
        c_ouq = ctypes.c_int(lay.off_up_q)
        c_ous = ctypes.c_int(lay.off_up_s)
        args_gu = (ctypes.c_void_p * 20)(
            ctypes.cast(ctypes.byref(p_xfp4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_xsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_xrsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pages), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_slots), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_cnts), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pairs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_nu), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_inter), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dm), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_topk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxm), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_act), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_pb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ogq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ogs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ouq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ous), ctypes.c_void_p),
        )
        r1 = self._libcuda.cuLaunchKernel(
            self._kd["nvfp4_moe_gate_up_act_kernel"].func,
            (lay.d_ffn + 31) // 32, u_grid, 1, 64, 1, 1, 0, stream_h, args_gu, None,
        )

        # 3. Quantize inter_f32 [u_grid * max_m, d_ffn] -> z_fp4
        n_zrows = u_grid * self.max_m
        p_zfp4 = ctypes.c_void_p(self.z_fp4.data_ptr())
        p_zsc = ctypes.c_void_p(self.z_scales.data_ptr())
        p_zrsc = ctypes.c_void_p(self.z_row_scale.data_ptr())
        c_nz = ctypes.c_int(n_zrows)
        args_qz = (ctypes.c_void_p * 6)(
            ctypes.cast(ctypes.byref(p_inter), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_zfp4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_zsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_zrsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_nz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
        )
        r2 = self._libcuda.cuLaunchKernel(
            self._kd["nvfp4_quant_act_f32_kernel"].func,
            n_zrows, 1, 1, 256, 1, 1, 0, stream_h, args_qz, None,
        )

        # 4. Down projection -> partial_f32
        p_part = ctypes.c_void_p(partial_f32.data_ptr())
        c_odq = ctypes.c_int(lay.off_down_q)
        c_ods = ctypes.c_int(lay.off_down_s)
        args_dn = (ctypes.c_void_p * 16)(
            ctypes.cast(ctypes.byref(p_zfp4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_zsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_zrsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pages), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_tsc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_slots), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_cnts), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pairs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_nu), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_part), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dm), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dffn), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxm), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_pb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_odq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ods), ctypes.c_void_p),
        )
        r3 = self._libcuda.cuLaunchKernel(
            self._kd["nvfp4_moe_down_kernel"].func,
            (lay.d_model + 31) // 32, u_grid, 1, 64, 1, 1, 0, stream_h, args_dn, None,
        )
        if (r0 | r1 | r2 | r3) != 0:
            raise RuntimeError(f"NVFP4MoEDispatcher launch failed: r=({r0}, {r1}, {r2}, {r3})")


class NVFP4Linear(nn.Module):
    """Drop-in Blackwell `sm_120a` `NVFP4` (`e2m1` + `ue4m3` block-16) linear layer with CUDA-Graph-safe scratch."""

    _STATIC_MAX_M = 16

    def __init__(
        self,
        in_features: int,
        out_features: int,
        q_fp4: torch.Tensor,
        scales_ue4m3: torch.Tensor,
        tensor_scale: float,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.tensor_scale = float(tensor_scale)
        self.register_buffer("q_fp4", q_fp4.contiguous())
        self.register_buffer("scales_ue4m3", scales_ue4m3.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None
        self._sm120a_checked: bool = False
        self._sm120a_ok: bool = False
        self._kd: Optional[Dict[str, Any]] = None
        self._buf_x_fp4: Optional[torch.Tensor] = None
        self._buf_x_sc: Optional[torch.Tensor] = None
        self._buf_x_rsc: Optional[torch.Tensor] = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "NVFP4Linear":
        q_fp4, scales_u8, tscale = quantize_to_nvfp4(linear.weight.detach())
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            q_fp4=q_fp4,
            scales_ue4m3=scales_u8,
            tensor_scale=tscale,
            bias=linear.bias,
        )

    @classmethod
    def from_int8(
        cls,
        q_weight_i8: torch.Tensor,
        scale: torch.Tensor,
        in_features: int,
        out_features: int,
        bias: Optional[torch.Tensor] = None,
        target_device: str = "cuda",
    ) -> "NVFP4Linear":
        """Load-time zero-recompile repack from INT8 cartridge weights (`[D_out, D_in]` + row scale) to NVFP4."""
        dev = torch.device(target_device)
        w_f32 = q_weight_i8.to(device=dev, dtype=torch.float32) * scale.to(device=dev, dtype=torch.float32)
        q_fp4, scales_u8, tscale = quantize_to_nvfp4(w_f32)
        del w_f32
        bias_dev = bias.to(device=dev, dtype=torch.bfloat16) if bias is not None else None
        return cls(
            in_features=in_features,
            out_features=out_features,
            q_fp4=q_fp4,
            scales_ue4m3=scales_u8,
            tensor_scale=tscale,
            bias=bias_dev,
        )

    def _ensure_sm120a_bound(self, dev: torch.device) -> bool:
        if not self._sm120a_checked:
            self._sm120a_checked = True
            self._sm120a_ok = supports_sm120a_nvfp4(int(dev.index or 0))
            if self._sm120a_ok:
                self._kd = get_sm120_nvfp4_kernels(dev)
                self._buf_x_fp4 = torch.empty((self._STATIC_MAX_M, self.in_features // 2), dtype=torch.uint8, device=dev)
                self._buf_x_sc = torch.empty((self._STATIC_MAX_M, self.in_features // 16), dtype=torch.uint8, device=dev)
                self._buf_x_rsc = torch.empty((self._STATIC_MAX_M,), dtype=torch.float32, device=dev)
        return self._sm120a_ok

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])

        if x_2d.is_cuda and self._ensure_sm120a_bound(x_2d.device):
            x_bf = x_2d if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
            dev = x_bf.device
            kd = self._kd
            assert kd is not None
            libcuda = kd["_libcuda"]
            stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

            if m <= self._STATIC_MAX_M and self._buf_x_fp4 is not None:
                x_fp4 = self._buf_x_fp4
                x_sc = self._buf_x_sc
                x_rsc = self._buf_x_rsc
            else:
                x_fp4 = torch.empty((m, self.in_features // 2), dtype=torch.uint8, device=dev)
                x_sc = torch.empty((m, self.in_features // 16), dtype=torch.uint8, device=dev)
                x_rsc = torch.empty((m,), dtype=torch.float32, device=dev)
            y_bf = torch.empty((m, self.out_features), dtype=torch.bfloat16, device=dev)

            p_x = ctypes.c_void_p(x_bf.data_ptr())
            p_xfp4 = ctypes.c_void_p(x_fp4.data_ptr())
            p_xsc = ctypes.c_void_p(x_sc.data_ptr())
            p_xrsc = ctypes.c_void_p(x_rsc.data_ptr())
            c_m = ctypes.c_int(m)
            c_din = ctypes.c_int(self.in_features)
            args_q = (ctypes.c_void_p * 6)(
                ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_xfp4), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_xsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_xrsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_din), ctypes.c_void_p),
            )
            rc = libcuda.cuLaunchKernel(
                kd["nvfp4_quant_act_bf16_kernel"].func,
                m, 1, 1,
                256, 1, 1,
                0, stream_h, args_q, None,
            )
            if rc != 0:
                raise RuntimeError(f"nvfp4_quant_act_bf16_kernel failed ({rc})")

            p_wfp4 = ctypes.c_void_p(self.q_fp4.data_ptr())
            p_wsc = ctypes.c_void_p(self.scales_ue4m3.data_ptr())
            p_bias = ctypes.c_void_p(self.bias.data_ptr() if self.bias is not None else 0)
            p_y = ctypes.c_void_p(y_bf.data_ptr())
            c_wtsc = ctypes.c_float(self.tensor_scale)
            c_dout = ctypes.c_int(self.out_features)
            args_mm = (ctypes.c_void_p * 11)(
                ctypes.cast(ctypes.byref(p_xfp4), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_xsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_xrsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_wfp4), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_wsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_bias), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_y), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_wtsc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_din), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_dout), ctypes.c_void_p),
            )
            rc = libcuda.cuLaunchKernel(
                kd["nvfp4_mma_linear_kernel"].func,
                (self.out_features + 63) // 64, (m + 7) // 8, 1,
                128, 1, 1,
                0, stream_h, args_mm, None,
            )
            if rc != 0:
                raise RuntimeError(f"nvfp4_mma_linear_kernel failed ({rc})")
            out = y_bf.view(*orig_shape[:-1], self.out_features)
            return out if out.dtype == orig_dtype else out.to(dtype=orig_dtype)

        # Reference dequant fallback for CPU or pre-Blackwell GPUs
        w_f = dequantize_from_nvfp4(self.q_fp4, self.scales_ue4m3, self.tensor_scale, dtype=x_2d.dtype)
        b_f = self.bias.to(dtype=x_2d.dtype) if self.bias is not None else None
        out = torch.nn.functional.linear(x_2d, w_f, b_f)
        return out.view(*orig_shape[:-1], self.out_features).to(dtype=orig_dtype)
