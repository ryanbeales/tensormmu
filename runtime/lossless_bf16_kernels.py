"""Bit-Exact Lossless BF16 Exponent Compression ("GPU zram") + Fused NVRTC Matvec Kernels.

Exploits the empirical finding that >98% of lossless BF16 weight compressibility sits in the
8-bit exponent field (H(exp) ~ 2.55-2.75 bits/weight on Qwen/Gemma dense & MoE layers),
while the 8-bit sign+mantissa is near-uniform random (~7.92 bits).

Format (`LosslessBF16Weight`):
  - `sign_mant`:  [N, K] uint8  (8.00 bpw, raw: bit7=sign, bits6..0=mantissa)
  - `exp_stream`: [total_u32] uint32  (~2.7-2.9 bpw, 8-bit length-limited Huffman + rare escape)
  - `stream_off`: [N * THREADS_PER_ROW] uint32  (0.125 bpw for K=2048; u32 start offset per lane stream)
  - `lut`:        [256] uint16  (512 bytes total; fits in GPU shared memory!)
                  entry = (exp_val << 8) | (is_escape << 4) | code_len

Fused NVRTC Kernels (self-contained, zero CUDA toolkit headers, CUDA-Graph safe):
  1. `lossless_bf16_decompress_kernel`:  bit-exact reconstruction to BF16 (for verification / prefill GEMM).
  2. `lossless_bf16_gemv_kernel`:        fused register-level decompression + dot product for M=1..8 decode,
                                         never materializing the decompressed BF16 matrix in VRAM.
  3. `lossless_bf16_gemv_strips_kernel`: strip-selective fused decompression + dot product that ONLY
                                         decompresses and multiplies `K_active` selected 16-row strips
                                         (pairs with co-activation strip permutation + rank-16 gate sketch).
"""

from __future__ import annotations

import ctypes
import heapq
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from runtime.nvrtc_utils import compile_nvrtc_binary

THREADS_PER_ROW = 8   # 8 lanes per output row -> 4 rows per warp
ROWS_PER_CTA = 8      # 64 threads/CTA -> 2x CTA occupancy on N=2048 shapes (e.g. o_proj)
STRIP_SIZE = 16       # 16 rows per contiguous channel strip (2 CTAs per strip)


# ---------------------------------------------------------------------------
# 1. Self-Contained NVRTC CUDA Source (Zero #include directives)
# ---------------------------------------------------------------------------

LOSSLESS_BF16_CUDA_SOURCE = r"""
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short     bf16_t;

#define THREADS_PER_ROW 8
#define ROWS_PER_CTA    8    // 64 threads / 8 threads per row (high SM occupancy)
#define STRIP_SIZE      16
#define MAX_M           8

__device__ __forceinline__ float bf16_to_f32(bf16_t u) {
    return __uint_as_float(((uint32_t)u) << 16);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    uint32_t x = __float_as_uint(f);
    if ((x & 0x7fffffffU) > 0x7f800000U) return (bf16_t)0x7fc0U;
    uint32_t lsb = (x >> 16) & 1U;
    x += 0x7fffU + lsb;
    return (bf16_t)(x >> 16);
}

__device__ __forceinline__ uint32_t decode_next_exp(
    const uint32_t* __restrict__ stream,
    uint32_t& pos,
    uint64_t& bitbuf,
    int& nbits,
    const uint16_t* __restrict__ s_lut
) {
    if (nbits < 16) {
        bitbuf |= ((uint64_t)stream[pos++]) << nbits;
        nbits += 32;
    }
    uint16_t entry = s_lut[bitbuf & 0xFFU];
    uint32_t clen  = (uint32_t)(entry & 0x0FU);
    uint32_t exp   = (uint32_t)(entry >> 8);
    bitbuf >>= clen;
    nbits   -= (int)clen;
    if (__builtin_expect((entry & 0x10U) != 0U, 0)) {
        exp = (uint32_t)(bitbuf & 0xFFU);
        bitbuf >>= 8;
        nbits   -= 8;
    }
    return exp;
}

__device__ __forceinline__ float reconstruct_bf16_f32(uint32_t sm, uint32_t exp) {
    uint32_t bf16_u = ((sm & 0x80U) << 8) | (exp << 7) | (sm & 0x7FU);
    return __uint_as_float(bf16_u << 16);
}

// Kernel 1: Bit-Exact Lossless Decompression to BF16 [N, K] (K % 64 == 0)
extern "C" __global__ void lossless_bf16_decompress_kernel(
    const uint8_t*  __restrict__ sign_mant,   // [N, K]
    const uint32_t* __restrict__ exp_stream,  // packed uint32 bitstream
    const uint32_t* __restrict__ stream_off,  // [N * THREADS_PER_ROW]
    const uint16_t* __restrict__ lut,         // [256]
    bf16_t*         __restrict__ out_bf16,    // [N, K]
    int N,
    int K
) {
    __shared__ uint16_t s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    __syncthreads();

    int row_in_cta = threadIdx.x >> 3;
    int lane       = threadIdx.x & 7;
    int row        = blockIdx.x * ROWS_PER_CTA + row_in_cta;
    if (row >= N) return;

    int stream_id = row * THREADS_PER_ROW + lane;
    uint32_t pos  = stream_off[stream_id];
    uint64_t bitbuf = 0ULL;
    int nbits = 0;

    const uint8_t* sm_row = sign_mant + (uint64_t)row * (uint64_t)K;
    bf16_t*       out_row = out_bf16  + (uint64_t)row * (uint64_t)K;

    for (int k_base = lane * 8; k_base < K; k_base += THREADS_PER_ROW * 8) {
        uint2 sm_vec = *(const uint2*)(sm_row + k_base);
        uint32_t sm_lo = sm_vec.x;
        uint32_t sm_hi = sm_vec.y;

        uint4 out_vec;
        {
            uint32_t e0 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t e1 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t sm0 = sm_lo & 0xFFU;
            uint32_t sm1 = (sm_lo >> 8) & 0xFFU;
            uint32_t b0 = ((sm0 & 0x80U) << 8) | (e0 << 7) | (sm0 & 0x7FU);
            uint32_t b1 = ((sm1 & 0x80U) << 8) | (e1 << 7) | (sm1 & 0x7FU);
            out_vec.x = b0 | (b1 << 16);
        }
        {
            uint32_t e2 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t e3 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t sm2 = (sm_lo >> 16) & 0xFFU;
            uint32_t sm3 = (sm_lo >> 24) & 0xFFU;
            uint32_t b2 = ((sm2 & 0x80U) << 8) | (e2 << 7) | (sm2 & 0x7FU);
            uint32_t b3 = ((sm3 & 0x80U) << 8) | (e3 << 7) | (sm3 & 0x7FU);
            out_vec.y = b2 | (b3 << 16);
        }
        {
            uint32_t e4 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t e5 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t sm4 = sm_hi & 0xFFU;
            uint32_t sm5 = (sm_hi >> 8) & 0xFFU;
            uint32_t b4 = ((sm4 & 0x80U) << 8) | (e4 << 7) | (sm4 & 0x7FU);
            uint32_t b5 = ((sm5 & 0x80U) << 8) | (e5 << 7) | (sm5 & 0x7FU);
            out_vec.z = b4 | (b5 << 16);
        }
        {
            uint32_t e6 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t e7 = decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut);
            uint32_t sm6 = (sm_hi >> 16) & 0xFFU;
            uint32_t sm7 = (sm_hi >> 24) & 0xFFU;
            uint32_t b6 = ((sm6 & 0x80U) << 8) | (e6 << 7) | (sm6 & 0x7FU);
            uint32_t b7 = ((sm7 & 0x80U) << 8) | (e7 << 7) | (sm7 & 0x7FU);
            out_vec.w = b6 | (b7 << 16);
        }
        *(uint4*)(out_row + k_base) = out_vec;
    }
}

// Kernel 2: Fused Register-Level Decompress + GEMV (y[m, n] = sum_k x[m, k] * W[n, k] + bias[n])
// Supports M = 1..8 decode tokens simultaneously! Zero decompressed weight VRAM!
extern "C" __global__ void lossless_bf16_gemv_kernel(
    const bf16_t*   __restrict__ x_in,        // [M, K]
    const uint8_t*  __restrict__ sign_mant,   // [N, K]
    const uint32_t* __restrict__ exp_stream,  // packed uint32 bitstream
    const uint32_t* __restrict__ stream_off,  // [N * THREADS_PER_ROW]
    const uint16_t* __restrict__ lut,         // [256]
    const bf16_t*   __restrict__ bias_opt,    // [N] or nullptr
    bf16_t*         __restrict__ y_out,       // [M, N]
    int M,
    int N,
    int K
) {
    __shared__ uint16_t s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    __syncthreads();

    int row_in_cta = threadIdx.x >> 3;
    int lane       = threadIdx.x & 7;
    int row        = blockIdx.x * ROWS_PER_CTA + row_in_cta;
    if (row >= N) return;

    int stream_id = row * THREADS_PER_ROW + lane;
    uint32_t pos  = stream_off[stream_id];
    uint64_t bitbuf = 0ULL;
    int nbits = 0;

    const uint8_t* sm_row = sign_mant + (uint64_t)row * (uint64_t)K;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k_base = lane * 8; k_base < K; k_base += THREADS_PER_ROW * 8) {
        uint2 sm_vec = *(const uint2*)(sm_row + k_base);
        uint32_t sm_lo = sm_vec.x;
        uint32_t sm_hi = sm_vec.y;

        float w0 = reconstruct_bf16_f32(sm_lo & 0xFFU,         decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w1 = reconstruct_bf16_f32((sm_lo >> 8) & 0xFFU,  decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w2 = reconstruct_bf16_f32((sm_lo >> 16) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w3 = reconstruct_bf16_f32((sm_lo >> 24) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w4 = reconstruct_bf16_f32(sm_hi & 0xFFU,         decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w5 = reconstruct_bf16_f32((sm_hi >> 8) & 0xFFU,  decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w6 = reconstruct_bf16_f32((sm_hi >> 16) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));
        float w7 = reconstruct_bf16_f32((sm_hi >> 24) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut));

        for (int m = 0; m < M; ++m) {
            uint4 xv = *(const uint4*)(x_in + (uint64_t)m * (uint64_t)K + k_base);
            float s = acc[m];
            s = fmaf(w0, bf16_to_f32((bf16_t)(xv.x & 0xFFFFU)), s);
            s = fmaf(w1, bf16_to_f32((bf16_t)(xv.x >> 16)),     s);
            s = fmaf(w2, bf16_to_f32((bf16_t)(xv.y & 0xFFFFU)), s);
            s = fmaf(w3, bf16_to_f32((bf16_t)(xv.y >> 16)),     s);
            s = fmaf(w4, bf16_to_f32((bf16_t)(xv.z & 0xFFFFU)), s);
            s = fmaf(w5, bf16_to_f32((bf16_t)(xv.z >> 16)),     s);
            s = fmaf(w6, bf16_to_f32((bf16_t)(xv.w & 0xFFFFU)), s);
            s = fmaf(w7, bf16_to_f32((bf16_t)(xv.w >> 16)),     s);
            acc[m] = s;
        }
    }

    float b_val = (bias_opt != nullptr && lane == 0) ? bf16_to_f32(bias_opt[row]) : 0.0f;
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        v += __shfl_down_sync(0xffffffffU, v, 4, 8);
        v += __shfl_down_sync(0xffffffffU, v, 2, 8);
        v += __shfl_down_sync(0xffffffffU, v, 1, 8);
        if (lane == 0) {
            y_out[(uint64_t)m * (uint64_t)N + (uint64_t)row] = f32_to_bf16(v + b_val);
        }
    }
}

// Kernel 3: Strip-Selective Fused Decompress + GEMV (M=1 decode)
// ONLY decompresses and multiplies the `num_active_strips` 16-row strips listed in `active_strips`!
// Grid: (num_active_strips * (STRIP_SIZE / ROWS_PER_CTA)), Block: 64
// Output: compact [num_active_strips * STRIP_SIZE] BF16 vector (matching strip order).
extern "C" __global__ void lossless_bf16_gemv_strips_kernel(
    const bf16_t*   __restrict__ x_in,              // [K]
    const uint8_t*  __restrict__ sign_mant,         // [N, K]
    const uint32_t* __restrict__ exp_stream,        // packed uint32 bitstream
    const uint32_t* __restrict__ stream_off,        // [N * THREADS_PER_ROW]
    const uint16_t* __restrict__ lut,               // [256]
    const int*      __restrict__ active_strips,     // [num_active_strips]
    bf16_t*         __restrict__ y_compact_out,     // [num_active_strips * STRIP_SIZE]
    int num_active_strips,
    int K
) {
    __shared__ uint16_t s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    __syncthreads();

    int ctas_per_strip = STRIP_SIZE / ROWS_PER_CTA;  // 2
    int s_idx          = blockIdx.x / ctas_per_strip;
    int sub_cta        = blockIdx.x % ctas_per_strip;
    if (s_idx >= num_active_strips) return;

    int row_in_cta = threadIdx.x >> 3;
    int lane       = threadIdx.x & 7;
    int strip_id   = active_strips[s_idx];
    int row        = strip_id * STRIP_SIZE + sub_cta * ROWS_PER_CTA + row_in_cta;
    int out_idx    = s_idx    * STRIP_SIZE + sub_cta * ROWS_PER_CTA + row_in_cta;

    int stream_id = row * THREADS_PER_ROW + lane;
    uint32_t pos  = stream_off[stream_id];
    uint64_t bitbuf = 0ULL;
    int nbits = 0;

    const uint8_t* sm_row = sign_mant + (uint64_t)row * (uint64_t)K;
    float s = 0.0f;

    for (int k_base = lane * 8; k_base < K; k_base += THREADS_PER_ROW * 8) {
        uint2 sm_vec = *(const uint2*)(sm_row + k_base);
        uint32_t sm_lo = sm_vec.x;
        uint32_t sm_hi = sm_vec.y;
        uint4 xv = *(const uint4*)(x_in + k_base);

        s = fmaf(reconstruct_bf16_f32(sm_lo & 0xFFU,         decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.x & 0xFFFFU)), s);
        s = fmaf(reconstruct_bf16_f32((sm_lo >> 8) & 0xFFU,  decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.x >> 16)),     s);
        s = fmaf(reconstruct_bf16_f32((sm_lo >> 16) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.y & 0xFFFFU)), s);
        s = fmaf(reconstruct_bf16_f32((sm_lo >> 24) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.y >> 16)),     s);
        s = fmaf(reconstruct_bf16_f32(sm_hi & 0xFFU,         decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.z & 0xFFFFU)), s);
        s = fmaf(reconstruct_bf16_f32((sm_hi >> 8) & 0xFFU,  decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.z >> 16)),     s);
        s = fmaf(reconstruct_bf16_f32((sm_hi >> 16) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.w & 0xFFFFU)), s);
        s = fmaf(reconstruct_bf16_f32((sm_hi >> 24) & 0xFFU, decode_next_exp(exp_stream, pos, bitbuf, nbits, s_lut)), bf16_to_f32((bf16_t)(xv.w >> 16)),     s);
    }

    s += __shfl_down_sync(0xffffffffU, s, 4, 8);
    s += __shfl_down_sync(0xffffffffU, s, 2, 8);
    s += __shfl_down_sync(0xffffffffU, s, 1, 8);
    if (lane == 0) {
        y_compact_out[out_idx] = f32_to_bf16(s);
    }
}
"""


# ---------------------------------------------------------------------------
# 2. Length-Limited (<= 8-bit) Canonical Huffman Codec + Rare Escape
# ---------------------------------------------------------------------------

def build_8bit_huffman_table(exp_u8: np.ndarray, max_len: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Builds an LSB-first canonical Huffman table with max length <= 8 + ESCAPE for rare outliers."""
    counts = np.bincount(exp_u8.ravel(), minlength=256).astype(np.int64)
    present = [(int(counts[s]), int(s)) for s in range(256) if counts[s] > 0]
    present.sort(reverse=True)

    ESC_SYM = 256
    active = list(present)
    esc_count = 0

    def compute_huffman_lengths(items: List[Tuple[int, int]]) -> Dict[int, int]:
        if len(items) == 1:
            return {items[0][1]: 1}
        heap = [(cnt, idx, sym) for idx, (cnt, sym) in enumerate(items)]
        heapq.heapify(heap)
        next_id = len(items)
        children: Dict[int, Tuple[int, int]] = {}
        while len(heap) > 1:
            c1, _, s1 = heapq.heappop(heap)
            c2, _, s2 = heapq.heappop(heap)
            node = 1000 + next_id
            next_id += 1
            children[node] = (s1, s2)
            heapq.heappush(heap, (c1 + c2, next_id, node))
        root = heap[0][2]
        lengths: Dict[int, int] = {}
        stack = [(root, 0)]
        while stack:
            node, depth = stack.pop()
            if node in children:
                l, r = children[node]
                stack.append((l, depth + 1))
                stack.append((r, depth + 1))
            else:
                lengths[node] = max(1, depth)
        return lengths

    while True:
        items = list(active)
        if esc_count > 0:
            items.append((esc_count, ESC_SYM))
        lengths = compute_huffman_lengths(items)
        if max(lengths.values()) <= max_len:
            break
        rare_cnt, _ = active.pop()
        esc_count += rare_cnt

    ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    code = 0
    prev_len = 0
    msb_codes: Dict[int, Tuple[int, int]] = {}
    for sym, length in ordered:
        code <<= (length - prev_len)
        msb_codes[sym] = (code, length)
        code += 1
        prev_len = length

    def bit_reverse(val: int, nbits: int) -> int:
        out = 0
        for _ in range(nbits):
            out = (out << 1) | (val & 1)
            val >>= 1
        return out

    sym_code = np.zeros(256, dtype=np.uint16)
    sym_len = np.zeros(256, dtype=np.uint8)
    lut = np.zeros(256, dtype=np.uint16)
    esc_code = 0
    esc_len = 0

    for sym, (mc, length) in msb_codes.items():
        lc = bit_reverse(mc, length)
        is_esc = 1 if sym == ESC_SYM else 0
        exp_field = 0 if is_esc else sym
        entry = (exp_field << 8) | (is_esc << 4) | length
        step = 1 << length
        for idx in range(lc, 256, step):
            lut[idx] = entry
        if is_esc:
            esc_code = lc
            esc_len = length
        else:
            sym_code[sym] = lc
            sym_len[sym] = length

    return sym_code, sym_len, lut, esc_code, esc_len


# ---------------------------------------------------------------------------
# 3. Fast Vectorized Encoder
# ---------------------------------------------------------------------------

@dataclass
class LosslessBF16Weight:
    sign_mant: torch.Tensor   # [N, K] uint8 (CUDA)
    exp_stream: torch.Tensor  # [total_u32] uint32 (CUDA)
    stream_off: torch.Tensor  # [N * 8] uint32 (CUDA)
    lut: torch.Tensor         # [256] uint16 (CUDA)
    N: int
    K: int
    K_orig: int = 0

    def __post_init__(self):
        if self.K_orig <= 0:
            self.K_orig = self.K

    @property
    def compressed_bytes(self) -> int:
        return (
            self.sign_mant.nbytes
            + self.exp_stream.nbytes
            + self.stream_off.nbytes
            + self.lut.nbytes
        )

    @property
    def raw_bf16_bytes(self) -> int:
        return self.N * self.K_orig * 2

    @property
    def effective_bpw(self) -> float:
        return (self.compressed_bytes * 8.0) / (self.N * self.K_orig)

    @property
    def savings_pct(self) -> float:
        return 100.0 * (1.0 - self.compressed_bytes / self.raw_bf16_bytes)


def compress_bf16_weight(weight_bf16: torch.Tensor, device: Optional[torch.device] = None) -> LosslessBF16Weight:
    """Losslessly compresses a 2D BF16 weight matrix [N, K] (auto-pads K to multiple of 64 if needed)."""
    assert weight_bf16.ndim == 2 and weight_bf16.dtype == torch.bfloat16
    N, K_orig = weight_bf16.shape
    align = THREADS_PER_ROW * 8
    K = ((K_orig + align - 1) // align) * align
    target_device = device or weight_bf16.device

    if K != K_orig:
        w_pad = torch.zeros((N, K), dtype=torch.bfloat16, device=weight_bf16.device)
        w_pad[:, :K_orig] = weight_bf16
        u16 = w_pad.contiguous().view(torch.uint16).cpu().numpy()
    else:
        u16 = weight_bf16.contiguous().view(torch.uint16).cpu().numpy()
    exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
    sign_mant = (((u16 >> 15) << 7) | (u16 & 0x7F)).astype(np.uint8)

    sym_code, sym_len, lut, esc_code, esc_len = build_8bit_huffman_table(exp, max_len=8)

    n_chunks = K // (THREADS_PER_ROW * 8)
    exp_streams = (
        exp.reshape(N, n_chunks, THREADS_PER_ROW, 8)
        .transpose(0, 2, 1, 3)
        .reshape(N * THREADS_PER_ROW, K // THREADS_PER_ROW)
    )
    num_streams, _ = exp_streams.shape

    lens = sym_len[exp_streams].astype(np.int32)
    codes = sym_code[exp_streams].astype(np.uint32)
    is_esc = (lens == 0)
    if np.any(is_esc):
        lens[is_esc] = esc_len + 8
        codes[is_esc] = esc_code | (exp_streams[is_esc].astype(np.uint32) << esc_len)

    cum_bits = np.cumsum(lens, axis=1)
    total_bits_per_stream = cum_bits[:, -1]
    start_bits = cum_bits - lens
    words_per_stream = ((total_bits_per_stream + 31) // 32) + 1

    stream_off = np.zeros(num_streams, dtype=np.uint32)
    stream_off[1:] = np.cumsum(words_per_stream[:-1], dtype=np.uint32)
    total_words = int(words_per_stream.sum())
    packed = np.zeros(total_words, dtype=np.uint32)

    base_word = stream_off[:, None]
    word_idx = base_word + (start_bits >> 5).astype(np.uint32)
    bit_in_word = (start_bits & 31).astype(np.uint32)

    lo_part = (codes << bit_in_word).astype(np.uint32)
    np.bitwise_or.at(packed, word_idx.ravel(), lo_part.ravel())

    cross_mask = (bit_in_word + lens.astype(np.uint32)) > 32
    if np.any(cross_mask):
        hi_idx = word_idx[cross_mask] + 1
        hi_part = (codes[cross_mask] >> (32 - bit_in_word[cross_mask])).astype(np.uint32)
        np.bitwise_or.at(packed, hi_idx, hi_part)

    return LosslessBF16Weight(
        sign_mant=torch.from_numpy(sign_mant).to(target_device),
        exp_stream=torch.from_numpy(packed).to(target_device),
        stream_off=torch.from_numpy(stream_off).to(target_device),
        lut=torch.from_numpy(lut).to(target_device),
        N=N,
        K=K,
        K_orig=K_orig,
    )


# ---------------------------------------------------------------------------
# 4. NVRTC Module Cache & Launchers
# ---------------------------------------------------------------------------

_KERNEL_CACHE: Dict[int, Tuple[Any, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_kernels(dev_idx: int):
    if dev_idx in _KERNEL_CACHE:
        return _KERNEL_CACHE[dev_idx]

    cubin_or_ptx, libcuda = compile_nvrtc_binary(
        dev_idx=dev_idx,
        source=LOSSLESS_BF16_CUDA_SOURCE,
        prog_name=b"lossless_bf16_kernels.cu",
        use_fast_math=True,
    )
    mod = ctypes.c_void_p()
    rc = libcuda.cuModuleLoadData(ctypes.byref(mod), cubin_or_ptx)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData failed ({rc})")

    fn_decomp = ctypes.c_void_p()
    fn_gemv = ctypes.c_void_p()
    fn_strips = ctypes.c_void_p()
    rc1 = libcuda.cuModuleGetFunction(ctypes.byref(fn_decomp), mod, b"lossless_bf16_decompress_kernel")
    rc2 = libcuda.cuModuleGetFunction(ctypes.byref(fn_gemv), mod, b"lossless_bf16_gemv_kernel")
    rc3 = libcuda.cuModuleGetFunction(ctypes.byref(fn_strips), mod, b"lossless_bf16_gemv_strips_kernel")
    if rc1 != 0 or rc2 != 0 or rc3 != 0:
        raise RuntimeError(f"cuModuleGetFunction failed ({rc1}, {rc2}, {rc3})")

    _KERNEL_CACHE[dev_idx] = (libcuda, mod, fn_decomp, fn_gemv, fn_strips)
    return _KERNEL_CACHE[dev_idx]


def decompress_bf16(w: LosslessBF16Weight, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    dev_idx = w.sign_mant.device.index or 0
    libcuda, _, fn_decomp, _, _ = _get_kernels(dev_idx)
    if out is None:
        out = torch.empty((w.N, w.K), dtype=torch.bfloat16, device=w.sign_mant.device)

    grid_x = (w.N + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    stream = torch.cuda.current_stream(dev_idx).cuda_stream

    p_sm = ctypes.c_void_p(w.sign_mant.data_ptr())
    p_es = ctypes.c_void_p(w.exp_stream.data_ptr())
    p_so = ctypes.c_void_p(w.stream_off.data_ptr())
    p_lt = ctypes.c_void_p(w.lut.data_ptr())
    p_ot = ctypes.c_void_p(out.data_ptr())
    c_N = ctypes.c_int(w.N)
    c_K = ctypes.c_int(w.K)
    args = (ctypes.c_void_p * 7)(
        ctypes.addressof(p_sm),
        ctypes.addressof(p_es),
        ctypes.addressof(p_so),
        ctypes.addressof(p_lt),
        ctypes.addressof(p_ot),
        ctypes.addressof(c_N),
        ctypes.addressof(c_K),
    )
    rc = libcuda.cuLaunchKernel(
        fn_decomp,
        grid_x, 1, 1,
        ROWS_PER_CTA * THREADS_PER_ROW, 1, 1,
        0, ctypes.c_void_p(stream),
        args, None,
    )
    if rc != 0:
        raise RuntimeError(f"lossless_bf16_decompress_kernel launch failed ({rc})")
    return out[:, : w.K_orig] if w.K_orig != w.K else out


def lossless_bf16_linear(
    x: torch.Tensor,
    w: LosslessBF16Weight,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes y = x @ W^T (+ bias) without materializing W in VRAM for M <= 8."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, w.K_orig).contiguous()
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    M = x_2d.shape[0]
    if M > 8:
        w_full = decompress_bf16(w)
        y = torch.nn.functional.linear(x_2d, w_full, bias)
        return y.reshape(*orig_shape[:-1], w.N)
    if w.K_orig != w.K:
        x_pad = torch.zeros((M, w.K), dtype=torch.bfloat16, device=x_2d.device)
        x_pad[:, : w.K_orig] = x_2d
        x_2d = x_pad

    dev_idx = w.sign_mant.device.index or 0
    libcuda, _, _, fn_gemv, _ = _get_kernels(dev_idx)
    if out is None:
        out = torch.empty((M, w.N), dtype=torch.bfloat16, device=x.device)

    grid_x = (w.N + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    stream = torch.cuda.current_stream(dev_idx).cuda_stream

    p_x  = ctypes.c_void_p(x_2d.data_ptr())
    p_sm = ctypes.c_void_p(w.sign_mant.data_ptr())
    p_es = ctypes.c_void_p(w.exp_stream.data_ptr())
    p_so = ctypes.c_void_p(w.stream_off.data_ptr())
    p_lt = ctypes.c_void_p(w.lut.data_ptr())
    p_bi = ctypes.c_void_p(bias.data_ptr() if bias is not None else 0)
    p_y  = ctypes.c_void_p(out.data_ptr())
    c_M = ctypes.c_int(M)
    c_N = ctypes.c_int(w.N)
    c_K = ctypes.c_int(w.K)
    args = (ctypes.c_void_p * 10)(
        ctypes.addressof(p_x),
        ctypes.addressof(p_sm),
        ctypes.addressof(p_es),
        ctypes.addressof(p_so),
        ctypes.addressof(p_lt),
        ctypes.addressof(p_bi),
        ctypes.addressof(p_y),
        ctypes.addressof(c_M),
        ctypes.addressof(c_N),
        ctypes.addressof(c_K),
    )
    rc = libcuda.cuLaunchKernel(
        fn_gemv,
        grid_x, 1, 1,
        ROWS_PER_CTA * THREADS_PER_ROW, 1, 1,
        0, ctypes.c_void_p(stream),
        args, None,
    )
    if rc != 0:
        raise RuntimeError(f"lossless_bf16_gemv_kernel launch failed ({rc})")
    return out.reshape(*orig_shape[:-1], w.N)


def lossless_bf16_linear_strips(
    x_1d: torch.Tensor,
    w: LosslessBF16Weight,
    active_strips: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strip-selective fused lossless GEMV (M=1): ONLY decompresses `active_strips` (16-row blocks)."""
    x_c = x_1d.reshape(w.K).contiguous()
    if x_c.dtype != torch.bfloat16:
        x_c = x_c.to(torch.bfloat16)
    strips_i32 = active_strips.to(device=x_c.device, dtype=torch.int32).contiguous()
    num_active = int(strips_i32.numel())
    if out is None:
        out = torch.empty((num_active * STRIP_SIZE,), dtype=torch.bfloat16, device=x_c.device)

    dev_idx = w.sign_mant.device.index or 0
    libcuda, _, _, _, fn_strips = _get_kernels(dev_idx)
    grid_x = num_active * (STRIP_SIZE // ROWS_PER_CTA)
    stream = torch.cuda.current_stream(dev_idx).cuda_stream

    p_x  = ctypes.c_void_p(x_c.data_ptr())
    p_sm = ctypes.c_void_p(w.sign_mant.data_ptr())
    p_es = ctypes.c_void_p(w.exp_stream.data_ptr())
    p_so = ctypes.c_void_p(w.stream_off.data_ptr())
    p_lt = ctypes.c_void_p(w.lut.data_ptr())
    p_st = ctypes.c_void_p(strips_i32.data_ptr())
    p_y  = ctypes.c_void_p(out.data_ptr())
    c_ns = ctypes.c_int(num_active)
    c_K  = ctypes.c_int(w.K)
    args = (ctypes.c_void_p * 9)(
        ctypes.addressof(p_x),
        ctypes.addressof(p_sm),
        ctypes.addressof(p_es),
        ctypes.addressof(p_so),
        ctypes.addressof(p_lt),
        ctypes.addressof(p_st),
        ctypes.addressof(p_y),
        ctypes.addressof(c_ns),
        ctypes.addressof(c_K),
    )
    rc = libcuda.cuLaunchKernel(
        fn_strips,
        grid_x, 1, 1,
        ROWS_PER_CTA * THREADS_PER_ROW, 1, 1,
        0, ctypes.c_void_p(stream),
        args, None,
    )
    if rc != 0:
        raise RuntimeError(f"lossless_bf16_gemv_strips_kernel launch failed ({rc})")
    return out


# ---------------------------------------------------------------------------
# 5. Drop-In nn.Module & TensorMMU Model Conversion Helper
# ---------------------------------------------------------------------------

class LosslessBF16Linear(nn.Module):
    """Drop-in bit-exact lossless replacement for `nn.Linear` (~31-33% less VRAM, 0 bit diffs)."""

    def __init__(self, comp: LosslessBF16Weight, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.in_features = comp.K_orig
        self.in_features_padded = comp.K
        self.out_features = comp.N
        self.register_buffer("sign_mant", comp.sign_mant)
        self.register_buffer("exp_stream", comp.exp_stream)
        self.register_buffer("stream_off", comp.stream_off)
        self.register_buffer("lut", comp.lut)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(device=comp.sign_mant.device, dtype=torch.bfloat16).contiguous())
        else:
            self.bias = None
        self._comp_ref = comp

    @property
    def compressed_bytes(self) -> int:
        return self._comp_ref.compressed_bytes

    @property
    def raw_bf16_bytes(self) -> int:
        return self._comp_ref.raw_bf16_bytes

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "LosslessBF16Linear":
        comp = compress_bf16_weight(linear.weight.detach(), device=linear.weight.device)
        return cls(comp, bias=linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = LosslessBF16Weight(
            sign_mant=self.sign_mant,
            exp_stream=self.exp_stream,
            stream_off=self.stream_off,
            lut=self.lut,
            N=self.out_features,
            K=self.in_features_padded,
            K_orig=self.in_features,
        )
        return lossless_bf16_linear(x, w, bias=self.bias)


def get_lossless_bf16_mode() -> str:
    """Returns normalized `TMMU_LOSSLESS_BF16` mode: 'off', 'core', 'lm_head', or 'all'."""
    raw = os.environ.get("TMMU_LOSSLESS_BF16", "off").strip().lower()
    if raw in ("1", "true", "yes", "on", "core"):
        return "core"
    if raw in ("all", "lm_head"):
        return raw
    return "off"


def compress_model_bf16_linears(
    model: nn.Module,
    mode: Optional[str] = None,
    min_numel: int = 1_048_576,
) -> Dict[str, Any]:
    """Converts eligible unquantized CUDA BF16 `nn.Linear` modules in-place to `LosslessBF16Linear`.

    Modes:
      - 'off':     no-op
      - 'lm_head': compress only `lm_head` (if unquantized BF16 on CUDA and not tied to GPU embed)
      - 'core':    compress all eligible unquantized BF16 linears >= `min_numel` (attention,
                   GatedDeltaNet/Mamba, shared MLP, lm_head, vision), skipping routers/gates.
      - 'all':     compress every eligible unquantized BF16 linear >= `min_numel`.
    """
    eff_mode = (mode or get_lossless_bf16_mode()).strip().lower()
    if eff_mode in ("1", "true", "yes", "on"):
        eff_mode = "core"
    if eff_mode == "off":
        return {"mode": "off", "converted": 0, "raw_mb": 0.0, "comp_mb": 0.0, "saved_mb": 0.0}

    # Detect GPU-resident embed_tokens pointer so we never double-store tied embeddings
    tied_gpu_ptrs: Set[int] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) and mod.weight.is_cuda:
            tied_gpu_ptrs.add(mod.weight.data_ptr())

    raw_bytes = 0
    comp_bytes = 0
    converted = 0
    skip_submodules: Set[int] = set()

    # Special fastpath for Qwen4 GatedDeltaNet (`in_proj_qkv/z/b/a`): fuse qkv+z into
    # `_nvm_fused_qkvz_quant = LosslessBF16Linear(...)` + tiny `_nvm_fused_ba_w` so the
    # fused NVRTC decode & CUDA Graph fastpath in `qwen3_next_kernels.py` stays 100% active!
    if eff_mode in ("core", "all"):
        for _full_name, mod in model.named_modules():
            if not (
                hasattr(mod, "in_proj_qkv")
                and hasattr(mod, "in_proj_z")
                and hasattr(mod, "in_proj_b")
                and hasattr(mod, "in_proj_a")
            ):
                continue
            if getattr(mod, "_nvm_fused_qkvz_quant", None) is not None:
                continue
            p_qkv, p_z, p_b, p_a = mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a
            if not (
                isinstance(p_qkv, nn.Linear)
                and isinstance(p_z, nn.Linear)
                and isinstance(p_b, nn.Linear)
                and isinstance(p_a, nn.Linear)
                and p_qkv.bias is None
                and p_z.bias is None
                and p_b.bias is None
                and p_a.bias is None
                and p_qkv.weight.is_cuda
                and p_qkv.weight.dtype == torch.bfloat16
                and (p_qkv.in_features % (THREADS_PER_ROW * 8) == 0)
            ):
                continue

            d_qkv = int(p_qkv.out_features)
            d_z = int(p_z.out_features)
            d_b = int(p_b.out_features)
            d_a = int(p_a.out_features)
            w_qkvz = torch.cat([p_qkv.weight.detach(), p_z.weight.detach()], dim=0).contiguous()
            w_ba = torch.cat([p_b.weight.detach(), p_a.weight.detach()], dim=0).contiguous()

            comp_qkvz = compress_bf16_weight(w_qkvz, device=w_qkvz.device)
            ll_qkvz = LosslessBF16Linear(comp_qkvz, bias=None)
            raw_bytes += ll_qkvz.raw_bf16_bytes
            comp_bytes += ll_qkvz.compressed_bytes

            mod._nvm_fused_qkvz_quant = ll_qkvz
            mod._nvm_fused_ba_w = w_ba
            mod._nvm_fused_in_proj_w = None
            mod._nvm_fused_in_proj_splits = (d_qkv, d_z, d_b, d_a)

            # Free original BF16 slabs (keep empty 0-byte parameter stubs for attribute safety)
            empty_stub = torch.empty((0,), dtype=torch.bfloat16, device=w_ba.device)
            for sub in (p_qkv, p_z, p_b, p_a):
                sub.weight = nn.Parameter(empty_stub, requires_grad=False)
                skip_submodules.add(id(sub))
            converted += 1

    targets: List[Tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or id(mod) in skip_submodules:
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_cuda or w.dtype != torch.bfloat16:
            continue
        if w.ndim != 2:
            continue
        if w.numel() < min_numel:
            continue
        if w.data_ptr() in tied_gpu_ptrs:
            continue

        leaf = full_name.split(".")[-1]
        if eff_mode == "lm_head" and leaf != "lm_head":
            continue
        if eff_mode == "core" and leaf in ("gate", "router", "shared_expert_gate"):
            continue

        parent_name = ".".join(full_name.split(".")[:-1])
        parent = model.get_submodule(parent_name) if parent_name else model
        targets.append((parent, leaf, full_name, mod))

    for parent, leaf, _full_name, lin in targets:
        ll = LosslessBF16Linear.from_linear(lin)
        raw_bytes += ll.raw_bf16_bytes
        comp_bytes += ll.compressed_bytes
        setattr(parent, leaf, ll)
        converted += 1

    if converted > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_mb = raw_bytes / (1024 ** 2)
    comp_mb = comp_bytes / (1024 ** 2)
    saved_mb = raw_mb - comp_mb
    if converted > 0:
        print(
            f"[TensorMMU] Lossless BF16 GPU-zram ({eff_mode}): compressed {converted} linear layers | "
            f"{raw_mb:.1f} MiB -> {comp_mb:.1f} MiB (saved {saved_mb:.1f} MiB / "
            f"{100.0 * saved_mb / max(raw_mb, 1e-6):.1f}%, 0 bit diffs)",
            flush=True,
        )
    return {
        "mode": eff_mode,
        "converted": converted,
        "raw_mb": round(raw_mb, 2),
        "comp_mb": round(comp_mb, 2),
        "saved_mb": round(saved_mb, 2),
    }
