"""Prototype & Cold-L2 Benchmark: Warp-Coalesced 3-Bit Bitmap + PTX mma.sync.m16n8k16 Lossless BF16.

Eliminates 100% of variable-length Huffman cache-line amplification:
  - `sign_mant`:    [K//64, N, 64] uint8  (8.00 bpw, 1024 contiguous bytes per 16-row CTA per tile)
  - `exp_3bit`:     [K//64, N, 6]  uint32 (3.00 bpw, 384 contiguous bytes per 16-row CTA per tile)
  - `top7_lo/hi`:   passed in 2 uint32 registers (0 shared-memory LUT bank conflicts!)
  - `row_out_off`:  [N + 1] uint32 + `row_outliers`: [num_outliers] uint32 ((k << 8) | raw_exp)
                    Handles the ~0.3-1.0% outlier exponents bit-exactly with zero warp divergence!

Total footprint: ~11.1-11.3 bpw (~30% bit-exact lossless VRAM savings, 0 bit diffs),
with 100% coalesced 128-byte DRAM reads and PTX `mma.sync.aligned.m16n8k16` Tensor Core compute.
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.nvrtc_utils import compile_nvrtc_binary
from benchmarks.bench_lossless_bf16 import bench_cuda

ZIPSERV_TC_CUDA_SOURCE = r"""
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short     bf16_t;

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

__device__ __forceinline__ uint32_t decode_3bit_exp(uint32_t code3, uint32_t top7_lo, uint32_t top7_hi) {
    // code3 in 0..7; 0..3 -> byte of top7_lo, 4..6 -> byte of top7_hi, 7 -> 0 (patched by outlier list)
    uint32_t word = (code3 < 4U) ? top7_lo : top7_hi;
    return (word >> ((code3 & 3U) * 8U)) & 0xFFU;
}

// GPU Encoder Pass 1: pack [K//64, N, 64] sign_mant, [K//64, N, 6] exp_3bit, and count per-row outliers
// Grid: ((N + 127) / 128), Block: 128 (1 thread per row? No — 1 thread per (row, k_tile) for max speed!)
// Grid: ((N * (K/64) + 127) / 128), Block: 128
extern "C" __global__ void zipserv_encode_tiles_kernel(
    const bf16_t*   __restrict__ w_bf16,      // [N, K_orig]
    const uint8_t*  __restrict__ exp_to_code, // [256] -> 0..6 or 7 (outlier)
    uint8_t*        __restrict__ sign_mant,   // [K/64, N, 64]
    uint32_t*       __restrict__ exp_3bit,    // [K/64, N, 6]
    uint32_t*       __restrict__ row_out_cnt, // [N] (atomicAdd per outlier)
    int N,
    int K,
    int K_orig
) {
    int num_tiles = K >> 6;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N * num_tiles) return;
    int k_tile = tid / N;
    int row    = tid % N;

    const bf16_t* w_ptr = w_bf16 + (uint64_t)row * (uint64_t)K_orig + (uint64_t)(k_tile << 6);
    uint8_t*     sm_ptr = sign_mant + ((uint64_t)k_tile * (uint64_t)N + (uint64_t)row) * 64ULL;
    uint32_t*    e3_ptr = exp_3bit  + ((uint64_t)k_tile * (uint64_t)N + (uint64_t)row) * 6ULL;

    uint32_t out_cnt = 0U;
    // Pack 64 weights into 6 uint32 words (2 groups of 32 weights -> 3 uint32 each)
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint64_t lo64 = 0ULL;
        uint32_t hi32 = 0U;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int k_local = g * 32 + j;
            int k_abs = (k_tile << 6) + k_local;
            uint32_t u = (k_abs < K_orig) ? (uint32_t)w_ptr[k_local] : 0U;
            uint32_t exp = (u >> 7) & 0xFFU;
            sm_ptr[k_local] = (uint8_t)(((u >> 15) << 7) | (u & 0x7FU));
            uint32_t c3 = (uint32_t)exp_to_code[exp];
            if (c3 == 7U) out_cnt++;
            int bit_pos = j * 3;
            if (bit_pos < 64) {
                lo64 |= ((uint64_t)c3) << bit_pos;
                if (bit_pos > 61) {
                    hi32 |= c3 >> (64 - bit_pos);
                }
            } else {
                hi32 |= c3 << (bit_pos - 64);
            }
        }
        e3_ptr[g * 3 + 0] = (uint32_t)(lo64 & 0xFFFFFFFFULL);
        e3_ptr[g * 3 + 1] = (uint32_t)(lo64 >> 32);
        e3_ptr[g * 3 + 2] = hi32;
    }
    if (out_cnt > 0U) {
        atomicAdd(&row_out_cnt[row], out_cnt);
    }
}

// GPU Encoder Pass 2: collect sorted per-row outliers (1 thread per row)
extern "C" __global__ void zipserv_collect_outliers_kernel(
    const bf16_t*   __restrict__ w_bf16,      // [N, K_orig]
    const uint8_t*  __restrict__ exp_to_code, // [256]
    const uint32_t* __restrict__ row_out_off, // [N + 1]
    uint32_t*       __restrict__ row_outliers,// [total_outliers]
    int N,
    int K_orig
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    uint32_t pos = row_out_off[row];
    const bf16_t* w_ptr = w_bf16 + (uint64_t)row * (uint64_t)K_orig;
    for (int k = 0; k < K_orig; ++k) {
        uint32_t exp = ((uint32_t)w_ptr[k] >> 7) & 0xFFU;
        if (exp_to_code[exp] == 7U) {
            row_outliers[pos++] = ((uint32_t)k << 8) | exp;
        }
    }
}

// Fused Coalesced 3-Bit Bitmap + PTX mma.sync.m16n8k16 Tensor Core GEMM (1 <= M <= 16)
// Grid: ((N + 15) / 16), Block: 128 (4 warps, 16 output rows/CTA)
extern "C" __global__ void zipserv_mma_m16_kernel(
    const bf16_t*   __restrict__ x_in,        // [M, K]
    const uint8_t*  __restrict__ sign_mant,   // [K/64, N, 64]
    const uint32_t* __restrict__ exp_3bit,    // [K/64, N, 6]
    const uint32_t* __restrict__ row_out_off, // [N + 1]
    const uint32_t* __restrict__ row_outliers,// [total_outliers]
    const bf16_t*   __restrict__ bias_opt,    // [N] or nullptr
    bf16_t*         __restrict__ y_out,       // [M, N]
    int M,
    int N,
    int K,
    uint32_t top7_lo,
    uint32_t top7_hi
) {
    __shared__ bf16_t   s_W[16][72];   // 2304 B (padded -> 0 bank conflicts)
    __shared__ bf16_t   s_X[16][72];   // 2304 B
    __shared__ uint32_t s_E[16][6];    // 384 B (loaded 100% coalesced by tid 0..95!)
    __shared__ float    s_red[16][16]; // 1024 B

    int tid        = threadIdx.x;       // 0..127
    int row_in_cta = tid >> 3;          // 0..15
    int lane8      = tid & 7;           // 0..7
    int cta_row0   = blockIdx.x * 16;
    int row        = cta_row0 + row_in_cta;
    bool valid_row = (row < N);

    // Per-row outlier cursor (only lane8 == 0 tracks & patches outliers for its row!)
    uint32_t out_cur = 0U, out_end = 0U, next_out = 0xFFFFFFFFU;
    if (lane8 == 0 && valid_row) {
        out_cur = row_out_off[row];
        out_end = row_out_off[row + 1];
        if (out_cur < out_end) next_out = row_outliers[out_cur];
    }

    int warp_id   = tid >> 5;           // 0..3
    int row_group = (warp_id >> 1) * 8; // 0 or 8
    int k_half    = (warp_id & 1) * 32; // 0 or 32
    int wlane     = tid & 31;
    int grp       = wlane >> 2;         // 0..7
    int t_in_g    = wlane & 3;          // 0..3

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int num_tiles = K >> 6;

    for (int k_tile = 0; k_tile < num_tiles; ++k_tile) {
        int k_blk = k_tile << 6;
        uint64_t tile_row0 = (uint64_t)k_tile * (uint64_t)N + (uint64_t)cta_row0;

        // 1. Coalesced load of exp_3bit [16, 6] = 96 uint32 (384 contiguous bytes = 3 cache lines!)
        if (tid < 96) {
            int er = tid / 6;
            int ec = tid % 6;
            s_E[er][ec] = (cta_row0 + er < N) ? exp_3bit[(tile_row0 + er) * 6ULL + ec] : 0U;
        }

        // 2. Coalesced load of s_X[0..15][0..63] (1 uint4 per thread)
        if (row_in_cta < M) {
            *(uint4*)(&s_X[row_in_cta][lane8 * 8]) = *(const uint4*)(x_in + (uint64_t)row_in_cta * (uint64_t)K + k_blk + lane8 * 8);
        } else {
            *(uint4*)(&s_X[row_in_cta][lane8 * 8]) = make_uint4(0U, 0U, 0U, 0U);
        }

        // 3. Coalesced load of sign_mant [16, 64] = 1024 contiguous bytes (1 uint2 per thread!)
        uint2 sm_vec = valid_row
            ? *(const uint2*)(sign_mant + (tile_row0 + row_in_cta) * 64ULL + lane8 * 8)
            : make_uint2(0U, 0U);

        __syncthreads();

        // 4. Parallel branchless 3-bit decode of 8 weights per thread (zero LUT bank conflicts!)
        if (valid_row) {
            int g = lane8 >> 2;       // 0 or 1 (which 32-weight half)
            int l4 = lane8 & 3;       // 0..3 (which 8-weight chunk -> 24 bits)
            uint32_t w0 = s_E[row_in_cta][g * 3 + 0];
            uint32_t w1 = s_E[row_in_cta][g * 3 + 1];
            uint32_t w2 = s_E[row_in_cta][g * 3 + 2];

            // Extract 24 bits for chunk l4 (bits [l4*24 .. l4*24+23] of 96-bit {w0,w1,w2})
            uint32_t bits24;
            if (l4 == 0)      bits24 = w0 & 0xFFFFFFU;
            else if (l4 == 1) bits24 = (w0 >> 24) | ((w1 & 0xFFFFU) << 8);
            else if (l4 == 2) bits24 = (w1 >> 16) | ((w2 & 0xFFU) << 16);
            else              bits24 = (w2 >> 8);

            uint32_t sm_lo = sm_vec.x;
            uint32_t sm_hi = sm_vec.y;
            uint4 w_vec;
            {
                uint32_t e0 = decode_3bit_exp( bits24        & 7U, top7_lo, top7_hi);
                uint32_t e1 = decode_3bit_exp((bits24 >>  3) & 7U, top7_lo, top7_hi);
                uint32_t sm0 = sm_lo & 0xFFU, sm1 = (sm_lo >> 8) & 0xFFU;
                w_vec.x = (((sm0 & 0x80U) << 8) | (e0 << 7) | (sm0 & 0x7FU))
                        | ((((sm1 & 0x80U) << 8) | (e1 << 7) | (sm1 & 0x7FU)) << 16);
            }
            {
                uint32_t e2 = decode_3bit_exp((bits24 >>  6) & 7U, top7_lo, top7_hi);
                uint32_t e3 = decode_3bit_exp((bits24 >>  9) & 7U, top7_lo, top7_hi);
                uint32_t sm2 = (sm_lo >> 16) & 0xFFU, sm3 = (sm_lo >> 24) & 0xFFU;
                w_vec.y = (((sm2 & 0x80U) << 8) | (e2 << 7) | (sm2 & 0x7FU))
                        | ((((sm3 & 0x80U) << 8) | (e3 << 7) | (sm3 & 0x7FU)) << 16);
            }
            {
                uint32_t e4 = decode_3bit_exp((bits24 >> 12) & 7U, top7_lo, top7_hi);
                uint32_t e5 = decode_3bit_exp((bits24 >> 15) & 7U, top7_lo, top7_hi);
                uint32_t sm4 = sm_hi & 0xFFU, sm5 = (sm_hi >> 8) & 0xFFU;
                w_vec.z = (((sm4 & 0x80U) << 8) | (e4 << 7) | (sm4 & 0x7FU))
                        | ((((sm5 & 0x80U) << 8) | (e5 << 7) | (sm5 & 0x7FU)) << 16);
            }
            {
                uint32_t e6 = decode_3bit_exp((bits24 >> 18) & 7U, top7_lo, top7_hi);
                uint32_t e7 = decode_3bit_exp((bits24 >> 21) & 7U, top7_lo, top7_hi);
                uint32_t sm6 = (sm_hi >> 16) & 0xFFU, sm7 = (sm_hi >> 24) & 0xFFU;
                w_vec.w = (((sm6 & 0x80U) << 8) | (e6 << 7) | (sm6 & 0x7FU))
                        | ((((sm7 & 0x80U) << 8) | (e7 << 7) | (sm7 & 0x7FU)) << 16);
            }
            *(uint4*)(&s_W[row_in_cta][lane8 * 8]) = w_vec;
        } else {
            *(uint4*)(&s_W[row_in_cta][lane8 * 8]) = make_uint4(0U, 0U, 0U, 0U);
        }

        // Sync before lane0 patches the ~0.3% rare outliers in s_W
        __syncthreads();
        if (lane8 == 0 && valid_row) {
            uint32_t k_limit = (uint32_t)(k_blk + 64);
            while ((next_out >> 8) < k_limit) {
                int kl = (int)((next_out >> 8) - (uint32_t)k_blk);
                uint32_t raw_exp = next_out & 0xFFU;
                uint32_t cur_bf16 = (uint32_t)s_W[row_in_cta][kl];
                // Replace exponent bits [14:7] with raw_exp
                s_W[row_in_cta][kl] = (bf16_t)((cur_bf16 & 0x807FU) | (raw_exp << 7));
                out_cur++;
                next_out = (out_cur < out_end) ? row_outliers[out_cur] : 0xFFFFFFFFU;
            }
        }
        __syncthreads();

        // 5. Tensor Core MMA: each warp runs 2 m16n8k16 instructions
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int k_off = k_half + step * 16;
            uint32_t a0 = *(const uint32_t*)(&s_X[grp][k_off + t_in_g * 2]);
            uint32_t a1 = *(const uint32_t*)(&s_X[grp + 8][k_off + t_in_g * 2]);
            uint32_t a2 = *(const uint32_t*)(&s_X[grp][k_off + t_in_g * 2 + 8]);
            uint32_t a3 = *(const uint32_t*)(&s_X[grp + 8][k_off + t_in_g * 2 + 8]);

            uint32_t b0 = *(const uint32_t*)(&s_W[row_group + grp][k_off + t_in_g * 2]);
            uint32_t b1 = *(const uint32_t*)(&s_W[row_group + grp][k_off + t_in_g * 2 + 8]);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    if ((warp_id & 1) == 0) {
        s_red[grp][row_group + t_in_g * 2]         = d0;
        s_red[grp][row_group + t_in_g * 2 + 1]     = d1;
        s_red[grp + 8][row_group + t_in_g * 2]     = d2;
        s_red[grp + 8][row_group + t_in_g * 2 + 1] = d3;
    }
    __syncthreads();

    if ((warp_id & 1) == 1) {
        int local_n0 = row_group + t_in_g * 2;
        int out_n0   = cta_row0 + local_n0;
        int out_n1   = out_n0 + 1;
        float bias0  = (bias_opt != nullptr && out_n0 < N) ? bf16_to_f32(bias_opt[out_n0]) : 0.0f;
        float bias1  = (bias_opt != nullptr && out_n1 < N) ? bf16_to_f32(bias_opt[out_n1]) : 0.0f;

        if (grp < M) {
            if (out_n0 < N) y_out[(uint64_t)grp * (uint64_t)N + out_n0] = f32_to_bf16(s_red[grp][local_n0] + d0 + bias0);
            if (out_n1 < N) y_out[(uint64_t)grp * (uint64_t)N + out_n1] = f32_to_bf16(s_red[grp][local_n0 + 1] + d1 + bias1);
        }
        if (grp + 8 < M) {
            if (out_n0 < N) y_out[(uint64_t)(grp + 8) * (uint64_t)N + out_n0] = f32_to_bf16(s_red[grp + 8][local_n0] + d2 + bias0);
            if (out_n1 < N) y_out[(uint64_t)(grp + 8) * (uint64_t)N + out_n1] = f32_to_bf16(s_red[grp + 8][local_n0 + 1] + d3 + bias1);
        }
    }
}
"""


def main():
    dev = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty(1, device=dev)
    cubin, libcuda = compile_nvrtc_binary(0, ZIPSERV_TC_CUDA_SOURCE, b"zipserv_tc.cu", use_fast_math=True)
    mod = ctypes.c_void_p()
    assert libcuda.cuModuleLoadData(ctypes.byref(mod), cubin) == 0
    fn_enc = ctypes.c_void_p()
    fn_col = ctypes.c_void_p()
    fn_mma = ctypes.c_void_p()
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn_enc), mod, b"zipserv_encode_tiles_kernel") == 0
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn_col), mod, b"zipserv_collect_outliers_kernel") == 0
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn_mma), mod, b"zipserv_mma_m16_kernel") == 0

    def compress_zipserv(w_bf16: torch.Tensor):
        N, K_orig = w_bf16.shape
        K = ((K_orig + 63) // 64) * 64
        w = w_bf16.to(device=dev, dtype=torch.bfloat16).contiguous()
        exp = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).reshape(-1)
        counts = torch.bincount(exp, minlength=256)
        top7 = torch.topk(counts, k=7).indices.cpu().tolist()
        exp_to_code = torch.full((256,), 7, dtype=torch.uint8, device=dev)
        for idx, e_val in enumerate(top7):
            exp_to_code[e_val] = idx
        top7_lo = top7[0] | (top7[1] << 8) | (top7[2] << 16) | (top7[3] << 24)
        top7_hi = top7[4] | (top7[5] << 8) | (top7[6] << 16)

        num_tiles = K // 64
        sm = torch.empty((num_tiles, N, 64), dtype=torch.uint8, device=dev)
        e3 = torch.empty((num_tiles, N, 6), dtype=torch.uint32, device=dev)
        out_cnt = torch.zeros((N,), dtype=torch.uint32, device=dev)
        stream = torch.cuda.current_stream(0).cuda_stream

        p_w, p_ec, p_sm, p_e3, p_oc = [ctypes.c_void_p(t.data_ptr()) for t in (w, exp_to_code, sm, e3, out_cnt)]
        c_N, c_K, c_Ko = ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(K_orig)
        args1 = (ctypes.c_void_p * 8)(*[ctypes.addressof(x) for x in (p_w, p_ec, p_sm, p_e3, p_oc, c_N, c_K, c_Ko)])
        assert libcuda.cuLaunchKernel(fn_enc, (N * num_tiles + 127) // 128, 1, 1, 128, 1, 1, 0, ctypes.c_void_p(stream), args1, None) == 0

        out_off = torch.zeros((N + 1,), dtype=torch.uint32, device=dev)
        out_off[1:] = torch.cumsum(out_cnt.to(torch.int64), dim=0).to(torch.uint32)
        tot_out = int(out_off[-1].item())
        outliers = torch.empty((max(1, tot_out),), dtype=torch.uint32, device=dev)
        p_oo, p_ol = ctypes.c_void_p(out_off.data_ptr()), ctypes.c_void_p(outliers.data_ptr())
        args2 = (ctypes.c_void_p * 6)(*[ctypes.addressof(x) for x in (p_w, p_ec, p_oo, p_ol, c_N, c_Ko)])
        assert libcuda.cuLaunchKernel(fn_col, (N + 127) // 128, 1, 1, 128, 1, 1, 0, ctypes.c_void_p(stream), args2, None) == 0

        comp_bytes = sm.nbytes + e3.nbytes + out_off.nbytes + outliers.nbytes
        raw_bytes = N * K_orig * 2
        return (sm, e3, out_off, outliers, N, K, top7_lo, top7_hi, comp_bytes, raw_bytes, tot_out)

    def run_zipserv(x, pack, out):
        sm, e3, out_off, outliers, N, K, top7_lo, top7_hi, *_ = pack
        M = x.shape[0]
        stream = torch.cuda.current_stream(0).cuda_stream
        p_x, p_sm, p_e3, p_oo, p_ol = [ctypes.c_void_p(t.data_ptr()) for t in (x, sm, e3, out_off, outliers)]
        p_b, p_y = ctypes.c_void_p(0), ctypes.c_void_p(out.data_ptr())
        c_M, c_N, c_K = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)
        c_lo, c_hi = ctypes.c_uint32(top7_lo), ctypes.c_uint32(top7_hi)
        args = (ctypes.c_void_p * 12)(*[ctypes.addressof(v) for v in (p_x, p_sm, p_e3, p_oo, p_ol, p_b, p_y, c_M, c_N, c_K, c_lo, c_hi)])
        assert libcuda.cuLaunchKernel(fn_mma, (N + 15) // 16, 1, 1, 128, 1, 1, 0, ctypes.c_void_p(stream), args, None) == 0
        return out

    # Cold-L2 benchmark across 4 x [12288, 2048] = 192 MiB > 72 MiB L2 cache!
    torch.manual_seed(0)
    ws = [(torch.randn(12288, 2048, device=dev) * 0.02).to(torch.bfloat16) for _ in range(4)]
    t0 = time.time()
    packs = [compress_zipserv(w) for w in ws]
    torch.cuda.synchronize()
    dt_enc = (time.time() - t0) * 1000 / 4
    _, _, _, _, _, _, _, _, cb, rb, tot_out = packs[0]
    print(f"ZipServ-3Bit Encode: {dt_enc:.2f} ms / 48 MiB | VRAM: {rb/1048576:.1f} -> {cb/1048576:.1f} MiB "
          f"({cb*8/(12288*2048):.2f} bpw, -{100*(1-cb/rb):.1f}%) | outliers: {100*tot_out/(12288*2048):.3f}%")

    for M in (1, 4, 8, 16):
        x = torch.randn(M, 2048, device=dev, dtype=torch.bfloat16)
        ys = [torch.empty(M, 12288, device=dev, dtype=torch.bfloat16) for _ in range(4)]
        y_ref = F.linear(x, ws[0])
        run_zipserv(x, packs[0], ys[0])
        rel = float(torch.linalg.norm(ys[0].float() - y_ref.float()) / torch.linalg.norm(y_ref.float()))

        t_cb = bench_cuda(lambda: [F.linear(x, w) for w in ws], warmup=20, iters=60) / 4
        t_zs = bench_cuda(lambda: [run_zipserv(x, p, y) for p, y in zip(packs, ys)], warmup=20, iters=60) / 4
        print(f"COLD-L2 GDN (12288,2048) M={M:2d}: cuBLAS={t_cb:.3f}ms ({48/t_cb:5.0f} GB/s) | "
              f"ZipServ-TC={t_zs:.3f}ms ({48/t_zs:5.0f} GB/s eff) | Speedup={t_cb/t_zs:.2f}x | rel_err={rel:.2e}")


if __name__ == "__main__":
    main()
