"""Fused NVRTC 4-Stream Hyper-Connection Kernels for `Qwen4Moe` & `Qwen4Exp` (`1 <= M <= 8` Decode).

Collapses the ~20 PyTorch elementwise/RMSNorm/GEMV/broadcast launches per `Qwen4*TextGatedResidual`
block (~1,600 kernel nodes across 81 blocks per decode step!) down into compact zero-allocation NVRTC
kernels with zero `[M, hc * D]` intermediate mix-weight tensors in VRAM.
"""

from __future__ import annotations

import ctypes
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from runtime.phase_c_kernels import MAX_FUSED_DECODE_TOKENS

QWEN4_HC_CUDA_SOURCE = r"""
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

__device__ __forceinline__ unsigned int pack2_bf16(float f0, float f1) {
    unsigned int b0 = (unsigned int)f32_to_bf16(f0);
    unsigned int b1 = (unsigned int)f32_to_bf16(f1);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    float s = 0.0f;
    s = fmaf(bf16_to_f32((bf16_t)(a.x & 0xFFFFU)), bf16_to_f32((bf16_t)(b.x & 0xFFFFU)), s);
    s = fmaf(bf16_to_f32((bf16_t)(a.x >> 16)),     bf16_to_f32((bf16_t)(b.x >> 16)),     s);
    s = fmaf(bf16_to_f32((bf16_t)(a.y & 0xFFFFU)), bf16_to_f32((bf16_t)(b.y & 0xFFFFU)), s);
    s = fmaf(bf16_to_f32((bf16_t)(a.y >> 16)),     bf16_to_f32((bf16_t)(b.y >> 16)),     s);
    s = fmaf(bf16_to_f32((bf16_t)(a.z & 0xFFFFU)), bf16_to_f32((bf16_t)(b.z & 0xFFFFU)), s);
    s = fmaf(bf16_to_f32((bf16_t)(a.z >> 16)),     bf16_to_f32((bf16_t)(b.z >> 16)),     s);
    s = fmaf(bf16_to_f32((bf16_t)(a.w & 0xFFFFU)), bf16_to_f32((bf16_t)(b.w & 0xFFFFU)), s);
    s = fmaf(bf16_to_f32((bf16_t)(a.w >> 16)),     bf16_to_f32((bf16_t)(b.w >> 16)),     s);
    return s;
}

#define MAX_M 8

// 1. Per-stream grouped RMSNorm (`(1.0f + w)` unit-offset): Grid (hc, M), Block 256
extern "C" __global__ void qwen4_hc_group_rmsnorm_kernel(
    const bf16_t* __restrict__ x_in,      // [M, hc * D] (D % 8 == 0)
    const bf16_t* __restrict__ norm_w,    // [hc * D]
    bf16_t* __restrict__ xn_out,          // [M, hc * D]
    int hc,
    int D,
    float eps
) {
    __shared__ float s_wsum[8];
    __shared__ float s_inv_rms;

    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int HD = hc * D;
    const int n_vec8 = D >> 3;
    const uint4* x_u4 = (const uint4*)(x_in + (size_t)m * (size_t)HD + (size_t)s * (size_t)D);
    const uint4* w_u4 = (const uint4*)(norm_w + (size_t)s * (size_t)D);
    uint4* dst_u4 = (uint4*)(xn_out + (size_t)m * (size_t)HD + (size_t)s * (size_t)D);

    float sum_sq = 0.0f;
    for (int v = tid; v < n_vec8; v += 256) {
        uint4 xv = __ldg(&x_u4[v]);
        float f0 = bf16_to_f32((bf16_t)(xv.x & 0xFFFFU));
        float f1 = bf16_to_f32((bf16_t)(xv.x >> 16));
        float f2 = bf16_to_f32((bf16_t)(xv.y & 0xFFFFU));
        float f3 = bf16_to_f32((bf16_t)(xv.y >> 16));
        float f4 = bf16_to_f32((bf16_t)(xv.z & 0xFFFFU));
        float f5 = bf16_to_f32((bf16_t)(xv.z >> 16));
        float f6 = bf16_to_f32((bf16_t)(xv.w & 0xFFFFU));
        float f7 = bf16_to_f32((bf16_t)(xv.w >> 16));
        sum_sq += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
    }

    sum_sq = warp_sum(sum_sq);
    if (lane == 0) s_wsum[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                  + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
        s_inv_rms = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();

    const float inv = s_inv_rms;
    for (int v = tid; v < n_vec8; v += 256) {
        uint4 xv = __ldg(&x_u4[v]);
        uint4 wv = __ldg(&w_u4[v]);
        uint4 ov;
        ov.x = pack2_bf16(
            bf16_to_f32((bf16_t)(xv.x & 0xFFFFU)) * inv * (1.0f + bf16_to_f32((bf16_t)(wv.x & 0xFFFFU))),
            bf16_to_f32((bf16_t)(xv.x >> 16))     * inv * (1.0f + bf16_to_f32((bf16_t)(wv.x >> 16)))
        );
        ov.y = pack2_bf16(
            bf16_to_f32((bf16_t)(xv.y & 0xFFFFU)) * inv * (1.0f + bf16_to_f32((bf16_t)(wv.y & 0xFFFFU))),
            bf16_to_f32((bf16_t)(xv.y >> 16))     * inv * (1.0f + bf16_to_f32((bf16_t)(wv.y >> 16)))
        );
        ov.z = pack2_bf16(
            bf16_to_f32((bf16_t)(xv.z & 0xFFFFU)) * inv * (1.0f + bf16_to_f32((bf16_t)(wv.z & 0xFFFFU))),
            bf16_to_f32((bf16_t)(xv.z >> 16))     * inv * (1.0f + bf16_to_f32((bf16_t)(wv.z >> 16)))
        );
        ov.w = pack2_bf16(
            bf16_to_f32((bf16_t)(xv.w & 0xFFFFU)) * inv * (1.0f + bf16_to_f32((bf16_t)(wv.w & 0xFFFFU))),
            bf16_to_f32((bf16_t)(xv.w >> 16))     * inv * (1.0f + bf16_to_f32((bf16_t)(wv.w >> 16)))
        );
        dst_u4[v] = ov;
    }
}

// 2. Fused `down` GEMV + `/ hc` + SiLU AND `inj` GEMV + `/ hc` + `2 * sigmoid`:
//    Grid ((R + (has_inj ? hc : 0) + 7) // 8, 1), Block 256
extern "C" __global__ void qwen4_hc_down_inj_kernel(
    const bf16_t* __restrict__ xn_in,     // [M, HD]
    const bf16_t* __restrict__ down_w,    // [R, HD]
    const bf16_t* __restrict__ inj_w,     // [hc, HD] or nullptr
    bf16_t* __restrict__ mw_low_out,      // [M, R]
    bf16_t* __restrict__ inj_out,         // [M, hc] or nullptr
    int M,
    int HD,
    int R,
    int hc,
    int has_inj
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const int tot_rows = R + (has_inj ? hc : 0);
    if (row >= tot_rows) return;

    const int is_inj = (row >= R);
    const bf16_t* rw = is_inj
        ? (inj_w + (size_t)(row - R) * (size_t)HD)
        : (down_w + (size_t)row * (size_t)HD);
    const uint4* rw_u4 = (const uint4*)rw;
    const uint4* xn_u4 = (const uint4*)xn_in;
    const int n_vec8 = HD >> 3;
    const float inv_hc = 1.0f / (float)hc;

    if (M == 1) {
        float acc = 0.0f;
        for (int v = lane; v < n_vec8; v += 32) {
            acc += dot8_bf16_u4(__ldg(&rw_u4[v]), __ldg(&xn_u4[v]));
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            if (is_inj) {
                float val = 2.0f * sigmoid_f(bf16_to_f32(f32_to_bf16(s)) * inv_hc);
                inj_out[row - R] = f32_to_bf16(val);
            } else {
                float val = silu_f(bf16_to_f32(f32_to_bf16(s)) * inv_hc);
                mw_low_out[row] = f32_to_bf16(val);
            }
        }
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int v = lane; v < n_vec8; v += 32) {
        uint4 wv = __ldg(&rw_u4[v]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] += dot8_bf16_u4(wv, __ldg(&xn_u4[(size_t)m * (size_t)n_vec8 + v]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                if (is_inj) {
                    float val = 2.0f * sigmoid_f(bf16_to_f32(f32_to_bf16(s)) * inv_hc);
                    inj_out[m * hc + (row - R)] = f32_to_bf16(val);
                } else {
                    float val = silu_f(bf16_to_f32(f32_to_bf16(s)) * inv_hc);
                    mw_low_out[m * R + row] = f32_to_bf16(val);
                }
            }
        }
    }
}

// 3. Fused `up` GEMV + `sigmoid` + stream multiply & mean across all `hc` streams:
//    Grid ((D + 7) // 8, 1), Block 256 (each warp computes feature `d` across all `hc` streams -> 0 intermediate VRAM!)
extern "C" __global__ void qwen4_hc_up_mix_kernel(
    const bf16_t* __restrict__ mw_low,    // [M, R] (R % 8 == 0)
    const bf16_t* __restrict__ xn_in,     // [M, hc * D]
    const bf16_t* __restrict__ up_w,      // [hc * D, R]
    bf16_t* __restrict__ mixed_out,       // [M, D]
    int M,
    int D,
    int R,
    int hc
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;
    if (d >= D) return;

    const int n_vec8 = R >> 3;
    const uint4* mw_u4 = (const uint4*)mw_low;
    const int HD = hc * D;
    const float inv_hc = 1.0f / (float)hc;

    if (M == 1) {
        float mix_sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const uint4* uw_u4 = (const uint4*)(up_w + (size_t)(s * D + d) * (size_t)R);
            float u_acc = 0.0f;
            for (int v = lane; v < n_vec8; v += 32) {
                u_acc += dot8_bf16_u4(__ldg(&uw_u4[v]), __ldg(&mw_u4[v]));
            }
            float u_sum = warp_sum(u_acc);
            if (lane == 0) {
                float gate = bf16_to_f32(f32_to_bf16(sigmoid_f(bf16_to_f32(f32_to_bf16(u_sum)))));
                float xn_val = bf16_to_f32(__ldg(&xn_in[s * D + d]));
                mix_sum += bf16_to_f32(f32_to_bf16(gate * xn_val));
            }
        }
        if (lane == 0) {
            mixed_out[d] = f32_to_bf16(mix_sum * inv_hc);
        }
        return;
    }

    float mix_sum[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) mix_sum[m] = 0.0f;

    for (int s = 0; s < hc; ++s) {
        const uint4* uw_u4 = (const uint4*)(up_w + (size_t)(s * D + d) * (size_t)R);
        float u_acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) u_acc[m] = 0.0f;

        for (int v = lane; v < n_vec8; v += 32) {
            uint4 wv = __ldg(&uw_u4[v]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    u_acc[m] += dot8_bf16_u4(wv, __ldg(&mw_u4[(size_t)m * (size_t)n_vec8 + v]));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float u_sum = warp_sum(u_acc[m]);
                if (lane == 0) {
                    float gate = bf16_to_f32(f32_to_bf16(sigmoid_f(bf16_to_f32(f32_to_bf16(u_sum)))));
                    float xn_val = bf16_to_f32(__ldg(&xn_in[(size_t)m * (size_t)HD + s * D + d]));
                    mix_sum[m] += bf16_to_f32(f32_to_bf16(gate * xn_val));
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                mixed_out[(size_t)m * (size_t)D + d] = f32_to_bf16(mix_sum[m] * inv_hc);
            }
        }
    }
}

// 4. Fused post-block residual inject: `out[m, s*D + d] = hyper_in[m, s*D + d] + block_out[m, d] * inj_w[m, s]`
//    Grid (((D / 8) + 127) // 128, M), Block 128
extern "C" __global__ void qwen4_hc_residual_inject_kernel(
    const bf16_t* __restrict__ hyper_in,  // [M, hc * D]
    const bf16_t* __restrict__ block_out, // [M, D]
    const bf16_t* __restrict__ inj_w,     // [M, hc]
    bf16_t* __restrict__ hyper_out,       // [M, hc * D]
    int D,
    int hc
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_vec8 = D >> 3;
    if (v >= n_vec8) return;
    const int m = blockIdx.y;
    const int HD = hc * D;

    const uint4* bo_u4 = (const uint4*)(block_out + (size_t)m * (size_t)D);
    uint4 bv = __ldg(&bo_u4[v]);
    float b0 = bf16_to_f32((bf16_t)(bv.x & 0xFFFFU));
    float b1 = bf16_to_f32((bf16_t)(bv.x >> 16));
    float b2 = bf16_to_f32((bf16_t)(bv.y & 0xFFFFU));
    float b3 = bf16_to_f32((bf16_t)(bv.y >> 16));
    float b4 = bf16_to_f32((bf16_t)(bv.z & 0xFFFFU));
    float b5 = bf16_to_f32((bf16_t)(bv.z >> 16));
    float b6 = bf16_to_f32((bf16_t)(bv.w & 0xFFFFU));
    float b7 = bf16_to_f32((bf16_t)(bv.w >> 16));

    for (int s = 0; s < hc; ++s) {
        float iw = bf16_to_f32(__ldg(&inj_w[m * hc + s]));
        const uint4* hi_u4 = (const uint4*)(hyper_in + (size_t)m * (size_t)HD + (size_t)s * (size_t)D);
        uint4* ho_u4 = (uint4*)(hyper_out + (size_t)m * (size_t)HD + (size_t)s * (size_t)D);
        uint4 hv = __ldg(&hi_u4[v]);
        uint4 ov;
        ov.x = pack2_bf16(bf16_to_f32((bf16_t)(hv.x & 0xFFFFU)) + b0 * iw, bf16_to_f32((bf16_t)(hv.x >> 16)) + b1 * iw);
        ov.y = pack2_bf16(bf16_to_f32((bf16_t)(hv.y & 0xFFFFU)) + b2 * iw, bf16_to_f32((bf16_t)(hv.y >> 16)) + b3 * iw);
        ov.z = pack2_bf16(bf16_to_f32((bf16_t)(hv.z & 0xFFFFU)) + b4 * iw, bf16_to_f32((bf16_t)(hv.z >> 16)) + b5 * iw);
        ov.w = pack2_bf16(bf16_to_f32((bf16_t)(hv.w & 0xFFFFU)) + b6 * iw, bf16_to_f32((bf16_t)(hv.w >> 16)) + b7 * iw);
        ho_u4[v] = ov;
    }
}
"""

_HC_KERNELS_BY_DEVICE: Dict[int, Dict[str, Any]] = {}


def get_or_compile_qwen4_hc_kernels(device: torch.device) -> Dict[str, Any]:
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx in _HC_KERNELS_BY_DEVICE:
        return _HC_KERNELS_BY_DEVICE[dev_idx]

    from torch.cuda._utils import _cuda_load_module, _get_gpu_rtc_library, _get_gpu_runtime_library

    with torch.cuda.device(dev_idx):
        libnvrtc = _get_gpu_rtc_library()
        libcuda = _get_gpu_runtime_library()
        props = torch.cuda.get_device_properties(dev_idx)
        arch = f"--gpu-architecture=sm_{props.major}{props.minor}".encode("utf-8")
        opts = [arch, b"--use_fast_math", b"-default-device"]
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)

        src = QWEN4_HC_CUDA_SOURCE.encode("utf-8")
        prog = ctypes.c_void_p()
        libnvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"qwen4_hc.cu", 0, None, None)
        res = libnvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
        if res != 0:
            log_sz = ctypes.c_size_t()
            libnvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            libnvrtc.nvrtcGetProgramLog(prog, log_buf)
            libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"Qwen4 HC NVRTC failed:\n{log_buf.value.decode('utf-8', errors='replace')}")

        cubin_sz = ctypes.c_size_t()
        libnvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
        cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
        libnvrtc.nvrtcGetCUBIN(prog, cubin_buf)
        libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        names = [
            "qwen4_hc_group_rmsnorm_kernel",
            "qwen4_hc_down_inj_kernel",
            "qwen4_hc_up_mix_kernel",
            "qwen4_hc_residual_inject_kernel",
        ]
        kd = _cuda_load_module(cubin_buf.raw, names)
        kd["libcuda"] = libcuda
        # Static per-device 264 KB scratch buffers (100% CUDA-Graph-safe)
        kd["xn_buf"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 16384), dtype=torch.bfloat16, device=f"cuda:{dev_idx}")
        kd["mw_low_buf"] = torch.empty((MAX_FUSED_DECODE_TOKENS, 512), dtype=torch.bfloat16, device=f"cuda:{dev_idx}")

    _HC_KERNELS_BY_DEVICE[dev_idx] = kd
    return kd


class _FastQwen4HCLauncher:
    """Zero-allocation `ctypes` launcher bound to a `Qwen4*TextGatedResidual` module."""

    def __init__(self, mod: nn.Module) -> None:
        self.hc = int(mod.hc_count)
        self.D = int(mod.hidden_size)
        self.HD = self.hc * self.D
        self.R = int(mod.input_mix_weight_down.out_features)
        self.eps = float(mod.hc_norm.eps)
        self.has_inj = 1 if getattr(mod, "block_inject_weight", None) is not None else 0

        dev = mod.hc_norm.weight.device
        kd = get_or_compile_qwen4_hc_kernels(dev)
        self._libcuda = kd["libcuda"]
        self._fn_norm = kd["qwen4_hc_group_rmsnorm_kernel"].func
        self._fn_dn = kd["qwen4_hc_down_inj_kernel"].func
        self._fn_up = kd["qwen4_hc_up_mix_kernel"].func

        norm_w = mod.hc_norm.weight
        down_w = mod.input_mix_weight_down.weight
        up_w = mod.input_mix_weight_up.weight
        inj_w_ptr = mod.block_inject_weight.weight.data_ptr() if self.has_inj else 0

        self._x_ptr = ctypes.c_void_p(0)
        self._mixed_ptr = ctypes.c_void_p(0)
        self._inj_out_ptr = ctypes.c_void_p(0)
        self._M = ctypes.c_int(1)
        refs: List[Any] = []

        def _pack(spec: List[Any]) -> Any:
            arr = (ctypes.c_void_p * len(spec))()
            for i, item in enumerate(spec):
                if isinstance(item, torch.Tensor):
                    p = ctypes.c_void_p(item.data_ptr())
                    refs.append(p)
                    arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
                elif isinstance(item, (ctypes.c_void_p, ctypes.c_int, ctypes.c_float)):
                    refs.append(item)
                    arr[i] = ctypes.cast(ctypes.byref(item), ctypes.c_void_p)
                elif isinstance(item, int):
                    ci = ctypes.c_int(item)
                    refs.append(ci)
                    arr[i] = ctypes.cast(ctypes.byref(ci), ctypes.c_void_p)
                elif isinstance(item, float):
                    cf = ctypes.c_float(item)
                    refs.append(cf)
                    arr[i] = ctypes.cast(ctypes.byref(cf), ctypes.c_void_p)
            return arr

        self._args_norm = _pack([self._x_ptr, norm_w, kd["xn_buf"], self.hc, self.D, self.eps])
        self._args_dn = _pack([
            kd["xn_buf"], down_w, ctypes.c_void_p(inj_w_ptr), kd["mw_low_buf"], self._inj_out_ptr,
            self._M, self.HD, self.R, self.hc, self.has_inj,
        ])
        self._args_up = _pack([kd["mw_low_buf"], kd["xn_buf"], up_w, self._mixed_ptr, self._M, self.D, self.R, self.hc])
        self._refs = refs
        self._grid_dn = (self.R + (self.hc if self.has_inj else 0) + 7) // 8
        self._grid_up = (self.D + 7) // 8

    def launch(self, hyper_input: torch.Tensor) -> Any:
        orig_shape = hyper_input.shape[:-1]
        x_bf = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
        M = int(x_bf.numel() // self.HD)
        dev = x_bf.device
        mixed_out = torch.empty((*orig_shape, self.D), dtype=torch.bfloat16, device=dev)
        inj_out = torch.empty((*orig_shape, self.hc), dtype=torch.bfloat16, device=dev) if self.has_inj else None

        self._x_ptr.value = x_bf.data_ptr()
        self._mixed_ptr.value = mixed_out.data_ptr()
        self._inj_out_ptr.value = inj_out.data_ptr() if inj_out is not None else 0
        self._M.value = M

        sh = torch.cuda.current_stream(dev)._as_parameter_
        r0 = self._libcuda.cuLaunchKernel(self._fn_norm, self.hc, M, 1, 256, 1, 1, 0, sh, self._args_norm, None)
        r1 = self._libcuda.cuLaunchKernel(self._fn_dn, self._grid_dn, 1, 1, 256, 1, 1, 0, sh, self._args_dn, None)
        r2 = self._libcuda.cuLaunchKernel(self._fn_up, self._grid_up, 1, 1, 256, 1, 1, 0, sh, self._args_up, None)
        if (r0 | r1 | r2) != 0:
            raise RuntimeError(f"Qwen4 HC kernel launch failed: r=({r0},{r1},{r2})")
        if not self.has_inj:
            return mixed_out
        return mixed_out, hyper_input, inj_out


def qwen4_hc_residual_inject_cuda(
    hyper_in: torch.Tensor,
    block_out: torch.Tensor,
    inj_w: torch.Tensor,
) -> torch.Tensor:
    """Fuses `hyper_in + (block_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)` into 1 NVRTC kernel."""
    D = int(block_out.shape[-1])
    hc = int(inj_w.shape[-1])
    HD = hc * D
    M = int(block_out.numel() // D)
    if (
        not hyper_in.is_cuda
        or hyper_in.dtype != torch.bfloat16
        or (D & 7) != 0
        or M <= 0
        or M > MAX_FUSED_DECODE_TOKENS
    ):
        return hyper_in + (block_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

    hi = hyper_in if hyper_in.is_contiguous() else hyper_in.contiguous()
    bo = block_out if (block_out.dtype == torch.bfloat16 and block_out.is_contiguous()) else block_out.to(torch.bfloat16).contiguous()
    iw = inj_w if (inj_w.dtype == torch.bfloat16 and inj_w.is_contiguous()) else inj_w.to(torch.bfloat16).contiguous()
    out = torch.empty_like(hi)

    kd = get_or_compile_qwen4_hc_kernels(hi.device)
    libcuda = kd["libcuda"]
    sh = torch.cuda.current_stream(hi.device)._as_parameter_

    p_hi = ctypes.c_void_p(hi.data_ptr())
    p_bo = ctypes.c_void_p(bo.data_ptr())
    p_iw = ctypes.c_void_p(iw.data_ptr())
    p_out = ctypes.c_void_p(out.data_ptr())
    c_D = ctypes.c_int(D)
    c_hc = ctypes.c_int(hc)
    args = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_hi), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_bo), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_iw), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_hc), ctypes.c_void_p),
    )
    grid_x = ((D >> 3) + 127) // 128
    res = libcuda.cuLaunchKernel(kd["qwen4_hc_residual_inject_kernel"].func, grid_x, M, 1, 128, 1, 1, 0, sh, args, None)
    if res != 0:
        raise RuntimeError(f"qwen4_hc_residual_inject_kernel failed with CUDA error {res}")
    return out


def install_qwen4_fast_hyper_connections(root_module: nn.Module) -> int:
    """Patches all `Qwen4ExpTextGatedResidual` / `Qwen4MoeTextGatedResidual` modules in `root_module`."""
    patched = 0

    def _make_fast_forward(orig_fn: Any):
        def _fast_hc_forward(self_hc: nn.Module, hyper_input: torch.Tensor):
            D = int(self_hc.hidden_size)
            hc = int(self_hc.hc_count)
            HD = hc * D
            R = int(self_hc.input_mix_weight_down.out_features)
            M = int(hyper_input.numel() // HD) if hyper_input.shape[-1] == HD else 0
            if (
                hyper_input.is_cuda
                and hyper_input.dtype == torch.bfloat16
                and 1 <= M <= MAX_FUSED_DECODE_TOKENS
                and (D & 7) == 0
                and (R & 7) == 0
                and HD <= 16384
                and R <= 512
                and isinstance(self_hc.input_mix_weight_down, nn.Linear)
                and isinstance(self_hc.input_mix_weight_up, nn.Linear)
            ):
                launcher = getattr(self_hc, "_tmmu_hc_launcher", None)
                if launcher is None:
                    launcher = _FastQwen4HCLauncher(self_hc)
                    self_hc._tmmu_hc_launcher = launcher
                return launcher.launch(hyper_input)
            return orig_fn(hyper_input)

        return _fast_hc_forward

    for mod in root_module.modules():
        if mod.__class__.__name__ in ("Qwen4ExpTextGatedResidual", "Qwen4MoeTextGatedResidual"):
            if not getattr(mod, "_tmmu_hc_patched", False):
                orig_fn = mod.forward
                mod.forward = _make_fast_forward(orig_fn).__get__(mod, mod.__class__)
                mod._tmmu_hc_patched = True
                patched += 1
    return patched
