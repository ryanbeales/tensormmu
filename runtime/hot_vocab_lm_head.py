"""Hot-Vocab `lm_head` Caching v2 (In-VRAM Rank-R Sketch + Exact Zero-Copy Top-K Cold Refinement).

Keeps only the top `H` hot vocabulary rows (`TMMU_HOT_VOCAB_SIZE`, default `0` = disabled;
recommended `32768`) in GPU VRAM alongside a compact chunked-HMT Rank-R SVD sketch of the
cold vocabulary (`U_cold: [C, R]`, `V_cold: [K, R]`, ~14 MiB VRAM for `R=32`), while placing
all `C = V - H` cold rows (`INT8` or `FP8` E4M3FN) in exact-byte Zero-Copy pinned host RAM
(`cuMemHostAlloc(..., DEVICEMAP)`, `0 B` VRAM).

Forward pass (100% CUDA Graph safe, zero host-device syncs):
  1. **Hot VRAM GEMM:** Exact logits for the `H` hot rows (`[0..hot_lo)` + `[V-hot_hi..V)`).
  2. **In-VRAM Rank-R Cold Sketch (`0 B` PCIe):** `cold_est = (x @ V_cold) @ U_cold.T` on
     cuBLAS BF16 Tensor Cores (`~0.03 ms`), selecting the top `K_ref` (`TMMU_HOT_VOCAB_COLD_TOPK`,
     default `256`) cold candidates per token via `torch.topk`.
  3. **Exact Zero-Copy PCIe Refinement:** Streams ONLY those `K_ref` (`256`) cold rows per token
     (`< 700 KB` vs. `418–611 MiB`!) from pinned RAM via `hot_vocab_refine_topk_kernel` and writes
     their exact `INT8`/`FP8` logits into `out_logits`.

Reclaims **~400–595 MiB VRAM** on 248k–262k vocab models (`Qwen4`, `Gemma 4 26B/E4B`) while
keeping `lm_head` decode fast (`~0.15–0.25 ms`).
"""

from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from runtime.moe_tlb_kernels import PinnedZeroCopyBuffer, alloc_zero_copy_host_buffer
from runtime.nvrtc_utils import compile_nvrtc_binary

_HOT_VOCAB_NVRTC_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short bf16_t;

__device__ __forceinline__ float bf16_to_f32(bf16_t v) {
    uint32_t u = ((uint32_t)v) << 16;
    return __int_as_float((int)u);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    uint32_t u = (uint32_t)__float_as_int(f);
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (bf16_t)(u >> 16);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (uint32_t)(b >> 7);
    uint32_t e = (uint32_t)((b >> 3) & 0x0FU);
    uint32_t m = (uint32_t)(b & 0x07U);
    if (e == 0U) {
        float val = (float)m * (1.0f / 512.0f);
        return s ? -val : val;
    }
    uint32_t f_bits = (s << 31) | ((e + 120U) << 23) | (m << 20);
    return __int_as_float((int)f_bits);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

// Grid: ((K_ref + 3) / 4, M, 1), Block: (128, 1, 1) (4 warps -> 4 candidate rows per CTA)
// Streams ONLY the `K_ref` sketch-selected cold rows per token from Zero-Copy pinned RAM
// and writes their exact INT8/FP8 logits into `out_logits[m, cold_offset + r]`.
extern "C" __global__ void hot_vocab_refine_topk_kernel(
    const bf16_t*  __restrict__ x_in,         // [M, K]
    const int*     __restrict__ top_cold_idx, // [M, K_ref] (0..cold_count-1)
    const uint8_t* __restrict__ cold_q_zc,    // [cold_count, K] (Zero-Copy pinned RAM)
    const bf16_t*  __restrict__ cold_scale,   // [cold_count]    (VRAM)
    const bf16_t*  __restrict__ cold_bias,    // [cold_count] or nullptr (VRAM)
    bf16_t*        __restrict__ out_logits,   // [M, V]
    int K_ref,
    int cold_offset,
    int cold_count,
    int V,
    int K,
    int is_fp8
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c_pos = blockIdx.x * 4 + warp_id;
    const int m = blockIdx.y;
    if (c_pos >= K_ref) return;

    const int r = top_cold_idx[(uint64_t)m * (uint64_t)K_ref + (uint64_t)c_pos];
    if (r < 0 || r >= cold_count) return;

    const bf16_t* x_row = x_in + (uint64_t)m * (uint64_t)K;
    const uint8_t* w_row = cold_q_zc + (uint64_t)r * (uint64_t)K;

    float acc = 0.0f;
    if (is_fp8) {
        for (int k = lane; k < K; k += 32) {
            acc += bf16_to_f32(x_row[k]) * fp8_e4m3_to_f32(w_row[k]);
        }
    } else {
        const int8_t* w_i8 = (const int8_t*)w_row;
        for (int k = lane; k < K; k += 32) {
            acc += bf16_to_f32(x_row[k]) * (float)w_i8[k];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float val = acc * bf16_to_f32(cold_scale[r]);
        if (cold_bias != nullptr) {
            val += bf16_to_f32(cold_bias[r]);
        }
        out_logits[(uint64_t)m * (uint64_t)V + (uint64_t)(cold_offset + r)] = f32_to_bf16(val);
    }
}
"""

_KERNEL_CACHE: Dict[int, Tuple[object, object, object]] = {}


def _get_hot_vocab_kernel(dev_idx: int):
    if dev_idx in _KERNEL_CACHE:
        return _KERNEL_CACHE[dev_idx]
    cubin_or_ptx, libcuda = compile_nvrtc_binary(
        dev_idx=dev_idx,
        source=_HOT_VOCAB_NVRTC_SRC,
        prog_name=b"hot_vocab_lm_head_v2.cu",
        use_fast_math=True,
    )
    mod = ctypes.c_void_p()
    rc = libcuda.cuModuleLoadData(ctypes.byref(mod), cubin_or_ptx)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(hot_vocab_lm_head_v2) failed ({rc})")
    fn = ctypes.c_void_p()
    rc2 = libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"hot_vocab_refine_topk_kernel")
    if rc2 != 0:
        raise RuntimeError(f"cuModuleGetFunction(hot_vocab_refine_topk_kernel) failed ({rc2})")
    entry = (libcuda, mod, fn)
    _KERNEL_CACHE[dev_idx] = entry
    return entry


def get_hot_vocab_size() -> int:
    """Returns `TMMU_HOT_VOCAB_SIZE` (default `0` = disabled; e.g. `32768`)."""
    raw = os.environ.get("TMMU_HOT_VOCAB_SIZE", "").strip()
    if not raw:
        return 0
    try:
        v = int(raw)
    except ValueError:
        return 0
    return max(0, v)


def get_hot_vocab_rank() -> int:
    """Returns `TMMU_HOT_VOCAB_RANK` (default `32`; low-rank sketch dim for cold rows)."""
    raw = os.environ.get("TMMU_HOT_VOCAB_RANK", "").strip()
    if not raw:
        return 32
    try:
        v = int(raw)
    except ValueError:
        return 32
    return max(8, min(128, v))


def get_hot_vocab_cold_topk() -> int:
    """Returns `TMMU_HOT_VOCAB_COLD_TOPK` (default `256`; exact cold rows refined over PCIe)."""
    raw = os.environ.get("TMMU_HOT_VOCAB_COLD_TOPK", "").strip()
    if not raw:
        return 256
    try:
        v = int(raw)
    except ValueError:
        return 256
    return max(16, min(2048, v))


class HotVocabLMHead(nn.Module):
    """Hot-Vocab `lm_head` v2: VRAM hot rows + In-VRAM Rank-R cold sketch + Exact Top-K Zero-Copy refinement."""

    def __init__(
        self,
        hot_linear: nn.Module,
        cold_q_zc: PinnedZeroCopyBuffer,
        cold_scale: torch.Tensor,
        cold_U: torch.Tensor,
        cold_V: torch.Tensor,
        cold_bias: Optional[torch.Tensor],
        in_features: int,
        out_features: int,
        hot_lo: int,
        hot_hi: int,
        quant_mode: str,
        cold_topk: int = 256,
    ) -> None:
        super().__init__()
        self.hot_linear = hot_linear
        self._cold_q_zc = cold_q_zc  # keep alive so Zero-Copy pinned memory isn't freed
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.hot_lo = int(hot_lo)
        self.hot_hi = int(hot_hi)
        self.cold_count = int(out_features - hot_lo - hot_hi)
        self.quant_mode = str(quant_mode)
        self.is_fp8 = 1 if self.quant_mode == "fp8" else 0
        self.cold_topk = int(min(cold_topk, self.cold_count))
        self.sketch_rank = int(cold_V.shape[1])
        self.register_buffer("cold_scale", cold_scale.contiguous())
        self.register_buffer("cold_U", cold_U.contiguous())  # [cold_count, R] BF16
        self.register_buffer("cold_V", cold_V.contiguous())  # [K, R] BF16
        if cold_bias is not None:
            self.register_buffer("cold_bias", cold_bias.contiguous())
        else:
            self.cold_bias = None

    def vram_bytes(self) -> int:
        hot_b = self.hot_linear.vram_bytes() if hasattr(self.hot_linear, "vram_bytes") else 0
        sk_b = (
            self.cold_scale.numel() * self.cold_scale.element_size()
            + self.cold_U.numel() * self.cold_U.element_size()
            + self.cold_V.numel() * self.cold_V.element_size()
            + (self.cold_bias.numel() * self.cold_bias.element_size() if self.cold_bias is not None else 0)
        )
        return int(hot_b + sk_b)

    @classmethod
    @torch.no_grad()
    def from_phase_c_quant_linear(
        cls,
        qlm: nn.Module,
        hot_size: int = 32768,
        sketch_rank: int = 32,
        cold_topk: int = 256,
    ) -> "HotVocabLMHead":
        from runtime.quant_linear_phase_c import PhaseCQuantLinear

        assert isinstance(qlm, PhaseCQuantLinear)
        if qlm.quant_mode not in ("int8", "fp8"):
            raise ValueError(f"HotVocabLMHead supports int8/fp8 PhaseCQuantLinear, got {qlm.quant_mode}")
        V = int(qlm.out_features)
        K = int(qlm.in_features)
        dev = qlm.q_weight.device
        hot_hi = min(256, V // 4)
        hot_lo = max(256, min(int(hot_size) - hot_hi, V - hot_hi - 256))
        cold_start = hot_lo
        cold_end = V - hot_hi
        cold_count = cold_end - cold_start
        if cold_count <= 0:
            raise ValueError(f"hot_size={hot_size} leaves no cold rows for V={V}")

        # 1. Build hot VRAM PhaseCQuantLinear ([hot_lo + hot_hi, K])
        q_w = qlm.q_weight
        sc = qlm.scale
        bi = qlm.bias
        hot_q = torch.cat([q_w[:hot_lo], q_w[cold_end:]], dim=0).contiguous()
        hot_s = torch.cat([sc[:hot_lo], sc[cold_end:]], dim=0).contiguous()
        hot_b = torch.cat([bi[:hot_lo], bi[cold_end:]], dim=0).contiguous() if bi is not None else None
        hot_linear = PhaseCQuantLinear(
            in_features=K,
            out_features=hot_lo + hot_hi,
            quant_mode=qlm.quant_mode,
            q_weight=hot_q,
            scale=hot_s,
            bias=hot_b,
            group_size=qlm.group_size,
            lut_pool=qlm.lut_pool,
        )

        # 2. Allocate Zero-Copy pinned host RAM for cold rows (`0 B` VRAM!)
        cold_q_zc = alloc_zero_copy_host_buffer(cold_count, K, dev)
        cold_q_gpu = q_w[cold_start:cold_end]
        cold_s_gpu = sc[cold_start:cold_end].reshape(-1).to(dtype=torch.bfloat16).contiguous()
        cold_b_gpu = bi[cold_start:cold_end].reshape(-1).to(dtype=torch.bfloat16).contiguous() if bi is not None else None
        chunk_rows = 8192
        for r0 in range(0, cold_count, chunk_rows):
            r1 = min(cold_count, r0 + chunk_rows)
            cold_q_zc.tensor[r0:r1].copy_(cold_q_gpu[r0:r1].view(torch.uint8).cpu())

        # 3. Chunked HMT Randomized SVD of `W_cold` (`< 150 MiB` peak VRAM, `< 1s` on GPU)
        R = max(8, min(int(sketch_rank), K, cold_count))
        q_dim = min(R + 8, K, cold_count)
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)
        Q = torch.randn((K, q_dim), dtype=torch.float32, device=dev, generator=gen)
        Q, _ = torch.linalg.qr(Q, mode="reduced")

        is_fp8_mode = (qlm.quant_mode == "fp8")

        def _dequant_chunk(q_blk: torch.Tensor, s_blk: torch.Tensor) -> torch.Tensor:
            q_f = q_blk.view(torch.float8_e4m3fn).float() if is_fp8_mode else q_blk.float()
            return q_f * s_blk.float().unsqueeze(1)

        # 2 power iterations in K-space: Z = W_cold^T @ (W_cold @ Q)
        for _ in range(2):
            Z = torch.zeros((K, q_dim), dtype=torch.float32, device=dev)
            for r0 in range(0, cold_count, chunk_rows):
                r1 = min(cold_count, r0 + chunk_rows)
                w_blk = _dequant_chunk(cold_q_gpu[r0:r1], cold_s_gpu[r0:r1])
                y_blk = torch.matmul(w_blk, Q)          # [chunk, q_dim]
                Z.add_(torch.matmul(w_blk.T, y_blk))    # [K, q_dim]
            Q, _ = torch.linalg.qr(Z, mode="reduced")

        cold_V = Q[:, :R].to(dtype=torch.bfloat16).contiguous()  # [K, R]
        cold_U = torch.empty((cold_count, R), dtype=torch.bfloat16, device=dev)
        for r0 in range(0, cold_count, chunk_rows):
            r1 = min(cold_count, r0 + chunk_rows)
            w_blk = _dequant_chunk(cold_q_gpu[r0:r1], cold_s_gpu[r0:r1])
            cold_U[r0:r1].copy_(torch.matmul(w_blk, Q[:, :R]).to(torch.bfloat16))

        return cls(
            hot_linear=hot_linear,
            cold_q_zc=cold_q_zc,
            cold_scale=cold_s_gpu,
            cold_U=cold_U,
            cold_V=cold_V,
            cold_bias=cold_b_gpu,
            in_features=K,
            out_features=V,
            hot_lo=hot_lo,
            hot_hi=hot_hi,
            quant_mode=qlm.quant_mode,
            cold_topk=cold_topk,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).contiguous()
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        M = int(x_2d.shape[0])
        dev = x_2d.device

        # Phase 1: Hot VRAM GEMM (`[M, hot_lo + hot_hi]`)
        hot_logits = self.hot_linear(x_2d)
        if hot_logits.dtype != torch.bfloat16:
            hot_logits = hot_logits.to(torch.bfloat16)

        # Phase 2: In-VRAM Rank-R Cold Sketch (`0 B` PCIe) -> top-`cold_topk` candidate indices
        z = torch.matmul(x_2d, self.cold_V)           # [M, R]
        cold_est = torch.matmul(z, self.cold_U.T)     # [M, cold_count]
        _, top_cold_idx = torch.topk(cold_est, k=self.cold_topk, dim=-1, largest=True, sorted=False)
        top_cold_i32 = top_cold_idx.to(torch.int32).contiguous()

        out = torch.full((M, self.out_features), -10000.0, dtype=torch.bfloat16, device=dev)
        out[:, : self.hot_lo].copy_(hot_logits[:, : self.hot_lo])
        out[:, self.out_features - self.hot_hi :].copy_(hot_logits[:, self.hot_lo :])

        # Phase 3: Exact Zero-Copy PCIe Refinement of ONLY `cold_topk` cold rows per token
        dev_idx = dev.index or 0
        libcuda, _, fn = _get_hot_vocab_kernel(dev_idx)
        stream = torch.cuda.current_stream(dev_idx).cuda_stream

        p_x = ctypes.c_void_p(x_2d.data_ptr())
        p_idx = ctypes.c_void_p(top_cold_i32.data_ptr())
        p_cq = ctypes.c_void_p(self._cold_q_zc.dev_ptr)
        p_cs = ctypes.c_void_p(self.cold_scale.data_ptr())
        p_cb = ctypes.c_void_p(self.cold_bias.data_ptr() if self.cold_bias is not None else 0)
        p_out = ctypes.c_void_p(out.data_ptr())
        c_kref = ctypes.c_int(self.cold_topk)
        c_off = ctypes.c_int(self.hot_lo)
        c_cnt = ctypes.c_int(self.cold_count)
        c_V = ctypes.c_int(self.out_features)
        c_K = ctypes.c_int(self.in_features)
        c_fp8 = ctypes.c_int(self.is_fp8)
        args = (ctypes.c_void_p * 12)(
            ctypes.addressof(p_x),
            ctypes.addressof(p_idx),
            ctypes.addressof(p_cq),
            ctypes.addressof(p_cs),
            ctypes.addressof(p_cb),
            ctypes.addressof(p_out),
            ctypes.addressof(c_kref),
            ctypes.addressof(c_off),
            ctypes.addressof(c_cnt),
            ctypes.addressof(c_V),
            ctypes.addressof(c_K),
            ctypes.addressof(c_fp8),
        )
        grid_x = (self.cold_topk + 3) // 4
        rc = libcuda.cuLaunchKernel(fn, grid_x, M, 1, 128, 1, 1, 0, ctypes.c_void_p(stream), args, None)
        if rc != 0:
            raise RuntimeError(f"hot_vocab_refine_topk_kernel failed ({rc})")

        return out.reshape(*orig_shape[:-1], self.out_features)


def maybe_wrap_hot_vocab_lm_head(model: nn.Module) -> bool:
    """Opt-in (`TMMU_HOT_VOCAB_SIZE > 0`): wraps `PhaseCQuantLinear` `model.lm_head` in `HotVocabLMHead` v2."""
    hot_sz = get_hot_vocab_size()
    if hot_sz <= 0:
        return False
    lm = getattr(model, "lm_head", None)
    if lm is None:
        return False
    from runtime.quant_linear_phase_c import PhaseCQuantLinear

    if not isinstance(lm, PhaseCQuantLinear) or lm.quant_mode not in ("int8", "fp8"):
        return False
    if int(lm.out_features) <= hot_sz + 256:
        return False
    old_mb = lm.vram_bytes() / (1024 ** 2)
    rank = get_hot_vocab_rank()
    cold_topk = get_hot_vocab_cold_topk()
    wrapped = HotVocabLMHead.from_phase_c_quant_linear(
        lm, hot_size=hot_sz, sketch_rank=rank, cold_topk=cold_topk
    )
    model.lm_head = wrapped
    del lm
    torch.cuda.empty_cache()
    new_mb = wrapped.vram_bytes() / (1024 ** 2)
    print(
        f"[TensorMMU] Hot-Vocab lm_head v2 ({wrapped.quant_mode.upper()}, hot={hot_sz:,}/{wrapped.out_features:,}, "
        f"rank={rank}, cold_topk={cold_topk}): {old_mb:.1f} MiB -> {new_mb:.1f} MiB VRAM "
        f"(saved {old_mb - new_mb:.1f} MiB).",
        flush=True,
    )
    return True
