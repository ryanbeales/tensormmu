"""Verification & RTX 4090 Benchmark for Bit-Exact Lossless BF16 Exponent Compression.

Tests on real cached `Qwen/Qwen3-30B-A3B` BF16 tensors (and a realistic `lm_head` shape):
  1. 100% bit-exact reconstruction (`uint16` equality across every single weight)
  2. Fused GEMV output accuracy vs. `torch.nn.functional.linear` (`M = 1, 4, 8`)
  3. Actual allocated VRAM reduction (MiB & effective bits/weight)
  4. Latency & effective bandwidth vs. cuBLAS BF16 (`torch.nn.functional.linear`)
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.lossless_bf16_kernels import (
    compress_bf16_weight,
    decompress_bf16,
    lossless_bf16_linear,
)


def bench_cuda(fn, warmup: int = 25, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def run_case(name: str, w_bf16: torch.Tensor):
    device = torch.device("cuda")
    w_bf16 = w_bf16.to(device=device, dtype=torch.bfloat16).contiguous()
    N, K = w_bf16.shape

    t0 = time.time()
    w_comp = compress_bf16_weight(w_bf16, device=device)
    t_enc = time.time() - t0

    # 1. Bit-exact decompression verification
    w_rec = decompress_bf16(w_comp)
    bit_exact = torch.equal(w_rec.view(torch.uint16), w_bf16.view(torch.uint16))
    assert bit_exact, f"FAILED bit-exact reconstruction on {name}!"

    raw_mb = w_comp.raw_bf16_bytes / (1024 ** 2)
    comp_mb = w_comp.compressed_bytes / (1024 ** 2)
    print(f"\n{'=' * 84}")
    print(
        f"{name}  {tuple(w_bf16.shape)} | Bit-Exact: PASS (0 bit diffs) | "
        f"Encode: {t_enc*1000:.0f} ms"
    )
    print(
        f"  VRAM: {raw_mb:.2f} MiB -> {comp_mb:.2f} MiB "
        f"({w_comp.effective_bpw:.2f} bpw, -{w_comp.savings_pct:.1f}% VRAM)"
    )

    # 2. Decompress kernel bandwidth
    ms_decomp = bench_cuda(lambda: decompress_bf16(w_comp, out=w_rec))
    eff_bw_decomp = (w_comp.raw_bf16_bytes / 1e9) / (ms_decomp / 1e3)
    print(f"  Decompress-only: {ms_decomp:.3f} ms ({eff_bw_decomp:.0f} GB/s output rate)")

    # 3. Fused GEMV vs. cuBLAS BF16 across M = 1, 4, 8
    for M in (1, 4, 8):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        y_ref = F.linear(x, w_bf16)
        y_out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        lossless_bf16_linear(x, w_comp, out=y_out)

        max_err = float((y_out.float() - y_ref.float()).abs().max().item())
        rel_err = float(
            torch.linalg.norm(y_out.float() - y_ref.float())
            / torch.linalg.norm(y_ref.float()).clamp(min=1e-6)
        )

        ms_cublas = bench_cuda(lambda: F.linear(x, w_bf16))
        ms_fused = bench_cuda(lambda: lossless_bf16_linear(x, w_comp, out=y_out))
        speedup = ms_cublas / ms_fused
        eff_bw_fused = (w_comp.raw_bf16_bytes / 1e9) / (ms_fused / 1e3)
        eff_bw_cublas = (w_comp.raw_bf16_bytes / 1e9) / (ms_cublas / 1e3)
        print(
            f"  M={M}: cuBLAS={ms_cublas:.3f}ms ({eff_bw_cublas:5.0f} GB/s) | "
            f"Fused-Lossless={ms_fused:.3f}ms ({eff_bw_fused:5.0f} GB/s) | "
            f"Speedup={speedup:.2f}x | rel_err={rel_err:.2e}, max_err={max_err:.2e}"
        )


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    cache = Path("benchmarks/results/poc_cache/Qwen__Qwen3-30B-A3B")

    # Real cached BF16 weights from Qwen3-30B-A3B
    cases = [
        ("Qwen3 L1 self_attn.q_proj", cache / "model_layers_1_self_attn_q_proj_weight.pt"),
        ("Qwen3 L1 self_attn.o_proj", cache / "model_layers_1_self_attn_o_proj_weight.pt"),
        ("Qwen3 L24 expert0.gate_proj", cache / "model_layers_24_mlp_experts_0_gate_proj_weight.pt"),
        ("Qwen3 L24 expert0.down_proj", cache / "model_layers_24_mlp_experts_0_down_proj_weight.pt"),
    ]
    for label, path in cases:
        if path.exists():
            w = torch.load(path, map_location="cpu", weights_only=True)
            run_case(label, w)

    # Also test a large GDN / FFN / lm_head-scale BF16 projection (realistic Gaussian std=0.02)
    torch.manual_seed(42)
    run_case("Large Projection [12288, 4096] (FFN/GDN)", (torch.randn(12288, 4096) * 0.02).to(torch.bfloat16))
    run_case("Large lm_head [151936, 2048]", (torch.randn(151936, 2048) * 0.02).to(torch.bfloat16))


if __name__ == "__main__":
    main()
