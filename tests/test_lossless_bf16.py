"""Unit tests for Bit-Exact Lossless BF16 Exponent Compression + Fused NVRTC Kernels."""

from __future__ import annotations

import os
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from runtime.lossless_bf16_kernels import (
    LosslessBF16Linear,
    compress_bf16_weight,
    compress_model_bf16_linears,
    decompress_bf16,
    get_lossless_bf16_mode,
    lossless_bf16_linear_strips,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestLosslessBF16(unittest.TestCase):
    def test_bit_exact_roundtrip_and_savings(self):
        torch.manual_seed(0)
        w = (torch.randn(1024, 2048, device="cuda") * 0.02).to(torch.bfloat16)
        # Inject extreme outlier exponents (zero, huge, tiny) to exercise ESCAPE path
        w[0, 0] = torch.tensor(0.0, dtype=torch.bfloat16, device="cuda")
        w[0, 1] = torch.tensor(1e20, dtype=torch.bfloat16, device="cuda")
        w[0, 2] = torch.tensor(-1e-20, dtype=torch.bfloat16, device="cuda")

        comp = compress_bf16_weight(w)
        rec = decompress_bf16(comp)

        self.assertTrue(torch.equal(rec.view(torch.uint16), w.view(torch.uint16)), "Not bit-exact!")
        self.assertGreater(comp.savings_pct, 24.0)

    def test_lossless_linear_accuracy(self):
        for M in (1, 4, 8, 16):
            for has_bias in (False, True):
                torch.manual_seed(42)
                lin = nn.Linear(2048, 1024, bias=has_bias, device="cuda", dtype=torch.bfloat16)
                with torch.no_grad():
                    lin.weight.mul_(0.05)
                ll = LosslessBF16Linear.from_linear(lin)

                x = torch.randn(M, 2048, device="cuda", dtype=torch.bfloat16)
                y_ref = lin(x)
                y_hat = ll(x)

                rel_err = float(
                    torch.linalg.norm(y_hat.float() - y_ref.float())
                    / torch.linalg.norm(y_ref.float()).clamp(min=1e-6)
                )
                self.assertLess(rel_err, 1e-2, f"rel_err={rel_err} for M={M}, bias={has_bias}")

    def test_strip_selective_gemv_exactness(self):
        torch.manual_seed(7)
        w = (torch.randn(768, 2048, device="cuda") * 0.02).to(torch.bfloat16)
        comp = compress_bf16_weight(w)
        x = torch.randn(2048, device="cuda", dtype=torch.bfloat16)

        active_strips = torch.tensor([0, 3, 11, 17, 25, 31, 40, 47], dtype=torch.int32, device="cuda")
        y_strips = lossless_bf16_linear_strips(x, comp, active_strips)

        rows = torch.cat([torch.arange(int(s) * 16, int(s) * 16 + 16, device="cuda") for s in active_strips])
        y_ref = F.linear(x.unsqueeze(0), w[rows]).squeeze(0)

        rel_err = float(
            torch.linalg.norm(y_strips.float() - y_ref.float())
            / torch.linalg.norm(y_ref.float()).clamp(min=1e-6)
        )
        self.assertEqual(tuple(y_strips.shape), (len(active_strips) * 16,))
        self.assertLess(rel_err, 1e-2)

    def test_cuda_graph_capture_and_replay(self):
        torch.manual_seed(11)
        lin = nn.Linear(2048, 1024, bias=False, device="cuda", dtype=torch.bfloat16)
        ll = LosslessBF16Linear.from_linear(lin)

        x_static = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
        _ = ll(x_static)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_static = ll(x_static)

        x_new = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
        x_static.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()

        y_ref = lin(x_new)
        rel_err = float(
            torch.linalg.norm(y_static.float() - y_ref.float())
            / torch.linalg.norm(y_ref.float()).clamp(min=1e-6)
        )
        self.assertLess(rel_err, 1e-2)

    def test_compress_model_bf16_linears_skips_routers_and_tied_embed(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(2048, 2048, device="cuda", dtype=torch.bfloat16)
                self.q_proj = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
                self.gate = nn.Linear(2048, 128, bias=False, device="cuda", dtype=torch.bfloat16)
                self.lm_head = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
                self.lm_head.weight = self.embed_tokens.weight

        m = TinyModel()
        stats = compress_model_bf16_linears(m, mode="core", min_numel=1_048_576)
        self.assertEqual(stats["converted"], 1)
        self.assertIsInstance(m.q_proj, LosslessBF16Linear)
        self.assertIsInstance(m.gate, nn.Linear)
        self.assertIsInstance(m.lm_head, nn.Linear)
        self.assertGreater(stats["saved_mb"], 1.95)

    def test_qwen4_gdn_fused_qkvz_lossless_hook(self):
        class FakeGDN(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_proj_qkv = nn.Linear(2048, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
                self.in_proj_z = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
                self.in_proj_b = nn.Linear(2048, 32, bias=False, device="cuda", dtype=torch.bfloat16)
                self.in_proj_a = nn.Linear(2048, 32, bias=False, device="cuda", dtype=torch.bfloat16)
                self.out_proj = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)

        gdn = FakeGDN()
        x = torch.randn(1, 1, 2048, device="cuda", dtype=torch.bfloat16)
        ref_qkvz = torch.cat([gdn.in_proj_qkv(x), gdn.in_proj_z(x)], dim=-1)
        ref_ba = torch.cat([gdn.in_proj_b(x), gdn.in_proj_a(x)], dim=-1)

        stats = compress_model_bf16_linears(gdn, mode="core", min_numel=1_048_576)
        self.assertEqual(stats["converted"], 2)  # fused qkvz + out_proj
        self.assertIsInstance(gdn._nvm_fused_qkvz_quant, LosslessBF16Linear)
        self.assertIsInstance(gdn.out_proj, LosslessBF16Linear)
        self.assertEqual(gdn.in_proj_qkv.weight.numel(), 0)

        out_qkvz = gdn._nvm_fused_qkvz_quant(x)
        out_ba = F.linear(x, gdn._nvm_fused_ba_w)
        rel_qkvz = float(torch.linalg.norm(out_qkvz.float() - ref_qkvz.float()) / torch.linalg.norm(ref_qkvz.float()))
        self.assertLess(rel_qkvz, 1e-2)
        self.assertTrue(torch.allclose(out_ba, ref_ba, atol=1e-2, rtol=1e-2))

    def test_non_multiple_of_64_vision_shape(self):
        # SigLIP / Gemma4 vision MLP fc2 has in_features=4304 (4304 % 64 == 16)
        torch.manual_seed(99)
        lin = nn.Linear(4304, 1152, bias=True, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.mul_(0.02)
        ll = LosslessBF16Linear.from_linear(lin)
        rec = decompress_bf16(ll._comp_ref)
        self.assertEqual(tuple(rec.shape), (1152, 4304))
        self.assertTrue(torch.equal(rec.view(torch.uint16), lin.weight.view(torch.uint16)))

        for M in (1, 64):
            x = torch.randn(M, 4304, device="cuda", dtype=torch.bfloat16)
            y_ref = lin(x)
            y_hat = ll(x)
            rel_err = float(torch.linalg.norm(y_hat.float() - y_ref.float()) / torch.linalg.norm(y_ref.float()))
            self.assertLess(rel_err, 1e-2, f"rel_err={rel_err} for M={M}")

    def test_env_mode_parsing(self):
        prev = os.environ.get("TMMU_LOSSLESS_BF16")
        try:
            os.environ.pop("TMMU_LOSSLESS_BF16", None)
            self.assertEqual(get_lossless_bf16_mode(), "off")
            os.environ["TMMU_LOSSLESS_BF16"] = "1"
            self.assertEqual(get_lossless_bf16_mode(), "core")
            os.environ["TMMU_LOSSLESS_BF16"] = "lm_head"
            self.assertEqual(get_lossless_bf16_mode(), "lm_head")
        finally:
            if prev is None:
                os.environ.pop("TMMU_LOSSLESS_BF16", None)
            else:
                os.environ["TMMU_LOSSLESS_BF16"] = prev


if __name__ == "__main__":
    unittest.main()
