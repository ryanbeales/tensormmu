"""Unit tests for Blackwell `sm_120a` NVFP4 (`e2m1` + `ue4m3` block-16) quantizer, layouts, and NVRTC CUBIN compile."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from runtime.nvrtc_utils import get_nvrtc_version
from runtime.sm120_nvfp4_kernels import (
    NVFP4ExpertPageLayout,
    NVFP4Linear,
    compile_sm120_nvfp4_cubin,
    dequantize_from_nvfp4,
    pack_expert_to_nvfp4_page,
    quantize_to_nvfp4,
)


class TestNVFP4QuantizationAndLayout(unittest.TestCase):
    def test_quantize_dequantize_roundtrip_accuracy(self) -> None:
        torch.manual_seed(42)
        w = torch.randn((128, 256), dtype=torch.float32) * 0.08
        q, sc, ts = quantize_to_nvfp4(w)

        self.assertEqual(tuple(q.shape), (128, 128))
        self.assertEqual(q.dtype, torch.uint8)
        self.assertEqual(tuple(sc.shape), (128, 16))
        self.assertEqual(sc.dtype, torch.uint8)
        self.assertGreater(ts, 0.0)

        w_rt = dequantize_from_nvfp4(q, sc, ts, dtype=torch.float32)
        self.assertEqual(w_rt.shape, w.shape)
        cos = torch.nn.functional.cosine_similarity(w.flatten(), w_rt.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

        # Effective bit-width: 4-bit weights + 8-bit/16 scale = 4.5 bpw
        bpw = (q.numel() + sc.numel()) * 8.0 / float(w.numel())
        self.assertAlmostEqual(bpw, 4.5, places=5)

    def test_quantize_zero_matrix_and_invalid_shape(self) -> None:
        z = torch.zeros((32, 64), dtype=torch.float32)
        q, sc, ts = quantize_to_nvfp4(z)
        z_rt = dequantize_from_nvfp4(q, sc, ts)
        self.assertTrue(torch.all(z_rt == 0.0))

        with self.assertRaises(ValueError):
            quantize_to_nvfp4(torch.randn((32, 48)))

    def test_nvfp4_linear_from_linear_accuracy(self) -> None:
        torch.manual_seed(7)
        lin = nn.Linear(128, 64, bias=True)
        nv = NVFP4Linear.from_linear(lin)
        x = torch.randn((4, 128), dtype=torch.float32)
        y_ref = lin(x)
        y_nv = nv(x)
        self.assertEqual(y_nv.shape, y_ref.shape)
        cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_nv.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

        # Verify load-time INT8 -> NVFP4 repack (`NVFP4Linear.from_int8`)
        w_f = lin.weight.detach().float()
        sc = (w_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q_i8 = torch.round(w_f / sc).clamp(-127, 127).to(torch.int8)
        nv_i8 = NVFP4Linear.from_int8(q_i8, sc, 128, 64, bias=lin.bias, target_device="cpu")
        y_nv_i8 = nv_i8(x)
        cos_i8 = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_nv_i8.flatten(), dim=0).item()
        self.assertGreater(cos_i8, 0.99)

    def test_expert_page_layout_and_pack_roundtrip(self) -> None:
        torch.manual_seed(11)
        d_model, d_ffn = 256, 128
        lay = NVFP4ExpertPageLayout.create(d_model=d_model, d_ffn=d_ffn)
        for off in (
            lay.off_gate_q,
            lay.off_gate_s,
            lay.off_up_q,
            lay.off_up_s,
            lay.off_down_q,
            lay.off_down_s,
            lay.page_bytes,
        ):
            self.assertEqual(off % 256, 0)

        wg = torch.randn((d_ffn, d_model))
        wu = torch.randn((d_ffn, d_model))
        wd = torch.randn((d_model, d_ffn))
        page, tscales = pack_expert_to_nvfp4_page(wg, wu, wd, layout=lay)
        self.assertEqual(page.numel(), lay.page_bytes)
        self.assertEqual(tuple(tscales.shape), (3,))

        # Verify gate slice unpacks cleanly
        gq = page[lay.off_gate_q : lay.off_gate_q + d_ffn * (d_model // 2)].view(d_ffn, d_model // 2)
        gs = page[lay.off_gate_s : lay.off_gate_s + d_ffn * (d_model // 16)].view(d_ffn, d_model // 16)
        wg_rt = dequantize_from_nvfp4(gq, gs, float(tscales[0].item()))
        cos = torch.nn.functional.cosine_similarity(wg.flatten(), wg_rt.flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)


class TestSM120aNVRTCCompile(unittest.TestCase):
    @unittest.skipIf(get_nvrtc_version() < (12, 8), "Requires NVRTC >= 12.8 for sm_120a CUBIN compilation")
    def test_compile_sm120a_nvfp4_cubin(self) -> None:
        cubin = compile_sm120_nvfp4_cubin("sm_120a")
        self.assertIsInstance(cubin, bytes)
        self.assertGreater(len(cubin), 1024)


if __name__ == "__main__":
    unittest.main()
