"""Unit & CUDA Graph tests for TensorMMU v0.6.51 features:
1. Hot-Vocab `lm_head` caching (`HotVocabLMHead`, INT8 & FP8, exact hot & cold argmax + CUDA Graph).
2. Tiled `M > 16` `ZipServ-TC4` lossless BF16 kernel (`grid_y` arbitrary M).
3. L1 Q3 `W_down` dynamic 32-neuron tile skip (`TMMU_L1_DOWN_SKIP_THRESH` + CUDA Graph).
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from runtime.hot_vocab_lm_head import HotVocabLMHead
from runtime.lossless_bf16_kernels import compress_bf16_weight, lossless_bf16_linear
from runtime.moe_expert_tlb import repack_uint4_page_to_wina_q3
from runtime.moe_tlb_kernels import (
    ContiguousExpertPageLayout,
    MoETLBLayerLauncher,
    WINAExpertPageLayout,
)
from runtime.quant_linear_phase_c import PhaseCQuantLinear


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestV0651Features(unittest.TestCase):
    def _run_hot_vocab_test(self, quant_mode: str):
        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        V, K, hot_size = 8192, 512, 2048

        lin = nn.Linear(K, V, bias=False).to(device=dev, dtype=torch.bfloat16)
        nn.init.normal_(lin.weight, mean=0.0, std=0.03)
        # Plant a strong hot token (idx 42) and a strong cold token (idx 5000) so we test BOTH paths!
        x = torch.randn((3, K), dtype=torch.bfloat16, device=dev)
        x = F.normalize(x.float(), dim=-1).to(torch.bfloat16) * 4.0
        with torch.no_grad():
            # Give the synthetic vocab realistic semantic cluster structure (as in real LLMs)
            lin.weight[42].copy_(x[0] * 0.5)      # token 0 -> hot winner (idx 42)
            lin.weight[5000:5016].copy_(x[1].unsqueeze(0) * 0.4)
            lin.weight[5000].copy_(x[1] * 0.6)    # token 1 -> cold winner (idx 5000)
            lin.weight[V - 10].copy_(x[2] * 0.5)  # token 2 -> hot-tail winner (idx V-10)

        qlm = PhaseCQuantLinear.from_linear(lin, quant_mode=quant_mode, target_device="cuda:0")
        ref_logits = qlm(x)
        ref_argmax = ref_logits.argmax(dim=-1)
        self.assertEqual(ref_argmax.tolist(), [42, 5000, V - 10])

        old_vram = qlm.vram_bytes()
        hv = HotVocabLMHead.from_phase_c_quant_linear(qlm, hot_size=hot_size, sketch_rank=32, cold_topk=256)
        new_vram = hv.vram_bytes()
        self.assertLess(new_vram, old_vram * 0.5, f"Expected >50% VRAM savings: {old_vram} -> {new_vram}")

        out_logits = hv(x)
        torch.cuda.synchronize()
        self.assertEqual(out_logits.argmax(dim=-1).tolist(), ref_argmax.tolist())
        # Verify winning logits match closely
        for m_i, idx_i in enumerate(ref_argmax.tolist()):
            self.assertAlmostEqual(float(out_logits[m_i, idx_i]), float(ref_logits[m_i, idx_i]), delta=0.5)

        # Verify CUDA Graph capture & replay
        x_g = x.clone()
        out_g = torch.empty_like(out_logits)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g.copy_(hv(x_g))
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out_g.argmax(dim=-1).tolist(), ref_argmax.tolist())

    def test_hot_vocab_int8_and_cuda_graph(self):
        self._run_hot_vocab_test("int8")

    @unittest.skipUnless(hasattr(torch, "float8_e4m3fn"), "FP8 e4m3fn required")
    def test_hot_vocab_fp8_and_cuda_graph(self):
        self._run_hot_vocab_test("fp8")

    def test_zipserv_tc4_tiled_m_gt_16(self):
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        N, K = 512, 1024
        w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.04
        b = torch.randn((N,), dtype=torch.bfloat16, device=dev) * 0.02
        comp = compress_bf16_weight(w, device=dev)
        for M in (37, 192):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            y_ref = F.linear(x, w, b)
            y_got = lossless_bf16_linear(x, comp, bias=b, force_fused=True)
            torch.cuda.synchronize()
            rel = float((y_got.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6))
            self.assertLess(rel, 1e-2, f"ZipServ-TC4 tiled M={M} rel_err too high: {rel:.5f}")

    def test_l1_q3_mma_down_tile_skip_and_cuda_graph(self):
        torch.manual_seed(11)
        dev = torch.device("cuda:0")
        d_model, d_ffn, num_experts, top_k = 2048, 512, 4, 2
        layout = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64, is_gated=True)
        wina_layout = WINAExpertPageLayout.compute(d_model, d_ffn, bits=3, is_gated=True)

        u4_pages = torch.randint(0, 256, (num_experts, layout.page_bytes), dtype=torch.uint8, device="cpu")
        for e in range(num_experts):
            pg = u4_pages[e]
            pg[layout.off_gu_wmin : layout.off_gu_wmin + layout.bytes_gu_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_gu_scale : layout.off_gu_scale + layout.bytes_gu_scale].view(torch.bfloat16).fill_(0.005)
            pg[layout.off_dn_wmin : layout.off_dn_wmin + layout.bytes_dn_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_dn_scale : layout.off_dn_scale + layout.bytes_dn_scale].view(torch.bfloat16).fill_(0.005)

        tlb_pages = torch.empty((num_experts, wina_layout.page_bytes), dtype=torch.uint8, device=dev)
        for e in range(num_experts):
            tlb_pages[e].copy_(repack_uint4_page_to_wina_q3(u4_pages[e], layout, wina_layout, dev, keep_on_gpu=True))
        exp_to_slot = torch.arange(num_experts, dtype=torch.int32, device=dev)

        launcher = MoETLBLayerLauncher(
            layout=layout,
            num_experts=num_experts,
            device=dev,
            act_kind=0,
            wina_layout=wina_layout,
            l2_wina_layout=wina_layout,
        )
        x = torch.randn((4, d_model), dtype=torch.bfloat16, device=dev)
        top_idx = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=torch.int64, device=dev)
        top_w = torch.full((4, top_k), 0.5, dtype=torch.float32, device=dev)

        out_base = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=top_idx,
            top_k_w_f32=top_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_base,
            l1_is_wina_q3=True,
            l1_down_skip_thresh=0.0,
        )
        out_skip = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=top_idx,
            top_k_w_f32=top_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_skip,
            l1_is_wina_q3=True,
            l1_down_skip_thresh=1e-4,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out_skip).all())
        cos = float(F.cosine_similarity(out_base.float().reshape(-1), out_skip.float().reshape(-1), dim=0))
        self.assertGreater(cos, 0.999)

        # Verify CUDA Graph capture & replay
        out_g = torch.empty_like(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            launcher.launch(
                x_bf16=x,
                top_k_idx_i64=top_idx,
                top_k_w_f32=top_w,
                tlb_pages=tlb_pages,
                expert_to_slot=exp_to_slot,
                out_bf16=out_g,
                l1_is_wina_q3=True,
                l1_down_skip_thresh=1e-4,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(out_g.float(), out_skip.float(), atol=1e-3, rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
