"""Unit tests for Router-Tiered Tail Expert Skipping (`TMMU_TAIL_DROP_WEIGHT` + `TMMU_TAIL_DROP_MIN_K`)."""

from __future__ import annotations

import unittest

import torch

from runtime.moe_expert_tlb import SparseMoETLBExperts, repack_uint4_page_to_wina_q3
from runtime.moe_tlb_kernels import (
    ContiguousExpertPageLayout,
    MoETLBLayerLauncher,
    WINAExpertPageLayout,
)


class _DummyTailMod:
    """Lightweight stub exposing `prune_tail_routes` without allocating full TLB pages."""

    prune_tail_routes = SparseMoETLBExperts.prune_tail_routes

    def __init__(self, thresh: float, min_k: int) -> None:
        self.tail_drop_weight = thresh
        self.tail_drop_min_k = min_k


class TestTailDropLogic(unittest.TestCase):
    def test_prune_tail_routes_preserves_min_k_and_w_sum(self):
        mod = _DummyTailMod(thresh=0.08, min_k=4)
        idx = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [7, 6, 5, 4, 3, 2, 1, 0],
            ],
            dtype=torch.int64,
        )
        # Row 0: scaled weights summing to 2.0; bottom 3 have w_norm = 0.04, 0.03, 0.02 (< 0.08) -> dropped
        # Row 1: uniform weights (w_norm = 0.125 >= 0.08) -> none dropped
        w = torch.tensor(
            [
                [0.60, 0.44, 0.34, 0.24, 0.20, 0.08, 0.06, 0.04],
                [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
            ],
            dtype=torch.float32,
        )
        new_idx, new_w = mod.prune_tail_routes(idx, w)
        # Row 0: slots 5, 6, 7 dropped (-1, weight 0.0); slots 0..4 kept
        self.assertEqual(new_idx[0, :5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(new_idx[0, 5:].tolist(), [-1, -1, -1])
        self.assertTrue((new_w[0, 5:] == 0.0).all())
        self.assertAlmostEqual(float(new_w[0].sum()), float(w[0].sum()), places=5)
        # Row 1: untouched
        self.assertEqual(new_idx[1].tolist(), idx[1].tolist())
        self.assertTrue(torch.allclose(new_w[1], w[1], atol=1e-6))

        # Idempotence: calling again yields identical result
        new_idx2, new_w2 = mod.prune_tail_routes(new_idx, new_w)
        self.assertTrue(torch.equal(new_idx2, new_idx))
        self.assertTrue(torch.allclose(new_w2, new_w, atol=1e-6))

    def test_prune_tail_routes_never_drops_below_min_k_even_if_all_below_thresh(self):
        mod = _DummyTailMod(thresh=0.25, min_k=4)
        idx = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.int64)
        # All weights uniform 0.125 < 0.25 -> exactly 4 kept, 4 dropped
        w = torch.full((1, 8), 0.125, dtype=torch.float32)
        new_idx, new_w = mod.prune_tail_routes(idx, w)
        kept = int((new_idx >= 0).sum())
        self.assertEqual(kept, 4)
        self.assertAlmostEqual(float(new_w.sum()), 1.0, places=5)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestTailDropKernelCUDA(unittest.TestCase):
    def test_l1_and_l2_skip_dropped_slots_inside_cuda_graph(self):
        torch.manual_seed(42)
        dev = torch.device("cuda:0")
        d_model, d_ffn, num_experts, top_k = 2048, 512, 8, 8

        layout = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64, is_gated=True)
        wina_layout = WINAExpertPageLayout.compute(d_model, d_ffn, bits=3, is_gated=True)

        u4_pages = torch.randint(0, 256, (num_experts, layout.page_bytes), dtype=torch.uint8, device="cpu")
        for e in range(num_experts):
            pg = u4_pages[e]
            pg[layout.off_gu_wmin : layout.off_gu_wmin + layout.bytes_gu_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_gu_scale : layout.off_gu_scale + layout.bytes_gu_scale].view(torch.bfloat16).fill_(0.005)
            pg[layout.off_dn_wmin : layout.off_dn_wmin + layout.bytes_dn_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_dn_scale : layout.off_dn_scale + layout.bytes_dn_scale].view(torch.bfloat16).fill_(0.005)

        # Put experts 0..3 in L1 VRAM and experts 4..7 in L2 WINA
        tlb_pages = torch.empty((4, wina_layout.page_bytes), dtype=torch.uint8, device=dev)
        l2_pages = torch.empty((4, wina_layout.page_bytes), dtype=torch.uint8, device=dev)
        for e in range(4):
            tlb_pages[e].copy_(repack_uint4_page_to_wina_q3(u4_pages[e], layout, wina_layout, dev, keep_on_gpu=True))
            l2_pages[e].copy_(repack_uint4_page_to_wina_q3(u4_pages[e + 4], layout, wina_layout, dev, keep_on_gpu=True))
        exp_to_slot = torch.tensor([0, 1, 2, 3, -2, -3, -4, -5], dtype=torch.int32, device=dev)

        launcher = MoETLBLayerLauncher(
            layout=layout,
            num_experts=num_experts,
            device=dev,
            act_kind=0,
            wina_layout=wina_layout,
            l2_wina_layout=wina_layout,
        )

        x = torch.randn((2, d_model), dtype=torch.bfloat16, device=dev)
        mod = _DummyTailMod(thresh=0.08, min_k=4)
        raw_idx = torch.tensor([[0, 1, 4, 5, 2, 3, 6, 7], [4, 5, 0, 1, 6, 7, 2, 3]], dtype=torch.int64, device=dev)
        raw_w = torch.tensor(
            [
                [0.30, 0.25, 0.20, 0.13, 0.04, 0.03, 0.03, 0.02],
                [0.30, 0.25, 0.20, 0.13, 0.04, 0.03, 0.03, 0.02],
            ],
            dtype=torch.float32,
            device=dev,
        )
        pruned_idx, pruned_w = mod.prune_tail_routes(raw_idx, raw_w)
        # Reference: explicitly run ONLY the 4 surviving experts (K=4)
        surv_idx = raw_idx[:, :4].contiguous()
        surv_w = pruned_w[:, :4].contiguous()

        out_pruned = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=pruned_idx,
            top_k_w_f32=pruned_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_pruned,
            l2_wina_dev_ptr=l2_pages.data_ptr(),
            wina_keep_ratio=0.50,
            l1_is_wina_q3=True,
        )
        out_ref = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=surv_idx,
            top_k_w_f32=surv_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_ref,
            l2_wina_dev_ptr=l2_pages.data_ptr(),
            wina_keep_ratio=0.50,
            l1_is_wina_q3=True,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(out_pruned.float(), out_ref.float(), atol=1e-3, rtol=1e-3))

        # Verify CUDA Graph capture & replay with `prune_tail_routes` inside the graph!
        x_g = x.clone()
        out_g = torch.empty_like(x_g)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            p_idx, p_w = mod.prune_tail_routes(raw_idx, raw_w)
            launcher.launch(
                x_bf16=x_g,
                top_k_idx_i64=p_idx,
                top_k_w_f32=p_w,
                tlb_pages=tlb_pages,
                expert_to_slot=exp_to_slot,
                out_bf16=out_g,
                l2_wina_dev_ptr=l2_pages.data_ptr(),
                wina_keep_ratio=0.50,
                l1_is_wina_q3=True,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(out_g.float(), out_ref.float(), atol=1e-3, rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
