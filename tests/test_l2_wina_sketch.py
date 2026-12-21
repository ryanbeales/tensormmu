"""Unit tests for In-VRAM Rank-16 Gate Sketch L2 WINA (`moe_wina_gate_sketch_kernel` + `moe_wina_gate_up_down_q3_kernel`)."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from runtime.moe_expert_tlb import repack_uint4_page_to_wina_q3
from runtime.moe_tlb_kernels import (
    ContiguousExpertPageLayout,
    MoETLBLayerLauncher,
    WINAExpertPageLayout,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestL2WINASketch(unittest.TestCase):
    def test_l2_wina_sketch_accuracy_and_cuda_graph(self):
        torch.manual_seed(0)
        dev = torch.device("cuda:0")
        d_model, d_ffn, num_experts, top_k, rank = 2048, 768, 8, 4, 16

        layout = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64, is_gated=True)
        wina_layout = WINAExpertPageLayout.compute(d_model, d_ffn, bits=3, is_gated=True)

        # Build synthetic UINT4 pages for 8 experts with realistic low-rank + sparse gate structure
        u4_pages = torch.randint(0, 256, (num_experts, layout.page_bytes), dtype=torch.uint8, device="cpu")
        # Set reasonable small BF16 scales & mins so outputs don't overflow
        for e in range(num_experts):
            pg = u4_pages[e]
            pg[layout.off_gu_wmin : layout.off_gu_wmin + layout.bytes_gu_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_gu_scale : layout.off_gu_scale + layout.bytes_gu_scale].view(torch.bfloat16).fill_(0.005)
            pg[layout.off_dn_wmin : layout.off_dn_wmin + layout.bytes_dn_wmin].view(torch.bfloat16).fill_(-0.04)
            pg[layout.off_dn_scale : layout.off_dn_scale + layout.bytes_dn_scale].view(torch.bfloat16).fill_(0.005)

        l2_pages = torch.empty((num_experts, wina_layout.page_bytes), dtype=torch.uint8, device=dev)
        sk_A = torch.empty((num_experts, d_ffn, rank), dtype=torch.bfloat16, device=dev)
        sk_B = torch.empty((num_experts, rank, d_model), dtype=torch.bfloat16, device=dev)
        sk_dn = torch.empty((num_experts, d_ffn), dtype=torch.bfloat16, device=dev)

        for e in range(num_experts):
            l2_pages[e].copy_(
                repack_uint4_page_to_wina_q3(
                    u4_pages[e],
                    layout,
                    wina_layout,
                    dev,
                    keep_on_gpu=True,
                    sketch_out=(sk_A[e], sk_B[e], sk_dn[e]),
                )
            )

        # Force ALL experts to hit L2 WINA (encoded slot = -2 - l2_idx)
        tlb_pages = torch.zeros((1, wina_layout.page_bytes), dtype=torch.uint8, device=dev)
        exp_to_slot = torch.tensor([-2 - e for e in range(num_experts)], dtype=torch.int32, device=dev)

        launcher = MoETLBLayerLauncher(
            layout=layout,
            num_experts=num_experts,
            device=dev,
            act_kind=0,
            wina_layout=wina_layout,
            l2_wina_layout=wina_layout,
        )

        x = torch.randn((2, d_model), dtype=torch.bfloat16, device=dev)
        top_idx = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64, device=dev)
        top_w = torch.full((2, top_k), 0.25, dtype=torch.float32, device=dev)

        out_std = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=top_idx,
            top_k_w_f32=top_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_std,
            l2_wina_dev_ptr=l2_pages.data_ptr(),
            wina_keep_ratio=0.50,
            l1_is_wina_q3=True,
        )

        out_sk = torch.empty_like(x)
        launcher.launch(
            x_bf16=x,
            top_k_idx_i64=top_idx,
            top_k_w_f32=top_w,
            tlb_pages=tlb_pages,
            expert_to_slot=exp_to_slot,
            out_bf16=out_sk,
            l2_wina_dev_ptr=l2_pages.data_ptr(),
            wina_keep_ratio=0.50,
            l1_is_wina_q3=True,
            l2_sketch_A_ptr=sk_A.data_ptr(),
            l2_sketch_B_ptr=sk_B.data_ptr(),
            l2_sketch_dn_ptr=sk_dn.data_ptr(),
            l2_sketch_rank=rank,
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.isfinite(out_sk).all(), "Sketch-WINA output contains NaN/Inf!")
        cos = float(F.cosine_similarity(out_std.float().reshape(-1), out_sk.float().reshape(-1), dim=0))
        self.assertGreater(cos, 0.70, f"Unexpectedly low cosine similarity vs standard WINA: {cos:.4f}")

        # Verify CUDA Graph capture & replay with Sketch-WINA active!
        x_g = x.clone()
        out_g = torch.empty_like(x_g)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            launcher.launch(
                x_bf16=x_g,
                top_k_idx_i64=top_idx,
                top_k_w_f32=top_w,
                tlb_pages=tlb_pages,
                expert_to_slot=exp_to_slot,
                out_bf16=out_g,
                l2_wina_dev_ptr=l2_pages.data_ptr(),
                wina_keep_ratio=0.50,
                l1_is_wina_q3=True,
                l2_sketch_A_ptr=sk_A.data_ptr(),
                l2_sketch_B_ptr=sk_B.data_ptr(),
                l2_sketch_dn_ptr=sk_dn.data_ptr(),
                l2_sketch_rank=rank,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(out_g.float(), out_sk.float(), atol=1e-2, rtol=1e-2))


if __name__ == "__main__":
    unittest.main()
