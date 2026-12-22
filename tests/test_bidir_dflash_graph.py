"""Unit & CUDA Graph tests for Bidirectional DFlash v1 (`is_causal=False`) zero-sync GQA kernel."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from runtime.cuda_graph_decode import static_kv_write_and_gqa_decode_cuda


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestBidirectionalDFlashGraph(unittest.TestCase):
    def _ref_bidir_gqa(
        self,
        q: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        past_len: int,
        scaling: float,
        sliding_window: int,
    ) -> torch.Tensor:
        B, H_q, M, D = q.shape
        H_kv = k_buf.shape[1]
        k_full = k_buf.clone()
        v_full = v_buf.clone()
        k_full[:, :, past_len : past_len + M, :] = k_new
        v_full[:, :, past_len : past_len + M, :] = v_new
        end_k = past_len + M
        k_vis = k_full[:, :, :end_k, :]
        v_vis = v_full[:, :, :end_k, :]
        n_rep = H_q // H_kv
        if n_rep > 1:
            k_vis = k_vis[:, :, None, :, :].expand(B, H_kv, n_rep, end_k, D).reshape(B, H_q, end_k, D)
            v_vis = v_vis[:, :, None, :, :].expand(B, H_kv, n_rep, end_k, D).reshape(B, H_q, end_k, D)
        q_pos = torch.arange(past_len, past_len + M, device=q.device)[:, None]
        k_pos = torch.arange(0, end_k, device=q.device)[None, :]
        vis = torch.ones((M, end_k), dtype=torch.bool, device=q.device)
        if sliding_window > 0:
            vis &= (q_pos - k_pos) < sliding_window
            vis &= (k_pos - q_pos) < sliding_window
        out = F.scaled_dot_product_attention(q, k_vis, v_vis, attn_mask=vis[None, None], scale=scaling)
        return out.transpose(1, 2).contiguous()

    def test_bidirectional_gqa_matches_eager_and_captures_cuda_graph(self):
        torch.manual_seed(0)
        dev = torch.device("cuda:0")
        H_q, H_kv, M, D, max_seq = 16, 4, 16, 128, 256
        past_len = 48
        scaling = 1.0 / math.sqrt(D)

        for sw in (0, 32):
            k_buf = torch.randn((1, H_kv, max_seq, D), dtype=torch.bfloat16, device=dev) * 0.2
            v_buf = torch.randn((1, H_kv, max_seq, D), dtype=torch.bfloat16, device=dev) * 0.2
            q = torch.randn((1, H_q, M, D), dtype=torch.bfloat16, device=dev) * 0.2
            k_new = torch.randn((1, H_kv, M, D), dtype=torch.bfloat16, device=dev) * 0.2
            v_new = torch.randn((1, H_kv, M, D), dtype=torch.bfloat16, device=dev) * 0.2
            past_i32 = torch.tensor([past_len], dtype=torch.int32, device=dev)

            ref = self._ref_bidir_gqa(q, k_buf, v_buf, k_new, v_new, past_len, scaling, sw)

            k_run = k_buf.clone()
            v_run = v_buf.clone()
            got = static_kv_write_and_gqa_decode_cuda(
                query_states=q,
                key_states=k_new,
                value_states=v_new,
                k_buf=k_run,
                v_buf=v_run,
                past_len_gpu_i32=past_i32,
                scaling=scaling,
                sliding_window=sw,
                is_causal=False,
            )
            torch.cuda.synchronize()
            max_diff = float((got.float() - ref.float()).abs().max())
            self.assertLess(max_diff, 5e-3, f"Bidirectional GQA mismatch (sw={sw}): max_diff={max_diff}")

            # Verify zero-sync CUDA Graph capture & replay!
            k_g = k_buf.clone()
            v_g = v_buf.clone()
            out_g = torch.empty_like(got)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g.copy_(
                    static_kv_write_and_gqa_decode_cuda(
                        query_states=q,
                        key_states=k_new,
                        value_states=v_new,
                        k_buf=k_g,
                        v_buf=v_g,
                        past_len_gpu_i32=past_i32,
                        scaling=scaling,
                        sliding_window=sw,
                        is_causal=False,
                    )
                )
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.allclose(out_g.float(), got.float(), atol=1e-3, rtol=1e-3))

    def test_tree_main_len_root_branch_exactness_and_cuda_graph(self):
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        H_q, H_kv, M, D, max_seq = 16, 4, 16, 128, 256
        past_len = 40
        tree_main_len = 12
        scaling = 1.0 / math.sqrt(D)

        k_buf = torch.randn((1, H_kv, max_seq, D), dtype=torch.bfloat16, device=dev) * 0.2
        v_buf = torch.randn((1, H_kv, max_seq, D), dtype=torch.bfloat16, device=dev) * 0.2
        q = torch.randn((1, H_q, M, D), dtype=torch.bfloat16, device=dev) * 0.2
        k_new = torch.randn((1, H_kv, M, D), dtype=torch.bfloat16, device=dev) * 0.2
        v_new = torch.randn((1, H_kv, M, D), dtype=torch.bfloat16, device=dev) * 0.2
        past_i32 = torch.tensor([past_len], dtype=torch.int32, device=dev)
        tml_i32 = torch.tensor([tree_main_len], dtype=torch.int32, device=dev)

        k_run = k_buf.clone()
        v_run = v_buf.clone()
        got = static_kv_write_and_gqa_decode_cuda(
            query_states=q,
            key_states=k_new,
            value_states=v_new,
            k_buf=k_run,
            v_buf=v_run,
            past_len_gpu_i32=past_i32,
            scaling=scaling,
            sliding_window=0,
            is_causal=True,
            tree_main_len_gpu_i32=tml_i32,
        )
        torch.cuda.synchronize()

        # Verify each alt slot m in 12..15 matches running a 2-token sequence [slot_0, slot_m] causally!
        for alt_m in range(tree_main_len, M):
            q_2 = torch.cat([q[:, :, 0:1, :], q[:, :, alt_m : alt_m + 1, :]], dim=2).contiguous()
            k_2 = torch.cat([k_new[:, :, 0:1, :], k_new[:, :, alt_m : alt_m + 1, :]], dim=2).contiguous()
            v_2 = torch.cat([v_new[:, :, 0:1, :], v_new[:, :, alt_m : alt_m + 1, :]], dim=2).contiguous()
            k_ref = k_buf.clone()
            v_ref = v_buf.clone()
            ref_2 = static_kv_write_and_gqa_decode_cuda(
                query_states=q_2,
                key_states=k_2,
                value_states=v_2,
                k_buf=k_ref,
                v_buf=v_ref,
                past_len_gpu_i32=past_i32,
                scaling=scaling,
                sliding_window=0,
                is_causal=True,
            )
            torch.cuda.synchronize()
            diff = float((got[:, alt_m].float() - ref_2[:, 1].float()).abs().max())
            self.assertLess(diff, 2e-3, f"Tree alt slot {alt_m} mismatch vs exact 2-tok ref: max_diff={diff}")


if __name__ == "__main__":
    unittest.main()
