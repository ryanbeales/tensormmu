"""Unit and parity tests for Mistral 5 / NemoChonk (`NemoChonk-Nano-95B-A7B-Preview`) support."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from runtime.gpu_page_tlb import SharedQuantLUTPool
from runtime.moe_expert_tlb import SparseMoETLBExperts, quantize_pack_moe_experts_uint4
from runtime.moe_tlb_kernels import ContiguousExpertPageLayout, WINAExpertPageLayout
from runtime.nemochonk_kernels import (
    NemoChonkClampedRelu2,
    dequantize_mxfp4_gpu,
    nemochonk_gdp_recurrent_cuda,
)
from runtime.phase_c_kernels import detect_act_kind


class TestNemoChonkSupport(unittest.TestCase):
    def test_nemochonk_layouts_and_act_kind(self) -> None:
        self.assertEqual(detect_act_kind(NemoChonkClampedRelu2()), 3)

        lay_u4 = ContiguousExpertPageLayout.compute(768, 4096, group_size=64, is_gated=False)
        self.assertFalse(lay_u4.is_gated)
        self.assertGreaterEqual(lay_u4.page_bytes, 3_400_000)
        self.assertLessEqual(lay_u4.page_bytes, 3_700_000)

        w3 = WINAExpertPageLayout.compute(768, 4096, bits=3, is_gated=False)
        self.assertFalse(w3.is_gated)
        self.assertEqual(w3.row_bytes, 336)
        self.assertEqual(w3.slab_bytes, 336)
        total_q3_gib = (28 * 512 * w3.page_bytes) / (1024 ** 3)
        self.assertGreaterEqual(total_q3_gib, 35.0)
        self.assertLessEqual(total_q3_gib, 38.0)

        w2 = WINAExpertPageLayout.compute(768, 4096, bits=2, is_gated=False)
        self.assertFalse(w2.is_gated)
        self.assertEqual(w2.row_bytes, 240)
        total_q2_gib = (28 * 512 * w2.page_bytes) / (1024 ** 3)
        self.assertGreaterEqual(total_q2_gib, 25.0)
        self.assertLessEqual(total_q2_gib, 27.5)

    def test_mxfp4_dequantize_exact(self) -> None:
        w = torch.full((2, 4, 16), 0xA2, dtype=torch.uint8)
        s = torch.full((2, 4, 1), 128, dtype=torch.uint8)
        out = dequantize_mxfp4_gpu(w, s, out_dtype=torch.float32)
        self.assertEqual(tuple(out.shape), (2, 4, 32))
        self.assertTrue(torch.allclose(out[..., 0::2], torch.full((2, 4, 16), 2.0)))
        self.assertTrue(torch.allclose(out[..., 1::2], torch.full((2, 4, 16), -2.0)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NVRTC kernels")
    def test_nemochonk_gdp_cuda_parity(self) -> None:
        torch.manual_seed(42)
        dev = torch.device("cuda:0")
        B, S, H, P, Dk, Dv = 2, 12, 8, 3, 128, 64
        eps = 1e-5

        q = torch.randn((B, S, H, Dk), device=dev, dtype=torch.bfloat16)
        k = torch.randn((B, S, H, P, Dk), device=dev, dtype=torch.bfloat16)
        v = torch.randn((B, S, H, P, Dv), device=dev, dtype=torch.bfloat16)
        z = torch.randn((B, S, H, Dv), device=dev, dtype=torch.bfloat16)
        a = torch.randn((B, S, H), device=dev, dtype=torch.bfloat16)
        b = torch.randn((B, S, H, P), device=dev, dtype=torch.bfloat16)
        A_log = torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.2
        dt_bias = torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.2
        o_norm = torch.randn((H * Dv,), device=dev, dtype=torch.bfloat16)

        qf = q.float()
        kf = k.float()
        vf = v.float()
        bf = torch.sigmoid(b.float())
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (Dk ** -0.5)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        g = -torch.exp(A_log.float()).view(1, 1, H) * F.softplus(a.float() + dt_bias.float().view(1, 1, H))
        decay = torch.exp(g)

        state_ref = torch.zeros((B, H, Dv, Dk), device=dev, dtype=torch.float32)
        outs_ref = []
        for t in range(S):
            state_ref = state_ref * decay[:, t, :, None, None]
            for p in range(P):
                kt = kf[:, t, :, p, :]
                vt = vf[:, t, :, p, :]
                bt = bf[:, t, :, p, None]
                pred = torch.matmul(state_ref, kt.unsqueeze(-1)).squeeze(-1)
                delta = (vt - pred) * bt
                state_ref = state_ref + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            o_t = torch.matmul(state_ref, qf[:, t, :, :].unsqueeze(-1)).squeeze(-1)
            outs_ref.append(o_t)
        o_ref = torch.stack(outs_ref, dim=1)
        u_ref = o_ref * F.silu(z.float())
        u_ref = u_ref * torch.rsqrt(u_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
        u_ref = (u_ref.reshape(B, S, H * Dv) * o_norm.float()).view(B, S, H, Dv).to(torch.bfloat16)

        state_cu = torch.empty((B, H, Dv, Dk), device=dev, dtype=torch.float32)
        u_cu_p1 = nemochonk_gdp_recurrent_cuda(
            q[:, :8], k[:, :8], v[:, :8], z[:, :8], a[:, :8], b[:, :8],
            A_log, dt_bias, o_norm, state_cu, has_init_state=False, decay_lower_bound=None, rms_norm_eps=eps,
        )
        u_cu_p2 = nemochonk_gdp_recurrent_cuda(
            q[:, 8:], k[:, 8:], v[:, 8:], z[:, 8:], a[:, 8:], b[:, 8:],
            A_log, dt_bias, o_norm, state_cu, has_init_state=True, decay_lower_bound=None, rms_norm_eps=eps,
        )
        u_cu = torch.cat([u_cu_p1, u_cu_p2], dim=1)

        cos_out = F.cosine_similarity(u_ref.float().flatten(), u_cu.float().flatten(), dim=0).item()
        cos_st = F.cosine_similarity(state_ref.flatten(), state_cu.flatten(), dim=0).item()
        self.assertGreater(cos_out, 0.9999, f"GDP output cosine too low: {cos_out}")
        self.assertGreater(cos_st, 0.9999, f"GDP state cosine too low: {cos_st}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NVRTC kernels")
    def test_2mat_moe_tlb_l1_and_l2_parity(self) -> None:
        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        E, D, I, K, T = 16, 256, 512, 4, 5

        w1 = torch.randn((E, I, D), device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((E, D, I), device=dev, dtype=torch.bfloat16) * 0.05
        x = torch.randn((T, D), device=dev, dtype=torch.bfloat16)
        topk_idx = torch.randint(0, E, (T, K), device=dev, dtype=torch.int64)
        topk_w = torch.softmax(torch.randn((T, K), device=dev, dtype=torch.float32), dim=-1)

        act_fn = NemoChonkClampedRelu2(16.0)
        ref = torch.zeros((T, D), device=dev, dtype=torch.float32)
        for t in range(T):
            for k in range(K):
                e = int(topk_idx[t, k].item())
                h = act_fn(F.linear(x[t : t + 1], w1[e]))
                ref[t] += F.linear(h, w2[e]).float().squeeze(0) * float(topk_w[t, k].item())

        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            gate_up_weight=w1,
            down_weight=w2,
            group_size=64,
            compute_device="cuda:0",
            expert_chunk_size=8,
            is_gated=False,
        )
        lut_pool = SharedQuantLUTPool(device=dev, dtype=torch.bfloat16)

        for l1_bits, min_cos in ((4, 0.99), (3, 0.93), (2, 0.80)):
            with self.subTest(l1_bits=l1_bits):
                moe = SparseMoETLBExperts(
                    num_experts=E,
                    d_model=D,
                    d_ffn=I,
                    layout=layout,
                    host_expert_pages=pages_cpu,
                    lut_pool=lut_pool,
                    act_fn=act_fn,
                    device=dev,
                    tlb_slots=8,
                    mode="vm_paged",
                    tlb_strategy="exact_demand",
                    use_fused_kernels=True,
                    l1_bits=l1_bits,
                )
                moe.tlb_cache.configure_l2_zero_copy(l2_slots=8, lut_uint4=lut_pool.lut_uint4)
                self.assertEqual(moe.tlb_cache.l2_slots, 8)
                self.assertTrue(moe.tlb_cache.all_experts_mapped)

                out = moe(x, topk_idx, topk_w)
                cos = F.cosine_similarity(ref.flatten(), out.float().flatten(), dim=0).item()
                self.assertGreaterEqual(cos, min_cos, f"2-mat MoE l1_bits={l1_bits} cosine={cos:.5f} < {min_cos}")

                # Verify exact parity between L1-only and L1+L2 split (same weights in L1 vs L2 -> > 0.9999 cosine!)
                moe_all = SparseMoETLBExperts(
                    num_experts=E,
                    d_model=D,
                    d_ffn=I,
                    layout=layout,
                    host_expert_pages=pages_cpu,
                    lut_pool=lut_pool,
                    act_fn=act_fn,
                    device=dev,
                    tlb_slots=E,
                    mode="all_resident",
                    tlb_strategy="exact_demand",
                    use_fused_kernels=True,
                    l1_bits=l1_bits,
                )
                out_all = moe_all(x, topk_idx, topk_w)
                cos_l1_l2 = F.cosine_similarity(out_all.float().flatten(), out.float().flatten(), dim=0).item()
                self.assertGreater(cos_l1_l2, 0.9999, f"L1 vs L1+L2 parity mismatch for l1_bits={l1_bits}: {cos_l1_l2}")

                x_pre = torch.randn((20, D), device=dev, dtype=torch.bfloat16)
                idx_pre = torch.randint(0, E, (20, K), device=dev, dtype=torch.int64)
                w_pre = torch.softmax(torch.randn((20, K), device=dev, dtype=torch.float32), dim=-1)
                out_pre = moe(x_pre, idx_pre, w_pre)
                self.assertEqual(tuple(out_pre.shape), (20, D))
                self.assertTrue(torch.isfinite(out_pre).all())


    def test_mistral_think_tag_splitting(self) -> None:
        from runtime.openai_server import _split_thinking_and_answer

        class _FakeMistralTok:
            unk_token_id = 0
            _vocab = {36: "[THINK]", 37: "[/THINK]", 100: "step 1", 101: "Final answer."}

            def convert_tokens_to_ids(self, tok: str) -> int:
                for k, v in self._vocab.items():
                    if v == tok:
                        return k
                return 0

            def decode(self, ids, skip_special_tokens: bool = False) -> str:
                parts = []
                for i in ids:
                    s = self._vocab.get(int(i), "")
                    if skip_special_tokens and s in ("[THINK]", "[/THINK]"):
                        continue
                    parts.append(s)
                return "".join(parts)

        tok = _FakeMistralTok()
        r, ans, _ = _split_thinking_and_answer([36, 100, 37, 101], tok)
        self.assertEqual(r, "step 1")
        self.assertEqual(ans, "Final answer.")

        r2, ans2, _ = _split_thinking_and_answer([36, 100], tok)
        self.assertEqual(r2, "step 1")
        self.assertEqual(ans2, "")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NVRTC kernels")
    def test_nemochonk_gdp_speculative_rollback_exact(self) -> None:
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        B, S, H, P, Dk, Dv = 1, 4, 4, 3, 128, 64
        q = torch.randn((B, S, H, Dk), device=dev, dtype=torch.bfloat16)
        k = torch.randn((B, S, H, P, Dk), device=dev, dtype=torch.bfloat16)
        v = torch.randn((B, S, H, P, Dv), device=dev, dtype=torch.bfloat16)
        z = torch.randn((B, S, H, Dv), device=dev, dtype=torch.bfloat16)
        a = torch.randn((B, S, H), device=dev, dtype=torch.bfloat16)
        b = torch.randn((B, S, H, P), device=dev, dtype=torch.bfloat16)
        A_log = torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.1
        dt_bias = torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.1
        o_norm = torch.ones((H * Dv,), device=dev, dtype=torch.bfloat16)

        st_full = torch.empty((B, H, Dv, Dk), device=dev, dtype=torch.float32)
        step_st = torch.empty((S, B, H, Dv, Dk), device=dev, dtype=torch.float32)
        nemochonk_gdp_recurrent_cuda(
            q, k, v, z, a, b, A_log, dt_bias, o_norm, st_full,
            has_init_state=False, decay_lower_bound=None, rms_norm_eps=1e-5, step_states_f32=step_st,
        )

        # Reference running only first 2 tokens (keep_idx = 1)
        st_ref2 = torch.empty((B, H, Dv, Dk), device=dev, dtype=torch.float32)
        nemochonk_gdp_recurrent_cuda(
            q[:, :2], k[:, :2], v[:, :2], z[:, :2], a[:, :2], b[:, :2], A_log, dt_bias, o_norm, st_ref2,
            has_init_state=False, decay_lower_bound=None, rms_norm_eps=1e-5,
        )
        max_diff = (step_st[1] - st_ref2).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Speculative GDP rollback mismatch: {max_diff}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NVRTC kernels")
    def test_nemochonk_mtp_draft_and_rollback(self) -> None:
        from runtime.nemochonk_mtp import NemoChonkMTPModule

        torch.manual_seed(99)
        dev = torch.device("cuda:0")
        d_model, d_lat, d_ffn, E, V = 256, 128, 256, 16, 128
        n_q, n_kv, hd, dsa_h, dsa_d = 4, 1, 64, 2, 32

        class _MiniMain(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(V, d_model).to(device=dev, dtype=torch.bfloat16)
                self.lm_head = torch.nn.Linear(d_model, V, bias=False).to(device=dev, dtype=torch.bfloat16)

            def get_input_embeddings(self):
                return self.emb

        main_m = _MiniMain()
        w1 = torch.randn((E, d_ffn, d_lat), device=dev, dtype=torch.bfloat16) * 0.04
        w2 = torch.randn((E, d_lat, d_ffn), device=dev, dtype=torch.bfloat16) * 0.04
        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            w1, w2, group_size=64, compute_device="cuda:0", expert_chunk_size=8, is_gated=False
        )
        lut_pool = SharedQuantLUTPool(device=dev, dtype=torch.bfloat16)
        moe = SparseMoETLBExperts(
            num_experts=E, d_model=d_lat, d_ffn=d_ffn, layout=layout,
            host_expert_pages=pages_cpu, lut_pool=lut_pool, act_fn=NemoChonkClampedRelu2(16.0),
            device=dev, tlb_slots=E, mode="all_resident", use_fused_kernels=True, l1_bits=3,
        )

        def _rn(*sh):
            return torch.randn(sh, dtype=torch.bfloat16) * 0.05

        core_sd = {
            "mtp_norm_e.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_norm_h.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_linear.weight": _rn(d_model, 2 * d_model),
            "mtp_norm.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.attention_norm.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.attention.wq.weight": _rn(n_q * hd, d_model),
            "mtp_layers.0.attention.wk.weight": _rn(n_kv * hd, d_model),
            "mtp_layers.0.attention.wv.weight": _rn(n_kv * hd, d_model),
            "mtp_layers.0.attention.wo.weight": _rn(d_model, n_q * hd),
            "mtp_layers.0.attention.indexer.q_input_norm.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.attention.indexer.q_input_norm.bias": torch.zeros(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.attention.indexer.wq_b.weight": _rn(dsa_h * dsa_d, d_model),
            "mtp_layers.0.attention.indexer.wk.weight": _rn(dsa_d, d_model),
            "mtp_layers.0.attention.indexer.k_norm.weight": torch.ones(dsa_d, dtype=torch.bfloat16),
            "mtp_layers.0.attention.indexer.k_norm.bias": torch.zeros(dsa_d, dtype=torch.bfloat16),
            "mtp_layers.0.attention.indexer.weights_proj.weight": _rn(dsa_h, d_model),
            "mtp_layers.0.ffn_norm.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.shortcut_moe_pre_norm.weight": torch.ones(d_model, dtype=torch.bfloat16),
            "mtp_layers.0.gate.weight": _rn(E, d_model),
            "mtp_layers.0.router_biases": torch.zeros(E, dtype=torch.float32),
            "mtp_layers.0.routed_expert_down_proj.weight": _rn(d_lat, d_model),
            "mtp_layers.0.routed_expert_norm.weight": torch.ones(d_lat, dtype=torch.bfloat16),
            "mtp_layers.0.routed_expert_up_proj.weight": _rn(d_model, d_lat),
            "mtp_layers.0.shared_experts.w1.weight": _rn(d_ffn, d_model),
            "mtp_layers.0.shared_experts.w2.weight": _rn(d_model, d_ffn),
        }
        meta = {
            "d_model": d_model, "num_q_heads": n_q, "num_kv_heads": n_kv, "head_dim": hd,
            "dsa_n_heads": dsa_h, "dsa_head_dim": dsa_d, "top_k": 4, "expert_latent_dim": d_lat,
        }
        mtp = NemoChonkMTPModule(core_sd, moe, main_m, meta, device=dev, dtype=torch.bfloat16)

        prompt_ids = torch.randint(0, V, (1, 6), device=dev)
        h_all = torch.randn((1, 6, d_model), device=dev, dtype=torch.bfloat16)
        mtp.prefill_from_hidden(prompt_ids, h_all)
        self.assertEqual(mtp.kv_len, 5)
        self.assertEqual(mtp._committed_kv_len, 5)

        drafts, confs = mtp.draft_k_tokens(last_tok_id=7, last_hidden=h_all[:, -1:, :], max_draft_tokens=3, min_conf=0.0)
        self.assertEqual(len(drafts), 3)
        self.assertEqual(len(confs), 3)
        self.assertEqual(mtp.kv_len, 8)
        mtp.commit_verified_tokens(n_accepted_drafts=1)
        self.assertEqual(mtp.kv_len, 7)
        self.assertEqual(mtp._committed_kv_len, 7)


if __name__ == "__main__":
    unittest.main()
