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

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NVRTC dp4a kernels")
    def test_2mat_dp4a_vs_simt_parity(self) -> None:
        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        E, d_model, d_ffn, K = 8, 256, 512, 4
        w1 = torch.randn((E, d_ffn, d_model), device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((E, d_model, d_ffn), device=dev, dtype=torch.bfloat16) * 0.05
        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            w1, w2, group_size=64, compute_device="cuda:0", expert_chunk_size=4, is_gated=False
        )
        lut_pool = SharedQuantLUTPool(device=dev, dtype=torch.bfloat16)

        for bits in (3, 2):
            moe = SparseMoETLBExperts(
                num_experts=E,
                d_model=d_model,
                d_ffn=d_ffn,
                layout=layout,
                host_expert_pages=pages_cpu,
                lut_pool=lut_pool,
                act_fn=NemoChonkClampedRelu2(16.0),
                device=dev,
                tlb_slots=4,  # 4 L1 VRAM + 4 L2 Zero-Copy RAM
                mode="vm_paged",
                use_fused_kernels=True,
                l1_bits=bits,
            )
            moe.tlb_cache.configure_l2_zero_copy(l2_slots=4, lut_uint4=lut_pool.lut_uint4)
            self.assertTrue(moe.tlb_cache.all_experts_mapped)
            launcher = moe._cuda_launcher
            assert launcher is not None

            for T in (1, 4):
                x = torch.randn((T, d_model), device=dev, dtype=torch.bfloat16)
                idx = torch.tensor([[0, 2, 5, 7]] * T, dtype=torch.int64, device=dev)
                w = torch.full((T, K), 0.25, dtype=torch.float32, device=dev)

                launcher.dp4a_enabled = False
                out_simt = moe(x, idx, w).float()

                launcher.dp4a_enabled = True
                launcher.dp4a_min_m = 1
                out_dp4a = moe(x, idx, w).float()

                cos = F.cosine_similarity(out_simt.flatten(), out_dp4a.flatten(), dim=0).item()
                self.assertGreater(cos, 0.998, f"bits={bits} T={T} dp4a vs SIMT cos={cos:.6f}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for NemoChonk CUDA Graph runner")
    def test_nemochonk_cuda_graph_decode_and_rollback_parity(self) -> None:
        import torch.nn as nn
        from runtime.nemochonk_graph_decode import NemoChonkGraphDecodeRunner
        from runtime.nemochonk_kernels import install_nemochonk_patches

        torch.manual_seed(321)
        dev = torch.device("cuda:0")
        dtype = torch.bfloat16
        D, V, S = 128, 64, 3
        d_lat, d_ffn, E, K = 128, 256, 8, 2
        n_q, n_kv, hd, dsa_h, dsa_d = 4, 1, 32, 2, 16
        H_gdp, P_gdp, Dk_gdp, Dv_gdp, W_conv = 4, 2, 32, 16, 4

        class _RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-5) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                xf = x.to(self.weight.dtype).float()
                return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(self.weight.dtype)

        class _WReader(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.read_logit = nn.Parameter(torch.zeros(S))

            def forward(self, st: torch.Tensor) -> torch.Tensor:
                a = torch.sigmoid(self.read_logit.float()).to(st.dtype)
                return (st * a.view(1, 1, -1, 1)).sum(dim=2)

        class _WWriter(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.write_logit = nn.Parameter(torch.zeros(S))
                self.retention_logit = nn.Parameter(torch.zeros(S))
                self.max_forget = 0.1

            def forward(self, st: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
                w = (2.0 * torch.sigmoid(self.write_logit.float())).view(1, 1, -1, 1)
                g = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).view(1, 1, -1, 1)
                return (g * st.float() + w * upd.float().unsqueeze(2)).to(st.dtype)

        class _WConn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.reader = _WReader()
                self.writer = _WWriter()

        class _MiniCache:
            def __init__(self, cfg: Any) -> None:
                self.num_layers = cfg.num_hidden_layers
                self.conv_states: list = [None] * self.num_layers
                self.recur_states: list = [None] * self.num_layers
                self.key_cache: list = [None] * self.num_layers
                self.value_cache: list = [None] * self.num_layers
                self.indexer_k_cache: list = [None] * self.num_layers
                self._seen_tokens = 0

            def update_kv(self, k: torch.Tensor, v: torch.Tensor, ki: torch.Tensor, li: int):
                if self.key_cache[li] is None:
                    self.key_cache[li], self.value_cache[li], self.indexer_k_cache[li] = k, v, ki
                else:
                    self.key_cache[li] = torch.cat([self.key_cache[li], k], dim=2)
                    self.value_cache[li] = torch.cat([self.value_cache[li], v], dim=2)
                    self.indexer_k_cache[li] = torch.cat([self.indexer_k_cache[li], ki], dim=1)
                return self.key_cache[li], self.value_cache[li], self.indexer_k_cache[li]

        class NemoChonkGDP(nn.Module):
            def __init__(self, li: int) -> None:
                super().__init__()
                self.layer_idx = li
                self.n_heads, self.qk_head_dim, self.v_head_dim = H_gdp, Dk_gdp, Dv_gdp
                self.conv_kernel_size, self.num_householder = W_conv, P_gdp
                self.decay_lower_bound, self.rms_norm_eps = -5.0, 1e-5
                self.d_q = H_gdp * Dk_gdp
                self.d_k = H_gdp * P_gdp * Dk_gdp
                self.d_v = H_gdp * P_gdp * Dv_gdp
                self.d_o = H_gdp * Dv_gdp
                self.q_proj = nn.Linear(D, self.d_q, bias=False)
                self.k_proj = nn.Linear(D, self.d_k, bias=False)
                self.v_proj = nn.Linear(D, self.d_v, bias=False)
                self.o_gate_proj = nn.Linear(D, self.d_o, bias=False)
                self.decay_proj = nn.Linear(D, H_gdp, bias=False)
                self.beta_proj = nn.Linear(D, H_gdp * P_gdp, bias=False)
                self.q_conv1d = nn.Parameter(torch.randn(self.d_q, W_conv) * 0.1)
                self.k_conv1d = nn.Parameter(torch.randn(self.d_k, W_conv) * 0.1)
                self.v_conv1d = nn.Parameter(torch.randn(self.d_v, W_conv) * 0.1)
                self.A_log = nn.Parameter(torch.zeros(H_gdp))
                self.dt_bias = nn.Parameter(torch.zeros(H_gdp))
                self.o_norm = nn.Parameter(torch.ones(self.d_o))
                self.o_proj = nn.Linear(self.d_o, D, bias=False)

            def _causal_conv1d_silu(self, q0, k0, v0, pkv):
                bsz, seq_len, _ = q0.shape
                qkv = torch.cat([q0, k0, v0], dim=-1)
                w_conv = torch.cat([self.q_conv1d, self.k_conv1d, self.v_conv1d], dim=0)
                d_tot = qkv.shape[-1]
                pad = W_conv - 1
                x_ch = qkv.transpose(1, 2)
                cs = pkv.conv_states[self.layer_idx] if (pkv is not None and pkv.conv_states[self.layer_idx] is not None) else x_ch.new_zeros((bsz, d_tot, pad))
                x_full = torch.cat([cs, x_ch], dim=-1)
                if pkv is not None:
                    pkv.conv_states[self.layer_idx] = x_full[:, :, -pad:].contiguous()
                if seq_len == 1:
                    out = (x_full.float() * w_conv.float().unsqueeze(0)).sum(dim=-1, keepdim=True).to(x_full.dtype)
                else:
                    out = F.conv1d(x_full, w_conv.unsqueeze(1), bias=None, stride=1, padding=0, groups=d_tot)
                out = F.silu(out).transpose(1, 2)
                return torch.split(out, [self.d_q, self.d_k, self.d_v], dim=-1)

            def forward(self, hidden_states, past_key_values=None):
                raise RuntimeError("Should be patched by install_nemochonk_patches")

        class _SparseMQA(nn.Module):
            def __init__(self, li: int) -> None:
                super().__init__()
                self.layer_idx = li
                self.hidden_size, self.num_heads, self.num_kv_heads, self.head_dim = D, n_q, n_kv, hd
                self.scale = hd ** -0.5
                self.dsa_topk, self.dsa_n_heads, self.dsa_head_dim, self.dsa_norm_eps = 2048, dsa_h, dsa_d, 1e-5
                self.dsa_weight_scale = (dsa_d * dsa_h) ** -0.5
                self.q_proj = nn.Linear(D, n_q * hd, bias=False)
                self.k_proj = nn.Linear(D, n_kv * hd, bias=False)
                self.v_proj = nn.Linear(D, n_kv * hd, bias=False)
                self.o_proj = nn.Linear(n_q * hd, D, bias=False)
                self.indexer_q_input_norm = nn.LayerNorm(D, eps=1e-5)
                self.indexer_wq_b = nn.Linear(D, dsa_h * dsa_d, bias=False)
                self.indexer_wk = nn.Linear(D, dsa_d, bias=False)
                self.indexer_k_norm = nn.LayerNorm(dsa_d, eps=1e-5)
                self.indexer_weights_proj = nn.Linear(D, dsa_h, bias=False)

            def forward(self, hidden_states, attention_mask=None, past_key_values=None):
                bsz, seq_len, _ = hidden_states.shape
                dt = hidden_states.dtype
                q = self.q_proj(hidden_states).view(bsz, seq_len, n_q, hd).transpose(1, 2)
                k = self.k_proj(hidden_states).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
                v = self.v_proj(hidden_states).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
                ki = F.layer_norm(self.indexer_wk(hidden_states).float(), (dsa_d,), self.indexer_k_norm.weight.float(), self.indexer_k_norm.bias.float(), 1e-5).to(dt)
                past_len = int(past_key_values.key_cache[self.layer_idx].shape[2]) if (past_key_values is not None and past_key_values.key_cache[self.layer_idx] is not None) else 0
                k_all, v_all, _ = past_key_values.update_kv(k, v, ki, self.layer_idx)
                kv_len = k_all.shape[2]
                q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device)[:, None]
                k_pos = torch.arange(kv_len, device=hidden_states.device)[None, :]
                allowed = (k_pos <= q_pos).unsqueeze(0)
                k_exp = k_all.expand(-1, n_q, -1, -1)
                v_exp = v_all.expand(-1, n_q, -1, -1)
                bias = torch.zeros((bsz, 1, seq_len, kv_len), dtype=q.dtype, device=q.device)
                bias.masked_fill_(~allowed.unsqueeze(1), torch.finfo(q.dtype).min)
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=bias, scale=self.scale)
                return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, n_q * hd))

        class NemoChonkShortcutMoE(nn.Module):
            def __init__(self, moe_experts: SparseMoETLBExperts) -> None:
                super().__init__()
                self.hidden_size, self.num_experts, self.top_k = D, E, K
                self.routed_scale, self.expert_latent_dim, self.clamp_scale = 1.0, d_lat, 16.0
                self.router_bias_space = "score"
                self.shortcut_moe_reader = _WReader()
                self.shortcut_moe_pre_norm = _RMSNorm(D)
                self.gate = nn.Linear(D, E, bias=False)
                self.router_biases = nn.Parameter(torch.zeros(E, dtype=torch.float32))
                self.routed_expert_down_proj = nn.Linear(D, d_lat, bias=False)
                self.routed_expert_norm = _RMSNorm(d_lat)
                self.routed_expert_up_proj = nn.Linear(d_lat, D, bias=False)
                self.shared_w1 = nn.Linear(D, d_ffn, bias=False)
                self.shared_w2 = nn.Linear(d_ffn, D, bias=False)
                self.experts = moe_experts

        class _DenseFFN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = nn.Linear(D, d_ffn, bias=False)
                self.w2 = nn.Linear(d_ffn, D, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                c = 16.0 * torch.tanh(self.w1(x).float() / 16.0)
                return self.w2(F.relu(c).pow(2).to(x.dtype))

        class _Layer(nn.Module):
            def __init__(self, li: int, mtype: str, ftype: str, moe_experts=None) -> None:
                super().__init__()
                self.layer_idx, self.mixer_type, self.ffn_type = li, mtype, ftype
                self.attention_connection = _WConn()
                self.attention_norm = _RMSNorm(D)
                self.mixer = NemoChonkGDP(li) if mtype == "gdp" else _SparseMQA(li)
                self.ffn_connection = _WConn()
                self.ffn_norm = _RMSNorm(D)
                self.ffn = NemoChonkShortcutMoE(moe_experts) if ftype == "moe" else _DenseFFN()

            def forward(self, streams, attention_mask=None, past_key_values=None):
                st_pre = streams
                x_mix = self.attention_norm(self.attention_connection.reader(st_pre))
                u_mix = self.mixer(x_mix, past_key_values=past_key_values) if self.mixer_type == "gdp" else self.mixer(x_mix, attention_mask=attention_mask, past_key_values=past_key_values)
                st_mid = self.attention_connection.writer(st_pre, u_mix)
                x_ffn = self.ffn_norm(self.ffn_connection.reader(st_mid))
                u_ffn = self.ffn(st_pre, x_ffn) if self.ffn_type == "moe" else self.ffn(x_ffn)
                return self.ffn_connection.writer(st_mid, u_ffn)

        class _TextCfg:
            num_hidden_layers = 2
            hidden_size = D
            wide_residual_num_streams = S
            residual_in_fp32 = True
            unemb_logits_in_fp32 = True

        class _TextModel(nn.Module):
            def __init__(self, moe_experts) -> None:
                super().__init__()
                self.config = _TextCfg()
                self.embed_tokens = nn.Embedding(V, D)
                self.layers = nn.ModuleList([_Layer(0, "gdp", "moe", moe_experts), _Layer(1, "sparse_mqa", "dense")])
                self.wide_residual_readout = _WReader()
                self.norm = _RMSNorm(D)

            def forward(self, input_ids, past_key_values=None):
                emb = self.embed_tokens(input_ids)
                st = emb.float().unsqueeze(2).expand(1, emb.shape[1], S, D).contiguous()
                for lyr in self.layers:
                    st = lyr(st, past_key_values=past_key_values)
                h = self.norm(self.wide_residual_readout(st))
                if past_key_values is not None:
                    past_key_values._seen_tokens += int(input_ids.shape[1])
                return h

        class NemoChonkForConditionalGeneration(nn.Module):
            def __init__(self, moe_experts) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = _TextModel(moe_experts)
                self.lm_head = nn.Linear(D, V, bias=False)

        w1 = torch.randn((E, d_ffn, d_lat), device=dev, dtype=dtype) * 0.05
        w2 = torch.randn((E, d_lat, d_ffn), device=dev, dtype=dtype) * 0.05
        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            w1, w2, group_size=64, compute_device="cuda:0", expert_chunk_size=4, is_gated=False
        )
        lut_pool = SharedQuantLUTPool(device=dev, dtype=dtype)
        moe_exp = SparseMoETLBExperts(
            num_experts=E, d_model=d_lat, d_ffn=d_ffn, layout=layout,
            host_expert_pages=pages_cpu, lut_pool=lut_pool, act_fn=NemoChonkClampedRelu2(16.0),
            device=dev, tlb_slots=4, mode="vm_paged", use_fused_kernels=True, l1_bits=3,
        )
        moe_exp.tlb_cache.configure_l2_zero_copy(l2_slots=4, lut_uint4=lut_pool.lut_uint4)

        model = NemoChonkForConditionalGeneration(moe_exp).to(device=dev, dtype=dtype)
        # Keep router_biases in float32 & install NemoChonk patches
        model.model.language_model.layers[0].ffn.router_biases.data = model.model.language_model.layers[0].ffn.router_biases.data.float()
        install_nemochonk_patches(model)
        model.eval()

        runner = NemoChonkGraphDecodeRunner(model, {0: moe_exp}, device=dev, max_m=6)
        self.assertTrue(runner.is_supported)
        self.assertEqual(runner.active_graph_mode, "full_graph")

        prompt = torch.tensor([[1, 5, 12, 23, 7, 9]], dtype=torch.long, device=dev)
        pkv_g = _MiniCache(model.model.language_model.config)
        pkv_e = _MiniCache(model.model.language_model.config)
        with torch.no_grad():
            _ = model.model.language_model(prompt, past_key_values=pkv_g)
            _ = model.model.language_model(prompt, past_key_values=pkv_e)

            self.assertTrue(runner.bind_prefill_cache(pkv_g, seq_len=6, max_total_len=256, min_init_cap=4096))
            runner.ensure_captured([1, 4])

            # 1. Verify M=1 graph decode vs eager
            tok_m1 = [14]
            preds_g1, h_g1, logits_g1 = runner.step(tok_m1, return_logits=True)
            runner.finalize_step(1, 1)

            h_e1 = model.model.language_model(torch.tensor([tok_m1], device=dev), past_key_values=pkv_e)
            logits_e1 = model.lm_head(h_e1).float()
            assert logits_g1 is not None
            cos_m1 = F.cosine_similarity(logits_g1.flatten(), logits_e1.flatten(), dim=0).item()
            self.assertGreater(cos_m1, 0.9999, f"M=1 graph vs eager logits cos={cos_m1:.6f}")
            self.assertEqual(preds_g1, logits_e1[0].argmax(dim=-1).tolist())

            # 2. Verify M=4 speculative step with rollback (accept 2 of 4), followed by M=1!
            spec_toks = [3, 19, 41, 2]
            preds_g4, _, logits_g4 = runner.step(spec_toks, return_logits=True)
            runner.finalize_step(4, 2)  # rollback last 2 speculative tokens!
            self.assertEqual(runner.cur_seq_len, 9)

            # Eager reference runs ONLY the 2 accepted tokens [3, 19], then follow-up token [27]
            _ = model.model.language_model(torch.tensor([[3, 19]], device=dev), past_key_values=pkv_e)
            h_e_after = model.model.language_model(torch.tensor([[27]], device=dev), past_key_values=pkv_e)
            logits_e_after = model.lm_head(h_e_after).float()

            preds_g_after, _, logits_g_after = runner.step([27], return_logits=True)
            runner.finalize_step(1, 1)
            assert logits_g_after is not None
            cos_after = F.cosine_similarity(logits_g_after.flatten(), logits_e_after.flatten(), dim=0).item()
            self.assertGreater(cos_after, 0.9995, f"Post-rollback graph vs eager logits cos={cos_after:.6f}")
            self.assertEqual(preds_g_after, logits_e_after[0].argmax(dim=-1).tolist())

            # 3. Verify CPU cache export
            self.assertTrue(runner.can_export_cache_to_cpu())
            exp_pkv = runner.export_cache_to_cpu()
            self.assertIsNotNone(exp_pkv)
            self.assertEqual(exp_pkv._seen_tokens, 10)
            self.assertEqual(exp_pkv.key_cache[1].shape[2], 10)
            runner.release()


if __name__ == "__main__":
    unittest.main()
