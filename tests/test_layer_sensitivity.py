"""Unit tests for per-layer sensitivity-aware MoE L1 bit allocation and calibration."""

from __future__ import annotations

import os
import tempfile
import unittest

import torch

from runtime.layer_sensitivity import (
    ENV_L1_MIXED_Q2_LAYERS,
    ENV_L1_MIXED_Q4_LAYERS,
    SENSITIVITY_PROFILE_FILENAME,
    default_heuristic_layer_ranking,
    format_mixed_l1_summary,
    load_layer_sensitivity_profile,
    measure_bf16_chunk_cosine_sensitivity,
    resolve_layer_l1_bits,
    save_layer_sensitivity_profile,
)
from runtime.moe_expert_tlb import (
    ContiguousExpertPageLayout,
    GPUExpertTLBCache,
    SparseMoETLBExperts,
    quantize_pack_moe_experts_uint4,
)
from runtime.quant_linear_phase_c import SharedQuantLUTPool
from tensormmu.cli import build_parser


class TestLayerSensitivity(unittest.TestCase):
    def test_resolve_uniform_default_respects_env(self) -> None:
        prev_bits = os.environ.get("TMMU_L1_BITS")
        prev_mixed = os.environ.get(ENV_L1_MIXED_Q4_LAYERS)
        try:
            os.environ["TMMU_L1_BITS"] = "3"
            os.environ.pop(ENV_L1_MIXED_Q4_LAYERS, None)
            bits = resolve_layer_l1_bits(None, range(8))
            self.assertEqual(bits, {i: 3 for i in range(8)})

            os.environ["TMMU_L1_BITS"] = "4"
            bits4 = resolve_layer_l1_bits(None, range(8), spec="none")
            self.assertEqual(bits4, {i: 4 for i in range(8)})
        finally:
            if prev_bits is None:
                os.environ.pop("TMMU_L1_BITS", None)
            else:
                os.environ["TMMU_L1_BITS"] = prev_bits
            if prev_mixed is None:
                os.environ.pop(ENV_L1_MIXED_Q4_LAYERS, None)
            else:
                os.environ[ENV_L1_MIXED_Q4_LAYERS] = prev_mixed

    def test_resolve_explicit_ranges(self) -> None:
        bits = resolve_layer_l1_bits(None, range(40), default_l1_bits=3, spec="0-3,36-39")
        q4 = sorted(k for k, v in bits.items() if v == 4)
        q3 = sorted(k for k, v in bits.items() if v == 3)
        self.assertEqual(q4, [0, 1, 2, 3, 36, 37, 38, 39])
        self.assertEqual(len(q3), 32)

    def test_resolve_uses_sensitivity_profile_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            profile = {
                "format_version": "tmmu_layer_sensitivity_v1",
                "metric": "kl_div",
                "ranked_layers": [17, 0, 39, 5, 12, 1, 2, 3],
                "recommended_q4_layers": [0, 17, 39],
                "layers": {
                    "17": {"kl_div": 0.05},
                    "0": {"kl_div": 0.04},
                    "39": {"kl_div": 0.03},
                },
            }
            path = save_layer_sensitivity_profile(tmpdir, profile)
            self.assertEqual(os.path.basename(path), SENSITIVITY_PROFILE_FILENAME)
            self.assertIsNotNone(load_layer_sensitivity_profile(tmpdir))

            auto_bits = resolve_layer_l1_bits(tmpdir, range(40), default_l1_bits=3, spec="auto")
            self.assertEqual(sorted(k for k, v in auto_bits.items() if v == 4), [0, 17, 39])

            top5_bits = resolve_layer_l1_bits(tmpdir, range(40), default_l1_bits=3, spec="top:5")
            self.assertEqual(sorted(k for k, v in top5_bits.items() if v == 4), [0, 5, 12, 17, 39])

            num_bits = resolve_layer_l1_bits(tmpdir, range(40), default_l1_bits=3, spec="4")
            self.assertEqual(sorted(k for k, v in num_bits.items() if v == 4), [0, 5, 17, 39])

    def test_heuristic_prioritizes_boundaries_and_full_attention(self) -> None:
        layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(16)]
        ranked = default_heuristic_layer_ranking(range(16), layer_types=layer_types)
        self.assertEqual(len(ranked), 16)
        self.assertEqual(set(ranked), set(range(16)))
        self.assertEqual(set(ranked[:4]), {0, 1, 14, 15})
        self.assertIn(7, ranked[:10])
        self.assertIn(11, ranked[:10])

    def test_invalid_spec_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_layer_l1_bits(None, range(8), default_l1_bits=3, spec="invalid_xyz")

    def test_format_mixed_l1_summary(self) -> None:
        self.assertIn("uniform UINT3", format_mixed_l1_summary({0: 3, 1: 3}))
        self.assertIn("uniform UINT4", format_mixed_l1_summary({0: 4, 1: 4}))
        s = format_mixed_l1_summary({0: 4, 1: 3, 2: 3, 3: 4})
        self.assertIn("2 layers UINT4 [0, 3]", s)
        self.assertIn("2 layers UINT3+RHT64", s)

    def test_per_layer_l1_bits_override_and_reconfigure_cpu(self) -> None:
        num_experts = 4
        d_model = 2048
        d_ffn = 512
        layout = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64)
        host_pages = torch.zeros((num_experts, layout.page_bytes), dtype=torch.uint8)
        dev = torch.device("cpu")

        cache_q4 = GPUExpertTLBCache(
            num_experts=num_experts,
            tlb_slots=2,
            layout=layout,
            host_expert_pages=host_pages,
            device=dev,
            l1_bits=4,
        )
        cache_q3 = GPUExpertTLBCache(
            num_experts=num_experts,
            tlb_slots=2,
            layout=layout,
            host_expert_pages=host_pages,
            device=dev,
            l1_bits=3,
        )
        self.assertEqual(cache_q4.l1_bits, 4)
        self.assertEqual(cache_q3.l1_bits, 3)
        self.assertLess(cache_q3.l1_page_bytes, cache_q4.l1_page_bytes)
        self.assertEqual(cache_q4.tlb_pages.shape, (2, cache_q4.l1_page_bytes))
        self.assertEqual(cache_q3.tlb_pages.shape, (2, cache_q3.l1_page_bytes))

        lut_pool = SharedQuantLUTPool(dev)
        moe = SparseMoETLBExperts(
            num_experts=num_experts,
            d_model=d_model,
            d_ffn=d_ffn,
            layout=layout,
            host_expert_pages=host_pages,
            lut_pool=lut_pool,
            act_fn=torch.nn.SiLU(),
            device=dev,
            tlb_slots=2,
            mode="vm_paged",
            use_fused_kernels=False,
            l1_bits=4,
        )
        v0 = moe.tlb_cache.layout_version
        self.assertEqual(moe.tlb_cache.l1_bits, 4)

        moe.reconfigure_l1_bits(3)
        v1 = moe.tlb_cache.layout_version
        self.assertEqual(moe.tlb_cache.l1_bits, 3)
        self.assertEqual(moe.tlb_cache.l1_page_bytes, cache_q3.l1_page_bytes)
        self.assertEqual(moe.tlb_cache.tlb_pages.shape, (2, cache_q3.l1_page_bytes))
        self.assertGreater(v1, v0)

        moe.reconfigure_l1_bits(4)
        self.assertEqual(moe.tlb_cache.l1_bits, 4)
        self.assertEqual(moe.tlb_cache.l1_page_bytes, cache_q4.l1_page_bytes)
        self.assertEqual(moe.tlb_cache.tlb_pages.shape, (2, cache_q4.l1_page_bytes))
        self.assertGreater(moe.tlb_cache.layout_version, v1)

    def test_cli_parser_sensitivity_flags_and_subcommand(self) -> None:
        parser = build_parser()

        args_cal = parser.parse_args(
            ["calibrate-sensitivity", "checkpoints/Qwen4-35B-A3B.tmmu", "--samples", "12", "--q4-layers", "10"]
        )
        self.assertEqual(args_cal.subcommand, "calibrate-sensitivity")
        self.assertEqual(args_cal.samples, 12)
        self.assertEqual(args_cal.q4_layers, 10)

        args_srv = parser.parse_args(["serve", "--model", "Qwen/Qwen4-35B-A3B", "--l1-mixed-q4-layers", "auto"])
        self.assertEqual(args_srv.l1_mixed_q4_layers, "auto")

        args_chk = parser.parse_args(
            ["check", "Qwen/Qwen4-35B-A3B", "--l1-mixed-q4-layers", "0-3,36-39", "--l1-mixed-q2-layers", "cos:0.98"]
        )
        self.assertEqual(args_chk.l1_mixed_q4_layers, "0-3,36-39")
        self.assertEqual(args_chk.l1_mixed_q2_layers, "cos:0.98")

    def test_three_tier_2_3_4_bit_resolution_and_cos_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            profile = {
                "format_version": "tmmu_layer_sensitivity_v1",
                "metric": "bf16_weighted_cos",
                "ranked_layers": [0, 7, 1, 6, 2, 5, 3, 4],
                "recommended_q4_layers": [0, 7],
                "recommended_q2_layers": [3, 4],
                "layers": {
                    "0": {"cos_q4": 0.996, "cos_q3": 0.980, "cos_q2": 0.910, "score": 0.020},
                    "7": {"cos_q4": 0.996, "cos_q3": 0.982, "cos_q2": 0.920, "score": 0.018},
                    "1": {"cos_q4": 0.997, "cos_q3": 0.988, "cos_q2": 0.945, "score": 0.012},
                    "6": {"cos_q4": 0.997, "cos_q3": 0.989, "cos_q2": 0.950, "score": 0.011},
                    "2": {"cos_q4": 0.998, "cos_q3": 0.992, "cos_q2": 0.965, "score": 0.008},
                    "5": {"cos_q4": 0.998, "cos_q3": 0.993, "cos_q2": 0.970, "score": 0.007},
                    "3": {"cos_q4": 0.999, "cos_q3": 0.995, "cos_q2": 0.982, "score": 0.005},
                    "4": {"cos_q4": 0.999, "cos_q3": 0.996, "cos_q2": 0.986, "score": 0.004},
                },
            }
            save_layer_sensitivity_profile(tmpdir, profile)

            bits_auto = resolve_layer_l1_bits(tmpdir, range(8), default_l1_bits=3, spec="auto", q2_spec="auto")
            self.assertEqual(bits_auto, {0: 4, 1: 3, 2: 3, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4})
            summary = format_mixed_l1_summary(bits_auto)
            self.assertIn("2 layers UINT4 [0, 7]", summary)
            self.assertIn("4 layers UINT3+RHT64", summary)
            self.assertIn("2 layers UINT2+RHT64 [3, 4]", summary)

            bits_cos = resolve_layer_l1_bits(tmpdir, range(8), default_l1_bits=3, spec="top:2", q2_spec="cos:0.97")
            self.assertEqual(bits_cos, {0: 4, 1: 3, 2: 3, 3: 2, 4: 2, 5: 2, 6: 3, 7: 4})

            # Q4 always takes precedence over Q2
            bits_prec = resolve_layer_l1_bits(tmpdir, range(8), default_l1_bits=3, spec="0-2", q2_spec="0-4")
            self.assertEqual(bits_prec[0], 4)
            self.assertEqual(bits_prec[2], 4)
            self.assertEqual(bits_prec[3], 2)
            self.assertEqual(bits_prec[4], 2)

    def test_bf16_chunk_cosine_sensitivity_hierarchy(self) -> None:
        torch.manual_seed(42)
        E, I, D = 4, 128, 256
        w_gu = torch.randn((E, 2 * I, D), dtype=torch.bfloat16) * 0.05
        w_dn = torch.randn((E, D, I), dtype=torch.bfloat16) * 0.05
        x_ms = torch.rand((D,), dtype=torch.float32) + 0.1

        cq4, cq3, cq2 = measure_bf16_chunk_cosine_sensitivity(w_gu, w_dn, input_salience_ms=x_ms, group_size=64)
        self.assertEqual(tuple(cq4.shape), (E,))
        self.assertTrue(bool((cq4 > cq3).all()))
        self.assertTrue(bool((cq3 > cq2).all()))
        self.assertGreater(float(cq4.mean()), 0.99)
        self.assertGreater(float(cq3.mean()), 0.96)
        self.assertGreater(float(cq2.mean()), 0.85)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU for NVRTC UINT2 verification")
    def test_cuda_uint2_rht64_nvrtc_decode_and_prefill(self) -> None:
        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        E, D, I, K = 4, 2048, 512, 2
        w_gu = (torch.randn((E, 2 * I, D), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
        w_dn = (torch.randn((E, D, I), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            gate_up_weight=w_gu,
            down_weight=w_dn,
            group_size=64,
            compute_device="cuda:0",
            expert_chunk_size=E,
        )
        lut_pool = SharedQuantLUTPool(dev)

        def _bf16_ref(x_in: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            T = x_in.shape[0]
            out = torch.zeros((T, D), device=dev, dtype=torch.float32)
            for t in range(T):
                xt = x_in[t].float()
                for ki in range(K):
                    e = int(idx[t, ki].item())
                    gu = torch.mv(w_gu[e].float(), xt)
                    g, u = gu[:I], gu[I:]
                    inter = torch.nn.functional.silu(g) * u * float(w[t, ki].item())
                    out[t] += torch.mv(w_dn[e].float(), inter)
            return out

        outputs_by_bits = {}
        for bits in (4, 3, 2):
            moe = SparseMoETLBExperts(
                num_experts=E,
                d_model=D,
                d_ffn=I,
                layout=layout,
                host_expert_pages=pages_cpu,
                lut_pool=lut_pool,
                act_fn=torch.nn.SiLU(),
                device=dev,
                tlb_slots=E,
                mode="all_resident",
                use_fused_kernels=True,
                l1_bits=bits,
            )
            self.assertEqual(moe.tlb_cache.l1_bits, bits)
            if bits in (2, 3):
                self.assertTrue(moe.tlb_cache.rht64_enabled)

            # Decode T=1, T=4 and Prefill T=16
            x1 = torch.randn((1, D), device=dev, dtype=torch.bfloat16) * 0.5
            idx1 = torch.tensor([[0, 2]], device=dev, dtype=torch.int64)
            w1 = torch.tensor([[0.6, 0.4]], device=dev, dtype=torch.float32)
            y1 = moe(x1, idx1, w1)
            self.assertTrue(torch.isfinite(y1).all())

            x4 = torch.randn((4, D), device=dev, dtype=torch.bfloat16) * 0.5
            idx4 = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]], device=dev, dtype=torch.int64)
            w4 = torch.full((4, 2), 0.5, device=dev, dtype=torch.float32)
            y4 = moe(x4, idx4, w4)
            self.assertTrue(torch.isfinite(y4).all())

            x16 = torch.randn((16, D), device=dev, dtype=torch.bfloat16) * 0.5
            idx16 = torch.randint(0, E, (16, 2), device=dev, dtype=torch.int64)
            w16 = torch.full((16, 2), 0.5, device=dev, dtype=torch.float32)
            y16 = moe(x16, idx16, w16)
            self.assertTrue(torch.isfinite(y16).all())

            # Compare decode T=4 and prefill T=16 against exact BF16 reference
            if bits == 4:
                x4_fixed, idx4_fixed, w4_fixed = x4, idx4, w4
                ref4 = _bf16_ref(x4_fixed, idx4_fixed, w4_fixed)
                x16_fixed, idx16_fixed, w16_fixed = x16, idx16, w16
                ref16 = _bf16_ref(x16_fixed, idx16_fixed, w16_fixed)
            y4_cmp = moe(x4_fixed, idx4_fixed, w4_fixed).float()
            y16_cmp = moe(x16_fixed, idx16_fixed, w16_fixed).float()
            cos4 = float(torch.nn.functional.cosine_similarity(y4_cmp.reshape(-1), ref4.reshape(-1), dim=0).item())
            cos16 = float(torch.nn.functional.cosine_similarity(y16_cmp.reshape(-1), ref16.reshape(-1), dim=0).item())
            outputs_by_bits[bits] = (cos4, cos16)
            if bits == 2:
                # Verify decode (dp4a + RHT64) and prefill (dequant + RHT64 + TC bmm) match on identical inputs!
                x_rep = x4_fixed.repeat(4, 1)
                idx_rep = idx4_fixed.repeat(4, 1)
                w_rep = w4_fixed.repeat(4, 1)
                y_prefill_same = moe(x_rep, idx_rep, w_rep)[:4].float()
                cos_dec_pre = float(
                    torch.nn.functional.cosine_similarity(y4_cmp.reshape(-1), y_prefill_same.reshape(-1), dim=0).item()
                )
                self.assertGreater(cos_dec_pre, 0.999)

        # Verify numerical fidelity hierarchy on RTX 4090: UINT4 > UINT3 > UINT2
        # Note: 3 cascaded 2-bit SwiGLU matmuls (gate * up -> down) on Gaussian weights yields ~0.91^3 ~= 0.75
        self.assertGreater(outputs_by_bits[4][0], outputs_by_bits[3][0])
        self.assertGreater(outputs_by_bits[3][0], outputs_by_bits[2][0])
        self.assertGreater(outputs_by_bits[2][0], 0.70)
        self.assertGreater(outputs_by_bits[2][1], 0.70)
        # Decode (dp4a + RHT64) and Prefill (dequant + RHT64 + TC bmm) must agree closely!
        self.assertAlmostEqual(outputs_by_bits[2][0], outputs_by_bits[2][1], delta=0.03)

    def test_rare_specialist_protection_and_cold_drop_shield(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            profile = {
                "format_version": "tmmu_layer_sensitivity_v1",
                "metric": "bf16_weighted_cos",
                "ranked_layers": [0, 1, 2, 3],
                "layers": {
                    "0": {"cos_q2": 0.985, "min_expert_cos_q2": 0.900, "protected_rare_experts": [3]},
                    "1": {"cos_q2": 0.985, "min_expert_cos_q2": 0.970, "protected_rare_experts": []},
                    "2": {"cos_q2": 0.982, "min_expert_cos_q2": 0.968, "protected_rare_experts": []},
                    "3": {"cos_q2": 0.950, "min_expert_cos_q2": 0.910, "protected_rare_experts": [2]},
                },
            }
            save_layer_sensitivity_profile(tmpdir, profile)
            # Layer 0 has high average cos_q2 (0.985) but fragile rare specialist (0.900 < 0.98 - 0.03),
            # so it must be shielded from UINT2 downgrade!
            bits = resolve_layer_l1_bits(tmpdir, range(4), default_l1_bits=3, spec="none", q2_spec="cos:0.98")
            self.assertEqual(bits[0], 3)
            self.assertEqual(bits[1], 2)
            self.assertEqual(bits[2], 2)
            self.assertEqual(bits[3], 3)

        # Verify L1 seeding skips protected rare specialists and prune_cold_l3_routes shields them
        num_experts, d_model, d_ffn = 4, 2048, 512
        layout = ContiguousExpertPageLayout.compute(d_model, d_ffn, group_size=64)
        host_pages = torch.zeros((num_experts, layout.page_bytes), dtype=torch.uint8)
        dev = torch.device("cpu")
        lut_pool = SharedQuantLUTPool(dev)
        moe = SparseMoETLBExperts(
            num_experts=num_experts,
            d_model=d_model,
            d_ffn=d_ffn,
            layout=layout,
            host_expert_pages=host_pages,
            lut_pool=lut_pool,
            act_fn=torch.nn.SiLU(),
            device=dev,
            tlb_slots=2,
            mode="vm_paged",
            use_fused_kernels=False,
            l1_bits=2,
            protected_experts=[0, 3],
        )
        # Decoupled L1 (UINT2) vs L2 (lossless UINT4)
        self.assertEqual(moe.tlb_cache.l1_bits, 2)
        self.assertIsNotNone(moe.tlb_cache.l2_wina_layout)
        self.assertEqual(moe.tlb_cache.l2_wina_layout.bits, 4)
        # Protected experts [0, 3] were skipped from low-bit L1; [1, 2] were seeded into L1
        self.assertEqual(moe.tlb_cache._expert_to_slot[0], -1)
        self.assertEqual(moe.tlb_cache._expert_to_slot[3], -1)
        self.assertGreaterEqual(moe.tlb_cache._expert_to_slot[1], 0)
        self.assertGreaterEqual(moe.tlb_cache._expert_to_slot[2], 0)

        # Cold-drop must NOT drop protected expert 3 even with tiny weight (0.02 < 0.06)
        moe.cold_drop_weight = 0.06
        sel = torch.tensor([[1, 3]], dtype=torch.int64)
        w = torch.tensor([[0.98, 0.02]], dtype=torch.float32)
        new_sel, new_w = moe.prune_cold_l3_routes(sel, w)
        self.assertEqual(int(new_sel[0, 1].item()), 3)
        self.assertGreater(float(new_w[0, 1].item()), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU for decoupled L1-Q2 + L2-Q4 test")
    def test_cuda_decoupled_l1_q2_l2_q4_protected_specialists(self) -> None:
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        E, D, I = 4, 2048, 512
        w_gu = (torch.randn((E, 2 * I, D), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
        w_dn = (torch.randn((E, D, I), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
        pages_cpu, layout = quantize_pack_moe_experts_uint4(
            gate_up_weight=w_gu,
            down_weight=w_dn,
            group_size=64,
            compute_device="cuda:0",
            expert_chunk_size=E,
        )
        lut_pool = SharedQuantLUTPool(dev)
        moe = SparseMoETLBExperts(
            num_experts=E,
            d_model=D,
            d_ffn=I,
            layout=layout,
            host_expert_pages=pages_cpu,
            lut_pool=lut_pool,
            act_fn=torch.nn.SiLU(),
            device=dev,
            tlb_slots=2,
            mode="vm_paged",
            use_fused_kernels=True,
            l1_bits=2,
            protected_experts=[2, 3],
        )
        mapped = moe.tlb_cache.configure_l2_zero_copy(2, wina_keep_ratio=1.0)
        self.assertEqual(mapped, 2)
        # Protected rare specialists [2, 3] are in lossless UINT4 L2 (`slot <= -2`), [0, 1] in UINT2 L1 (`slot >= 0`)
        self.assertGreaterEqual(int(moe.tlb_cache._cpu_slot_map[0].item()), 0)
        self.assertGreaterEqual(int(moe.tlb_cache._cpu_slot_map[1].item()), 0)
        self.assertLessEqual(int(moe.tlb_cache._cpu_slot_map[2].item()), -2)
        self.assertLessEqual(int(moe.tlb_cache._cpu_slot_map[3].item()), -2)

        # Mixed decode (T=2) AND prefill (T=16) hitting BOTH UINT2 L1 (experts 0,1) and lossless UINT4 L2 (experts 2,3)
        x = torch.randn((2, D), device=dev, dtype=torch.bfloat16) * 0.5
        idx = torch.tensor([[0, 2], [1, 3]], device=dev, dtype=torch.int64)
        w = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device=dev, dtype=torch.float32)
        y = moe(x, idx, w)
        self.assertEqual(tuple(y.shape), (2, D))
        self.assertTrue(torch.isfinite(y).all())

        x16 = torch.randn((16, D), device=dev, dtype=torch.bfloat16) * 0.5
        idx16 = torch.tensor([[0, 2], [1, 3]] * 8, device=dev, dtype=torch.int64)
        w16 = torch.full((16, 2), 0.5, device=dev, dtype=torch.float32)
        y16 = moe(x16, idx16, w16)
        self.assertEqual(tuple(y16.shape), (16, D))
        self.assertTrue(torch.isfinite(y16).all())
        moe.tlb_cache.release_l2_cache()

    def test_assess_manifest_fit_mixed_l1_bits(self) -> None:
        from tensormmu.hardware_safety import _assess_manifest_fit

        manifest = {
            "format_version": "nvm_moe_v1",
            "compiled_layer_indices": [0, 1, 2, 3],
            "num_total_layers": 4,
            "expert_group_size": 64,
            "layers": {
                str(i): {"num_experts": 16, "d_model": 2048, "d_ffn": 512} for i in range(4)
            },
        }
        raw_cfg = {"hidden_size": 2048, "moe_intermediate_size": 512, "num_experts": 16, "num_experts_per_tok": 4}
        fit = _assess_manifest_fit(
            manifest=manifest,
            raw_cfg=raw_cfg,
            model_label="test-moe",
            disk_path=os.getcwd(),
            device="cpu",
            cart_dir=None,
        )
        self.assertIsNotNone(fit)


if __name__ == "__main__":
    unittest.main()
