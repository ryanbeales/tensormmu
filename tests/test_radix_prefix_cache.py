"""Unit tests for RadixPrefixCache prefix matching, edge splitting, INT8 KV quantization, and checkpoints."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

from runtime.radix_prefix_cache import (
    RadixPrefixCache,
    compute_radix_prefill_checkpoints,
    dequantize_kv_to_device,
    quantize_kv_to_device,
)


class _DummyLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class _DummyCache:
    def __init__(self, seq_len: int, n_layers: int = 2, n_kv_heads: int = 2, head_dim: int = 16) -> None:
        self.layers = [
            _DummyLayer(
                torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16),
                torch.randn((1, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16),
            )
            for _ in range(n_layers)
        ]


class TestRadixCheckpointsAndQuantization(unittest.TestCase):
    def test_compute_radix_prefill_checkpoints_respects_pinned_and_bounds(self) -> None:
        self.assertEqual(compute_radix_prefill_checkpoints(0, 100, min_tokens=128), [])

        cps = compute_radix_prefill_checkpoints(
            start_offset=0,
            seq_len_p=1024,
            shared_prefix_len=200,
            min_tokens=128,
            base_block_tokens=256,
            max_interior_checkpoints=3,
        )
        positions = [pos for pos, _ in cps]
        self.assertIn(200, positions)
        self.assertTrue(dict(cps)[200])
        self.assertTrue(all(0 < p < 1024 for p in positions))
        self.assertEqual(positions, sorted(positions))

    def test_int8_kv_quantize_dequantize_roundtrip_cpu(self) -> None:
        torch.manual_seed(0)
        t = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
        qkv = quantize_kv_to_device(t, torch.device("cpu"))
        self.assertEqual(qkv.seq_len, 16)
        rt = dequantize_kv_to_device(qkv, torch.device("cpu"))
        self.assertEqual(rt.shape, t.shape)
        self.assertEqual(rt.dtype, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(t.float().flatten(), rt.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)


class TestRadixPrefixCache(unittest.TestCase):
    def test_insert_match_and_edge_splitting(self) -> None:
        cache = RadixPrefixCache(min_tokens=32, max_cpu_bytes=256 * 1024 * 1024, max_checkpoints=16)

        prefix_a = list(range(1, 65))  # 64 tokens
        pkv_a = _DummyCache(seq_len=64)
        h_a = torch.ones((1, 1, 16), dtype=torch.bfloat16)
        node_a = cache.insert(prefix_a, pkv_a, h_a, pinned_system=True)
        self.assertIsNotNone(node_a)

        # Exact-length prompt must NOT match (needs >= 1 token left to produce logits)
        self.assertIsNone(cache.match_prefix(prefix_a))

        # Extended prompt matches full 64-token checkpoint
        m1 = cache.match_prefix(prefix_a + [999, 1000])
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1.matched_len, 64)
        self.assertTrue(m1.pinned_system)

        # Insert a sibling that diverges at token 40 -> triggers Radix edge split
        prefix_b = list(range(1, 41)) + list(range(500, 524))  # 64 tokens
        pkv_b = _DummyCache(seq_len=64)
        h_b = torch.zeros((1, 1, 16), dtype=torch.bfloat16)
        node_b = cache.insert(prefix_b, pkv_b, h_b)
        self.assertIsNotNone(node_b)

        # Both branches remain matchable
        m_a = cache.match_prefix(prefix_a + [777])
        m_b = cache.match_prefix(prefix_b + [888])
        self.assertIsNotNone(m_a)
        self.assertIsNotNone(m_b)
        assert m_a is not None and m_b is not None
        self.assertEqual(m_a.matched_len, 64)
        self.assertEqual(m_b.matched_len, 64)

        # Multimodal negative pseudo-IDs isolate different images cleanly
        img1 = list(range(1, 41)) + [-1001] * 24
        img2 = list(range(1, 41)) + [-2002] * 24
        cache.insert(img1, _DummyCache(seq_len=64), h_a)
        self.assertIsNotNone(cache.match_prefix(img1 + [42]))
        self.assertIsNone(cache.match_prefix(img2 + [42]))

    def test_require_mtp_dflash_and_disable_env(self) -> None:
        cache = RadixPrefixCache(min_tokens=32)
        toks = list(range(100, 140))
        cache.insert(toks, _DummyCache(seq_len=40), torch.zeros((1, 1, 8), dtype=torch.bfloat16))

        self.assertIsNone(cache.match_prefix(toks + [1], require_mtp=True))
        self.assertIsNone(cache.match_prefix(toks + [1], require_dflash=True))

        with mock.patch.dict(os.environ, {"TMMU_DISABLE_PREFIX_CACHE": "1"}):
            self.assertIsNone(cache.match_prefix(toks + [1]))

        cache.clear()
        self.assertEqual(cache.num_checkpoints, 0)
        self.assertIsNone(cache.match_prefix(toks + [1]))


class TestGemma4SlidingWindowRadixAndAudioSDPA(unittest.TestCase):
    def _make_tiny_gemma4_text_config(self, attn_impl: str = "sdpa"):
        from transformers.models.gemma4 import Gemma4TextConfig

        layer_types = [
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        return Gemma4TextConfig(
            num_hidden_layers=12,
            num_kv_shared_layers=6,
            layer_types=layer_types,
            sliding_window=64,
            hidden_size=128,
            intermediate_size=256,
            hidden_size_per_layer_input=32,
            vocab_size_per_layer_input=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            global_head_dim=64,
            vocab_size=512,
            _attn_implementation=attn_impl,
        )

    def test_post_decode_export_and_multiturn_radix_restore_on_gemma4_e4b_shape(self) -> None:
        from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration
        from runtime.cuda_graph_decode import CUDAGraphDecodeRunner

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type != "cuda":
            self.skipTest("CUDA required for CUDAGraphDecodeRunner export test")

        for attn_impl in ("sdpa", "eager"):
            t_cfg = self._make_tiny_gemma4_text_config(attn_impl=attn_impl)
            cfg = Gemma4Config(text_config=t_cfg.to_dict())
            cfg._attn_implementation = attn_impl
            cfg.text_config._attn_implementation = attn_impl

            with mock.patch.dict(os.environ, {"TMMU_KV_CACHE_DTYPE": "int4"}):
                model = Gemma4ForConditionalGeneration(cfg).eval().to(device=dev, dtype=torch.bfloat16)
                runner = CUDAGraphDecodeRunner(model)
                self.assertTrue(runner.is_supported)

                # Turn 1: prefill 90 tokens (> sliding_window=64) + decode 6 tokens via runner
                torch.manual_seed(42)
                turn1_ids = torch.randint(4, 400, (1, 90), device=dev)
                with torch.no_grad():
                    out1 = model.model(input_ids=turn1_ids, use_cache=True)
                pkv1 = out1.past_key_values
                bound = runner.bind_prefill_cache(pkv1, seq_len=90, max_total_len=256, evict_source=True)
                self.assertTrue(bound)

                extra_toks = [11, 12, 13, 14, 15, 16]
                for tok in extra_toks:
                    runner.step([tok])
                    runner.finalize_step(1, 1)

                self.assertEqual(runner.cur_seq_len, 96)
                self.assertTrue(runner.can_export_cache_to_cpu())
                exported_cpu = runner.export_cache_to_cpu()
                self.assertIsNotNone(exported_cpu)

                # Exported sliding-window layers must hold `sliding_window - 1` (63), NOT `sliding_window` (64)!
                self.assertEqual(exported_cpu.layers[0].keys.seq_len, 63)
                self.assertEqual(exported_cpu.layers[0].cumulative_length, 96)
                self.assertEqual(exported_cpu.layers[2].keys.seq_len, 96)

                rc = RadixPrefixCache(min_tokens=32)
                seq1 = turn1_ids[0].tolist() + extra_toks
                rc.insert(seq1, exported_cpu, torch.zeros((1, 1, 128), dtype=torch.bfloat16))

                # Turn 2: append 38 tool-response tokens (exact `512+38=550 vs 511+38=549` analog: `64+38=102 vs 63+38=101`)
                tool_resp = torch.randint(4, 400, (1, 38), device=dev)
                seq2 = seq1 + tool_resp[0].tolist()
                hit = rc.match_prefix(seq2)
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertEqual(hit.matched_len, 96)

                pkv_restored = hit.materialize_pkv(dev)
                self.assertEqual(int(pkv_restored.layers[0].keys.shape[2]), 63)
                with torch.no_grad():
                    out2 = model.model(input_ids=tool_resp, past_key_values=pkv_restored, use_cache=True)
                self.assertEqual(tuple(out2.last_hidden_state.shape), (1, 38, 128))
                self.assertFalse(torch.isnan(out2.last_hidden_state).any().item())
                runner.release()

    def test_batched_left_padded_sliding_window_cache_matches_unbatched(self) -> None:
        from transformers.models.gemma4 import Gemma4TextModel
        from runtime.multi_agent_batcher import _stack_dynamic_caches_left_padded

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for attn_impl in ("sdpa", "eager"):
            cfg = self._make_tiny_gemma4_text_config(attn_impl=attn_impl)
            model = Gemma4TextModel(cfg).eval().to(device=dev, dtype=torch.float32)

            torch.manual_seed(7)
            ids_a = torch.randint(4, 400, (1, 100), device=dev)  # > sliding_window (64)
            ids_b = torch.randint(4, 400, (1, 40), device=dev)   # < sliding_window (64)
            step_a = torch.tensor([[55]], dtype=torch.long, device=dev)
            step_b = torch.tensor([[77]], dtype=torch.long, device=dev)

            with torch.no_grad():
                oa = model(input_ids=ids_a, use_cache=True)
                ob = model(input_ids=ids_b, use_cache=True)
                ref_a = model(input_ids=torch.cat([ids_a, step_a], dim=1), use_cache=False).last_hidden_state[:, -1:, :]
                ref_b = model(input_ids=torch.cat([ids_b, step_b], dim=1), use_cache=False).last_hidden_state[:, -1:, :]

                batched_pkv, p_max = _stack_dynamic_caches_left_padded(
                    [oa.past_key_values, ob.past_key_values], [100, 40], dev
                )
                self.assertEqual(p_max, 100)
                self.assertEqual(int(batched_pkv.layers[0].keys.shape[2]), 63)  # sw - 1

                mask = torch.ones((2, p_max + 1), dtype=torch.long, device=dev)
                mask[1, :60] = 0
                pos_ids = torch.tensor([[100], [40]], dtype=torch.long, device=dev)
                step_ab = torch.cat([step_a, step_b], dim=0)
                out_ab = model(
                    input_ids=step_ab,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    past_key_values=batched_pkv,
                    use_cache=True,
                ).last_hidden_state

            self.assertLess((out_ab[0:1] - ref_a).abs().max().item(), 1e-4)
            self.assertLess((out_ab[1:2] - ref_b).abs().max().item(), 1e-4)

    def test_eager_speculative_rollback_and_all_accept_on_sliding_window(self) -> None:
        from transformers.models.gemma4 import Gemma4TextModel
        from runtime.qwen3_next_kernels import (
            finalize_or_rollback_hybrid_cache,
            prepare_hybrid_cache_for_speculative_step,
        )
        from runtime.radix_prefix_cache import clone_cache_tree_to_device

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = self._make_tiny_gemma4_text_config(attn_impl="sdpa")
        model = Gemma4TextModel(cfg).eval().to(device=dev, dtype=torch.bfloat16)

        torch.manual_seed(99)
        prompt = torch.randint(4, 400, (1, 80), device=dev)
        with torch.no_grad():
            pkv = model(input_ids=prompt, use_cache=True).past_key_values

            # Step 1: M=4 speculative step with ALL tokens accepted (n_reject == 0 -> crop(0) must trim back to 63!)
            prepare_hybrid_cache_for_speculative_step(pkv, num_draft_tokens=3)
            step1 = torch.randint(4, 400, (1, 4), device=dev)
            pkv = model(input_ids=step1, past_key_values=pkv, use_cache=True).past_key_values
            finalize_or_rollback_hybrid_cache(pkv, total_step_tokens=4, valid_kv_added=4)
            self.assertEqual(int(pkv.layers[0].keys.shape[2]), 63)
            self.assertEqual(pkv.layers[0].cumulative_length, 84)

            # Step 2: M=4 speculative step with 2 tokens rejected (n_reject == 2 -> crop(-2) must trim back to 63!)
            prepare_hybrid_cache_for_speculative_step(pkv, num_draft_tokens=3)
            step2 = torch.randint(4, 400, (1, 4), device=dev)
            pkv = model(input_ids=step2, past_key_values=pkv, use_cache=True).past_key_values
            finalize_or_rollback_hybrid_cache(pkv, total_step_tokens=4, valid_kv_added=2)
            self.assertEqual(int(pkv.layers[0].keys.shape[2]), 63)
            self.assertEqual(pkv.layers[0].cumulative_length, 86)

            # Round-trip through RadixPrefixCache and run a 38-token Turn 2 prefill under SDPA
            rc = RadixPrefixCache(min_tokens=32)
            toks = list(range(1, 87))
            rc.insert(toks, clone_cache_tree_to_device(pkv, torch.device("cpu")), torch.zeros((1, 1, 128), dtype=torch.bfloat16))
            hit = rc.match_prefix(toks + list(range(200, 238)))
            assert hit is not None
            pkv_hit = hit.materialize_pkv(dev)
            out_next = model(input_ids=torch.randint(4, 400, (1, 38), device=dev), past_key_values=pkv_hit, use_cache=True)
            self.assertEqual(tuple(out_next.last_hidden_state.shape), (1, 38, 128))

    def test_gemma4_skeleton_keeps_audio_config_eager_when_sdpa_default(self) -> None:
        import json
        import tempfile
        from transformers.models.gemma4 import Gemma4Config
        from decompiler.nvm_serializer import _create_empty_skeleton

        cfg = Gemma4Config(
            text_config=self._make_tiny_gemma4_text_config(attn_impl="eager").to_dict(),
            vision_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "global_head_dim": 32,
            },
            audio_config={
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "output_proj_dims": 64,
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg.to_dict(), f)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TMMU_ATTN_IMPL", None)
                model, _ = _create_empty_skeleton(tmpdir, skip_multimodal=True)
            self.assertEqual(model.config.text_config._attn_implementation, "sdpa")
            self.assertEqual(model.config.vision_config._attn_implementation, "sdpa")
            self.assertEqual(model.config.audio_config._attn_implementation, "eager")


if __name__ == "__main__":
    unittest.main()
