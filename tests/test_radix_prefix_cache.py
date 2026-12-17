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


if __name__ == "__main__":
    unittest.main()
