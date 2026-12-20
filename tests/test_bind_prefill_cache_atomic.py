"""Regression tests for atomic `bind_prefill_cache(..., evict_source=True)` and KV skeleton safety.

Reproduces the Gemma 4 26B-A4B RTX 5060 Ti bug where a partial VMM mapping failure mid-way through
`bind_prefill_cache(..., evict_source=True)` left earlier `DynamicLayer` entries with `keys=None`
and `is_initialized=True`, causing eager decode fallback to crash in `transformers/cache_utils.py:148`
(`AttributeError: 'NoneType' object has no attribute 'numel'`).
"""

from types import SimpleNamespace
from typing import Any, List

import torch

from runtime.cuda_graph_decode import CUDAGraphDecodeRunner


class _FakeDynamicLayer:
    """Mimics `transformers.cache_utils.DynamicLayer` (`get_seq_length` checks `is_initialized` + `keys.numel()`)."""

    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys: Any = k
        self.values: Any = v
        self.is_initialized: bool = True

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys.numel() == 0:
            return 0
        return int(self.keys.shape[-2])


class _FakeDynamicCache:
    def __init__(self, layers: List[_FakeDynamicLayer]) -> None:
        self.layers = layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.layers[layer_idx].get_seq_length()


class _FakeVMMSlab:
    def __init__(self, shape: tuple[int, ...], *, fail_on_map: bool = False) -> None:
        self.tensor = torch.zeros(shape, dtype=torch.bfloat16)
        self.virtual_seq_cap = shape[2]
        self.mapped_seq_cap = 0
        self._fail_on_map = fail_on_map

    def ensure_mapped_tokens(self, needed_tokens: int) -> bool:
        if self._fail_on_map:
            return False
        self.mapped_seq_cap = max(self.mapped_seq_cap, int(needed_tokens))
        return True


def _make_stub_runner(num_layers: int, *, fail_layer: int | None = None, vmm_enabled: bool = True) -> CUDAGraphDecodeRunner:
    runner = CUDAGraphDecodeRunner.__new__(CUDAGraphDecodeRunner)
    runner.device = torch.device("cpu")
    runner.is_supported = True
    runner.num_layers = num_layers
    runner.layers = [SimpleNamespace(self_attn=SimpleNamespace(), linear_attn=None) for _ in range(num_layers)]
    runner.kv_shared_src_layer = {}
    runner.vmm_enabled = vmm_enabled
    runner.use_int4_kv = False
    runner.use_int8_kv = False
    runner.kv_cache_dtype = "bf16"
    runner.max_seq_cap = 0
    runner.virtual_seq_cap = 8192
    runner.requested_max_total_len = 0
    runner.cur_seq_len = 0
    runner.rope_delta = 0
    runner.arch_kind = "gemma4"
    runner._k_vmm_slabs = {}
    runner._v_vmm_slabs = {}
    runner.k_bufs = {}
    runner.v_bufs = {}
    runner.k_scales = {}
    runner.v_scales = {}
    runner.qsa_block_keys = {}
    runner.max_qsa_blocks = 0
    runner.gdn_layer_indices = []
    runner.conv_slab = None
    runner.rec_slab = None
    runner.ple_layer_idx = None
    runner.ple_conv_state = None
    runner._pkv_skeleton_cpu = None
    runner.invalidate_graphs = lambda: None  # type: ignore[method-assign]
    runner._release_vmm_slabs = lambda: None  # type: ignore[method-assign]
    runner._is_compressed_qsa_layer = lambda _idx: False  # type: ignore[method-assign]

    if vmm_enabled:
        for idx in range(num_layers):
            should_fail = fail_layer is not None and idx == fail_layer
            k_sl = _FakeVMMSlab((1, 2, 8192, 64), fail_on_map=should_fail)
            v_sl = _FakeVMMSlab((1, 2, 8192, 64), fail_on_map=should_fail)
            runner._k_vmm_slabs[idx] = k_sl  # type: ignore[assignment]
            runner._v_vmm_slabs[idx] = v_sl  # type: ignore[assignment]
            runner.k_bufs[idx] = k_sl.tensor
            runner.v_bufs[idx] = v_sl.tensor
    return runner


def test_bind_prefill_cache_failure_preserves_pkv_for_eager_fallback() -> None:
    """If VMM mapping fails on a later layer, `past_key_values` must remain completely intact."""
    seq_len = 16
    pkv = _FakeDynamicCache(
        [
            _FakeDynamicLayer(
                torch.randn(1, 2, seq_len, 64, dtype=torch.bfloat16),
                torch.randn(1, 2, seq_len, 64, dtype=torch.bfloat16),
            )
            for _ in range(6)
        ]
    )
    runner = _make_stub_runner(num_layers=6, fail_layer=4, vmm_enabled=True)

    bound = runner.bind_prefill_cache(
        pkv,
        seq_len=seq_len,
        max_total_len=2048,
        evict_source=True,
    )
    assert bound is False

    # Every layer (especially earlier layers 0..3) must still have valid tensors and get_seq_length() == seq_len
    for idx in range(6):
        assert pkv.layers[idx].keys is not None, f"Layer {idx} keys were corrupted on failed bind!"
        assert pkv.layers[idx].values is not None, f"Layer {idx} values were corrupted on failed bind!"
        assert pkv.layers[idx].is_initialized is True
        assert pkv.get_seq_length(idx) == seq_len


def test_bind_prefill_cache_success_evicts_cleanly_with_is_initialized_false() -> None:
    """When `bind_prefill_cache(..., evict_source=True)` succeeds, cleared layers also reset `is_initialized=False`."""
    seq_len = 16
    pkv = _FakeDynamicCache(
        [
            _FakeDynamicLayer(
                torch.randn(1, 2, seq_len, 64, dtype=torch.bfloat16),
                torch.randn(1, 2, seq_len, 64, dtype=torch.bfloat16),
            )
            for _ in range(4)
        ]
    )
    runner = _make_stub_runner(num_layers=4, fail_layer=None, vmm_enabled=True)

    bound = runner.bind_prefill_cache(
        pkv,
        seq_len=seq_len,
        max_total_len=2048,
        evict_source=True,
    )
    assert bound is True
    for idx in range(4):
        assert pkv.layers[idx].keys is None
        assert pkv.layers[idx].values is None
        assert pkv.layers[idx].is_initialized is False
        assert pkv.get_seq_length(idx) == 0


def test_build_pkv_skeleton_cpu_resets_is_initialized_false() -> None:
    """Skeleton layers have `keys=None`/`values=None`, so `is_initialized` must be `False` until populated."""
    pkv = _FakeDynamicCache(
        [
            _FakeDynamicLayer(
                torch.randn(1, 2, 8, 64, dtype=torch.bfloat16),
                torch.randn(1, 2, 8, 64, dtype=torch.bfloat16),
            )
            for _ in range(3)
        ]
    )
    skel = CUDAGraphDecodeRunner._build_pkv_skeleton_cpu(pkv)
    for idx in range(3):
        assert skel.layers[idx].keys is None
        assert skel.layers[idx].values is None
        assert skel.layers[idx].is_initialized is False
        assert skel.get_seq_length(idx) == 0
