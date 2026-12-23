"""Block-Granular Radix-Tree Prefix Cache for Hybrid Attention + Recurrent (GDN / QSA / PLE) Cartridges.

Stores deduplicated incremental attention KV slices (`INT8`, `RHT32-INT4`, or `BF16`) along compressed Radix
Trie edges in CPU RAM (`0 B` GPU VRAM) together with exact `0.0-ulp` recurrent (`GatedDeltaNet` FP32 state +
conv window), QSA indexer, Layer-1 PLE, `NativeMTP`, and `DFlash2` sliding-window KV checkpoints at:
  1. Pinned system + tool-schema prefix boundaries (`pinned_system=True`),
  2. Interior block boundaries (`256` / `512` tokens) during chunked prefill,
  3. Exact user prompt-end boundaries, and
  4. Completed assistant turn boundaries (`prompt_ids + generated_ids`) exported directly from `NVMGraphDecodeRunner`.
"""

from __future__ import annotations

import collections
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from runtime.cuda_graph_decode import (
    dequantize_kv_int4_wht_cuda,
    get_kv_cache_dtype,
    write_kv_pair_int4_wht_cuda,
)

_KV_QUANT_ATTRS = frozenset(("keys", "values", "key_cache", "value_cache"))


class _QuantizedKVTensor:
    """Symmetric per-(head, token) INT8 CPU snapshot of a 4D GQA KV tensor `[B, H_kv, L, D]`."""

    __slots__ = ("q_i8", "scale_f32", "orig_dtype")

    def __init__(self, q_i8: torch.Tensor, scale_f32: torch.Tensor, orig_dtype: torch.dtype) -> None:
        self.q_i8 = q_i8
        self.scale_f32 = scale_f32
        self.orig_dtype = orig_dtype

    @property
    def seq_len(self) -> int:
        return int(self.q_i8.shape[2])

    @property
    def nbytes(self) -> int:
        return int(
            self.q_i8.numel() * self.q_i8.element_size()
            + self.scale_f32.numel() * self.scale_f32.element_size()
        )

    def slice_seq(self, start: int, end: int) -> "_QuantizedKVTensor":
        return _QuantizedKVTensor(
            self.q_i8[:, :, start:end, :].contiguous(),
            self.scale_f32[:, :, start:end].contiguous(),
            self.orig_dtype,
        )


class _QuantizedINT4WHTKVTensor:
    """In-register `WHT32` INT4 + per-32-group BF16 CPU snapshot of a 4D GQA KV tensor `[1, H_kv, L, D]` (~3.56x smaller)."""

    __slots__ = ("q_u8", "scale_bf16", "orig_dtype")

    def __init__(self, q_u8: torch.Tensor, scale_bf16: torch.Tensor, orig_dtype: torch.dtype) -> None:
        self.q_u8 = q_u8
        self.scale_bf16 = scale_bf16
        self.orig_dtype = orig_dtype

    @property
    def seq_len(self) -> int:
        return int(self.q_u8.shape[2])

    @property
    def nbytes(self) -> int:
        return int(
            self.q_u8.numel() * self.q_u8.element_size()
            + self.scale_bf16.numel() * self.scale_bf16.element_size()
        )

    def slice_seq(self, start: int, end: int) -> "_QuantizedINT4WHTKVTensor":
        return _QuantizedINT4WHTKVTensor(
            self.q_u8[:, :, start:end, :].contiguous(),
            self.scale_bf16[:, :, start:end, :].contiguous(),
            self.orig_dtype,
        )


def quantize_kv_to_device(t: torch.Tensor, target_dev: torch.device) -> Any:
    """Quantizes a 4D BF16/FP16 KV tensor on its source device before moving INT8/INT4-WHT + scales to `target_dev`."""
    orig_dtype = t.dtype
    if (
        get_kv_cache_dtype() == "int4"
        and t.is_cuda
        and t.ndim == 4
        and int(t.shape[0]) == 1
        and int(t.shape[3]) <= 512
        and (int(t.shape[3]) % 64) == 0
    ):
        _, h_kv, seq_l, d_h = t.shape
        q_g = torch.empty((1, h_kv, seq_l, d_h // 2), dtype=torch.uint8, device=t.device)
        sc_g = torch.empty((1, h_kv, seq_l, d_h // 32), dtype=torch.bfloat16, device=t.device)
        write_kv_pair_int4_wht_cuda(t, t, q_g, q_g, sc_g, sc_g, start_pos=0)
        q_dst = q_g.clone() if q_g.device == target_dev else q_g.to(device=target_dev, copy=True)
        sc_dst = sc_g.clone() if sc_g.device == target_dev else sc_g.to(device=target_dev, copy=True)
        return _QuantizedINT4WHTKVTensor(q_dst, sc_dst, orig_dtype)

    tf = t.detach().float()
    sc = (tf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    q = torch.round(tf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    del tf
    q_dst = q.clone() if q.device == target_dev else q.to(device=target_dev, copy=True)
    sc_dst = sc.clone() if sc.device == target_dev else sc.to(device=target_dev, copy=True)
    return _QuantizedKVTensor(q_dst, sc_dst, orig_dtype)


def dequantize_kv_to_device(qkv: _QuantizedKVTensor, target_dev: torch.device) -> torch.Tensor:
    """Transfers compact INT8 + FP32 scales to `target_dev` (2x faster H2D) and dequantizes on-device."""
    q_dst = qkv.q_i8.to(device=target_dev, copy=False)
    sc_dst = qkv.scale_f32.to(device=target_dev, copy=False)
    return (q_dst.float() * sc_dst.unsqueeze(-1)).to(dtype=qkv.orig_dtype)


def clone_cache_tree_to_device(
    obj: Any,
    target_dev: torch.device,
    quantize_kv: Optional[bool] = None,
    _attr_name: str = "",
) -> Any:
    """Recursively clones a HF `DynamicCache` (GQA KV + GatedDeltaNet conv/recurrent states) between GPU and CPU RAM."""
    if quantize_kv is None:
        quantize_kv = target_dev.type == "cpu" and get_kv_cache_dtype() in ("int8", "int4")

    if obj is None or isinstance(obj, (bool, int, float, str, bytes, torch.dtype, torch.device)):
        return obj
    if isinstance(obj, _QuantizedINT4WHTKVTensor):
        if target_dev.type == "cpu":
            return _QuantizedINT4WHTKVTensor(obj.q_u8.clone(), obj.scale_bf16.clone(), obj.orig_dtype)
        return dequantize_kv_int4_wht_cuda(obj.q_u8, obj.scale_bf16, target_dev, orig_dtype=obj.orig_dtype)
    if isinstance(obj, _QuantizedKVTensor):
        if target_dev.type == "cpu":
            return _QuantizedKVTensor(obj.q_i8.clone(), obj.scale_f32.clone(), obj.orig_dtype)
        return dequantize_kv_to_device(obj, target_dev)
    if isinstance(obj, torch.Tensor):
        if (
            quantize_kv
            and _attr_name in _KV_QUANT_ATTRS
            and obj.ndim == 4
            and obj.dtype in (torch.bfloat16, torch.float16)
            and obj.numel() > 0
        ):
            return quantize_kv_to_device(obj, target_dev)
        t = obj.detach()
        return t.clone() if t.device == target_dev else t.to(device=target_dev, copy=True)
    if isinstance(obj, list):
        return [clone_cache_tree_to_device(x, target_dev, quantize_kv=quantize_kv, _attr_name=_attr_name) for x in obj]
    if isinstance(obj, tuple):
        return tuple(
            clone_cache_tree_to_device(x, target_dev, quantize_kv=quantize_kv, _attr_name=_attr_name) for x in obj
        )
    if isinstance(obj, dict):
        cloned_dict = {
            k: clone_cache_tree_to_device(
                v,
                target_dev,
                quantize_kv=quantize_kv,
                _attr_name=(k if isinstance(k, str) and k in _KV_QUANT_ATTRS else ""),
            )
            for k, v in obj.items()
        }
        if isinstance(obj, collections.defaultdict):
            return collections.defaultdict(obj.default_factory, cloned_dict)
        return cloned_dict
    if isinstance(obj, set):
        return {clone_cache_tree_to_device(x, target_dev, quantize_kv=quantize_kv, _attr_name=_attr_name) for x in obj}
    if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        cls = type(obj)
        out_obj = cls.__new__(cls)
        out_obj.__dict__ = {
            k: (
                v
                if k in ("config", "_config")
                else (
                    target_dev
                    if (k == "device" and isinstance(v, torch.device))
                    else clone_cache_tree_to_device(
                        v,
                        target_dev,
                        quantize_kv=quantize_kv,
                        _attr_name=(k if k in _KV_QUANT_ATTRS else ""),
                    )
                )
            )
            for k, v in obj.__dict__.items()
        }
        return out_obj
    return obj


def estimate_cache_tree_bytes(obj: Any) -> int:
    if isinstance(obj, (_QuantizedKVTensor, _QuantizedINT4WHTKVTensor)):
        return obj.nbytes
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (list, tuple, set)):
        return sum(estimate_cache_tree_bytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(estimate_cache_tree_bytes(v) for v in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        return sum(
            0 if k in ("config", "_config") else estimate_cache_tree_bytes(v)
            for k, v in obj.__dict__.items()
        )
    return 0


def _kv_obj_seq_len(kv_obj: Any) -> int:
    if isinstance(kv_obj, (_QuantizedKVTensor, _QuantizedINT4WHTKVTensor)):
        return kv_obj.seq_len
    if isinstance(kv_obj, torch.Tensor) and kv_obj.ndim == 4:
        return int(kv_obj.shape[2])
    return -1


def _kv_obj_slice(kv_obj: Any, start: int, end: int) -> Any:
    if isinstance(kv_obj, (_QuantizedKVTensor, _QuantizedINT4WHTKVTensor)):
        return kv_obj.slice_seq(start, end)
    if isinstance(kv_obj, torch.Tensor):
        return kv_obj[:, :, start:end, :].contiguous()
    raise TypeError(f"Unsupported KV slice object: {type(kv_obj)!r}")


def _kv_obj_concat_cpu(parts: Sequence[Any]) -> Any:
    if len(parts) == 1:
        return parts[0]
    p0 = parts[0]
    if isinstance(p0, _QuantizedKVTensor) and all(isinstance(p, _QuantizedKVTensor) for p in parts):
        q_cat = torch.cat([p.q_i8 for p in parts], dim=2)
        sc_cat = torch.cat([p.scale_f32 for p in parts], dim=2)
        return _QuantizedKVTensor(q_cat, sc_cat, p0.orig_dtype)
    if isinstance(p0, _QuantizedINT4WHTKVTensor) and all(isinstance(p, _QuantizedINT4WHTKVTensor) for p in parts):
        q_cat = torch.cat([p.q_u8 for p in parts], dim=2)
        sc_cat = torch.cat([p.scale_bf16 for p in parts], dim=2)
        return _QuantizedINT4WHTKVTensor(q_cat, sc_cat, p0.orig_dtype)
    cpu_dev = torch.device("cpu")
    dense_parts: List[torch.Tensor] = []
    for p in parts:
        if isinstance(p, torch.Tensor):
            dense_parts.append(p)
        elif isinstance(p, _QuantizedKVTensor):
            dense_parts.append(dequantize_kv_to_device(p, cpu_dev))
        elif isinstance(p, _QuantizedINT4WHTKVTensor):
            # Rare mixed INT4-WHT + BF16 fallback: dequantize on CPU via GPU is handled at materialization
            raise TypeError("Mixed _QuantizedINT4WHTKVTensor + non-INT4 KV slices cannot concatenate on CPU.")
    return torch.cat(dense_parts, dim=2)


def _kv_obj_materialize_to_device(parts: Sequence[Any], target_dev: torch.device) -> torch.Tensor:
    """Concatenates incremental Radix-edge KV slices and materializes `[1, H_kv, L, D]` onto `target_dev`."""
    p0 = parts[0]
    if len(parts) == 1:
        cat_obj = p0
    elif (
        (isinstance(p0, _QuantizedKVTensor) and all(isinstance(p, _QuantizedKVTensor) for p in parts))
        or (isinstance(p0, _QuantizedINT4WHTKVTensor) and all(isinstance(p, _QuantizedINT4WHTKVTensor) for p in parts))
        or (isinstance(p0, torch.Tensor) and all(isinstance(p, torch.Tensor) for p in parts))
    ):
        cat_obj = _kv_obj_concat_cpu(parts)
    else:
        # Mixed representations across dynamic config changes: materialize each segment on `target_dev` and concat
        segs = [_kv_obj_materialize_to_device([p], target_dev) for p in parts]
        return torch.cat(segs, dim=2)

    if isinstance(cat_obj, _QuantizedINT4WHTKVTensor):
        if target_dev.type == "cpu":
            raise RuntimeError("_QuantizedINT4WHTKVTensor materialization requires a CUDA target device.")
        return dequantize_kv_int4_wht_cuda(cat_obj.q_u8, cat_obj.scale_bf16, target_dev, orig_dtype=cat_obj.orig_dtype)
    if isinstance(cat_obj, _QuantizedKVTensor):
        return dequantize_kv_to_device(cat_obj, target_dev)
    if isinstance(cat_obj, torch.Tensor):
        return cat_obj.clone() if cat_obj.device == target_dev else cat_obj.to(device=target_dev, copy=True)
    raise TypeError(f"Unsupported KV slice object: {type(cat_obj)!r}")


@dataclass
class RadixPrefixMatch:
    """Result of matching a token sequence against `RadixPrefixCache`."""

    node: "RadixPrefixNode"
    matched_len: int
    token_ids: List[int]
    h_tail_cpu: torch.Tensor
    mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]]
    dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]]
    pinned_system: bool

    def materialize_pkv(self, target_dev: torch.device) -> Any:
        sl = self.matched_len if self.matched_len < self.node.depth else None
        return self.node.materialize_pkv(target_dev, slice_len=sl)


class RadixPrefixNode:
    """Single node in the compressed Radix Trie holding incremental edge KV deltas and an optional hybrid checkpoint."""

    __slots__ = (
        "parent",
        "edge_tokens",
        "depth",
        "children",
        "kv_delta_slices",
        "kv_delta_bytes",
        "has_checkpoint",
        "pkv_shell_cpu",
        "sliced_layer_indices",
        "h_tail_cpu",
        "mtp_kv_cpu",
        "dflash_kv_cpu",
        "pinned_system",
        "ckpt_bytes",
        "last_access_tick",
    )

    def __init__(
        self,
        parent: Optional["RadixPrefixNode"],
        edge_tokens: Tuple[int, ...],
        depth: int,
    ) -> None:
        self.parent = parent
        self.edge_tokens = edge_tokens
        self.depth = int(depth)
        self.children: Dict[int, RadixPrefixNode] = {}

        # Incremental global-attention KV slices `[parent.depth : self.depth]` (`layer_idx -> (k_slice, v_slice)`)
        self.kv_delta_slices: Dict[int, Tuple[Any, Any]] = {}
        self.kv_delta_bytes: int = 0

        # Hybrid recurrent / QSA / PLE / sliding-window checkpoint at exact `self.depth`
        self.has_checkpoint: bool = False
        self.pkv_shell_cpu: Any = None
        self.sliced_layer_indices: Tuple[int, ...] = ()
        self.h_tail_cpu: Optional[torch.Tensor] = None
        self.mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None
        self.pinned_system: bool = False
        self.ckpt_bytes: int = 0
        self.last_access_tick: int = 0

    @property
    def total_own_bytes(self) -> int:
        return int(self.kv_delta_bytes + self.ckpt_bytes)

    def set_kv_deltas(self, deltas: Dict[int, Tuple[Any, Any]]) -> int:
        old_b = self.kv_delta_bytes
        new_b = sum(estimate_cache_tree_bytes(k_s) + estimate_cache_tree_bytes(v_s) for k_s, v_s in deltas.values())
        self.kv_delta_slices = deltas
        self.kv_delta_bytes = int(new_b)
        return int(new_b - old_b)

    def set_checkpoint(
        self,
        pkv_shell_cpu: Any,
        sliced_layer_indices: Sequence[int],
        h_tail_cpu: torch.Tensor,
        mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]],
        dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]],
        pinned_system: bool,
        tick: int,
    ) -> int:
        old_b = self.ckpt_bytes
        eff_pinned = bool(pinned_system or (self.has_checkpoint and self.pinned_system))
        new_b = (
            estimate_cache_tree_bytes(pkv_shell_cpu)
            + estimate_cache_tree_bytes(h_tail_cpu)
            + estimate_cache_tree_bytes(mtp_kv_cpu)
            + estimate_cache_tree_bytes(dflash_kv_cpu)
        )
        self.has_checkpoint = True
        self.pkv_shell_cpu = pkv_shell_cpu
        self.sliced_layer_indices = tuple(int(i) for i in sliced_layer_indices)
        self.h_tail_cpu = h_tail_cpu
        self.mtp_kv_cpu = mtp_kv_cpu
        self.dflash_kv_cpu = dflash_kv_cpu
        self.pinned_system = eff_pinned
        self.ckpt_bytes = int(new_b)
        self.last_access_tick = int(tick)
        return int(new_b - old_b)

    def clear_checkpoint(self) -> int:
        freed = self.ckpt_bytes
        self.has_checkpoint = False
        self.pkv_shell_cpu = None
        self.sliced_layer_indices = ()
        self.h_tail_cpu = None
        self.mtp_kv_cpu = None
        self.dflash_kv_cpu = None
        self.pinned_system = False
        self.ckpt_bytes = 0
        return int(freed)

    def ancestor_chain(self) -> List["RadixPrefixNode"]:
        chain: List[RadixPrefixNode] = []
        cur: Optional[RadixPrefixNode] = self
        while cur is not None and cur.depth > 0:
            chain.append(cur)
            cur = cur.parent
        chain.reverse()
        return chain

    def reconstruct_tokens(self) -> List[int]:
        out: List[int] = []
        for anc in self.ancestor_chain():
            out.extend(anc.edge_tokens)
        return out

    def can_slice_prefix(self, target_len: int) -> bool:
        """Returns True iff this node's KV checkpoint can be sliced bit-exact to `target_len < self.depth`."""
        if not self.has_checkpoint or self.pkv_shell_cpu is None or self.h_tail_cpu is None:
            return False
        if not (0 < target_len < self.depth):
            return False
        pkv = self.pkv_shell_cpu
        for attr in ("conv_states", "recurrent_states", "ssm_states"):
            st = getattr(pkv, attr, None)
            if isinstance(st, (list, tuple)) and any(x is not None for x in st):
                return False
            if isinstance(st, torch.Tensor) and st.numel() > 0:
                return False
        layers = getattr(pkv, "layers", None)
        if not layers:
            return False
        sliced_set = set(self.sliced_layer_indices)
        for l_idx, c_layer in enumerate(layers):
            for r_attr in ("conv_state", "recurrent_state", "ssm_state"):
                if getattr(c_layer, r_attr, None) is not None:
                    return False
            if l_idx in sliced_set:
                continue
            k_obj = getattr(c_layer, "keys", None)
            v_obj = getattr(c_layer, "values", None)
            if k_obj is None and v_obj is None:
                continue
            if k_obj is None or v_obj is None:
                return False
            if _kv_obj_seq_len(k_obj) != self.depth or _kv_obj_seq_len(v_obj) != self.depth:
                return False
        return True

    def materialize_pkv(self, target_dev: torch.device, slice_len: Optional[int] = None) -> Any:
        assert self.has_checkpoint and self.pkv_shell_cpu is not None
        eff_len = int(slice_len) if (slice_len is not None and 0 < int(slice_len) < self.depth) else self.depth
        do_slice = eff_len < self.depth
        pkv_out = clone_cache_tree_to_device(self.pkv_shell_cpu, target_dev)
        layers = getattr(pkv_out, "layers", None)
        sliced_set = set(self.sliced_layer_indices)
        if layers and self.sliced_layer_indices:
            chain = self.ancestor_chain()
            for l_idx in self.sliced_layer_indices:
                k_parts = [anc.kv_delta_slices[l_idx][0] for anc in chain if l_idx in anc.kv_delta_slices]
                v_parts = [anc.kv_delta_slices[l_idx][1] for anc in chain if l_idx in anc.kv_delta_slices]
                k_full = _kv_obj_materialize_to_device(k_parts, target_dev)
                v_full = _kv_obj_materialize_to_device(v_parts, target_dev)
                if int(k_full.shape[2]) != self.depth or int(v_full.shape[2]) != self.depth:
                    raise RuntimeError(
                        f"Radix KV slice length mismatch on layer {l_idx}: got {k_full.shape[2]}, expected {self.depth}."
                    )
                if do_slice:
                    k_full = k_full[:, :, :eff_len, :].contiguous()
                    v_full = v_full[:, :, :eff_len, :].contiguous()
                c_layer = layers[l_idx]
                c_layer.keys = k_full
                c_layer.values = v_full
                if hasattr(c_layer, "is_initialized"):
                    c_layer.is_initialized = True
                if do_slice and hasattr(c_layer, "cumulative_length"):
                    c_layer.cumulative_length = eff_len
        if layers and do_slice:
            for l_idx, c_layer in enumerate(layers):
                if l_idx in sliced_set:
                    continue
                k_sw = getattr(c_layer, "keys", None)
                v_sw = getattr(c_layer, "values", None)
                if k_sw is not None and _kv_obj_seq_len(k_sw) > eff_len:
                    c_layer.keys = _kv_obj_slice(k_sw, 0, eff_len)
                if v_sw is not None and _kv_obj_seq_len(v_sw) > eff_len:
                    c_layer.values = _kv_obj_slice(v_sw, 0, eff_len)
                if hasattr(c_layer, "cumulative_length"):
                    c_layer.cumulative_length = eff_len
        if layers:
            # Enforce HF `DynamicSlidingWindowLayer` invariant (`keys.shape[2] <= sliding_window - 1` when `sw > 1`)
            for c_layer in layers:
                sw = getattr(c_layer, "sliding_window", None)
                if sw not in (None, 0) and int(sw) > 1:
                    max_sw = int(sw) - 1
                    k_sw = getattr(c_layer, "keys", None)
                    v_sw = getattr(c_layer, "values", None)
                    if isinstance(k_sw, torch.Tensor) and k_sw.ndim == 4 and int(k_sw.shape[2]) > max_sw:
                        c_layer.keys = k_sw[:, :, -max_sw:, :].contiguous()
                    if isinstance(v_sw, torch.Tensor) and v_sw.ndim == 4 and int(v_sw.shape[2]) > max_sw:
                        c_layer.values = v_sw[:, :, -max_sw:, :].contiguous()
        if hasattr(pkv_out, "_seen_tokens"):
            pkv_out._seen_tokens = eff_len
        return pkv_out


def compute_radix_prefill_checkpoints(
    start_offset: int,
    seq_len_p: int,
    shared_prefix_len: int = 0,
    min_tokens: int = 128,
    base_block_tokens: int = 256,
    max_interior_checkpoints: int = 4,
) -> List[Tuple[int, bool]]:
    """Computes sorted `(pos, is_pinned_system)` interior Radix checkpoint boundaries in `(start_offset, seq_len_p)`."""
    if seq_len_p - start_offset < 64 or seq_len_p < min_tokens:
        return []

    out_map: Dict[int, bool] = {}
    if shared_prefix_len >= min_tokens and start_offset < shared_prefix_len < seq_len_p:
        out_map[int(shared_prefix_len)] = True

    # Scale block granularity automatically so short/medium prompts get 256/512-tok blocks while 32K prompts cap at <= 4
    blk = max(128, int(base_block_tokens))
    if seq_len_p > 16384:
        blk = max(blk, 2048)
    elif seq_len_p > 4096:
        blk = max(blk, 1024)
    elif seq_len_p > 2048:
        blk = max(blk, 512)

    span = max(0, (seq_len_p - 64) - start_offset)
    if max_interior_checkpoints > 0 and span > blk * max_interior_checkpoints:
        raw_step = (span + max_interior_checkpoints - 1) // max_interior_checkpoints
        align_unit = max(256, blk)
        blk = ((raw_step + align_unit - 1) // align_unit) * align_unit

    first_grid = ((max(min_tokens, start_offset + 64) + blk - 1) // blk) * blk
    pos = first_grid
    added = 0
    while pos <= seq_len_p - 64 and added < max_interior_checkpoints:
        if pos not in out_map:
            out_map[pos] = False
            added += 1
        pos += blk

    return sorted(out_map.items(), key=lambda kv: kv[0])


class RadixPrefixCache:
    """Zero-VRAM CPU Radix-Trie Prefix Cache with incremental attention KV deduplication & hybrid GDN checkpoints."""

    def __init__(
        self,
        min_tokens: Optional[int] = None,
        max_cpu_bytes: Optional[int] = None,
        max_checkpoints: int = 48,
    ) -> None:
        env_min = int(os.environ.get("TMMU_RADIX_MIN_TOKENS", "128").strip() or "128")
        env_mb = int(os.environ.get("TMMU_PREFIX_CACHE_RAM_MB", "3072").strip() or "3072")
        self.min_tokens = max(32, int(min_tokens) if min_tokens is not None else env_min)
        self.max_cpu_bytes = max(256 * (1024 ** 2), int(max_cpu_bytes) if max_cpu_bytes is not None else env_mb * (1024 ** 2))
        self.max_checkpoints = max(4, int(max_checkpoints))

        self.root = RadixPrefixNode(parent=None, edge_tokens=(), depth=0)
        self.total_bytes: int = 0
        self.num_nodes: int = 0
        self.num_checkpoints: int = 0
        self.total_cached_tokens: int = 0
        self._tick: int = 0
        self.hits: int = 0
        self.reused_tokens_total: int = 0

    def clear(self) -> None:
        self.root = RadixPrefixNode(parent=None, edge_tokens=(), depth=0)
        self.total_bytes = 0
        self.num_nodes = 0
        self.num_checkpoints = 0
        self.total_cached_tokens = 0

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    @staticmethod
    def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
        lim = min(len(a), len(b))
        i = 0
        while i < lim and a[i] == b[i]:
            i += 1
        return i

    def match_prefix(
        self,
        prompt_tokens: Sequence[int],
        require_dflash: bool = False,
        require_mtp: bool = False,
    ) -> Optional[RadixPrefixMatch]:
        """Finds the deepest valid checkpoint strictly `< len(prompt_tokens)` (`>= 1` token left to produce logits)."""
        if os.environ.get("TMMU_DISABLE_PREFIX_CACHE", "").strip() == "1":
            return None
        max_p = len(prompt_tokens) - 1
        if max_p < self.min_tokens or not self.root.children:
            return None

        cur = self.root
        pos = 0
        best_node: Optional[RadixPrefixNode] = None
        best_len: int = 0
        best_df_override: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None

        while pos < max_p:
            first_tok = int(prompt_tokens[pos])
            child = cur.children.get(first_tok)
            if child is None:
                break
            edge = child.edge_tokens
            e_len = len(edge)
            rem = max_p - pos
            full_edge_match = (e_len <= rem) and (tuple(prompt_tokens[pos : pos + e_len]) == edge)
            if not full_edge_match:
                # Arbitrary-length exact KV prefix slicing on pure-attention checkpoints (no recurrent state)
                if not require_mtp:
                    lim_c = min(e_len, rem)
                    common = self._common_prefix_len(prompt_tokens[pos : pos + lim_c], edge)
                    cand_len = pos + common
                    if cand_len >= self.min_tokens and cand_len > best_len and child.can_slice_prefix(cand_len):
                        df_ok = True
                        df_sliced: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None
                        if child.dflash_kv_cpu is not None:
                            s0, L_df, k_df, v_df = child.dflash_kv_cpu
                            if s0 == 0 and cand_len <= L_df:
                                df_sliced = (
                                    0,
                                    cand_len,
                                    k_df[:, :, :, :cand_len, :].contiguous(),
                                    v_df[:, :, :, :cand_len, :].contiguous(),
                                )
                            else:
                                df_ok = False
                        elif require_dflash:
                            df_ok = False
                        if df_ok:
                            best_node = child
                            best_len = cand_len
                            best_df_override = df_sliced
                break
            pos += e_len
            cur = child
            if cur.has_checkpoint and cur.depth >= self.min_tokens:
                if require_dflash and cur.dflash_kv_cpu is None:
                    continue
                if require_mtp and cur.mtp_kv_cpu is None:
                    continue
                best_node = cur
                best_len = cur.depth
                best_df_override = None

        if best_node is None or best_node.h_tail_cpu is None:
            return None

        tick = self._next_tick()
        for anc in best_node.ancestor_chain():
            anc.last_access_tick = tick
        self.hits += 1
        self.reused_tokens_total += best_len
        eff_df = best_df_override if best_len < best_node.depth else best_node.dflash_kv_cpu
        eff_htail = best_node.h_tail_cpu
        if best_len < best_node.depth:
            t_len = int(eff_htail.shape[1]) if eff_htail.ndim >= 2 else 1
            tail_start = best_node.depth - t_len
            if best_len > tail_start:
                eff_htail = eff_htail[:, : best_len - tail_start, :].contiguous()
        return RadixPrefixMatch(
            node=best_node,
            matched_len=best_len,
            token_ids=list(prompt_tokens[:best_len]),
            h_tail_cpu=eff_htail,
            mtp_kv_cpu=(None if best_len < best_node.depth else best_node.mtp_kv_cpu),
            dflash_kv_cpu=eff_df,
            pinned_system=best_node.pinned_system,
        )

    @staticmethod
    def _extract_slicable_kv(
        pkv_cpu: Any,
        total_len: int,
    ) -> Tuple[Any, Dict[int, Tuple[Any, Any]], List[int]]:
        """Separates global append-only attention KV tensors from `pkv_cpu` so ancestor edges share KV without copies."""
        shell = clone_cache_tree_to_device(pkv_cpu, torch.device("cpu"), quantize_kv=False)
        full_kvs: Dict[int, Tuple[Any, Any]] = {}
        sliced_indices: List[int] = []
        layers = getattr(shell, "layers", None)
        if not layers:
            return shell, full_kvs, sliced_indices

        for idx, c_layer in enumerate(layers):
            sw = getattr(c_layer, "sliding_window", None)
            if sw not in (None, 0):
                continue
            k_obj = getattr(c_layer, "keys", None)
            v_obj = getattr(c_layer, "values", None)
            if k_obj is None or v_obj is None:
                continue
            if _kv_obj_seq_len(k_obj) == total_len and _kv_obj_seq_len(v_obj) == total_len:
                full_kvs[idx] = (k_obj, v_obj)
                sliced_indices.append(idx)
                c_layer.keys = None
                c_layer.values = None
        return shell, full_kvs, sliced_indices

    def _split_child_edge(self, parent: RadixPrefixNode, child: RadixPrefixNode, split_len: int) -> RadixPrefixNode:
        """Splits `parent -> child` at `split_len` (`0 < split_len < len(child.edge_tokens)`) including KV deltas."""
        edge = child.edge_tokens
        prefix_edge = edge[:split_len]
        suffix_edge = edge[split_len:]

        mid = RadixPrefixNode(parent=parent, edge_tokens=prefix_edge, depth=parent.depth + split_len)
        mid.last_access_tick = child.last_access_tick

        if child.kv_delta_slices:
            mid_deltas: Dict[int, Tuple[Any, Any]] = {}
            rem_deltas: Dict[int, Tuple[Any, Any]] = {}
            total_e = len(edge)
            for l_idx, (k_d, v_d) in child.kv_delta_slices.items():
                mid_deltas[l_idx] = (_kv_obj_slice(k_d, 0, split_len), _kv_obj_slice(v_d, 0, split_len))
                rem_deltas[l_idx] = (_kv_obj_slice(k_d, split_len, total_e), _kv_obj_slice(v_d, split_len, total_e))
            self.total_bytes += mid.set_kv_deltas(mid_deltas)
            self.total_bytes += child.set_kv_deltas(rem_deltas)

        parent.children[prefix_edge[0]] = mid
        child.parent = mid
        child.edge_tokens = suffix_edge
        mid.children[suffix_edge[0]] = child
        self.num_nodes += 1
        return mid

    def insert(
        self,
        token_ids: Sequence[int],
        pkv_cpu: Any,
        h_tail_cpu: torch.Tensor,
        mtp_kv_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        dflash_kv_cpu: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None,
        pinned_system: bool = False,
    ) -> Optional[RadixPrefixNode]:
        """Inserts or updates a hybrid prefix checkpoint at `token_ids` and enforces CPU RAM budget via LRU eviction."""
        if os.environ.get("TMMU_DISABLE_PREFIX_CACHE", "").strip() == "1":
            return None
        total_len = len(token_ids)
        if total_len < self.min_tokens:
            return None

        tok_tuple = tuple(int(t) for t in token_ids)
        shell_cpu, full_kvs, sliced_indices = self._extract_slicable_kv(pkv_cpu, total_len)
        tick = self._next_tick()

        cur = self.root
        pos = 0
        while pos < total_len:
            first_tok = tok_tuple[pos]
            child = cur.children.get(first_tok)
            if child is None:
                rem_edge = tok_tuple[pos:]
                new_node = RadixPrefixNode(parent=cur, edge_tokens=rem_edge, depth=total_len)
                if full_kvs:
                    deltas = {
                        l_idx: (_kv_obj_slice(kv[0], pos, total_len), _kv_obj_slice(kv[1], pos, total_len))
                        for l_idx, kv in full_kvs.items()
                    }
                    self.total_bytes += new_node.set_kv_deltas(deltas)
                cur.children[first_tok] = new_node
                self.num_nodes += 1
                self.total_cached_tokens += len(rem_edge)
                cur = new_node
                pos = total_len
                break

            edge = child.edge_tokens
            rem_seq = tok_tuple[pos:]
            common = self._common_prefix_len(edge, rem_seq)
            if common < len(edge):
                mid = self._split_child_edge(cur, child, common)
                # Ensure `mid` has KV deltas for all `full_kvs` layers in case an older child had empty deltas
                if full_kvs and not mid.kv_delta_slices:
                    deltas_m = {
                        l_idx: (_kv_obj_slice(kv[0], pos, pos + common), _kv_obj_slice(kv[1], pos, pos + common))
                        for l_idx, kv in full_kvs.items()
                    }
                    self.total_bytes += mid.set_kv_deltas(deltas_m)
                cur = mid
                pos += common
                if pos < total_len:
                    rem_edge2 = tok_tuple[pos:]
                    branch_node = RadixPrefixNode(parent=cur, edge_tokens=rem_edge2, depth=total_len)
                    if full_kvs:
                        deltas_b = {
                            l_idx: (_kv_obj_slice(kv[0], pos, total_len), _kv_obj_slice(kv[1], pos, total_len))
                            for l_idx, kv in full_kvs.items()
                        }
                        self.total_bytes += branch_node.set_kv_deltas(deltas_b)
                    cur.children[rem_edge2[0]] = branch_node
                    self.num_nodes += 1
                    self.total_cached_tokens += len(rem_edge2)
                    cur = branch_node
                    pos = total_len
                break

            # Full match along `child.edge_tokens`
            if full_kvs and not child.kv_delta_slices:
                deltas_c = {
                    l_idx: (_kv_obj_slice(kv[0], pos, pos + len(edge)), _kv_obj_slice(kv[1], pos, pos + len(edge)))
                    for l_idx, kv in full_kvs.items()
                }
                self.total_bytes += child.set_kv_deltas(deltas_c)
            child.last_access_tick = tick
            cur = child
            pos += len(edge)

        was_ckpt = cur.has_checkpoint
        self.total_bytes += cur.set_checkpoint(
            pkv_shell_cpu=shell_cpu,
            sliced_layer_indices=sliced_indices,
            h_tail_cpu=h_tail_cpu,
            mtp_kv_cpu=mtp_kv_cpu,
            dflash_kv_cpu=dflash_kv_cpu,
            pinned_system=pinned_system,
            tick=tick,
        )
        if not was_ckpt:
            self.num_checkpoints += 1

        self._evict_if_needed(protected_node=cur)
        return cur

    def _collect_checkpoint_nodes(self) -> List[RadixPrefixNode]:
        out: List[RadixPrefixNode] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            if n.has_checkpoint:
                out.append(n)
            if n.children:
                stack.extend(n.children.values())
        return out

    def _compress_or_prune_upwards(self, node: Optional[RadixPrefixNode]) -> None:
        """Prunes empty leaves and merges uncheckpointed single-child internal nodes to keep the trie compact."""
        cur = node
        while cur is not None and cur is not self.root:
            parent = cur.parent
            if not cur.has_checkpoint and len(cur.children) == 0:
                if parent is not None:
                    parent.children.pop(cur.edge_tokens[0], None)
                self.total_bytes -= cur.total_own_bytes
                self.total_cached_tokens -= len(cur.edge_tokens)
                self.num_nodes -= 1
                cur = parent
                continue
            if not cur.has_checkpoint and len(cur.children) == 1 and parent is not None:
                only_child = next(iter(cur.children.values()))
                merged_edge = cur.edge_tokens + only_child.edge_tokens
                if cur.kv_delta_slices and only_child.kv_delta_slices:
                    merged_deltas: Dict[int, Tuple[Any, Any]] = {}
                    for l_idx in only_child.kv_delta_slices:
                        if l_idx in cur.kv_delta_slices:
                            merged_deltas[l_idx] = (
                                _kv_obj_concat_cpu([cur.kv_delta_slices[l_idx][0], only_child.kv_delta_slices[l_idx][0]]),
                                _kv_obj_concat_cpu([cur.kv_delta_slices[l_idx][1], only_child.kv_delta_slices[l_idx][1]]),
                            )
                    self.total_bytes -= cur.kv_delta_bytes
                    cur.kv_delta_slices = {}
                    cur.kv_delta_bytes = 0
                    self.total_bytes += only_child.set_kv_deltas(merged_deltas)
                parent.children[merged_edge[0]] = only_child
                only_child.parent = parent
                only_child.edge_tokens = merged_edge
                self.num_nodes -= 1
            cur = parent

    def _evict_if_needed(self, protected_node: Optional[RadixPrefixNode] = None) -> None:
        while self.num_checkpoints > 1 and (
            self.num_checkpoints > self.max_checkpoints or self.total_bytes > self.max_cpu_bytes
        ):
            ckpts = [n for n in self._collect_checkpoint_nodes() if n is not protected_node]
            if not ckpts:
                break
            non_pinned = [n for n in ckpts if not n.pinned_system]
            pool = non_pinned if non_pinned else ckpts
            # Prefer evicting oldest LRU checkpoint (tie-breaking on internal checkpoints whose GDN shell can be dropped
            # without invalidating deeper descendant leaves!)
            victim = min(pool, key=lambda n: (n.last_access_tick, 0 if len(n.children) > 0 else 1, n.depth))
            self.total_bytes -= victim.clear_checkpoint()
            self.num_checkpoints -= 1
            self._compress_or_prune_upwards(victim)

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "radix_nodes": self.num_nodes,
            "radix_checkpoints": self.num_checkpoints,
            "radix_cached_tokens": self.total_cached_tokens,
            "radix_ram_mb": round(self.total_bytes / (1024 ** 2), 1),
            "radix_hits": self.hits,
            "radix_reused_tokens": self.reused_tokens_total,
        }
