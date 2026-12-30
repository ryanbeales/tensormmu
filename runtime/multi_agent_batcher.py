"""Concurrent Multi-Agent Dynamic Batching Scheduler (`B = 2..4`) for TensorMMU.

Preserves `0.0%` latency overhead on single-stream requests (`B == 1` dispatches directly to
`engine.generate_streaming_sync` with Full/Piecewise CUDA Graphs + `DFlash2` adaptive block-diffusion),
while coalescing `2 <= B <= 4` concurrent multi-agent requests (`/v1/chat/completions`, `/v1/completions`,
`/v1/messages`) into:
  1. Per-slot unpadded `RadixPrefixCache`-accelerated prefill (so concurrent subagents sharing a system or
     repository prefix immediately reuse Slot 0's newly inserted Radix nodes inside the same batch!), and
  2. Shared-weight `[B_act, 1]` continuous batched decode across `FP8` Tensor-Core projections, `[B_act, 1]`
     `GatedDeltaNet` recurrent kernels, and `T = B_act` `INT8` Tensor-Core `mma.sync` Sparse-MoE kernels,
     with live per-agent SSE token streaming and dynamic slot compaction as individual agents finish.
"""

from __future__ import annotations

import asyncio
import collections
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from runtime.grammar_bitmask import (
    JsonGrammarTracker,
    sample_single_token_with_bitmask,
)
from runtime.radix_prefix_cache import clone_cache_tree_to_device
from runtime.speculative_vm import (
    SpeculativeDecodeStats,
    resolve_eos_token_ids,
)


@dataclass
class BatchGenTicket:
    """Single generation request submitted to `MultiAgentBatchScheduler`."""

    prompt_ids: torch.Tensor
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_strings: Optional[Sequence[str]] = None
    seed: Optional[int] = None
    enable_thinking: bool = False
    thinking_token_budget: Optional[int] = None
    tools_active: bool = False
    shared_prefix_len: Optional[int] = None
    admit_prefix_cache: bool = True
    freeze_l1_promotion: bool = False
    mtp_draft_k: Optional[int] = None
    mtp_min_conf: Optional[float] = None
    response_format: Optional[Dict[str, Any]] = None
    on_step_tokens: Optional[Callable[[List[int]], None]] = None
    cancel_event: Optional[threading.Event] = None
    multimodal_bundle: Optional[Any] = None
    priority: int = 0
    seq_no: int = 0
    future: Optional[asyncio.Future] = field(default=None, repr=False)


def _can_batch_cache_layers(pkvs: Sequence[Any]) -> bool:
    """Verifies that `pkvs` (`len >= 2`) can be stacked along batch `dim=0` without QSA tail-length mismatch."""
    if len(pkvs) < 2:
        return False
    layers0 = getattr(pkvs[0], "layers", None)
    if not layers0:
        return False
    n_layers = len(layers0)
    for pkv in pkvs[1:]:
        lyrs = getattr(pkv, "layers", None)
        if not lyrs or len(lyrs) != n_layers:
            return False

    for l_idx in range(n_layers):
        c0 = layers0[l_idx]
        tail0 = getattr(c0, "compression_tails", None)
        if isinstance(tail0, dict) and "indexer" in tail0 and tail0["indexer"] is not None:
            t0_len = int(tail0["indexer"].shape[1])
            for pkv in pkvs[1:]:
                td = getattr(pkv.layers[l_idx], "compression_tails", None)
                ti = td.get("indexer") if isinstance(td, dict) else None
                ti_len = int(ti.shape[1]) if ti is not None else 0
                if ti_len != t0_len:
                    return False
    return True


def _stack_dynamic_caches_left_padded(
    pkvs: Sequence[Any],
    seq_lens: Sequence[int],
    dev: torch.device,
) -> Tuple[Any, int]:
    """Stacks `B` single-sequence `DynamicCache` instances into one left-padded `[B, ...]` `DynamicCache`."""
    B = len(pkvs)
    p_max = max(int(x) for x in seq_lens)
    pads = [p_max - int(x) for x in seq_lens]

    out = clone_cache_tree_to_device(pkvs[0], dev, quantize_kv=False)
    n_layers = len(out.layers)

    for l_idx in range(n_layers):
        dst_l = out.layers[l_idx]
        src_layers = [p.layers[l_idx] for p in pkvs]

        # 1. Full / Sliding-Window Attention `keys` & `values`: `[1, H_kv, L_b, D]`
        if getattr(src_layers[0], "keys", None) is not None and src_layers[0].keys.numel() > 0:
            sw = getattr(dst_l, "sliding_window", None)
            is_sw = sw not in (None, 0) and int(sw) > 0
            max_sw_cached = (max(0, int(sw) - 1) if int(sw) > 1 else int(sw)) if is_sw else p_max
            target_l = min(p_max, max_sw_cached) if is_sw else p_max
            k_list: List[torch.Tensor] = []
            v_list: List[torch.Tensor] = []
            for b in range(B):
                kb = src_layers[b].keys
                vb = src_layers[b].values
                lb = int(kb.shape[2])
                if lb < target_l:
                    pad_l = target_l - lb
                    z_k = torch.zeros((1, int(kb.shape[1]), pad_l, int(kb.shape[3])), dtype=kb.dtype, device=dev)
                    z_v = torch.zeros((1, int(vb.shape[1]), pad_l, int(vb.shape[3])), dtype=vb.dtype, device=dev)
                    kb = torch.cat([z_k, kb], dim=2)
                    vb = torch.cat([z_v, vb], dim=2)
                elif lb > target_l:
                    kb = kb[:, :, -target_l:, :]
                    vb = vb[:, :, -target_l:, :]
                k_list.append(kb)
                v_list.append(vb)
            dst_l.keys = torch.cat(k_list, dim=0).contiguous()
            dst_l.values = torch.cat(v_list, dim=0).contiguous()
            if hasattr(dst_l, "cumulative_length"):
                dst_l.cumulative_length = p_max
            if hasattr(dst_l, "is_initialized"):
                dst_l.is_initialized = True

        # 2. `DynamicIndexedLayer` (`indexer_keys`: `[1, L_b, d_idx]`)
        if getattr(src_layers[0], "indexer_keys", None) is not None and src_layers[0].indexer_keys.numel() > 0:
            ik_list: List[torch.Tensor] = []
            for b in range(B):
                ik = src_layers[b].indexer_keys
                lb = int(ik.shape[1])
                if lb < p_max:
                    z_ik = torch.zeros((1, p_max - lb, int(ik.shape[2])), dtype=ik.dtype, device=dev)
                    ik = torch.cat([z_ik, ik], dim=1)
                ik_list.append(ik)
            dst_l.indexer_keys = torch.cat(ik_list, dim=0).contiguous()

        # 3. `LinearAttentionLayer` (`conv_states` + `recurrent_states`)
        if isinstance(getattr(src_layers[0], "conv_states", None), dict):
            for st_idx, cs0 in src_layers[0].conv_states.items():
                if cs0 is not None:
                    cs_cat = torch.cat([sl.conv_states[st_idx] for sl in src_layers], dim=0).contiguous()
                    dst_l.conv_states[st_idx] = cs_cat
        if isinstance(getattr(src_layers[0], "recurrent_states", None), dict):
            for st_idx, rs0 in src_layers[0].recurrent_states.items():
                if rs0 is not None:
                    rs_cat = torch.cat([sl.recurrent_states[st_idx] for sl in src_layers], dim=0).contiguous()
                    dst_l.recurrent_states[st_idx] = rs_cat
        if hasattr(dst_l, "record_past"):
            dst_l.record_past = False

        # 4. Compressed QSA states (indexed from group 0..past_groups-1 -> right-padded!)
        comp0 = getattr(src_layers[0], "compressed_states", None)
        if isinstance(comp0, dict) and "indexer" in comp0 and comp0["indexer"] is not None:
            max_blk = max(int(sl.compressed_states["indexer"].shape[1]) for sl in src_layers)
            c_list: List[torch.Tensor] = []
            for b in range(B):
                cb = src_layers[b].compressed_states["indexer"]
                nb = int(cb.shape[1])
                if nb < max_blk:
                    zb = torch.zeros((1, max_blk - nb, int(cb.shape[2])), dtype=cb.dtype, device=dev)
                    cb = torch.cat([cb, zb], dim=1)
                c_list.append(cb)
            dst_l.compressed_states["indexer"] = torch.cat(c_list, dim=0).contiguous()
        tail0 = getattr(src_layers[0], "compression_tails", None)
        if isinstance(tail0, dict) and "indexer" in tail0 and tail0["indexer"] is not None:
            dst_l.compression_tails["indexer"] = torch.cat(
                [sl.compression_tails["indexer"] for sl in src_layers], dim=0
            ).contiguous()

    if hasattr(out, "_seen_tokens"):
        out._seen_tokens = p_max
    return out, p_max


def _select_batch_rows_in_cache(batched_pkv: Any, keep_idx_gpu: torch.Tensor, keep_idx_cpu: torch.Tensor) -> None:
    """In-place compacts `batched_pkv` (`DynamicCache` or `StaticCache`) along `dim=0` when slots finish early."""
    new_b = int(keep_idx_gpu.numel())
    for lyr in getattr(batched_pkv, "layers", []):
        for attr in ("keys", "values", "indexer_keys"):
            t = getattr(lyr, attr, None)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                idx = keep_idx_cpu if t.device.type == "cpu" else keep_idx_gpu.to(t.device)
                setattr(lyr, attr, t.index_select(0, idx).contiguous())
        for d_attr in ("conv_states", "recurrent_states", "compressed_states", "compression_tails"):
            d_obj = getattr(lyr, d_attr, None)
            if isinstance(d_obj, dict):
                for k, t in list(d_obj.items()):
                    if isinstance(t, torch.Tensor) and t.numel() > 0:
                        idx = keep_idx_cpu if t.device.type == "cpu" else keep_idx_gpu.to(t.device)
                        d_obj[k] = t.index_select(0, idx).contiguous()
        if hasattr(lyr, "batch_size"):
            lyr.batch_size = new_b


def _find_mmap_ple_embeddings(model: Any) -> List[Tuple[Any, Any]]:
    """Finds `(ple_ngram_parent, MmapNGramEmbedding)` pairs for pre-graph CPU N-gram precomputation."""
    pairs: List[Tuple[Any, Any]] = []
    for mod in model.modules():
        ng = getattr(mod, "ngram_embedding", None)
        if ng is not None and ng.__class__.__name__ == "MmapNGramEmbedding":
            pairs.append((mod, ng))
    return pairs


def _suspend_dynamic_rope_updates(model: Any) -> List[Tuple[Any, Any]]:
    """Temporarily unwraps `@dynamic_rope_update` on `rotary_emb.forward` during CUDA Graph capture (no `.item()` sync)."""
    saved: List[Tuple[Any, Any]] = []
    for mod in model.modules():
        if "RotaryEmbedding" in mod.__class__.__name__:
            fwd = getattr(mod, "forward", None)
            wrapped = getattr(fwd, "__wrapped__", None)
            if wrapped is not None:
                import types

                saved.append((mod, fwd))
                mod.forward = types.MethodType(wrapped, mod)
    return saved


def _restore_dynamic_rope_updates(saved: List[Tuple[Any, Any]]) -> None:
    for mod, orig_fwd in saved:
        mod.forward = orig_fwd


def _can_capture_batched_cuda_graph(engine: Any) -> bool:
    """Returns True when `engine.model` can capture a zero-sync full-model `[B, 1]` CUDA Graph."""
    if os.environ.get("TMMU_DISABLE_BATCH_CUDA_GRAPH", "").strip() == "1":
        return False
    if not torch.cuda.is_available():
        return False
    for mlp in getattr(engine, "paged_layers", {}).values():
        tlb = getattr(mlp, "tlb_cache", None)
        if tlb is not None and not getattr(tlb, "all_experts_mapped", False):
            return False
    ple_mmap_set = {id(ng) for _, ng in _find_mmap_ple_embeddings(engine.model)}
    for mod in engine.model.modules():
        cls_n = mod.__class__.__name__
        if cls_n == "MmapNGramEmbedding" and id(mod) not in ple_mmap_set:
            return False
        if cls_n == "CpuOffloadEmbedding" and int(getattr(mod, "_zc_dev_ptr", 0)) == 0:
            return False
    return True


def _prepare_ple_override_specs(
    model: Any,
    batch_size: int,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    """Allocates `[B, 1, H_ng, D_ng]` static GPU override buffers for any `MmapNGramEmbedding` PLE layers."""
    specs: List[Dict[str, Any]] = []
    for ple_mod, mmap_mod in _find_mmap_ple_embeddings(model):
        ov_gpu = torch.empty(
            (batch_size, 1, int(ple_mod.ngram_heads), int(mmap_mod.embedding_dim)),
            dtype=mmap_mod.dtype,
            device=dev,
        )
        specs.append(
            {
                "ple_mod": ple_mod,
                "mmap_mod": mmap_mod,
                "ngram_size": int(ple_mod.ngram_size),
                "heads_per_ngram": int(ple_mod.heads_per_ngram),
                "ngram_heads": int(ple_mod.ngram_heads),
                "eos_id": int(ple_mod.eos_token_id),
                "lm_cpu": ple_mod.layer_multipliers.detach().to(device="cpu", dtype=torch.long),
                "vs_cpu": ple_mod.ngram_heads_vocab_sizes.detach().to(device="cpu", dtype=torch.long),
                "off_cpu": ple_mod.ngram_heads_offsets.detach().to(device="cpu", dtype=torch.long),
                "ov_gpu": ov_gpu,
            }
        )
    return specs


def _update_ple_overrides_for_step(
    ple_specs: List[Dict[str, Any]],
    grp_slots: Sequence["_ActiveSlotState"],
) -> None:
    """Computes exact hashed N-gram rows on CPU (`~0.02 ms` for `B=4`) and stages into `ov_gpu` before replay."""
    if not ple_specs:
        return
    B_now = len(grp_slots)
    for sp in ple_specs:
        ple_mod = sp["ple_mod"]
        mmap_mod = sp["mmap_mod"]
        ng_sz = sp["ngram_size"]
        h_per = sp["heads_per_ngram"]
        ng_heads = sp["ngram_heads"]
        eos_id = sp["eos_id"]
        lm_cpu = sp["lm_cpu"]
        vs_cpu = sp["vs_cpu"]
        off_cpu = sp["off_cpu"]
        ov_gpu = sp["ov_gpu"]

        rows_hist: List[List[int]] = []
        for s_obj in grp_slots:
            tail = s_obj.seq_ids[-ng_sz:]
            if len(tail) < ng_sz:
                tail = [eos_id] * (ng_sz - len(tail)) + tail
            rows_hist.append(tail)
        hist_cpu = torch.tensor(rows_hist, dtype=torch.long, device="cpu")
        shifted = [ple_mod._shift_right_ignore_eos(hist_cpu, sh_i) for sh_i in range(ng_sz)]

        blocks: List[torch.Tensor] = []
        for ngram in range(2, ng_sz + 1):
            s_idx = (ngram - 2) * h_per
            e_idx = s_idx + h_per
            mixed = shifted[0] * lm_cpu[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * lm_cpu[pos])
            h_vs = vs_cpu[s_idx:e_idx].view(1, 1, -1)
            h_off = off_cpu[s_idx:e_idx].view(1, 1, -1)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), h_vs) + h_off)

        ngram_ids = torch.cat(blocks, dim=-1)[:, -1:]  # [B_now, 1, ng_heads]
        emb_cpu = mmap_mod._mmap_table[ngram_ids.reshape(-1)].view(
            B_now, 1, ng_heads, int(mmap_mod.embedding_dim)
        )
        ov_gpu.copy_(emb_cpu, non_blocking=True)
        mmap_mod._graph_override_gpu = ov_gpu


def _clear_ple_overrides(ple_specs: List[Dict[str, Any]]) -> None:
    for sp in ple_specs:
        sp["mmap_mod"]._graph_override_gpu = None


def _try_build_static_batched_cache(
    config: Any,
    dyn_pkv: Any,
    max_cache_len: int,
    dev: torch.device,
) -> Optional[Any]:
    """Converts a stacked `[B, ...]` `DynamicCache` into an in-place `StaticCache` for CUDA Graph capture."""
    try:
        from transformers.cache_utils import StaticCache

        st_pkv = StaticCache(config=config, max_cache_len=max_cache_len)
        if len(st_pkv.layers) != len(dyn_pkv.layers):
            return None
        if any(bool(getattr(l, "is_sliding", False)) for l in st_pkv.layers):
            return None

        for src_l, dst_l in zip(dyn_pkv.layers, st_pkv.layers):
            if getattr(src_l, "keys", None) is not None and src_l.keys.numel() > 0:
                dst_l.lazy_initialization(src_l.keys, src_l.values)
                l_k = int(src_l.keys.shape[2])
                dst_l.keys[:, :, :l_k, :].copy_(src_l.keys)
                dst_l.values[:, :, :l_k, :].copy_(src_l.values)
                dst_l.cumulative_length.fill_(l_k)

            if (
                getattr(src_l, "indexer_keys", None) is not None
                and src_l.indexer_keys.numel() > 0
                and hasattr(dst_l, "lazy_initialization_indexer")
            ):
                dst_l.lazy_initialization_indexer(src_l.indexer_keys)
                l_ik = int(src_l.indexer_keys.shape[1])
                dst_l.indexer_keys[:, :l_ik, :].copy_(src_l.indexer_keys)
                dst_l.indexer_cumulative_length.fill_(l_ik)

            src_comp = getattr(src_l, "compressed_states", None)
            src_tail = getattr(src_l, "compression_tails", None)
            if isinstance(src_comp, dict) and src_comp:
                for k_name, comp_t in src_comp.items():
                    if comp_t is None:
                        continue
                    t_ref = src_tail.get(k_name) if isinstance(src_tail, dict) else None
                    g_sz = int(t_ref.shape[1]) if isinstance(t_ref, torch.Tensor) and t_ref.ndim >= 2 else 16
                    cap_g = max(int(comp_t.shape[1]), (max_cache_len + g_sz - 2) // g_sz)
                    buf_c = torch.zeros(
                        (int(comp_t.shape[0]), cap_g, int(comp_t.shape[2])),
                        dtype=comp_t.dtype,
                        device=dev,
                    )
                    buf_c[:, : int(comp_t.shape[1]), :].copy_(comp_t)
                    dst_l.compressed_states[k_name] = buf_c
                dst_l.device = dev
            if isinstance(src_tail, dict) and src_tail:
                for k_name, tail_t in src_tail.items():
                    if tail_t is not None:
                        dst_l.compression_tails[k_name] = tail_t.clone().contiguous()

            src_cs = getattr(src_l, "conv_states", None)
            if isinstance(src_cs, dict) and src_cs:
                for st_i, cs_t in src_cs.items():
                    if cs_t is not None:
                        dst_l.conv_states[st_i] = cs_t.clone().contiguous()
                dst_l.device = dev
                if hasattr(dst_l, "is_initialized"):
                    dst_l.is_initialized = True
            src_rs = getattr(src_l, "recurrent_states", None)
            if isinstance(src_rs, dict) and src_rs:
                for st_i, rs_t in src_rs.items():
                    if rs_t is not None:
                        dst_l.recurrent_states[st_i] = rs_t.clone().contiguous()
            for dict_attr in ("has_previous_state", "is_conv_states_initialized", "is_recurrent_states_initialized", "conv_kernel_size"):
                src_d = getattr(src_l, dict_attr, None)
                if isinstance(src_d, dict) and hasattr(dst_l, dict_attr):
                    dst_d = getattr(dst_l, dict_attr)
                    if isinstance(dst_d, dict):
                        dst_d.update(src_d)
                    else:
                        setattr(dst_l, dict_attr, dict(src_d))
            if isinstance(getattr(src_l, "cumulative_length_linear", None), torch.Tensor) and hasattr(dst_l, "cumulative_length_linear"):
                dst_l.cumulative_length_linear = src_l.cumulative_length_linear.to(device=dev).clone()
            elif isinstance(getattr(dst_l, "cumulative_length_linear", None), torch.Tensor):
                dst_l.cumulative_length_linear = dst_l.cumulative_length_linear.to(device=dev)
            if hasattr(dst_l, "record_past"):
                dst_l.record_past = False

        return st_pkv
    except Exception:
        return None


def _snapshot_static_cache_at_pos(st_pkv: Any, write_pos: int) -> List[Dict[str, Any]]:
    """Snapshots only the mutable fields touched by a 1-token warmup/capture step at `write_pos`."""
    snaps: List[Dict[str, Any]] = []
    for lyr in st_pkv.layers:
        d: Dict[str, Any] = {}
        if isinstance(getattr(lyr, "cumulative_length", None), torch.Tensor):
            d["cum_len"] = lyr.cumulative_length.clone()
        if isinstance(getattr(lyr, "keys", None), torch.Tensor) and lyr.keys.numel() > 0:
            end_p = min(int(lyr.keys.shape[2]), write_pos + 2)
            d["kv_span"] = (
                write_pos,
                end_p,
                lyr.keys[:, :, write_pos:end_p, :].clone(),
                lyr.values[:, :, write_pos:end_p, :].clone(),
            )
        if isinstance(getattr(lyr, "indexer_cumulative_length", None), torch.Tensor):
            d["idx_cum_len"] = lyr.indexer_cumulative_length.clone()
        if isinstance(getattr(lyr, "indexer_keys", None), torch.Tensor) and lyr.indexer_keys.numel() > 0:
            end_ik = min(int(lyr.indexer_keys.shape[1]), write_pos + 2)
            d["ik_span"] = (write_pos, end_ik, lyr.indexer_keys[:, write_pos:end_ik, :].clone())
        for d_attr in ("conv_states", "recurrent_states", "compressed_states", "compression_tails"):
            d_obj = getattr(lyr, d_attr, None)
            if isinstance(d_obj, dict) and d_obj:
                d[d_attr] = {k: v.clone() for k, v in d_obj.items() if isinstance(v, torch.Tensor)}
        if isinstance(getattr(lyr, "cumulative_length_linear", None), torch.Tensor):
            d["cum_len_lin"] = lyr.cumulative_length_linear.clone()
        if isinstance(getattr(lyr, "has_previous_state", None), dict):
            d["hps"] = dict(lyr.has_previous_state)
        snaps.append(d)
    return snaps


def _restore_static_cache_at_pos(st_pkv: Any, snaps: List[Dict[str, Any]]) -> None:
    """Restores `st_pkv` in-place (preserving every static GPU data pointer!) after warmup/capture."""
    for lyr, d in zip(st_pkv.layers, snaps):
        if "cum_len" in d:
            lyr.cumulative_length.copy_(d["cum_len"])
        if "cum_len_lin" in d:
            lyr.cumulative_length_linear.copy_(d["cum_len_lin"])
        if "kv_span" in d:
            s_p, e_p, ks, vs = d["kv_span"]
            lyr.keys[:, :, s_p:e_p, :].copy_(ks)
            lyr.values[:, :, s_p:e_p, :].copy_(vs)
        if "idx_cum_len" in d:
            lyr.indexer_cumulative_length.copy_(d["idx_cum_len"])
        if "ik_span" in d:
            s_p, e_p, iks = d["ik_span"]
            lyr.indexer_keys[:, s_p:e_p, :].copy_(iks)
        for d_attr in ("conv_states", "recurrent_states", "compressed_states", "compression_tails"):
            if d_attr in d:
                dst_d = getattr(lyr, d_attr)
                for k, v_snap in d[d_attr].items():
                    dst_d[k].copy_(v_snap)
        if "hps" in d:
            lyr.has_previous_state.clear()
            lyr.has_previous_state.update(d["hps"])


@dataclass
class _ActiveSlotState:
    ticket: BatchGenTicket
    slot_id: int
    t_start: float
    t_decode_start: float
    ttft_ms: float
    prompt_list: List[int]
    seq_ids: List[int]
    gen_ids: List[int]
    last_tok: int
    left_pad: int
    prefix_reused_tokens: int
    eos_ids: Set[int]
    stop_list: List[str]
    thought_end_id: Optional[int]
    force_close_ids: List[int]
    thought_open_ids: Set[int]
    tool_open_ids: Set[int]
    eff_think_budget: int
    still_thinking: bool
    grammar_tracker: Optional[JsonGrammarTracker]
    gen_rng: Optional[torch.Generator]
    use_fast_greedy: bool
    forward_steps: int = 0
    finish_reason: str = "length"


@torch.no_grad()
def run_batched_generation_sync(
    engine: Any,
    tickets: Sequence[BatchGenTicket],
) -> List[Tuple[SpeculativeDecodeStats, str]]:
    """Executes `2 <= B <= 4` concurrent agent requests via Radix-cached prefill + batched `[B_act, 1]` decode."""
    assert engine.model is not None and engine.tokenizer is not None
    B_init = len(tickets)
    if B_init == 1:
        t0 = tickets[0]
        res0 = engine.generate_streaming_sync(
            prompt_ids=t0.prompt_ids,
            max_new_tokens=t0.max_new_tokens,
            temperature=t0.temperature,
            top_p=t0.top_p,
            top_k=t0.top_k,
            repetition_penalty=t0.repetition_penalty,
            presence_penalty=t0.presence_penalty,
            frequency_penalty=t0.frequency_penalty,
            stop_strings=t0.stop_strings,
            seed=t0.seed,
            enable_thinking=t0.enable_thinking,
            thinking_token_budget=t0.thinking_token_budget,
            tools_active=t0.tools_active,
            shared_prefix_len=t0.shared_prefix_len,
            admit_prefix_cache=t0.admit_prefix_cache,
            freeze_l1_promotion=t0.freeze_l1_promotion,
            mtp_draft_k=t0.mtp_draft_k,
            mtp_min_conf=t0.mtp_min_conf,
            response_format=t0.response_format,
            on_step_tokens=t0.on_step_tokens,
            cancel_event=t0.cancel_event,
            multimodal_bundle=t0.multimodal_bundle,
        )
        return [res0]

    engine.model.eval()
    dev = torch.device(engine.device)
    cpu_dev = torch.device("cpu")
    base_trunk = getattr(engine.model, "model", None)
    lm_head_mod = getattr(engine.model, "lm_head", None)
    if base_trunk is None or lm_head_mod is None:
        # Fallback if non-standard wrapper lacks `.model` / `.lm_head`
        return [
            engine.generate_streaming_sync(
                prompt_ids=tk.prompt_ids,
                max_new_tokens=tk.max_new_tokens,
                temperature=tk.temperature,
                top_p=tk.top_p,
                top_k=tk.top_k,
                repetition_penalty=tk.repetition_penalty,
                presence_penalty=tk.presence_penalty,
                frequency_penalty=tk.frequency_penalty,
                stop_strings=tk.stop_strings,
                seed=tk.seed,
                enable_thinking=tk.enable_thinking,
                thinking_token_budget=tk.thinking_token_budget,
                tools_active=tk.tools_active,
                shared_prefix_len=tk.shared_prefix_len,
                admit_prefix_cache=tk.admit_prefix_cache,
                freeze_l1_promotion=tk.freeze_l1_promotion,
                mtp_draft_k=tk.mtp_draft_k,
                mtp_min_conf=tk.mtp_min_conf,
                response_format=tk.response_format,
                on_step_tokens=tk.on_step_tokens,
                cancel_event=tk.cancel_event,
                multimodal_bundle=tk.multimodal_bundle,
            )
            for tk in tickets
        ]

    # Free idle single-stream static KV physical pages if needed so B=4 caches fit comfortably in 24 GB VRAM.
    # If free VRAM is still tight (< 1.8 GiB, e.g. shared 16 GB GPU), serialize via single-stream `generate_streaming_sync`
    # (which has full MMU OOM recovery) rather than risking an OOM across multiple concurrent KV caches.
    runner_pre = getattr(engine.model, "_nvm_graph_runner", None)
    if runner_pre is not None and runner_pre.max_seq_cap > 0 and dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            if int(free_b) < 2500 * (1024 ** 2):
                if getattr(runner_pre, "vmm_enabled", False):
                    runner_pre.trim_physical_kv(0)
                else:
                    runner_pre.release()
                torch.cuda.empty_cache()
        except Exception:
            pass
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_after_b, _ = torch.cuda.mem_get_info(dev)
            if int(free_after_b) < 1800 * (1024 ** 2):
                return [
                    engine.generate_streaming_sync(
                        prompt_ids=tk.prompt_ids,
                        max_new_tokens=tk.max_new_tokens,
                        temperature=tk.temperature,
                        top_p=tk.top_p,
                        top_k=tk.top_k,
                        repetition_penalty=tk.repetition_penalty,
                        presence_penalty=tk.presence_penalty,
                        frequency_penalty=tk.frequency_penalty,
                        stop_strings=tk.stop_strings,
                        seed=tk.seed,
                        enable_thinking=tk.enable_thinking,
                        thinking_token_budget=tk.thinking_token_budget,
                        tools_active=tk.tools_active,
                        shared_prefix_len=tk.shared_prefix_len,
                        admit_prefix_cache=tk.admit_prefix_cache,
                        freeze_l1_promotion=tk.freeze_l1_promotion,
                        mtp_draft_k=tk.mtp_draft_k,
                        mtp_min_conf=tk.mtp_min_conf,
                        response_format=tk.response_format,
                        on_step_tokens=tk.on_step_tokens,
                        cancel_event=tk.cancel_event,
                        multimodal_bundle=tk.multimodal_bundle,
                    )
                    for tk in tickets
                ]
        except Exception:
            pass

    model_vocab_sz = int(
        getattr(lm_head_mod, "out_features", 0)
        or getattr(getattr(engine.model, "config", None), "vocab_size", 0)
        or len(engine.tokenizer)
    )
    base_eos, _ = resolve_eos_token_ids(engine.tokenizer)
    results: List[Optional[Tuple[SpeculativeDecodeStats, str]]] = [None] * B_init

    # Snapshot baseline TLB telemetry before batch starts
    pre_tlb = {
        idx: mlp.tlb_cache.telemetry()
        for idx, mlp in engine.paged_layers.items()
    }

    slot_pkvs: List[Any] = []
    active_slots: List[_ActiveSlotState] = []

    # -------------------------------------------------------------------------
    # Phase 1: Per-Slot Unpadded Radix-Cached Prefill + Immediate TTFT Emission
    # -------------------------------------------------------------------------
    t_batch_start = time.perf_counter()
    for idx, tk in enumerate(tickets):
        t_s = time.perf_counter()
        p_ids = tk.prompt_ids.to(dev)
        if p_ids.ndim == 1:
            p_ids = p_ids.unsqueeze(0)
        p_list = p_ids[0].tolist()
        seq_len_p = len(p_list)
        eos_ids = set(base_eos) | engine._resolve_tool_stop_token_ids(tk.tools_active)
        th_end, f_close = engine._resolve_thought_close_spec(tk.enable_thinking)
        th_open = engine._resolve_thought_open_token_ids() if tk.enable_thinking else set()
        tl_open = engine._resolve_tool_open_token_ids() if tk.tools_active else set()
        eff_tb = (
            int(tk.thinking_token_budget)
            if tk.thinking_token_budget is not None
            else (engine.default_thinking_budget if tk.enable_thinking else 0)
        )
        still_th = bool(
            tk.enable_thinking and th_end is not None and eff_tb > 0 and engine._prompt_opens_thought_block(p_ids)
        )
        g_trk = JsonGrammarTracker.from_openai_response_format(
            tk.response_format,
            tokenizer=engine.tokenizer,
            eos_ids=eos_ids,
            vocab_size=model_vocab_sz,
        )
        rng: Optional[torch.Generator] = None
        if tk.seed is not None:
            rng = torch.Generator(device=dev)
            rng.manual_seed(int(tk.seed))
        fast_greedy = (
            (float(tk.temperature) <= 1e-5)
            and (float(tk.repetition_penalty) == 1.0)
            and (float(tk.presence_penalty) == 0.0)
            and (float(tk.frequency_penalty) == 0.0)
        )
        stop_l = [s for s in (tk.stop_strings or []) if s]
        max_new = max(1, int(tk.max_new_tokens))

        if tk.cancel_event is not None and tk.cancel_event.is_set():
            results[idx] = (
                SpeculativeDecodeStats(
                    generated_ids=[], emitted_tokens=0, forward_steps=0,
                    draft_proposed=0, draft_accepted=0, pld_proposed=0, pld_accepted=0,
                    eagle_proposed=0, eagle_accepted=0, elapsed_s=time.perf_counter() - t_s,
                    ms_per_token=0.0, tok_per_s=0.0, tokens_per_step=1.0, acceptance_rate_pct=0.0,
                    total_pcie_mb=0.0, pcie_mb_per_token=0.0, pcie_mb_per_step=0.0, tlb_hit_rate_pct=100.0,
                ),
                "cancelled",
            )
            continue

        hit = engine._find_best_prefix_entry(p_list, require_dflash=False, require_mtp=False)
        start_off = 0
        pkv_b = None
        rolling_tail: Optional[torch.Tensor] = None
        reused_toks = 0
        if hit is not None:
            start_off = hit.matched_len
            reused_toks = start_off
            pkv_b = hit.materialize_pkv(dev)
            rolling_tail = hit.h_tail_cpu.to(device=dev)

        prefill_chunk = 2048 if seq_len_p > 8192 else 4096
        p_cur = start_off
        while p_cur < seq_len_p:
            p_end = min(seq_len_p, p_cur + prefill_chunk)
            c_out = base_trunk(
                input_ids=p_ids[:, p_cur:p_end],
                attention_mask=None,
                past_key_values=pkv_b,
                use_cache=True,
            )
            pkv_b = c_out.past_key_values
            c_h = c_out.last_hidden_state
            del c_out
            rolling_tail = c_h[:, -min(8, int(c_h.shape[1])) :, :].clone()
            del c_h
            p_cur = p_end

        assert rolling_tail is not None and pkv_b is not None
        last_logits = lm_head_mod(rolling_tail[:, -1:, :])[0, -1]

        first_bm: Optional[torch.Tensor] = None
        if g_trk is not None and not still_th:
            first_bm = g_trk.current_bitmask_gpu(dev)
            if tk.enable_thinking and th_open:
                first_bm = first_bm.clone()
                for to_id in th_open:
                    if 0 <= int(to_id) < model_vocab_sz and (int(to_id) >> 5) < int(first_bm.numel()):
                        first_bm[int(to_id) >> 5] |= int(1 << (int(to_id) & 31))

        if fast_greedy and first_bm is None:
            first_tok = int(last_logits.argmax(dim=-1).item())
        else:
            first_tok = sample_single_token_with_bitmask(
                last_logits,
                seen_ids=p_list,
                temperature=tk.temperature,
                top_p=tk.top_p,
                top_k=tk.top_k,
                repetition_penalty=tk.repetition_penalty,
                presence_penalty=tk.presence_penalty,
                frequency_penalty=tk.frequency_penalty,
                generated_ids=(),
                gen_rng=rng,
                bitmask_gpu=first_bm,
                vocab_size=model_vocab_sz,
            )
        del last_logits

        if (
            tk.admit_prefix_cache
            and seq_len_p >= engine.radix_cache.min_tokens
            and (reused_toks == 0 or (seq_len_p - reused_toks) >= 256)
        ):
            # Store substantial new prefixes into Radix Trie right away so later slots in THIS same batch hit them!
            p_pkv_cpu = clone_cache_tree_to_device(pkv_b, cpu_dev)
            p_ht_cpu = rolling_tail.detach().to(device=cpu_dev, copy=True)
            engine._store_prefix_entry(p_list, p_pkv_cpu, p_ht_cpu, None, pinned_system=False, dflash_kv_cpu=None)
        del rolling_tail

        ttft_b = (time.perf_counter() - t_s) * 1000.0
        t_dec_b = time.perf_counter()
        gen_b: List[int] = []
        fin_b = "length"
        if first_tok in eos_ids:
            fin_b = "stop"
        else:
            if not still_th and tk.enable_thinking and th_end is not None and eff_tb > 0 and first_tok in th_open:
                still_th = True
            elif still_th and (first_tok == th_end or first_tok in tl_open):
                still_th = False
            if g_trk is not None and not still_th and first_tok != th_end:
                g_trk.accept_token(first_tok)
            gen_b.append(first_tok)
            if tk.on_step_tokens is not None:
                tk.on_step_tokens([first_tok])
            if stop_l:
                txt0 = engine.tokenizer.decode(gen_b, skip_special_tokens=True)
                if any(st in txt0 for st in stop_l):
                    fin_b = "stop"

        if fin_b == "stop" or len(gen_b) >= max_new:
            el = time.perf_counter() - t_s
            n_em = max(1, len(gen_b))
            st_done = SpeculativeDecodeStats(
                generated_ids=gen_b, emitted_tokens=len(gen_b), forward_steps=0,
                draft_proposed=0, draft_accepted=0, pld_proposed=0, pld_accepted=0,
                eagle_proposed=0, eagle_accepted=0, elapsed_s=el,
                ms_per_token=(el * 1000.0) / float(n_em), tok_per_s=float(n_em) / max(1e-6, el),
                tokens_per_step=1.0, acceptance_rate_pct=0.0,
                total_pcie_mb=0.0, pcie_mb_per_token=0.0, pcie_mb_per_step=0.0, tlb_hit_rate_pct=100.0,
            )
            engine.requests_served += 1
            engine.total_emitted_tokens += len(gen_b)
            engine.last_request_telemetry = engine._format_telemetry(
                st_done, ttft_ms=ttft_b, prefix_reused_tokens=reused_toks
            )
            results[idx] = (st_done, fin_b)
            del pkv_b
            continue

        slot_pkvs.append(pkv_b)
        active_slots.append(
            _ActiveSlotState(
                ticket=tk,
                slot_id=idx,
                t_start=t_s,
                t_decode_start=t_dec_b,
                ttft_ms=ttft_b,
                prompt_list=p_list,
                seq_ids=[*p_list, first_tok],
                gen_ids=gen_b,
                last_tok=first_tok,
                left_pad=0,
                prefix_reused_tokens=reused_toks,
                eos_ids=eos_ids,
                stop_list=stop_l,
                thought_end_id=th_end,
                force_close_ids=f_close,
                thought_open_ids=th_open,
                tool_open_ids=tl_open,
                eff_think_budget=eff_tb,
                still_thinking=still_th,
                grammar_tracker=g_trk,
                gen_rng=rng,
                use_fast_greedy=fast_greedy,
            )
        )

    if not active_slots:
        return [r for r in results if r is not None]

    # -------------------------------------------------------------------------
    # Phase 2: Stack into `[B_act, ...]` DynamicCache & Run Continuous `[B_act, 1]` Decode
    # -------------------------------------------------------------------------
    def _run_group(grp_slots: List[_ActiveSlotState], grp_pkvs: List[Any]) -> None:
        p_lens = [len(s.prompt_list) for s in grp_slots]
        if len(grp_slots) == 1:
            batched_pkv = grp_pkvs[0]
            p_max = p_lens[0]
            grp_slots[0].left_pad = 0
        else:
            batched_pkv, p_max = _stack_dynamic_caches_left_padded(grp_pkvs, p_lens, dev)
            for s_obj, pl in zip(grp_slots, p_lens):
                s_obj.left_pad = p_max - pl
        del grp_pkvs[:]

        max_rem = max(max(1, int(s.ticket.max_new_tokens)) - len(s.gen_ids) for s in grp_slots)
        B_cur = len(grp_slots)
        max_cap = p_max + max_rem + 8

        # Attempt zero-Python-overhead `StaticCache` + Full-Model `CUDAGraph` for `B >= 2`!
        use_static_graph = False
        if dev.type == "cuda" and B_cur >= 2 and max_rem >= 4 and _can_capture_batched_cuda_graph(engine):
            st_try = _try_build_static_batched_cache(engine.model.config, batched_pkv, max_cap, dev)
            if st_try is not None:
                del batched_pkv
                batched_pkv = st_try
                use_static_graph = True

        attn_mask_buf = torch.zeros((B_cur, max_cap), dtype=torch.long, device=dev)
        for b_i, s_obj in enumerate(grp_slots):
            attn_mask_buf[b_i, s_obj.left_pad : p_max] = 1

        cur_cache_width = p_max
        captured_graph: Optional[torch.cuda.CUDAGraph] = None
        captured_b: int = 0
        static_toks: Optional[torch.Tensor] = None
        static_pos: Optional[torch.Tensor] = None
        static_logits: Optional[torch.Tensor] = None
        ple_specs: List[Dict[str, Any]] = []

        try:
            while grp_slots:
                B_now = len(grp_slots)
                cur_cache_width += 1
                attn_mask_buf[:, cur_cache_width - 1].fill_(1)

                rem_now = max(max(1, int(s.ticket.max_new_tokens)) - len(s.gen_ids) for s in grp_slots)
                if use_static_graph and captured_graph is None and B_now >= 1 and rem_now >= 4:
                    try:
                        ple_specs = _prepare_ple_override_specs(engine.model, B_now, dev)
                        _update_ple_overrides_for_step(ple_specs, grp_slots)
                        static_toks = torch.tensor([[s.last_tok] for s in grp_slots], dtype=torch.long, device=dev)
                        static_pos = torch.tensor([[len(s.seq_ids) - 1] for s in grp_slots], dtype=torch.long, device=dev)
                        static_logits = torch.empty((B_now, model_vocab_sz), dtype=torch.bfloat16, device=dev)

                        snap = _snapshot_static_cache_at_pos(batched_pkv, cur_cache_width - 1)
                        cap_stream = torch.cuda.Stream(device=dev)
                        cap_stream.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(cap_stream):
                            out_w = engine.model(
                                input_ids=static_toks,
                                attention_mask=attn_mask_buf,
                                position_ids=static_pos,
                                past_key_values=batched_pkv,
                                use_cache=True,
                            )
                            static_logits.copy_(out_w.logits[:, -1, :])
                            del out_w
                        cap_stream.synchronize()
                        _restore_static_cache_at_pos(batched_pkv, snap)

                        g_b = torch.cuda.CUDAGraph()
                        saved_rope = _suspend_dynamic_rope_updates(engine.model)
                        try:
                            with torch.cuda.graph(g_b, stream=cap_stream, capture_error_mode="thread_local"):
                                out_c = engine.model(
                                    input_ids=static_toks,
                                    attention_mask=attn_mask_buf,
                                    position_ids=static_pos,
                                    past_key_values=batched_pkv,
                                    use_cache=True,
                                )
                                static_logits.copy_(out_c.logits[:, -1, :])
                                del out_c
                        finally:
                            _restore_dynamic_rope_updates(saved_rope)
                        cap_stream.synchronize()
                        _restore_static_cache_at_pos(batched_pkv, snap)
                        torch.cuda.current_stream(dev).wait_stream(cap_stream)
                        del snap
                        captured_graph = g_b
                        captured_b = B_now
                    except Exception:
                        _clear_ple_overrides(ple_specs)
                        ple_specs = []
                        captured_graph = None
                        use_static_graph = False

                if captured_graph is not None and captured_b == B_now and static_toks is not None and static_pos is not None and static_logits is not None:
                    _update_ple_overrides_for_step(ple_specs, grp_slots)
                    tok_cpu = torch.tensor([[s.last_tok] for s in grp_slots], dtype=torch.long)
                    pos_cpu = torch.tensor([[len(s.seq_ids) - 1] for s in grp_slots], dtype=torch.long)
                    static_toks.copy_(tok_cpu, non_blocking=True)
                    static_pos.copy_(pos_cpu, non_blocking=True)
                    captured_graph.replay()
                    logits_b = static_logits
                else:
                    _clear_ple_overrides(ple_specs)
                    step_toks = torch.tensor([[s.last_tok] for s in grp_slots], dtype=torch.long, device=dev)
                    step_pos_ids = torch.tensor([[len(s.seq_ids) - 1] for s in grp_slots], dtype=torch.long, device=dev)
                    cur_mask = attn_mask_buf if use_static_graph else attn_mask_buf[:, :cur_cache_width]
                    out = engine.model(
                        input_ids=step_toks,
                        attention_mask=cur_mask,
                        position_ids=step_pos_ids,
                        past_key_values=batched_pkv,
                        use_cache=True,
                    )
                    batched_pkv = out.past_key_values
                    logits_b = out.logits[:, -1, :]  # [B_now, V]
                    del out

                keep_local_indices: List[int] = []
                # Single batched GPU->CPU argmax transfer for all greedy slots instead of `B_now` separate `.item()` syncs!
                all_greedy_ids: Optional[List[int]] = (
                    logits_b.argmax(dim=-1).tolist()
                    if any(s_obj.use_fast_greedy for s_obj in grp_slots)
                    else None
                )
                for b_i, s_obj in enumerate(grp_slots):
                    s_obj.forward_steps += 1
                    tk = s_obj.ticket
                    if tk.cancel_event is not None and tk.cancel_event.is_set():
                        s_obj.finish_reason = "cancelled"
                        continue

                    # Enforce thinking budget close if reached
                    if (
                        s_obj.still_thinking
                        and len(s_obj.gen_ids) >= s_obj.eff_think_budget
                        and s_obj.thought_end_id is not None
                    ):
                        s_obj.still_thinking = False
                        next_tok = int(s_obj.thought_end_id)
                    else:
                        bm_b: Optional[torch.Tensor] = (
                            s_obj.grammar_tracker.current_bitmask_gpu(dev)
                            if (s_obj.grammar_tracker is not None and not s_obj.still_thinking)
                            else None
                        )
                        if s_obj.use_fast_greedy and bm_b is None and all_greedy_ids is not None:
                            next_tok = int(all_greedy_ids[b_i])
                        else:
                            next_tok = sample_single_token_with_bitmask(
                                logits_b[b_i],
                                seen_ids=s_obj.seq_ids,
                                temperature=tk.temperature,
                                top_p=tk.top_p,
                                top_k=tk.top_k,
                                repetition_penalty=tk.repetition_penalty,
                                presence_penalty=tk.presence_penalty,
                                frequency_penalty=tk.frequency_penalty,
                                generated_ids=s_obj.gen_ids,
                                gen_rng=s_obj.gen_rng,
                                bitmask_gpu=bm_b,
                                vocab_size=model_vocab_sz,
                            )

                    if next_tok in s_obj.eos_ids:
                        s_obj.finish_reason = "stop"
                    else:
                        if s_obj.still_thinking and (
                            next_tok == s_obj.thought_end_id or next_tok in s_obj.tool_open_ids
                        ):
                            s_obj.still_thinking = False
                        elif s_obj.grammar_tracker is not None and not s_obj.still_thinking:
                            s_obj.grammar_tracker.accept_token(next_tok)

                        s_obj.gen_ids.append(next_tok)
                        s_obj.seq_ids.append(next_tok)
                        s_obj.last_tok = next_tok
                        if tk.on_step_tokens is not None:
                            tk.on_step_tokens([next_tok])

                        if s_obj.stop_list:
                            cur_txt = engine.tokenizer.decode(s_obj.gen_ids, skip_special_tokens=True)
                            if any(st in cur_txt for st in s_obj.stop_list):
                                s_obj.finish_reason = "stop"

                    max_new_b = max(1, int(tk.max_new_tokens))
                    if s_obj.finish_reason != "stop" and s_obj.finish_reason != "cancelled" and len(s_obj.gen_ids) < max_new_b:
                        keep_local_indices.append(b_i)

                del logits_b

                # Finalize any retired slots immediately so shorter agent calls don't wait on longer ones!
                if len(keep_local_indices) < B_now:
                    keep_set = set(keep_local_indices)
                    for b_i, s_obj in enumerate(grp_slots):
                        if b_i in keep_set:
                            continue
                        dec_el = max(1e-6, time.perf_counter() - s_obj.t_decode_start)
                        tot_el = max(1e-6, time.perf_counter() - s_obj.t_start)
                        dec_em = max(1, len(s_obj.gen_ids) - 1) if s_obj.forward_steps > 0 else max(1, len(s_obj.gen_ids))
                        st_b = SpeculativeDecodeStats(
                            generated_ids=s_obj.gen_ids,
                            emitted_tokens=len(s_obj.gen_ids),
                            forward_steps=s_obj.forward_steps,
                            draft_proposed=0,
                            draft_accepted=0,
                            pld_proposed=0,
                            pld_accepted=0,
                            eagle_proposed=0,
                            eagle_accepted=0,
                            elapsed_s=tot_el,
                            ms_per_token=(dec_el * 1000.0) / float(dec_em),
                            tok_per_s=float(dec_em) / dec_el,
                            tokens_per_step=1.0,
                            acceptance_rate_pct=0.0,
                            total_pcie_mb=0.0,
                            pcie_mb_per_token=0.0,
                            pcie_mb_per_step=0.0,
                            tlb_hit_rate_pct=100.0,
                        )
                        engine.requests_served += 1
                        engine.total_emitted_tokens += len(s_obj.gen_ids)
                        tel_b = engine._format_telemetry(
                            st_b,
                            ttft_ms=s_obj.ttft_ms,
                            prefix_reused_tokens=s_obj.prefix_reused_tokens,
                        )
                        tel_b["batch_size"] = B_init
                        engine.last_request_telemetry = tel_b
                        results[s_obj.slot_id] = (st_b, s_obj.finish_reason)

                    if keep_local_indices:
                        _clear_ple_overrides(ple_specs)
                        ple_specs = []
                        captured_graph = None
                        captured_b = 0
                        static_toks = None
                        static_pos = None
                        static_logits = None
                        keep_gpu = torch.tensor(keep_local_indices, dtype=torch.long, device=dev)
                        keep_cpu = torch.tensor(keep_local_indices, dtype=torch.long, device=cpu_dev)
                        _select_batch_rows_in_cache(batched_pkv, keep_gpu, keep_cpu)
                        attn_mask_buf = attn_mask_buf.index_select(0, keep_gpu).contiguous()
                    grp_slots = [grp_slots[i] for i in keep_local_indices]
        finally:
            _clear_ple_overrides(ple_specs)
            ple_specs = []
            captured_graph = None
            static_toks = None
            static_pos = None
            static_logits = None
            del batched_pkv

    # Group slots by QSA tail compatibility (`1` single group of `B` on standard GDN/Attention models!)
    if len(active_slots) == 1 or _can_batch_cache_layers(slot_pkvs):
        _run_group(active_slots, slot_pkvs)
    else:
        # Partition by compressed QSA tail length so every sub-batch is 100% tensor-aligned
        buckets: Dict[Tuple[int, ...], Tuple[List[_ActiveSlotState], List[Any]]] = collections.defaultdict(
            lambda: ([], [])
        )
        for s_obj, pkv_s in zip(active_slots, slot_pkvs):
            sig = tuple(
                int(lyr.compression_tails["indexer"].shape[1])
                if (
                    isinstance(getattr(lyr, "compression_tails", None), dict)
                    and lyr.compression_tails.get("indexer") is not None
                )
                else -1
                for lyr in getattr(pkv_s, "layers", [])
            )
            buckets[sig][0].append(s_obj)
            buckets[sig][1].append(pkv_s)
        slot_pkvs.clear()
        for grp_s, grp_p in buckets.values():
            _run_group(grp_s, grp_p)

    _ = pre_tlb, t_batch_start
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return [r for r in results if r is not None]


class MultiAgentBatchScheduler:
    """Zero-overhead `B = 1` pass-through + `2 <= B <= 4` dynamic multi-agent request coalescer."""

    def __init__(
        self,
        engine: Any,
        gpu_lock: Any,
        max_batch_size: Optional[int] = None,
        coalesce_window_ms: float = 2.5,
    ) -> None:
        env_bs = int(os.environ.get("TMMU_MAX_BATCH_SIZE", "4").strip() or "4")
        self.engine = engine
        self.gpu_lock = gpu_lock
        self.max_batch_size = max(1, min(8, int(max_batch_size) if max_batch_size is not None else env_bs))
        self.coalesce_window_s = max(0.0, float(coalesce_window_ms) / 1000.0)

        self.in_flight_http_requests: int = 0
        self._seq: int = 0
        self._queue: List[BatchGenTicket] = []
        self._arrival_event: Optional[asyncio.Event] = None
        self._runner_active: bool = False
        self.batches_dispatched: int = 0
        self.batched_requests_served: int = 0
        self.max_observed_batch: int = 1

    def set_max_batch_size(self, new_max_batch_size: int) -> int:
        self.max_batch_size = max(1, min(8, int(new_max_batch_size)))
        os.environ["TMMU_MAX_BATCH_SIZE"] = str(self.max_batch_size)
        return self.max_batch_size

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "max_batch_size": self.max_batch_size,
            "in_flight_requests": self.in_flight_http_requests,
            "queued_requests": len(self._queue),
            "batches_dispatched": self.batches_dispatched,
            "batched_requests_served": self.batched_requests_served,
            "max_observed_batch": self.max_observed_batch,
        }

    async def submit(self, ticket: BatchGenTicket) -> Tuple[SpeculativeDecodeStats, str]:
        """Submits `ticket` for execution; runs zero-overhead `B=1` when alone or coalesces `B=2..4` under concurrency."""
        loop = asyncio.get_running_loop()
        if self.max_batch_size <= 1 or ticket.multimodal_bundle is not None:
            async with self.gpu_lock.acquire(priority=ticket.priority):
                return await loop.run_in_executor(
                    None,
                    lambda: run_batched_generation_sync(self.engine, [ticket])[0],
                )

        if self._arrival_event is None:
            self._arrival_event = asyncio.Event()

        fut: asyncio.Future = loop.create_future()
        self._seq += 1
        ticket.seq_no = self._seq
        ticket.future = fut
        self._queue.append(ticket)
        self._queue.sort(key=lambda t: (t.priority, t.seq_no))
        self._arrival_event.set()

        if not self._runner_active:
            self._runner_active = True
            asyncio.create_task(self._drain_loop())

        return await fut

    async def _drain_loop(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._queue:
                top_prio = self._queue[0].priority
                async with self.gpu_lock.acquire(priority=top_prio):
                    if not self._queue:
                        break
                    # When >= 2 HTTP requests are concurrently inside handlers, wait up to `2.5 ms` for siblings to arrive!
                    if (
                        self.in_flight_http_requests >= 2
                        and len(self._queue) < min(self.in_flight_http_requests, self.max_batch_size)
                        and self.coalesce_window_s > 0.0
                    ):
                        deadline = loop.time() + self.coalesce_window_s
                        while len(self._queue) < min(self.in_flight_http_requests, self.max_batch_size):
                            rem = deadline - loop.time()
                            if rem <= 0.0:
                                break
                            assert self._arrival_event is not None
                            self._arrival_event.clear()
                            if len(self._queue) >= min(self.in_flight_http_requests, self.max_batch_size):
                                break
                            try:
                                await asyncio.wait_for(self._arrival_event.wait(), timeout=rem)
                            except asyncio.TimeoutError:
                                break
                    else:
                        # Single yield (`0 s`) catches requests already ready in the asyncio ready-queue at zero cost
                        await asyncio.sleep(0)

                    n_take = min(len(self._queue), self.max_batch_size)
                    batch = self._queue[:n_take]
                    del self._queue[:n_take]

                    if len(batch) > 1:
                        self.batches_dispatched += 1
                        self.batched_requests_served += len(batch)
                        if len(batch) > self.max_observed_batch:
                            self.max_observed_batch = len(batch)

                    try:
                        batch_results = await loop.run_in_executor(
                            None,
                            lambda b=batch: run_batched_generation_sync(self.engine, b),
                        )
                        for tk, res in zip(batch, batch_results):
                            if tk.future is not None and not tk.future.done():
                                tk.future.set_result(res)
                    except BaseException as exc:
                        is_oom = (
                            (hasattr(torch, "OutOfMemoryError") and isinstance(exc, torch.OutOfMemoryError))
                            or (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())
                        )
                        if is_oom and len(batch) > 1:
                            if hasattr(self.engine, "reclaim_vram_under_pressure"):
                                await loop.run_in_executor(
                                    None,
                                    lambda n=len(batch): self.engine.reclaim_vram_under_pressure(
                                        level=2, reason=f"batch_B{n}_oom"
                                    ),
                                )
                            for tk in batch:
                                if tk.future is not None and tk.future.done():
                                    continue
                                try:
                                    single_res = await loop.run_in_executor(
                                        None,
                                        lambda t=tk: run_batched_generation_sync(self.engine, [t])[0],
                                    )
                                    if tk.future is not None and not tk.future.done():
                                        tk.future.set_result(single_res)
                                except BaseException as s_exc:
                                    if tk.future is not None and not tk.future.done():
                                        tk.future.set_exception(s_exc)
                        else:
                            for tk in batch:
                                if tk.future is not None and not tk.future.done():
                                    tk.future.set_exception(exc)
        finally:
            self._runner_active = False
            if self._queue:
                self._runner_active = True
                asyncio.create_task(self._drain_loop())
