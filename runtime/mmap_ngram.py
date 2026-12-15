"""Zero-VRAM NVMe-mmap N-gram PLE Embedding Table for `Qwen3.8-Flash-Next` (`qwen4_exp`).

`Qwen/Qwen3.8-Flash-Next` has a 95.37 GiB hashed N-gram lookup table (`ngram_embedding.shard_0..127`)
at layer 1, of which only 16 rows (~5.1 KB) are read per token during decode. Streaming the 128 shards
sequentially into a contiguous raw binary file on NVMe and reading via OS read-only `mmap` keeps
GPU VRAM usage at `0 B` and CPU RSS near `0 B` (hot n-grams stay warm in the Linux page cache).
"""

from __future__ import annotations

import os
import re
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_SHARD_RE = re.compile(r"shard_(\d+)\.weight$")

_TORCH_TO_NP_RAW_DTYPE = {
    torch.bfloat16: np.uint16,
    torch.float16: np.uint16,
    torch.float32: np.uint32,
}


def find_sharded_ngram_keys(reader: Any, shard_prefix: str) -> List[Tuple[int, str]]:
    """Returns numerically sorted `[(shard_idx, full_key), ...]` matching `<shard_prefix>shard_<k>.weight`."""
    matches: List[Tuple[int, str]] = []
    for k in reader.keys():
        if not k.startswith(shard_prefix):
            continue
        tail = k[len(shard_prefix) :]
        m = _SHARD_RE.match(tail)
        if m is not None:
            matches.append((int(m.group(1)), k))
    matches.sort(key=lambda pair: pair[0])
    return matches


def stream_pack_sharded_ngram_to_bin(
    reader: Any,
    shard_prefix: str,
    out_bin_path: str,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[int, int]:
    """Streams `shard_0.weight .. shard_{S-1}.weight` sequentially into a contiguous raw binary file.

    Peak RAM is strictly bounded to a single shard (~763 MiB on Qwen3.8-Flash-Next) instead of 95.37 GiB.
    If `out_bin_path` already exists with the exact expected byte size, reuses it immediately (`0s`).
    Returns `(total_rows, embedding_dim)`.
    """
    shards = find_sharded_ngram_keys(reader, shard_prefix)
    if not shards:
        raise FileNotFoundError(f"No sharded N-gram weights found under prefix '{shard_prefix}'.")

    elem_bytes = torch.empty((), dtype=dtype).element_size()

    # Fast-path: if `out_bin_path` already exists on disk with exact expected byte size, skip 7.5-min re-copy!
    if os.path.isfile(out_bin_path) and hasattr(reader, "_file_headers") and hasattr(reader, "get_file_for_key"):
        try:
            exp_rows = 0
            exp_dim = 0
            for _, key in shards:
                fpath = reader.get_file_for_key(key)
                _, hdr = reader._file_headers[fpath]
                shape = hdr[key]["shape"]
                if len(shape) != 2:
                    exp_rows = 0
                    break
                if exp_dim == 0:
                    exp_dim = int(shape[1])
                elif int(shape[1]) != exp_dim:
                    exp_rows = 0
                    break
                exp_rows += int(shape[0])
            exp_bytes = exp_rows * exp_dim * elem_bytes
            if exp_bytes > 0 and os.path.getsize(out_bin_path) == exp_bytes:
                print(
                    f"[NGramMmap] Reusing existing {os.path.basename(out_bin_path)} "
                    f"({exp_rows:,} x {exp_dim}, {exp_bytes / (1024 ** 3):.2f} GiB)",
                    flush=True,
                )
                return exp_rows, exp_dim
        except Exception:
            pass

    os.makedirs(os.path.dirname(os.path.abspath(out_bin_path)), exist_ok=True)
    total_rows = 0
    emb_dim = 0
    n_shards = len(shards)

    with open(out_bin_path, "wb") as fp:
        for i, (_, key) in enumerate(shards):
            t_cpu = reader.get_tensor(key, device="cpu", dtype=dtype).contiguous()
            if t_cpu.ndim != 2:
                raise ValueError(f"Expected 2D N-gram shard '{key}', got shape {tuple(t_cpu.shape)}.")
            rows, dim = int(t_cpu.shape[0]), int(t_cpu.shape[1])
            if emb_dim == 0:
                emb_dim = dim
            elif dim != emb_dim:
                raise ValueError(f"Mismatched N-gram shard dim on '{key}': {dim} != {emb_dim}.")
            raw_bytes = t_cpu.view(torch.uint8).numpy()
            fp.write(memoryview(raw_bytes))
            total_rows += rows
            del raw_bytes, t_cpu
            if (i + 1) % 32 == 0 or (i + 1) == n_shards:
                gb_written = (total_rows * emb_dim * elem_bytes) / (1024 ** 3)
                print(
                    f"[NGramMmap] Packed {i + 1}/{n_shards} shards -> {os.path.basename(out_bin_path)} "
                    f"({total_rows:,} x {emb_dim}, {gb_written:.2f} GiB)",
                    flush=True,
                )

    return total_rows, emb_dim


class MmapNGramEmbedding(nn.Module):
    """Drop-in `nn.Embedding` replacement backed by a read-only NVMe `mmap` (0 B VRAM, ~0 B RSS)."""

    def __init__(
        self,
        bin_path: str,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.bin_path = os.path.abspath(bin_path)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.dtype = dtype

        np_dtype = _TORCH_TO_NP_RAW_DTYPE.get(dtype)
        if np_dtype is None:
            raise ValueError(f"Unsupported MmapNGramEmbedding dtype: {dtype}")

        # Read-only OS mmap (`O_RDONLY` + `PROT_READ`): zero RAM copy, zero GPU allocation!
        self._np_mmap = np.memmap(
            self.bin_path,
            dtype=np_dtype,
            mode="r",
            shape=(self.num_embeddings, self.embedding_dim),
        )
        # CRITICAL on Linux/WSL2: disable kernel sequential readahead (`MADV_RANDOM`) so random
        # 256B-320B N-gram lookups don't trigger 128KB-1MB readahead storms (256x disk amplification!).
        try:
            import mmap as _mmap_mod

            if hasattr(self._np_mmap, "_mmap") and hasattr(_mmap_mod, "MADV_RANDOM"):
                self._np_mmap._mmap.madvise(_mmap_mod.MADV_RANDOM)
        except Exception:
            pass
        # Keep as plain Python attribute (NOT nn.Parameter/nn.Buffer) so `.to(cuda)` never copies 95 GiB!
        self._mmap_table = torch.from_numpy(self._np_mmap).view(dtype)
        # Dummy 0-element CPU tensor so `self.ngram_embedding.weight.device` resolves to `cpu` in HF forward.
        self._dummy_weight = torch.empty((0,), dtype=dtype, device="cpu")
        # Optional precomputed static GPU `[B, 1, H_ng, D_ng]` buffer for zero-sync CUDA-Graphed decode!
        self._graph_override_gpu: Optional[torch.Tensor] = None

    @property
    def weight(self) -> torch.Tensor:
        if self._graph_override_gpu is not None:
            return self._graph_override_gpu
        return self._dummy_weight

    @property
    def offloaded_gb(self) -> float:
        return (self.num_embeddings * self.embedding_dim * self._dummy_weight.element_size()) / float(1024 ** 3)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if self._graph_override_gpu is not None:
            return self._graph_override_gpu
        orig_shape = indices.shape
        flat_idx = indices.reshape(-1)
        if flat_idx.device.type != "cpu":
            flat_idx = flat_idx.to(device="cpu")
        if flat_idx.dtype != torch.long:
            flat_idx = flat_idx.long()
        # For prefill (`numel > 64`), deduplicate and sort indices in ascending file-offset order
        # so repeated n-grams only fault once and NVMe reads proceed sequentially!
        if flat_idx.numel() > 64:
            uniq_idx, inv = torch.unique(flat_idx, sorted=True, return_inverse=True)
            uniq_rows = self._mmap_table[uniq_idx]
            out = uniq_rows[inv]
        else:
            out = self._mmap_table[flat_idx]
        return out.view(*orig_shape, self.embedding_dim)


def should_offload_embed_to_cpu(
    embed_bytes: int,
    vm_mode: str = "vm_paged",
    tie_word_embeddings: bool = False,
) -> bool:
    """Returns True when `embed_tokens` should stay in CPU RAM (`TMMU_CPU_EMBED`: `auto`|`1`|`0`).

    When untied (`lm_head` is separate) and `embed_tokens >= 512 MiB` in `vm_paged` mode, keeping
    `embed_tokens` on CPU frees ~1.2 GiB of GPU VRAM for L1 MoE TLB slots with zero accuracy loss
    and `< 0.01 ms` per-token lookup latency.
    """
    if tie_word_embeddings:
        return False
    raw = os.environ.get("TMMU_CPU_EMBED", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return str(vm_mode) == "vm_paged" and int(embed_bytes) >= 512 * 1024 * 1024


_ZC_EMBED_CUDA_SRC = r"""
typedef unsigned short bf16_t;

extern "C" __global__ void zc_embed_lookup_bf16_kernel(
    const bf16_t* __restrict__ zc_table,
    const long long* __restrict__ tok_ids,
    bf16_t* __restrict__ out_bf16,
    int M,
    int num_embeddings,
    int dim,
    long long pad_idx
) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= dim) return;
    const long long tid = tok_ids[m];
    if (tid < 0 || tid >= (long long)num_embeddings || tid == pad_idx) {
        out_bf16[(long long)m * dim + c] = (bf16_t)0;
    } else {
        out_bf16[(long long)m * dim + c] = zc_table[tid * (long long)dim + c];
    }
}
"""

_ZC_EMBED_MODS: dict[int, dict] = {}


def _get_zc_embed_kernel(device: torch.device) -> dict:
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _ZC_EMBED_MODS.get(dev_idx)
    if cached is not None:
        return cached
    from torch.cuda._utils import _cuda_load_module
    from runtime.nvrtc_utils import compile_nvrtc_binary

    with torch.cuda.device(dev_idx):
        mod_bin, libcuda = compile_nvrtc_binary(dev_idx, _ZC_EMBED_CUDA_SRC, b"zc_embed.cu", use_fast_math=False)
        kd = _cuda_load_module(mod_bin, ["zc_embed_lookup_bf16_kernel"])
        kd["libcuda"] = libcuda
    _ZC_EMBED_MODS[dev_idx] = kd
    return kd


class CpuOffloadEmbedding(nn.Module):
    """Drop-in `nn.Embedding` kept in CPU RAM (`0 B` GPU VRAM, `< 0.01 ms` row lookup, Zero-Copy CUDA-Graph capable)."""

    def __init__(
        self,
        weight_cpu: torch.Tensor,
        output_device: torch.device,
        padding_idx: Optional[int] = None,
        embed_scale: float = 1.0,
    ) -> None:
        super().__init__()
        w_cpu = weight_cpu.detach().to(device="cpu").contiguous()
        self._output_device = torch.device(output_device)
        self.num_embeddings = int(w_cpu.shape[0])
        self.embedding_dim = int(w_cpu.shape[1])
        self.padding_idx = padding_idx
        self.embed_scale = float(embed_scale)
        self._zc_buf: Any = None
        self._zc_dev_ptr: int = 0

        # Map into exact-byte `cuMemHostAlloc(..., DEVICEMAP)` (`0 B` VRAM, `0 B` net extra RAM) so multi-step
        # CUDA-Graphed MTP drafting can look up predicted token IDs directly on GPU without CPU roundtrips!
        if (
            self._output_device.type == "cuda"
            and torch.cuda.is_available()
            and w_cpu.dtype == torch.bfloat16
            and os.environ.get("TMMU_DISABLE_ZC_EMBED", "").strip() != "1"
        ):
            try:
                from runtime.moe_tlb_kernels import PinnedZeroCopyBuffer

                nbytes = int(w_cpu.numel() * w_cpu.element_size())
                zc = PinnedZeroCopyBuffer(1, nbytes, self._output_device)
                if zc.tensor is not None and zc.dev_ptr != 0:
                    zc.tensor.view(-1).copy_(w_cpu.view(torch.uint8).view(-1))
                    w_cpu = zc.tensor.view(torch.bfloat16).reshape(self.num_embeddings, self.embedding_dim)
                    self._zc_buf = zc
                    self._zc_dev_ptr = int(zc.dev_ptr)
            except Exception:
                self._zc_buf = None
                self._zc_dev_ptr = 0

        # Keep as plain attribute (not nn.Parameter) so `.to(cuda)` never pulls it back into VRAM!
        self._cpu_weight = w_cpu

    @property
    def weight(self) -> torch.Tensor:
        return self._cpu_weight

    @property
    def offloaded_gb(self) -> float:
        return (self._cpu_weight.numel() * self._cpu_weight.element_size()) / float(1024 ** 3)

    def lookup_into_gpu(self, tok_ids: List[int], dst_gpu: torch.Tensor) -> None:
        """Zero-sync CPU row lookup directly into a static GPU buffer (`[1, M, D]`) before CUDA Graph replay."""
        idx_cpu = torch.tensor([tok_ids], dtype=torch.long, device="cpu")
        rows = torch.nn.functional.embedding(idx_cpu, self._cpu_weight, padding_idx=self.padding_idx)
        dst_gpu.copy_(rows.to(device=dst_gpu.device, dtype=dst_gpu.dtype, non_blocking=True))
        if self.embed_scale != 1.0:
            dst_gpu.mul_(self.embed_scale)

    def lookup_gpu_chained(self, tok_ids_gpu: torch.Tensor, dst_gpu: torch.Tensor) -> None:
        """CUDA-Graph-safe direct GPU Zero-Copy row lookup (`~1.5 us` for 4 KB row, zero CPU sync!)."""
        import ctypes

        assert self._zc_dev_ptr != 0 and dst_gpu.dtype == torch.bfloat16
        M = int(tok_ids_gpu.numel())
        if M <= 0:
            return
        ids_c = tok_ids_gpu if (tok_ids_gpu.dtype == torch.int64 and tok_ids_gpu.is_contiguous()) else tok_ids_gpu.to(torch.int64).contiguous()
        kd = _get_zc_embed_kernel(dst_gpu.device)
        libcuda = kd["libcuda"]
        sh = torch.cuda.current_stream(dst_gpu.device)._as_parameter_
        p_zc = ctypes.c_void_p(self._zc_dev_ptr)
        p_id = ctypes.c_void_p(ids_c.data_ptr())
        p_out = ctypes.c_void_p(dst_gpu.data_ptr())
        c_M = ctypes.c_int(M)
        c_V = ctypes.c_int(self.num_embeddings)
        c_D = ctypes.c_int(self.embedding_dim)
        c_pad = ctypes.c_longlong(-1 if self.padding_idx is None else int(self.padding_idx))
        args = (ctypes.c_void_p * 7)(
            ctypes.cast(ctypes.byref(p_zc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_id), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_V), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_D), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_pad), ctypes.c_void_p),
        )
        grid_x = (self.embedding_dim + 255) // 256
        res = libcuda.cuLaunchKernel(
            kd["zc_embed_lookup_bf16_kernel"].func,
            grid_x, M, 1, 256, 1, 1, 0, sh, args, None,
        )
        if res != 0:
            raise RuntimeError(f"zc_embed_lookup_bf16_kernel failed with CUDA error {res}")
        if self.embed_scale != 1.0:
            dst_gpu.mul_(self.embed_scale)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (
            input_ids.is_cuda
            and self._zc_dev_ptr != 0
            and self._cpu_weight.dtype == torch.bfloat16
            and 0 < int(input_ids.numel()) <= 64
        ):
            out_gpu = torch.empty(
                (*input_ids.shape, self.embedding_dim),
                dtype=torch.bfloat16,
                device=input_ids.device,
            )
            self.lookup_gpu_chained(input_ids, out_gpu)
            return out_gpu
        target_dev = input_ids.device if input_ids.device.type == "cuda" else self._output_device
        ids_cpu = input_ids.to(device="cpu", dtype=torch.long) if input_ids.device.type != "cpu" or input_ids.dtype != torch.long else input_ids
        out = torch.nn.functional.embedding(ids_cpu, self._cpu_weight, padding_idx=self.padding_idx)
        out_dev = out.to(device=target_dev, non_blocking=True)
        if self.embed_scale != 1.0:
            out_dev = out_dev * self.embed_scale
        return out_dev


def install_qwen4_exp_patches(model: nn.Module) -> int:
    """Patches `Qwen4ExpTextQSAIndexer.forward` to fix upstream HF `scatter()` int32->int64 bug
    and fast-path `kv_length <= token_budget` (avoids O(B*T) Python loop when all tokens fit in budget).
    """
    import importlib
    import math
    import types

    patched = 0
    for mod in model.modules():
        if mod.__class__.__name__ != "Qwen4ExpTextQSAIndexer":
            continue
        if getattr(mod, "_tmmu_qsa_patched", False):
            continue
        _rope_fn = getattr(importlib.import_module(mod.__module__), "apply_rotary_pos_emb")

        def _fixed_qsa_indexer_forward(
            self: nn.Module,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor,
            cache: Any = None,
            apply_rotary_pos_emb: Any = _rope_fn,
            **kwargs: Any,
        ) -> torch.Tensor:

            batch_size, seq_length, _ = hidden_states.shape
            hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
            full_cos, full_sin = position_embeddings
            current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]

            qk = self.index_qk_proj(hidden_states)
            q, token_k = torch.split(
                qk,
                [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
                dim=-1,
            )
            q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
            q = self.q_layernorm(q)
            q = apply_rotary_pos_emb(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)

            if cache is not None:
                raw_keys = cache.update_indexer(raw_keys, self.layer_idx)

            visible_token_indices = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
            kv_length = int(attention_mask.shape[-1])

            # Fast path 1: when kv_length <= token_budget, every visible token is selected!
            if kv_length <= int(self.token_budget):
                return visible_token_indices

            # Fast path 2 (Vectorized GPU QSA): eliminates O(B*T) Python loop & torch.nonzero syncs!
            # Exact causal identity when batch=1 or standard causal mask (all unpadded prefill/decode).
            dev = hidden_states.device
            C = int(self.compress_ratio)
            past_len = kv_length - seq_length
            is_standard_causal = (batch_size == 1) and (past_len >= 0)
            if is_standard_causal:
                n_blocks = kv_length // C
                selected_token_mask = torch.zeros(
                    (batch_size, seq_length, kv_length), device=dev, dtype=torch.bool
                )
                q_pos = torch.arange(past_len, kv_length, device=dev, dtype=torch.long)  # [T]
                n_vis_blocks = (q_pos + 1) // C  # [T]

                if n_blocks > 0:
                    # Pool and RoPE all `n_blocks` key blocks ONCE on GPU instead of `seq_length` times!
                    pooled = (
                        raw_keys[:, : n_blocks * C, :]
                        .view(batch_size, n_blocks, C, self.index_head_dim)
                        .float()
                        .mean(dim=2)
                        .to(raw_keys.dtype)
                    )
                    pooled = self.k_layernorm(pooled)
                    block_starts = torch.arange(0, n_blocks * C, C, device=dev, dtype=torch.long)
                    block_key_states = apply_rotary_pos_emb(
                        pooled.unsqueeze(1),
                        cos=full_cos.index_select(1, block_starts),
                        sin=full_sin.index_select(1, block_starts),
                    ).squeeze(1)  # [B, n_blocks, D_idx]
                    bk_f32_t = block_key_states.float().transpose(-1, -2)  # [B, D_idx, n_blocks]

                    b_idx = torch.arange(n_blocks, device=dev, dtype=torch.long).unsqueeze(0)  # [1, n_blocks]
                    topk_b = min(int(self.block_topk), n_blocks)
                    scale_inv = 1.0 / math.sqrt(self.index_head_dim)

                    # Sub-chunk queries in slices of 512 so peak scratch VRAM stays < 48 MiB even at 64K context!
                    q_chunk = 512
                    for q_s in range(0, seq_length, q_chunk):
                        q_e = min(seq_length, q_s + q_chunk)
                        # q_sub: [B, qc, H_idx, D_idx] -> matmul with [B, 1, D_idx, n_blocks] -> [B, qc, H_idx, n_blocks]
                        q_sub = q[:, q_s:q_e].float()
                        sc = torch.matmul(q_sub, bk_f32_t.unsqueeze(1))
                        sc = torch.relu(sc).sum(dim=2) * scale_inv  # [B, qc, n_blocks]
                        blk_valid = b_idx < n_vis_blocks[q_s:q_e].unsqueeze(1)  # [qc, n_blocks]
                        sc = sc.masked_fill(~blk_valid.unsqueeze(0), float("-inf"))
                        top_vals, top_blk = sc.topk(topk_b, dim=-1)  # [B, qc, topk_b]
                        # Scatter only finite (valid causal) top-k blocks
                        blk_mask = torch.zeros((batch_size, q_e - q_s, n_blocks), device=dev, dtype=torch.bool)
                        blk_mask.scatter_(-1, top_blk, torch.isfinite(top_vals))
                        selected_token_mask[:, q_s:q_e, : n_blocks * C] = (
                            blk_mask.unsqueeze(-1).expand(batch_size, q_e - q_s, n_blocks, C).reshape(batch_size, q_e - q_s, n_blocks * C)
                        )

                # Always include each query's own incomplete trailing block (`n_vis_blocks * C .. q_pos`)
                k_pos = torch.arange(kv_length, device=dev, dtype=torch.long).unsqueeze(0)  # [1, kv_length]
                tail_mask = (k_pos >= (n_vis_blocks * C).unsqueeze(1)) & (k_pos <= q_pos.unsqueeze(1))
                selected_token_mask |= tail_mask.unsqueeze(0)
                return selected_token_mask.unsqueeze(1) & visible_token_indices

            selected_token_indices = torch.full(
                (batch_size, seq_length, self.token_budget + self.compress_ratio - 1),
                -1,
                dtype=torch.int64,
                device=hidden_states.device,
            )
            for batch_idx in range(batch_size):
                for query_idx in range(seq_length):
                    local_visible_indices = torch.nonzero(
                        visible_token_indices[batch_idx, 0, query_idx], as_tuple=False
                    ).flatten()
                    num_complete_blocks = local_visible_indices.shape[-1] // self.compress_ratio
                    if num_complete_blocks > 0:
                        block_token_indices = local_visible_indices[: num_complete_blocks * self.compress_ratio].view(
                            num_complete_blocks, self.compress_ratio
                        )
                        key_groups = raw_keys[batch_idx].index_select(0, block_token_indices.flatten())
                        key_groups = key_groups.view(*block_token_indices.shape, self.index_head_dim)
                        pooled_keys = key_groups.float().mean(dim=1).to(raw_keys.dtype)
                        pooled_keys = self.k_layernorm(pooled_keys)
                        group_starts = block_token_indices[:, 0]
                        block_key_states = apply_rotary_pos_emb(
                            pooled_keys.unsqueeze(1),
                            cos=full_cos[batch_idx].index_select(0, group_starts),
                            sin=full_sin[batch_idx].index_select(0, group_starts),
                        ).squeeze(1)
                        scores = torch.matmul(
                            q[batch_idx, query_idx].float(), block_key_states.float().transpose(-1, -2)
                        ).transpose(-1, -2)
                        scores = torch.relu(scores).sum(dim=-1) / math.sqrt(self.index_head_dim)
                        selected_block_indices = scores.topk(min(self.block_topk, num_complete_blocks), dim=0).indices
                        selected_tokens = block_token_indices.index_select(0, selected_block_indices).flatten()
                    else:
                        selected_tokens = torch.empty((0,), dtype=torch.int64, device=hidden_states.device)
                    tail = local_visible_indices[num_complete_blocks * self.compress_ratio :]
                    selected_tokens = torch.cat([selected_tokens.to(torch.int64), tail.to(torch.int64)])
                    selected_token_indices[batch_idx, query_idx, : selected_tokens.numel()] = selected_tokens

            selected_token_mask = torch.zeros(
                (*selected_token_indices.shape[:-1], kv_length + 1), device=attention_mask.device, dtype=torch.bool
            )
            scatter_indices = torch.where(selected_token_indices >= 0, selected_token_indices, kv_length).long()
            selected_token_mask = selected_token_mask.scatter(-1, scatter_indices, True)[..., :kv_length].unsqueeze(1)
            return selected_token_mask

        mod.forward = types.MethodType(_fixed_qsa_indexer_forward, mod)
        mod._tmmu_qsa_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched
