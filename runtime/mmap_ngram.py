"""Zero-VRAM NVMe-mmap N-gram PLE Embedding Table for `Qwen3.8-Flash-Next` (`qwen4_exp`).

`Qwen/Qwen3.8-Flash-Next` has a 95.37 GiB hashed N-gram lookup table (`ngram_embedding.shard_0..127`)
at layer 1, of which only 16 rows (~5.1 KB) are read per token during decode. Streaming the 128 shards
sequentially into a contiguous raw binary file on NVMe and reading via OS read-only `mmap` keeps
GPU VRAM usage at `0 B` and CPU RSS near `0 B` (hot n-grams stay warm in the Linux page cache).
"""

from __future__ import annotations

import os
import re
from typing import Any, List, Tuple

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
    Returns `(total_rows, embedding_dim)`.
    """
    shards = find_sharded_ngram_keys(reader, shard_prefix)
    if not shards:
        raise FileNotFoundError(f"No sharded N-gram weights found under prefix '{shard_prefix}'.")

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
                gb_written = (total_rows * emb_dim * torch.empty((), dtype=dtype).element_size()) / (1024 ** 3)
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
        # Keep as plain Python attribute (NOT nn.Parameter/nn.Buffer) so `.to(cuda)` never copies 95 GiB!
        self._mmap_table = torch.from_numpy(self._np_mmap).view(dtype)
        # Dummy 0-element CPU tensor so `self.ngram_embedding.weight.device` resolves to `cpu` in HF forward.
        self._dummy_weight = torch.empty((0,), dtype=dtype, device="cpu")

    @property
    def weight(self) -> torch.Tensor:
        return self._dummy_weight

    @property
    def offloaded_gb(self) -> float:
        return (self.num_embeddings * self.embedding_dim * self._dummy_weight.element_size()) / float(1024 ** 3)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat_idx = indices.reshape(-1)
        if flat_idx.device.type != "cpu":
            flat_idx = flat_idx.to(device="cpu")
        if flat_idx.dtype != torch.long:
            flat_idx = flat_idx.long()
        # Index directly into the read-only OS-mmapped table (only touched 4KB pages fault into OS page cache)
        out = self._mmap_table[flat_idx]
        return out.view(*orig_shape, self.embedding_dim)
