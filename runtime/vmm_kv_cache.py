"""`vAttention`-Style Hardware CUDA Virtual Memory (`cuMemAddressReserve` / `cuMemMap`) KV Cache Arena.

Decouples 64-bit GPU **virtual address reservation** (`0 B` physical VRAM) from **on-demand `2 MiB` physical page
mapping** (`cuMemCreate` + `cuMemMap` + `cuMemSetAccess`) for `[1, H_kv, max_virtual_seq, D]` KV tensors and
`[max_virtual_blocks, D_idx]` QSA block-indexer buffers:

  1. **Zero CUDA Graph Recaptures (`0 -> 256K..1M` tokens):**
     `data_ptr()` and per-head virtual stride (`max_virtual_seq * D`) remain 100% invariant across both single-turn
     generation growth (`4K -> 8K -> 16K -> 32K+`) and multi-turn agent sessions.
  2. **Zero Double-Allocation Copy Spikes:**
     Growing KV capacity maps fresh `2 MiB` physical slabs in-place (`0` bytes copied, `0` temporary duplicate buffer).
  3. **Graph-Preserving Physical VRAM Reclamation (`trim_to_tokens`):**
     Unmaps tail physical `2 MiB` slabs back to the GPU driver (`cuMemUnmap` + `cuMemRelease`) before large cold
     prefills *without* freeing the virtual range or invalidating captured CUDA Graphs.
  4. **Automatic WSL2 `/dev/dxg` Safety Fallback:**
     Detects `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` and `/dev/dxg`, falling back cleanly when
     driver-level VMM is unavailable.
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Dict, List, Optional, Tuple

import torch

_CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

DEFAULT_VMM_VIRTUAL_SEQ_CAP = int(os.environ.get("TMMU_KV_VMM_VIRTUAL_CAP", "262144"))


class _CUmemLocation(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32SecurityAttributes", ctypes.c_void_p),
        ("allocFlags", ctypes.c_byte * 64),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location", _CUmemLocation),
        ("flags", ctypes.c_int),
    ]


class _CudaArrayInterfaceView:
    """Zero-copy `__cuda_array_interface__` v3 wrapper turning a raw UVA/VMM pointer into a `torch.Tensor`."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(int(s) for s in shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


_TORCH_DTYPE_TO_TYPESTR: Dict[torch.dtype, Tuple[str, Optional[torch.dtype]]] = {
    torch.int8: ("|i1", None),
    torch.uint8: ("|u1", None),
    torch.int16: ("<i2", None),
    torch.int32: ("<i4", None),
    torch.int64: ("<i8", None),
    torch.float16: ("<f2", None),
    torch.float32: ("<f4", None),
    torch.bfloat16: ("<i2", torch.bfloat16),
}

_VMM_SUPPORT_CACHE: Dict[int, Tuple[bool, int]] = {}


def _align_up(val: int, align: int) -> int:
    return ((int(val) + int(align) - 1) // int(align)) * int(align)


def _bind_vmm_driver_fns(libcuda: ctypes.CDLL) -> None:
    if getattr(libcuda, "_tmmu_vmm_bound", False):
        return
    libcuda.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_int,
    ]
    libcuda.cuMemGetAllocationGranularity.restype = ctypes.c_int

    libcuda.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    libcuda.cuMemAddressReserve.restype = ctypes.c_int

    libcuda.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    libcuda.cuMemAddressFree.restype = ctypes.c_int

    libcuda.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAllocationProp),
        ctypes.c_uint64,
    ]
    libcuda.cuMemCreate.restype = ctypes.c_int

    libcuda.cuMemRelease.argtypes = [ctypes.c_uint64]
    libcuda.cuMemRelease.restype = ctypes.c_int

    libcuda.cuMemMap.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    libcuda.cuMemMap.restype = ctypes.c_int

    libcuda.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    libcuda.cuMemUnmap.restype = ctypes.c_int

    libcuda.cuMemSetAccess.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.POINTER(_CUmemAccessDesc),
        ctypes.c_size_t,
    ]
    libcuda.cuMemSetAccess.restype = ctypes.c_int
    setattr(libcuda, "_tmmu_vmm_bound", True)


def query_cuda_vmm_support(device: torch.device) -> Tuple[bool, int]:
    """Returns `(vmm_enabled, allocation_granularity_bytes)` for `device`."""
    raw_mode = os.environ.get("TMMU_KV_VMM", "auto").strip().lower()
    if raw_mode in ("0", "false", "no", "off"):
        return False, 0
    if not torch.cuda.is_available() or device.type != "cuda":
        return False, 0
    if os.name != "nt" and os.path.exists("/dev/dxg") and raw_mode != "force":
        return False, 0

    dev_idx = 0 if device.index is None else int(device.index)
    cached = _VMM_SUPPORT_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    try:
        from torch.cuda._utils import _get_gpu_runtime_library

        torch.cuda.init()
        with torch.cuda.device(dev_idx):
            libcuda = _get_gpu_runtime_library()
            _bind_vmm_driver_fns(libcuda)
            vmm_ok = ctypes.c_int(0)
            rc0 = libcuda.cuDeviceGetAttribute(ctypes.byref(vmm_ok), _CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED, dev_idx)
            if rc0 != 0 or vmm_ok.value <= 0:
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0

            prop = _CUmemAllocationProp()
            prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = dev_idx
            gran = ctypes.c_size_t(0)
            rc1 = libcuda.cuMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(prop), _CU_MEM_ALLOC_GRANULARITY_MINIMUM
            )
            if rc1 != 0 or gran.value <= 0:
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0

            # Probe a full 1-granule reserve+create+map+access+unmap+release+free cycle so Linux
            # Kubernetes/container seccomp profiles that block `cuMemCreate` fall back cleanly!
            test_va = ctypes.c_uint64(0)
            rc2 = libcuda.cuMemAddressReserve(
                ctypes.byref(test_va), gran, gran, ctypes.c_uint64(0), ctypes.c_uint64(0)
            )
            if rc2 != 0 or not test_va.value:
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0
            test_ph = ctypes.c_uint64(0)
            rc3 = libcuda.cuMemCreate(ctypes.byref(test_ph), gran, ctypes.byref(prop), ctypes.c_uint64(0))
            if rc3 != 0 or not test_ph.value:
                libcuda.cuMemAddressFree(test_va, gran)
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0
            rc4 = libcuda.cuMemMap(test_va, gran, ctypes.c_size_t(0), test_ph, ctypes.c_uint64(0))
            if rc4 != 0:
                libcuda.cuMemRelease(test_ph)
                libcuda.cuMemAddressFree(test_va, gran)
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0
            acc = _CUmemAccessDesc()
            acc.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
            acc.location.id = dev_idx
            acc.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            rc5 = libcuda.cuMemSetAccess(test_va, gran, ctypes.byref(acc), ctypes.c_size_t(1))
            libcuda.cuMemUnmap(test_va, gran)
            libcuda.cuMemRelease(test_ph)
            libcuda.cuMemAddressFree(test_va, gran)
            if rc5 != 0:
                _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
                return False, 0

            res = (True, int(gran.value))
            _VMM_SUPPORT_CACHE[dev_idx] = res
            return res
    except Exception:
        _VMM_SUPPORT_CACHE[dev_idx] = (False, 0)
        return False, 0


class CuVMMHeadedSlab:
    """Hardware-paged CUDA VMM tensor of logical shape `(1, num_heads, virtual_seq_cap, inner_dim)` (or 2D/3D view).

    Each head `h in 0..num_heads-1` owns a `granularity`-aligned virtual address stripe of length
    `virtual_seq_cap * inner_dim * elem_size`, backed on demand by `granularity`-sized (`2 MiB`) physical handles
    as `mapped_seq_cap` grows (`0 <= mapped_seq_cap <= virtual_seq_cap`).
    """

    def __init__(
        self,
        device: torch.device,
        num_heads: int,
        min_virtual_seq: int,
        inner_dim: int,
        dtype: torch.dtype,
        squeeze_last_dim: bool = False,
        squeeze_batch_head: bool = False,
        fill_value: float = 0.0,
    ) -> None:
        if dtype not in _TORCH_DTYPE_TO_TYPESTR:
            raise ValueError(f"Unsupported CuVMMHeadedSlab dtype: {dtype}")
        ok, gran = query_cuda_vmm_support(device)
        if not ok or gran <= 0:
            raise RuntimeError(f"CUDA VMM is not available on device {device}")

        from torch.cuda._utils import _get_gpu_runtime_library

        self.device = torch.device(device)
        self.dev_idx = 0 if self.device.index is None else int(self.device.index)
        self.num_heads = max(1, int(num_heads))
        self.inner_dim = max(1, int(inner_dim))
        self.dtype = dtype
        self.elem_size = torch.empty((), dtype=dtype).element_size()
        self.row_bytes = self.inner_dim * self.elem_size
        self.granularity = int(gran)
        self.fill_value = float(fill_value)
        self.squeeze_last_dim = bool(squeeze_last_dim)
        self.squeeze_batch_head = bool(squeeze_batch_head)

        # Compute exact token step that aligns each head's byte offset to `self.granularity` (e.g. 2 MiB)
        g_div = math.gcd(self.granularity, self.row_bytes)
        self.tokens_per_chunk = self.granularity // g_div
        self.chunk_bytes = self.tokens_per_chunk * self.row_bytes
        assert self.chunk_bytes % self.granularity == 0

        self.virtual_seq_cap = _align_up(max(self.tokens_per_chunk, int(min_virtual_seq)), self.tokens_per_chunk)
        self.head_virtual_bytes = self.virtual_seq_cap * self.row_bytes
        self.total_virtual_bytes = self.num_heads * self.head_virtual_bytes

        self._libcuda = _get_gpu_runtime_library()
        _bind_vmm_driver_fns(self._libcuda)

        self._prop = _CUmemAllocationProp()
        self._prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        self._prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        self._prop.location.id = self.dev_idx

        self._acc = _CUmemAccessDesc()
        self._acc.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        self._acc.location.id = self.dev_idx
        self._acc.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        self.va_ptr: int = 0
        # Per-head list of `(va_offset_bytes, chunk_bytes, phys_handle_u64)`
        self._head_chunks: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.num_heads)]
        self.mapped_seq_cap: int = 0
        self.mapped_physical_bytes: int = 0
        self.tensor: Optional[torch.Tensor] = None

        with torch.cuda.device(self.dev_idx):
            va_c = ctypes.c_uint64(0)
            rc = self._libcuda.cuMemAddressReserve(
                ctypes.byref(va_c),
                ctypes.c_size_t(self.total_virtual_bytes),
                ctypes.c_size_t(self.granularity),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
            )
            if rc != 0 or not va_c.value:
                raise RuntimeError(f"cuMemAddressReserve({self.total_virtual_bytes}) failed with CUDA error {rc}")
            self.va_ptr = int(va_c.value)
            self.tensor = self._wrap_virtual_tensor()

    def _wrap_virtual_tensor(self) -> torch.Tensor:
        typestr, view_dt = _TORCH_DTYPE_TO_TYPESTR[self.dtype]
        if self.squeeze_batch_head:
            assert self.num_heads == 1
            raw_shape: Tuple[int, ...] = (self.virtual_seq_cap, self.inner_dim)
        elif self.squeeze_last_dim:
            assert self.inner_dim == 1
            raw_shape = (1, self.num_heads, self.virtual_seq_cap)
        else:
            raw_shape = (1, self.num_heads, self.virtual_seq_cap, self.inner_dim)
        arr_view = _CudaArrayInterfaceView(self.va_ptr, raw_shape, typestr)
        t = torch.as_tensor(arr_view, device=self.device)
        if view_dt is not None:
            t = t.view(view_dt)
        return t

    def ensure_mapped_tokens(self, needed_tokens: int) -> bool:
        """Maps physical `2 MiB` frames up to `needed_tokens` (`<= virtual_seq_cap`) without changing `va_ptr`."""
        if needed_tokens <= self.mapped_seq_cap:
            return True
        if needed_tokens > self.virtual_seq_cap or not self.va_ptr or self.tensor is None:
            return False

        target_cap = min(self.virtual_seq_cap, _align_up(int(needed_tokens), self.tokens_per_chunk))
        cur_chunks = self.mapped_seq_cap // self.tokens_per_chunk
        target_chunks = target_cap // self.tokens_per_chunk
        if target_chunks <= cur_chunks:
            return True

        newly_mapped: List[Tuple[int, int, int, int]] = []
        for attempt in range(2):
            newly_mapped = []
            try:
                with torch.cuda.device(self.dev_idx):
                    for h in range(self.num_heads):
                        h_base = self.va_ptr + h * self.head_virtual_bytes
                        for c_idx in range(cur_chunks, target_chunks):
                            va_off = h_base + c_idx * self.chunk_bytes
                            ph = ctypes.c_uint64(0)
                            rc1 = self._libcuda.cuMemCreate(
                                ctypes.byref(ph),
                                ctypes.c_size_t(self.chunk_bytes),
                                ctypes.byref(self._prop),
                                ctypes.c_uint64(0),
                            )
                            if rc1 != 0 or not ph.value:
                                raise RuntimeError(f"cuMemCreate({self.chunk_bytes}) failed with CUDA error {rc1}")
                            rc2 = self._libcuda.cuMemMap(
                                ctypes.c_uint64(va_off),
                                ctypes.c_size_t(self.chunk_bytes),
                                ctypes.c_size_t(0),
                                ph,
                                ctypes.c_uint64(0),
                            )
                            if rc2 != 0:
                                self._libcuda.cuMemRelease(ph)
                                raise RuntimeError(f"cuMemMap failed with CUDA error {rc2}")
                            rc3 = self._libcuda.cuMemSetAccess(
                                ctypes.c_uint64(va_off),
                                ctypes.c_size_t(self.chunk_bytes),
                                ctypes.byref(self._acc),
                                ctypes.c_size_t(1),
                            )
                            if rc3 != 0:
                                self._libcuda.cuMemUnmap(ctypes.c_uint64(va_off), ctypes.c_size_t(self.chunk_bytes))
                                self._libcuda.cuMemRelease(ph)
                                raise RuntimeError(f"cuMemSetAccess failed with CUDA error {rc3}")
                            newly_mapped.append((h, va_off, self.chunk_bytes, int(ph.value)))
                break
            except Exception:
                # Roll back partial mapping cleanly on OOM so state remains consistent
                with torch.cuda.device(self.dev_idx):
                    for _, va_off, cb, ph_val in reversed(newly_mapped):
                        self._libcuda.cuMemUnmap(ctypes.c_uint64(va_off), ctypes.c_size_t(cb))
                        self._libcuda.cuMemRelease(ctypes.c_uint64(ph_val))
                if attempt == 0:
                    # Flush PyTorch's caching allocator so the CUDA driver can reclaim reserved prefill scratch VRAM
                    torch.cuda.empty_cache()
                    continue
                return False

        old_cap = self.mapped_seq_cap
        for h, va_off, cb, ph_val in newly_mapped:
            self._head_chunks[h].append((va_off, cb, ph_val))
            self.mapped_physical_bytes += cb
        self.mapped_seq_cap = target_cap

        # Initialize newly mapped slice deterministically (`< 15 us`)
        if self.squeeze_batch_head:
            sl = self.tensor[old_cap:target_cap, :]
        elif self.squeeze_last_dim:
            sl = self.tensor[:, :, old_cap:target_cap]
        else:
            sl = self.tensor[:, :, old_cap:target_cap, :]
        if self.fill_value == 0.0:
            sl.zero_()
        else:
            sl.fill_(self.fill_value)
        return True

    def trim_to_tokens(self, keep_tokens: int) -> int:
        """Unmaps & releases physical `2 MiB` slabs above `keep_tokens` while keeping `va_ptr` and CUDA Graphs valid!"""
        if not self.va_ptr or self._libcuda is None:
            return 0
        target_cap = 0 if keep_tokens <= 0 else min(self.mapped_seq_cap, _align_up(int(keep_tokens), self.tokens_per_chunk))
        keep_chunks = target_cap // self.tokens_per_chunk
        freed_bytes = 0
        cuda_mod = getattr(torch, "cuda", None) if torch is not None else None
        if cuda_mod is not None and self.mapped_physical_bytes > 0:
            try:
                cuda_mod.synchronize(self.dev_idx)
            except Exception:
                pass
        for h in range(self.num_heads):
            h_list = self._head_chunks[h]
            while len(h_list) > keep_chunks:
                va_off, cb, ph_val = h_list.pop()
                self._libcuda.cuMemUnmap(ctypes.c_uint64(va_off), ctypes.c_size_t(cb))
                self._libcuda.cuMemRelease(ctypes.c_uint64(ph_val))
                self.mapped_physical_bytes -= cb
                freed_bytes += cb
        self.mapped_seq_cap = target_cap
        return freed_bytes

    def release(self) -> None:
        self.tensor = None
        va = getattr(self, "va_ptr", 0)
        libcuda = getattr(self, "_libcuda", None)
        if va and libcuda is not None:
            try:
                self.trim_to_tokens(0)
            except Exception:
                pass
            self.va_ptr = 0
            try:
                libcuda.cuMemAddressFree(ctypes.c_uint64(va), ctypes.c_size_t(self.total_virtual_bytes))
            except Exception:
                pass

    def __del__(self) -> None:
        self.release()
