"""Shared NVRTC compiler with automatic forward-compatible PTX fallback (`sm_80+`: RTX 30/40/50-series & future GPUs).

Compiles directly to native SASS CUBIN (`--gpu-architecture=sm_XY`) when supported by the installed
CUDA/PyTorch NVRTC library, and automatically falls back to forward-compatible PTX (`compute_90` ->
`compute_89` -> `compute_86` -> `compute_80`) so newer GPUs (e.g. Blackwell `sm_120` on an older
`cu124` venv, or future architectures) JIT-compile cleanly via the NVIDIA driver without failing.
"""

from __future__ import annotations

import ctypes
from typing import Any, List, Tuple

import torch


def compile_nvrtc_binary(
    dev_idx: int,
    source: str,
    prog_name: bytes,
    use_fast_math: bool = True,
    force_ptx_fallback: bool = False,
) -> Tuple[bytes, Any]:
    """Compiles `source` for `cuda:{dev_idx}` and returns `(cubin_or_ptx_bytes, libcuda)`."""
    from torch.cuda._utils import _get_gpu_rtc_library, _get_gpu_runtime_library

    with torch.cuda.device(dev_idx):
        libnvrtc = _get_gpu_rtc_library()
        libcuda = _get_gpu_runtime_library()
        props = torch.cuda.get_device_properties(dev_idx)
        base_opts: List[bytes] = ([b"--use_fast_math"] if use_fast_math else []) + [b"-default-device"]
        src_bytes = source.encode("utf-8")

        def _try_compile(arch_flag: bytes, want_cubin: bool) -> Tuple[bool, bytes, str]:
            opts = [arch_flag] + base_opts
            opts_arr = (ctypes.c_char_p * len(opts))(*opts)
            prog = ctypes.c_void_p()
            rc = libnvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, prog_name, 0, None, None)
            if rc != 0:
                return False, b"", f"nvrtcCreateProgram failed ({rc})"
            res = libnvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
            if res != 0:
                log_sz = ctypes.c_size_t()
                libnvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                libnvrtc.nvrtcGetProgramLog(prog, log_buf)
                libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return False, b"", log_buf.value.decode("utf-8", errors="replace")

            if want_cubin:
                cubin_sz = ctypes.c_size_t()
                rc_sz = libnvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
                if rc_sz == 0 and cubin_sz.value > 0:
                    cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
                    libnvrtc.nvrtcGetCUBIN(prog, cubin_buf)
                    libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    return True, cubin_buf.raw, ""

            ptx_sz = ctypes.c_size_t()
            rc_ptx = libnvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            if rc_ptx == 0 and ptx_sz.value > 0:
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                libnvrtc.nvrtcGetPTX(prog, ptx_buf)
                libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return True, ptx_buf.raw, ""

            libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            return False, b"", "Failed to extract CUBIN or PTX from compiled NVRTC program"

        native_arch = f"--gpu-architecture=sm_{props.major}{props.minor}".encode("utf-8")
        last_err = ""
        if not force_ptx_fallback:
            ok, out_bin, last_err = _try_compile(native_arch, want_cubin=True)
            if ok:
                return out_bin, libcuda

        # Forward-compatible PTX fallback for GPUs newer than the bundled NVRTC toolkit
        target_ver = props.major * 10 + props.minor
        for cand_ver in (120, 90, 89, 86, 80):
            if cand_ver > target_ver:
                continue
            ok, out_ptx, err = _try_compile(f"--gpu-architecture=compute_{cand_ver}".encode("utf-8"), want_cubin=False)
            if ok:
                return out_ptx, libcuda
            if not last_err:
                last_err = err

        raise RuntimeError(f"NVRTC compilation failed ({prog_name.decode('utf-8', errors='replace')}):\n{last_err}")
