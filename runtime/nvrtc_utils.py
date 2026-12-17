"""Shared NVRTC compiler with automatic forward-compatible PTX fallback (`sm_80+`: RTX 30/40/50-series & future GPUs).

Compiles directly to native SASS CUBIN (`--gpu-architecture=sm_XY` or `sm_XYa` for architecture-accelerated
Blackwell `sm_120a` NVFP4/MXFP8 kernels) when supported by the installed CUDA/PyTorch NVRTC library, and
automatically falls back to forward-compatible PTX (`compute_120` -> `compute_90` -> `compute_89` ->
`compute_86` -> `compute_80`) so newer GPUs JIT-compile cleanly via the NVIDIA driver without failing.
"""

from __future__ import annotations

import ctypes
from typing import Any, List, Optional, Tuple

import torch


def get_nvrtc_version() -> Tuple[int, int]:
    """Returns `(major, minor)` of the active `libnvrtc` shared library, or `(0, 0)` if unavailable."""
    try:
        from torch.cuda._utils import _get_gpu_rtc_library

        libnvrtc = _get_gpu_rtc_library()
        maj, minv = ctypes.c_int(0), ctypes.c_int(0)
        rc = libnvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))
        if rc == 0:
            return int(maj.value), int(minv.value)
    except Exception:
        pass
    return (0, 0)


def supports_sm120a_nvfp4(dev_idx: int = 0) -> bool:
    """Returns True iff `cuda:{dev_idx}` is a Blackwell `sm_120+` GPU and NVRTC >= 12.8 is available."""
    if not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = int(props.major) * 10 + int(props.minor)
        if cc < 120:
            return False
        maj, minv = get_nvrtc_version()
        return (maj, minv) >= (12, 8)
    except Exception:
        return False


def compile_nvrtc_binary(
    dev_idx: int,
    source: str,
    prog_name: bytes,
    use_fast_math: bool = True,
    force_ptx_fallback: bool = False,
    use_arch_accelerated: bool = False,
    target_arch_override: Optional[str] = None,
) -> Tuple[bytes, Any]:
    """Compiles `source` for `cuda:{dev_idx}` and returns `(cubin_or_ptx_bytes, libcuda)`.

    Args:
        use_arch_accelerated: If True on `sm_90` / `sm_100` / `sm_120`, targets `sm_XYa` (required by PTX 8.7+
            for Blackwell `kind::mxf4nvf4` / `kind::mxf8f6f4` block-scaled Tensor Core MMA instructions).
        target_arch_override: Optional explicit NVRTC architecture string (e.g. `"sm_120a"` or `"compute_120a"`)
            for offline cross-compilation / CI compile verification regardless of the host GPU.
    """
    from torch.cuda._utils import _get_gpu_rtc_library, _get_gpu_runtime_library

    libnvrtc = _get_gpu_rtc_library()
    libcuda = _get_gpu_runtime_library()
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

    if target_arch_override:
        want_cubin = target_arch_override.startswith("sm_") and not force_ptx_fallback
        ok, out_bin, err = _try_compile(f"--gpu-architecture={target_arch_override}".encode("utf-8"), want_cubin=want_cubin)
        if ok:
            return out_bin, libcuda
        raise RuntimeError(
            f"NVRTC compilation failed ({prog_name.decode('utf-8', errors='replace')}, arch={target_arch_override}):\n{err}"
        )

    with torch.cuda.device(dev_idx):
        props = torch.cuda.get_device_properties(dev_idx)
        cc_num = int(props.major) * 10 + int(props.minor)
        last_err = ""

        if not force_ptx_fallback:
            if use_arch_accelerated and cc_num in (90, 100, 120):
                accel_arch = f"--gpu-architecture=sm_{props.major}{props.minor}a".encode("utf-8")
                ok, out_bin, last_err = _try_compile(accel_arch, want_cubin=True)
                if ok:
                    return out_bin, libcuda
                accel_ptx = f"--gpu-architecture=compute_{props.major}{props.minor}a".encode("utf-8")
                ok, out_ptx, err_ptx = _try_compile(accel_ptx, want_cubin=False)
                if ok:
                    return out_ptx, libcuda
                if not last_err:
                    last_err = err_ptx

            native_arch = f"--gpu-architecture=sm_{props.major}{props.minor}".encode("utf-8")
            ok, out_bin, err = _try_compile(native_arch, want_cubin=True)
            if ok:
                return out_bin, libcuda
            if not last_err:
                last_err = err

        # Forward-compatible PTX fallback for GPUs newer than the bundled NVRTC toolkit
        for cand_ver in (120, 90, 89, 86, 80):
            if cand_ver > cc_num:
                continue
            ok, out_ptx, err = _try_compile(f"--gpu-architecture=compute_{cand_ver}".encode("utf-8"), want_cubin=False)
            if ok:
                return out_ptx, libcuda
            if not last_err:
                last_err = err

        raise RuntimeError(f"NVRTC compilation failed ({prog_name.decode('utf-8', errors='replace')}):\n{last_err}")
