"""Lightweight `.tmmu` Cartridge Delta / LoRA Patcher.

Applies small targeted weight edits onto an existing compiled `.tmmu` / `.nvm`
cartridge WITHOUT re-downloading 100+ GB checkpoints or recompiling routed MoE
experts, N-gram PLE tables, MTP heads, or Vision/Audio sidecars.

Supported patch modes (auto-detected from `--patch`):
  - Mode A (`peft_lora`): PEFT / safetensors LoRA (`adapter_model.safetensors` +
    `adapter_config.json`, local path or Hugging Face repo + optional `--subfolder`).
  - Mode B (`safetensors_override`): Selective BF16 tensor override from a Hugging
    Face or local safetensors repo (`model.safetensors.index.json` / `model.safetensors`).
    Fetches ONLY matching tensors via HTTP `Range` requests against safetensors
    headers + exact tensor byte slices (zero full-shard downloads).
  - Mode C (`gguf_lora`): Pure-Python GGUF v2/v3 LoRA adapter reader (`.gguf` local
    file or HF repo + optional `--subfolder`), with Qwen4 / Llama / Gemma key mapping.

Zero-copy cartridge cloning:
  - By default creates a new output cartridge directory (`--out <path>`), leaving
    the base cartridge completely untouched (`--in-place` is opt-in only).
  - Hardlinks all untouched files (`ple_host.safetensors`, `layer_XXX_pages.safetensors`,
    `vision.safetensors`, `mtp_*.safetensors`, untouched `layer_XXX_core.safetensors`,
    tokenizer/config files), falling back cleanly to symlink -> copy on cross-device
    or restricted filesystems.
  - Writes brand-new atomic files ONLY for modified `layer_XXX_core.safetensors`
    and `manifest.json` (with patch provenance).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

from runtime.quant_linear_phase_c import PhaseCQuantLinear


# ---------------------------------------------------------------------------
# Public Result & Constants
# ---------------------------------------------------------------------------

ProgressCallback = Callable[[str, str, Optional[float]], None]

_SAFETENSORS_DTYPE_MAP: Dict[str, Tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}

# GGUF block tensor stem -> standard Hugging Face / Qwen4 / Gemma4 relative module name
_GGUF_TO_HF_MODULE: Dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ssm_out": "linear_attn.out_proj",
    "ssm_in": "linear_attn.in_proj_qkv",
    "ssm_z": "linear_attn.in_proj_z",
    "ssm_a": "linear_attn.in_proj_a",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_b": "linear_attn.in_proj_b",
    "ssm_beta": "linear_attn.in_proj_b",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_exps": "mlp.experts.gate_proj",
    "ffn_up_exps": "mlp.experts.up_proj",
    "ffn_down_exps": "mlp.experts.down_proj",
}

_GGML_TYPE_DTYPE: Dict[int, Tuple[torch.dtype, int]] = {
    0: (torch.float32, 4),    # GGML_TYPE_F32
    1: (torch.float16, 2),    # GGML_TYPE_F16
    30: (torch.bfloat16, 2),  # GGML_TYPE_BF16
}

_GGUF_VALUE_SCALAR_FMT: Dict[int, str] = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


@dataclass
class PatchResult:
    out_dir: str
    base_dir: str
    source: str
    mode: str
    scale: float
    num_tensors_patched: int
    modified_layers: List[int] = field(default_factory=list)
    patched_targets: List[str] = field(default_factory=list)
    skipped_targets: List[str] = field(default_factory=list)
    clone_strategy: str = "hardlink"
    reused_cached: bool = False
    elapsed_s: float = 0.0

    def to_manifest_entry(self, subfolder: Optional[str] = None, revision: Optional[str] = None) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "source": self.source,
            "mode": self.mode,
            "scale": float(self.scale),
            "num_tensors_patched": int(self.num_tensors_patched),
            "modified_layers": [int(i) for i in sorted(self.modified_layers)],
        }
        if subfolder:
            entry["subfolder"] = str(subfolder)
        if revision:
            entry["revision"] = str(revision)
        return entry


# ---------------------------------------------------------------------------
# Key Normalization & Filter Parsing
# ---------------------------------------------------------------------------

_LAYER_PREFIX_RE = re.compile(
    r"^(?:(?:base_model\.model\.)+)?"
    r"(?:(?:model\.)?(?:language_model\.)?(?:model\.)?(?:layers|h|blocks)|transformer\.h|blk)\.(\d+)\.(.+)$"
)
_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def normalize_target_key(raw_key: str) -> Tuple[Optional[int], str, Optional[str]]:
    """Normalizes HF / PEFT / Qwen4 / Gemma4 / GGUF tensor names.

    Returns `(layer_idx, rel_module_name, lora_role)` where:
      - `layer_idx` is an integer layer index if the tensor belongs to a transformer
        layer, or `None` for non-layer tensors (e.g. `lm_head`, `embed_tokens`).
      - `rel_module_name` is the module path inside `layer_XXX_core.safetensors`
        without leading `layer.` or trailing `.weight` (e.g. `"linear_attn.out_proj"`,
        `"self_attn.o_proj"`, `"mlp.shared_expert.down_proj"`).
      - `lora_role` is `"A"`, `"B"`, or `None` (for full BF16 replacement tensors).
    """
    k = str(raw_key).strip()
    while k.startswith("base_model.model."):
        k = k[len("base_model.model."):]

    lora_role: Optional[str] = None
    # PEFT LoRA suffixes: `.lora_A.weight`, `.lora_A.default.weight`, `.lora_A`, etc.
    peft_m = re.search(r"\.(lora_[ABab])(?:\.[^.]+)?(?:\.weight)?$", k)
    if peft_m is not None:
        tag = peft_m.group(1).lower()
        lora_role = "A" if tag == "lora_a" else "B"
        k = k[: peft_m.start()]
    elif k.endswith(".weight"):
        k = k[: -len(".weight")]

    # GGUF block format: `blk.<N>.<stem>(.weight)?`
    gg_m = _GGUF_BLK_RE.match(k)
    if gg_m is not None:
        layer_idx = int(gg_m.group(1))
        stem = gg_m.group(2)
        if stem.endswith(".weight"):
            stem = stem[: -len(".weight")]
        mapped = _GGUF_TO_HF_MODULE.get(stem, stem)
        return layer_idx, mapped, lora_role

    # Standard HF / Qwen4 / Gemma4 / Llama / GPT layer prefixes
    m = _LAYER_PREFIX_RE.match(k)
    if m is not None:
        layer_idx = int(m.group(1))
        rel = m.group(2)
        if rel.endswith(".weight"):
            rel = rel[: -len(".weight")]
        return layer_idx, rel, lora_role

    # Cartridge-internal `layer.<rel>` fallback (no layer index embedded)
    if k.startswith("layer."):
        k = k[len("layer."):]
    if k.endswith(".weight"):
        k = k[: -len(".weight")]
    return None, k, lora_role


def is_routed_expert_target(rel_mod: str) -> bool:
    """Returns True if `rel_mod` targets routed MoE expert pages (`layer_XXX_pages.safetensors`)."""
    s = rel_mod.strip().lower()
    if "shared_expert" in s or "shared_experts" in s:
        return False
    tokens = s.split(".")
    if any(t in ("experts", "switch_mlp", "block_sparse_moe") for t in tokens):
        # Allow router gate if named `block_sparse_moe.gate`, reject expert projections
        if tokens[-1] in ("gate", "router"):
            return False
        return True
    if "_exps" in s:
        return True
    return False


def parse_layer_spec(layers_spec: Optional[str], num_layers: Optional[int] = None) -> Optional[Set[int]]:
    """Parses a layer filter string like `'18-39'` or `'0,2,18-39'` into a set of layer indices."""
    if layers_spec is None or not str(layers_spec).strip():
        return None
    raw = str(layers_spec).strip()
    if raw.lower() in ("all", "*"):
        return None
    out: Set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        rng_m = re.match(r"^(\d+)\s*(?:-|\.\.)\s*(\d+)$", tok)
        if rng_m is not None:
            a, b = int(rng_m.group(1)), int(rng_m.group(2))
            if a > b:
                a, b = b, a
            out.update(range(a, b + 1))
        elif tok.isdigit():
            out.add(int(tok))
        else:
            raise ValueError(f"Invalid layer range token `{tok}` in `{layers_spec}`.")
    if num_layers is not None:
        out = {i for i in out if 0 <= i < num_layers}
    return out


def parse_target_modules(modules_spec: Optional[str]) -> Optional[List[str]]:
    """Parses comma-separated target module filters like `'linear_attn.out_proj,self_attn.o_proj'`."""
    if modules_spec is None or not str(modules_spec).strip():
        return None
    raw = str(modules_spec).strip()
    if raw.lower() in ("all", "*"):
        return None
    items: List[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok.endswith(".weight"):
            tok = tok[: -len(".weight")]
        items.append(tok)
    return items or None


def matches_target_modules(rel_mod: str, target_modules: Optional[Sequence[str]]) -> bool:
    """Checks whether `rel_mod` matches any pattern in `target_modules` (exact, dotted suffix, or leaf)."""
    if not target_modules:
        return True
    for pat in target_modules:
        if rel_mod == pat or rel_mod.endswith("." + pat):
            return True
    return False


# ---------------------------------------------------------------------------
# PhaseCQuantLinear Exact Dequantize & Requantize
# ---------------------------------------------------------------------------

@torch.no_grad()
def dequantize_phase_c_weight(
    q_weight: torch.Tensor,
    scale: torch.Tensor,
    quant_mode: str,
    in_features: int,
    out_features: int,
    group_size: int = 64,
    wmin: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantizes a stored `PhaseCQuantLinear` weight back to FP32 `[out_features, in_features]`."""
    mode = str(quant_mode).strip().lower()
    if mode == "int8":
        w_f32 = q_weight.to(torch.float32) * scale.to(torch.float32)
        return w_f32[:out_features, :in_features].contiguous()
    if mode == "fp8":
        q_fp8 = q_weight.view(torch.float8_e4m3fn) if q_weight.dtype == torch.uint8 else q_weight
        w_f32 = q_fp8.to(torch.float32) * scale.to(torch.float32)
        return w_f32[:out_features, :in_features].contiguous()
    if mode == "int4":
        if wmin is None:
            raise ValueError("`wmin` tensor is required to dequantize `int4` PhaseCQuantLinear weights.")
        q_u8 = q_weight.to(torch.uint8)
        d_pad = int(q_u8.shape[1]) * 2
        n_groups = int(wmin.shape[1])
        lo = (q_u8 & 0x0F).to(torch.float32)
        hi = ((q_u8 >> 4) & 0x0F).to(torch.float32)
        unpacked = torch.stack([lo, hi], dim=-1).reshape(int(out_features), n_groups, int(group_size))
        w_pad = (unpacked * scale.to(torch.float32) + wmin.to(torch.float32)).reshape(int(out_features), d_pad)
        return w_pad[:, : int(in_features)].contiguous()
    raise ValueError(f"Unsupported PhaseCQuantLinear quant_mode `{quant_mode}`.")


@torch.no_grad()
def requantize_phase_c_weight(
    weight_fp32: torch.Tensor,
    quant_mode: str,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Re-quantizes an FP32 `[out_features, in_features]` weight via `PhaseCQuantLinear.from_linear`."""
    if weight_fp32.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight_fp32.shape)}.")
    out_features, in_features = int(weight_fp32.shape[0]), int(weight_fp32.shape[1])
    lin = nn.Linear(in_features, out_features, bias=(bias is not None), device="meta")
    lin.weight = nn.Parameter(weight_fp32.detach().to(device="cpu", dtype=torch.float32), requires_grad=False)
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().to(device="cpu", dtype=scale_dtype), requires_grad=False)
    qlin = PhaseCQuantLinear.from_linear(
        lin,
        quant_mode=str(quant_mode).strip().lower(),
        group_size=int(group_size),
        target_device=device,
        scale_dtype=scale_dtype,
    )
    out: Dict[str, torch.Tensor] = {
        "q_weight": qlin.q_weight.detach().to("cpu").contiguous(),
        "scale": qlin.scale.detach().to("cpu").contiguous(),
    }
    if qlin.wmin is not None:
        out["wmin"] = qlin.wmin.detach().to("cpu").contiguous()
    if qlin.bias is not None:
        out["bias"] = qlin.bias.detach().to("cpu").contiguous()
    return out


# ---------------------------------------------------------------------------
# HTTP Range-Request Safetensors & HF Helpers (Zero Full-Shard Downloads)
# ---------------------------------------------------------------------------

class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strips `Authorization` header when redirecting across origins (e.g. HF Hub -> CDN/Xet)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_host = urllib.parse.urlparse(req.full_url).netloc.lower()
            new_host = urllib.parse.urlparse(newurl).netloc.lower()
            if orig_host != new_host:
                new_req.headers.pop("Authorization", None)
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_RANGE_OPENER = urllib.request.build_opener(_SafeAuthRedirectHandler())


def _get_hf_token() -> Optional[str]:
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if tok:
            return str(tok).strip()
    except Exception:
        pass
    return None


def _http_fetch_range(url: str, start: int, end_inclusive: int, token: Optional[str] = None, retries: int = 3) -> bytes:
    """Fetches `[start, end_inclusive]` bytes via HTTP `Range` request with retries."""
    expected_len = end_inclusive - start + 1
    headers = {
        "Range": f"bytes={start}-{end_inclusive}",
        "User-Agent": "TensorMMU-Patcher/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with _RANGE_OPENER.open(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != expected_len:
                raise IOError(
                    f"HTTP Range {start}-{end_inclusive} returned {len(data)} bytes (expected {expected_len})."
                )
            return data
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Failed HTTP Range fetch {start}-{end_inclusive} from `{url}`: {last_exc}") from last_exc


def _bytes_to_tensor(raw: bytes, dtype_str: str, shape: Sequence[int]) -> torch.Tensor:
    if dtype_str not in _SAFETENSORS_DTYPE_MAP:
        raise ValueError(f"Unsupported safetensors dtype `{dtype_str}`.")
    tdtype, itemsize = _SAFETENSORS_DTYPE_MAP[dtype_str]
    numel = 1
    for d in shape:
        numel *= int(d)
    expected = numel * itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Tensor byte size mismatch for dtype={dtype_str} shape={tuple(shape)}: got {len(raw)}, expected {expected}."
        )
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=tdtype).reshape(tuple(int(d) for d in shape)).clone()


def fetch_remote_safetensors_tensors(
    repo_id: str,
    shard_filename: str,
    tensor_keys: Sequence[str],
    revision: Optional[str] = None,
    subfolder: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Fetches ONLY `tensor_keys` from a remote HF `.safetensors` shard using HTTP `Range` requests."""
    from huggingface_hub import hf_hub_url

    rel_file = f"{subfolder.strip('/')}/{shard_filename}" if subfolder else shard_filename
    url = hf_hub_url(repo_id=repo_id, filename=rel_file, revision=revision or "main")
    token = _get_hf_token()

    hdr_len_bytes = _http_fetch_range(url, 0, 7, token=token)
    header_len = struct.unpack("<Q", hdr_len_bytes)[0]
    header_bytes = _http_fetch_range(url, 8, 8 + header_len - 1, token=token)
    header = json.loads(header_bytes.decode("utf-8"))
    data_base = 8 + header_len

    out: Dict[str, torch.Tensor] = {}
    for k in tensor_keys:
        if k not in header:
            raise KeyError(f"Tensor `{k}` not found in remote safetensors shard `{rel_file}` of `{repo_id}`.")
        meta = header[k]
        off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        if off_end <= off_start:
            continue
        raw = _http_fetch_range(url, data_base + off_start, data_base + off_end - 1, token=token)
        out[k] = _bytes_to_tensor(raw, str(meta["dtype"]), meta["shape"])
    return out


def read_local_safetensors_tensors(filepath: str, tensor_keys: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Reads ONLY `tensor_keys` from a local `.safetensors` file without mapping unrelated tensors."""
    out: Dict[str, torch.Tensor] = {}
    with safe_open(filepath, framework="pt", device="cpu") as sf:
        for k in tensor_keys:
            out[k] = sf.get_tensor(k).clone()
    return out


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 LoRA Reader (Zero `gguf` Pip Dependency)
# ---------------------------------------------------------------------------

def _read_gguf_string(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_or_read_gguf_value(f: Any, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _read_gguf_string(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_skip_or_read_gguf_value(f, elem_type) for _ in range(count)]
    fmt = _GGUF_VALUE_SCALAR_FMT.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata value type `{vtype}`.")
    sz = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(sz))[0]


def load_gguf_lora_tensors(gguf_path: str) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Parses a GGUF v2/v3 LoRA adapter file into `(metadata_kv, tensors_dict)`.

    Tensor shapes are returned in PyTorch row-major order `(ne1, ne0)` so that
    for standard llama.cpp LoRA tensors:
      - `lora_a`: `(r, in_features)`
      - `lora_b`: `(out_features, r)`
      - `delta = lora_b @ lora_a` -> `(out_features, in_features)`
    """
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"`{gguf_path}` is not a valid GGUF file (magic={magic!r}).")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in `{gguf_path}` (expected 2 or 3).")

        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_gguf_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            kv[k] = _skip_or_read_gguf_value(f, vtype)

        alignment = int(kv.get("general.alignment", 32))
        tensor_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims_ggml = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, rel_offset = struct.unpack("<IQ", f.read(12))
            tensor_infos.append((name, dims_ggml, ggml_type, rel_offset))

        cur_pos = f.tell()
        data_offset = ((cur_pos + alignment - 1) // alignment) * alignment

        tensors: Dict[str, torch.Tensor] = {}
        for name, dims_ggml, ggml_type, rel_offset in tensor_infos:
            if ggml_type not in _GGML_TYPE_DTYPE:
                raise ValueError(
                    f"Unsupported GGML tensor dtype `{ggml_type}` for LoRA tensor `{name}` in `{gguf_path}` "
                    "(only F32=0, F16=1, BF16=30 are supported)."
                )
            tdtype, itemsize = _GGML_TYPE_DTYPE[ggml_type]
            # GGUF stores dims innermost-first `(ne0, ne1, ...)`; PyTorch C-order is reversed `(..., ne1, ne0)`
            torch_shape = tuple(int(d) for d in reversed(dims_ggml))
            numel = 1
            for d in torch_shape:
                numel *= d
            f.seek(data_offset + rel_offset)
            raw = f.read(numel * itemsize)
            if len(raw) != numel * itemsize:
                raise IOError(f"Truncated tensor `{name}` in `{gguf_path}`.")
            tensors[name] = torch.frombuffer(bytearray(raw), dtype=tdtype).reshape(torch_shape).clone()
    return kv, tensors


# ---------------------------------------------------------------------------
# Patch Source Resolution & Mode Auto-Detection
# ---------------------------------------------------------------------------

def _is_hf_repo_id(spec: str) -> bool:
    if not spec or os.path.exists(spec):
        return False
    clean = spec.strip().rstrip("/")
    parts = clean.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts) and not clean.startswith(".") and ":" not in clean


def _hf_list_files(repo_id: str, revision: Optional[str] = None) -> List[str]:
    from huggingface_hub import HfApi

    api = HfApi(token=_get_hf_token())
    return list(api.list_repo_files(repo_id=repo_id, revision=revision or "main"))


def _hf_download_small(
    repo_id: str,
    filename: str,
    revision: Optional[str] = None,
    subfolder: Optional[str] = None,
) -> str:
    from huggingface_hub import hf_hub_download

    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "revision": revision or "main",
    }
    if subfolder:
        kwargs["subfolder"] = subfolder.strip("/")
    tok = _get_hf_token()
    if tok:
        kwargs["token"] = tok
    return hf_hub_download(**kwargs)


def _extract_notice_modified_keys(notice_text: str, valid_keys: Set[str]) -> List[str]:
    """Extracts exact tensor keys listed in a repo's `NOTICE.txt` that match `weight_map`."""
    found: List[str] = []
    seen: Set[str] = set()
    for raw_line in notice_text.splitlines():
        line = raw_line.strip().lstrip("-* ").strip("`")
        if line in valid_keys and line not in seen:
            seen.add(line)
            found.append(line)
    return found


def _resolve_patch_operations(
    patch_spec: str,
    manifest: Dict[str, Any],
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    scale: float = 1.0,
    layers_filter: Optional[Set[int]] = None,
    target_modules: Optional[Sequence[str]] = None,
    allow_missing: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[str, Dict[Tuple[int, str], Tuple[str, torch.Tensor]], List[str]]:
    """Resolves a patch source into per-`(layer_idx, rel_mod)` operations.

    Returns:
      `(mode, ops, skipped_targets)` where `ops[(layer_idx, rel_mod)]` is either:
        - `("delta", delta_fp32)` for LoRA modes (`peft_lora`, `gguf_lora`), or
        - `("replace", weight_tensor)` for BF16 override mode (`safetensors_override`).
    """
    def _log(msg: str, pct: Optional[float] = None) -> None:
        print(f"[TensorMMU:patch] {msg}", flush=True)
        if progress_cb is not None:
            progress_cb("patching", msg, pct)

    sub_clean = subfolder.strip("/") if subfolder else None
    is_remote = _is_hf_repo_id(patch_spec)
    skipped: List[str] = []

    def _reject_or_skip(raw_label: str, reason: str) -> None:
        if allow_missing:
            print(f"[TensorMMU:patch] WARNING: skipping `{raw_label}` ({reason}).", flush=True)
            skipped.append(raw_label)
            return
        raise ValueError(f"Patch target `{raw_label}` cannot be applied: {reason} (pass `--allow-missing` to skip).")

    # -----------------------------------------------------------------------
    # 1. Detect Mode (peft_lora vs gguf_lora vs safetensors_override)
    # -----------------------------------------------------------------------
    mode: str = ""
    peft_weights_path: Optional[str] = None
    peft_config: Dict[str, Any] = {}
    gguf_file_path: Optional[str] = None
    st_index_path: Optional[str] = None
    st_single_path: Optional[str] = None
    remote_files: List[str] = []

    if not is_remote:
        p_abs = os.path.abspath(patch_spec)
        if sub_clean and os.path.isdir(p_abs):
            p_abs = os.path.join(p_abs, sub_clean)
        if not os.path.exists(p_abs):
            raise FileNotFoundError(f"Patch source `{patch_spec}` does not exist locally and is not a valid HF repo ID.")

        if os.path.isfile(p_abs):
            low = p_abs.lower()
            if low.endswith(".gguf"):
                mode = "gguf_lora"
                gguf_file_path = p_abs
            elif low.endswith(".safetensors"):
                # Inspect keys to distinguish PEFT LoRA vs BF16 override safetensors
                with safe_open(p_abs, framework="pt", device="cpu") as sf:
                    sample_keys = list(sf.keys())
                if any("lora_a" in k.lower() or "lora_b" in k.lower() for k in sample_keys):
                    mode = "peft_lora"
                    peft_weights_path = p_abs
                    cfg_cand = os.path.join(os.path.dirname(p_abs), "adapter_config.json")
                    if os.path.isfile(cfg_cand):
                        with open(cfg_cand, "r", encoding="utf-8") as f:
                            peft_config = json.load(f)
                else:
                    mode = "safetensors_override"
                    st_single_path = p_abs
            else:
                raise ValueError(f"Unsupported local patch file `{p_abs}` (expected `.safetensors`, `.gguf`, or directory).")
        else:
            # Local directory
            cand_adapter = os.path.join(p_abs, "adapter_model.safetensors")
            cand_cfg = os.path.join(p_abs, "adapter_config.json")
            cand_idx = os.path.join(p_abs, "model.safetensors.index.json")
            cand_single = os.path.join(p_abs, "model.safetensors")
            gguf_cands = [os.path.join(p_abs, fn) for fn in sorted(os.listdir(p_abs)) if fn.lower().endswith(".gguf")]
            if os.path.isfile(cand_adapter):
                mode = "peft_lora"
                peft_weights_path = cand_adapter
                if os.path.isfile(cand_cfg):
                    with open(cand_cfg, "r", encoding="utf-8") as f:
                        peft_config = json.load(f)
            elif os.path.isfile(cand_idx):
                mode = "safetensors_override"
                st_index_path = cand_idx
            elif os.path.isfile(cand_single):
                mode = "safetensors_override"
                st_single_path = cand_single
            elif len(gguf_cands) == 1:
                mode = "gguf_lora"
                gguf_file_path = gguf_cands[0]
            else:
                raise ValueError(
                    f"Could not detect patch format in local directory `{p_abs}` "
                    "(expected `adapter_model.safetensors`, `model.safetensors.index.json`, `model.safetensors`, or a `.gguf` LoRA)."
                )
    else:
        _log(f"Inspecting Hugging Face repo `{patch_spec}` (subfolder={sub_clean or 'root'})...", 5.0)
        remote_files = _hf_list_files(patch_spec, revision=revision)
        prefix = f"{sub_clean}/" if sub_clean else ""
        scoped = [f[len(prefix):] for f in remote_files if f.startswith(prefix)] if prefix else list(remote_files)

        # Direct filename passed via `--subfolder` (e.g. `lora/Qwen4-...-LoRA.gguf`)
        if sub_clean and sub_clean in remote_files and sub_clean.lower().endswith(".gguf"):
            mode = "gguf_lora"
            gguf_file_path = _hf_download_small(patch_spec, sub_clean, revision=revision)
        elif "adapter_model.safetensors" in scoped:
            mode = "peft_lora"
            peft_weights_path = _hf_download_small(
                patch_spec, "adapter_model.safetensors", revision=revision, subfolder=sub_clean
            )
            if "adapter_config.json" in scoped:
                cfg_p = _hf_download_small(
                    patch_spec, "adapter_config.json", revision=revision, subfolder=sub_clean
                )
                with open(cfg_p, "r", encoding="utf-8") as f:
                    peft_config = json.load(f)
        elif "model.safetensors.index.json" in scoped:
            mode = "safetensors_override"
            st_index_path = _hf_download_small(
                patch_spec, "model.safetensors.index.json", revision=revision, subfolder=sub_clean
            )
        elif "model.safetensors" in scoped:
            mode = "safetensors_override"
            st_single_path = "REMOTE_SINGLE:model.safetensors"
        else:
            # Check for a GGUF LoRA in scoped files (prefer `*lora*.gguf`)
            gg_lora_files = [fn for fn in scoped if fn.lower().endswith(".gguf") and "lora" in fn.lower()]
            if len(gg_lora_files) == 1:
                mode = "gguf_lora"
                gguf_file_path = _hf_download_small(
                    patch_spec, gg_lora_files[0], revision=revision, subfolder=sub_clean
                )
            elif len(gg_lora_files) > 1:
                raise ValueError(
                    f"Multiple GGUF LoRA files found in `{patch_spec}`: {gg_lora_files}. "
                    "Pass `--subfolder <path/to/file.gguf>` to select one."
                )
            else:
                raise ValueError(
                    f"No supported patch files found in `{patch_spec}` (subfolder={sub_clean!r}). "
                    "Expected `adapter_model.safetensors`, `model.safetensors.index.json`, `model.safetensors`, or a `*lora*.gguf`."
                )

    # -----------------------------------------------------------------------
    # 2. Build Per-Tensor Patch Operations
    # -----------------------------------------------------------------------
    ops: Dict[Tuple[int, str], Tuple[str, torch.Tensor]] = {}
    layers_meta = manifest.get("layers") or {}

    if mode == "peft_lora":
        assert peft_weights_path is not None
        if peft_config.get("use_dora"):
            raise ValueError("DoRA (`use_dora=true`) adapters are not yet supported by `tmmu patch`.")
        default_r = peft_config.get("r")
        default_alpha = peft_config.get("lora_alpha")
        use_rslora = bool(peft_config.get("use_rslora", False))
        alpha_pattern: Dict[str, Any] = dict(peft_config.get("alpha_pattern") or {})
        rank_pattern: Dict[str, Any] = dict(peft_config.get("rank_pattern") or {})

        pairs: Dict[Tuple[Optional[int], str], Dict[str, Tuple[str, torch.Tensor]]] = {}
        with safe_open(peft_weights_path, framework="pt", device="cpu") as sf:
            for raw_k in sorted(sf.keys()):
                l_idx, rel_mod, role = normalize_target_key(raw_k)
                if role not in ("A", "B"):
                    continue
                if layers_filter is not None and (l_idx is None or l_idx not in layers_filter):
                    continue
                if not matches_target_modules(rel_mod, target_modules):
                    continue
                pairs.setdefault((l_idx, rel_mod), {})[role] = (raw_k, sf.get_tensor(raw_k))

        if not pairs:
            raise ValueError(f"No matching LoRA A/B pairs found in `{peft_weights_path}`.")

        _log(f"Computing {len(pairs)} PEFT LoRA deltas (scale={scale})...", 30.0)
        for (l_idx, rel_mod), ab in sorted(pairs.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0], kv[0][1])):
            label = f"layers.{l_idx}.{rel_mod}" if l_idx is not None else rel_mod
            if "A" not in ab or "B" not in ab:
                _reject_or_skip(label, "incomplete LoRA pair (missing lora_A or lora_B)")
                continue
            if is_routed_expert_target(rel_mod):
                _reject_or_skip(label, "targets routed MoE expert pages (`layer_XXX_pages.safetensors`)")
                continue
            if l_idx is None or str(l_idx) not in layers_meta:
                _reject_or_skip(label, "does not map to a transformer layer in `manifest.json`")
                continue

            raw_a_key, a_t = ab["A"]
            _raw_b_key, b_t = ab["B"]
            a_f32 = a_t.to(torch.float32)
            b_f32 = b_t.to(torch.float32)
            if a_f32.ndim != 2 or b_f32.ndim != 2:
                _reject_or_skip(label, f"expected 2D LoRA tensors, got A={tuple(a_f32.shape)} B={tuple(b_f32.shape)}")
                continue
            r_eff = int(a_f32.shape[0])
            if int(b_f32.shape[1]) != r_eff:
                _reject_or_skip(label, f"rank mismatch between A={tuple(a_f32.shape)} and B={tuple(b_f32.shape)}")
                continue

            # Resolve per-module alpha/rank overrides if specified in adapter_config.json
            mod_alpha = default_alpha
            mod_r = default_r or r_eff
            for pat, val in alpha_pattern.items():
                if pat in raw_a_key or pat == rel_mod or rel_mod.endswith("." + pat):
                    mod_alpha = val
                    break
            for pat, val in rank_pattern.items():
                if pat in raw_a_key or pat == rel_mod or rel_mod.endswith("." + pat):
                    mod_r = val
                    break
            if mod_alpha is None:
                mod_alpha = float(mod_r)
            denom = math.sqrt(float(mod_r)) if use_rslora else float(mod_r)
            eff_scale = (float(mod_alpha) / max(denom, 1e-12)) * float(scale)
            delta = (b_f32 @ a_f32) * eff_scale
            ops[(l_idx, rel_mod)] = ("delta", delta)

    elif mode == "gguf_lora":
        assert gguf_file_path is not None
        _log(f"Reading GGUF LoRA `{os.path.basename(gguf_file_path)}`...", 20.0)
        gg_kv, gg_tensors = load_gguf_lora_tensors(gguf_file_path)
        gg_alpha = gg_kv.get("adapter.lora.alpha")

        pairs_gg: Dict[Tuple[Optional[int], str], Dict[str, torch.Tensor]] = {}
        for raw_k, t in gg_tensors.items():
            l_idx, rel_mod, role = normalize_target_key(raw_k)
            if role not in ("A", "B"):
                continue
            if layers_filter is not None and (l_idx is None or l_idx not in layers_filter):
                continue
            if not matches_target_modules(rel_mod, target_modules):
                continue
            pairs_gg.setdefault((l_idx, rel_mod), {})[role] = t

        if not pairs_gg:
            raise ValueError(f"No matching GGUF LoRA A/B pairs found in `{gguf_file_path}`.")

        _log(f"Computing {len(pairs_gg)} GGUF LoRA deltas (alpha={gg_alpha}, scale={scale})...", 35.0)
        for (l_idx, rel_mod), ab in sorted(pairs_gg.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0], kv[0][1])):
            label = f"layers.{l_idx}.{rel_mod}" if l_idx is not None else rel_mod
            if "A" not in ab or "B" not in ab:
                _reject_or_skip(label, "incomplete GGUF LoRA pair (missing lora_a or lora_b)")
                continue
            if is_routed_expert_target(rel_mod):
                _reject_or_skip(label, "targets routed MoE expert pages (`layer_XXX_pages.safetensors`)")
                continue
            if l_idx is None or str(l_idx) not in layers_meta:
                _reject_or_skip(label, "does not map to a transformer layer in `manifest.json`")
                continue
            a_f32 = ab["A"].to(torch.float32)
            b_f32 = ab["B"].to(torch.float32)
            r_eff = int(a_f32.shape[0])
            if int(b_f32.shape[1]) != r_eff:
                _reject_or_skip(label, f"rank mismatch between A={tuple(a_f32.shape)} and B={tuple(b_f32.shape)}")
                continue
            alpha_scale = (float(gg_alpha) / float(r_eff)) if gg_alpha is not None else 1.0
            delta = (b_f32 @ a_f32) * (alpha_scale * float(scale))
            ops[(l_idx, rel_mod)] = ("delta", delta)

    elif mode == "safetensors_override":
        if abs(float(scale) - 1.0) > 1e-6:
            print(
                f"[TensorMMU:patch] Note: `--scale {scale}` blends BF16 override via "
                f"`(1 - scale) * base + scale * override`.",
                flush=True,
            )

        weight_map: Dict[str, str] = {}
        local_root_dir = ""
        if st_index_path is not None:
            with open(st_index_path, "r", encoding="utf-8") as f:
                idx_data = json.load(f)
            weight_map = dict(idx_data.get("weight_map") or {})
            local_root_dir = os.path.dirname(st_index_path)
        elif st_single_path is not None:
            if st_single_path.startswith("REMOTE_SINGLE:"):
                shard_fn = st_single_path.split(":", 1)[1]
                from huggingface_hub import hf_hub_url

                rel_f = f"{sub_clean}/{shard_fn}" if sub_clean else shard_fn
                url = hf_hub_url(repo_id=patch_spec, filename=rel_f, revision=revision or "main")
                tok = _get_hf_token()
                hlen = struct.unpack("<Q", _http_fetch_range(url, 0, 7, token=tok))[0]
                hdr = json.loads(_http_fetch_range(url, 8, 8 + hlen - 1, token=tok).decode("utf-8"))
                weight_map = {k: shard_fn for k in hdr.keys() if k != "__metadata__"}
            else:
                local_root_dir = os.path.dirname(st_single_path)
                shard_fn = os.path.basename(st_single_path)
                with safe_open(st_single_path, framework="pt", device="cpu") as sf:
                    weight_map = {k: shard_fn for k in sf.keys()}

        # If neither `--layers` nor `--target-modules` was given on a full multi-shard checkpoint,
        # check for an explicit `NOTICE.txt` modified-tensor list so repos like
        # `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` work out of the box without downloading 110 GB.
        selected_raw_keys: Optional[Set[str]] = None
        if layers_filter is None and target_modules is None and len(weight_map) > 128:
            notice_text: Optional[str] = None
            if is_remote:
                prefix = f"{sub_clean}/" if sub_clean else ""
                notice_rel = f"{prefix}NOTICE.txt"
                if notice_rel in remote_files:
                    try:
                        n_path = _hf_download_small(
                            patch_spec, "NOTICE.txt", revision=revision, subfolder=sub_clean
                        )
                        with open(n_path, "r", encoding="utf-8", errors="ignore") as nf:
                            notice_text = nf.read()
                    except Exception:
                        notice_text = None
            elif local_root_dir:
                cand_n = os.path.join(local_root_dir, "NOTICE.txt")
                if os.path.isfile(cand_n):
                    with open(cand_n, "r", encoding="utf-8", errors="ignore") as nf:
                        notice_text = nf.read()

            if notice_text:
                notice_keys = _extract_notice_modified_keys(notice_text, set(weight_map.keys()))
                if notice_keys:
                    selected_raw_keys = set(notice_keys)
                    _log(
                        f"Auto-detected {len(notice_keys)} modified tensor key(s) from `NOTICE.txt` "
                        "(pass `--layers` / `--target-modules` to override).",
                        15.0,
                    )

            if selected_raw_keys is None:
                raise ValueError(
                    f"`{patch_spec}` is a full safetensors checkpoint ({len(weight_map)} tensors) with no "
                    "`NOTICE.txt` modified-tensor list. Specify `--layers` and/or `--target-modules` "
                    "(e.g. `--layers 18-39 --target-modules linear_attn.out_proj,self_attn.o_proj,mlp.shared_expert.down_proj`) "
                    "to select which core tensors to override without downloading the whole model."
                )

        # Group matching keys by shard so we read each shard's header at most once
        shard_to_keys: Dict[str, List[Tuple[str, int, str]]] = {}
        for raw_k, shard_fn in sorted(weight_map.items()):
            if selected_raw_keys is not None and raw_k not in selected_raw_keys:
                continue
            l_idx, rel_mod, role = normalize_target_key(raw_k)
            if role is not None:
                continue
            if layers_filter is not None and (l_idx is None or l_idx not in layers_filter):
                continue
            if not matches_target_modules(rel_mod, target_modules):
                continue
            if is_routed_expert_target(rel_mod):
                if target_modules is not None or selected_raw_keys is not None:
                    _reject_or_skip(raw_k, "targets routed MoE expert pages (`layer_XXX_pages.safetensors`)")
                continue
            if l_idx is None or str(l_idx) not in layers_meta:
                if selected_raw_keys is not None or target_modules is not None:
                    _reject_or_skip(raw_k, "does not map to a transformer layer in `manifest.json`")
                continue
            shard_to_keys.setdefault(shard_fn, []).append((raw_k, l_idx, rel_mod))

        total_keys = sum(len(v) for v in shard_to_keys.values())
        if total_keys == 0:
            raise ValueError(
                f"No tensors matched filters (layers={layers_filter}, target_modules={target_modules}) in `{patch_spec}`."
            )

        _log(
            f"Fetching {total_keys} BF16 tensor(s) across {len(shard_to_keys)} shard(s) via exact byte-range reads...",
            20.0,
        )
        done_keys = 0
        for s_i, (shard_fn, key_entries) in enumerate(sorted(shard_to_keys.items())):
            raw_key_list = [e[0] for e in key_entries]
            if is_remote:
                fetched = fetch_remote_safetensors_tensors(
                    repo_id=patch_spec,
                    shard_filename=shard_fn,
                    tensor_keys=raw_key_list,
                    revision=revision,
                    subfolder=sub_clean,
                )
            else:
                local_shard = os.path.join(local_root_dir, shard_fn)
                fetched = read_local_safetensors_tensors(local_shard, raw_key_list)
            for raw_k, l_idx, rel_mod in key_entries:
                ops[(l_idx, rel_mod)] = ("replace", fetched[raw_k])
                done_keys += 1
            pct = 20.0 + 45.0 * (float(done_keys) / float(max(1, total_keys)))
            _log(f"Fetched shard {s_i + 1}/{len(shard_to_keys)} (`{shard_fn}`: {len(key_entries)} tensors)", pct)

    return mode, ops, skipped


# ---------------------------------------------------------------------------
# Zero-Copy Cartridge Cloner & Core Tensor Patcher
# ---------------------------------------------------------------------------

def _link_or_copy_file(src: str, dst: str) -> str:
    """Clones `src` -> `dst` via hardlink, falling back to symlink, then copy. Returns strategy used."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.unlink(dst)
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(os.path.abspath(src), dst)
        return "symlink"
    except OSError:
        pass
    shutil.copy2(src, dst)
    return "copy"


def default_patched_cartridge_dir(
    base_cartridge_dir: str,
    patch_spec: str,
    scale: float = 1.0,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    layers: Optional[str] = None,
    target_modules: Optional[str] = None,
) -> str:
    """Computes a deterministic sibling output directory for a patched cartridge (safe for caching in `tmmu serve`)."""
    base_abs = os.path.abspath(base_cartridge_dir).rstrip("/\\")
    parent_dir = os.path.dirname(base_abs)
    base_name = os.path.basename(base_abs)
    ext = ".tmmu"
    stem = base_name
    for suf in (".tmmu", ".nvm"):
        if base_name.endswith(suf):
            stem = base_name[: -len(suf)]
            ext = suf
            break

    patch_tail = patch_spec.rstrip("/\\").split("/")[-1]
    patch_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", patch_tail).strip("-")[:48] or "patch"
    sig_payload = json.dumps(
        {
            "base": base_name,
            "patch": patch_spec,
            "scale": round(float(scale), 6),
            "subfolder": subfolder or "",
            "revision": revision or "",
            "layers": layers or "",
            "target_modules": target_modules or "",
        },
        sort_keys=True,
    )
    sig_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:8]
    return os.path.abspath(os.path.join(parent_dir, f"{stem}--{patch_slug}-{sig_hash}{ext}"))


def is_matching_patched_cartridge(
    candidate_dir: str,
    patch_spec: str,
    scale: float = 1.0,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
) -> bool:
    """Checks whether `candidate_dir` already exists and has matching patch provenance in `manifest.json`."""
    manifest_p = os.path.join(candidate_dir, "manifest.json")
    if not os.path.isfile(manifest_p):
        return False
    try:
        with open(manifest_p, "r", encoding="utf-8") as f:
            man = json.load(f)
        patches = man.get("patches")
        if not isinstance(patches, list) or not patches:
            return False
        last = patches[-1]
        if str(last.get("source", "")) != str(patch_spec):
            return False
        if abs(float(last.get("scale", 1.0)) - float(scale)) > 1e-6:
            return False
        if (last.get("subfolder") or None) != (subfolder.strip("/") if subfolder else None):
            return False
        if (last.get("revision") or None) != (revision or None):
            return False
        return int(last.get("num_tensors_patched", 0)) > 0
    except Exception:
        return False


def _sanitize_patch_source_label(patch_spec: str) -> str:
    """Avoids leaking local absolute paths when recording patch provenance if possible."""
    if _is_hf_repo_id(patch_spec):
        return patch_spec.strip()
    return patch_spec


def patch_cartridge(
    base_cartridge_dir: str,
    patch_spec: str,
    out_dir: Optional[str] = None,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    scale: float = 1.0,
    layers: Optional[str] = None,
    target_modules: Optional[str] = None,
    in_place: bool = False,
    allow_missing: bool = False,
    force: bool = False,
    device: str = "cpu",
    progress_cb: Optional[ProgressCallback] = None,
) -> PatchResult:
    """Applies a lightweight delta/LoRA/BF16-override patch onto a compiled `.tmmu` cartridge."""
    t0 = time.perf_counter()
    base_abs = os.path.abspath(base_cartridge_dir)
    manifest_path = os.path.join(base_abs, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Base cartridge `{base_abs}` does not contain `manifest.json`.")

    if in_place and out_dir is not None and os.path.abspath(out_dir) != base_abs:
        raise ValueError("Cannot specify both `--in-place` and a different `--out` directory.")

    target_dir = base_abs if in_place else (
        os.path.abspath(out_dir)
        if out_dir
        else default_patched_cartridge_dir(
            base_cartridge_dir=base_abs,
            patch_spec=patch_spec,
            scale=scale,
            subfolder=subfolder,
            revision=revision,
            layers=layers,
            target_modules=target_modules,
        )
    )

    if not in_place and not force and is_matching_patched_cartridge(
        target_dir, patch_spec=patch_spec, scale=scale, subfolder=subfolder, revision=revision
    ):
        with open(os.path.join(target_dir, "manifest.json"), "r", encoding="utf-8") as f:
            cached_man = json.load(f)
        last_p = cached_man["patches"][-1]
        print(
            f"[TensorMMU:patch] Reusing cached patched cartridge `{target_dir}` "
            f"({last_p.get('num_tensors_patched')} tensors, mode={last_p.get('mode')}).",
            flush=True,
        )
        return PatchResult(
            out_dir=target_dir,
            base_dir=base_abs,
            source=str(last_p.get("source", patch_spec)),
            mode=str(last_p.get("mode", "cached")),
            scale=float(last_p.get("scale", scale)),
            num_tensors_patched=int(last_p.get("num_tensors_patched", 0)),
            modified_layers=[int(i) for i in last_p.get("modified_layers", [])],
            clone_strategy="cached",
            reused_cached=True,
            elapsed_s=round(time.perf_counter() - t0, 3),
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    num_total_layers = int(manifest.get("num_total_layers", len(manifest.get("layers") or {})))
    layers_filter = parse_layer_spec(layers, num_layers=num_total_layers)
    mod_filter = parse_target_modules(target_modules)

    mode, ops, skipped = _resolve_patch_operations(
        patch_spec=patch_spec,
        manifest=manifest,
        subfolder=subfolder,
        revision=revision,
        scale=scale,
        layers_filter=layers_filter,
        target_modules=mod_filter,
        allow_missing=allow_missing,
        progress_cb=progress_cb,
    )

    if not ops:
        raise ValueError(f"Patch `{patch_spec}` produced 0 applicable layer tensor edits.")

    # Group operations by layer_idx
    ops_by_layer: Dict[int, List[Tuple[str, str, torch.Tensor]]] = {}
    for (l_idx, rel_mod), (op_kind, tensor) in sorted(ops.items()):
        ops_by_layer.setdefault(l_idx, []).append((rel_mod, op_kind, tensor))

    # Map layer_idx -> relative core_file path in cartridge
    layers_meta = manifest.get("layers") or {}
    modified_core_relpaths: Set[str] = set()
    for l_idx in ops_by_layer:
        l_info = layers_meta.get(str(l_idx))
        if not isinstance(l_info, dict) or not l_info.get("core_file"):
            raise KeyError(f"Layer {l_idx} in `manifest.json` has no `core_file` entry.")
        modified_core_relpaths.add(os.path.normpath(str(l_info["core_file"])))

    # -----------------------------------------------------------------------
    # Clone untouched cartridge files via zero-copy hardlink (unless --in-place)
    # -----------------------------------------------------------------------
    clone_strategy = "in_place"
    if not in_place:
        os.makedirs(target_dir, exist_ok=True)
        strategies_used: Set[str] = set()
        for root, dirs, files in os.walk(base_abs):
            # Skip Python bytecode caches
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel_root = os.path.relpath(root, base_abs)
            dst_root = target_dir if rel_root == "." else os.path.join(target_dir, rel_root)
            os.makedirs(dst_root, exist_ok=True)
            for fn in files:
                rel_p = os.path.normpath(os.path.join(rel_root, fn)) if rel_root != "." else fn
                if rel_p == "manifest.json" or rel_p in modified_core_relpaths:
                    continue
                strat = _link_or_copy_file(os.path.join(root, fn), os.path.join(dst_root, fn))
                strategies_used.add(strat)
        if "copy" in strategies_used:
            clone_strategy = "copy"
        elif "symlink" in strategies_used:
            clone_strategy = "symlink"
        else:
            clone_strategy = "hardlink"
        print(
            f"[TensorMMU:patch] Cloned untouched base cartridge files into `{target_dir}` (strategy={clone_strategy}).",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Apply edits to each modified `layer_XXX_core.safetensors` atomically
    # -----------------------------------------------------------------------
    patched_targets: List[str] = []
    modified_layers: List[int] = []
    sorted_layers = sorted(ops_by_layer.keys())
    for idx_pos, l_idx in enumerate(sorted_layers):
        l_info = layers_meta[str(l_idx)]
        core_rel = str(l_info["core_file"])
        src_core_path = os.path.join(base_abs, core_rel)
        dst_core_path = os.path.join(target_dir, core_rel)
        os.makedirs(os.path.dirname(dst_core_path), exist_ok=True)

        core_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(src_core_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                core_tensors[k] = sf.get_tensor(k).clone()

        quant_linears: Dict[str, Dict[str, Any]] = l_info.get("quant_linears") or {}
        layer_touched = False

        for rel_mod, op_kind, payload in ops_by_layer[l_idx]:
            label = f"layers.{l_idx}.{rel_mod}"
            q_spec = quant_linears.get(rel_mod)
            key_prefix = f"layer.{rel_mod}"

            if q_spec is not None:
                qw_key = f"{key_prefix}.q_weight"
                sc_key = f"{key_prefix}.scale"
                wm_key = f"{key_prefix}.wmin"
                bi_key = f"{key_prefix}.bias"
                if qw_key not in core_tensors or sc_key not in core_tensors:
                    if allow_missing:
                        print(f"[TensorMMU:patch] WARNING: missing quantized tensors for `{label}`, skipping.", flush=True)
                        skipped.append(label)
                        continue
                    raise KeyError(f"Expected `{qw_key}` and `{sc_key}` in `{src_core_path}` for `{label}`.")

                q_mode = str(q_spec["quant_mode"]).strip().lower()
                in_f = int(q_spec["in_features"])
                out_f = int(q_spec["out_features"])
                g_size = int(q_spec.get("group_size", 64))
                scale_dtype = core_tensors[sc_key].dtype
                wmin_t = core_tensors.get(wm_key) if q_spec.get("has_wmin", False) else None
                bias_t = core_tensors.get(bi_key) if q_spec.get("has_bias", False) else None

                if tuple(payload.shape) != (out_f, in_f):
                    raise ValueError(
                        f"Shape mismatch for `{label}`: patch tensor has {tuple(payload.shape)}, "
                        f"cartridge expects ({out_f}, {in_f})."
                    )

                if op_kind == "delta":
                    w_base = dequantize_phase_c_weight(
                        q_weight=core_tensors[qw_key],
                        scale=core_tensors[sc_key],
                        quant_mode=q_mode,
                        in_features=in_f,
                        out_features=out_f,
                        group_size=g_size,
                        wmin=wmin_t,
                    )
                    w_new_fp32 = w_base + payload.to(torch.float32)
                else:
                    if abs(float(scale) - 1.0) <= 1e-6:
                        w_new_fp32 = payload.to(torch.float32)
                    else:
                        w_base = dequantize_phase_c_weight(
                            q_weight=core_tensors[qw_key],
                            scale=core_tensors[sc_key],
                            quant_mode=q_mode,
                            in_features=in_f,
                            out_features=out_f,
                            group_size=g_size,
                            wmin=wmin_t,
                        )
                        w_new_fp32 = w_base * (1.0 - float(scale)) + payload.to(torch.float32) * float(scale)

                requant = requantize_phase_c_weight(
                    weight_fp32=w_new_fp32,
                    quant_mode=q_mode,
                    group_size=g_size,
                    scale_dtype=scale_dtype,
                    bias=bias_t,
                    device=device,
                )
                core_tensors[qw_key] = requant["q_weight"]
                core_tensors[sc_key] = requant["scale"]
                if "wmin" in requant:
                    core_tensors[wm_key] = requant["wmin"]
                if "bias" in requant:
                    core_tensors[bi_key] = requant["bias"]
                patched_targets.append(label)
                layer_touched = True
            else:
                w_key = f"{key_prefix}.weight"
                if w_key not in core_tensors:
                    if allow_missing:
                        print(f"[TensorMMU:patch] WARNING: `{w_key}` not found in `{src_core_path}`, skipping.", flush=True)
                        skipped.append(label)
                        continue
                    raise KeyError(
                        f"Target `{label}` (`{w_key}`) not found in `{src_core_path}` "
                        "(pass `--allow-missing` to skip unmatched keys)."
                    )
                orig_t = core_tensors[w_key]
                if tuple(payload.shape) != tuple(orig_t.shape):
                    raise ValueError(
                        f"Shape mismatch for `{label}`: patch tensor has {tuple(payload.shape)}, "
                        f"cartridge expects {tuple(orig_t.shape)}."
                    )
                if op_kind == "delta":
                    updated = (orig_t.to(torch.float32) + payload.to(torch.float32)).to(orig_t.dtype).contiguous()
                else:
                    if abs(float(scale) - 1.0) <= 1e-6:
                        updated = payload.to(orig_t.dtype).contiguous()
                    else:
                        updated = (
                            orig_t.to(torch.float32) * (1.0 - float(scale))
                            + payload.to(torch.float32) * float(scale)
                        ).to(orig_t.dtype).contiguous()
                core_tensors[w_key] = updated
                patched_targets.append(label)
                layer_touched = True

        if layer_touched:
            # Always write to a brand-new temp file + atomic rename so hardlinked base files are NEVER mutated!
            tmp_core = dst_core_path + ".tmp"
            safetensors_save_file(core_tensors, tmp_core)
            os.replace(tmp_core, dst_core_path)
            modified_layers.append(l_idx)

        if progress_cb is not None:
            pct = 65.0 + 30.0 * (float(idx_pos + 1) / float(max(1, len(sorted_layers))))
            progress_cb("patching", f"Patched layer {l_idx} ({idx_pos + 1}/{len(sorted_layers)})", pct)

    if not patched_targets:
        raise ValueError(f"Patch `{patch_spec}` matched 0 tensors in cartridge `{base_abs}`.")

    elapsed_s = round(time.perf_counter() - t0, 3)
    res = PatchResult(
        out_dir=target_dir,
        base_dir=base_abs,
        source=_sanitize_patch_source_label(patch_spec),
        mode=mode,
        scale=float(scale),
        num_tensors_patched=len(patched_targets),
        modified_layers=sorted(modified_layers),
        patched_targets=patched_targets,
        skipped_targets=skipped,
        clone_strategy=clone_strategy,
        reused_cached=False,
        elapsed_s=elapsed_s,
    )

    patches_hist = list(manifest.get("patches") or [])
    patches_hist.append(res.to_manifest_entry(subfolder=subfolder, revision=revision))
    manifest["patches"] = patches_hist

    dst_manifest = os.path.join(target_dir, "manifest.json")
    tmp_manifest = dst_manifest + ".tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_manifest, dst_manifest)

    print(
        f"[TensorMMU:patch] Patched {res.num_tensors_patched} tensor(s) across {len(res.modified_layers)} layer(s) "
        f"(mode={res.mode}, clone={res.clone_strategy}, {elapsed_s:.2f}s) -> `{target_dir}`",
        flush=True,
    )
    return res
