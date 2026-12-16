"""Zero-Recompile Multimodal Vision Sidecar for TensorMMU (`Qwen4-35B-A3B` & VLMs on 16–24+ GB GPUs).

Enables native image understanding (`OpenAI image_url` & `Anthropic image` content blocks) on top of
existing text-only `.tmmu` cartridges without recompiling the 35B+ text weights:
  1. Loads `model.visual` from `<cartridge_dir>/vision.safetensors` in `< 0.3s`, or auto-extracts ONLY
     the visual tensors (`~820 MB` on `Qwen4-35B-A3B`) from Hugging Face shards once and caches them.
  2. Automatic 16 GB GPU (RTX 5060 Ti) vs 24+ GB GPU (RTX 4090) residency (`TMMU_VISION_DEVICE=auto`):
     keeps `visual` resident on GPU when `>= 2.5 GiB` VRAM is free, or in CPU RAM (`0 B` steady VRAM)
     with on-demand PCIe staging during image prefills.
  3. Computes exact `inputs_embeds`, 3D M-RoPE `position_ids` + scalar `rope_delta` (so `NVMGraphDecodeRunner`
     + `DFlash2` + `RHT64` decode runs unchanged after visual prefill!), and SHA-256-keyed `RadixPrefixCache`
     token keys so multi-turn follow-ups on the same image reuse cached visual KV/GDN state with zero false hits.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file


MAX_IMAGE_DOWNLOAD_BYTES = 25 * 1024 * 1024


@dataclass
class MultimodalPrefillBundle:
    """Prepared multimodal prefill inputs ready for `language_model` + `NVMGraphDecodeRunner`."""

    input_ids: torch.Tensor           # [1, L] int64 on target GPU
    inputs_embeds: torch.Tensor       # [1, L, D] on target GPU in model dtype
    position_ids_3d: torch.Tensor     # [3, 1, L] or [1, L] int64 on target GPU
    rope_delta: int                   # scalar offset for subsequent decode steps (`pos = cur_seq_len + rope_delta`)
    radix_key_ids: List[int]          # length-L key list with SHA-256 image-specific negative pseudo-IDs
    num_images: int
    num_image_tokens: int
    per_layer_inputs: Optional[torch.Tensor] = None  # [1, L, num_layers, ple_dim] for Gemma-4 E4B/E2B


def messages_have_images(messages: Sequence[Dict[str, Any]]) -> bool:
    """Fast O(N) check for OpenAI `image_url` or Anthropic `image` content blocks."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


def _decode_image_part(part: Dict[str, Any]) -> Tuple[Any, str]:
    """Decodes an OpenAI `image_url` or Anthropic `image` block into `(PIL.Image RGB, sha256_hex16)`."""
    from PIL import Image

    raw_bytes: Optional[bytes] = None
    ptype = part.get("type")

    if ptype in ("image_url", "input_image"):
        img_obj = part.get("image_url")
        url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or part.get("url") or "")
        url = url.strip()
        if not url:
            raise ValueError("Empty `image_url` in multimodal message.")
        if url.startswith("data:"):
            comma = url.find(",")
            if comma < 0:
                raise ValueError("Malformed data URI in `image_url`.")
            raw_bytes = base64.b64decode(url[comma + 1 :])
        elif url.startswith(("http://", "https://")):
            req = urllib.request.Request(url, headers={"User-Agent": "TensorMMU/0.6"})
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                raw_bytes = resp.read(MAX_IMAGE_DOWNLOAD_BYTES + 1)
                if len(raw_bytes) > MAX_IMAGE_DOWNLOAD_BYTES:
                    raise ValueError(f"Remote image exceeds {MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)} MiB limit.")
        elif os.path.isfile(url):
            with open(url, "rb") as f:
                raw_bytes = f.read(MAX_IMAGE_DOWNLOAD_BYTES + 1)
        else:
            raise ValueError(f"Unsupported `image_url` scheme: {url[:48]}")
    elif ptype == "image":
        src = part.get("source")
        if isinstance(src, dict):
            stype = src.get("type", "base64")
            if stype == "base64":
                raw_bytes = base64.b64decode(str(src.get("data", "")))
            elif stype == "url":
                url = str(src.get("url", "")).strip()
                req = urllib.request.Request(url, headers={"User-Agent": "TensorMMU/0.6"})
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    raw_bytes = resp.read(MAX_IMAGE_DOWNLOAD_BYTES + 1)
                    if len(raw_bytes) > MAX_IMAGE_DOWNLOAD_BYTES:
                        raise ValueError("Remote Anthropic image exceeds size limit.")
            else:
                raise ValueError(f"Unsupported Anthropic image source type: {stype}")
        elif isinstance(part.get("url"), str):
            return _decode_image_part({"type": "image_url", "image_url": {"url": part["url"]}})
        else:
            raise ValueError("Anthropic `image` block missing `source`.")
    else:
        raise ValueError(f"Unsupported multimodal block type: {ptype}")

    if not raw_bytes:
        raise ValueError("Decoded image payload is empty.")

    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return img, digest


def extract_multimodal_messages(
    messages: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Any], List[str]]:
    """Normalizes OpenAI/Anthropic multimodal messages into `(hf_chat_messages, pil_images, sha256_hashes)`."""
    norm_msgs: List[Dict[str, Any]] = []
    pil_images: List[Any] = []
    img_hashes: List[str] = []

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: List[Dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    new_parts.append({"type": "text", "text": str(part.get("text", ""))})
                elif ptype in ("image_url", "image", "input_image"):
                    img, digest = _decode_image_part(part)
                    pil_images.append(img)
                    img_hashes.append(digest)
                    new_parts.append({"type": "image"})
            norm_msgs.append({"role": role, "content": new_parts})
        else:
            norm_msgs.append({"role": role, "content": str(content or "")})

    return norm_msgs, pil_images, img_hashes


def build_radix_key_ids_with_images(
    input_ids: Sequence[int],
    image_token_id: int,
    img_hashes: Sequence[str],
) -> List[int]:
    """Replaces the first placeholder token of each image span with a negative SHA-256 pseudo-ID for `RadixPrefixCache`."""
    keys = [int(t) for t in input_ids]
    if not img_hashes or image_token_id < 0:
        return keys

    img_idx = 0
    in_span = False
    for i, tid in enumerate(keys):
        if tid == image_token_id:
            if not in_span:
                in_span = True
                if img_idx < len(img_hashes):
                    # Deterministic negative pseudo-ID outside real token vocabulary (`< -1000`)
                    pseudo = -(int(img_hashes[img_idx][:12], 16) + 1000)
                    keys[i] = pseudo
                img_idx += 1
        else:
            in_span = False
    return keys


def _find_visual_shard_files(index_path: str) -> Tuple[List[str], Dict[str, str]]:
    """Parses `model.safetensors.index.json` and returns `(sorted_shard_names, {key: shard_name})` for visual weights."""
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map") or {}
    vis_map: Dict[str, str] = {}
    for k, shard in weight_map.items():
        if (
            ".visual." in k
            or k.startswith("visual.")
            or ".vision_tower." in k
            or k.startswith("vision_tower.")
            or ".embed_vision." in k
            or k.startswith("embed_vision.")
        ):
            vis_map[k] = str(shard)
    shards = sorted(set(vis_map.values()))
    return shards, vis_map


def _resolve_hf_repo_id(source_model: str) -> Optional[str]:
    """Converts a HuggingFace cache snapshot path (`.../models--org--repo/snapshots/...`) or repo ID to `org/repo`."""
    override = os.environ.get("TMMU_VISION_REPO_ID", "").strip()
    if override:
        return override
    if not source_model:
        return None
    norm = source_model.replace("\\", "/")
    m = re.search(r"models--([^/]+)--([^/]+)", norm)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if not os.path.isabs(source_model) and not norm.startswith(".") and "/" in norm:
        return norm.strip("/")
    return None


def _extract_or_load_vision_state_dict(
    cartridge_dir: str,
    source_model: str,
    dtype: torch.dtype,
) -> Optional[Dict[str, torch.Tensor]]:
    """Loads `<cartridge_dir>/vision.safetensors` or extracts visual weights once from HF shards."""
    sidecar_path = os.path.join(cartridge_dir, "vision.safetensors")
    if os.path.isfile(sidecar_path):
        state: Dict[str, torch.Tensor] = {}
        with safe_open(sidecar_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                state[k] = sf.get_tensor(k).to(dtype=dtype)
        return state

    repo_id = _resolve_hf_repo_id(source_model)

    index_path = os.path.join(cartridge_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path) and (source_model or repo_id):
        try:
            from huggingface_hub import hf_hub_download

            if source_model and os.path.isdir(source_model):
                cand = os.path.join(source_model, "model.safetensors.index.json")
                if os.path.isfile(cand):
                    index_path = cand
            elif repo_id:
                index_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
        except Exception:
            # Single-shard checkpoints (e.g. `google/gemma-4-E4B-it`) have no index.json; fall through to `model.safetensors`
            index_path = ""

    if not os.path.isfile(index_path):
        # Single-shard checkpoint fallback (e.g. `google/gemma-4-E4B-it` with `model.safetensors`)
        single_path: Optional[str] = None
        if source_model and os.path.isdir(source_model):
            cand = os.path.join(source_model, "model.safetensors")
            if os.path.isfile(cand):
                single_path = cand
        if single_path is None and repo_id:
            try:
                from huggingface_hub import hf_hub_download

                single_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
            except Exception:
                single_path = None
        if not single_path or not os.path.isfile(single_path):
            return None
        extracted_single: Dict[str, torch.Tensor] = {}
        with safe_open(single_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if not (
                    ".visual." in k
                    or k.startswith("visual.")
                    or ".vision_tower." in k
                    or k.startswith("vision_tower.")
                    or ".embed_vision." in k
                    or k.startswith("embed_vision.")
                ):
                    continue
                clean_k = k
                if clean_k.startswith("model.embed_vision."):
                    clean_k = clean_k[len("model.") :]
                else:
                    for prefix in ("model.visual.", "visual.", "model.vision_tower.", "vision_tower."):
                        if clean_k.startswith(prefix):
                            clean_k = clean_k[len(prefix) :]
                            break
                extracted_single[clean_k] = sf.get_tensor(k).to(dtype=dtype).contiguous()
        if not extracted_single:
            return None
        try:
            tmp_path = sidecar_path + ".tmp"
            safetensors_save_file(extracted_single, tmp_path)
            os.replace(tmp_path, sidecar_path)
            mb = os.path.getsize(sidecar_path) / (1024.0 * 1024.0)
            print(f"[VisionSidecar] Cached '{sidecar_path}' ({mb:.1f} MiB, {len(extracted_single)} tensors).", flush=True)
        except Exception as exc:
            print(f"[VisionSidecar] Warning: could not cache sidecar file (continuing in-memory): {exc}", flush=True)
        return extracted_single

    shards, vis_map = _find_visual_shard_files(index_path)
    if not shards:
        return None

    print(
        f"[VisionSidecar] Extracting {len(vis_map)} visual tensors from {len(shards)} shard(s) of '{repo_id or source_model}'...",
        flush=True,
    )
    extracted: Dict[str, torch.Tensor] = {}
    for shard_name in shards:
        shard_path: Optional[str] = None
        if source_model and os.path.isdir(source_model):
            cand = os.path.join(source_model, shard_name)
            if os.path.isfile(cand):
                shard_path = cand
        if shard_path is None and repo_id:
            try:
                from huggingface_hub import hf_hub_download

                shard_path = hf_hub_download(repo_id=repo_id, filename=shard_name)
            except Exception as exc:
                print(f"[VisionSidecar] Failed downloading vision shard '{shard_name}' from '{repo_id}': {exc}", flush=True)
                return None
        if not shard_path or not os.path.isfile(shard_path):
            return None

        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for k, sh in vis_map.items():
                if sh != shard_name:
                    continue
                # Strip leading `model.visual.` / `visual.` / `model.vision_tower.` while keeping `embed_vision.` prefix
                clean_k = k
                if clean_k.startswith("model.embed_vision."):
                    clean_k = clean_k[len("model.") :]
                else:
                    for prefix in ("model.visual.", "visual.", "model.vision_tower.", "vision_tower."):
                        if clean_k.startswith(prefix):
                            clean_k = clean_k[len(prefix) :]
                            break
                extracted[clean_k] = sf.get_tensor(k).to(dtype=dtype).contiguous()

    if not extracted:
        return None

    # Persist compact sidecar `<cartridge_dir>/vision.safetensors` atomically for `< 0.3s` future loads
    try:
        tmp_path = sidecar_path + ".tmp"
        safetensors_save_file(extracted, tmp_path)
        os.replace(tmp_path, sidecar_path)
        mb = os.path.getsize(sidecar_path) / (1024.0 * 1024.0)
        print(f"[VisionSidecar] Cached '{sidecar_path}' ({mb:.1f} MiB, {len(extracted)} tensors).", flush=True)
    except Exception as exc:
        print(f"[VisionSidecar] Warning: could not cache sidecar file (continuing in-memory): {exc}", flush=True)

    return extracted


class _DirectQwenVLProcessor:
    """Zero-dependency pure-PIL processor (`Qwen2VLImageProcessorPil` + `AutoTokenizer`) without `xgrammar`/`torchvision`."""

    def __init__(self, image_processor: Any, tokenizer: Any, image_token_id: int) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        self.image_token = tokenizer.decode([self.image_token_id], skip_special_tokens=False) or "<|image_pad|>"
        self.merge_size = int(getattr(image_processor, "merge_size", 2) or 2)

    def apply_chat_template(self, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        text: Sequence[str],
        images: Sequence[Any],
        return_tensors: str = "pt",
        padding: bool = False,
    ) -> Dict[str, Any]:
        vis_out = self.image_processor(images=list(images), return_tensors=return_tensors)
        grid_thw = vis_out["image_grid_thw"]
        merge_len = self.merge_size * self.merge_size
        prompt = text[0] if isinstance(text, (list, tuple)) else str(text)
        placeholder = "<|tmmu_img_slot|>"
        for thw in grid_thw:
            n_tok = int(thw.prod().item()) // merge_len
            prompt = prompt.replace(self.image_token, placeholder * n_tok, 1)
        prompt = prompt.replace(placeholder, self.image_token)
        tok_out = self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)
        input_ids = tok_out["input_ids"]
        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": tok_out.get("attention_mask", torch.ones_like(input_ids)),
            "pixel_values": vis_out["pixel_values"],
            "image_grid_thw": grid_thw,
            "mm_token_type_ids": (input_ids == self.image_token_id).to(dtype=torch.int64),
        }
        return out


class _DirectGemma4VLProcessor:
    """Zero-dependency pure-PIL Gemma 4 processor (`Gemma4ImageProcessorPil` + `AutoTokenizer`, zero `torchvision`)."""

    def __init__(self, image_processor: Any, tokenizer: Any, image_token_id: int) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        self.boi_token = getattr(tokenizer, "boi_token", None) or "<|image>"
        self.eoi_token = getattr(tokenizer, "eoi_token", None) or "<image|>"
        self.image_token = getattr(tokenizer, "image_token", None) or tokenizer.decode([self.image_token_id], skip_special_tokens=False) or "<|image|>"

    def apply_chat_template(self, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        text: Sequence[str],
        images: Sequence[Any],
        return_tensors: str = "pt",
        padding: bool = False,
    ) -> Dict[str, Any]:
        vis_out = self.image_processor(images=list(images), return_tensors=return_tensors)
        soft_counts = vis_out["num_soft_tokens_per_image"]
        prompt = text[0] if isinstance(text, (list, tuple)) else str(text)
        placeholder = "<|tmmu_g4_img_slot|>"
        for idx in range(len(images)):
            n_tok = int(soft_counts[idx].item()) if hasattr(soft_counts[idx], "item") else int(soft_counts[idx])
            rep = f"{self.boi_token}{placeholder * n_tok}{self.eoi_token}"
            prompt = prompt.replace(self.image_token, rep, 1)
        prompt = prompt.replace(placeholder, self.image_token)
        tok_out = self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)
        input_ids = tok_out["input_ids"]
        return {
            "input_ids": input_ids,
            "attention_mask": tok_out.get("attention_mask", torch.ones_like(input_ids)),
            "pixel_values": vis_out["pixel_values"],
            "image_position_ids": vis_out["image_position_ids"],
            "num_soft_tokens_per_image": soft_counts,
            "mm_token_type_ids": (input_ids == self.image_token_id).to(dtype=torch.int64),
        }


def _load_vision_processor(
    cartridge_dir: str,
    source_model: str,
    image_token_id: int,
    is_gemma4: bool = False,
) -> Optional[Any]:
    """Loads pure-PIL `_DirectGemma4VLProcessor` / `_DirectQwenVLProcessor` or `AutoProcessor` (zero `torchvision`)."""
    if is_gemma4:
        try:
            from transformers import AutoTokenizer, Gemma4ImageProcessorPil

            ip = Gemma4ImageProcessorPil.from_pretrained(cartridge_dir)
            tok = AutoTokenizer.from_pretrained(cartridge_dir)
            return _DirectGemma4VLProcessor(ip, tok, image_token_id=image_token_id)
        except Exception as exc:
            print(f"[VisionSidecar] Gemma4ImageProcessorPil load failed: {exc}", flush=True)
            return None

    # 1. Pure-PIL `Qwen2VLImageProcessorPil` + `AutoTokenizer` (zero remote code, works without `torchvision`/`xgrammar`!)
    try:
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil

        ip = Qwen2VLImageProcessorPil.from_pretrained(cartridge_dir)
        tok = AutoTokenizer.from_pretrained(cartridge_dir)
        return _DirectQwenVLProcessor(ip, tok, image_token_id=image_token_id)
    except Exception:
        pass

    # 2. Standard `AutoProcessor` fallback for other VLM families
    from transformers import AutoProcessor

    proc_errs: List[str] = []
    for cand_src in (cartridge_dir, _resolve_hf_repo_id(source_model)):
        if not cand_src:
            continue
        try:
            return AutoProcessor.from_pretrained(cand_src, trust_remote_code=True)
        except Exception as exc:
            proc_errs.append(f"{cand_src}: {exc}")
    print(f"[VisionSidecar] Could not load AutoProcessor ({'; '.join(proc_errs)})", flush=True)
    return None


class VisionSidecar:
    """Zero-recompile Vision Encoder sidecar supporting resident GPU (`24 GB+`) or CPU-offloaded (`16 GB`) mode."""

    def __init__(
        self,
        visual: nn.Module,
        processor: Any,
        model: nn.Module,
        device: torch.device,
        dtype: torch.dtype,
        offload_to_cpu: bool,
        image_token_id: int,
        vision_start_token_id: int,
        vision_end_token_id: int,
        embed_vision: Optional[nn.Module] = None,
        is_gemma4: bool = False,
        pooling_kernel_size: int = 3,
    ) -> None:
        self.visual = visual
        self.embed_vision = embed_vision
        self.is_gemma4 = bool(is_gemma4)
        self.pooling_kernel_size = int(pooling_kernel_size)
        self.processor = processor
        self._model_ref = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_to_cpu = bool(offload_to_cpu)
        self.image_token_id = int(image_token_id)
        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)
        vis_b = sum(p.numel() * p.element_size() for p in self.visual.parameters())
        emb_b = sum(p.numel() * p.element_size() for p in self.embed_vision.parameters()) if self.embed_vision is not None else 0
        self.param_bytes: int = vis_b + emb_b

        target_dev = torch.device("cpu") if self.offload_to_cpu else self.device
        self.visual.to(device=target_dev, dtype=self.dtype)
        self.visual.eval()
        if self.embed_vision is not None:
            self.embed_vision.to(device=target_dev, dtype=self.dtype)
            self.embed_vision.eval()

    @property
    def residency(self) -> str:
        return "cpu_on_demand" if self.offload_to_cpu else "gpu_resident"

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "model_class": self.visual.__class__.__name__,
            "residency": self.residency,
            "param_mb": round(self.param_bytes / (1024.0 ** 2), 1),
            "image_token_id": self.image_token_id,
        }

    def release(self) -> None:
        try:
            self.visual.to("cpu")
            if self.embed_vision is not None:
                self.embed_vision.to("cpu")
        except Exception:
            pass
        if hasattr(self._model_ref, "model") and hasattr(self._model_ref.model, "visual"):
            self._model_ref.model.visual = None

    @classmethod
    def try_load(
        cls,
        model: nn.Module,
        cartridge_dir: str,
        manifest: Dict[str, Any],
        device: Any,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional["VisionSidecar"]:
        """Auto-attaches a VisionSidecar when the loaded cartridge has `vision_config` and `TMMU_VISION_ENABLED != 0`."""
        try:
            return cls._try_load_inner(model, cartridge_dir, manifest, torch.device(device), dtype)
        except Exception as exc:
            print(f"[VisionSidecar] Disabled due to load error (text serving unaffected): {exc}", flush=True)
            return None

    @classmethod
    def _try_load_inner(
        cls,
        model: nn.Module,
        cartridge_dir: str,
        manifest: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional["VisionSidecar"]:
        raw_en = os.environ.get("TMMU_VISION_ENABLED", "auto").strip().lower()
        if raw_en in ("0", "false", "no", "off"):
            return None

        cfg = getattr(model, "config", None)
        v_cfg = getattr(cfg, "vision_config", None)
        if v_cfg is None or not hasattr(model, "model"):
            return None

        # Check whether the model class has `Qwen4MoeVisionModel` (or equivalent vision tower class)
        mod_name = cfg.__class__.__module__.replace("configuration_", "modeling_")
        try:
            modeling_mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            return None

        vision_cls = None
        for cand_name in (
            "Qwen4MoeVisionModel",
            "Qwen3_5MoeVisionModel",
            "Qwen2_5_VisionTransformerPretrainedModel",
            "Gemma4VisionModel",
        ):
            if hasattr(modeling_mod, cand_name):
                vision_cls = getattr(modeling_mod, cand_name)
                break
        if vision_cls is None:
            return None

        is_gemma4 = vision_cls.__name__ == "Gemma4VisionModel"
        source_model = str(manifest.get("source_model") or "")
        state = _extract_or_load_vision_state_dict(cartridge_dir, source_model, dtype=dtype)
        if not state:
            return None

        image_tok_id = int(getattr(cfg, "image_token_id", -1))
        processor = _load_vision_processor(cartridge_dir, source_model, image_token_id=image_tok_id, is_gemma4=is_gemma4)
        if processor is None:
            return None

        embed_vision_mod: Optional[nn.Module] = None
        if is_gemma4:
            tower_sd = {k: v for k, v in state.items() if not k.startswith("embed_vision.")}
            embed_sd = {k[len("embed_vision.") :]: v for k, v in state.items() if k.startswith("embed_vision.")}
            visual = vision_cls._from_config(v_cfg)
            missing, unexpected = visual.load_state_dict(tower_sd, strict=False)
            emb_cls = getattr(modeling_mod, "Gemma4MultimodalEmbedder", None)
            if emb_cls is None or not embed_sd:
                print("[VisionSidecar] Missing Gemma4MultimodalEmbedder or embed_vision weights.", flush=True)
                return None
            embed_vision_mod = emb_cls(v_cfg, cfg.text_config)
            em_miss, em_unexp = embed_vision_mod.load_state_dict(embed_sd, strict=False)
            if em_miss:
                print(f"[VisionSidecar] Warning: {len(em_miss)} missing keys in embed_vision: {em_miss[:4]}", flush=True)
            if em_unexp:
                print(f"[VisionSidecar] Warning: {len(em_unexp)} unexpected keys in embed_vision: {em_unexp[:4]}", flush=True)
        else:
            visual = vision_cls._from_config(v_cfg)
            missing, unexpected = visual.load_state_dict(state, strict=False)
        if missing:
            print(f"[VisionSidecar] Warning: {len(missing)} missing keys in visual tower: {missing[:4]}", flush=True)
        if unexpected:
            print(f"[VisionSidecar] Warning: {len(unexpected)} unexpected keys in visual tower: {unexpected[:4]}", flush=True)

        vis_dev_cfg = os.environ.get("TMMU_VISION_DEVICE", "auto").strip().lower()
        if vis_dev_cfg == "cpu":
            offload_cpu = True
        elif vis_dev_cfg == "cuda":
            offload_cpu = False
        else:
            # Auto: keep resident on GPU if >= 2.5 GiB VRAM is free (e.g. RTX 4090 24 GB / E4B on 3060),
            # else keep in CPU RAM (`0 B` steady VRAM) and stage on demand (e.g. RTX 5060 Ti 16 GB)!
            free_b = torch.cuda.mem_get_info(device)[0] if (device.type == "cuda" and torch.cuda.is_available()) else 0
            offload_cpu = (device.type != "cuda") or (int(free_b) < int(2.5 * (1024 ** 3)))

        sidecar = cls(
            visual=visual,
            processor=processor,
            model=model,
            device=device,
            dtype=dtype,
            offload_to_cpu=offload_cpu,
            image_token_id=int(getattr(cfg, "image_token_id", -1)),
            vision_start_token_id=int(getattr(cfg, "vision_start_token_id", getattr(cfg, "boi_token_id", -1))),
            vision_end_token_id=int(getattr(cfg, "vision_end_token_id", getattr(cfg, "eoi_token_id", -1))),
            embed_vision=embed_vision_mod,
            is_gemma4=is_gemma4,
            pooling_kernel_size=int(getattr(v_cfg, "pooling_kernel_size", 3) or 3),
        )
        # Attach onto `model.model.visual` for Qwen VLMs so native HF helpers work
        if not is_gemma4 and hasattr(model, "model"):
            model.model.visual = sidecar.visual
        print(
            f"[VisionSidecar] Ready: {vision_cls.__name__} ({sidecar.param_bytes / (1024.0 ** 2):.1f} MiB, "
            f"mode={sidecar.residency}, image_token_id={sidecar.image_token_id})",
            flush=True,
        )
        return sidecar

    @torch.no_grad()
    def encode_multimodal_prompt(
        self,
        messages: Sequence[Dict[str, Any]],
        enable_thinking: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> MultimodalPrefillBundle:
        """Runs image preprocessing + ViT encoding + M-RoPE 3D position calculation for a multimodal chat prompt."""
        norm_msgs, pil_images, img_hashes = extract_multimodal_messages(messages)
        if not pil_images:
            raise ValueError("encode_multimodal_prompt called on a request without images.")

        tpl_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = bool(enable_thinking)
        if tools:
            tpl_kwargs["tools"] = tools

        try:
            prompt_text = self.processor.apply_chat_template(norm_msgs, **tpl_kwargs)
        except TypeError:
            tpl_kwargs.pop("enable_thinking", None)
            prompt_text = self.processor.apply_chat_template(norm_msgs, **tpl_kwargs)

        proc_out = self.processor(
            text=[prompt_text],
            images=pil_images,
            return_tensors="pt",
        )
        input_ids_t: torch.Tensor = proc_out["input_ids"].to(device=self.device, dtype=torch.long)
        pixel_values: torch.Tensor = proc_out["pixel_values"]
        image_grid_thw: Optional[torch.Tensor] = proc_out.get("image_grid_thw")
        image_position_ids: Optional[torch.Tensor] = proc_out.get("image_position_ids")
        mm_token_type_ids: Optional[torch.Tensor] = proc_out.get("mm_token_type_ids")
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device=self.device)

        # Stage visual encoder onto GPU on demand if running in 16 GB CPU-offload mode (fallback to CPU if VRAM is tight)
        vis_run_dev = self.device
        staged_on_gpu = False
        if self.offload_to_cpu and self.device.type == "cuda":
            torch.cuda.empty_cache()
            free_now_b = int(torch.cuda.mem_get_info(self.device)[0])
            need_b = int(self.param_bytes) + 384 * (1024 ** 2)
            if free_now_b >= need_b:
                self.visual.to(device=self.device, dtype=self.dtype)
                if self.embed_vision is not None:
                    self.embed_vision.to(device=self.device, dtype=self.dtype)
                staged_on_gpu = True
            else:
                vis_run_dev = torch.device("cpu")

        thw_gpu: Optional[torch.Tensor] = None
        try:
            pv_run = pixel_values.to(device=vis_run_dev, dtype=self.dtype, non_blocking=(vis_run_dev.type == "cuda"))
            if self.is_gemma4:
                assert image_position_ids is not None and self.embed_vision is not None
                pos_run = image_position_ids.to(device=vis_run_dev, dtype=torch.long, non_blocking=(vis_run_dev.type == "cuda"))
                vis_out = self.visual(pixel_values=pv_run, pixel_position_ids=pos_run)
                pooler_out = self.embed_vision(inputs_embeds=vis_out.last_hidden_state)
                output_length = int(pv_run.shape[-2]) // (self.pooling_kernel_size ** 2)
                k_squared = int((int(pos_run.shape[1]) // max(1, output_length)) ** 0.5) ** 2
                non_pad_mask = (pos_run != -1).all(dim=-1)
                split_sizes = (non_pad_mask.sum(dim=-1) // max(1, k_squared)).tolist()
                if pooler_out.ndim == 3:
                    # `[B, max_out, D]` -> slice each batch item to its exact non-pad soft token count
                    pieces = [pooler_out[bi, : int(sz), :] for bi, sz in enumerate(split_sizes)]
                    image_embeds = torch.cat(pieces, dim=0)
                else:
                    image_embeds = pooler_out[: int(sum(split_sizes))]
                image_embeds = image_embeds.to(device=self.device, dtype=self.dtype).contiguous()
                del pv_run, pos_run, vis_out, pooler_out
            else:
                assert image_grid_thw is not None
                thw_run = image_grid_thw.to(device=vis_run_dev, dtype=torch.long, non_blocking=(vis_run_dev.type == "cuda"))
                vis_out = self.visual(pv_run, grid_thw=thw_run)
                pooler_out = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out
                if isinstance(pooler_out, (list, tuple)):
                    image_embeds = torch.cat(list(pooler_out), dim=0)
                else:
                    image_embeds = pooler_out
                image_embeds = image_embeds.to(device=self.device, dtype=self.dtype).contiguous()
                thw_gpu = image_grid_thw.to(device=self.device, dtype=torch.long, non_blocking=True)
                del pv_run, thw_run, vis_out, pooler_out
        finally:
            if staged_on_gpu:
                self.visual.to("cpu")
                if self.embed_vision is not None:
                    self.embed_vision.to("cpu")
                torch.cuda.empty_cache()

        # Build text embeddings via `get_input_embeddings()` (works seamlessly with `CpuOffloadEmbedding`!)
        emb_mod = self._model_ref.get_input_embeddings()
        inputs_embeds = emb_mod(input_ids_t).to(device=self.device, dtype=self.dtype)

        # Scatter visual embeddings into `<|image_pad|>` placeholder positions
        img_mask_1d = input_ids_t == self.image_token_id
        n_img_toks = int(img_mask_1d.sum().item())
        if n_img_toks != int(image_embeds.shape[0]):
            raise RuntimeError(
                f"Multimodal placeholder count mismatch: prompt has {n_img_toks} image tokens "
                f"(id={self.image_token_id}) vs {int(image_embeds.shape[0])} visual embeddings."
            )
        img_mask_3d = img_mask_1d.unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(img_mask_3d, image_embeds)

        # Compute exact 3D M-RoPE `position_ids` + scalar `rope_delta` for subsequent text decode steps
        seq_len = int(input_ids_t.shape[1])
        attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=self.device)
        m_inner = getattr(self._model_ref, "model", self._model_ref)
        position_ids_3d: Optional[torch.Tensor] = None
        rope_delta = 0

        if not self.is_gemma4 and hasattr(m_inner, "get_rope_index"):
            pos_3d, deltas = m_inner.get_rope_index(
                input_ids=input_ids_t,
                image_grid_thw=thw_gpu,
                attention_mask=attn_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            position_ids_3d = pos_3d.to(device=self.device, dtype=torch.long)
            rope_delta = int(deltas.reshape(-1)[0].item()) if deltas is not None else 0
        elif not self.is_gemma4 and hasattr(m_inner, "compute_3d_position_ids"):
            position_ids_3d = m_inner.compute_3d_position_ids(
                input_ids=input_ids_t,
                image_grid_thw=thw_gpu,
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                mm_token_type_ids=mm_token_type_ids,
            ).to(device=self.device, dtype=torch.long)
            rd = getattr(m_inner, "rope_deltas", None)
            if rd is not None:
                rope_delta = int(rd.reshape(-1)[0].item())
            else:
                rope_delta = int(position_ids_3d.max().item()) + 1 - seq_len
        else:
            position_ids_3d = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
            rope_delta = 0

        input_ids_list = [int(x) for x in input_ids_t[0].tolist()]
        radix_key_ids = build_radix_key_ids_with_images(input_ids_list, self.image_token_id, img_hashes)

        # Precompute Gemma-4 E4B/E2B Per-Layer Inputs (`per_layer_inputs`) with image tokens masked to `pad_token_id`
        per_layer_inputs: Optional[torch.Tensor] = None
        if self.is_gemma4:
            lm_trunk = getattr(m_inner, "language_model", m_inner)
            if int(getattr(lm_trunk, "hidden_size_per_layer_input", 0) or 0) > 0 and hasattr(lm_trunk, "get_per_layer_inputs"):
                pad_id = int(getattr(getattr(lm_trunk, "config", None), "pad_token_id", 0) or 0)
                llm_ids = torch.where(img_mask_1d, torch.full_like(input_ids_t, pad_id), input_ids_t)
                per_layer_inputs = lm_trunk.get_per_layer_inputs(llm_ids, None).to(device=self.device, dtype=self.dtype)

        return MultimodalPrefillBundle(
            input_ids=input_ids_t,
            inputs_embeds=inputs_embeds,
            position_ids_3d=position_ids_3d,
            rope_delta=rope_delta,
            radix_key_ids=radix_key_ids,
            num_images=len(pil_images),
            num_image_tokens=n_img_toks,
            per_layer_inputs=per_layer_inputs,
        )
