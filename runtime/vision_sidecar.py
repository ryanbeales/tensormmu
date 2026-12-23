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
    num_audios: int = 0
    num_audio_tokens: int = 0


def messages_have_images(messages: Sequence[Dict[str, Any]]) -> bool:
    """Fast O(N) check for OpenAI/Anthropic image or audio multimodal content blocks."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "image",
                    "input_image",
                    "input_audio",
                    "audio_url",
                    "audio",
                ):
                    return True
    return False


def _decode_wav_bytes_to_16k_mono(raw_bytes: bytes, fmt: str = "wav", target_sr: int = 16000) -> Any:
    """Pure-stdlib `wave` + NumPy decoder converting WAV/PCM16 bytes to 16 kHz mono `float32` waveform."""
    import wave
    import numpy as np

    fmt_l = (fmt or "wav").strip().lower()
    if fmt_l in ("pcm", "pcm16", "raw"):
        arr = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return arr

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise ValueError(f"Unsupported or invalid audio container (format='{fmt_l}'; send WAV or PCM16): {exc}") from exc

    if sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if sr != target_sr and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return arr.astype(np.float32)


def _decode_audio_part(part: Dict[str, Any], target_sr: int = 16000) -> Tuple[Any, str]:
    """Decodes an OpenAI `input_audio` or `audio_url` block into `(np.ndarray float32 16kHz mono, sha256_hex16)`."""
    ptype = part.get("type")
    raw_bytes: Optional[bytes] = None
    fmt = "wav"

    if ptype == "input_audio":
        a_obj = part.get("input_audio") or {}
        if not isinstance(a_obj, dict) or not a_obj.get("data"):
            raise ValueError("`input_audio` block missing `data`.")
        fmt = str(a_obj.get("format") or "wav")
        raw_bytes = base64.b64decode(str(a_obj["data"]))
    elif ptype in ("audio_url", "audio"):
        a_obj = part.get("audio_url") or part.get("audio")
        url = a_obj.get("url", "") if isinstance(a_obj, dict) else str(a_obj or part.get("url") or "")
        url = url.strip()
        if url.startswith("data:"):
            comma = url.find(",")
            if comma < 0:
                raise ValueError("Malformed data URI in `audio_url`.")
            raw_bytes = base64.b64decode(url[comma + 1 :])
        elif url.startswith(("http://", "https://")):
            req = urllib.request.Request(url, headers={"User-Agent": "TensorMMU/0.6"})
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                raw_bytes = resp.read(MAX_IMAGE_DOWNLOAD_BYTES + 1)
        elif os.path.isfile(url):
            with open(url, "rb") as f:
                raw_bytes = f.read(MAX_IMAGE_DOWNLOAD_BYTES + 1)
        elif isinstance(part.get("data"), str):
            raw_bytes = base64.b64decode(part["data"])
            fmt = str(part.get("format") or "wav")
        else:
            raise ValueError(f"Unsupported `audio` block format: {url[:48]}")
    else:
        raise ValueError(f"Unsupported audio block type: {ptype}")

    if not raw_bytes:
        raise ValueError("Decoded audio payload is empty.")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    wav = _decode_wav_bytes_to_16k_mono(raw_bytes, fmt=fmt, target_sr=target_sr)
    return wav, digest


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


def extract_multimodal_media(
    messages: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Any], List[str], List[Any], List[str]]:
    """Normalizes OpenAI/Anthropic multimodal messages into `(hf_chat_messages, pil_images, img_hashes, audio_waves, audio_hashes)`."""
    norm_msgs: List[Dict[str, Any]] = []
    pil_images: List[Any] = []
    img_hashes: List[str] = []
    audio_waves: List[Any] = []
    audio_hashes: List[str] = []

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
                elif ptype in ("input_audio", "audio_url", "audio"):
                    wav, digest = _decode_audio_part(part)
                    audio_waves.append(wav)
                    audio_hashes.append(digest)
                    new_parts.append({"type": "audio"})
            norm_msgs.append({"role": role, "content": new_parts})
        else:
            norm_msgs.append({"role": role, "content": str(content or "")})

    return norm_msgs, pil_images, img_hashes, audio_waves, audio_hashes


def extract_multimodal_messages(
    messages: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Any], List[str]]:
    """Backwards-compatible image-only wrapper around `extract_multimodal_media`."""
    norm_msgs, pil_images, img_hashes, _, _ = extract_multimodal_media(messages)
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


def _extract_or_load_audio_state_dict(
    cartridge_dir: str,
    source_model: str,
    dtype: torch.dtype,
) -> Optional[Dict[str, torch.Tensor]]:
    """Loads `<cartridge_dir>/audio.safetensors` or extracts `audio_tower.*` + `embed_audio.*` once from HF shards."""
    sidecar_path = os.path.join(cartridge_dir, "audio.safetensors")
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
            index_path = ""

    def _clean_audio_key(k: str) -> str:
        if k.startswith("model.embed_audio."):
            return k[len("model.") :]
        for prefix in ("model.audio_tower.", "audio_tower."):
            if k.startswith(prefix):
                return k[len(prefix) :]
        return k

    extracted: Dict[str, torch.Tensor] = {}
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map") or {}
        aud_map = {
            k: str(sh)
            for k, sh in weight_map.items()
            if ".audio_tower." in k or k.startswith("audio_tower.") or ".embed_audio." in k or k.startswith("embed_audio.")
        }
        for shard_name in sorted(set(aud_map.values())):
            shard_path: Optional[str] = None
            if source_model and os.path.isdir(source_model):
                cand = os.path.join(source_model, shard_name)
                if os.path.isfile(cand):
                    shard_path = cand
            if shard_path is None and repo_id:
                try:
                    from huggingface_hub import hf_hub_download

                    shard_path = hf_hub_download(repo_id=repo_id, filename=shard_name)
                except Exception:
                    return None
            if not shard_path or not os.path.isfile(shard_path):
                return None
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for k, sh in aud_map.items():
                    if sh == shard_name:
                        extracted[_clean_audio_key(k)] = sf.get_tensor(k).to(dtype=dtype).contiguous()
    else:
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
        with safe_open(single_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if ".audio_tower." in k or k.startswith("audio_tower.") or ".embed_audio." in k or k.startswith("embed_audio."):
                    extracted[_clean_audio_key(k)] = sf.get_tensor(k).to(dtype=dtype).contiguous()

    if not extracted:
        return None
    try:
        tmp_path = sidecar_path + ".tmp"
        safetensors_save_file(extracted, tmp_path)
        os.replace(tmp_path, sidecar_path)
        mb = os.path.getsize(sidecar_path) / (1024.0 * 1024.0)
        print(f"[AudioSidecar] Cached '{sidecar_path}' ({mb:.1f} MiB, {len(extracted)} tensors).", flush=True)
    except Exception as exc:
        print(f"[AudioSidecar] Warning: could not cache sidecar file (continuing in-memory): {exc}", flush=True)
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
    """Zero-dependency pure-PIL/NumPy Gemma 4 processor (images + audio, zero `torchvision`/`torchaudio`)."""

    def __init__(
        self,
        image_processor: Any,
        tokenizer: Any,
        image_token_id: int,
        audio_feature_extractor: Optional[Any] = None,
        audio_token_id: int = -1,
    ) -> None:
        self.image_processor = image_processor
        self.audio_feature_extractor = audio_feature_extractor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)
        self.boi_token = getattr(tokenizer, "boi_token", None) or "<|image>"
        self.eoi_token = getattr(tokenizer, "eoi_token", None) or "<image|>"
        self.image_token = getattr(tokenizer, "image_token", None) or tokenizer.decode([self.image_token_id], skip_special_tokens=False) or "<|image|>"
        self.boa_token = getattr(tokenizer, "boa_token", None) or "<|audio>"
        self.eoa_token = getattr(tokenizer, "eoa_token", None) or "<audio|>"
        self.audio_token = getattr(tokenizer, "audio_token", None) or "<|audio|>"

    def apply_chat_template(self, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        text: Sequence[str],
        images: Optional[Sequence[Any]] = None,
        audio: Optional[Sequence[Any]] = None,
        return_tensors: str = "pt",
        padding: bool = False,
    ) -> Dict[str, Any]:
        prompt = text[0] if isinstance(text, (list, tuple)) else str(text)
        out: Dict[str, Any] = {}

        if images:
            vis_out = self.image_processor(images=list(images), return_tensors=return_tensors)
            soft_counts = vis_out["num_soft_tokens_per_image"]
            placeholder = "<|tmmu_g4_img_slot|>"
            for idx in range(len(images)):
                n_tok = int(soft_counts[idx].item()) if hasattr(soft_counts[idx], "item") else int(soft_counts[idx])
                rep = f"{self.boi_token}{placeholder * n_tok}{self.eoi_token}"
                prompt = prompt.replace(self.image_token, rep, 1)
            prompt = prompt.replace(placeholder, self.image_token)
            out["pixel_values"] = vis_out["pixel_values"]
            out["image_position_ids"] = vis_out["image_position_ids"]
            out["num_soft_tokens_per_image"] = soft_counts

        if audio:
            if self.audio_feature_extractor is None:
                raise RuntimeError("Audio input received, but Gemma4AudioFeatureExtractor is not loaded.")
            sr = int(getattr(self.audio_feature_extractor, "sampling_rate", 16000) or 16000)
            aud_out = self.audio_feature_extractor(list(audio), sampling_rate=sr, return_tensors=return_tensors)
            masks = aud_out["input_features_mask"]
            a_placeholder = "<|tmmu_g4_aud_slot|>"
            for idx in range(len(audio)):
                m = masks[idx]
                t = len(m)
                for _ in range(2):
                    t_out = (t + 2 - 3) // 2 + 1
                    m = m[::2][:t_out]
                    t = len(m)
                n_aud = int(m.sum().item()) if hasattr(m.sum(), "item") else int(m.sum())
                rep = f"{self.boa_token}{a_placeholder * n_aud}{self.eoa_token}"
                prompt = prompt.replace(self.audio_token, rep, 1)
            prompt = prompt.replace(a_placeholder, self.audio_token)
            out["input_features"] = aud_out["input_features"]
            out["input_features_mask"] = masks

        tok_out = self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)
        input_ids = tok_out["input_ids"]
        out["input_ids"] = input_ids
        out["attention_mask"] = tok_out.get("attention_mask", torch.ones_like(input_ids))
        out["mm_token_type_ids"] = (input_ids == self.image_token_id).to(dtype=torch.int64)
        return out


def _load_vision_processor(
    cartridge_dir: str,
    source_model: str,
    image_token_id: int,
    is_gemma4: bool = False,
    audio_token_id: int = -1,
    has_audio: bool = False,
) -> Optional[Any]:
    """Loads pure-PIL `_DirectGemma4VLProcessor` / `_DirectQwenVLProcessor` or `AutoProcessor` (zero `torchvision`)."""
    if is_gemma4:
        try:
            from transformers import AutoTokenizer, Gemma4ImageProcessorPil

            ip = Gemma4ImageProcessorPil.from_pretrained(cartridge_dir)
            tok = AutoTokenizer.from_pretrained(cartridge_dir)
            aud_fe = None
            if has_audio:
                try:
                    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

                    for aud_src in (cartridge_dir, _resolve_hf_repo_id(source_model)):
                        if not aud_src:
                            continue
                        try:
                            aud_fe = Gemma4AudioFeatureExtractor.from_pretrained(aud_src)
                            break
                        except Exception:
                            continue
                    if aud_fe is None:
                        aud_fe = Gemma4AudioFeatureExtractor()
                except Exception as exc:
                    print(f"[AudioSidecar] Gemma4AudioFeatureExtractor load failed: {exc}", flush=True)
            return _DirectGemma4VLProcessor(
                ip,
                tok,
                image_token_id=image_token_id,
                audio_feature_extractor=aud_fe,
                audio_token_id=audio_token_id,
            )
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
        audio_tower: Optional[nn.Module] = None,
        embed_audio: Optional[nn.Module] = None,
        audio_token_id: int = -1,
    ) -> None:
        self.visual = visual
        self.embed_vision = embed_vision
        self.audio_tower = audio_tower
        self.embed_audio = embed_audio
        self.is_gemma4 = bool(is_gemma4)
        self.pooling_kernel_size = int(pooling_kernel_size)
        self.processor = processor
        self._model_ref = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_to_cpu = bool(offload_to_cpu)
        self.image_token_id = int(image_token_id)
        self.audio_token_id = int(audio_token_id)
        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)
        vis_b = sum(p.numel() * p.element_size() for p in self.visual.parameters())
        emb_b = sum(p.numel() * p.element_size() for p in self.embed_vision.parameters()) if self.embed_vision is not None else 0
        aud_b = sum(p.numel() * p.element_size() for p in self.audio_tower.parameters()) if self.audio_tower is not None else 0
        aud_emb_b = sum(p.numel() * p.element_size() for p in self.embed_audio.parameters()) if self.embed_audio is not None else 0
        self.vision_param_bytes: int = vis_b + emb_b
        self.audio_param_bytes: int = aud_b + aud_emb_b
        self.param_bytes: int = self.vision_param_bytes + self.audio_param_bytes

        target_dev = torch.device("cpu") if self.offload_to_cpu else self.device
        self.visual.to(device=target_dev, dtype=self.dtype)
        self.visual.eval()
        if self.embed_vision is not None:
            self.embed_vision.to(device=target_dev, dtype=self.dtype)
            self.embed_vision.eval()
        if self.audio_tower is not None:
            self.audio_tower.to(device=target_dev, dtype=self.dtype)
            self.audio_tower.eval()
        if self.embed_audio is not None:
            self.embed_audio.to(device=target_dev, dtype=self.dtype)
            self.embed_audio.eval()

        # Apply bit-exact lossless BF16 GPU-zram to GPU-resident vision/audio towers when enabled
        # (cpu_on_demand stays uncompressed so CPU-forward fallback works seamlessly).
        self.lossless_bf16_stats: Dict[str, Any] = {"mode": "off", "converted": 0, "saved_mb": 0.0}
        if not self.offload_to_cpu and self.device.type == "cuda" and self.dtype == torch.bfloat16:
            from runtime.lossless_bf16_kernels import compress_model_bf16_linears, get_lossless_bf16_mode

            ll_mode = get_lossless_bf16_mode()
            if ll_mode in ("core", "all"):
                tot_conv, tot_raw, tot_comp = 0, 0.0, 0.0
                for sub_mod in (self.visual, self.embed_vision, self.audio_tower, self.embed_audio):
                    if sub_mod is None:
                        continue
                    st = compress_model_bf16_linears(sub_mod, mode=ll_mode, min_numel=262_144)
                    tot_conv += int(st.get("converted", 0))
                    tot_raw += float(st.get("raw_mb", 0.0))
                    tot_comp += float(st.get("comp_mb", 0.0))
                self.lossless_bf16_stats = {
                    "mode": ll_mode,
                    "converted": tot_conv,
                    "raw_mb": round(tot_raw, 2),
                    "comp_mb": round(tot_comp, 2),
                    "saved_mb": round(tot_raw - tot_comp, 2),
                }
                if tot_conv > 0:
                    def _mod_bytes(m: Optional[nn.Module]) -> int:
                        if m is None:
                            return 0
                        return sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()))
                    self.vision_param_bytes = _mod_bytes(self.visual) + _mod_bytes(self.embed_vision)
                    self.audio_param_bytes = _mod_bytes(self.audio_tower) + _mod_bytes(self.embed_audio)
                    self.param_bytes = self.vision_param_bytes + self.audio_param_bytes

    @property
    def residency(self) -> str:
        return "cpu_on_demand" if self.offload_to_cpu else "gpu_resident"

    def audio_telemetry_dict(self) -> Dict[str, Any]:
        if self.audio_tower is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "model_class": self.audio_tower.__class__.__name__,
            "residency": self.residency,
            "param_mb": round(self.audio_param_bytes / (1024.0 ** 2), 1),
            "audio_token_id": self.audio_token_id,
        }

    def telemetry_dict(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "model_class": self.visual.__class__.__name__,
            "residency": self.residency,
            "param_mb": round(self.vision_param_bytes / (1024.0 ** 2), 1),
            "image_token_id": self.image_token_id,
            "audio_enabled": self.audio_tower is not None,
        }

    def release(self) -> None:
        try:
            self.visual.to("cpu")
            if self.embed_vision is not None:
                self.embed_vision.to("cpu")
            if self.audio_tower is not None:
                self.audio_tower.to("cpu")
            if self.embed_audio is not None:
                self.embed_audio.to("cpu")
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
        audio_tok_id = int(getattr(cfg, "audio_token_id", -1))
        a_cfg = getattr(cfg, "audio_config", None)
        audio_en_env = os.environ.get("TMMU_AUDIO_ENABLED", "auto").strip().lower()
        want_audio = (
            is_gemma4
            and a_cfg is not None
            and hasattr(modeling_mod, "Gemma4AudioModel")
            and audio_en_env not in ("0", "false", "no", "off")
        )

        audio_tower_mod: Optional[nn.Module] = None
        embed_audio_mod: Optional[nn.Module] = None
        if want_audio:
            try:
                aud_state = _extract_or_load_audio_state_dict(cartridge_dir, source_model, dtype=dtype)
                if aud_state:
                    aud_tower_sd = {k: v for k, v in aud_state.items() if not k.startswith("embed_audio.")}
                    aud_embed_sd = {k[len("embed_audio.") :]: v for k, v in aud_state.items() if k.startswith("embed_audio.")}
                    aud_cls = getattr(modeling_mod, "Gemma4AudioModel")
                    emb_cls = getattr(modeling_mod, "Gemma4MultimodalEmbedder", None)
                    if emb_cls is not None and aud_tower_sd and aud_embed_sd:
                        if getattr(a_cfg, "_attn_implementation", None) not in (None, "eager"):
                            try:
                                a_cfg._attn_implementation = "eager"
                            except Exception:
                                pass
                        audio_tower_mod = aud_cls._from_config(a_cfg)
                        am_miss, am_unexp = audio_tower_mod.load_state_dict(aud_tower_sd, strict=False)
                        if am_miss:
                            print(f"[AudioSidecar] Warning: {len(am_miss)} missing keys in audio_tower: {am_miss[:4]}", flush=True)
                        if am_unexp:
                            print(f"[AudioSidecar] Warning: {len(am_unexp)} unexpected keys in audio_tower: {am_unexp[:4]}", flush=True)
                        embed_audio_mod = emb_cls(a_cfg, cfg.text_config)
                        ae_miss, ae_unexp = embed_audio_mod.load_state_dict(aud_embed_sd, strict=False)
                        if ae_miss:
                            print(f"[AudioSidecar] Warning: {len(ae_miss)} missing keys in embed_audio: {ae_miss[:4]}", flush=True)
                        if ae_unexp:
                            print(f"[AudioSidecar] Warning: {len(ae_unexp)} unexpected keys in embed_audio: {ae_unexp[:4]}", flush=True)
            except Exception as exc:
                print(f"[AudioSidecar] Disabled due to load error (vision/text unaffected): {exc}", flush=True)
                audio_tower_mod = None
                embed_audio_mod = None

        processor = _load_vision_processor(
            cartridge_dir,
            source_model,
            image_token_id=image_tok_id,
            is_gemma4=is_gemma4,
            audio_token_id=audio_tok_id,
            has_audio=(audio_tower_mod is not None),
        )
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
            audio_tower=audio_tower_mod,
            embed_audio=embed_audio_mod,
            audio_token_id=audio_tok_id,
        )
        # Attach onto `model.model.visual` for Qwen VLMs so native HF helpers work
        if not is_gemma4 and hasattr(model, "model"):
            model.model.visual = sidecar.visual
        aud_note = (
            f" + {audio_tower_mod.__class__.__name__} ({sidecar.audio_param_bytes / (1024.0 ** 2):.1f} MiB, audio_token_id={sidecar.audio_token_id})"
            if audio_tower_mod is not None
            else ""
        )
        print(
            f"[VisionSidecar] Ready: {vision_cls.__name__} ({sidecar.vision_param_bytes / (1024.0 ** 2):.1f} MiB, "
            f"mode={sidecar.residency}, image_token_id={sidecar.image_token_id}){aud_note}",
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
        """Runs image/audio preprocessing + encoder towers + M-RoPE 3D position calculation for a multimodal prompt."""
        norm_msgs, pil_images, img_hashes, audio_waves, audio_hashes = extract_multimodal_media(messages)
        if not pil_images and not audio_waves:
            raise ValueError("encode_multimodal_prompt called on a request without images or audio.")
        if audio_waves and (self.audio_tower is None or self.embed_audio is None):
            raise ValueError("Audio input received, but this model does not have a Gemma 4 audio tower loaded.")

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

        proc_kwargs: Dict[str, Any] = {"text": [prompt_text], "return_tensors": "pt"}
        if pil_images:
            proc_kwargs["images"] = pil_images
        if audio_waves:
            proc_kwargs["audio"] = audio_waves
        proc_out = self.processor(**proc_kwargs)

        input_ids_t: torch.Tensor = proc_out["input_ids"].to(device=self.device, dtype=torch.long)
        pixel_values: Optional[torch.Tensor] = proc_out.get("pixel_values")
        image_grid_thw: Optional[torch.Tensor] = proc_out.get("image_grid_thw")
        image_position_ids: Optional[torch.Tensor] = proc_out.get("image_position_ids")
        input_features: Optional[torch.Tensor] = proc_out.get("input_features")
        input_features_mask: Optional[torch.Tensor] = proc_out.get("input_features_mask")
        mm_token_type_ids: Optional[torch.Tensor] = proc_out.get("mm_token_type_ids")
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device=self.device)

        # Stage encoder tower(s) onto GPU on demand if running in 16 GB CPU-offload mode (fallback to CPU if VRAM tight)
        vis_run_dev = self.device
        aud_run_dev = self.device
        staged_vis = False
        staged_aud = False
        vis_headroom_bytes = 640 * (1024 ** 2)
        aud_headroom_bytes = 512 * (1024 ** 2)
        if self.offload_to_cpu and self.device.type == "cuda":
            torch.cuda.empty_cache()
            free_now_b = int(torch.cuda.mem_get_info(self.device)[0])
            if pixel_values is not None:
                if free_now_b >= int(self.vision_param_bytes) + vis_headroom_bytes:
                    try:
                        self.visual.to(device=self.device, dtype=self.dtype)
                        if self.embed_vision is not None:
                            self.embed_vision.to(device=self.device, dtype=self.dtype)
                        staged_vis = True
                    except (torch.OutOfMemoryError, RuntimeError) as exc:
                        if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.OutOfMemoryError):
                            raise
                        self.visual.to("cpu")
                        if self.embed_vision is not None:
                            self.embed_vision.to("cpu")
                        torch.cuda.empty_cache()
                        vis_run_dev = torch.device("cpu")
                else:
                    vis_run_dev = torch.device("cpu")
            if input_features is not None and self.audio_tower is not None:
                free_aud_b = int(torch.cuda.mem_get_info(self.device)[0])
                if free_aud_b >= int(self.audio_param_bytes) + aud_headroom_bytes:
                    try:
                        self.audio_tower.to(device=self.device, dtype=self.dtype)
                        if self.embed_audio is not None:
                            self.embed_audio.to(device=self.device, dtype=self.dtype)
                        staged_aud = True
                    except (torch.OutOfMemoryError, RuntimeError) as exc:
                        if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.OutOfMemoryError):
                            raise
                        self.audio_tower.to("cpu")
                        if self.embed_audio is not None:
                            self.embed_audio.to("cpu")
                        torch.cuda.empty_cache()
                        aud_run_dev = torch.device("cpu")
                else:
                    aud_run_dev = torch.device("cpu")

        def _run_vision_forward(run_dev: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            is_cuda_run = run_dev.type == "cuda"
            if self.is_gemma4:
                assert image_position_ids is not None and self.embed_vision is not None
                n_imgs = int(pixel_values.shape[0])
                # Micro-batch 1 image at a time on GPU so multi-image prompts (e.g. Frigate / agent screenshots)
                # cut peak activation VRAM by N_images x without altering outputs (no cross-image attention).
                if is_cuda_run and n_imgs > 1:
                    pieces: List[torch.Tensor] = []
                    for bi in range(n_imgs):
                        pv_i = pixel_values[bi : bi + 1].to(device=run_dev, dtype=self.dtype, non_blocking=True)
                        pos_i = image_position_ids[bi : bi + 1].to(device=run_dev, dtype=torch.long, non_blocking=True)
                        vis_out_i = self.visual(pixel_values=pv_i, pixel_position_ids=pos_i)
                        pooler_i = self.embed_vision(inputs_embeds=vis_out_i.last_hidden_state)
                        out_len_i = int(pv_i.shape[-2]) // (self.pooling_kernel_size ** 2)
                        k_sq_i = int((int(pos_i.shape[1]) // max(1, out_len_i)) ** 0.5) ** 2
                        non_pad_i = (pos_i != -1).all(dim=-1)
                        sz_i = int((non_pad_i.sum(dim=-1) // max(1, k_sq_i))[0].item())
                        piece_i = pooler_i[0, :sz_i, :] if pooler_i.ndim == 3 else pooler_i[:sz_i]
                        pieces.append(piece_i.to(device=self.device, dtype=self.dtype).contiguous())
                        del pv_i, pos_i, vis_out_i, pooler_i, piece_i
                    return torch.cat(pieces, dim=0).contiguous(), None

                pv_run = pixel_values.to(device=run_dev, dtype=self.dtype, non_blocking=is_cuda_run)
                pos_run = image_position_ids.to(device=run_dev, dtype=torch.long, non_blocking=is_cuda_run)
                vis_out = self.visual(pixel_values=pv_run, pixel_position_ids=pos_run)
                pooler_out = self.embed_vision(inputs_embeds=vis_out.last_hidden_state)
                output_length = int(pv_run.shape[-2]) // (self.pooling_kernel_size ** 2)
                k_squared = int((int(pos_run.shape[1]) // max(1, output_length)) ** 0.5) ** 2
                non_pad_mask = (pos_run != -1).all(dim=-1)
                split_sizes = (non_pad_mask.sum(dim=-1) // max(1, k_squared)).tolist()
                if pooler_out.ndim == 3:
                    pieces = [pooler_out[bi, : int(sz), :] for bi, sz in enumerate(split_sizes)]
                    img_emb = torch.cat(pieces, dim=0)
                else:
                    img_emb = pooler_out[: int(sum(split_sizes))]
                img_emb = img_emb.to(device=self.device, dtype=self.dtype).contiguous()
                del pv_run, pos_run, vis_out, pooler_out
                return img_emb, None

            assert image_grid_thw is not None
            n_qwen_imgs = int(image_grid_thw.shape[0])
            if is_cuda_run and n_qwen_imgs > 1 and image_grid_thw.ndim == 2 and int(image_grid_thw.shape[1]) == 3:
                q_pieces: List[torch.Tensor] = []
                patch_off = 0
                for bi in range(n_qwen_imgs):
                    thw_i = image_grid_thw[bi : bi + 1]
                    n_p = int(thw_i[0, 0].item()) * int(thw_i[0, 1].item()) * int(thw_i[0, 2].item())
                    pv_i = pixel_values[patch_off : patch_off + n_p].to(device=run_dev, dtype=self.dtype, non_blocking=True)
                    patch_off += n_p
                    thw_run_i = thw_i.to(device=run_dev, dtype=torch.long, non_blocking=True)
                    vis_out_i = self.visual(pv_i, grid_thw=thw_run_i)
                    pooler_i = vis_out_i.pooler_output if hasattr(vis_out_i, "pooler_output") else vis_out_i
                    emb_i = torch.cat(list(pooler_i), dim=0) if isinstance(pooler_i, (list, tuple)) else pooler_i
                    q_pieces.append(emb_i.to(device=self.device, dtype=self.dtype).contiguous())
                    del pv_i, thw_run_i, vis_out_i, pooler_i, emb_i
                thw_out = image_grid_thw.to(device=self.device, dtype=torch.long, non_blocking=True)
                return torch.cat(q_pieces, dim=0).contiguous(), thw_out

            pv_run = pixel_values.to(device=run_dev, dtype=self.dtype, non_blocking=is_cuda_run)
            thw_run = image_grid_thw.to(device=run_dev, dtype=torch.long, non_blocking=is_cuda_run)
            vis_out = self.visual(pv_run, grid_thw=thw_run)
            pooler_out = vis_out.pooler_output if hasattr(vis_out, "pooler_output") else vis_out
            if isinstance(pooler_out, (list, tuple)):
                img_emb = torch.cat(list(pooler_out), dim=0)
            else:
                img_emb = pooler_out
            img_emb = img_emb.to(device=self.device, dtype=self.dtype).contiguous()
            thw_out = image_grid_thw.to(device=self.device, dtype=torch.long, non_blocking=True)
            del pv_run, thw_run, vis_out, pooler_out
            return img_emb, thw_out

        def _run_audio_forward(run_dev: torch.device) -> torch.Tensor:
            assert input_features is not None and self.audio_tower is not None and self.embed_audio is not None
            aud_feats = input_features.to(device=run_dev, dtype=self.dtype, non_blocking=(run_dev.type == "cuda"))
            aud_mask = (
                input_features_mask.to(device=run_dev, dtype=torch.bool, non_blocking=(run_dev.type == "cuda"))
                if input_features_mask is not None
                else None
            )
            aud_out = self.audio_tower(aud_feats, aud_mask, return_dict=True)
            aud_proj = self.embed_audio(inputs_embeds=aud_out.last_hidden_state)
            if getattr(aud_out, "attention_mask", None) is not None:
                out_mask = aud_out.attention_mask.to(device=aud_proj.device, dtype=torch.bool)
                aud_emb = aud_proj[out_mask]
            else:
                aud_emb = aud_proj.reshape(-1, aud_proj.shape[-1])
            aud_emb = aud_emb.to(device=self.device, dtype=self.dtype).contiguous()
            del aud_feats, aud_mask, aud_out, aud_proj
            return aud_emb

        image_embeds: Optional[torch.Tensor] = None
        audio_embeds: Optional[torch.Tensor] = None
        thw_gpu: Optional[torch.Tensor] = None
        try:
            if pixel_values is not None:
                try:
                    image_embeds, thw_gpu = _run_vision_forward(vis_run_dev)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    is_oom = isinstance(exc, torch.OutOfMemoryError) or ("out of memory" in str(exc).lower())
                    if not is_oom or vis_run_dev.type != "cuda":
                        raise
                    print(
                        "[VisionSidecar] CUDA OOM during GPU vision forward — offloading visual tower to CPU and retrying seamlessly.",
                        flush=True,
                    )
                    self.visual.to("cpu")
                    if self.embed_vision is not None:
                        self.embed_vision.to("cpu")
                    staged_vis = False
                    self.offload_to_cpu = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    image_embeds, thw_gpu = _run_vision_forward(torch.device("cpu"))

            if input_features is not None and self.audio_tower is not None and self.embed_audio is not None:
                try:
                    audio_embeds = _run_audio_forward(aud_run_dev)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    is_oom = isinstance(exc, torch.OutOfMemoryError) or ("out of memory" in str(exc).lower())
                    if not is_oom or aud_run_dev.type != "cuda":
                        raise
                    print(
                        "[AudioSidecar] CUDA OOM during GPU audio forward — offloading audio tower to CPU and retrying seamlessly.",
                        flush=True,
                    )
                    self.audio_tower.to("cpu")
                    if self.embed_audio is not None:
                        self.embed_audio.to("cpu")
                    staged_aud = False
                    self.offload_to_cpu = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    audio_embeds = _run_audio_forward(torch.device("cpu"))
        finally:
            if staged_vis:
                self.visual.to("cpu")
                if self.embed_vision is not None:
                    self.embed_vision.to("cpu")
            if staged_aud and self.audio_tower is not None:
                self.audio_tower.to("cpu")
                if self.embed_audio is not None:
                    self.embed_audio.to("cpu")
            if staged_vis or staged_aud:
                torch.cuda.empty_cache()

        # Build text embeddings via `get_input_embeddings()` (works seamlessly with `CpuOffloadEmbedding`!)
        emb_mod = self._model_ref.get_input_embeddings()
        inputs_embeds = emb_mod(input_ids_t).to(device=self.device, dtype=self.dtype)

        # Scatter visual embeddings into image placeholder positions
        img_mask_1d = (input_ids_t == self.image_token_id) if self.image_token_id >= 0 else torch.zeros_like(input_ids_t, dtype=torch.bool)
        n_img_toks = int(img_mask_1d.sum().item())
        if image_embeds is not None:
            if n_img_toks != int(image_embeds.shape[0]):
                raise RuntimeError(
                    f"Multimodal placeholder count mismatch: prompt has {n_img_toks} image tokens "
                    f"(id={self.image_token_id}) vs {int(image_embeds.shape[0])} visual embeddings."
                )
            img_mask_3d = img_mask_1d.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(img_mask_3d, image_embeds)

        # Scatter audio embeddings into audio placeholder positions
        aud_mask_1d = (input_ids_t == self.audio_token_id) if self.audio_token_id >= 0 else torch.zeros_like(input_ids_t, dtype=torch.bool)
        n_aud_toks = int(aud_mask_1d.sum().item())
        if audio_embeds is not None:
            if n_aud_toks != int(audio_embeds.shape[0]):
                raise RuntimeError(
                    f"Multimodal placeholder count mismatch: prompt has {n_aud_toks} audio tokens "
                    f"(id={self.audio_token_id}) vs {int(audio_embeds.shape[0])} audio embeddings."
                )
            aud_mask_3d = aud_mask_1d.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(aud_mask_3d, audio_embeds)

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

        radix_key_ids = [int(x) for x in input_ids_t[0].tolist()]
        if img_hashes:
            radix_key_ids = build_radix_key_ids_with_images(radix_key_ids, self.image_token_id, img_hashes)
        if audio_hashes and self.audio_token_id >= 0:
            radix_key_ids = build_radix_key_ids_with_images(radix_key_ids, self.audio_token_id, audio_hashes)

        # Precompute Gemma-4 E4B/E2B Per-Layer Inputs (`per_layer_inputs`) with image/audio tokens masked to `pad_token_id`
        per_layer_inputs: Optional[torch.Tensor] = None
        if self.is_gemma4:
            lm_trunk = getattr(m_inner, "language_model", m_inner)
            if int(getattr(lm_trunk, "hidden_size_per_layer_input", 0) or 0) > 0 and hasattr(lm_trunk, "get_per_layer_inputs"):
                pad_id = int(getattr(getattr(lm_trunk, "config", None), "pad_token_id", 0) or 0)
                mm_mask_1d = img_mask_1d | aud_mask_1d
                llm_ids = torch.where(mm_mask_1d, torch.full_like(input_ids_t, pad_id), input_ids_t)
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
            num_audios=len(audio_waves),
            num_audio_tokens=n_aud_toks,
        )
